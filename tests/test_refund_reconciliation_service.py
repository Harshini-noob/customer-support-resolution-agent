from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy import delete, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.agents.investigation_agent import InvestigationAgent
from app.agents.policy_agent import PolicyAgent
from app.agents.policy_agent_schemas import (
    PolicyAgentResult,
    PolicyAgentStatus,
    PolicyAssessment,
    PolicyCitation,
    PolicyEligibilityInterpretation,
)
from app.agents.resolution_agent import ResolutionAgent
from app.agents.resolution_agent_schemas import (
    ResolutionAgentResult,
    ResolutionProposal,
    ResolutionStatus,
)
from app.agents.schemas import AgentStatus, InvestigationAgentResult, ToolInvocationAudit
from app.db.models import (
    ApprovalRequest,
    AuditEvent,
    Base,
    Customer,
    Order,
    OrderItem,
    RefundedOrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
    RefundTransaction,
    WorkflowReference,
)
from app.db.models.enums import ResolutionType
from app.db.session import SessionLocal, engine
from app.integrations import (
    MockPaymentProvider,
    MockShippingProvider,
    PaymentIntegrationGateway,
    ShippingIntegrationGateway,
)
from app.integrations.exceptions import ExecutionOutcome, IntegrationTimeoutError
from app.integrations.schemas import MockRefundStatus, PaymentRefundResult, RefundStatusResult
from app.schemas.risk_approval import (
    RiskAssessmentResult,
    RiskLevel,
    VerificationOutcomeStatus,
)
from app.services.audit_service import AuditService
from app.services.dependencies import create_repository_bundle
from app.services.exceptions import BusinessRuleViolationError, DatabaseOperationError
from app.services.human_approval_service import HumanApprovalService
from app.services.outcome_verification_service import OutcomeVerificationService
from app.services.refund_calculation_service import RefundCalculationService
from app.services.refund_reconciliation_service import RefundReconciliationService
from app.services.return_eligibility_service import ReturnEligibilityService
from app.services.risk_assessment_service import RiskAssessmentService
from app.services.safe_execution_service import SafeExecutionService
from app.tools import ToolStatus, create_trusted_customer_context
from app.workflows import SupportWorkflowService, WorkflowStartRequest, WorkflowStatus


@pytest.fixture(scope="module", autouse=True)
def ensure_tables() -> None:
    Base.metadata.create_all(bind=engine, checkfirst=True)


def _seed_payment(session: Session, *, amount_minor: int = 150000) -> tuple[Customer, Order, OrderItem, Payment]:
    cust = Customer(name="Recon Cust", email=f"recon.{uuid.uuid4().hex[:8]}@example.com")
    session.add(cust)
    session.flush()

    order = Order(
        customer_id=cust.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=amount_minor,
        delivered_at=datetime.now(UTC) - timedelta(days=3),
    )
    session.add(order)
    session.flush()

    item = OrderItem(
        order_id=order.id,
        product_id="SKU-RECON-1",
        product_name="Studio Adapter",
        quantity=1,
        unit_price_minor=amount_minor,
    )
    session.add(item)
    payment = Payment(
        order_id=order.id,
        amount_minor=amount_minor,
        refunded_amount_minor=0,
        currency="INR",
        status=PaymentStatus.CAPTURED,
        provider_reference=f"pay_recon_{uuid.uuid4().hex[:10]}",
    )
    session.add(payment)
    session.commit()
    return cust, order, item, payment


def _cleanup(*, cust_id: int, order_id: int, thread_ids: list[str]) -> None:
    cleanup = SessionLocal()
    try:
        cleanup.execute(delete(RefundedOrderItem).where(RefundedOrderItem.order_id == order_id))
        cleanup.execute(delete(RefundTransaction).where(RefundTransaction.order_id == order_id))
        for tid in thread_ids:
            cleanup.execute(delete(AuditEvent).where(AuditEvent.workflow_id == tid))
            cleanup.execute(delete(ApprovalRequest).where(ApprovalRequest.workflow_id == tid))
            cleanup.execute(delete(WorkflowReference).where(WorkflowReference.thread_id == tid))
        cleanup.execute(delete(Payment).where(Payment.order_id == order_id))
        cleanup.execute(delete(OrderItem).where(OrderItem.order_id == order_id))
        cleanup.execute(delete(Order).where(Order.id == order_id))
        cleanup.execute(delete(Customer).where(Customer.id == cust_id))
        cleanup.commit()
    finally:
        cleanup.close()


def test_reconcile_refund_updates_balance_once_and_handles_replay_and_validation() -> None:
    session = SessionLocal()
    cust_id = order_id = 0
    wf_id = f"wf_recon_{uuid.uuid4().hex[:8]}"
    try:
        cust, order, _, payment = _seed_payment(session, amount_minor=150000)
        cust_id, order_id = cust.id, order.id

        svc = RefundReconciliationService(session)
        res1 = svc.reconcile_refund(
            payment_id=payment.id,
            order_id=order.id,
            customer_id=cust.id,
            workflow_id=wf_id,
            provider_refund_reference="re_ref_001",
            idempotency_key="idem_001",
            amount_minor=50000,
            currency="INR",
            verification_status=VerificationOutcomeStatus.SUCCEEDED,
        )
        assert res1.reconciled is True
        assert res1.idempotent_replay is False
        assert res1.payment_refunded_amount_minor == 50000
        assert res1.payment_status == PaymentStatus.PARTIALLY_REFUNDED

        # Repeated verification/reconciliation does not double-count
        res_replay = svc.reconcile_refund(
            payment_id=payment.id,
            order_id=order.id,
            customer_id=cust.id,
            workflow_id=wf_id,
            provider_refund_reference="re_ref_001",
            idempotency_key="idem_001",
            amount_minor=50000,
            currency="INR",
            verification_status=VerificationOutcomeStatus.SUCCEEDED,
        )
        assert res_replay.idempotent_replay is True
        assert res_replay.payment_refunded_amount_minor == 50000

        # Mismatched replay is rejected
        with pytest.raises(BusinessRuleViolationError):
            svc.reconcile_refund(
                payment_id=payment.id,
                order_id=order.id,
                customer_id=cust.id,
                workflow_id=wf_id,
                provider_refund_reference="re_ref_001",
                idempotency_key="idem_001",
                amount_minor=60000,
                currency="INR",
                verification_status=VerificationOutcomeStatus.SUCCEEDED,
            )

        # Non-succeeded outcomes rejected and do not update balance
        for bad_status in (
            VerificationOutcomeStatus.PENDING,
            VerificationOutcomeStatus.UNKNOWN,
            VerificationOutcomeStatus.FAILED,
        ):
            with pytest.raises(BusinessRuleViolationError):
                svc.reconcile_refund(
                    payment_id=payment.id,
                    order_id=order.id,
                    customer_id=cust.id,
                    workflow_id=wf_id,
                    provider_refund_reference=f"re_bad_{bad_status.value}",
                    idempotency_key=f"idem_bad_{bad_status.value}",
                    amount_minor=10000,
                    currency="INR",
                    verification_status=bad_status,
                )

        # Currency mismatch rejected
        with pytest.raises(BusinessRuleViolationError):
            svc.reconcile_refund(
                payment_id=payment.id,
                order_id=order.id,
                customer_id=cust.id,
                workflow_id=wf_id,
                provider_refund_reference="re_cur_mismatch",
                idempotency_key="idem_cur_mismatch",
                amount_minor=10000,
                currency="USD",
                verification_status=VerificationOutcomeStatus.SUCCEEDED,
            )

        # Over-refund rejected (remaining is 100000)
        with pytest.raises(BusinessRuleViolationError):
            svc.reconcile_refund(
                payment_id=payment.id,
                order_id=order.id,
                customer_id=cust.id,
                workflow_id=wf_id,
                provider_refund_reference="re_over",
                idempotency_key="idem_over",
                amount_minor=100001,
                currency="INR",
                verification_status=VerificationOutcomeStatus.SUCCEEDED,
            )

        # Verify DB balance stayed at 50000
        reader = SessionLocal()
        try:
            refreshed = reader.get(Payment, payment.id)
            assert refreshed is not None
            assert refreshed.refunded_amount_minor == 50000
            assert refreshed.status == PaymentStatus.PARTIALLY_REFUNDED
        finally:
            reader.close()
    finally:
        session.close()
        if cust_id and order_id:
            _cleanup(cust_id=cust_id, order_id=order_id, thread_ids=[wf_id])


def test_reconcile_rollback_on_audit_failure_preserves_original_balance() -> None:
    session = SessionLocal()
    cust_id = order_id = 0
    wf_id = f"wf_rb_{uuid.uuid4().hex[:8]}"
    try:
        cust, order, _, payment = _seed_payment(session, amount_minor=150000)
        cust_id, order_id = cust.id, order.id

        class _FailingAudit(AuditService):
            def record_event(self, **kwargs):
                raise OperationalError("INSERT INTO audit_events", {}, Exception("db fail"))

        svc = RefundReconciliationService(session, audit_service=_FailingAudit(session))
        with pytest.raises(DatabaseOperationError):
            svc.reconcile_refund(
                payment_id=payment.id,
                order_id=order.id,
                customer_id=cust.id,
                workflow_id=wf_id,
                provider_refund_reference="re_rb_001",
                idempotency_key="idem_rb_001",
                amount_minor=150000,
                currency="INR",
                verification_status=VerificationOutcomeStatus.SUCCEEDED,
            )

        reader = SessionLocal()
        try:
            refreshed = reader.get(Payment, payment.id)
            assert refreshed is not None
            assert refreshed.refunded_amount_minor == 0
            assert refreshed.status == PaymentStatus.CAPTURED
            txns = reader.scalars(
                select(RefundTransaction).where(RefundTransaction.payment_id == payment.id)
            ).all()
            assert txns == []
        finally:
            reader.close()
    finally:
        session.close()
        if cust_id and order_id:
            _cleanup(cust_id=cust_id, order_id=order_id, thread_ids=[wf_id])


def test_concurrent_reconciliation_cannot_double_count() -> None:
    session = SessionLocal()
    cust_id = order_id = 0
    wf_id = f"wf_conc_{uuid.uuid4().hex[:8]}"
    try:
        cust, order, _, payment = _seed_payment(session, amount_minor=150000)
        cust_id, order_id = cust.id, order.id
        session.close()

        ref = f"re_conc_{uuid.uuid4().hex[:8]}"
        idem = f"idem_conc_{uuid.uuid4().hex[:8]}"

        def _worker() -> bool:
            s = SessionLocal()
            try:
                r = RefundReconciliationService(s).reconcile_refund(
                    payment_id=payment.id,
                    order_id=order.id,
                    customer_id=cust.id,
                    workflow_id=wf_id,
                    provider_refund_reference=ref,
                    idempotency_key=idem,
                    amount_minor=150000,
                    currency="INR",
                    verification_status=VerificationOutcomeStatus.SUCCEEDED,
                )
                return r.idempotent_replay
            finally:
                s.close()

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_worker)
            f2 = pool.submit(_worker)
            replays = sorted([f1.result(), f2.result()])

        assert replays == [False, True]
        reader = SessionLocal()
        try:
            refreshed = reader.get(Payment, payment.id)
            assert refreshed is not None
            assert refreshed.refunded_amount_minor == 150000
            assert refreshed.status == PaymentStatus.REFUNDED
            txns = reader.scalars(
                select(RefundTransaction).where(RefundTransaction.payment_id == payment.id)
            ).all()
            assert len(txns) == 1
        finally:
            reader.close()
    finally:
        if cust_id and order_id:
            _cleanup(cust_id=cust_id, order_id=order_id, thread_ids=[wf_id])


@pytest.mark.anyio
async def test_verification_node_reconciles_succeeded_and_skips_pending_or_unknown() -> None:
    session = SessionLocal()
    cust_id = order_id = 0
    t_ids: list[str] = []
    try:
        cust, order, item, payment = _seed_payment(session, amount_minor=150000)
        cust_id, order_id = cust.id, order.id

        def _make_svc(gw: PaymentIntegrationGateway, recon_svc: RefundReconciliationService | None = None):
            repos = create_repository_bundle(session)
            elig_svc = ReturnEligibilityService(repos)
            refund_svc = RefundCalculationService(repos)
            audit_svc = AuditService(session)
            approval_svc = HumanApprovalService(session, audit_service=audit_svc)
            ship_gw = ShippingIntegrationGateway(MockShippingProvider())
            exec_svc = SafeExecutionService(
                payment_gateway=gw,
                shipping_gateway=ship_gw,
                refund_service=refund_svc,
                audit_service=audit_svc,
            )
            ver_svc = OutcomeVerificationService(payment_gateway=gw, shipping_gateway=ship_gw)
            recon = recon_svc or RefundReconciliationService(session, audit_service=audit_svc)

            class _StubInv(InvestigationAgent):
                def __init__(self) -> None:
                    pass

                async def run(self, request, *, context=None) -> InvestigationAgentResult:
                    return InvestigationAgentResult(
                        customer_id=cust.id,
                        original_request=request.customer_request,
                        status=AgentStatus.COMPLETED,
                        investigation_summary="Verified.",
                        verified_facts=[f"Target Order #{order.id}: status=delivered, payments=1, returns=0."],
                        tools_invoked=["investigate_customer"],
                        evidence_references=[
                            ToolInvocationAudit(
                                round_number=1,
                                tool_name="investigate_customer",
                                arguments={"customer_id": cust.id, "order_id": order.id},
                                status=ToolStatus.SUCCESS,
                                summary="Succeeded",
                            )
                        ],
                        customer_facing_response="Verified.",
                    )

            class _StubPol(PolicyAgent):
                def __init__(self) -> None:
                    pass

                async def run(self, request, **_kwargs) -> PolicyAgentResult:
                    cit = PolicyCitation(
                        policy_id="POL-REF-001", policy_title="Refund", policy_version="1.0.0",
                        chunk_id=542, section="3", supporting_text="FIFO",
                    )
                    return PolicyAgentResult(
                        status=PolicyAgentStatus.ASSESSED,
                        assessments=[
                            PolicyAssessment(
                                policy_id="POL-REF-001", applicable=True, relevant_conditions=[],
                                supporting_evidence=[], eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                                explanation="Eligible.", citations=[cit],
                            )
                        ],
                        supporting_citations=[cit],
                    )

            class _StubRes(ResolutionAgent):
                def __init__(self) -> None:
                    pass

                async def run(self, request, *, context=None) -> ResolutionAgentResult:
                    return ResolutionAgentResult(
                        customer_id=cust.id, order_id=order.id, status=ResolutionStatus.VALIDATED,
                        proposal=ResolutionProposal(
                            resolution_type=ResolutionType.REFUND, proposed_action="Refund",
                            explanation="Eligible.", supporting_facts=[], supporting_citations=[],
                            applicable_policy_ids=["POL-REF-001"], applicable_policy_versions=["1.0.0"],
                            required_conditions=[], missing_information=[],
                            estimated_refund_minor=150000, currency="INR",
                            validation_status=ResolutionStatus.VALIDATED, human_review_recommended=False,
                        ),
                    )

            class _LowRisk(RiskAssessmentService):
                def assess(self, resolution_result, **kwargs):
                    return RiskAssessmentResult(
                        risk_level=RiskLevel.LOW, automatic_execution_allowed=True,
                        human_approval_required=False, reason_codes=[], risk_factors=[],
                        explanation="Low risk.",
                    )

            return SupportWorkflowService(
                investigation_agent=_StubInv(), policy_agent=_StubPol(), resolution_agent=_StubRes(),
                checkpointer=MemorySaver(), risk_service=_LowRisk(), approval_service=approval_svc,
                execution_service=exec_svc, verification_service=ver_svc, audit_service=audit_svc,
                eligibility_service=elig_svc, refund_service=refund_svc, reconciliation_service=recon,
            )

        # 1. Timeout -> PENDING_VERIFICATION, payment balance unchanged (0)
        class _TimeoutProv(MockPaymentProvider):
            def execute_refund(self, request):
                raise IntegrationTimeoutError("Timed out.")

        out_to = await _make_svc(PaymentIntegrationGateway(_TimeoutProv())).start_workflow(
            WorkflowStartRequest(
                customer_request=f"Refund order #{order.id}.",
                order_id=order.id,
                selected_refund_items=[{"order_item_id": item.id, "quantity": 1}],
            ),
            context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
        )
        t_ids.append(out_to.thread_id)
        assert out_to.workflow_status == WorkflowStatus.PENDING_VERIFICATION
        assert session.get(Payment, payment.id).refunded_amount_minor == 0

        # 2. Pending -> PENDING_VERIFICATION, payment balance unchanged (0)
        class _PendingProv(MockPaymentProvider):
            def execute_refund(self, request):
                return PaymentRefundResult(
                    provider_refund_reference="re_pend_v1", payment_reference=request.payment_reference,
                    amount_minor=request.amount_minor, currency=request.currency,
                    status=MockRefundStatus.PENDING, outcome=ExecutionOutcome.PENDING,
                    timestamp=datetime.now(UTC), idempotency_key=request.idempotency_key,
                )

            def get_refund_status(self, provider_refund_reference: str) -> RefundStatusResult:
                return RefundStatusResult(
                    provider_refund_reference=provider_refund_reference,
                    amount_minor=150000, currency="INR", status=MockRefundStatus.PENDING,
                    outcome=ExecutionOutcome.PENDING, last_updated_at=datetime.now(UTC),
                )

        out_pend = await _make_svc(PaymentIntegrationGateway(_PendingProv())).start_workflow(
            WorkflowStartRequest(
                customer_request=f"Refund order #{order.id}.",
                order_id=order.id,
                selected_refund_items=[{"order_item_id": item.id, "quantity": 1}],
            ),
            context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
        )
        t_ids.append(out_pend.thread_id)
        assert out_pend.workflow_status == WorkflowStatus.PENDING_VERIFICATION
        assert session.get(Payment, payment.id).refunded_amount_minor == 0

        # 3. Succeeded -> COMPLETED, payment refunded_amount_minor == 150000, status == REFUNDED
        out_ok = await _make_svc(PaymentIntegrationGateway(MockPaymentProvider())).start_workflow(
            WorkflowStartRequest(
                customer_request=f"Refund order #{order.id}.",
                order_id=order.id,
                selected_refund_items=[{"order_item_id": item.id, "quantity": 1}],
            ),
            context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
        )
        t_ids.append(out_ok.thread_id)
        assert out_ok.workflow_status == WorkflowStatus.COMPLETED
        reader = SessionLocal()
        try:
            p = reader.get(Payment, payment.id)
            assert p is not None
            assert p.refunded_amount_minor == 150000
            assert p.status == PaymentStatus.REFUNDED
        finally:
            reader.close()
    finally:
        session.close()
        if cust_id and order_id:
            _cleanup(cust_id=cust_id, order_id=order_id, thread_ids=t_ids)


def test_partial_refund_reconciliation_does_not_create_return_record_or_block_other_items(
    isolated_db_session: Session,
) -> None:
    """Payment refunds are tracked in refund_transactions/refunded_order_items, never as a
    physical Return. Creating a COMPLETED Return here would make ReturnEligibilityService
    report RETURN_ALREADY_COMPLETED and wrongly block a later refund of a different item."""
    from app.db.models import Return
    from app.schemas.refund import RefundItemRequest, RefundProposalStatus

    session = isolated_db_session
    cust = Customer(name="Recon Return", email=f"recon.ret.{uuid.uuid4().hex[:8]}@example.com")
    session.add(cust)
    session.flush()
    order = Order(
        customer_id=cust.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=30000,
        delivered_at=datetime.now(UTC) - timedelta(days=3),
    )
    session.add(order)
    session.flush()
    item_a = OrderItem(order_id=order.id, product_id="SKU-A", product_name="Cable",
                       quantity=1, unit_price_minor=10000)
    item_b = OrderItem(order_id=order.id, product_id="SKU-B", product_name="Hub",
                       quantity=1, unit_price_minor=20000)
    payment = Payment(order_id=order.id, amount_minor=30000, refunded_amount_minor=0,
                      currency="INR", status=PaymentStatus.CAPTURED,
                      provider_reference=f"pay_rr_{uuid.uuid4().hex[:10]}")
    session.add_all([item_a, item_b, payment])
    session.flush()

    recon = RefundReconciliationService(session)
    res = recon.reconcile_refund(
        payment_id=payment.id,
        order_id=order.id,
        customer_id=cust.id,
        workflow_id=f"wf_rr_{uuid.uuid4().hex[:8]}",
        provider_refund_reference=f"rf_{uuid.uuid4().hex[:10]}",
        idempotency_key=f"idem_{uuid.uuid4().hex[:10]}",
        amount_minor=10000,
        currency="INR",
        verification_status=VerificationOutcomeStatus.SUCCEEDED,
        refunded_items=[RefundItemRequest(order_item_id=item_a.id, quantity=1)],
    )
    assert res.payment_status == PaymentStatus.PARTIALLY_REFUNDED
    assert session.scalars(select(Return).where(Return.order_id == order.id)).all() == []

    repos = create_repository_bundle(session)
    eligibility = ReturnEligibilityService(repos).evaluate_return_eligibility(cust.id, order.id)
    assert eligibility.eligible is True

    remaining = RefundCalculationService(repos).propose_refund(
        cust.id,
        order.id,
        [RefundItemRequest(order_item_id=item_b.id, quantity=1)],
    )
    assert remaining.proposal_status == RefundProposalStatus.PROPOSED
    assert remaining.proposed_refund_minor == 20000

    # Re-refunding the already-refunded item is rejected (repeat-item protection).
    with pytest.raises(BusinessRuleViolationError):
        RefundCalculationService(repos).propose_refund(
            cust.id, order.id, [RefundItemRequest(order_item_id=item_a.id, quantity=1)]
        )

from __future__ import annotations

import uuid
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
    OrderStatus,
    Payment,
    PaymentStatus,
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
from app.schemas.refund import RefundItemRequest
from app.schemas.risk_approval import (
    RiskAssessmentResult,
    RiskLevel,
    VerificationOutcomeStatus,
)
from app.services.audit_service import AuditService
from app.services.dependencies import create_repository_bundle
from app.services.exceptions import BusinessRuleViolationError
from app.services.human_approval_service import HumanApprovalService
from app.services.outcome_verification_service import OutcomeVerificationService
from app.services.refund_calculation_service import RefundCalculationService
from app.services.return_eligibility_service import ReturnEligibilityService
from app.services.risk_assessment_service import RiskAssessmentService
from app.services.safe_execution_service import SafeExecutionService
from app.tools import ToolStatus, create_trusted_customer_context
from app.workflows import SupportWorkflowService, WorkflowStartRequest, WorkflowStatus


@pytest.fixture(scope="module", autouse=True)
def ensure_tables() -> None:
    Base.metadata.create_all(bind=engine, checkfirst=True)


def _seed_order(session: Session, *, amount_minor: int = 1000) -> tuple[Customer, Order, OrderItem]:
    cust = Customer(name="Exec Txn", email=f"exec.txn.{uuid.uuid4().hex[:8]}@example.com")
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
        product_id="SKU-EXEC-1",
        product_name="USB Cable",
        quantity=1,
        unit_price_minor=amount_minor,
    )
    session.add(item)
    session.add(
        Payment(
            order_id=order.id,
            amount_minor=amount_minor,
            refunded_amount_minor=0,
            currency="INR",
            status=PaymentStatus.CAPTURED,
            provider_reference=f"pay_exec_{uuid.uuid4().hex[:10]}",
        )
    )
    session.commit()
    return cust, order, item


def _cleanup(*, cust_id: int, order_id: int, thread_id: str | None) -> None:
    cleanup = SessionLocal()
    try:
        if thread_id:
            cleanup.execute(delete(AuditEvent).where(AuditEvent.workflow_id == thread_id))
            cleanup.execute(delete(ApprovalRequest).where(ApprovalRequest.workflow_id == thread_id))
            cleanup.execute(delete(WorkflowReference).where(WorkflowReference.thread_id == thread_id))
        cleanup.execute(delete(Payment).where(Payment.order_id == order_id))
        cleanup.execute(delete(OrderItem).where(OrderItem.order_id == order_id))
        cleanup.execute(delete(Order).where(Order.id == order_id))
        cleanup.execute(delete(Customer).where(Customer.id == cust_id))
        cleanup.commit()
    finally:
        cleanup.close()


def _build_low_risk_workflow(
    session: Session,
    *,
    cust_id: int,
    order_id: int,
    amount_minor: int = 1000,
    gateway: PaymentIntegrationGateway | None = None,
    audit_service: AuditService | None = None,
) -> SupportWorkflowService:
    repos = create_repository_bundle(session)
    elig_svc = ReturnEligibilityService(repos)
    refund_svc = RefundCalculationService(repos)
    audit_svc = audit_service or AuditService(session)
    approval_svc = HumanApprovalService(session, audit_service=audit_svc)
    gw = gateway or PaymentIntegrationGateway(MockPaymentProvider())
    ship_gw = ShippingIntegrationGateway(MockShippingProvider())
    exec_svc = SafeExecutionService(
        payment_gateway=gw,
        shipping_gateway=ship_gw,
        refund_service=refund_svc,
        audit_service=audit_svc,
    )
    ver_svc = OutcomeVerificationService(payment_gateway=gw, shipping_gateway=ship_gw)

    class _StubInv(InvestigationAgent):
        def __init__(self) -> None:
            pass

        async def run(self, request, *, context=None) -> InvestigationAgentResult:
            return InvestigationAgentResult(
                customer_id=cust_id,
                original_request=request.customer_request,
                status=AgentStatus.COMPLETED,
                investigation_summary="Verified.",
                verified_facts=[f"Target Order #{order_id}: status=delivered, payments=1, returns=0."],
                tools_invoked=["investigate_customer"],
                evidence_references=[
                    ToolInvocationAudit(
                        round_number=1,
                        tool_name="investigate_customer",
                        arguments={"customer_id": cust_id, "order_id": order_id},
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
                policy_id="POL-REF-001",
                policy_title="Refund Policy",
                policy_version="1.0.0",
                chunk_id=542,
                section="3. Allocation & Approval",
                supporting_text="Refunds are allocated chronologically (FIFO) across verified captured payments.",
            )
            return PolicyAgentResult(
                status=PolicyAgentStatus.ASSESSED,
                assessments=[
                    PolicyAssessment(
                        policy_id="POL-REF-001",
                        applicable=True,
                        relevant_conditions=["Captured payment"],
                        supporting_evidence=[f"{amount_minor} INR"],
                        eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                        explanation="Eligible.",
                        citations=[cit],
                    )
                ],
                supporting_citations=[cit],
                human_review_recommended=False,
            )

    class _StubRes(ResolutionAgent):
        def __init__(self) -> None:
            pass

        async def run(self, request, *, context=None) -> ResolutionAgentResult:
            return ResolutionAgentResult(
                customer_id=cust_id,
                order_id=order_id,
                status=ResolutionStatus.VALIDATED,
                proposal=ResolutionProposal(
                    resolution_type=ResolutionType.REFUND,
                    proposed_action=f"Refund {amount_minor} INR for order #{order_id}.",
                    explanation="Eligible.",
                    supporting_facts=[f"Target Order #{order_id}: status=delivered, payments=1, returns=0."],
                    supporting_citations=[],
                    applicable_policy_ids=["POL-REF-001"],
                    applicable_policy_versions=["1.0.0"],
                    required_conditions=[],
                    missing_information=[],
                    estimated_refund_minor=amount_minor,
                    currency="INR",
                    validation_status=ResolutionStatus.VALIDATED,
                    human_review_recommended=False,
                    approved=False,
                    executed=False,
                ),
                human_review_recommended=False,
            )

    class _LowRiskService(RiskAssessmentService):
        def assess(self, resolution_result, **kwargs):
            return RiskAssessmentResult(
                risk_level=RiskLevel.LOW,
                automatic_execution_allowed=True,
                human_approval_required=False,
                reason_codes=[],
                risk_factors=[],
                explanation="Test-only LOW risk for automated execution path.",
            )

    return SupportWorkflowService(
        investigation_agent=_StubInv(),
        policy_agent=_StubPol(),
        resolution_agent=_StubRes(),
        checkpointer=MemorySaver(),
        risk_service=_LowRiskService(),
        approval_service=approval_svc,
        execution_service=exec_svc,
        verification_service=ver_svc,
        audit_service=audit_svc,
        eligibility_service=elig_svc,
        refund_service=refund_svc,
    )


@pytest.mark.anyio
async def test_low_risk_execution_persists_audit_and_closes_txn_before_gateway() -> None:
    session = SessionLocal()
    cust_id = order_id = 0
    thread_id: str | None = None
    try:
        cust, order, item = _seed_order(session, amount_minor=1000)
        cust_id, order_id = cust.id, order.id

        gw = PaymentIntegrationGateway(MockPaymentProvider())
        txn_open_during_gateway: list[bool] = []
        orig_exec = gw.execute_authorized_refund

        def _spy_exec(*args, **kwargs):
            txn_open_during_gateway.append(session.in_transaction())
            return orig_exec(*args, **kwargs)

        gw.execute_authorized_refund = _spy_exec  # type: ignore[method-assign]

        svc = _build_low_risk_workflow(
            session, cust_id=cust.id, order_id=order.id, amount_minor=1000, gateway=gw
        )
        out = await svc.start_workflow(
            WorkflowStartRequest(
                customer_request=f"Refund order #{order.id}.",
                order_id=order.id,
                selected_refund_items=[{"order_item_id": item.id, "quantity": 1}],
            ),
            context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
        )
        thread_id = out.thread_id
        assert out.workflow_status == WorkflowStatus.COMPLETED
        assert out.execution_result is not None
        assert out.execution_result.executed is True
        assert out.verification_result is not None
        assert out.verification_result.confirmed is True
        assert txn_open_during_gateway == [False]
        assert session.in_transaction() is False

        reader = SessionLocal()
        try:
            events = reader.scalars(
                select(AuditEvent)
                .where(AuditEvent.workflow_id == out.thread_id)
                .order_by(AuditEvent.id)
            ).all()
            types = [e.event_type for e in events]
            assert types == [
                "risk_assessed",
                "execution_attempted",
                "execution_outcome",
                "outcome_verified",
            ]
        finally:
            reader.close()
    finally:
        session.close()
        if cust_id and order_id:
            _cleanup(cust_id=cust_id, order_id=order_id, thread_id=thread_id)


@pytest.mark.anyio
async def test_gateway_success_then_db_audit_failure_preserves_provider_reference() -> None:
    session = SessionLocal()
    cust_id = order_id = 0
    thread_id: str | None = None
    try:
        cust, order, item = _seed_order(session, amount_minor=1000)
        cust_id, order_id = cust.id, order.id

        class _PostGatewayFailAudit(AuditService):
            def record_event(self, **kwargs):
                if kwargs.get("event_type") == "execution_outcome":
                    raise OperationalError("INSERT INTO audit_events", {}, Exception("db lost"))
                return super().record_event(**kwargs)

        svc = _build_low_risk_workflow(
            session,
            cust_id=cust.id,
            order_id=order.id,
            amount_minor=1000,
            audit_service=_PostGatewayFailAudit(session),
        )
        out = await svc.start_workflow(
            WorkflowStartRequest(
                customer_request=f"Refund order #{order.id}.",
                order_id=order.id,
                selected_refund_items=[{"order_item_id": item.id, "quantity": 1}],
            ),
            context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
        )
        thread_id = out.thread_id
        assert out.execution_result is not None
        assert out.execution_result.executed is True
        assert out.execution_result.provider_reference is not None
        assert out.verification_result is not None
        assert out.verification_result.status == VerificationOutcomeStatus.SUCCEEDED
    finally:
        session.close()
        if cust_id and order_id:
            _cleanup(cust_id=cust_id, order_id=order_id, thread_id=thread_id)


@pytest.mark.anyio
async def test_gateway_timeout_and_pending_states_and_idempotency_and_auth_reuse() -> None:
    session = SessionLocal()
    cust_id = order_id = 0
    t_timeout: str | None = None
    t_pending: str | None = None
    try:
        cust, order, item = _seed_order(session, amount_minor=1000)
        cust_id, order_id = cust.id, order.id

        # 1. Timeout -> UNKNOWN / PENDING_VERIFICATION
        class _TimeoutProvider(MockPaymentProvider):
            def execute_refund(self, request):
                raise IntegrationTimeoutError("Gateway timed out.")

        svc_to = _build_low_risk_workflow(
            session,
            cust_id=cust.id,
            order_id=order.id,
            amount_minor=1000,
            gateway=PaymentIntegrationGateway(_TimeoutProvider()),
        )
        out_to = await svc_to.start_workflow(
            WorkflowStartRequest(
                customer_request=f"Refund order #{order.id}.",
                order_id=order.id,
                selected_refund_items=[{"order_item_id": item.id, "quantity": 1}],
            ),
            context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
        )
        t_timeout = out_to.thread_id
        assert out_to.workflow_status == WorkflowStatus.PENDING_VERIFICATION
        assert out_to.execution_result is not None
        assert out_to.execution_result.executed is False
        assert out_to.execution_result.verification_status == VerificationOutcomeStatus.UNKNOWN

        # 2. Pending -> PENDING / PENDING_VERIFICATION
        class _PendingProvider(MockPaymentProvider):
            def execute_refund(self, request):
                return PaymentRefundResult(
                    provider_refund_reference="re_pending_1",
                    payment_reference=request.payment_reference,
                    amount_minor=request.amount_minor,
                    currency=request.currency,
                    status=MockRefundStatus.PENDING,
                    outcome=ExecutionOutcome.PENDING,
                    timestamp=datetime.now(UTC),
                    idempotency_key=request.idempotency_key,
                    idempotent_replay=False,
                    message="Pending settlement.",
                )

            def get_refund_status(self, provider_refund_reference: str) -> RefundStatusResult:
                return RefundStatusResult(
                    provider_refund_reference=provider_refund_reference,
                    status=MockRefundStatus.PENDING,
                    outcome=ExecutionOutcome.PENDING,
                    amount_minor=1000,
                    currency="INR",
                    last_updated_at=datetime.now(UTC),
                )

        svc_pend = _build_low_risk_workflow(
            session,
            cust_id=cust.id,
            order_id=order.id,
            amount_minor=1000,
            gateway=PaymentIntegrationGateway(_PendingProvider()),
        )
        out_pend = await svc_pend.start_workflow(
            WorkflowStartRequest(
                customer_request=f"Refund order #{order.id}.",
                order_id=order.id,
                selected_refund_items=[{"order_item_id": item.id, "quantity": 1}],
            ),
            context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
        )
        t_pending = out_pend.thread_id
        assert out_pend.workflow_status == WorkflowStatus.PENDING_VERIFICATION
        assert out_pend.execution_result is not None
        assert out_pend.execution_result.executed is False
        assert out_pend.execution_result.verification_status == VerificationOutcomeStatus.PENDING

        # 3. Duplicate idempotency & one-time ExecutionAuthorization reuse rejection
        from app.integrations.execution_authorization import issue_execution_authorization
        from app.schemas.risk_approval import RiskAssessmentResult, RiskLevel
        from app.services.human_approval_service import compute_proposal_fingerprint

        repos = create_repository_bundle(session)
        gw = PaymentIntegrationGateway(MockPaymentProvider())
        exec_svc = SafeExecutionService(
            payment_gateway=gw,
            refund_service=RefundCalculationService(repos),
            audit_service=AuditService(session),
        )
        proposal = ResolutionProposal(
            resolution_type=ResolutionType.REFUND,
            proposed_action="Refund 1000 INR",
            explanation="Eligible.",
            supporting_facts=[],
            supporting_citations=[],
            applicable_policy_ids=["POL-REF-001"],
            applicable_policy_versions=["1.0.0"],
            required_conditions=[],
            missing_information=[],
            estimated_refund_minor=1000,
            currency="INR",
            validation_status=ResolutionStatus.VALIDATED,
            human_review_recommended=False,
        )
        wf_id = f"wf_idem_{uuid.uuid4().hex[:8]}"
        fp = compute_proposal_fingerprint(proposal, customer_id=cust.id, workflow_id=wf_id)
        risk = RiskAssessmentResult(
            risk_level=RiskLevel.LOW,
            automatic_execution_allowed=True,
            human_approval_required=False,
            reason_codes=[],
            risk_factors=[],
            explanation="Low risk.",
        )
        auth1 = issue_execution_authorization(
            customer_id=cust.id,
            workflow_id=wf_id,
            proposal_fingerprint=fp,
            action_type=ResolutionType.REFUND,
            amount_minor=1000,
            currency="INR",
            risk_assessment=risk,
        )
        first = exec_svc.execute_refund(
            authorization=auth1,
            customer_id=cust.id,
            workflow_id=wf_id,
            order_id=order.id,
            proposal=proposal,
            selected_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        )
        assert first.executed is True
        assert first.idempotent_replay is False

        with pytest.raises(BusinessRuleViolationError):
            exec_svc.execute_refund(
                authorization=auth1,
                customer_id=cust.id,
                workflow_id=wf_id,
                order_id=order.id,
                proposal=proposal,
                selected_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
            )

        auth2 = issue_execution_authorization(
            customer_id=cust.id,
            workflow_id=wf_id,
            proposal_fingerprint=fp,
            action_type=ResolutionType.REFUND,
            amount_minor=1000,
            currency="INR",
            risk_assessment=risk,
        )
        replay = exec_svc.execute_refund(
            authorization=auth2,
            customer_id=cust.id,
            workflow_id=wf_id,
            order_id=order.id,
            proposal=proposal,
            selected_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        )
        assert replay.idempotent_replay is True
        assert replay.provider_reference == first.provider_reference
        _cleanup(cust_id=cust.id, order_id=order.id, thread_id=wf_id)
    finally:
        session.close()
        if cust_id and order_id:
            _cleanup(cust_id=cust_id, order_id=order_id, thread_id=t_timeout)
            if t_pending:
                cleanup2 = SessionLocal()
                cleanup2.execute(delete(AuditEvent).where(AuditEvent.workflow_id == t_pending))
                cleanup2.commit()
                cleanup2.close()

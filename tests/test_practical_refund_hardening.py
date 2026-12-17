from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents import (
    AgentStatus,
    InvestigationAgentResult,
    PolicyAgentResult,
    PolicyAgentStatus,
    PolicyAssessment,
    PolicyCitation,
    PolicyEligibilityInterpretation,
    ResolutionAgent,
    ResolutionAgentRequest,
    ResolutionAgentResult,
    ResolutionProposal,
    ResolutionStatus,
    ResolutionType,
    ToolInvocationAudit,
)
from app.db.models import (
    Customer,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
    PolicyCategory,
    RefundTransaction,
    RefundedOrderItem,
    WorkflowReference,
)
from app.integrations.exceptions import (
    ExecutionOutcome,
    IntegrationTimeoutError,
)
from app.integrations.execution_authorization import issue_execution_authorization
from app.integrations import MockPaymentProvider
from app.integrations.gateway import PaymentIntegrationGateway
from app.integrations.schemas import RefundExecutionRequest
from app.repositories.workflow_reference_repository import WorkflowReferenceRepository
from app.schemas.refund import RefundItemRequest
from app.schemas.risk_approval import (
    ApprovalPolicyConfig,
    RiskAssessmentResult,
    RiskLevel,
    RiskReasonCode,
    VerificationOutcomeStatus,
)
from app.services import (
    AuditService,
    HumanApprovalService,
    OutcomeVerificationService,
    RefundCalculationService,
    ReturnEligibilityService,
    RiskAssessmentService,
    SafeExecutionService,
    create_repository_bundle,
)
from app.services.refund_reconciliation_service import RefundReconciliationService
from app.services.approval_policy_service import ApprovalPolicyService
from app.services.exceptions import BusinessRuleViolationError
from app.tools import ToolStatus, create_trusted_customer_context
from app.workflows.nodes import SupportWorkflowNodes
from app.workflows.service import SupportWorkflowService
from app.workflows.state import WorkflowStartRequest, WorkflowStatus


def _ctx(customer_id: int):
    return create_trusted_customer_context(
        customer_id, auth_source="test_server_auth", authenticated=True
    )


def _seed_split_payment_order(session: Session, *, email: str):
    c = Customer(name="Split User", email=email)
    o = Order(
        customer=c,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=100000,
        delivered_at=datetime.now(UTC) - timedelta(days=5),
    )
    mouse = OrderItem(
        order=o,
        product_id="SKU-MOUSE",
        product_name="Wireless Mouse",
        quantity=1,
        unit_price_minor=80000,
    )
    p1 = Payment(
        order=o,
        provider_reference=f"pay_split_1_{email}",
        status=PaymentStatus.CAPTURED,
        amount_minor=50000,
        refunded_amount_minor=0,
        currency="INR",
    )
    p2 = Payment(
        order=o,
        provider_reference=f"pay_split_2_{email}",
        status=PaymentStatus.CAPTURED,
        amount_minor=50000,
        refunded_amount_minor=0,
        currency="INR",
    )
    session.add_all([c, o, mouse, p1, p2])
    session.flush()
    return c, o, mouse, p1, p2


def _seed_multi_item_order(session: Session, *, email: str):
    c = Customer(name="Multi Item User", email=email)
    o = Order(
        customer=c,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=500000,
        delivered_at=datetime.now(UTC) - timedelta(days=6),
    )
    mouse = OrderItem(
        order=o,
        product_id="SKU-MOUSE-MI",
        product_name="Mouse",
        quantity=1,
        unit_price_minor=100000,
    )
    keyboard = OrderItem(
        order=o,
        product_id="SKU-KB-MI",
        product_name="Keyboard",
        quantity=1,
        unit_price_minor=100000,
    )
    cables = OrderItem(
        order=o,
        product_id="SKU-CABLE-MI",
        product_name="USB-C Cable",
        quantity=3,
        unit_price_minor=100000,
    )
    payment = Payment(
        order=o,
        provider_reference=f"pay_multi_{email}",
        status=PaymentStatus.CAPTURED,
        amount_minor=500000,
        refunded_amount_minor=0,
        currency="INR",
    )
    session.add_all([c, o, mouse, keyboard, cables, payment])
    session.flush()
    return c, o, mouse, keyboard, cables, payment


def _make_refund_proposal(amount_minor: int, currency: str = "INR") -> ResolutionProposal:
    return ResolutionProposal(
        resolution_type=ResolutionType.REFUND,
        proposed_action="Issue verified refund.",
        explanation="Eligible within 30 days.",
        applicable_policy_ids=["POL-RET-001", "POL-REF-001"],
        applicable_policy_versions=["1.0.0"],
        estimated_refund_minor=amount_minor,
        currency=currency,
        validation_status=ResolutionStatus.VALIDATED,
        human_review_recommended=True,
    )


def _make_auth(customer_id: int, wf_id: str, proposal: ResolutionProposal):
    from app.services.human_approval_service import compute_proposal_fingerprint

    fp = compute_proposal_fingerprint(proposal, customer_id=customer_id, workflow_id=wf_id)
    risk = RiskAssessmentResult(
        risk_level=RiskLevel.MEDIUM,
        reason_codes=[RiskReasonCode.AMOUNT_ABOVE_AUTO_THRESHOLD],
        risk_factors=["Above auto threshold"],
        automatic_execution_allowed=False,
        human_approval_required=True,
        explanation="Requires approval.",
    )
    return (
        issue_execution_authorization(
            customer_id=customer_id,
            workflow_id=wf_id,
            proposal_fingerprint=fp,
            action_type=ResolutionType.REFUND,
            amount_minor=proposal.estimated_refund_minor,
            currency=proposal.currency,
            risk_assessment=risk,
            approval_id="apr_test_split",
        ),
        fp,
    )


@pytest.mark.anyio
async def test_split_payment_fifo_execution_and_reconciliation(
    isolated_db_session: Session,
) -> None:
    c, o, mouse, p1, p2 = _seed_split_payment_order(
        isolated_db_session, email="split.ok@example.com"
    )
    repos = create_repository_bundle(isolated_db_session)
    provider = MockPaymentProvider()
    gateway = PaymentIntegrationGateway(provider)
    recorded_calls: list[RefundExecutionRequest] = []
    orig_exec = gateway.execute_authorized_refund

    def _spy(gw_auth, req: RefundExecutionRequest):
        recorded_calls.append(req)
        return orig_exec(gw_auth, req)

    gateway.execute_authorized_refund = _spy  # type: ignore[method-assign]

    audit = AuditService(isolated_db_session)
    refund_svc = RefundCalculationService(repos)
    reconcil_svc = RefundReconciliationService(isolated_db_session, audit_service=audit)
    exec_svc = SafeExecutionService(
        payment_gateway=gateway,
        refund_service=refund_svc,
        audit_service=audit,
    )
    ver_svc = OutcomeVerificationService(payment_gateway=gateway)
    proposal = _make_refund_proposal(80000)
    wf_id = "wf_split_fifo_ok"
    auth, fp = _make_auth(c.id, wf_id, proposal)

    exec_res = exec_svc.execute_refund(
        authorization=auth,
        customer_id=c.id,
        workflow_id=wf_id,
        order_id=o.id,
        proposal=proposal,
        selected_items=[RefundItemRequest(order_item_id=mouse.id, quantity=1)],
    )

    assert len(recorded_calls) == 2
    assert (recorded_calls[0].payment_reference, recorded_calls[0].amount_minor) == (
        p1.provider_reference,
        50000,
    )
    assert (recorded_calls[1].payment_reference, recorded_calls[1].amount_minor) == (
        p2.provider_reference,
        30000,
    )
    assert recorded_calls[0].idempotency_key.endswith(f":p{p1.id}")
    assert recorded_calls[1].idempotency_key.endswith(f":p{p2.id}")
    assert exec_res.executed is True
    assert exec_res.verification_status == VerificationOutcomeStatus.SUCCEEDED
    assert exec_res.amount_minor == 80000
    assert len(exec_res.allocations) == 2

    nodes = SupportWorkflowNodes(
        investigation_agent=object(),  # type: ignore[arg-type]
        policy_agent=object(),  # type: ignore[arg-type]
        resolution_agent=object(),  # type: ignore[arg-type]
        verification_service=ver_svc,
        reconciliation_service=reconcil_svc,
        audit_service=audit,
    )
    state: dict[str, Any] = {
        "thread_id": wf_id,
        "customer_id": c.id,
        "order_id": o.id,
        "selected_refund_items": [{"order_item_id": mouse.id, "quantity": 1}],
        "approval_id": "apr_test_split",
        "proposal_fingerprint": fp,
        "execution_result": exec_res.model_dump(mode="json"),
        "node_sequence": ["execution_node"],
        "errors": [],
    }
    out = await nodes.verification_node(
        state,  # type: ignore[arg-type]
        config={"configurable": {"trusted_customer_context": _ctx(c.id)}},
    )
    assert out["workflow_status"] == WorkflowStatus.COMPLETED.value

    isolated_db_session.refresh(p1)
    isolated_db_session.refresh(p2)
    assert p1.status == PaymentStatus.REFUNDED
    assert p1.refunded_amount_minor == 50000
    assert p2.status == PaymentStatus.PARTIALLY_REFUNDED
    assert p2.refunded_amount_minor == 30000

    txns = list(
        isolated_db_session.scalars(
            select(RefundTransaction).where(RefundTransaction.workflow_id == wf_id)
        ).all()
    )
    assert len(txns) == 2
    assert sorted(t.amount_minor for t in txns) == [30000, 50000]

    item_rows = list(
        isolated_db_session.scalars(
            select(RefundedOrderItem).where(RefundedOrderItem.workflow_id == wf_id)
        ).all()
    )
    assert len(item_rows) == 1
    assert item_rows[0].order_item_id == mouse.id
    assert item_rows[0].quantity == 1
    assert item_rows[0].amount_minor == 80000


@pytest.mark.anyio
async def test_split_payment_partial_timeout_reconciles_confirmed_leg_only(
    isolated_db_session: Session,
) -> None:
    c, o, mouse, p1, p2 = _seed_split_payment_order(
        isolated_db_session, email="split.timeout@example.com"
    )
    repos = create_repository_bundle(isolated_db_session)
    provider = MockPaymentProvider()
    gateway = PaymentIntegrationGateway(provider)
    orig_exec = gateway.execute_authorized_refund
    call_count = 0

    def _timeout_on_second(gw_auth, req: RefundExecutionRequest):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise IntegrationTimeoutError("Second leg timed out.")
        return orig_exec(gw_auth, req)

    gateway.execute_authorized_refund = _timeout_on_second  # type: ignore[method-assign]

    audit = AuditService(isolated_db_session)
    reconcil_svc = RefundReconciliationService(isolated_db_session, audit_service=audit)
    exec_svc = SafeExecutionService(
        payment_gateway=gateway,
        refund_service=RefundCalculationService(repos),
        audit_service=audit,
    )
    proposal = _make_refund_proposal(80000)
    wf_id = "wf_split_fifo_timeout"
    auth, fp = _make_auth(c.id, wf_id, proposal)

    exec_res = exec_svc.execute_refund(
        authorization=auth,
        customer_id=c.id,
        workflow_id=wf_id,
        order_id=o.id,
        proposal=proposal,
        selected_items=[RefundItemRequest(order_item_id=mouse.id, quantity=1)],
    )
    assert exec_res.executed is False
    assert exec_res.verification_status == VerificationOutcomeStatus.UNKNOWN
    assert exec_res.amount_minor == 50000
    assert exec_res.allocations[0].executed is True
    assert exec_res.allocations[1].verification_status == VerificationOutcomeStatus.UNKNOWN

    nodes = SupportWorkflowNodes(
        investigation_agent=object(),  # type: ignore[arg-type]
        policy_agent=object(),  # type: ignore[arg-type]
        resolution_agent=object(),  # type: ignore[arg-type]
        verification_service=OutcomeVerificationService(payment_gateway=gateway),
        reconciliation_service=reconcil_svc,
        audit_service=audit,
    )
    out = await nodes.verification_node(
        {
            "thread_id": wf_id,
            "customer_id": c.id,
            "order_id": o.id,
            "selected_refund_items": [{"order_item_id": mouse.id, "quantity": 1}],
            "approval_id": "apr_test_split",
            "proposal_fingerprint": fp,
            "execution_result": exec_res.model_dump(mode="json"),
            "node_sequence": ["execution_node"],
            "errors": [],
        },  # type: ignore[arg-type]
        config={"configurable": {"trusted_customer_context": _ctx(c.id)}},
    )
    assert out["workflow_status"] == WorkflowStatus.PENDING_VERIFICATION.value

    isolated_db_session.refresh(p1)
    isolated_db_session.refresh(p2)
    assert p1.refunded_amount_minor == 50000
    assert p1.status == PaymentStatus.REFUNDED
    assert p2.refunded_amount_minor == 0
    assert p2.status == PaymentStatus.CAPTURED
    # Item is not marked fully refunded because leg 2 is still unknown
    item_rows = list(
        isolated_db_session.scalars(
            select(RefundedOrderItem).where(RefundedOrderItem.workflow_id == wf_id)
        ).all()
    )
    assert item_rows == []


@pytest.mark.anyio
async def test_per_item_refund_tracking_blocks_repeat_item_refund_and_validates_rejection(
    isolated_db_session: Session,
) -> None:
    c, o, mouse, keyboard, cables, payment = _seed_multi_item_order(
        isolated_db_session, email="multi.item@example.com"
    )
    repos = create_repository_bundle(isolated_db_session)
    audit = AuditService(isolated_db_session)
    reconcil_svc = RefundReconciliationService(isolated_db_session, audit_service=audit)
    refund_svc = RefundCalculationService(repos)

    # Refund Mouse (qty 1) and 1 USB-C Cable (qty 1)
    reconcil_svc.reconcile_refund(
        payment_id=payment.id,
        order_id=o.id,
        customer_id=c.id,
        workflow_id="wf_item_refund_1",
        provider_refund_reference="mock_ref_mi_1",
        idempotency_key="idem_mi_1",
        amount_minor=200000,
        currency="INR",
        verification_status=VerificationOutcomeStatus.SUCCEEDED,
        refunded_items=[
            RefundItemRequest(order_item_id=mouse.id, quantity=1),
            RefundItemRequest(order_item_id=cables.id, quantity=1),
        ],
    )
    # Re-calling record_refunded_items is idempotent
    reconcil_svc.record_refunded_items(
        workflow_id="wf_item_refund_1",
        order_id=o.id,
        customer_id=c.id,
        currency="INR",
        refunded_items=[RefundItemRequest(order_item_id=mouse.id, quantity=1)],
    )

    # Mouse cannot be refunded again even though 300000 INR remains on payment
    with pytest.raises(BusinessRuleViolationError, match="no remaining refundable quantity"):
        refund_svc.propose_refund(
            c.id, o.id, [RefundItemRequest(order_item_id=mouse.id, quantity=1)]
        )

    # USB-C Cable has 2/3 left -> requesting 3 fails, requesting 2 succeeds
    with pytest.raises(BusinessRuleViolationError, match="exceeds remaining refundable quantity"):
        refund_svc.propose_refund(
            c.id, o.id, [RefundItemRequest(order_item_id=cables.id, quantity=3)]
        )
    kb_and_cables = refund_svc.propose_refund(
        c.id,
        o.id,
        [
            RefundItemRequest(order_item_id=keyboard.id, quantity=1),
            RefundItemRequest(order_item_id=cables.id, quantity=2),
        ],
    )
    assert kb_and_cables.proposed_refund_minor == 300000

    # ResolutionAgent validates RETURN_REJECTION specifically for already-refunded Mouse
    class _FakeRejectLLM:
        provider_name = "fake"
        model_name = "fake-model"

        async def generate(self, request):
            raise NotImplementedError

        async def generate_structured(self, messages, schema, *, config=None, max_retries=None):
            from app.llm import StructuredOutputResult

            parsed = schema.model_validate(
                {
                    "resolution_type": "return_rejection",
                    "proposed_action": "Reject repeat refund for Mouse",
                    "explanation": "The Mouse line item was already refunded.",
                    "supporting_facts": [f"Target Order #{o.id}: status=delivered."],
                    "citation_chunk_ids": [101],
                    "rejection_or_escalation_reason": "Mouse item already refunded.",
                }
            )
            return StructuredOutputResult(
                parsed=parsed,
                raw_content=parsed.model_dump_json(),
                model="fake-model",
                provider="fake",
                attempts=1,
            )

    cit = PolicyCitation(
        policy_id="POL-REF-001",
        policy_title="Refund Policy",
        policy_version="1.0.0",
        chunk_id=101,
        section="Balance",
        supporting_text="Already refunded items cannot be refunded twice.",
        source_path="data/policies/refund_policy.md",
    )
    agent = ResolutionAgent(
        _FakeRejectLLM(),
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=refund_svc,
    )
    res = await agent.run(
        ResolutionAgentRequest(
            customer_request="I want a refund for my mouse again.",
            investigation_result=InvestigationAgentResult(
                customer_id=c.id,
                original_request="I want a refund for my mouse again.",
                status=AgentStatus.COMPLETED,
                investigation_summary="Done.",
                verified_facts=[f"Target Order #{o.id}: status=delivered."],
                tools_invoked=["investigate_customer"],
                evidence_references=[
                    ToolInvocationAudit(
                        round_number=0,
                        tool_name="investigate_customer",
                        arguments={"customer_id": c.id, "order_id": o.id},
                        status=ToolStatus.SUCCESS,
                        summary="OK",
                    )
                ],
                customer_facing_response="Checked.",
            ),
            policy_result=PolicyAgentResult(
                status=PolicyAgentStatus.ASSESSED,
                assessments=[
                    PolicyAssessment(
                        policy_id="POL-REF-001",
                        applicable=True,
                        relevant_conditions=["Item not previously refunded"],
                        supporting_evidence=[],
                        contradicting_evidence=["Mouse already refunded."],
                        eligibility_interpretation=PolicyEligibilityInterpretation.INELIGIBLE,
                        explanation="Already refunded.",
                        citations=[cit],
                    )
                ],
                supporting_citations=[cit],
                human_review_recommended=False,
            ),
            order_id=o.id,
            selected_refund_items=[RefundItemRequest(order_item_id=mouse.id, quantity=1)],
        ),
        context=_ctx(c.id),
    )
    assert res.status == ResolutionStatus.VALIDATED
    assert res.error is None
    assert any(r.reason_code == "item_already_refunded" for r in res.deterministic_validations)


@pytest.mark.anyio
async def test_duplicate_pending_refund_workflow_blocked_without_burning_wf_reference(
    isolated_db_session: Session,
) -> None:
    c, o, mouse, _p1, _p2 = _seed_split_payment_order(
        isolated_db_session, email="dup.wf@example.com"
    )
    audit = AuditService(isolated_db_session)
    approval_svc = HumanApprovalService(isolated_db_session, audit_service=audit)
    ref_repo = WorkflowReferenceRepository(isolated_db_session)
    policy_svc = ApprovalPolicyService(
        ApprovalPolicyConfig(
            auto_refund_max_minor=10000,
            mandatory_approval_refund_minor=200000,
            allowed_auto_resolution_types=[ResolutionType.REFUND],
        )
    )

    class _StubInv:
        async def run(self, request, *, context):
            return InvestigationAgentResult(
                customer_id=context.customer_id,
                original_request=request.customer_request,
                status=AgentStatus.COMPLETED,
                investigation_summary="Done.",
                verified_facts=[f"Order #{o.id}: status=delivered."],
                tools_invoked=["investigate_customer"],
                evidence_references=[],
                customer_facing_response="Done.",
            )

    class _StubPol:
        async def run(self, request, **_kwargs):
            return PolicyAgentResult(
                status=PolicyAgentStatus.ASSESSED,
                assessments=[],
                supporting_citations=[],
                human_review_recommended=False,
            )

    class _StubRes:
        async def run(self, request, *, context):
            if not request.selected_refund_items:
                return ResolutionAgentResult(
                    customer_id=context.customer_id,
                    order_id=o.id,
                    status=ResolutionStatus.PROPOSED,
                    proposal=ResolutionProposal(
                        resolution_type=ResolutionType.NO_ACTION,
                        proposed_action="Order delivered.",
                        explanation="Informational response.",
                        validation_status=ResolutionStatus.PROPOSED,
                        human_review_recommended=False,
                    ),
                    human_review_recommended=False,
                )
            return ResolutionAgentResult(
                customer_id=context.customer_id,
                order_id=o.id,
                status=ResolutionStatus.VALIDATED,
                proposal=_make_refund_proposal(80000),
                human_review_recommended=True,
            )

    wf = SupportWorkflowService(
        investigation_agent=_StubInv(),  # type: ignore[arg-type]
        policy_agent=_StubPol(),  # type: ignore[arg-type]
        resolution_agent=_StubRes(),  # type: ignore[arg-type]
        checkpointer=MemorySaver(),
        risk_service=RiskAssessmentService(policy_svc),
        approval_service=approval_svc,
        audit_service=audit,
        workflow_ref_repo=ref_repo,
    )

    first = await wf.start_workflow(
        WorkflowStartRequest(
            customer_request="Refund my mouse please",
            order_id=o.id,
            selected_refund_items=[RefundItemRequest(order_item_id=mouse.id, quantity=1)],
            requested_policy_categories=[PolicyCategory.REFUND],
        ),
        context=_ctx(c.id),
    )
    assert first.workflow_status == WorkflowStatus.AWAITING_APPROVAL
    refs_before = len(
        list(
            isolated_db_session.scalars(
                select(WorkflowReference).where(WorkflowReference.customer_id == c.id)
            ).all()
        )
    )

    with pytest.raises(BusinessRuleViolationError, match=str(first.workflow_reference)):
        await wf.start_workflow(
            WorkflowStartRequest(
                customer_request="Refund my mouse again",
                order_id=o.id,
                selected_refund_items=[RefundItemRequest(order_item_id=mouse.id, quantity=1)],
                requested_policy_categories=[PolicyCategory.REFUND],
            ),
            context=_ctx(c.id),
        )

    refs_after = len(
        list(
            isolated_db_session.scalars(
                select(WorkflowReference).where(WorkflowReference.customer_id == c.id)
            ).all()
        )
    )
    assert refs_after == refs_before

    # Non-refund informational request for the same order is still allowed
    info_wf = await wf.start_workflow(
        WorkflowStartRequest(
            customer_request="Where is my order status?",
            order_id=o.id,
        ),
        context=_ctx(c.id),
    )
    assert info_wf.workflow_status == WorkflowStatus.COMPLETED

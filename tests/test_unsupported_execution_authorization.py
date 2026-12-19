from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agents import (
    AgentStatus,
    InvestigationAgentResult,
    PolicyAgentResult,
    PolicyAgentStatus,
    PolicyAssessment,
    PolicyCitation,
    PolicyEligibilityInterpretation,
    ResolutionAgentResult,
    ResolutionProposal,
    ResolutionStatus,
    ResolutionType,
)
from app.agents.resolution_agent_schemas import DeterministicValidationRecord
from app.db.models import (
    ApprovalRequest,
    ApprovalStatus,
    Customer,
    EscalationCase,
    EscalationStatus,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
    RefundTransaction,
)
from app.integrations import (
    EXECUTABLE_RESOLUTION_TYPES,
    WORKFLOW_EXECUTABLE_RESOLUTION_TYPES,
    ExecutionAuthorization,
    MockPaymentProvider,
    MockShippingProvider,
    PaymentIntegrationGateway,
    PickupAddress,
    ShippingIntegrationGateway,
    issue_execution_authorization,
)
from app.integrations.execution_authorization import _EXECUTION_AUTH_TOKEN
from app.schemas import RefundItemRequest
from app.schemas.risk_approval import (
    ApprovalPolicyConfig,
    RiskAssessmentResult,
    RiskLevel,
    RiskReasonCode,
    TrustedReviewerContext,
    VerificationOutcomeStatus,
    create_trusted_reviewer_context,
)
from app.services import (
    ApprovalPolicyService,
    AuditService,
    BusinessRuleViolationError,
    EscalationService,
    HumanApprovalService,
    OutcomeVerificationService,
    OwnershipError,
    RefundCalculationService,
    RiskAssessmentService,
    SafeExecutionService,
    compute_proposal_fingerprint,
    create_repository_bundle,
)
from app.tools import create_trusted_customer_context
from app.workflows import (
    SupportWorkflowService,
    WorkflowStage,
    WorkflowStartRequest,
    WorkflowStatus,
    open_sqlite_checkpointer,
)
from app.workflows.nodes import SupportWorkflowNodes

NON_EXECUTABLE_TYPES = [
    ResolutionType.RETURN_REJECTION,
    ResolutionType.CANCELLATION,
    ResolutionType.REQUEST_INFORMATION,
    ResolutionType.ESCALATION,
    ResolutionType.NO_ACTION,
]


def _ctx(customer_id: int):
    return create_trusted_customer_context(
        customer_id, auth_source="test", authenticated=True
    )


def _reviewer(reviewer_id: str = "rev_security_01") -> TrustedReviewerContext:
    return create_trusted_reviewer_context(
        reviewer_id, auth_source="sso_reviewer", authenticated=True
    )


def _seed_order(session: Session, *, amount_minor: int, payment_ref: str):
    now = datetime.now(UTC)
    customer = Customer(name="Auth Test User", email=f"{payment_ref}@example.com")
    order = Order(
        customer=customer,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=amount_minor,
        delivered_at=now - timedelta(days=3),
    )
    item = OrderItem(
        order=order,
        product_id="SKU-AUTH-1",
        product_name="Test Product",
        quantity=1,
        unit_price_minor=amount_minor,
    )
    payment = Payment(
        order=order,
        provider_reference=payment_ref,
        status=PaymentStatus.CAPTURED,
        amount_minor=amount_minor,
        currency="INR",
    )
    session.add_all([customer, order, item, payment])
    session.flush()
    return customer, order, item, payment


def _proposal(
    res_type: ResolutionType,
    *,
    amount_minor: int | None = None,
    currency: str | None = None,
) -> ResolutionProposal:
    return ResolutionProposal(
        resolution_type=res_type,
        proposed_action=f"Proposed action for {res_type.value}",
        explanation=f"Deterministic explanation for {res_type.value}",
        estimated_refund_minor=amount_minor,
        currency=currency,
        applicable_policy_ids=["POL-RET-001"],
        applicable_policy_versions=["1.0.0"],
        validation_status=ResolutionStatus.VALIDATED,
        human_review_recommended=True,
        executed=False,
        approved=False,
    )


def _risk(*, human_approval_required: bool = True, auto_allowed: bool = False) -> RiskAssessmentResult:
    if human_approval_required:
        return RiskAssessmentResult(
            risk_level=RiskLevel.MEDIUM,
            reason_codes=[RiskReasonCode.UNSUPPORTED_AUTO_ACTION_TYPE],
            risk_factors=["Requires human approval."],
            automatic_execution_allowed=False,
            human_approval_required=True,
            explanation="Human approval required.",
        )
    return RiskAssessmentResult(
        risk_level=RiskLevel.LOW,
        reason_codes=[RiskReasonCode.ELIGIBLE_LOW_RISK],
        risk_factors=["Low risk."],
        automatic_execution_allowed=auto_allowed,
        human_approval_required=False,
        explanation="Low risk.",
    )


class _SpyPaymentGateway(PaymentIntegrationGateway):
    def __init__(self, provider: MockPaymentProvider) -> None:
        super().__init__(provider)
        self.execute_calls = 0

    def execute_authorized_refund(self, authorization, request):  # type: ignore[override]
        self.execute_calls += 1
        return super().execute_authorized_refund(authorization, request)


class _SpyShippingGateway(ShippingIntegrationGateway):
    def __init__(self, provider: MockShippingProvider) -> None:
        super().__init__(provider)
        self.pickup_calls = 0

    def create_authorized_return_pickup(self, authorization, request):  # type: ignore[override]
        self.pickup_calls += 1
        return super().create_authorized_return_pickup(authorization, request)


class _StubInv:
    def __init__(self, customer_id: int) -> None:
        self._cid = customer_id

    async def run(self, request, *, context=None) -> InvestigationAgentResult:
        return InvestigationAgentResult(
            customer_id=self._cid,
            original_request=request.customer_request,
            status=AgentStatus.COMPLETED,
            investigation_summary="Order delivered 3 days ago.",
            verified_facts=["Order delivered 3 days ago."],
            tools_invoked=["investigate_customer"],
            evidence_references=[],
            customer_facing_response="Verified.",
        )


class _StubPol:
    async def run(self, request) -> PolicyAgentResult:
        cit = PolicyCitation(
            policy_id="POL-RET-001",
            policy_title="Return Policy",
            policy_version="1.0.0",
            chunk_id=1,
            section="Eligibility",
            supporting_text="30 calendar days from delivery.",
        )
        return PolicyAgentResult(
            status=PolicyAgentStatus.ASSESSED,
            assessments=[
                PolicyAssessment(
                    policy_id="POL-RET-001",
                    applicable=True,
                    relevant_conditions=["Active return check"],
                    supporting_evidence=["Active return exists"],
                    eligibility_interpretation=PolicyEligibilityInterpretation.INELIGIBLE,
                    explanation="Assessed.",
                    citations=[cit],
                )
            ],
            supporting_citations=[cit],
        )


class _StubRes:
    def __init__(
        self,
        customer_id: int,
        order_id: int,
        proposal: ResolutionProposal,
    ) -> None:
        self._cid = customer_id
        self._oid = order_id
        self._proposal = proposal

    async def run(self, request, *, context=None) -> ResolutionAgentResult:
        return ResolutionAgentResult(
            customer_id=self._cid,
            order_id=self._oid,
            status=ResolutionStatus.VALIDATED,
            proposal=self._proposal,
            deterministic_validations=[
                DeterministicValidationRecord(
                    validator_name="StubValidator",
                    passed=True,
                    reason_code="validated",
                    message="OK",
                )
            ],
            human_review_recommended=self._proposal.human_review_recommended,
        )


def _policy_service() -> ApprovalPolicyService:
    return ApprovalPolicyService(
        ApprovalPolicyConfig(
            auto_refund_max_minor=50000,
            mandatory_approval_refund_minor=200000,
            allowed_auto_resolution_types=[ResolutionType.REFUND],
        )
    )


def test_allowlists_match_supported_execution_paths() -> None:
    assert EXECUTABLE_RESOLUTION_TYPES == frozenset(
        {ResolutionType.REFUND, ResolutionType.REPLACEMENT}
    )
    assert WORKFLOW_EXECUTABLE_RESOLUTION_TYPES == frozenset({ResolutionType.REFUND})


@pytest.mark.parametrize("res_type", NON_EXECUTABLE_TYPES)
def test_issue_and_validate_authorization_reject_unsupported_types(
    res_type: ResolutionType,
) -> None:
    risk = _risk(human_approval_required=True)
    with pytest.raises(BusinessRuleViolationError, match="not eligible for ExecutionAuthorization"):
        issue_execution_authorization(
            customer_id=1,
            workflow_id="wf_unsup",
            proposal_fingerprint="fp_unsup",
            action_type=res_type,
            amount_minor=None,
            currency=None,
            risk_assessment=risk,
            approval_id="apr_1",
        )

    manually_constructed = ExecutionAuthorization(
        customer_id=1,
        workflow_id="wf_unsup",
        proposal_fingerprint="fp_unsup",
        action_type=res_type,
        amount_minor=None,
        currency=None,
        risk_assessment=risk,
        approval_id="apr_1",
        expires_at=datetime.now(UTC) + timedelta(minutes=10),
        _authorized=True,
        _token=_EXECUTION_AUTH_TOKEN,
    )
    assert manually_constructed.is_valid() is False
    with pytest.raises(BusinessRuleViolationError, match="not eligible for ExecutionAuthorization"):
        manually_constructed.consume()


@pytest.mark.parametrize("res_type", NON_EXECUTABLE_TYPES)
def test_authorize_from_approved_record_blocks_unsupported_without_consuming(
    isolated_db_session: Session,
    res_type: ResolutionType,
) -> None:
    customer = Customer(name="NonExec User", email=f"nonexec.{res_type.value}@example.com")
    isolated_db_session.add(customer)
    isolated_db_session.flush()

    audit = AuditService(isolated_db_session)
    approval_svc = HumanApprovalService(isolated_db_session, audit_service=audit)
    prop = _proposal(res_type)
    wf_id = f"wf_nonexec_{res_type.value}"
    fp = compute_proposal_fingerprint(prop, customer_id=customer.id, workflow_id=wf_id)

    req = approval_svc.submit_for_approval(
        workflow_id=wf_id,
        customer_id=customer.id,
        proposal=prop,
        risk_assessment=_risk(),
        requester_id=f"customer:{customer.id}",
    )
    approved = approval_svc.approve(
        req.approval_id,
        reviewer=_reviewer(),
        customer_id=customer.id,
        workflow_id=wf_id,
        expected_fingerprint=fp,
    )
    assert approved.status == ApprovalStatus.APPROVED

    with pytest.raises(BusinessRuleViolationError, match="not eligible for execution authorization"):
        approval_svc.authorize_from_approved_record(
            req.approval_id,
            customer_id=customer.id,
            workflow_id=wf_id,
            proposal=prop,
            risk_assessment=_risk(),
        )

    persisted = isolated_db_session.scalar(
        select(ApprovalRequest).where(ApprovalRequest.approval_id == req.approval_id)
    )
    assert persisted is not None
    assert persisted.status == ApprovalStatus.APPROVED
    assert persisted.consumed_at is None

    events = audit.list_events_for_workflow(wf_id, customer.id)
    assert [e.event_type for e in events] == ["approval_requested", "approval_granted"]
    assert "execution_authorization_issued" not in [e.event_type for e in events]


def test_authorize_from_approved_record_rejects_record_resolution_type_mismatch(
    isolated_db_session: Session,
) -> None:
    customer = Customer(name="Mismatch User", email="mismatch.auth@example.com")
    isolated_db_session.add(customer)
    isolated_db_session.flush()

    audit = AuditService(isolated_db_session)
    approval_svc = HumanApprovalService(isolated_db_session, audit_service=audit)
    refund_prop = _proposal(ResolutionType.REFUND, amount_minor=10000, currency="INR")
    wf_id = "wf_type_mismatch"
    fp = compute_proposal_fingerprint(refund_prop, customer_id=customer.id, workflow_id=wf_id)

    req = approval_svc.submit_for_approval(
        workflow_id=wf_id,
        customer_id=customer.id,
        proposal=refund_prop,
        risk_assessment=_risk(),
        requester_id=f"customer:{customer.id}",
    )
    approval_svc.approve(
        req.approval_id,
        reviewer=_reviewer(),
        customer_id=customer.id,
        workflow_id=wf_id,
        expected_fingerprint=fp,
    )

    persisted = isolated_db_session.scalar(
        select(ApprovalRequest).where(ApprovalRequest.approval_id == req.approval_id)
    )
    assert persisted is not None
    persisted.resolution_type = ResolutionType.RETURN_REJECTION.value
    isolated_db_session.flush()

    with pytest.raises(BusinessRuleViolationError, match="not eligible for execution authorization"):
        approval_svc.authorize_from_approved_record(
            req.approval_id,
            customer_id=customer.id,
            workflow_id=wf_id,
            proposal=refund_prop,
            risk_assessment=_risk(),
        )
    assert persisted.consumed_at is None
    events = audit.list_events_for_workflow(wf_id, customer.id)
    assert "execution_authorization_issued" not in [e.event_type for e in events]


@pytest.mark.anyio
async def test_approved_return_rejection_workflow_completes_without_execution(
    isolated_db_session: Session, tmp_path: Path
) -> None:
    customer, order, item, _payment = _seed_order(
        isolated_db_session, amount_minor=150000, payment_ref="pay_ret_rej_01"
    )
    repos = create_repository_bundle(isolated_db_session)
    pay_gw = _SpyPaymentGateway(MockPaymentProvider())
    ship_gw = _SpyShippingGateway(MockShippingProvider())
    audit = AuditService(isolated_db_session)
    approval_svc = HumanApprovalService(isolated_db_session, audit_service=audit)
    escalation_svc = EscalationService(isolated_db_session, audit_service=audit)
    exec_svc = SafeExecutionService(
        payment_gateway=pay_gw,
        shipping_gateway=ship_gw,
        refund_service=RefundCalculationService(repos),
        audit_service=audit,
    )

    proposal = _proposal(ResolutionType.RETURN_REJECTION)
    async with open_sqlite_checkpointer(tmp_path / "wf_ret_rej.db") as saver:
        wf = SupportWorkflowService(
            investigation_agent=_StubInv(customer.id),  # type: ignore[arg-type]
            policy_agent=_StubPol(),  # type: ignore[arg-type]
            resolution_agent=_StubRes(customer.id, order.id, proposal),  # type: ignore[arg-type]
            checkpointer=saver,
            risk_service=RiskAssessmentService(_policy_service()),
            approval_service=approval_svc,
            execution_service=exec_svc,
            verification_service=OutcomeVerificationService(payment_gateway=pay_gw),
            audit_service=audit,
            escalation_service=escalation_svc,
        )

        paused = await wf.start_workflow(
            WorkflowStartRequest(
                customer_request="Request return on my order",
                order_id=order.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
            ),
            context=_ctx(customer.id),
        )
        assert paused.workflow_status == WorkflowStatus.AWAITING_APPROVAL
        assert paused.approval_id is not None
        assert paused.risk_assessment is not None
        assert paused.risk_assessment.risk_level == RiskLevel.MEDIUM
        assert RiskReasonCode.UNSUPPORTED_AUTO_ACTION_TYPE in paused.risk_assessment.reason_codes

        resumed = await wf.approve_workflow_and_resume(
            paused.thread_id,
            reviewer=_reviewer("rev_ret_rej"),
            context=_ctx(customer.id),
            comments="Proposal reviewed and approved for specialist rejection handling.",
        )

        # An approved rejection is a final business decision: it completes without any
        # ExecutionAuthorization, payment/shipping call, or specialist escalation.
        assert resumed.workflow_status == WorkflowStatus.COMPLETED
        assert resumed.current_stage == WorkflowStage.COMPLETED
        assert resumed.approval_status == ApprovalStatus.APPROVED
        assert resumed.execution_result is None
        assert resumed.verification_result is None
        assert not any(err.code == "unsupported_execution_action" for err in resumed.errors)
        assert resumed.escalation_reason is None
        assert resumed.completion_metadata["outcome"] == "return_rejection_finalized"
        assert resumed.completion_metadata["executed"] is False
        assert resumed.completion_metadata["customer_explanation"]
        assert resumed.completion_metadata["policy_ids"] == ["POL-RET-001"]

        # Customer API exposes only the allowlisted outcome + readable explanation.
        from app.schemas.customer_api import to_customer_workflow_detail

        detail = to_customer_workflow_detail(resumed)
        assert detail.workflow_status == WorkflowStatus.COMPLETED
        assert detail.final_outcome == "return_rejection_finalized"
        assert detail.final_outcome_explanation
        assert paused.approval_id not in detail.model_dump_json()

        assert pay_gw.execute_calls == 0
        assert ship_gw.pickup_calls == 0

        apr_row = isolated_db_session.scalar(
            select(ApprovalRequest).where(ApprovalRequest.approval_id == paused.approval_id)
        )
        assert apr_row is not None
        assert apr_row.status == ApprovalStatus.APPROVED
        assert apr_row.consumed_at is not None  # single-use decision

        events = audit.list_events_for_workflow(paused.thread_id, customer.id)
        event_types = [e.event_type for e in events]
        assert event_types == [
            "risk_assessed",
            "approval_requested",
            "approval_granted",
            "return_rejection_finalized",
            "workflow_resumed",
        ]
        assert "execution_authorization_issued" not in event_types
        assert "execution_attempted" not in event_types
        assert "execution_outcome" not in event_types

        def _escalation_count() -> int:
            return len(
                list(
                    isolated_db_session.scalars(
                        select(EscalationCase).where(
                            EscalationCase.workflow_id == paused.thread_id
                        )
                    ).all()
                )
            )

        assert _escalation_count() == 0
        assert (
            isolated_db_session.scalar(
                select(func.count(RefundTransaction.id)).where(
                    RefundTransaction.workflow_id == paused.thread_id
                )
            )
            == 0
        )

        # Repeated approval attempt must fail closed without execution or escalation
        with pytest.raises(BusinessRuleViolationError, match="status 'approved'"):
            await wf.approve_workflow_and_resume(
                paused.thread_id,
                reviewer=_reviewer("rev_ret_rej_2"),
                context=_ctx(customer.id),
            )
        assert pay_gw.execute_calls == 0
        assert ship_gw.pickup_calls == 0
        assert _escalation_count() == 0


@pytest.mark.anyio
async def test_execution_node_blocks_low_risk_unsupported_action_without_auto_auth(
    isolated_db_session: Session,
) -> None:
    customer, order, _item, _payment = _seed_order(
        isolated_db_session, amount_minor=20000, payment_ref="pay_low_unsup"
    )
    pay_gw = _SpyPaymentGateway(MockPaymentProvider())
    ship_gw = _SpyShippingGateway(MockShippingProvider())
    repos = create_repository_bundle(isolated_db_session)
    exec_svc = SafeExecutionService(
        payment_gateway=pay_gw,
        shipping_gateway=ship_gw,
        refund_service=RefundCalculationService(repos),
    )
    proposal = _proposal(ResolutionType.RETURN_REJECTION)
    nodes = SupportWorkflowNodes(
        investigation_agent=_StubInv(customer.id),  # type: ignore[arg-type]
        policy_agent=_StubPol(),  # type: ignore[arg-type]
        resolution_agent=_StubRes(customer.id, order.id, proposal),  # type: ignore[arg-type]
        execution_service=exec_svc,
    )

    state: dict[str, Any] = {
        "thread_id": "wf_low_unsup_direct",
        "customer_id": customer.id,
        "order_id": order.id,
        "node_sequence": [],
        "errors": [],
        "resolution_result": ResolutionAgentResult(
            customer_id=customer.id,
            order_id=order.id,
            status=ResolutionStatus.VALIDATED,
            proposal=proposal,
        ).model_dump(mode="json"),
        # Deliberately tampered LOW-risk assessment to verify defense in depth
        "risk_assessment": _risk(
            human_approval_required=False, auto_allowed=True
        ).model_dump(mode="json"),
        "approval_id": None,
        "approval_status": None,
    }
    out = await nodes.execution_node(
        state,  # type: ignore[arg-type]
        config={"configurable": {"trusted_customer_context": _ctx(customer.id)}},
    )
    assert out["workflow_status"] == WorkflowStatus.ESCALATED.value
    assert out["current_stage"] == WorkflowStage.ESCALATION.value
    assert "return_rejection" in out["escalation_reason"]
    assert out["errors"][0]["code"] == "unsupported_execution_action"
    assert pay_gw.execute_calls == 0
    assert ship_gw.pickup_calls == 0

    # escalation_node derives specific category and reason even if escalation_reason is cleared
    esc_out = await nodes.escalation_node(
        {
            "thread_id": "wf_low_unsup_direct",
            "node_sequence": out["node_sequence"],
            "errors": out["errors"],
            "resolution_result": state["resolution_result"],
            "escalation_reason": None,
        },  # type: ignore[arg-type]
        config={},
    )
    assert esc_out["workflow_status"] == WorkflowStatus.ESCALATED.value
    assert "return_rejection" in esc_out["escalation_reason"]
    assert nodes._derive_escalation_category(
        {
            "errors": out["errors"],
            "resolution_result": state["resolution_result"],
        }  # type: ignore[arg-type]
    ) == "unsupported_execution_action"


@pytest.mark.anyio
async def test_supported_refund_workflow_still_authorizes_executes_and_blocks_reuse(
    isolated_db_session: Session, tmp_path: Path
) -> None:
    customer, order, item, _payment = _seed_order(
        isolated_db_session, amount_minor=150000, payment_ref="pay_refund_ok_01"
    )
    repos = create_repository_bundle(isolated_db_session)
    pay_gw = _SpyPaymentGateway(MockPaymentProvider())
    audit = AuditService(isolated_db_session)
    approval_svc = HumanApprovalService(isolated_db_session, audit_service=audit)
    exec_svc = SafeExecutionService(
        payment_gateway=pay_gw,
        refund_service=RefundCalculationService(repos),
        audit_service=audit,
    )
    refund_prop = _proposal(ResolutionType.REFUND, amount_minor=150000, currency="INR")

    async with open_sqlite_checkpointer(tmp_path / "wf_refund_ok.db") as saver:
        wf = SupportWorkflowService(
            investigation_agent=_StubInv(customer.id),  # type: ignore[arg-type]
            policy_agent=_StubPol(),  # type: ignore[arg-type]
            resolution_agent=_StubRes(customer.id, order.id, refund_prop),  # type: ignore[arg-type]
            checkpointer=saver,
            risk_service=RiskAssessmentService(_policy_service()),
            approval_service=approval_svc,
            execution_service=exec_svc,
            verification_service=OutcomeVerificationService(payment_gateway=pay_gw),
            audit_service=audit,
        )

        paused = await wf.start_workflow(
            WorkflowStartRequest(
                customer_request="Please refund my order",
                order_id=order.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
            ),
            context=_ctx(customer.id),
        )
        assert paused.workflow_status == WorkflowStatus.AWAITING_APPROVAL
        assert paused.approval_id is not None

        resumed = await wf.approve_workflow_and_resume(
            paused.thread_id,
            reviewer=_reviewer("rev_refund_ok"),
            context=_ctx(customer.id),
        )
        assert resumed.workflow_status == WorkflowStatus.COMPLETED
        assert resumed.approval_status == ApprovalStatus.APPROVED
        assert resumed.execution_result is not None
        assert resumed.execution_result.executed is True
        assert resumed.verification_result is not None
        assert resumed.verification_result.status == VerificationOutcomeStatus.SUCCEEDED
        assert pay_gw.execute_calls == 1

        apr_row = isolated_db_session.scalar(
            select(ApprovalRequest).where(ApprovalRequest.approval_id == paused.approval_id)
        )
        assert apr_row is not None
        assert apr_row.consumed_at is not None

        events = [e.event_type for e in audit.list_events_for_workflow(paused.thread_id, customer.id)]
        assert "execution_authorization_issued" in events
        assert "execution_attempted" in events
        assert "execution_outcome" in events

        # Repeated resume and direct reuse must fail closed without calling provider again
        with pytest.raises(BusinessRuleViolationError):
            await wf.approve_workflow_and_resume(
                paused.thread_id,
                reviewer=_reviewer("rev_refund_2"),
                context=_ctx(customer.id),
            )
        assert resumed.risk_assessment is not None
        with pytest.raises(BusinessRuleViolationError, match="consumed"):
            approval_svc.authorize_from_approved_record(
                paused.approval_id,
                customer_id=customer.id,
                workflow_id=paused.thread_id,
                proposal=refund_prop,
                risk_assessment=resumed.risk_assessment,
            )
        assert pay_gw.execute_calls == 1


@pytest.mark.anyio
async def test_replacement_direct_authorized_but_workflow_graph_escalates_without_auth(
    isolated_db_session: Session, tmp_path: Path
) -> None:
    customer, order, item, _payment = _seed_order(
        isolated_db_session, amount_minor=150000, payment_ref="pay_rep_split_01"
    )
    repos = create_repository_bundle(isolated_db_session)
    pay_gw = _SpyPaymentGateway(MockPaymentProvider())
    ship_gw = _SpyShippingGateway(MockShippingProvider())
    audit = AuditService(isolated_db_session)
    approval_svc = HumanApprovalService(isolated_db_session, audit_service=audit)
    escalation_svc = EscalationService(isolated_db_session, audit_service=audit)
    exec_svc = SafeExecutionService(
        payment_gateway=pay_gw,
        shipping_gateway=ship_gw,
        refund_service=RefundCalculationService(repos),
        audit_service=audit,
    )
    rep_prop = _proposal(ResolutionType.REPLACEMENT)

    # 1. Automated workflow graph does not implement shipping execution -> no auth, escalates
    async with open_sqlite_checkpointer(tmp_path / "wf_rep.db") as saver:
        wf = SupportWorkflowService(
            investigation_agent=_StubInv(customer.id),  # type: ignore[arg-type]
            policy_agent=_StubPol(),  # type: ignore[arg-type]
            resolution_agent=_StubRes(customer.id, order.id, rep_prop),  # type: ignore[arg-type]
            checkpointer=saver,
            risk_service=RiskAssessmentService(_policy_service()),
            approval_service=approval_svc,
            execution_service=exec_svc,
            audit_service=audit,
            escalation_service=escalation_svc,
        )
        paused = await wf.start_workflow(
            WorkflowStartRequest(
                customer_request="Please replace my damaged order",
                order_id=order.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
            ),
            context=_ctx(customer.id),
        )
        assert paused.approval_id is not None
        resumed = await wf.approve_workflow_and_resume(
            paused.thread_id, reviewer=_reviewer("rev_rep_wf"), context=_ctx(customer.id)
        )
        assert resumed.workflow_status == WorkflowStatus.ESCALATED
        assert pay_gw.execute_calls == 0
        assert ship_gw.pickup_calls == 0
        wf_events = [e.event_type for e in audit.list_events_for_workflow(paused.thread_id, customer.id)]
        assert "execution_authorization_issued" not in wf_events

    # 2. Direct replacement execution path remains supported with mandatory human approval
    direct_wf_id = "wf_rep_direct"
    fp = compute_proposal_fingerprint(rep_prop, customer_id=customer.id, workflow_id=direct_wf_id)
    req = approval_svc.submit_for_approval(
        workflow_id=direct_wf_id,
        customer_id=customer.id,
        proposal=rep_prop,
        risk_assessment=_risk(),
        requester_id=f"customer:{customer.id}",
    )
    approval_svc.approve(
        req.approval_id,
        reviewer=_reviewer("rev_rep_direct"),
        customer_id=customer.id,
        workflow_id=direct_wf_id,
        expected_fingerprint=fp,
    )
    auth = approval_svc.authorize_from_approved_record(
        req.approval_id,
        customer_id=customer.id,
        workflow_id=direct_wf_id,
        proposal=rep_prop,
        risk_assessment=_risk(),
    )
    assert auth.is_valid() is True
    rep_res = exec_svc.execute_replacement_pickup(
        authorization=auth,
        customer_id=customer.id,
        workflow_id=direct_wf_id,
        order_id=order.id,
        proposal=rep_prop,
        pickup_address=PickupAddress(
            recipient_name="Auth Test User",
            street="100 MG Rd",
            city="Bengaluru",
            state="KA",
            postal_code="560001",
            country_code="IN",
        ),
    )
    assert rep_res.executed is True
    assert ship_gw.pickup_calls == 1


def test_expired_invalid_tampered_and_sod_protections_remain_intact(
    isolated_db_session: Session,
) -> None:
    c1 = Customer(name="Bind One", email="bind.one@example.com")
    c2 = Customer(name="Bind Two", email="bind.two@example.com")
    isolated_db_session.add_all([c1, c2])
    isolated_db_session.flush()

    audit = AuditService(isolated_db_session)
    approval_svc = HumanApprovalService(isolated_db_session, audit_service=audit)
    refund_prop = _proposal(ResolutionType.REFUND, amount_minor=50000, currency="INR")
    wf_id = "wf_bindings_01"
    fp = compute_proposal_fingerprint(refund_prop, customer_id=c1.id, workflow_id=wf_id)

    req = approval_svc.submit_for_approval(
        workflow_id=wf_id,
        customer_id=c1.id,
        proposal=refund_prop,
        risk_assessment=_risk(),
        requester_id="requester_alice",
    )

    # Separation of duties
    with pytest.raises(BusinessRuleViolationError, match="Separation of duties"):
        approval_svc.approve(
            req.approval_id,
            reviewer=_reviewer("requester_alice"),
            customer_id=c1.id,
            workflow_id=wf_id,
            expected_fingerprint=fp,
        )

    # Forged reviewer rejected
    forged = TrustedReviewerContext(
        reviewer_id="rev_forged", auth_source="forged", _is_authenticated=True
    )
    with pytest.raises(OwnershipError):
        approval_svc.approve(
            req.approval_id,
            reviewer=forged,
            customer_id=c1.id,
            workflow_id=wf_id,
            expected_fingerprint=fp,
        )

    # Cross-customer & cross-workflow rejected
    with pytest.raises(OwnershipError):
        approval_svc.approve(
            req.approval_id,
            reviewer=_reviewer("rev_bob"),
            customer_id=c2.id,
            workflow_id=wf_id,
            expected_fingerprint=fp,
        )
    with pytest.raises(OwnershipError):
        approval_svc.approve(
            req.approval_id,
            reviewer=_reviewer("rev_bob"),
            customer_id=c1.id,
            workflow_id="wf_other",
            expected_fingerprint=fp,
        )

    # Tampered amount/currency fingerprint rejected
    tampered_amount_fp = compute_proposal_fingerprint(
        _proposal(ResolutionType.REFUND, amount_minor=50001, currency="INR"),
        customer_id=c1.id,
        workflow_id=wf_id,
    )
    tampered_currency_fp = compute_proposal_fingerprint(
        _proposal(ResolutionType.REFUND, amount_minor=50000, currency="USD"),
        customer_id=c1.id,
        workflow_id=wf_id,
    )
    with pytest.raises(BusinessRuleViolationError, match="fingerprint mismatch"):
        approval_svc.approve(
            req.approval_id,
            reviewer=_reviewer("rev_bob"),
            customer_id=c1.id,
            workflow_id=wf_id,
            expected_fingerprint=tampered_amount_fp,
        )
    with pytest.raises(BusinessRuleViolationError, match="fingerprint mismatch"):
        approval_svc.approve(
            req.approval_id,
            reviewer=_reviewer("rev_bob"),
            customer_id=c1.id,
            workflow_id=wf_id,
            expected_fingerprint=tampered_currency_fp,
        )

    # Expired approved record fails closed without consuming
    past = datetime.now(UTC) - timedelta(hours=30)
    exp_wf_id = "wf_exp_approved"
    exp_fp = compute_proposal_fingerprint(refund_prop, customer_id=c1.id, workflow_id=exp_wf_id)
    exp_req = approval_svc.submit_for_approval(
        workflow_id=exp_wf_id,
        customer_id=c1.id,
        proposal=refund_prop,
        risk_assessment=_risk(),
        requester_id=f"customer:{c1.id}",
        now=past,
    )
    approval_svc.approve(
        exp_req.approval_id,
        reviewer=_reviewer("rev_bob"),
        customer_id=c1.id,
        workflow_id=exp_wf_id,
        expected_fingerprint=exp_fp,
        now=past + timedelta(minutes=5),
    )
    with pytest.raises(BusinessRuleViolationError, match="expired"):
        approval_svc.authorize_from_approved_record(
            exp_req.approval_id,
            customer_id=c1.id,
            workflow_id=exp_wf_id,
            proposal=refund_prop,
            risk_assessment=_risk(),
            now=datetime.now(UTC),
        )
    exp_row = isolated_db_session.scalar(
        select(ApprovalRequest).where(ApprovalRequest.approval_id == exp_req.approval_id)
    )
    assert exp_row is not None
    assert exp_row.status == ApprovalStatus.EXPIRED
    assert exp_row.consumed_at is None

from __future__ import annotations

import sqlite3
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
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
    ApprovalStatus,
    Customer,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
)
from app.db.session import SessionLocal, engine
from app.integrations import (
    MockPaymentProvider,
    PaymentIntegrationGateway,
)
from app.schemas import RefundItemRequest
from app.schemas.risk_approval import (
    ApprovalPolicyConfig,
    RiskLevel,
    VerificationOutcomeStatus,
    create_trusted_reviewer_context,
)
from app.services import (
    ApprovalPolicyService,
    AuditService,
    HumanApprovalService,
    OutcomeVerificationService,
    OwnershipError,
    RefundCalculationService,
    RiskAssessmentService,
    SafeExecutionService,
    create_repository_bundle,
)
from app.tools import create_trusted_customer_context
from app.workflows import (
    SupportWorkflowService,
    WorkflowStartRequest,
    WorkflowStatus,
    open_sqlite_checkpointer,
)


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


def _ctx(cid: int):
    return create_trusted_customer_context(cid, auth_source="test", authenticated=True)


def _reviewer(rid: str = "sup_1"):
    return create_trusted_reviewer_context(
        rid, auth_source="sso_reviewer", authenticated=True
    )


def _seed_order(session: Session, *, amount_minor: int, payment_ref: str):
    now = datetime.now(UTC)
    c = Customer(name="T8 WF User", email=f"{payment_ref}@example.com")
    o = Order(
        customer=c,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=amount_minor,
        delivered_at=now - timedelta(days=4),
    )
    item = OrderItem(
        order=o,
        product_id="SKU-T8-1",
        product_name="Device",
        quantity=1,
        unit_price_minor=amount_minor,
    )
    p = Payment(
        order=o,
        provider_reference=payment_ref,
        status=PaymentStatus.CAPTURED,
        amount_minor=amount_minor,
        currency="INR",
    )
    session.add_all([c, o, item, p])
    session.flush()
    return c, o, item, p


class _StubInv:
    def __init__(self, cid: int) -> None:
        self._cid = cid

    async def run(self, request, *, context=None) -> InvestigationAgentResult:
        return InvestigationAgentResult(
            customer_id=self._cid,
            original_request=request.customer_request,
            status=AgentStatus.COMPLETED,
            investigation_summary="Order delivered 4 days ago.",
            verified_facts=["Order delivered 4 days ago."],
            tools_invoked=["get_order_details"],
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
                    relevant_conditions=["30 days"],
                    supporting_evidence=["4 days ago"],
                    eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                    explanation="Eligible.",
                    citations=[cit],
                )
            ],
            supporting_citations=[cit],
        )


class _StubRes:
    def __init__(self, cid: int, oid: int, amount_minor: int) -> None:
        self._cid = cid
        self._oid = oid
        self._amount = amount_minor

    async def run(self, request, *, context=None) -> ResolutionAgentResult:
        return ResolutionAgentResult(
            customer_id=self._cid,
            order_id=self._oid,
            status=ResolutionStatus.VALIDATED,
            proposal=ResolutionProposal(
                resolution_type=ResolutionType.REFUND,
                proposed_action="Propose refund",
                explanation="Within 30-day window",
                estimated_refund_minor=self._amount,
                currency="INR",
                validation_status=ResolutionStatus.VALIDATED,
                human_review_recommended=False,
                executed=False,
                approved=False,
            ),
            deterministic_validations=[
                DeterministicValidationRecord(
                    validator_name="RefundCalculationService",
                    passed=True,
                    reason_code="proposed",
                    message="OK",
                )
            ],
            human_review_recommended=False,
        )


@pytest.mark.anyio
async def test_t8_low_risk_auto_executes_and_verifies_with_audit(
    db_session: Session, tmp_path: Path
) -> None:
    c, o, item, _p = _seed_order(db_session, amount_minor=30000, payment_ref="pay_t8_low")
    repos = create_repository_bundle(db_session)
    pay_provider = MockPaymentProvider()
    pay_gw = PaymentIntegrationGateway(pay_provider)
    audit = AuditService(db_session)
    policy_svc = ApprovalPolicyService(
        ApprovalPolicyConfig(
            auto_refund_max_minor=50000,
            mandatory_approval_refund_minor=200000,
            allowed_auto_resolution_types=[ResolutionType.REFUND],
        )
    )
    risk_svc = RiskAssessmentService(policy_svc)
    approval_svc = HumanApprovalService(db_session, audit_service=audit)
    exec_svc = SafeExecutionService(
        payment_gateway=pay_gw,
        refund_service=RefundCalculationService(repos),
        audit_service=audit,
    )
    ver_svc = OutcomeVerificationService(payment_gateway=pay_gw)

    db_path = tmp_path / "t8_low.db"
    async with open_sqlite_checkpointer(db_path) as saver:
        wf = SupportWorkflowService(
            investigation_agent=_StubInv(c.id),  # type: ignore[arg-type]
            policy_agent=_StubPol(),  # type: ignore[arg-type]
            resolution_agent=_StubRes(c.id, o.id, 30000),  # type: ignore[arg-type]
            checkpointer=saver,
            risk_service=risk_svc,
            approval_service=approval_svc,
            execution_service=exec_svc,
            verification_service=ver_svc,
            audit_service=audit,
        )
        out = await wf.start_workflow(
            WorkflowStartRequest(
                customer_request="Refund my order",
                order_id=o.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
            ),
            context=_ctx(c.id),
        )

        assert out.workflow_status == WorkflowStatus.COMPLETED
        assert out.risk_assessment is not None
        assert out.risk_assessment.risk_level == RiskLevel.LOW
        assert out.execution_result is not None
        assert out.execution_result.executed is True
        assert out.verification_result is not None
        assert out.verification_result.status == VerificationOutcomeStatus.SUCCEEDED
        assert out.node_sequence == [
            "investigation_node",
            "policy_node",
            "resolution_node",
            "risk_assessment_node",
            "execution_node",
            "verification_node",
        ]

        events = audit.list_events_for_workflow(out.thread_id, c.id)
        assert [e.event_type for e in events] == [
            "risk_assessed",
            "execution_attempted",
            "execution_outcome",
            "outcome_verified",
        ]

        # Checkpoints must never contain execution auth tokens
        conn = sqlite3.connect(db_path)
        try:
            blob = repr(conn.execute("SELECT checkpoint FROM checkpoints").fetchall())
            assert "_EXECUTION_AUTH_TOKEN" not in blob
        finally:
            conn.close()


@pytest.mark.anyio
async def test_t8_high_risk_approval_pause_approve_resume_and_reject(
    db_session: Session, tmp_path: Path
) -> None:
    c1, o1, item1, _p1 = _seed_order(
        db_session, amount_minor=250000, payment_ref="pay_t8_high_1"
    )
    c2, o2, item2, _p2 = _seed_order(
        db_session, amount_minor=250000, payment_ref="pay_t8_high_2"
    )
    repos = create_repository_bundle(db_session)
    pay_provider = MockPaymentProvider()
    pay_gw = PaymentIntegrationGateway(pay_provider)
    audit = AuditService(db_session)
    policy_svc = ApprovalPolicyService(
        ApprovalPolicyConfig(
            auto_refund_max_minor=50000,
            mandatory_approval_refund_minor=200000,
            allowed_auto_resolution_types=[ResolutionType.REFUND],
        )
    )
    risk_svc = RiskAssessmentService(policy_svc)
    approval_svc = HumanApprovalService(db_session, audit_service=audit)
    exec_svc = SafeExecutionService(
        payment_gateway=pay_gw,
        refund_service=RefundCalculationService(repos),
        audit_service=audit,
    )
    ver_svc = OutcomeVerificationService(payment_gateway=pay_gw)

    db_path = tmp_path / "t8_high.db"
    async with open_sqlite_checkpointer(db_path) as saver:
        # 1. Approval-pending -> approve -> resume -> executed once
        wf1 = SupportWorkflowService(
            investigation_agent=_StubInv(c1.id),  # type: ignore[arg-type]
            policy_agent=_StubPol(),  # type: ignore[arg-type]
            resolution_agent=_StubRes(c1.id, o1.id, 250000),  # type: ignore[arg-type]
            checkpointer=saver,
            risk_service=risk_svc,
            approval_service=approval_svc,
            execution_service=exec_svc,
            verification_service=ver_svc,
            audit_service=audit,
        )
        paused = await wf1.start_workflow(
            WorkflowStartRequest(
                customer_request="Refund my expensive order",
                order_id=o1.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item1.id, quantity=1)],
            ),
            context=_ctx(c1.id),
            thread_id="wf-t8-approve",
        )
        assert paused.workflow_status == WorkflowStatus.AWAITING_APPROVAL
        assert paused.approval_id is not None
        assert paused.approval_status == ApprovalStatus.PENDING
        assert paused.execution_result is None

        # Cross-customer approval/resume blocked
        with pytest.raises(OwnershipError):
            await wf1.approve_workflow_and_resume(
                "wf-t8-approve", reviewer=_reviewer("sup_1"), context=_ctx(c2.id)
            )

        resumed = await wf1.approve_workflow_and_resume(
            "wf-t8-approve",
            reviewer=_reviewer("sup_1"),
            context=_ctx(c1.id),
            comments="Approved by supervisor.",
        )
        assert resumed.resumed is True
        assert resumed.workflow_status == WorkflowStatus.COMPLETED
        assert resumed.approval_status == ApprovalStatus.APPROVED
        assert resumed.execution_result is not None
        assert resumed.execution_result.executed is True
        assert resumed.verification_result is not None
        assert resumed.verification_result.status == VerificationOutcomeStatus.SUCCEEDED

        # 2. Approval-pending -> reject -> terminates safely without execution
        wf2 = SupportWorkflowService(
            investigation_agent=_StubInv(c2.id),  # type: ignore[arg-type]
            policy_agent=_StubPol(),  # type: ignore[arg-type]
            resolution_agent=_StubRes(c2.id, o2.id, 250000),  # type: ignore[arg-type]
            checkpointer=saver,
            risk_service=risk_svc,
            approval_service=approval_svc,
            execution_service=exec_svc,
            verification_service=ver_svc,
            audit_service=audit,
        )
        paused2 = await wf2.start_workflow(
            WorkflowStartRequest(
                customer_request="Refund my expensive order",
                order_id=o2.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item2.id, quantity=1)],
            ),
            context=_ctx(c2.id),
            thread_id="wf-t8-reject",
        )
        assert paused2.workflow_status == WorkflowStatus.AWAITING_APPROVAL

        rejected = await wf2.reject_workflow(
            "wf-t8-reject",
            reviewer=_reviewer("sup_2"),
            context=_ctx(c2.id),
            comments="Rejected by supervisor.",
        )
        assert rejected.workflow_status == WorkflowStatus.REJECTED
        assert rejected.approval_status == ApprovalStatus.REJECTED
        assert rejected.execution_result is None

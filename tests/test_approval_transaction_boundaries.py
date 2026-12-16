from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta
import uuid

import pytest
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy import delete, event, select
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
    ApprovalStatus,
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
from app.schemas.risk_approval import create_trusted_reviewer_context
from app.services.audit_service import AuditService
from app.services.dependencies import create_repository_bundle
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


def _cleanup_test_rows(
    *,
    cust_id: int,
    order_id: int,
    thread_id: str | None = None,
) -> None:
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


def _seed_order_in_session(session: Session) -> tuple[Customer, Order, OrderItem]:
    cust = Customer(name="Txn Cust", email=f"txn.{datetime.now(UTC).timestamp()}@example.com")
    session.add(cust)
    session.flush()

    order = Order(
        customer_id=cust.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=150000,
        delivered_at=datetime.now(UTC) - timedelta(days=4),
    )
    session.add(order)
    session.flush()

    item = OrderItem(
        order_id=order.id,
        product_id="SKU-TXN-1",
        product_name="Audio Adapter",
        quantity=1,
        unit_price_minor=150000,
    )
    session.add(item)
    session.add(
        Payment(
            order_id=order.id,
            amount_minor=150000,
            refunded_amount_minor=0,
            currency="INR",
            status=PaymentStatus.CAPTURED,
            provider_reference=f"pay_txn_{uuid.uuid4().hex[:10]}",
        )
    )
    session.flush()
    return cust, order, item


def _build_workflow_service(
    session: Session,
    *,
    cust_id: int,
    order_id: int,
    audit_service: AuditService | None = None,
    approval_service: HumanApprovalService | None = None,
    payment_gateway: PaymentIntegrationGateway | None = None,
) -> SupportWorkflowService:
    repos = create_repository_bundle(session)
    elig_svc = ReturnEligibilityService(repos)
    refund_svc = RefundCalculationService(repos)
    audit_svc = audit_service or AuditService(session)
    approval_svc = approval_service or HumanApprovalService(session, audit_service=audit_svc)
    gateway = payment_gateway or PaymentIntegrationGateway(MockPaymentProvider())
    ship_gw = ShippingIntegrationGateway(MockShippingProvider())
    exec_svc = SafeExecutionService(
        payment_gateway=gateway,
        shipping_gateway=ship_gw,
        refund_service=refund_svc,
        audit_service=audit_svc,
    )
    ver_svc = OutcomeVerificationService(payment_gateway=gateway, shipping_gateway=ship_gw)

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
                supporting_text="All refund proposals require explicit human approval before external payment execution.",
            )
            return PolicyAgentResult(
                status=PolicyAgentStatus.ASSESSED,
                assessments=[
                    PolicyAssessment(
                        policy_id="POL-REF-001",
                        applicable=True,
                        relevant_conditions=["Human approval required"],
                        supporting_evidence=["150000 INR captured"],
                        eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                        explanation="Eligible for refund.",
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
                    proposed_action=f"Refund 150000 INR for order #{order_id}.",
                    explanation="Eligible and verified.",
                    supporting_facts=[f"Target Order #{order_id}: status=delivered, payments=1, returns=0."],
                    supporting_citations=[],
                    applicable_policy_ids=["POL-REF-001"],
                    applicable_policy_versions=["1.0.0"],
                    required_conditions=["Human approval required."],
                    missing_information=[],
                    estimated_refund_minor=150000,
                    currency="INR",
                    validation_status=ResolutionStatus.VALIDATED,
                    human_review_recommended=True,
                    approved=False,
                    executed=False,
                ),
                human_review_recommended=True,
            )

    return SupportWorkflowService(
        investigation_agent=_StubInv(),
        policy_agent=_StubPol(),
        resolution_agent=_StubRes(),
        checkpointer=MemorySaver(),
        risk_service=RiskAssessmentService(),
        approval_service=approval_svc,
        execution_service=exec_svc,
        verification_service=ver_svc,
        audit_service=audit_svc,
        eligibility_service=elig_svc,
        refund_service=refund_svc,
    )


@pytest.mark.anyio
async def test_approval_and_audit_committed_visible_in_independent_session_and_no_open_txn() -> None:
    session = SessionLocal()
    cust_id = 0
    order_id = 0
    thread_id: str | None = None
    try:
        cust, order, item = _seed_order_in_session(session)
        cust_id, order_id = cust.id, order.id
        session.commit()

        svc = _build_workflow_service(session, cust_id=cust.id, order_id=order.id)
        out = await svc.start_workflow(
            WorkflowStartRequest(
                customer_request=f"Refund order #{order.id}.",
                order_id=order.id,
                selected_refund_items=[{"order_item_id": item.id, "quantity": 1}],
            ),
            context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
        )
        thread_id = out.thread_id
        assert out.workflow_status == WorkflowStatus.AWAITING_APPROVAL
        assert out.approval_id is not None
        # No open transaction is held across the human approval interrupt
        assert session.in_transaction() is False

        # Verify from a fresh independent session
        reader = SessionLocal()
        try:
            apr = reader.scalar(
                select(ApprovalRequest).where(ApprovalRequest.workflow_id == out.thread_id)
            )
            assert apr is not None
            assert apr.approval_id == out.approval_id
            assert apr.status == ApprovalStatus.PENDING

            events = reader.scalars(
                select(AuditEvent)
                .where(AuditEvent.workflow_id == out.thread_id)
                .order_by(AuditEvent.id)
            ).all()
            event_types = [e.event_type for e in events]
            assert "risk_assessed" in event_types
            assert "approval_requested" in event_types
        finally:
            reader.close()
    finally:
        session.close()
        if cust_id and order_id:
            _cleanup_test_rows(cust_id=cust_id, order_id=order_id, thread_id=thread_id)


@pytest.mark.anyio
async def test_audit_failure_rolls_back_approval_and_prevents_awaiting_approval_or_execution() -> None:
    session = SessionLocal()
    cust_id = 0
    order_id = 0
    thread_id: str | None = None
    try:
        cust, order, item = _seed_order_in_session(session)
        cust_id, order_id = cust.id, order.id
        session.commit()

        gateway = PaymentIntegrationGateway(MockPaymentProvider())
        executed_payment = False
        orig_exec = gateway.execute_authorized_refund

        def _spy_exec(*args, **kwargs):
            nonlocal executed_payment
            executed_payment = True
            return orig_exec(*args, **kwargs)

        gateway.execute_authorized_refund = _spy_exec  # type: ignore[method-assign]

        class _FailingAuditService(AuditService):
            def record_event(self, **kwargs):
                if kwargs.get("event_type") == "approval_requested":
                    raise OperationalError("INSERT INTO audit_events", {}, Exception("disk full"))
                return super().record_event(**kwargs)

        audit_svc = _FailingAuditService(session)
        approval_svc = HumanApprovalService(session, audit_service=audit_svc)
        svc = _build_workflow_service(
            session,
            cust_id=cust.id,
            order_id=order.id,
            audit_service=audit_svc,
            approval_service=approval_svc,
            payment_gateway=gateway,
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
        assert out.workflow_status == WorkflowStatus.FAILED
        assert out.approval_id is None
        assert out.execution_result is None
        assert executed_payment is False
        assert session.in_transaction() is False

        reader = SessionLocal()
        try:
            aprs = reader.scalars(
                select(ApprovalRequest).where(ApprovalRequest.workflow_id == out.thread_id)
            ).all()
            assert aprs == []
            req_events = reader.scalars(
                select(AuditEvent).where(
                    AuditEvent.workflow_id == out.thread_id,
                    AuditEvent.event_type == "approval_requested",
                )
            ).all()
            assert req_events == []
        finally:
            reader.close()
    finally:
        session.close()
        if cust_id and order_id:
            _cleanup_test_rows(cust_id=cust_id, order_id=order_id, thread_id=thread_id)


@pytest.mark.anyio
async def test_interrupt_resume_approve_and_reject_transactions_work_end_to_end() -> None:
    session = SessionLocal()
    cust1_id = order1_id = cust2_id = order2_id = 0
    t1: str | None = None
    t2: str | None = None
    try:
        cust, order, item = _seed_order_in_session(session)
        cust1_id, order1_id = cust.id, order.id
        session.commit()

        svc = _build_workflow_service(session, cust_id=cust.id, order_id=order.id)
        ctx = create_trusted_customer_context(cust.id, auth_source="test", authenticated=True)
        reviewer = create_trusted_reviewer_context(
            "rev_txn_1", role="reviewer", auth_source="test", authenticated=True
        )

        # 1. Start workflow -> pauses at AWAITING_APPROVAL
        paused = await svc.start_workflow(
            WorkflowStartRequest(
                customer_request=f"Refund order #{order.id}.",
                order_id=order.id,
                selected_refund_items=[{"order_item_id": item.id, "quantity": 1}],
            ),
            context=ctx,
        )
        t1 = paused.thread_id
        assert paused.workflow_status == WorkflowStatus.AWAITING_APPROVAL
        assert paused.approval_id is not None
        assert paused.approval_status == ApprovalStatus.PENDING

        # 2. Approve and resume -> completes execution
        approved = await svc.approve_workflow_and_resume(
            paused.thread_id, reviewer=reviewer, context=ctx, comments="Approved."
        )
        session.commit()
        assert approved.workflow_status == WorkflowStatus.COMPLETED
        assert approved.approval_status == ApprovalStatus.APPROVED

        reader = SessionLocal()
        try:
            apr = reader.scalar(
                select(ApprovalRequest).where(ApprovalRequest.workflow_id == paused.thread_id)
            )
            assert apr is not None
            assert apr.status == ApprovalStatus.APPROVED
        finally:
            reader.close()

        # 3. Second workflow -> reject transaction
        cust2, order2, item2 = _seed_order_in_session(session)
        cust2_id, order2_id = cust2.id, order2.id
        session.commit()
        svc2 = _build_workflow_service(session, cust_id=cust2.id, order_id=order2.id)
        ctx2 = create_trusted_customer_context(cust2.id, auth_source="test", authenticated=True)
        paused2 = await svc2.start_workflow(
            WorkflowStartRequest(
                customer_request=f"Refund order #{order2.id}.",
                order_id=order2.id,
                selected_refund_items=[{"order_item_id": item2.id, "quantity": 1}],
            ),
            context=ctx2,
        )
        t2 = paused2.thread_id
        rejected = await svc2.reject_workflow_for_reviewer(
            paused2.thread_id, reviewer=reviewer, comments="Rejected."
        )
        session.commit()
        assert rejected.workflow_status == WorkflowStatus.REJECTED

        reader2 = SessionLocal()
        try:
            apr2 = reader2.scalar(
                select(ApprovalRequest).where(ApprovalRequest.workflow_id == paused2.thread_id)
            )
            assert apr2 is not None
            assert apr2.status == ApprovalStatus.REJECTED
        finally:
            reader2.close()
    finally:
        session.close()
        if cust1_id and order1_id:
            _cleanup_test_rows(cust_id=cust1_id, order_id=order1_id, thread_id=t1)
        if cust2_id and order2_id:
            _cleanup_test_rows(cust_id=cust2_id, order_id=order2_id, thread_id=t2)


def test_read_only_portal_queries_do_not_create_writes(db_session: Session) -> None:
    cust, _, _ = _seed_order_in_session(db_session)
    repos = create_repository_bundle(db_session)
    from app.services.customer_portal_service import CustomerPortalService

    portal = CustomerPortalService(repos)
    ctx = create_trusted_customer_context(cust.id, auth_source="test", authenticated=True)

    statements: list[str] = []

    def _rec(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement.strip().upper())

    event.listen(engine, "before_cursor_execute", _rec)
    try:
        profile = portal.get_profile(context=ctx)
        orders = portal.list_orders(context=ctx)
    finally:
        event.remove(engine, "before_cursor_execute", _rec)

    assert profile.id == cust.id
    assert len(orders) == 1
    assert statements
    assert all(not s.startswith(("INSERT", "UPDATE", "DELETE", "COMMIT")) for s in statements)

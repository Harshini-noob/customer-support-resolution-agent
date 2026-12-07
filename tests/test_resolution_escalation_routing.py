from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.investigation_agent import InvestigationAgent
from app.agents.policy_agent import PolicyAgent
from app.agents.policy_agent_schemas import PolicyAgentResult, PolicyAgentStatus, PolicyCitation
from app.agents.resolution_agent import ResolutionAgent
from app.agents.resolution_agent_schemas import (
    ResolutionAgentError,
    ResolutionAgentResult,
    ResolutionErrorCode,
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
)
from app.db.models.enums import ResolutionType
from app.db.session import SessionLocal, engine
from app.integrations import MockPaymentProvider, MockShippingProvider, PaymentIntegrationGateway, ShippingIntegrationGateway
from app.services.audit_service import AuditService
from app.services.dependencies import create_repository_bundle
from app.services.human_approval_service import HumanApprovalService
from app.services.refund_calculation_service import RefundCalculationService
from app.services.risk_assessment_service import RiskAssessmentService
from app.services.safe_execution_service import SafeExecutionService
from app.tools import ToolStatus, create_trusted_customer_context
from app.workflows import (
    SupportWorkflowService,
    WorkflowConfig,
    WorkflowRoute,
    WorkflowStage,
    WorkflowStartRequest,
    WorkflowStatus,
)
from app.workflows.graph import route_after_resolution
from app.workflows.nodes import SupportWorkflowNodes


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


def test_route_after_resolution_direct_unit_cases() -> None:
    assert (
        route_after_resolution(
            {
                "workflow_status": WorkflowStatus.ESCALATED.value,
                "resolution_result": {"status": ResolutionStatus.VALIDATED.value, "proposal": None},
            },
            enable_t8=True,
        )
        == WorkflowRoute.ESCALATE.value
    )
    assert (
        route_after_resolution(
            {
                "workflow_status": WorkflowStatus.RUNNING.value,
                "resolution_result": {"status": ResolutionStatus.UNDETERMINED.value, "proposal": None},
            },
            enable_t8=True,
        )
        == WorkflowRoute.ESCALATE.value
    )
    assert (
        route_after_resolution(
            {
                "workflow_status": WorkflowStatus.RUNNING.value,
                "resolution_result": {
                    "status": ResolutionStatus.REQUIRES_HUMAN_REVIEW.value,
                    "proposal": None,
                },
            },
            enable_t8=True,
        )
        == WorkflowRoute.ESCALATE.value
    )
    assert (
        route_after_resolution(
            {
                "workflow_status": WorkflowStatus.RUNNING.value,
                "resolution_result": {
                    "status": ResolutionStatus.VALIDATED.value,
                    "proposal": {"resolution_type": "refund"},
                },
            },
            enable_t8=True,
        )
        == WorkflowRoute.RISK_ASSESSMENT.value
    )
    assert (
        route_after_resolution(
            {
                "workflow_status": WorkflowStatus.FAILED.value,
                "resolution_result": {"status": ResolutionStatus.FAILED.value, "proposal": None},
            },
            enable_t8=True,
        )
        == WorkflowRoute.FAIL.value
    )


@pytest.mark.anyio
async def test_approval_request_node_preserves_existing_escalation_reason(db_session: Session) -> None:
    cust = Customer(name="Pres Esc", email="pres.esc@example.com")
    db_session.add(cust)
    db_session.flush()

    audit_svc = AuditService(db_session)
    approval_svc = HumanApprovalService(db_session, audit_service=audit_svc)

    class _NoInv(InvestigationAgent):
        def __init__(self) -> None:
            pass

    class _NoPol(PolicyAgent):
        def __init__(self) -> None:
            pass

    class _NoRes(ResolutionAgent):
        def __init__(self) -> None:
            pass

    nodes = SupportWorkflowNodes(
        investigation_agent=_NoInv(),
        policy_agent=_NoPol(),
        resolution_agent=_NoRes(),
        approval_service=approval_svc,
    )
    ctx = create_trusted_customer_context(cust.id, auth_source="test", authenticated=True)
    base_state = {
        "thread_id": "thr_pres_esc",
        "customer_id": cust.id,
        "node_sequence": ["resolution_node", "risk_assessment_node"],
        "errors": [],
        "resolution_result": ResolutionAgentResult(
            customer_id=cust.id,
            status=ResolutionStatus.UNDETERMINED,
            proposal=None,
        ).model_dump(mode="json"),
        "risk_assessment": {
            "risk_level": "medium",
            "automatic_execution_allowed": False,
            "human_approval_required": True,
            "risk_factors": [],
            "reason_codes": [],
            "explanation": "Review",
        },
    }

    preserved = await nodes.approval_request_node(
        {**base_state, "escalation_reason": "Model omitted retrieved applicable policy/policies: POL-REF-001."},
        config={"configurable": {"trusted_customer_context": ctx}},
    )
    assert preserved["escalation_reason"] == "Model omitted retrieved applicable policy/policies: POL-REF-001."

    fallback = await nodes.approval_request_node(
        {**base_state, "escalation_reason": None},
        config={"configurable": {"trusted_customer_context": ctx}},
    )
    assert fallback["escalation_reason"] == "No proposal available for approval."


def _seed_t8_fixture(db_session: Session) -> tuple[Customer, Order, OrderItem]:
    cust = Customer(name="Route Cust", email=f"route.{datetime.now(UTC).timestamp()}@example.com")
    db_session.add(cust)
    db_session.flush()

    order = Order(
        customer_id=cust.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=150000,
        delivered_at=datetime.now(UTC) - timedelta(days=5),
    )
    db_session.add(order)
    db_session.flush()

    item = OrderItem(
        order_id=order.id,
        product_id="SKU-ROUTE-1",
        product_name="Audio Adapter",
        quantity=1,
        unit_price_minor=150000,
    )
    payment = Payment(
        order_id=order.id,
        amount_minor=150000,
        refunded_amount_minor=0,
        currency="INR",
        status=PaymentStatus.CAPTURED,
        provider_reference="pay_route_1",
    )
    db_session.add_all([item, payment])
    db_session.flush()
    return cust, order, item


def _build_t8_service(
    db_session: Session,
    res_results: list[ResolutionAgentResult],
    payment_gateway: PaymentIntegrationGateway,
) -> SupportWorkflowService:
    repos = create_repository_bundle(db_session)
    audit_svc = AuditService(db_session)
    approval_svc = HumanApprovalService(db_session, audit_service=audit_svc)
    refund_svc = RefundCalculationService(repos)
    exec_svc = SafeExecutionService(
        payment_gateway=payment_gateway,
        shipping_gateway=ShippingIntegrationGateway(MockShippingProvider()),
        refund_service=refund_svc,
        audit_service=audit_svc,
    )

    class _StubInv(InvestigationAgent):
        def __init__(self) -> None:
            pass

        async def run(self, request, *, context=None) -> InvestigationAgentResult:
            return InvestigationAgentResult(
                customer_id=context.customer_id,
                original_request=request.customer_request,
                status=AgentStatus.COMPLETED,
                investigation_summary="Order verified.",
                verified_facts=[f"Order #{request.order_id}: status=delivered."],
                tools_invoked=["investigate_customer"],
                evidence_references=[
                    ToolInvocationAudit(
                        round_number=1,
                        tool_name="investigate_customer",
                        arguments={"customer_id": context.customer_id, "order_id": request.order_id},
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
            return PolicyAgentResult(status=PolicyAgentStatus.UNDETERMINED)

    class _StubRes(ResolutionAgent):
        def __init__(self) -> None:
            pass

        async def run(self, request, *, context=None) -> ResolutionAgentResult:
            return res_results.pop(0)

    return SupportWorkflowService(
        investigation_agent=_StubInv(),
        policy_agent=_StubPol(),
        resolution_agent=_StubRes(),
        checkpointer=MemorySaver(),
        config=WorkflowConfig(),
        risk_service=RiskAssessmentService(),
        approval_service=approval_svc,
        execution_service=exec_svc,
        audit_service=audit_svc,
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("res_status", "reason_msg"),
    [
        (ResolutionStatus.UNDETERMINED, "Model omitted retrieved applicable policy/policies: POL-REF-001."),
        (ResolutionStatus.REQUIRES_HUMAN_REVIEW, "Conflicting policy evidence requires specialist review."),
    ],
)
async def test_unresolved_or_escalated_resolution_routes_directly_to_escalation_without_approval_or_execution(
    db_session: Session,
    res_status: ResolutionStatus,
    reason_msg: str,
) -> None:
    cust, order, item = _seed_t8_fixture(db_session)
    gateway = PaymentIntegrationGateway(MockPaymentProvider())
    called_payment = False
    orig_refund = gateway.execute_authorized_refund

    def _spy_refund(*args, **kwargs):
        nonlocal called_payment
        called_payment = True
        return orig_refund(*args, **kwargs)

    gateway.execute_authorized_refund = _spy_refund  # type: ignore[method-assign]

    res_obj = ResolutionAgentResult(
        customer_id=cust.id,
        order_id=order.id,
        status=res_status,
        proposal=None,
        human_review_recommended=True,
        error=ResolutionAgentError(code=ResolutionErrorCode.INSUFFICIENT_EVIDENCE, message=reason_msg),
    )
    svc = _build_t8_service(db_session, [res_obj], gateway)

    out = await svc.start_workflow(
        WorkflowStartRequest(
            customer_request="Return and refund",
            order_id=order.id,
            selected_refund_items=[{"order_item_id": item.id, "quantity": 1}],
        ),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )

    assert out.workflow_status == WorkflowStatus.ESCALATED
    assert out.current_stage == WorkflowStage.ESCALATION
    assert out.node_sequence == [
        "investigation_node",
        "policy_node",
        "resolution_node",
        "escalation_node",
    ]
    assert out.escalation_reason == reason_msg
    assert called_payment is False

    approvals = db_session.scalars(
        select(ApprovalRequest).where(ApprovalRequest.workflow_id == out.thread_id)
    ).all()
    assert approvals == []

    audits = db_session.scalars(
        select(AuditEvent).where(AuditEvent.workflow_id == out.thread_id)
    ).all()
    assert not any("execution" in a.event_type or "approval" in a.event_type for a in audits)


@pytest.mark.anyio
async def test_valid_proposal_routes_to_risk_assessment_and_approval_while_failed_still_fails(
    db_session: Session,
) -> None:
    cust, order, item = _seed_t8_fixture(db_session)
    gateway = PaymentIntegrationGateway(MockPaymentProvider())
    cit = PolicyCitation(
        policy_id="POL-RET-001",
        policy_title="Return Policy",
        policy_version="1.0.0",
        chunk_id=1,
        section="Window",
        supporting_text="30 calendar days.",
    )
    valid_res = ResolutionAgentResult(
        customer_id=cust.id,
        order_id=order.id,
        status=ResolutionStatus.VALIDATED,
        proposal=ResolutionProposal(
            resolution_type=ResolutionType.REFUND,
            proposed_action="Refund 1500 INR",
            explanation="Eligible.",
            supporting_citations=[cit],
            estimated_refund_minor=150000,
            currency="INR",
            validation_status=ResolutionStatus.VALIDATED,
            human_review_recommended=True,
        ),
        human_review_recommended=True,
    )
    svc_ok = _build_t8_service(db_session, [valid_res], gateway)
    out_ok = await svc_ok.start_workflow(
        WorkflowStartRequest(
            customer_request="Return and refund",
            order_id=order.id,
            selected_refund_items=[{"order_item_id": item.id, "quantity": 1}],
        ),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )
    assert out_ok.workflow_status == WorkflowStatus.AWAITING_APPROVAL
    assert "risk_assessment_node" in out_ok.node_sequence
    assert "approval_request_node" in out_ok.node_sequence

    # Failed resolution still routes to failure_node
    failed_res = ResolutionAgentResult(
        customer_id=cust.id,
        order_id=order.id,
        status=ResolutionStatus.FAILED,
        proposal=None,
        error=ResolutionAgentError(code=ResolutionErrorCode.PROVIDER_UNAVAILABLE, message="Down"),
    )
    svc_fail = _build_t8_service(db_session, [failed_res], gateway)
    out_fail = await svc_fail.start_workflow(
        WorkflowStartRequest(
            customer_request="Return and refund",
            order_id=order.id,
            selected_refund_items=[{"order_item_id": item.id, "quantity": 1}],
        ),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )
    assert out_fail.workflow_status == WorkflowStatus.FAILED
    assert out_fail.node_sequence[-1] == "failure_node"

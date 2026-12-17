from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
from pydantic import SecretStr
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
    ResolutionAgentResult,
    ResolutionProposal,
    ResolutionStatus,
    ResolutionType,
)
from app.api.dependencies.workflows import get_support_workflow_service
from app.auth import AuthService, create_access_token
from app.core.config import settings
from app.db.models import (
    AccountRole,
    ApprovalRequest,
    ApprovalStatus,
    Customer,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
    WorkflowReference,
)
from app.db.session import get_db
from app.integrations import MockPaymentProvider, PaymentIntegrationGateway
from app.main import app
from app.schemas.refund import RefundItemRequest
from app.schemas.risk_approval import (
    TrustedReviewerContext,
    create_trusted_reviewer_context,
)
from app.services import (
    AuditService,
    HumanApprovalService,
    OutcomeVerificationService,
    OwnershipError,
    RefundCalculationService,
    RiskAssessmentService,
    SafeExecutionService,
    create_repository_bundle,
)
from app.services.reviewer_workspace_service import ReviewerWorkspaceService
from app.tools import create_trusted_customer_context
from app.workflows import (
    SupportWorkflowService,
    WorkflowConfig,
    WorkflowStage,
    WorkflowStartRequest,
    WorkflowStatus,
)

_TEST_JWT_SECRET = "test-rev-approval-status-jwt-secret-32-bytes!"


@pytest.fixture(autouse=True)
def configure_test_jwt_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", SecretStr(_TEST_JWT_SECRET))


class _StubInv:
    async def run(self, request, *, context=None) -> InvestigationAgentResult:
        return InvestigationAgentResult(
            customer_id=context.customer_id,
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
                    relevant_conditions=["30 days"],
                    supporting_evidence=["Active return check"],
                    eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                    explanation="Assessed.",
                    citations=[cit],
                )
            ],
            supporting_citations=[cit],
        )


class _StubRes:
    def __init__(self, order_id: int, proposal_type: ResolutionType = ResolutionType.REFUND) -> None:
        self._order_id = order_id
        self._proposal_type = proposal_type

    async def run(self, request, *, context=None) -> ResolutionAgentResult:
        is_refund = self._proposal_type == ResolutionType.REFUND
        return ResolutionAgentResult(
            customer_id=context.customer_id,
            order_id=self._order_id,
            status=ResolutionStatus.VALIDATED,
            proposal=ResolutionProposal(
                resolution_type=self._proposal_type,
                proposed_action=f"Proposed {self._proposal_type.value}",
                explanation=f"Explanation for {self._proposal_type.value}",
                estimated_refund_minor=150000 if is_refund else None,
                currency="INR" if is_refund else None,
                applicable_policy_ids=["POL-RET-001"],
                applicable_policy_versions=["1.0.0"],
                validation_status=ResolutionStatus.VALIDATED,
                human_review_recommended=self._proposal_type != ResolutionType.NO_ACTION,
            ),
            human_review_recommended=self._proposal_type != ResolutionType.NO_ACTION,
        )


@pytest.fixture()
def api_env(isolated_db_session: Session):
    auth_svc = AuthService(isolated_db_session)
    customer = Customer(name="Status User", email="status.user@example.com")
    other_customer = Customer(name="Other User", email="other.status@example.com")
    isolated_db_session.add_all([customer, other_customer])
    isolated_db_session.flush()

    order = Order(
        customer_id=customer.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=150000,
        delivered_at=datetime.now(UTC) - timedelta(days=3),
    )
    isolated_db_session.add(order)
    isolated_db_session.flush()

    item = OrderItem(
        order_id=order.id,
        product_id="SKU-STAT-01",
        product_name="Status Laptop",
        quantity=1,
        unit_price_minor=150000,
    )
    payment = Payment(
        order_id=order.id,
        provider_reference="pay_status_01",
        status=PaymentStatus.CAPTURED,
        amount_minor=150000,
        currency="INR",
    )
    isolated_db_session.add_all([item, payment])
    isolated_db_session.flush()

    cust_acc = auth_svc.provision_customer_account(
        email="status.user@example.com",
        password="CustPassword!123",
        customer_id=customer.id,
    )
    rev_acc = auth_svc.provision_reviewer_account(
        email="rev.status@example.com",
        password="RevPassword!123",
        reviewer_id="rev_status_01",
    )

    token_cust = create_access_token(
        account_id=cust_acc.id, role=AccountRole.CUSTOMER
    ).access_token
    token_rev = create_access_token(
        account_id=rev_acc.id, role=AccountRole.REVIEWER
    ).access_token

    gw = PaymentIntegrationGateway(MockPaymentProvider())
    repos = create_repository_bundle(isolated_db_session)
    audit_svc = AuditService(isolated_db_session)
    approval_svc = HumanApprovalService(isolated_db_session, audit_service=audit_svc)
    exec_svc = SafeExecutionService(
        payment_gateway=gw,
        refund_service=RefundCalculationService(repos),
        audit_service=audit_svc,
    )
    ver_svc = OutcomeVerificationService(payment_gateway=gw)

    def _build_wf(proposal_type: ResolutionType = ResolutionType.REFUND) -> SupportWorkflowService:
        return SupportWorkflowService(
            investigation_agent=_StubInv(),  # type: ignore[arg-type]
            policy_agent=_StubPol(),  # type: ignore[arg-type]
            resolution_agent=_StubRes(order.id, proposal_type),  # type: ignore[arg-type]
            checkpointer=MemorySaver(),
            config=WorkflowConfig(max_investigation_retries=1, max_policy_retries=1),
            risk_service=RiskAssessmentService(),
            approval_service=approval_svc,
            execution_service=exec_svc,
            verification_service=ver_svc,
            audit_service=audit_svc,
        )

    wf_holder = {"wf": _build_wf(ResolutionType.REFUND)}

    def _override_db() -> Generator[Session, None, None]:
        yield isolated_db_session

    async def _override_wf() -> SupportWorkflowService:
        return wf_holder["wf"]

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_support_workflow_service] = _override_wf
    try:
        with TestClient(app) as client:
            yield {
                "client": client,
                "db": isolated_db_session,
                "customer": customer,
                "other_customer": other_customer,
                "order": order,
                "item": item,
                "token_cust": token_cust,
                "token_rev": token_rev,
                "wf_holder": wf_holder,
                "build_wf": _build_wf,
            }
    finally:
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_support_workflow_service, None)


async def _start_pending(
    env: dict,
    *,
    thread_id: str | None = None,
    order_id: int | None = None,
    item_id: int | None = None,
) -> tuple[str, str]:
    ctx = create_trusted_customer_context(
        env["customer"].id, auth_source="test_setup", authenticated=True
    )
    res = await env["wf_holder"]["wf"].start_workflow(
        WorkflowStartRequest(
            customer_request="Please refund my order.",
            order_id=env["order"].id if order_id is None else order_id,
            selected_refund_items=[
                RefundItemRequest(
                    order_item_id=env["item"].id if item_id is None else item_id,
                    quantity=1,
                )
            ],
        ),
        context=ctx,
        thread_id=thread_id,
    )
    assert res.workflow_status == WorkflowStatus.AWAITING_APPROVAL
    assert res.approval_id is not None
    return res.thread_id, res.approval_id


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("pg_status", "cp_status"),
    [
        (ApprovalStatus.APPROVED, ApprovalStatus.PENDING),
        (ApprovalStatus.REJECTED, ApprovalStatus.PENDING),
        (ApprovalStatus.PENDING, ApprovalStatus.APPROVED),
        (ApprovalStatus.EXPIRED, ApprovalStatus.PENDING),
    ],
)
async def test_workflow_detail_prefers_authoritative_postgres_approval_status(
    api_env: dict,
    pg_status: ApprovalStatus,
    cp_status: ApprovalStatus,
) -> None:
    client: TestClient = api_env["client"]
    db: Session = api_env["db"]
    wf: SupportWorkflowService = api_env["wf_holder"]["wf"]
    headers = {"Authorization": f"Bearer {api_env['token_rev']}"}

    thread_id, approval_id = await _start_pending(api_env)
    apr = db.scalar(select(ApprovalRequest).where(ApprovalRequest.approval_id == approval_id))
    assert apr is not None
    apr.status = pg_status
    db.flush()

    await wf._graph.aupdate_state(
        {"configurable": {"thread_id": thread_id}},
        {"approval_status": cp_status.value},
        as_node="approval_request_node",
    )

    resp = client.get(f"/api/v1/reviewer/workflows/{thread_id}", headers=headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["approval_status"] == pg_status.value
    # Checkpoint-owned fields remain untouched
    assert body["workflow_status"] == WorkflowStatus.AWAITING_APPROVAL.value
    assert body["current_stage"] == WorkflowStage.AWAITING_APPROVAL.value
    assert body["approval_id"] == approval_id
    assert body["customer_id"] == api_env["customer"].id
    assert body["customer_name"] == "Status User"
    assert body["proposed_resolution"]["estimated_refund_minor"] == 150000
    assert body["risk_assessment"]["risk_level"] == "medium"

    # Reading the endpoint must not mutate the checkpoint
    snap = await wf._graph.aget_state({"configurable": {"thread_id": thread_id}})
    assert snap.values["approval_status"] == cp_status.value


@pytest.mark.anyio
async def test_workflow_detail_historical_wf_000697_inconsistency_isolated(
    api_env: dict,
) -> None:
    """Isolated reproduction of WF-000697: PG APPROVED vs stale checkpoint PENDING."""
    client: TestClient = api_env["client"]
    db: Session = api_env["db"]
    wf = api_env["build_wf"](ResolutionType.RETURN_REJECTION)
    api_env["wf_holder"]["wf"] = wf
    headers = {"Authorization": f"Bearer {api_env['token_rev']}"}

    tid = "fe0cc36de3084daabd0373ab1eb6a94f"
    thread_id, approval_id = await _start_pending(api_env, thread_id=tid)

    ref_row = db.scalar(
        select(WorkflowReference).where(WorkflowReference.thread_id == thread_id)
    )
    assert ref_row is not None
    ref_row.reference_number = "WF-000697"

    apr = db.scalar(select(ApprovalRequest).where(ApprovalRequest.approval_id == approval_id))
    assert apr is not None
    apr.status = ApprovalStatus.APPROVED
    apr.reviewer_id = "rev_status_01"
    apr.decided_at = datetime.now(UTC)
    apr.consumed_at = datetime.now(UTC)
    db.flush()

    await wf._graph.aupdate_state(
        {"configurable": {"thread_id": thread_id}},
        {
            "workflow_status": WorkflowStatus.ESCALATED.value,
            "current_stage": WorkflowStage.ESCALATION.value,
            "approval_status": ApprovalStatus.PENDING.value,
            "execution_result": None,
            "verification_result": None,
            "escalation_reason": "Workflow escalated for human review.",
        },
        as_node="escalation_node",
    )

    queue_resp = client.get("/api/v1/reviewer/workflows?status=approved", headers=headers)
    assert queue_resp.status_code == 200
    assert any(
        w["workflow_reference"] == "WF-000697" and w["approval_status"] == "approved"
        for w in queue_resp.json()["workflows"]
    )

    detail_resp = client.get("/api/v1/reviewer/workflows/WF-000697", headers=headers)
    assert detail_resp.status_code == 200
    body = detail_resp.json()
    assert body["workflow_reference"] == "WF-000697"
    assert body["approval_status"] == "approved"
    assert body["workflow_status"] == "escalated"
    assert body["current_stage"] == "escalation"
    assert body["resumed"] is False
    assert body["execution_status"] is None
    assert body["verification_status"] is None
    assert body["escalation_reason"] == "Workflow escalated for human review."

    snap = await wf._graph.aget_state({"configurable": {"thread_id": thread_id}})
    assert snap.values["approval_status"] == "pending"


@pytest.mark.anyio
async def test_workflow_detail_preserves_fallback_when_no_approval_record(
    api_env: dict,
) -> None:
    client: TestClient = api_env["client"]
    wf = api_env["build_wf"](ResolutionType.NO_ACTION)
    api_env["wf_holder"]["wf"] = wf
    headers = {"Authorization": f"Bearer {api_env['token_rev']}"}

    ctx = create_trusted_customer_context(
        api_env["customer"].id, auth_source="test_setup", authenticated=True
    )
    res = await wf.start_workflow(
        WorkflowStartRequest(
            customer_request="Just checking order status.",
            order_id=api_env["order"].id,
        ),
        context=ctx,
    )
    assert res.approval_id is None
    assert res.approval_status is None

    resp = client.get(f"/api/v1/reviewer/workflows/{res.thread_id}", headers=headers)
    assert resp.status_code == 200
    body = resp.json()
    assert body["approval_id"] is None
    assert body["approval_status"] is None
    assert body["workflow_status"] == WorkflowStatus.COMPLETED.value


@pytest.mark.anyio
async def test_workflow_detail_scopes_approval_lookup_and_handles_missing_checkpoint_id(
    api_env: dict,
) -> None:
    client: TestClient = api_env["client"]
    db: Session = api_env["db"]
    wf: SupportWorkflowService = api_env["wf_holder"]["wf"]
    headers = {"Authorization": f"Bearer {api_env['token_rev']}"}

    order_b = Order(
        customer_id=api_env["customer"].id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=150000,
        delivered_at=datetime.now(UTC) - timedelta(days=5),
    )
    item_b = OrderItem(
        order=order_b,
        product_id="SKU-SCOPE-B",
        product_name="Dock",
        quantity=1,
        unit_price_minor=150000,
    )
    db.add_all([order_b, item_b])
    db.flush()

    thread_a, apr_a_id = await _start_pending(api_env)
    thread_b, apr_b_id = await _start_pending(
        api_env, order_id=order_b.id, item_id=item_b.id
    )

    apr_b = db.scalar(select(ApprovalRequest).where(ApprovalRequest.approval_id == apr_b_id))
    assert apr_b is not None
    apr_b.status = ApprovalStatus.APPROVED
    db.flush()

    # Cross-workflow approval_id planted into thread_a checkpoint must NOT leak thread_b's APPROVED status
    await wf._graph.aupdate_state(
        {"configurable": {"thread_id": thread_a}},
        {"approval_id": apr_b_id, "approval_status": ApprovalStatus.PENDING.value},
        as_node="approval_request_node",
    )
    cross_resp = client.get(f"/api/v1/reviewer/workflows/{thread_a}", headers=headers)
    assert cross_resp.status_code == 200
    assert cross_resp.json()["approval_status"] == "pending"

    # Missing approval_id in checkpoint still resolves latest DB row for (workflow_id, customer_id)
    apr_a = db.scalar(select(ApprovalRequest).where(ApprovalRequest.approval_id == apr_a_id))
    assert apr_a is not None
    apr_a.status = ApprovalStatus.REJECTED
    db.flush()

    await wf._graph.aupdate_state(
        {"configurable": {"thread_id": thread_a}},
        {"approval_id": None, "approval_status": ApprovalStatus.PENDING.value},
        as_node="approval_request_node",
    )
    fallback_resp = client.get(f"/api/v1/reviewer/workflows/{thread_a}", headers=headers)
    assert fallback_resp.status_code == 200
    assert fallback_resp.json()["approval_status"] == "rejected"


def test_workflow_detail_orphan_missing_and_unauthorized_behavior(api_env: dict) -> None:
    client: TestClient = api_env["client"]
    db: Session = api_env["db"]
    rev_headers = {"Authorization": f"Bearer {api_env['token_rev']}"}
    cust_headers = {"Authorization": f"Bearer {api_env['token_cust']}"}

    # Unauthenticated / customer forbidden
    assert client.get("/api/v1/reviewer/workflows/wf_missing").status_code == 401
    assert (
        client.get("/api/v1/reviewer/workflows/wf_missing", headers=cust_headers).status_code
        == 403
    )

    # Missing both checkpoint and approval -> 404
    missing_resp = client.get("/api/v1/reviewer/workflows/wf_missing", headers=rev_headers)
    assert missing_resp.status_code == 404

    # Orphaned ApprovalRequest without checkpoint -> structured 409 preserving WF ref
    orphan_tid = "orphan_thread_task2_01"
    ref = WorkflowReference(
        thread_id=orphan_tid,
        reference_number="WF-990697",
        customer_id=api_env["customer"].id,
    )
    orphan = ApprovalRequest(
        approval_id="apr_orphan_task2_01",
        workflow_id=orphan_tid,
        customer_id=api_env["customer"].id,
        proposal_fingerprint="f" * 64,
        resolution_type=ResolutionType.REFUND.value,
        amount_minor=150000,
        currency="INR",
        risk_level="medium",
        risk_assessment_json={},
        status=ApprovalStatus.APPROVED,
        expires_at=datetime.now(UTC) + timedelta(hours=24),
    )
    db.add_all([ref, orphan])
    db.flush()

    orphan_resp = client.get("/api/v1/reviewer/workflows/WF-990697", headers=rev_headers)
    assert orphan_resp.status_code == 409
    detail = orphan_resp.json()["detail"]
    assert detail["code"] == "workflow_checkpoint_unavailable"
    assert detail["workflow_reference"] == "WF-990697"

    # Service-level authorization guard on ReviewerWorkspaceService lookup
    ws = ReviewerWorkspaceService(db)
    forged = TrustedReviewerContext(
        reviewer_id="rev_forged", auth_source="forged", _is_authenticated=True
    )
    with pytest.raises(OwnershipError):
        ws.get_latest_approval_for_workflow(
            reviewer=None, workflow_id=orphan_tid, customer_id=api_env["customer"].id
        )
    with pytest.raises(OwnershipError):
        ws.get_latest_approval_for_workflow(
            reviewer=forged, workflow_id=orphan_tid, customer_id=api_env["customer"].id
        )
    valid_rev = create_trusted_reviewer_context(
        "rev_status_01", auth_source="sso_reviewer", authenticated=True
    )
    found = ws.get_latest_approval_for_workflow(
        reviewer=valid_rev,
        workflow_id=orphan_tid,
        customer_id=api_env["customer"].id,
        approval_id=orphan.approval_id,
    )
    assert found is not None
    assert found.status == ApprovalStatus.APPROVED
    assert (
        ws.get_latest_approval_for_workflow(
            reviewer=valid_rev,
            workflow_id=orphan_tid,
            customer_id=api_env["other_customer"].id,
            approval_id=orphan.approval_id,
        )
        is None
    )

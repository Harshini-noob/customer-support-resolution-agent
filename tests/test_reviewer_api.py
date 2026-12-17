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
    ToolInvocationAudit,
)
from app.api.dependencies.workflows import get_support_workflow_service
from app.auth import AuthService, create_access_token
from app.core.config import settings
from app.db.models import (
    AccountRole,
    ApprovalRequest,
    ApprovalStatus,
    Base,
    Customer,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
)
from app.db.session import SessionLocal, engine, get_db
from app.integrations.exceptions import ExecutionOutcome
from app.integrations.gateway import PaymentIntegrationGateway
from app.integrations.schemas import (
    MockRefundStatus,
    PaymentRefundResult,
    RefundStatusResult,
)
from app.main import app
from app.schemas.refund import RefundItemRequest
from app.services.audit_service import AuditService
from app.services.dependencies import create_repository_bundle
from app.services.human_approval_service import HumanApprovalService
from app.services.outcome_verification_service import OutcomeVerificationService
from app.services.refund_calculation_service import RefundCalculationService
from app.services.risk_assessment_service import RiskAssessmentService
from app.services.safe_execution_service import SafeExecutionService
from app.tools import ToolStatus, create_trusted_customer_context
from app.workflows import (
    SupportWorkflowService,
    WorkflowConfig,
    WorkflowStartRequest,
    WorkflowStatus,
)

_TEST_JWT_SECRET = "test-reviewer-api-jwt-secret-with-32-plus-bytes!"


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


@pytest.fixture(autouse=True)
def configure_test_jwt_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", SecretStr(_TEST_JWT_SECRET))


class _MockPaymentProvider:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def execute_refund(self, request) -> PaymentRefundResult:
        self.calls.append(request.model_dump(mode="json"))
        return PaymentRefundResult(
            provider_refund_reference=f"ref_mock_{len(self.calls)}",
            payment_reference=request.payment_reference,
            status=MockRefundStatus.SUCCEEDED,
            outcome=ExecutionOutcome.SUCCESS,
            timestamp=datetime.now(UTC),
            amount_minor=request.amount_minor,
            currency=request.currency,
            idempotency_key=request.idempotency_key,
        )

    def get_refund_status(self, provider_refund_reference: str) -> RefundStatusResult:
        return RefundStatusResult(
            provider_refund_reference=provider_refund_reference,
            status=MockRefundStatus.SUCCEEDED,
            outcome=ExecutionOutcome.SUCCESS,
            last_updated_at=datetime.now(UTC),
            amount_minor=150000,
            currency="INR",
        )


def _inv_ok(customer_id: int) -> InvestigationAgentResult:
    return InvestigationAgentResult(
        customer_id=customer_id,
        original_request="Refund my order",
        status=AgentStatus.COMPLETED,
        investigation_summary="Order delivered and payment captured.",
        verified_facts=["Order delivered 3 days ago; payment captured 150000 INR."],
        tools_invoked=["get_order_details"],
        evidence_references=[
            ToolInvocationAudit(
                round_number=1,
                tool_name="get_order_details",
                arguments={"customer_id": customer_id},
                status=ToolStatus.SUCCESS,
                summary="Succeeded",
            )
        ],
        customer_facing_response="Order verified.",
    )


def _pol_ok() -> PolicyAgentResult:
    cit = PolicyCitation(
        policy_id="POL-RET-001",
        policy_title="Return Policy",
        policy_version="1.0.0",
        chunk_id=10,
        section="Eligibility Window",
        supporting_text="Customers may request a refund within 30 calendar days.",
        source_path="data/policies/return_policy.md",
    )
    return PolicyAgentResult(
        status=PolicyAgentStatus.ASSESSED,
        assessments=[
            PolicyAssessment(
                policy_id="POL-RET-001",
                applicable=True,
                relevant_conditions=["Within 30 days"],
                supporting_evidence=["Delivered 3 days ago"],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="Eligible under return policy.",
                citations=[cit],
            )
        ],
        supporting_citations=[cit],
        human_review_recommended=False,
    )


def _res_high_risk_refund(customer_id: int, order_id: int) -> ResolutionAgentResult:
    cit = PolicyCitation(
        policy_id="POL-RET-001",
        policy_title="Return Policy",
        policy_version="1.0.0",
        chunk_id=10,
        section="Eligibility Window",
        supporting_text="Customers may request a refund within 30 calendar days.",
        source_path="data/policies/return_policy.md",
    )
    return ResolutionAgentResult(
        customer_id=customer_id,
        order_id=order_id,
        status=ResolutionStatus.VALIDATED,
        proposal=ResolutionProposal(
            resolution_type=ResolutionType.REFUND,
            proposed_action="Issue full refund",
            explanation="High-value refund requires human approval.",
            supporting_citations=[cit],
            estimated_refund_minor=150000,
            currency="INR",
            validation_status=ResolutionStatus.VALIDATED,
            human_review_recommended=True,
        ),
        human_review_recommended=True,
    )


class _ScriptedInvestigationAgent:
    async def run(self, request, *, context=None) -> InvestigationAgentResult:
        return _inv_ok(context.customer_id)


class _ScriptedPolicyAgent:
    async def run(self, request) -> PolicyAgentResult:
        return _pol_ok()


class _ScriptedResolutionAgent:
    def __init__(self, order_id: int) -> None:
        self._order_id = order_id

    async def run(self, request, *, context=None) -> ResolutionAgentResult:
        return _res_high_risk_refund(context.customer_id, self._order_id)


@pytest.fixture()
def reviewer_env(db_session: Session):
    auth_svc = AuthService(db_session)

    customer = Customer(name="Ravi Kumar", email="ravi.revtest@example.com")
    db_session.add(customer)
    db_session.flush()

    order = Order(
        customer_id=customer.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=150000,
        delivered_at=datetime.now(UTC) - timedelta(days=3),
    )
    db_session.add(order)
    db_session.flush()

    item = OrderItem(
        order_id=order.id,
        product_id="SKU-LAP-01",
        product_name="Pro Laptop",
        quantity=1,
        unit_price_minor=150000,
    )
    payment = Payment(
        order_id=order.id,
        provider_reference="pay_revtest_01",
        status=PaymentStatus.CAPTURED,
        amount_minor=150000,
        currency="INR",
    )
    db_session.add_all([item, payment])
    db_session.flush()

    cust_acc = auth_svc.provision_customer_account(
        email="ravi.revtest@example.com",
        password="CustPassword!123",
        customer_id=customer.id,
    )
    rev1_acc = auth_svc.provision_reviewer_account(
        email="rev1.workspace@example.com",
        password="Rev1Password!123",
        reviewer_id="rev_ws_01",
    )
    rev2_acc = auth_svc.provision_reviewer_account(
        email="rev2.workspace@example.com",
        password="Rev2Password!123",
        reviewer_id="rev_ws_02",
    )

    token_cust = create_access_token(
        account_id=cust_acc.id, role=AccountRole.CUSTOMER
    ).access_token
    token_rev1 = create_access_token(
        account_id=rev1_acc.id, role=AccountRole.REVIEWER
    ).access_token
    token_rev2 = create_access_token(
        account_id=rev2_acc.id, role=AccountRole.REVIEWER
    ).access_token

    provider = _MockPaymentProvider()
    gateway = PaymentIntegrationGateway(provider)
    repos = create_repository_bundle(db_session)
    refund_svc = RefundCalculationService(repos)
    audit_svc = AuditService(db_session)
    approval_svc = HumanApprovalService(db_session, audit_service=audit_svc)
    exec_svc = SafeExecutionService(
        payment_gateway=gateway,
        refund_service=refund_svc,
        audit_service=audit_svc,
    )
    ver_svc = OutcomeVerificationService(payment_gateway=gateway)

    checkpointer = MemorySaver()
    wf_service = SupportWorkflowService(
        investigation_agent=_ScriptedInvestigationAgent(),  # type: ignore[arg-type]
        policy_agent=_ScriptedPolicyAgent(),  # type: ignore[arg-type]
        resolution_agent=_ScriptedResolutionAgent(order.id),  # type: ignore[arg-type]
        checkpointer=checkpointer,
        config=WorkflowConfig(max_investigation_retries=1, max_policy_retries=1),
        risk_service=RiskAssessmentService(),
        approval_service=approval_svc,
        execution_service=exec_svc,
        verification_service=ver_svc,
        audit_service=audit_svc,
    )

    def _override_db() -> Generator[Session, None, None]:
        yield db_session

    async def _override_wf() -> SupportWorkflowService:
        return wf_service

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_support_workflow_service] = _override_wf
    try:
        with TestClient(app) as client:
            yield {
                "client": client,
                "db": db_session,
                "customer": customer,
                "order": order,
                "item": item,
                "token_cust": token_cust,
                "token_rev1": token_rev1,
                "token_rev2": token_rev2,
                "wf_service": wf_service,
                "provider": provider,
            }
    finally:
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_support_workflow_service, None)


async def _start_pending_workflow(
    env: dict, *, order_id: int | None = None, item_id: int | None = None
) -> str:
    ctx = create_trusted_customer_context(
        env["customer"].id, auth_source="test_setup", authenticated=True
    )
    res = await env["wf_service"].start_workflow(
        WorkflowStartRequest(
            customer_request="Please refund my laptop order.",
            order_id=env["order"].id if order_id is None else order_id,
            selected_refund_items=[
                RefundItemRequest(
                    order_item_id=env["item"].id if item_id is None else item_id,
                    quantity=1,
                )
            ],
        ),
        context=ctx,
    )
    assert res.workflow_status == WorkflowStatus.AWAITING_APPROVAL
    return res.thread_id


def test_unauthenticated_and_customer_tokens_rejected(reviewer_env: dict) -> None:
    client: TestClient = reviewer_env["client"]
    cust_headers = {"Authorization": f"Bearer {reviewer_env['token_cust']}"}

    endpoints = [
        ("GET", "/api/v1/reviewer/workflows", None),
        ("GET", "/api/v1/reviewer/workflows/some-thread", None),
        ("POST", "/api/v1/reviewer/workflows/some-thread/approve", {"comments": "ok"}),
        ("POST", "/api/v1/reviewer/workflows/some-thread/reject", {"reason": "no"}),
        ("GET", "/api/v1/reviewer/workflows/some-thread/audit", None),
    ]
    for method, path, body in endpoints:
        assert client.request(method, path, json=body).status_code == 401
        assert client.request(method, path, headers=cust_headers, json=body).status_code == 403


@pytest.mark.anyio
async def test_reviewer_list_detail_approve_audit_and_duplicate_rejected(
    reviewer_env: dict,
) -> None:
    client: TestClient = reviewer_env["client"]
    rev1_headers = {"Authorization": f"Bearer {reviewer_env['token_rev1']}"}
    thread_id = await _start_pending_workflow(reviewer_env)

    # 1. List workflows
    queue = client.get(
        "/api/v1/reviewer/workflows?status=pending&risk_level=medium",
        headers=rev1_headers,
    )
    assert queue.status_code == 200
    items = queue.json()["workflows"]
    assert any(w["thread_id"] == thread_id for w in items)

    # 2. Retrieve workflow detail & verify no secrets/internal fields exposed
    detail = client.get(f"/api/v1/reviewer/workflows/{thread_id}", headers=rev1_headers)
    assert detail.status_code == 200
    d = detail.json()
    assert d["thread_id"] == thread_id
    assert d["customer_id"] == reviewer_env["customer"].id
    assert d["customer_name"] == "Ravi Kumar"
    assert d["proposed_resolution"]["estimated_refund_minor"] == 150000
    assert d["risk_assessment"]["risk_level"] == "medium"
    for forbidden in (
        "email",
        "password_hash",
        "execution_authorization",
        "origin_traceparent",
        "proposal_fingerprint",
    ):
        assert forbidden not in d

    # 3. Arbitrary client-supplied amount/fingerprint/reviewer_id rejected
    for bad_body in [
        {"comments": "ok", "amount_minor": 999999},
        {"comments": "ok", "proposal_fingerprint": "tampered"},
        {"comments": "ok", "reviewer_id": "forged_reviewer"},
    ]:
        bad = client.post(
            f"/api/v1/reviewer/workflows/{thread_id}/approve",
            headers=rev1_headers,
            json=bad_body,
        )
        assert bad.status_code == 422

    # 4. Valid approval resumes workflow via mock gateway
    approved = client.post(
        f"/api/v1/reviewer/workflows/{thread_id}/approve",
        headers=rev1_headers,
        json={"comments": "Verified and approved"},
    )
    assert approved.status_code == 200
    ap_data = approved.json()
    assert ap_data["workflow_status"] == WorkflowStatus.COMPLETED.value
    assert ap_data["approval_status"] == ApprovalStatus.APPROVED.value
    assert ap_data["execution_status"]["executed"] is True
    assert ap_data["execution_status"]["amount_minor"] == 150000
    assert "idempotency_key" not in ap_data["execution_status"]
    assert "provider_reference" not in ap_data["execution_status"]
    assert len(reviewer_env["provider"].calls) == 1

    # 5. Duplicate approval rejected (409) and no second gateway call
    dup = client.post(
        f"/api/v1/reviewer/workflows/{thread_id}/approve",
        headers=rev1_headers,
        json={"comments": "Replay attempt"},
    )
    assert dup.status_code == 409
    assert len(reviewer_env["provider"].calls) == 1

    # 6. Audit trail records reviewer action
    audit = client.get(
        f"/api/v1/reviewer/workflows/{thread_id}/audit",
        headers=rev1_headers,
    )
    assert audit.status_code == 200
    events = audit.json()["events"]
    granted = [e for e in events if e["event_type"] == "approval_granted"]
    assert len(granted) == 1
    assert granted[0]["actor_type"] == "reviewer"
    assert granted[0]["actor_id"] == "rev_ws_01"


@pytest.mark.anyio
async def test_reviewer_reject_and_audit(reviewer_env: dict) -> None:
    client: TestClient = reviewer_env["client"]
    rev1_headers = {"Authorization": f"Bearer {reviewer_env['token_rev1']}"}
    thread_id = await _start_pending_workflow(reviewer_env)

    rejected = client.post(
        f"/api/v1/reviewer/workflows/{thread_id}/reject",
        headers=rev1_headers,
        json={"reason": "Insufficient damage proof"},
    )
    assert rejected.status_code == 200
    rj = rejected.json()
    assert rj["workflow_status"] == WorkflowStatus.REJECTED.value
    assert rj["approval_status"] == ApprovalStatus.REJECTED.value
    assert len(reviewer_env["provider"].calls) == 0

    audit = client.get(
        f"/api/v1/reviewer/workflows/{thread_id}/audit",
        headers=rev1_headers,
    )
    assert audit.status_code == 200
    rejected_events = [
        e for e in audit.json()["events"] if e["event_type"] == "approval_rejected"
    ]
    assert len(rejected_events) == 1
    assert rejected_events[0]["actor_id"] == "rev_ws_01"


@pytest.mark.anyio
async def test_separation_of_duties_and_expired_approval_rejected(
    reviewer_env: dict,
) -> None:
    client: TestClient = reviewer_env["client"]
    db: Session = reviewer_env["db"]
    rev1_headers = {"Authorization": f"Bearer {reviewer_env['token_rev1']}"}
    rev2_headers = {"Authorization": f"Bearer {reviewer_env['token_rev2']}"}

    # 1. Separation of duties: requester_id == rev_ws_01 cannot be approved by rev_ws_01
    thread_sod = await _start_pending_workflow(reviewer_env)
    rec = db.scalar(
        select(ApprovalRequest).where(ApprovalRequest.workflow_id == thread_sod)
    )
    assert rec is not None
    rec.requester_id = "rev_ws_01"
    db.flush()

    sod_fail = client.post(
        f"/api/v1/reviewer/workflows/{thread_sod}/approve",
        headers=rev1_headers,
        json={"comments": "Self approval"},
    )
    assert sod_fail.status_code == 409

    # Different reviewer (rev_ws_02) can approve
    sod_ok = client.post(
        f"/api/v1/reviewer/workflows/{thread_sod}/approve",
        headers=rev2_headers,
        json={"comments": "Independent reviewer approval"},
    )
    assert sod_ok.status_code == 200

    # 2. Expired approval rejected
    thread_exp = await _start_pending_workflow(reviewer_env)
    rec_exp = db.scalar(
        select(ApprovalRequest).where(ApprovalRequest.workflow_id == thread_exp)
    )
    assert rec_exp is not None
    rec_exp.expires_at = datetime.now(UTC) - timedelta(hours=1)
    db.flush()

    exp_fail = client.post(
        f"/api/v1/reviewer/workflows/{thread_exp}/approve",
        headers=rev1_headers,
        json={"comments": "Late approval"},
    )
    assert exp_fail.status_code == 409


@pytest.mark.anyio
async def test_cross_workflow_approval_and_tampered_proposal_rejected(
    reviewer_env: dict,
) -> None:
    client: TestClient = reviewer_env["client"]
    rev1_headers = {"Authorization": f"Bearer {reviewer_env['token_rev1']}"}
    wf_service: SupportWorkflowService = reviewer_env["wf_service"]

    db: Session = reviewer_env["db"]
    order_b = Order(
        customer_id=reviewer_env["customer"].id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=150000,
        delivered_at=datetime.now(UTC) - timedelta(days=5),
    )
    item_b = OrderItem(
        order=order_b,
        product_id="SKU-CROSS-B",
        product_name="Dock",
        quantity=1,
        unit_price_minor=150000,
    )
    db.add_all([order_b, item_b])
    db.flush()

    thread_a = await _start_pending_workflow(reviewer_env)
    thread_b = await _start_pending_workflow(
        reviewer_env, order_id=order_b.id, item_id=item_b.id
    )

    # 1. Cross-workflow approval association: swap thread_a's approval_id onto thread_b
    state_a = await wf_service._graph.aget_state({"configurable": {"thread_id": thread_a}})
    await wf_service._graph.aupdate_state(
        {"configurable": {"thread_id": thread_b}},
        {"approval_id": state_a.values["approval_id"]},
        as_node="approval_request_node",
    )
    cross_resp = client.post(
        f"/api/v1/reviewer/workflows/{thread_b}/approve",
        headers=rev1_headers,
        json={"comments": "Cross-workflow hijack"},
    )
    assert cross_resp.status_code == 403

    # 2. Tampered proposal: modify estimated_refund_minor in thread_a's resolution_result
    tampered_res = dict(state_a.values["resolution_result"])
    tampered_prop = dict(tampered_res["proposal"])
    tampered_prop["estimated_refund_minor"] = 999999
    tampered_res["proposal"] = tampered_prop
    await wf_service._graph.aupdate_state(
        {"configurable": {"thread_id": thread_a}},
        {"resolution_result": tampered_res},
        as_node="resolution_node",
    )
    tamper_resp = client.post(
        f"/api/v1/reviewer/workflows/{thread_a}/approve",
        headers=rev1_headers,
        json={"comments": "Approve tampered amount"},
    )
    assert tamper_resp.status_code == 409
    assert len(reviewer_env["provider"].calls) == 0

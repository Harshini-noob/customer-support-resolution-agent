from __future__ import annotations

from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
from pydantic import SecretStr
from sqlalchemy.orm import Session

from app.agents import (
    AgentStatus,
    InvestigationAgent,
    InvestigationAgentResult,
    PolicyAgent,
    PolicyAgentResult,
    PolicyAgentStatus,
    PolicyAssessment,
    PolicyCitation,
    PolicyEligibilityInterpretation,
    ResolutionAgent,
    ResolutionAgentResult,
    ResolutionProposal,
    ResolutionStatus,
    ResolutionType,
    ToolInvocationAudit,
)
from app.api.dependencies.workflows import get_support_workflow_service
from app.auth import AuthService, create_access_token
from app.core.config import settings
from app.db.models import AccountRole, Base, Customer, Order, OrderItem, OrderStatus
from app.db.session import SessionLocal, engine, get_db
from app.main import app
from app.services.audit_service import AuditService
from app.services.human_approval_service import HumanApprovalService
from app.services.risk_assessment_service import RiskAssessmentService
from app.tools import ToolStatus
from app.workflows import SupportWorkflowService, WorkflowConfig, WorkflowStatus

_TEST_JWT_SECRET = "test-customer-api-jwt-secret-with-32-plus-bytes!"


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


def _inv_ok(customer_id: int, order_id: int | None = 1) -> InvestigationAgentResult:
    return InvestigationAgentResult(
        customer_id=customer_id,
        original_request="Need help with my order",
        status=AgentStatus.COMPLETED,
        investigation_summary="Order details verified.",
        verified_facts=[f"Order #{order_id or 1}: status=delivered."],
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
        supporting_text="Customers may request a return within 30 calendar days.",
        source_path="data/policies/return_policy.md",
    )
    return PolicyAgentResult(
        status=PolicyAgentStatus.ASSESSED,
        assessments=[
            PolicyAssessment(
                policy_id="POL-RET-001",
                applicable=True,
                relevant_conditions=["Within 30 days"],
                supporting_evidence=["Delivered 5 days ago"],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="Eligible under return policy.",
                citations=[cit],
            )
        ],
        supporting_citations=[cit],
        human_review_recommended=False,
    )


def _res_needs_info(customer_id: int, order_id: int | None = None) -> ResolutionAgentResult:
    cit = PolicyCitation(
        policy_id="POL-RET-001",
        policy_title="Return Policy",
        policy_version="1.0.0",
        chunk_id=10,
        section="Eligibility Window",
        supporting_text="Customers may request a return within 30 calendar days.",
        source_path="data/policies/return_policy.md",
    )
    return ResolutionAgentResult(
        customer_id=customer_id,
        order_id=order_id,
        status=ResolutionStatus.NEEDS_INFORMATION,
        proposal=ResolutionProposal(
            resolution_type=ResolutionType.REQUEST_INFORMATION,
            proposed_action="Request missing item serial number",
            explanation="Please provide the item serial number to proceed.",
            supporting_citations=[cit],
            missing_information=["Item serial number"],
            validation_status=ResolutionStatus.NEEDS_INFORMATION,
            human_review_recommended=False,
        ),
        human_review_recommended=False,
    )


def _res_completed_no_action(customer_id: int, order_id: int | None = None) -> ResolutionAgentResult:
    cit = PolicyCitation(
        policy_id="POL-RET-001",
        policy_title="Return Policy",
        policy_version="1.0.0",
        chunk_id=10,
        section="Eligibility Window",
        supporting_text="Customers may request a return within 30 calendar days.",
        source_path="data/policies/return_policy.md",
    )
    return ResolutionAgentResult(
        customer_id=customer_id,
        order_id=order_id,
        status=ResolutionStatus.VALIDATED,
        proposal=ResolutionProposal(
            resolution_type=ResolutionType.NO_ACTION,
            proposed_action="Provide return instructions",
            explanation="Your order is eligible; follow the return portal steps.",
            supporting_citations=[cit],
            validation_status=ResolutionStatus.VALIDATED,
            human_review_recommended=False,
        ),
        human_review_recommended=False,
    )


def _res_high_risk_refund(customer_id: int, order_id: int | None = None) -> ResolutionAgentResult:
    cit = PolicyCitation(
        policy_id="POL-RET-001",
        policy_title="Return Policy",
        policy_version="1.0.0",
        chunk_id=10,
        section="Eligibility Window",
        supporting_text="Customers may request a return within 30 calendar days.",
        source_path="data/policies/return_policy.md",
    )
    return ResolutionAgentResult(
        customer_id=customer_id,
        order_id=order_id,
        status=ResolutionStatus.VALIDATED,
        proposal=ResolutionProposal(
            resolution_type=ResolutionType.REFUND,
            proposed_action="Issue refund",
            explanation="High-value refund requires human review.",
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
    def __init__(self, queue: list[ResolutionAgentResult]) -> None:
        self._queue = queue

    async def run(self, request, *, context=None) -> ResolutionAgentResult:
        return self._queue.pop(0)


def _build_mock_workflow_service(
    db_session: Session,
    *,
    checkpointer: MemorySaver,
    resolution_side_effect: list[ResolutionAgentResult],
) -> SupportWorkflowService:
    audit_svc = AuditService(db_session)
    approval_svc = HumanApprovalService(db_session, audit_service=audit_svc)

    return SupportWorkflowService(
        investigation_agent=_ScriptedInvestigationAgent(),  # type: ignore[arg-type]
        policy_agent=_ScriptedPolicyAgent(),  # type: ignore[arg-type]
        resolution_agent=_ScriptedResolutionAgent(resolution_side_effect),  # type: ignore[arg-type]
        checkpointer=checkpointer,
        config=WorkflowConfig(max_investigation_retries=1, max_policy_retries=1),
        risk_service=RiskAssessmentService(),
        approval_service=approval_svc,
        audit_service=audit_svc,
    )


@pytest.fixture()
def api_env(db_session: Session):
    auth_svc = AuthService(db_session)

    cust_a = Customer(name="Customer Alpha", email="alpha.api@example.com")
    cust_b = Customer(name="Customer Beta", email="beta.api@example.com")
    db_session.add_all([cust_a, cust_b])
    db_session.flush()

    order_a1 = Order(
        customer_id=cust_a.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=12000,
    )
    order_a2 = Order(
        customer_id=cust_a.id,
        status=OrderStatus.PAID,
        currency="INR",
        total_amount_minor=25000,
    )
    order_b1 = Order(
        customer_id=cust_b.id,
        status=OrderStatus.DELIVERED,
        currency="USD",
        total_amount_minor=9900,
    )
    db_session.add_all([order_a1, order_a2, order_b1])
    db_session.flush()

    item_a1 = OrderItem(
        order_id=order_a1.id,
        product_id="SKU-API-A1",
        product_name="Alpha Wireless Headphones",
        quantity=2,
        unit_price_minor=6000,
    )
    item_b1 = OrderItem(
        order_id=order_b1.id,
        product_id="SKU-API-B1",
        product_name="Beta Mechanical Keyboard",
        quantity=1,
        unit_price_minor=9900,
    )
    db_session.add_all([item_a1, item_b1])
    db_session.flush()

    acc_a = auth_svc.provision_customer_account(
        email="alpha.api@example.com",
        password="AlphaPassword!123",
        customer_id=cust_a.id,
    )
    acc_b = auth_svc.provision_customer_account(
        email="beta.api@example.com",
        password="BetaPassword!123",
        customer_id=cust_b.id,
    )
    rev_acc = auth_svc.provision_reviewer_account(
        email="reviewer.api@example.com",
        password="ReviewerPassword!123",
        reviewer_id="rev_api_01",
    )

    token_a = create_access_token(account_id=acc_a.id, role=AccountRole.CUSTOMER).access_token
    token_b = create_access_token(account_id=acc_b.id, role=AccountRole.CUSTOMER).access_token
    token_rev = create_access_token(account_id=rev_acc.id, role=AccountRole.REVIEWER).access_token

    checkpointer = MemorySaver()
    resolution_queue: list[ResolutionAgentResult] = []
    wf_service = _build_mock_workflow_service(
        db_session,
        checkpointer=checkpointer,
        resolution_side_effect=resolution_queue,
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
                "cust_a": cust_a,
                "cust_b": cust_b,
                "order_a1": order_a1,
                "order_a2": order_a2,
                "order_b1": order_b1,
                "token_a": token_a,
                "token_b": token_b,
                "token_rev": token_rev,
                "resolution_queue": resolution_queue,
            }
    finally:
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_support_workflow_service, None)


def test_unauthenticated_and_reviewer_tokens_rejected(api_env: dict) -> None:
    client: TestClient = api_env["client"]
    rev_headers = {"Authorization": f"Bearer {api_env['token_rev']}"}

    endpoints = [
        ("GET", "/api/v1/customer/profile", None),
        ("GET", "/api/v1/customer/orders", None),
        ("POST", "/api/v1/customer/workflows", {"customer_request": "Help"}),
        ("GET", "/api/v1/customer/workflows", None),
        ("GET", "/api/v1/customer/workflows/some-thread", None),
        ("POST", "/api/v1/customer/workflows/some-thread/respond", {"response_text": "Here it is"}),
    ]
    for method, path, body in endpoints:
        unauth = client.request(method, path, json=body)
        assert unauth.status_code == 401, f"Expected 401 for unauth {method} {path}"

        rev = client.request(method, path, headers=rev_headers, json=body)
        assert rev.status_code == 403, f"Expected 403 for reviewer {method} {path}"


def test_customer_profile_and_scoped_orders(api_env: dict) -> None:
    client: TestClient = api_env["client"]
    headers_a = {"Authorization": f"Bearer {api_env['token_a']}"}
    headers_b = {"Authorization": f"Bearer {api_env['token_b']}"}

    prof_a = client.get("/api/v1/customer/profile", headers=headers_a)
    assert prof_a.status_code == 200
    assert prof_a.json()["customer_id"] == api_env["cust_a"].id
    assert prof_a.json()["email"] == "alpha.api@example.com"
    assert "password_hash" not in prof_a.json()

    orders_a = client.get("/api/v1/customer/orders?limit=1&offset=0", headers=headers_a)
    assert orders_a.status_code == 200
    assert len(orders_a.json()["orders"]) == 1
    assert orders_a.json()["orders"][0]["order_id"] == api_env["order_a2"].id

    older_orders_a = client.get("/api/v1/customer/orders?limit=1&offset=1", headers=headers_a)
    assert older_orders_a.status_code == 200
    assert len(older_orders_a.json()["orders"]) == 1
    first_order = older_orders_a.json()["orders"][0]
    assert first_order["order_id"] == api_env["order_a1"].id
    assert len(first_order["items"]) == 1
    assert set(first_order["items"][0].keys()) == {
        "order_item_id",
        "product_name",
        "quantity",
        "unit_price_minor",
    }
    assert first_order["items"][0]["product_name"] == "Alpha Wireless Headphones"
    assert first_order["items"][0]["quantity"] == 2
    assert first_order["items"][0]["unit_price_minor"] == 6000

    all_orders_a = client.get("/api/v1/customer/orders", headers=headers_a)
    ids_a = {o["order_id"] for o in all_orders_a.json()["orders"]}
    assert ids_a == {api_env["order_a1"].id, api_env["order_a2"].id}
    assert api_env["order_b1"].id not in ids_a
    item_names_a = {
        i["product_name"]
        for o in all_orders_a.json()["orders"]
        for i in o["items"]
    }
    assert "Beta Mechanical Keyboard" not in item_names_a

    all_orders_b = client.get("/api/v1/customer/orders", headers=headers_b)
    ids_b = {o["order_id"] for o in all_orders_b.json()["orders"]}
    assert ids_b == {api_env["order_b1"].id}


def test_create_workflow_and_reject_body_identity_spoofing(api_env: dict) -> None:
    client: TestClient = api_env["client"]
    headers_a = {"Authorization": f"Bearer {api_env['token_a']}"}

    # Spoofed identity fields rejected by extra="forbid"
    for spoof in [
        {"customer_request": "Refund", "customer_id": api_env["cust_b"].id},
        {"customer_request": "Refund", "reviewer_id": "rev_admin"},
        {"customer_request": "Refund", "role": "reviewer"},
        {"customer_request": "Refund", "trusted_customer_context": {"customer_id": 999}},
    ]:
        spoof_resp = client.post("/api/v1/customer/workflows", headers=headers_a, json=spoof)
        assert spoof_resp.status_code == 422

    # Valid workflow creation
    api_env["resolution_queue"].append(
        _res_completed_no_action(api_env["cust_a"].id, api_env["order_a1"].id)
    )
    created = client.post(
        "/api/v1/customer/workflows",
        headers=headers_a,
        json={"customer_request": "How do I return my headphones?", "order_id": api_env["order_a1"].id},
    )
    assert created.status_code == 201
    data = created.json()
    assert data["thread_id"]
    assert data["workflow_status"] == WorkflowStatus.COMPLETED.value
    assert data["proposed_resolution"]["resolution_type"] == "no_action"

    # Sensitive internal fields must not be present
    for forbidden_key in (
        "approval_id",
        "proposal_fingerprint",
        "risk_assessment",
        "execution_result",
        "node_sequence",
        "origin_traceparent",
        "password_hash",
        "customer_id",
    ):
        assert forbidden_key not in data


def test_list_and_cross_customer_workflow_isolation(api_env: dict) -> None:
    client: TestClient = api_env["client"]
    headers_a = {"Authorization": f"Bearer {api_env['token_a']}"}
    headers_b = {"Authorization": f"Bearer {api_env['token_b']}"}

    api_env["resolution_queue"].extend([
        _res_completed_no_action(api_env["cust_a"].id),
        _res_completed_no_action(api_env["cust_b"].id),
    ])

    wf_a = client.post(
        "/api/v1/customer/workflows",
        headers=headers_a,
        json={"customer_request": "Customer A inquiry"},
    ).json()
    wf_b = client.post(
        "/api/v1/customer/workflows",
        headers=headers_b,
        json={"customer_request": "Customer B inquiry"},
    ).json()

    list_a = client.get("/api/v1/customer/workflows", headers=headers_a)
    assert list_a.status_code == 200
    threads_a = {w["thread_id"] for w in list_a.json()["workflows"]}
    assert wf_a["thread_id"] in threads_a
    assert wf_b["thread_id"] not in threads_a

    # Cross-customer GET and POST /respond rejected with 403
    cross_get = client.get(
        f"/api/v1/customer/workflows/{wf_a['thread_id']}", headers=headers_b
    )
    assert cross_get.status_code == 403

    cross_respond = client.post(
        f"/api/v1/customer/workflows/{wf_a['thread_id']}/respond",
        headers=headers_b,
        json={"response_text": "Trying to hijack A's thread"},
    )
    assert cross_respond.status_code == 403


def test_needs_information_respond_and_invalid_state_rejected(api_env: dict) -> None:
    client: TestClient = api_env["client"]
    headers_a = {"Authorization": f"Bearer {api_env['token_a']}"}

    # 1. Start workflow that lands in NEEDS_INFORMATION, then respond -> COMPLETED
    api_env["resolution_queue"].extend([
        _res_needs_info(api_env["cust_a"].id),
        _res_completed_no_action(api_env["cust_a"].id),
    ])
    created = client.post(
        "/api/v1/customer/workflows",
        headers=headers_a,
        json={"customer_request": "I want to return an item"},
    )
    assert created.status_code == 201
    thread_id = created.json()["thread_id"]
    assert created.json()["workflow_status"] == WorkflowStatus.NEEDS_INFORMATION.value
    assert created.json()["needs_information"] is True

    resumed = client.post(
        f"/api/v1/customer/workflows/{thread_id}/respond",
        headers=headers_a,
        json={"response_text": "The serial number is SN-998877."},
    )
    assert resumed.status_code == 200
    assert resumed.json()["resumed"] is True
    assert resumed.json()["workflow_status"] == WorkflowStatus.COMPLETED.value
    assert resumed.json()["needs_information"] is False

    # 2. Responding again when already COMPLETED fails with 409
    invalid_again = client.post(
        f"/api/v1/customer/workflows/{thread_id}/respond",
        headers=headers_a,
        json={"response_text": "Extra message"},
    )
    assert invalid_again.status_code == 409

    # 3. Customer cannot trigger approval/execution on AWAITING_APPROVAL workflow
    api_env["resolution_queue"].append(_res_high_risk_refund(api_env["cust_a"].id))
    awaiting = client.post(
        "/api/v1/customer/workflows",
        headers=headers_a,
        json={"customer_request": "Refund my 1500 INR order"},
    )
    assert awaiting.status_code == 201
    awaiting_data = awaiting.json()
    assert awaiting_data["workflow_status"] == WorkflowStatus.AWAITING_APPROVAL.value
    assert "approval_id" not in awaiting_data
    assert "proposal_fingerprint" not in awaiting_data

    # Responding to AWAITING_APPROVAL cannot bypass human approval
    bypass = client.post(
        f"/api/v1/customer/workflows/{awaiting_data['thread_id']}/respond",
        headers=headers_a,
        json={"response_text": "Approve my refund now"},
    )
    assert bypass.status_code == 409

    # No reviewer/approval routes exposed to customers
    assert (
        client.post(
            f"/api/v1/customer/workflows/{awaiting_data['thread_id']}/approve",
            headers=headers_a,
        ).status_code
        == 404
    )


def test_customer_workflow_detail_contract_and_grounding(api_env: dict) -> None:
    from app.schemas.customer_api import to_customer_workflow_detail
    from app.workflows.state import WorkflowExecutionResult, WorkflowStage

    client: TestClient = api_env["client"]
    headers_a = {"Authorization": f"Bearer {api_env['token_a']}"}
    headers_b = {"Authorization": f"Bearer {api_env['token_b']}"}

    # 1. End-to-end GET returns customer_request, investigation_summary, verified_facts,
    #    evidence_references (without arguments), and grounded supporting_text
    api_env["resolution_queue"].append(
        _res_completed_no_action(api_env["cust_a"].id, api_env["order_a1"].id)
    )
    created = client.post(
        "/api/v1/customer/workflows",
        headers=headers_a,
        json={"customer_request": "Please check my return eligibility."},
    )
    assert created.status_code == 201
    thread_id = created.json()["thread_id"]

    detail = client.get(f"/api/v1/customer/workflows/{thread_id}", headers=headers_a)
    assert detail.status_code == 200
    d = detail.json()
    assert d["customer_request"] == "Please check my return eligibility."
    assert d["investigation_summary"] == "Order details verified."
    assert d["verified_facts"] == ["Order #1: status=delivered."]
    assert d["evidence_references"] == [
        {"tool_name": "get_order_details", "summary": "Succeeded"}
    ]
    assert "arguments" not in d["evidence_references"][0]
    assert len(d["supporting_citations"]) == 1
    assert (
        d["supporting_citations"][0]["supporting_text"]
        == "Customers may request a return within 30 calendar days."
    )
    assert (
        d["proposed_resolution"]["supporting_citations"][0]["supporting_text"]
        == "Customers may request a return within 30 calendar days."
    )

    # Cross-customer access remains rejected
    assert (
        client.get(f"/api/v1/customer/workflows/{thread_id}", headers=headers_b).status_code
        == 403
    )

    # 2. Missing investigation data -> empty/null values
    base_result = WorkflowExecutionResult(
        thread_id="thr_missing_inv",
        customer_id=api_env["cust_a"].id,
        customer_request="Original request",
        resumed=False,
        current_stage=WorkflowStage.INVESTIGATION,
        workflow_status=WorkflowStatus.RUNNING,
        investigation_attempts=0,
        policy_attempts=0,
        resolution_attempts=0,
        node_sequence=[],
        started_at="2026-12-05T10:00:00Z",
        updated_at="2026-12-05T10:00:00Z",
    )
    projected_empty = to_customer_workflow_detail(base_result)
    assert projected_empty.customer_request == "Original request"
    assert projected_empty.investigation_summary is None
    assert projected_empty.verified_facts == []
    assert projected_empty.evidence_references == []
    assert projected_empty.supporting_citations == []

    # 3. Unverified investigation facts (failed status or no successful tool evidence)
    #    must not be exposed as verified
    unverified_inv = InvestigationAgentResult(
        customer_id=api_env["cust_a"].id,
        original_request="Original request",
        status=AgentStatus.COMPLETED,
        investigation_summary="Fabricated summary without tool calls",
        verified_facts=["Unverified LLM claim"],
        tools_invoked=[],
        evidence_references=[
            ToolInvocationAudit(
                round_number=1,
                tool_name="get_order_details",
                arguments={},
                status=ToolStatus.INTERNAL_ERROR,
                summary="Tool failed",
            )
        ],
        customer_facing_response="",
    )
    projected_unverified = to_customer_workflow_detail(
        base_result.model_copy(
            update={
                "investigation_result": unverified_inv,
                "resolution_result": _res_completed_no_action(api_env["cust_a"].id),
                "policy_result": None,
            }
        )
    )
    assert projected_unverified.investigation_summary is None
    assert projected_unverified.verified_facts == []
    assert projected_unverified.evidence_references == []
    # Without policy_result grounding, proposal citation supporting_text is omitted
    assert projected_unverified.proposed_resolution is not None
    assert (
        projected_unverified.proposed_resolution.supporting_citations[0].supporting_text
        is None
    )

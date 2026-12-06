from __future__ import annotations

from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
from pydantic import SecretStr
from sqlalchemy.orm import Session

from app.agents import (
    AgentError,
    AgentErrorCode,
    AgentStatus,
    InvestigationAgent,
    InvestigationAgentResult,
    PolicyAgent,
    PolicyAgentError,
    PolicyAgentErrorCode,
    PolicyAgentResult,
    PolicyAgentStatus,
    ResolutionAgent,
    ResolutionAgentResult,
    ResolutionProposal,
    ResolutionStatus,
    ResolutionType,
)
from app.api.dependencies.workflows import get_support_workflow_service
from app.auth import AuthService, create_access_token
from app.core.config import settings
from app.db.models import AccountRole, Base, Customer, Order, OrderStatus
from app.db.session import SessionLocal, engine, get_db
from app.main import app
from app.tools import create_trusted_customer_context
from app.workflows import (
    SupportWorkflowService,
    WorkflowStage,
    WorkflowStartRequest,
    WorkflowStatus,
)
from app.workflows.nodes import SupportWorkflowNodes

_TEST_JWT_SECRET = "test-escalation-jwt-secret-with-32-plus-bytes!"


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


class _StubInvAgent(InvestigationAgent):
    def __init__(self, result: InvestigationAgentResult) -> None:
        self._result = result

    async def run(self, request, *, context=None) -> InvestigationAgentResult:
        return self._result.model_copy(update={"customer_id": context.customer_id})


class _StubPolAgent(PolicyAgent):
    def __init__(self, result: PolicyAgentResult) -> None:
        self._result = result

    async def run(self, request, **_kwargs) -> PolicyAgentResult:
        return self._result


class _StubResAgent(ResolutionAgent):
    def __init__(self, result: ResolutionAgentResult | None = None) -> None:
        self._result = result

    async def run(self, request, *, context=None) -> ResolutionAgentResult:
        if self._result is not None:
            return self._result
        return ResolutionAgentResult(
            customer_id=context.customer_id,
            status=ResolutionStatus.VALIDATED,
            proposal=ResolutionProposal(
                resolution_type=ResolutionType.NO_ACTION,
                proposed_action="No action.",
                explanation="No action.",
                supporting_citations=[],
                validation_status=ResolutionStatus.VALIDATED,
                human_review_recommended=False,
            ),
        )


def _make_nodes() -> SupportWorkflowNodes:
    return SupportWorkflowNodes(
        investigation_agent=_StubInvAgent(
            InvestigationAgentResult(
                customer_id=1,
                original_request="help",
                status=AgentStatus.COMPLETED,
                investigation_summary="ok",
                verified_facts=["Order #1: status=delivered."],
                tools_invoked=[],
                evidence_references=[],
                customer_facing_response="ok",
            )
        ),
        policy_agent=_StubPolAgent(PolicyAgentResult(status=PolicyAgentStatus.ASSESSED)),
        resolution_agent=_StubResAgent(),
    )


@pytest.mark.anyio
async def test_investigation_needs_clarification_preserves_customer_message_in_workflow(
    db_session: Session,
) -> None:
    cust = Customer(name="Clarify Cust", email="clarify.esc@example.com")
    db_session.add(cust)
    db_session.flush()

    clarification_msg = "Please provide the order ID or item name you would like to return."
    inv_result = InvestigationAgentResult(
        customer_id=cust.id,
        original_request="I received the product and would like to return it.",
        status=AgentStatus.NEEDS_CLARIFICATION,
        investigation_summary="Clarification required after 1 round(s) with no verified facts.",
        verified_facts=[],
        tools_invoked=[],
        evidence_references=[],
        customer_facing_response=clarification_msg,
        needs_escalation=False,
        error=None,
    )

    svc = SupportWorkflowService(
        investigation_agent=_StubInvAgent(inv_result),
        policy_agent=_StubPolAgent(PolicyAgentResult(status=PolicyAgentStatus.UNDETERMINED)),
        resolution_agent=_StubResAgent(),
        checkpointer=MemorySaver(),
    )

    ctx = create_trusted_customer_context(
        cust.id, auth_source="test", authenticated=True
    )
    started = await svc.start_workflow(
        WorkflowStartRequest(
            customer_request="I received the product and would like to return it.",
        ),
        context=ctx,
    )

    assert started.workflow_status == WorkflowStatus.ESCALATED
    assert started.current_stage == WorkflowStage.ESCALATION
    assert started.escalation_reason == clarification_msg

    persisted = await svc.get_workflow_state(started.thread_id, context=ctx)
    assert persisted is not None
    assert persisted.escalation_reason == clarification_msg


@pytest.mark.anyio
async def test_escalation_node_investigation_needs_clarification_fallback() -> None:
    nodes = _make_nodes()
    out = await nodes.escalation_node(
        {
            "node_sequence": ["investigation_node"],
            "escalation_reason": None,
            "investigation_result": {
                "status": AgentStatus.NEEDS_CLARIFICATION.value,
                "customer_facing_response": "   ",
                "needs_escalation": False,
            },
        },
        config={},
    )
    assert out["workflow_status"] == WorkflowStatus.ESCALATED.value
    assert out["escalation_reason"] == "Investigation requires additional customer information."


@pytest.mark.anyio
async def test_escalation_node_investigation_partial_and_failed_hide_internal_errors() -> None:
    nodes = _make_nodes()

    partial_out = await nodes.escalation_node(
        {
            "node_sequence": ["investigation_node"],
            "escalation_reason": None,
            "investigation_result": {
                "status": AgentStatus.PARTIAL.value,
                "needs_escalation": True,
                "customer_facing_response": "Partial text",
                "error": {
                    "code": AgentErrorCode.TOOL_EXECUTION_FAILURE.value,
                    "message": "INTERNAL_SQL_ERROR: secret_dsn=postgres://admin:pw@db",
                },
            },
        },
        config={},
    )
    assert partial_out["escalation_reason"] == "Investigation could not be completed and requires human review."
    assert "INTERNAL_SQL_ERROR" not in partial_out["escalation_reason"]
    assert "secret_dsn" not in partial_out["escalation_reason"]

    failed_out = await nodes.escalation_node(
        {
            "node_sequence": ["investigation_node"],
            "escalation_reason": None,
            "investigation_result": {
                "status": AgentStatus.FAILED.value,
                "needs_escalation": True,
                "error": {
                    "code": AgentErrorCode.MODEL_RESPONSE_FAILURE.value,
                    "message": "RAW_OLLAMA_TRACEBACK: http://127.0.0.1:11434/api/chat",
                },
            },
        },
        config={},
    )
    assert (
        failed_out["escalation_reason"]
        == "Investigation could not be completed due to a technical issue and has been escalated for human review."
    )
    assert "RAW_OLLAMA_TRACEBACK" not in failed_out["escalation_reason"]
    assert "127.0.0.1" not in failed_out["escalation_reason"]


@pytest.mark.anyio
async def test_escalation_node_policy_uncertainty_conflict_and_failure() -> None:
    nodes = _make_nodes()

    conflict_with_expl = await nodes.escalation_node(
        {
            "node_sequence": ["investigation_node", "policy_node"],
            "escalation_reason": None,
            "policy_result": {
                "status": PolicyAgentStatus.CONFLICTING_EVIDENCE.value,
                "uncertainty_explanation": "Two return windows conflict for this item category.",
            },
        },
        config={},
    )
    assert (
        conflict_with_expl["escalation_reason"]
        == "Two return windows conflict for this item category."
    )

    conflict_fallback = await nodes.escalation_node(
        {
            "node_sequence": ["investigation_node", "policy_node"],
            "escalation_reason": None,
            "policy_result": {
                "status": PolicyAgentStatus.CONFLICTING_EVIDENCE.value,
                "uncertainty_explanation": None,
            },
        },
        config={},
    )
    assert conflict_fallback["escalation_reason"] == "Conflicting policy evidence requires human review."

    undetermined_out = await nodes.escalation_node(
        {
            "node_sequence": ["investigation_node", "policy_node"],
            "escalation_reason": None,
            "policy_result": {
                "status": PolicyAgentStatus.UNDETERMINED.value,
                "uncertainty_explanation": "Delivery date is missing from policy evidence.",
            },
        },
        config={},
    )
    assert (
        undetermined_out["escalation_reason"]
        == "Delivery date is missing from policy evidence."
    )

    pol_failed_out = await nodes.escalation_node(
        {
            "node_sequence": ["investigation_node", "policy_node"],
            "escalation_reason": None,
            "policy_result": {
                "status": PolicyAgentStatus.FAILED.value,
                "error": {
                    "code": PolicyAgentErrorCode.PROVIDER_UNAVAILABLE.value,
                    "message": "INTERNAL_VECTOR_STORE_TIMEOUT",
                },
            },
        },
        config={},
    )
    assert (
        pol_failed_out["escalation_reason"]
        == "Policy evaluation could not be completed and has been escalated for human review."
    )
    assert "INTERNAL_VECTOR_STORE_TIMEOUT" not in pol_failed_out["escalation_reason"]


@pytest.mark.anyio
async def test_escalation_node_preserves_existing_specific_reason_and_fallback() -> None:
    nodes = _make_nodes()

    preserved = await nodes.escalation_node(
        {
            "node_sequence": ["investigation_node", "policy_node", "resolution_node"],
            "escalation_reason": "Order is outside the 30-day return window.",
            "policy_result": {
                "status": PolicyAgentStatus.CONFLICTING_EVIDENCE.value,
                "uncertainty_explanation": "Should not overwrite existing reason.",
            },
        },
        config={},
    )
    assert preserved["escalation_reason"] == "Order is outside the 30-day return window."

    generic_fallback = await nodes.escalation_node(
        {
            "node_sequence": [],
            "escalation_reason": None,
        },
        config={},
    )
    assert generic_fallback["escalation_reason"] == "Workflow escalated for human review."


def test_customer_workflow_detail_api_returns_specific_escalation_reason(
    db_session: Session,
) -> None:
    cust = Customer(name="API Escalate Cust", email="api.escalate@example.com")
    db_session.add(cust)
    db_session.flush()

    order = Order(
        customer_id=cust.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=150000,
    )
    db_session.add(order)
    db_session.flush()

    auth_svc = AuthService(db_session)
    account = auth_svc.provision_customer_account(
        email="api.escalate@example.com",
        password="EscalatePassword!123",
        customer_id=cust.id,
    )

    clarification_msg = "Could you confirm which item in your order you want to return?"
    inv_result = InvestigationAgentResult(
        customer_id=cust.id,
        original_request="I received the product and would like to return it and request a refund.",
        status=AgentStatus.NEEDS_CLARIFICATION,
        investigation_summary="Clarification required after 1 round(s) with no verified facts.",
        verified_facts=[],
        tools_invoked=[],
        evidence_references=[],
        customer_facing_response=clarification_msg,
        needs_escalation=False,
        error=None,
    )

    wf_service = SupportWorkflowService(
        investigation_agent=_StubInvAgent(inv_result),
        policy_agent=_StubPolAgent(PolicyAgentResult(status=PolicyAgentStatus.UNDETERMINED)),
        resolution_agent=_StubResAgent(),
        checkpointer=MemorySaver(),
    )

    def _override_db() -> Generator[Session, None, None]:
        yield db_session

    async def _override_wf() -> SupportWorkflowService:
        return wf_service

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_support_workflow_service] = _override_wf
    try:
        client = TestClient(app)
        token = create_access_token(
            account_id=account.id,
            role=AccountRole.CUSTOMER,
        ).access_token
        headers = {"Authorization": f"Bearer {token}"}

        create_resp = client.post(
            "/api/v1/customer/workflows",
            json={
                "customer_request": "I received the product and would like to return it and request a refund.",
                "order_id": order.id,
            },
            headers=headers,
        )
        assert create_resp.status_code == 201
        thread_id = create_resp.json()["thread_id"]

        detail_resp = client.get(
            f"/api/v1/customer/workflows/{thread_id}",
            headers=headers,
        )
        assert detail_resp.status_code == 200
        body = detail_resp.json()
        assert body["workflow_status"] == "escalated"
        assert body["current_stage"] == "escalation"
        assert body["escalation_reason"] == clarification_msg
    finally:
        app.dependency_overrides.clear()

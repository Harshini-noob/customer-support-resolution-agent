from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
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
from app.api.dependencies.workflows import (
    get_default_payment_gateway,
    get_default_shipping_gateway,
    get_support_workflow_service,
)
from app.auth import AuthService, create_access_token
from app.core.config import settings
from app.db.models import (
    AccountRole,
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
from app.integrations import (
    MockPaymentProvider,
    MockPaymentScenario,
    MockShippingProvider,
    PaymentIntegrationGateway,
    ShippingIntegrationGateway,
)
from app.integrations.execution_authorization import ExecutionAuthorization
from app.main import app
from app.schemas.refund import RefundItemRequest
from app.schemas.risk_approval import (
    RiskAssessmentResult,
    RiskLevel,
    RiskReasonCode,
    VerificationOutcomeStatus,
)
from app.services.dependencies import create_repository_bundle
from app.services.exceptions import BusinessRuleViolationError, OwnershipError
from app.services.outcome_verification_service import OutcomeVerificationService
from app.services.refund_calculation_service import RefundCalculationService
from app.services.safe_execution_service import SafeExecutionService
from app.tools import ToolStatus, create_trusted_customer_context
from app.workflows import WorkflowStartRequest, WorkflowStatus

_TEST_JWT_SECRET = "test-wiring-jwt-secret-with-at-least-32-bytes!"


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


def _inv_ok(customer_id: int) -> InvestigationAgentResult:
    return InvestigationAgentResult(
        customer_id=customer_id,
        original_request="Refund my order",
        status=AgentStatus.COMPLETED,
        investigation_summary="Order delivered and captured.",
        verified_facts=["Order delivered 2 days ago."],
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
        chunk_id=1,
        section="Eligibility",
        supporting_text="Eligible within 30 days.",
        source_path="data/policies/return_policy.md",
    )
    return PolicyAgentResult(
        status=PolicyAgentStatus.ASSESSED,
        assessments=[
            PolicyAssessment(
                policy_id="POL-RET-001",
                applicable=True,
                relevant_conditions=["Within 30 days"],
                supporting_evidence=["Delivered 2 days ago"],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="Eligible.",
                citations=[cit],
            )
        ],
        supporting_citations=[cit],
        human_review_recommended=False,
    )


def _res_refund(customer_id: int, order_id: int) -> ResolutionAgentResult:
    cit = PolicyCitation(
        policy_id="POL-RET-001",
        policy_title="Return Policy",
        policy_version="1.0.0",
        chunk_id=1,
        section="Eligibility",
        supporting_text="Eligible within 30 days.",
        source_path="data/policies/return_policy.md",
    )
    return ResolutionAgentResult(
        customer_id=customer_id,
        order_id=order_id,
        status=ResolutionStatus.VALIDATED,
        proposal=ResolutionProposal(
            resolution_type=ResolutionType.REFUND,
            proposed_action="Issue refund",
            explanation="Refund requires supervisor approval.",
            supporting_citations=[cit],
            estimated_refund_minor=150000,
            currency="INR",
            validation_status=ResolutionStatus.VALIDATED,
            human_review_recommended=True,
        ),
        human_review_recommended=True,
    )


class _FakeInv:
    async def run(self, request, *, context=None) -> InvestigationAgentResult:
        return _inv_ok(context.customer_id)


class _FakePol:
    async def run(self, request) -> PolicyAgentResult:
        return _pol_ok()


class _FakeRes:
    def __init__(self, order_id: int) -> None:
        self._order_id = order_id

    async def run(self, request, *, context=None) -> ResolutionAgentResult:
        return _res_refund(context.customer_id, self._order_id)


@pytest.mark.anyio
async def test_default_dependency_wires_mock_execution_and_verification(
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        settings,
        "WORKFLOW_CHECKPOINT_DB_PATH",
        str(tmp_path / "default_dep_checkpoints.db"),
    )
    gw_pay = get_default_payment_gateway()
    gw_ship = get_default_shipping_gateway()
    assert isinstance(gw_pay._provider, MockPaymentProvider)
    assert isinstance(gw_ship._provider, MockShippingProvider)

    gen = get_support_workflow_service(db_session)
    wf_service = await anext(gen)
    try:
        nodes = wf_service._graph.nodes  # type: ignore[attr-defined]
        assert "execution_node" in nodes
        assert "verification_node" in nodes
    finally:
        await gen.aclose()


def test_http_reviewer_approve_executes_via_mock_payment_provider(
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        settings,
        "WORKFLOW_CHECKPOINT_DB_PATH",
        str(tmp_path / "http_exec_checkpoints.db"),
    )
    get_default_payment_gateway.cache_clear()
    get_default_shipping_gateway.cache_clear()

    customer = Customer(name="Wiring Test", email="wiring.test@example.com")
    db_session.add(customer)
    db_session.flush()

    order = Order(
        customer_id=customer.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=150000,
        delivered_at=datetime.now(UTC) - timedelta(days=2),
    )
    db_session.add(order)
    db_session.flush()

    item = OrderItem(
        order_id=order.id,
        product_id="SKU-WIR-01",
        product_name="Monitor",
        quantity=1,
        unit_price_minor=150000,
    )
    payment = Payment(
        order_id=order.id,
        provider_reference="pay_wiring_01",
        status=PaymentStatus.CAPTURED,
        amount_minor=150000,
        currency="INR",
    )
    db_session.add_all([item, payment])
    db_session.flush()

    auth_svc = AuthService(db_session)
    rev_acc = auth_svc.provision_reviewer_account(
        email="rev.wiring@example.com",
        password="RevWiringPassword!123",
        reviewer_id="rev_wiring_01",
    )
    rev_token = create_access_token(
        account_id=rev_acc.id, role=AccountRole.REVIEWER
    ).access_token

    monkeypatch.setattr(
        "app.api.dependencies.workflows.InvestigationAgent",
        lambda *args, **kwargs: _FakeInv(),
    )
    monkeypatch.setattr(
        "app.api.dependencies.workflows.PolicyAgent",
        lambda *args, **kwargs: _FakePol(),
    )
    monkeypatch.setattr(
        "app.api.dependencies.workflows.ResolutionAgent",
        lambda *args, **kwargs: _FakeRes(order.id),
    )

    def _override_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    try:
        with TestClient(app) as client:
            # Run the setup on the TestClient's own event loop so it shares the
            # lifespan-managed checkpointer pool exactly like a real request would.
            async def _start() -> str:
                async for svc in get_support_workflow_service(db_session):
                    res = await svc.start_workflow(
                        WorkflowStartRequest(
                            customer_request="Please refund my monitor.",
                            order_id=order.id,
                            selected_refund_items=[
                                RefundItemRequest(order_item_id=item.id, quantity=1)
                            ],
                        ),
                        context=create_trusted_customer_context(
                            customer.id, auth_source="test_wiring", authenticated=True
                        ),
                    )
                    assert res.workflow_status == WorkflowStatus.AWAITING_APPROVAL
                    return res.thread_id
                raise AssertionError("get_support_workflow_service yielded nothing")

            thread_id = client.portal.call(_start)

            headers = {"Authorization": f"Bearer {rev_token}"}
            resp = client.post(
                f"/api/v1/reviewer/workflows/{thread_id}/approve",
                headers=headers,
                json={"comments": "Approved via default mock wiring"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["workflow_status"] == WorkflowStatus.COMPLETED.value
            assert body["approval_status"] == ApprovalStatus.APPROVED.value
            assert body["execution_status"]["executed"] is True
            assert body["execution_status"]["verification_status"] == "succeeded"
            assert body["execution_status"]["amount_minor"] == 150000

            # Duplicate approval rejected (idempotency / replay guard intact)
            dup = client.post(
                f"/api/v1/reviewer/workflows/{thread_id}/approve",
                headers=headers,
                json={"comments": "Replay"},
            )
            assert dup.status_code == 409
    finally:
        app.dependency_overrides.pop(get_db, None)


def test_forged_authorization_rejected_and_pending_provider_not_marked_verified(
    db_session: Session,
) -> None:
    provider = MockPaymentProvider()
    gateway = PaymentIntegrationGateway(provider)
    repos = create_repository_bundle(db_session)
    refund_svc = RefundCalculationService(repos)
    exec_svc = SafeExecutionService(
        payment_gateway=gateway,
        refund_service=refund_svc,
    )
    ver_svc = OutcomeVerificationService(payment_gateway=gateway)

    proposal = _res_refund(1, 1).proposal
    assert proposal is not None
    risk = RiskAssessmentResult(
        risk_level=RiskLevel.HIGH,
        reason_codes=[RiskReasonCode.AMOUNT_ABOVE_MANDATORY_THRESHOLD],
        risk_factors=["High value"],
        automatic_execution_allowed=False,
        human_approval_required=True,
        explanation="Needs approval",
    )

    forged_auth = ExecutionAuthorization(
        customer_id=1,
        workflow_id="thr_forged",
        proposal_fingerprint="bad",
        action_type=ResolutionType.REFUND,
        amount_minor=150000,
        currency="INR",
        risk_assessment=risk,
        approval_id="apr_forged",
        expires_at=datetime.now(UTC) + timedelta(minutes=5),
    )
    with pytest.raises(BusinessRuleViolationError):
        exec_svc.execute_refund(
            authorization=forged_auth,
            customer_id=1,
            workflow_id="thr_forged",
            order_id=1,
            proposal=proposal,
            selected_items=[RefundItemRequest(order_item_id=1, quantity=1)],
        )

    # Pending provider outcome is never reported as verified success
    provider.configure_scenario("pay_pending_01", MockPaymentScenario.PENDING)
    pending_res = ver_svc.verify_payment_refund("ref_does_not_exist")
    assert pending_res.confirmed is False
    assert pending_res.status in (
        VerificationOutcomeStatus.PENDING,
        VerificationOutcomeStatus.UNKNOWN,
        VerificationOutcomeStatus.FAILED,
    )

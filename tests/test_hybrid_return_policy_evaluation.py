from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.investigation_agent import InvestigationAgent
from app.agents.policy_agent import (
    PolicyAgent,
    _LLMAssessmentItem,
    _LLMCitationRef,
    _LLMPolicyAssessmentPayload,
)
from app.agents.policy_agent_schemas import (
    PolicyAgentConfig,
    PolicyAgentErrorCode,
    PolicyAgentRequest,
    PolicyAgentStatus,
    PolicyEligibilityInterpretation,
)
from app.agents.resolution_agent import ResolutionAgent, _LLMResolutionPayload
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
    PolicyCategory,
    PolicyStatus,
    Return,
    ReturnStatus,
)
from app.db.models.enums import ResolutionType
from app.db.session import SessionLocal, engine
from app.integrations import (
    MockPaymentProvider,
    MockShippingProvider,
    PaymentIntegrationGateway,
    ShippingIntegrationGateway,
)
from app.llm.schemas import LLMTokenUsage, StructuredOutputResult
from app.schemas.policy import PolicyRetrievalStatus
from app.schemas.return_eligibility import ReturnEligibilityReasonCode, ReturnEligibilityResult
from app.services.audit_service import AuditService
from app.services.dependencies import create_repository_bundle
from app.services.human_approval_service import HumanApprovalService
from app.services.refund_calculation_service import RefundCalculationService
from app.services.return_eligibility_service import ReturnEligibilityService
from app.services.risk_assessment_service import RiskAssessmentService
from app.services.safe_execution_service import SafeExecutionService
from app.tools import ToolStatus, create_trusted_customer_context
from app.tools.schemas import PolicyEvidenceItem, RetrievePolicyEvidenceOutput, ToolResult
from app.workflows import SupportWorkflowService, WorkflowStartRequest, WorkflowStatus

_CHUNK_543 = (
    "## 1. Eligibility Window\n\n"
    "Customers may request a return within 30 calendar days from the recorded UTC delivery date (Order.delivered_at) for eligible electronics purchases."
)
_CHUNK_544 = (
    "## 2. Mandatory Conditions\n\n"
    "- The order status must be delivered with a valid Order.delivered_at timestamp.\n"
    "- Orders missing a valid delivery timestamp or not yet delivered are not eligible for automatic approval.\n"
    "- At most one active return (requested, approved, in_transit, received) may exist per order; orders with a completed return are not eligible."
)
_CHUNK_545 = (
    "## 3. Exceptions\n\n"
    "Return requests submitted outside the 30-day window or involving special circumstances require human supervisor review and are never auto-approved."
)
_REF_541 = (
    "## 2. Refundable Balance\n\n"
    "- Only captured and partially_refunded payments contribute to the remaining refundable balance (amount_minor - refunded_amount_minor)."
)
_REF_542 = (
    "## 3. Allocation & Approval\n\n"
    "- Refunds are allocated chronologically (FIFO) across verified captured payments.\n"
    "- All refund proposals require explicit human approval before external payment execution."
)
_WAR_601 = "## 1. Warranty\n\nManufacturer defects are covered for 12 months."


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


class _FakePolicyRegistry:
    def __init__(self, evidence: list[PolicyEvidenceItem]) -> None:
        self._evidence = evidence

    def has_tool(self, name: str) -> bool:
        return name == "retrieve_policy_evidence"

    def invoke(self, name: str, args: dict, **_kwargs) -> ToolResult[RetrievePolicyEvidenceOutput]:
        cat = args.get("category")
        matched = [ev for ev in self._evidence if cat is None or ev.category.value == cat]
        return ToolResult(
            tool_name=name,
            status=ToolStatus.SUCCESS,
            summary=f"Found {len(matched)} chunk(s).",
            data=RetrievePolicyEvidenceOutput(
                query=args.get("query", ""),
                retrieval_status=(
                    PolicyRetrievalStatus.EVIDENCE_FOUND
                    if matched
                    else PolicyRetrievalStatus.NO_RELEVANT_EVIDENCE
                ),
                total_evidence_count=len(matched),
                retrieved_at=datetime.now(UTC),
                evidence=matched,
            ),
        )


class _CountingLLM:
    def __init__(self, payload: _LLMPolicyAssessmentPayload | None = None) -> None:
        self._payload = payload or _LLMPolicyAssessmentPayload()
        self.call_count = 0
        self.seen_prompts: list[str] = []
        self.seen_configs: list[object] = []

    async def generate(self, request):
        raise AssertionError("Not used")

    async def generate_structured(self, messages, schema, *, config=None, max_retries=None):
        self.call_count += 1
        self.seen_prompts.append(messages[-1].content)
        self.seen_configs.append(config)
        return StructuredOutputResult(
            parsed=self._payload,
            raw_content="{}",
            attempts=1,
            model="qwen2.5:3b",
            provider="ollama",
            usage=LLMTokenUsage(),
        )


def _ev(
    chunk_id: int,
    policy_id: str,
    title: str,
    category: PolicyCategory,
    section: str,
    content: str,
    distance: float = 0.2,
) -> PolicyEvidenceItem:
    return PolicyEvidenceItem(
        chunk_id=chunk_id,
        document_id=1 if policy_id == "POL-RET-001" else (2 if policy_id == "POL-REF-001" else 3),
        policy_id=policy_id,
        title=title,
        version="1.0.0",
        category=category,
        section=section,
        chunk_index=0,
        content=content,
        cosine_distance=distance,
        similarity_score=1.0 - distance,
        effective_from=datetime(2026, 1, 1, tzinfo=UTC),
        status=PolicyStatus.PUBLISHED,
        source_path=f"data/policies/{policy_id.lower()}.md",
    )


def _all_ret_chunks() -> list[PolicyEvidenceItem]:
    return [
        _ev(543, "POL-RET-001", "Standard Electronics Return Policy", PolicyCategory.RETURN, "1. Eligibility Window", _CHUNK_543, 0.15),
        _ev(544, "POL-RET-001", "Standard Electronics Return Policy", PolicyCategory.RETURN, "2. Mandatory Conditions", _CHUNK_544, 0.18),
        _ev(545, "POL-RET-001", "Standard Electronics Return Policy", PolicyCategory.RETURN, "3. Exceptions", _CHUNK_545, 0.21),
    ]


def _all_ref_chunks() -> list[PolicyEvidenceItem]:
    return [
        _ev(541, "POL-REF-001", "Payment Verification and Refund Calculation Policy", PolicyCategory.REFUND, "2. Refundable Balance", _REF_541, 0.22),
        _ev(542, "POL-REF-001", "Payment Verification and Refund Calculation Policy", PolicyCategory.REFUND, "3. Allocation & Approval", _REF_542, 0.24),
    ]


def _war_chunk() -> PolicyEvidenceItem:
    return _ev(601, "POL-WAR-001", "Warranty Policy", PolicyCategory.WARRANTY, "1. Warranty", _WAR_601, 0.30)


def _seed_order(
    db_session: Session,
    *,
    status: OrderStatus = OrderStatus.DELIVERED,
    delivered_at: datetime | None = None,
    return_status: ReturnStatus | None = None,
    with_payment: bool = True,
) -> tuple[Customer, Order, OrderItem]:
    cust = Customer(name="Ret Hybrid", email=f"ret.hybrid.{datetime.now(UTC).timestamp()}@example.com")
    db_session.add(cust)
    db_session.flush()

    order = Order(
        customer_id=cust.id,
        status=status,
        currency="INR",
        total_amount_minor=150000,
        delivered_at=delivered_at,
    )
    db_session.add(order)
    db_session.flush()

    item = OrderItem(
        order_id=order.id,
        product_id="SKU-RET-1",
        product_name="Studio Headphones",
        quantity=1,
        unit_price_minor=150000,
    )
    db_session.add(item)
    if with_payment:
        db_session.add(
            Payment(
                order_id=order.id,
                amount_minor=150000,
                refunded_amount_minor=0,
                currency="INR",
                status=PaymentStatus.CAPTURED,
                provider_reference="pay_ret_1",
            )
        )
    if return_status is not None:
        db_session.add(
            Return(
                order_id=order.id,
                status=return_status,
            )
        )
    db_session.flush()
    return cust, order, item


def test_policy_agent_config_default_max_tokens_is_512() -> None:
    cfg = PolicyAgentConfig()
    assert cfg.max_tokens == 512


@pytest.mark.anyio
async def test_day_30_eligible_zero_llm_calls(db_session: Session) -> None:
    now = datetime.now(UTC)
    cust, order, _ = _seed_order(db_session, delivered_at=now - timedelta(days=30))
    elig = ReturnEligibilityService(create_repository_bundle(db_session)).evaluate_return_eligibility(
        cust.id, order.id, evaluated_at=now
    )
    assert elig.eligible is True
    assert elig.days_since_delivery == 30

    llm = _CountingLLM()
    agent = PolicyAgent(llm, _FakePolicyRegistry(_all_ret_chunks()))
    res = await agent.run(
        PolicyAgentRequest(
            customer_request="I would like to return my headphones.",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.RETURN],
            return_eligibility=elig,
        )
    )
    assert llm.call_count == 0
    assert res.status == PolicyAgentStatus.ASSESSED
    assert res.assessments[0].eligibility_interpretation == PolicyEligibilityInterpretation.ELIGIBLE
    assert {c.chunk_id for c in res.assessments[0].citations} == {543, 544}


@pytest.mark.anyio
async def test_day_31_requires_supervisor_review_not_auto_rejection(db_session: Session) -> None:
    now = datetime.now(UTC)
    cust, order, _ = _seed_order(db_session, delivered_at=now - timedelta(days=31))
    elig = ReturnEligibilityService(create_repository_bundle(db_session)).evaluate_return_eligibility(
        cust.id, order.id, evaluated_at=now
    )
    assert elig.reason_code == ReturnEligibilityReasonCode.RETURN_WINDOW_EXPIRED

    llm = _CountingLLM()
    agent = PolicyAgent(llm, _FakePolicyRegistry(_all_ret_chunks()))
    res = await agent.run(
        PolicyAgentRequest(
            customer_request="I would like to return my headphones.",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.RETURN],
            return_eligibility=elig,
        )
    )
    assert llm.call_count == 0
    assert res.status == PolicyAgentStatus.UNDETERMINED
    assert res.human_review_recommended is True
    assert res.assessments[0].eligibility_interpretation == PolicyEligibilityInterpretation.UNDETERMINED
    assert "section 3" in res.assessments[0].explanation.lower()
    assert "supervisor review" in res.assessments[0].explanation.lower()
    assert 545 in {c.chunk_id for c in res.assessments[0].citations}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("status", "days_ago", "return_status", "expected_code"),
    [
        (OrderStatus.SHIPPED, None, None, ReturnEligibilityReasonCode.ORDER_NOT_DELIVERED),
        (OrderStatus.DELIVERED, 5, ReturnStatus.REQUESTED, ReturnEligibilityReasonCode.EXISTING_ACTIVE_RETURN),
        (OrderStatus.DELIVERED, 5, ReturnStatus.COMPLETED, ReturnEligibilityReasonCode.RETURN_ALREADY_COMPLETED),
    ],
)
async def test_mandatory_ineligible_cases_zero_llm_calls(
    db_session: Session,
    status: OrderStatus,
    days_ago: int | None,
    return_status: ReturnStatus | None,
    expected_code: ReturnEligibilityReasonCode,
) -> None:
    now = datetime.now(UTC)
    delivered_at = now - timedelta(days=days_ago) if days_ago is not None else None
    cust, order, _ = _seed_order(
        db_session, status=status, delivered_at=delivered_at, return_status=return_status
    )
    elig = ReturnEligibilityService(create_repository_bundle(db_session)).evaluate_return_eligibility(
        cust.id, order.id, evaluated_at=now
    )
    assert elig.reason_code == expected_code

    llm = _CountingLLM()
    agent = PolicyAgent(llm, _FakePolicyRegistry(_all_ret_chunks()))
    facts = (
        [f"Order #{order.id} delivered_at={delivered_at.isoformat()}."]
        if delivered_at is not None
        else [f"Order #{order.id}: status={status.value}."]
    )
    res = await agent.run(
        PolicyAgentRequest(
            customer_request="Please process a return.",
            verified_facts=facts,
            requested_categories=[PolicyCategory.RETURN],
            return_eligibility=elig,
        )
    )
    assert llm.call_count == 0
    assert res.status == PolicyAgentStatus.ASSESSED
    assert res.assessments[0].eligibility_interpretation == PolicyEligibilityInterpretation.INELIGIBLE
    assert {c.chunk_id for c in res.assessments[0].citations} == {544}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("days_ago", "expected_code"),
    [
        (None, ReturnEligibilityReasonCode.DELIVERY_TIMESTAMP_MISSING),
        (-3, ReturnEligibilityReasonCode.INVALID_DELIVERY_TIMESTAMP),
    ],
)
async def test_missing_and_future_delivery_timestamps_undetermined(
    db_session: Session,
    days_ago: int | None,
    expected_code: ReturnEligibilityReasonCode,
) -> None:
    now = datetime.now(UTC)
    delivered_at = now - timedelta(days=days_ago) if days_ago is not None else None
    cust, order, _ = _seed_order(db_session, delivered_at=delivered_at)
    elig = ReturnEligibilityService(create_repository_bundle(db_session)).evaluate_return_eligibility(
        cust.id, order.id, evaluated_at=now
    )
    assert elig.reason_code == expected_code

    llm = _CountingLLM()
    agent = PolicyAgent(llm, _FakePolicyRegistry(_all_ret_chunks()))
    res = await agent.run(
        PolicyAgentRequest(
            customer_request="Please process a return.",
            verified_facts=[f"Order #{order.id}: status=delivered."],
            requested_categories=[PolicyCategory.RETURN],
            return_eligibility=elig,
        )
    )
    assert llm.call_count == 0
    assert res.status == PolicyAgentStatus.UNDETERMINED
    assert res.human_review_recommended is True
    assert res.assessments[0].eligibility_interpretation == PolicyEligibilityInterpretation.UNDETERMINED
    assert {c.chunk_id for c in res.assessments[0].citations} == {544}


@pytest.mark.anyio
@pytest.mark.parametrize("days_ago", [5, 31])
@pytest.mark.parametrize(
    "special_request",
    [
        "The headphones arrived damaged and cracked.",
        "There is a hardware defect and the item is not working.",
        "Carrier delay caused late delivery.",
        "I have exceptional circumstances and request a supervisor review.",
    ],
)
async def test_special_circumstances_within_and_outside_window_cite_545(
    db_session: Session,
    days_ago: int,
    special_request: str,
) -> None:
    now = datetime.now(UTC)
    cust, order, _ = _seed_order(db_session, delivered_at=now - timedelta(days=days_ago))
    elig = ReturnEligibilityService(create_repository_bundle(db_session)).evaluate_return_eligibility(
        cust.id, order.id, evaluated_at=now
    )

    llm = _CountingLLM()
    agent = PolicyAgent(llm, _FakePolicyRegistry(_all_ret_chunks()))
    res = await agent.run(
        PolicyAgentRequest(
            customer_request=special_request,
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.RETURN],
            return_eligibility=elig,
        )
    )
    assert llm.call_count == 0
    assert res.status == PolicyAgentStatus.UNDETERMINED
    assert res.human_review_recommended is True
    assert res.assessments[0].eligibility_interpretation == PolicyEligibilityInterpretation.UNDETERMINED
    assert "supervisor review" in res.assessments[0].explanation.lower()
    cits = res.assessments[0].citations
    assert len(cits) == 1
    assert cits[0].chunk_id == 545
    assert cits[0].section == "3. Exceptions"
    assert cits[0].supporting_text in _CHUNK_545


@pytest.mark.anyio
async def test_missing_and_invalid_deterministic_context_and_fabricated_citation(
    db_session: Session,
) -> None:
    now = datetime.now(UTC)
    cust, order, _ = _seed_order(db_session, delivered_at=now - timedelta(days=5))

    # 1. Missing deterministic context -> LLM is called, no deterministic auto-approval
    llm_missing = _CountingLLM(
        _LLMPolicyAssessmentPayload(
            assessments=[
                _LLMAssessmentItem(
                    policy_id="POL-RET-001",
                    applicable=True,
                    relevant_conditions=["30 calendar days"],
                    supporting_evidence=[],
                    eligibility_interpretation=PolicyEligibilityInterpretation.UNDETERMINED,
                    explanation="No deterministic context.",
                    citations=[],
                )
            ]
        )
    )
    agent_missing = PolicyAgent(llm_missing, _FakePolicyRegistry(_all_ret_chunks()))
    res_missing = await agent_missing.run(
        PolicyAgentRequest(
            customer_request="Return item.",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.RETURN],
            return_eligibility=None,
        )
    )
    assert llm_missing.call_count == 1
    assert res_missing.status == PolicyAgentStatus.UNDETERMINED

    # 2. Invalid deterministic context (eligible=True with delivered_at=None) -> fail-closed UNDETERMINED
    invalid_elig = ReturnEligibilityResult(
        order_id=order.id,
        customer_id=cust.id,
        order_status=OrderStatus.DELIVERED,
        eligible=True,
        reason_code=ReturnEligibilityReasonCode.ELIGIBLE,
        delivered_at=None,
        days_since_delivery=None,
        return_window_days=30,
        evaluated_at=now,
        explanation="Inconsistent context.",
    )
    llm_invalid = _CountingLLM()
    agent_invalid = PolicyAgent(llm_invalid, _FakePolicyRegistry(_all_ret_chunks()))
    res_invalid = await agent_invalid.run(
        PolicyAgentRequest(
            customer_request="Return item.",
            verified_facts=[f"Order #{order.id}: status=delivered."],
            requested_categories=[PolicyCategory.RETURN],
            return_eligibility=invalid_elig,
        )
    )
    assert llm_invalid.call_count == 0
    assert res_invalid.status == PolicyAgentStatus.UNDETERMINED
    assert res_invalid.human_review_recommended is True

    # 3. Fabricated citation rejected on LLM path
    bad_cit_llm = _CountingLLM(
        _LLMPolicyAssessmentPayload(
            assessments=[
                _LLMAssessmentItem(
                    policy_id="POL-RET-001",
                    applicable=True,
                    relevant_conditions=[],
                    supporting_evidence=[],
                    eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                    explanation="Eligible.",
                    citations=[
                        _LLMCitationRef(
                            policy_id="POL-RET-001",
                            policy_version="1.0.0",
                            chunk_id=543,
                            section="1. Eligibility Window",
                            supporting_text="Fabricated text not in chunk.",
                        )
                    ],
                )
            ]
        )
    )
    bad_agent = PolicyAgent(bad_cit_llm, _FakePolicyRegistry(_all_ret_chunks()))
    res_bad = await bad_agent.run(
        PolicyAgentRequest(
            customer_request="Return item.",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.RETURN],
            return_eligibility=None,
        )
    )
    assert bad_cit_llm.call_count == 1
    assert res_bad.status == PolicyAgentStatus.UNDETERMINED
    assert res_bad.error is not None
    assert res_bad.error.code == PolicyAgentErrorCode.INVALID_CITATION


@pytest.mark.anyio
async def test_both_return_and_refund_zero_llm_and_third_semantic_policy_invokes_llm(
    db_session: Session,
) -> None:
    now = datetime.now(UTC)
    cust, order, item = _seed_order(db_session, delivered_at=now - timedelta(days=5))
    repos = create_repository_bundle(db_session)
    elig = ReturnEligibilityService(repos).evaluate_return_eligibility(cust.id, order.id, evaluated_at=now)
    refund_svc = RefundCalculationService(repos)
    from app.workflows.nodes import SupportWorkflowNodes

    class _NoInv(InvestigationAgent):
        def __init__(self) -> None:
            pass

    class _NoRes(ResolutionAgent):
        def __init__(self) -> None:
            pass

    nodes = SupportWorkflowNodes(
        investigation_agent=_NoInv(),
        policy_agent=PolicyAgent(_CountingLLM(), _FakePolicyRegistry([])),
        resolution_agent=_NoRes(),
        refund_service=refund_svc,
    )
    rv = nodes._build_refund_verification_context(
        customer_id=cust.id,
        order_id=order.id,
        raw_items=[{"order_item_id": item.id, "quantity": 1}],
    )

    # Both POL-RET-001 + POL-REF-001 -> 0 LLM calls
    llm_zero = _CountingLLM()
    agent_zero = PolicyAgent(llm_zero, _FakePolicyRegistry(_all_ret_chunks() + _all_ref_chunks()))
    res_zero = await agent_zero.run(
        PolicyAgentRequest(
            customer_request="I want to return and get a refund.",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.RETURN, PolicyCategory.REFUND],
            return_eligibility=elig,
            refund_verification=rv,
        )
    )
    assert llm_zero.call_count == 0
    assert res_zero.status == PolicyAgentStatus.ASSESSED
    assert {a.policy_id for a in res_zero.assessments} == {"POL-RET-001", "POL-REF-001"}

    # Third semantic policy (POL-WAR-001) -> 1 LLM call with ONLY POL-WAR-001 in prompt
    war_payload = _LLMPolicyAssessmentPayload(
        assessments=[
            _LLMAssessmentItem(
                policy_id="POL-WAR-001",
                applicable=True,
                relevant_conditions=["12 months warranty"],
                supporting_evidence=["Within warranty period"],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="Covered by warranty.",
                citations=[
                    _LLMCitationRef(
                        policy_id="POL-WAR-001",
                        policy_version="1.0.0",
                        chunk_id=601,
                        section="1. Warranty",
                        supporting_text="Manufacturer defects are covered for 12 months.",
                    )
                ],
            )
        ]
    )
    llm_third = _CountingLLM(war_payload)
    agent_third = PolicyAgent(
        llm_third,
        _FakePolicyRegistry(_all_ret_chunks() + _all_ref_chunks() + [_war_chunk()]),
    )
    res_third = await agent_third.run(
        PolicyAgentRequest(
            customer_request="I want to return and get a refund under warranty.",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.RETURN, PolicyCategory.REFUND, PolicyCategory.WARRANTY],
            return_eligibility=elig,
            refund_verification=rv,
        )
    )
    assert llm_third.call_count == 1
    assert "POL-WAR-001" in llm_third.seen_prompts[0]
    assert "POL-RET-001" not in llm_third.seen_prompts[0]
    assert "POL-REF-001" not in llm_third.seen_prompts[0]
    assert llm_third.seen_configs[0].max_tokens == 512
    assert {a.policy_id for a in res_third.assessments} == {"POL-RET-001", "POL-REF-001", "POL-WAR-001"}


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("customer_request", "expected_status", "expected_refund_minor"),
    [
        ("I received the headphones and want to return and refund.", WorkflowStatus.AWAITING_APPROVAL, 150000),
        ("The headphones arrived damaged and I want a refund.", WorkflowStatus.ESCALATED, None),
    ],
)
async def test_e2e_workflow_valid_vs_special_circumstances(
    db_session: Session,
    customer_request: str,
    expected_status: WorkflowStatus,
    expected_refund_minor: int | None,
) -> None:
    now = datetime.now(UTC)
    cust, order, item = _seed_order(db_session, delivered_at=now - timedelta(days=5))
    repos = create_repository_bundle(db_session)
    elig_svc = ReturnEligibilityService(repos)
    refund_svc = RefundCalculationService(repos)
    audit_svc = AuditService(db_session)
    approval_svc = HumanApprovalService(db_session, audit_service=audit_svc)

    gateway = PaymentIntegrationGateway(MockPaymentProvider())
    executed_payment = False
    orig_exec = gateway.execute_authorized_refund

    def _spy_exec(*args, **kwargs):
        nonlocal executed_payment
        executed_payment = True
        return orig_exec(*args, **kwargs)

    gateway.execute_authorized_refund = _spy_exec  # type: ignore[method-assign]
    exec_svc = SafeExecutionService(
        payment_gateway=gateway,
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
                investigation_summary="Verified.",
                verified_facts=[
                    f"Target Order #{order.id}: status=delivered, payments=1, returns=0.",
                    f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}.",
                ],
                tools_invoked=["investigate_customer"],
                evidence_references=[
                    ToolInvocationAudit(
                        round_number=1,
                        tool_name="investigate_customer",
                        arguments={"customer_id": context.customer_id, "order_id": order.id},
                        status=ToolStatus.SUCCESS,
                        summary="Succeeded",
                    )
                ],
                customer_facing_response="Verified.",
            )

    pol_llm = _CountingLLM()
    pol_agent = PolicyAgent(pol_llm, _FakePolicyRegistry(_all_ret_chunks() + _all_ref_chunks()))

    class _StubResLLM:
        async def generate(self, request):
            raise AssertionError("Unused")

        async def generate_structured(self, messages, schema, *, config=None, max_retries=None):
            if expected_status == WorkflowStatus.ESCALATED:
                parsed = _LLMResolutionPayload(
                    resolution_type=ResolutionType.ESCALATION,
                    proposed_action="Escalate to human supervisor for damaged item review.",
                    explanation="Section 3 special circumstances require human supervisor review.",
                    missing_information=[],
                    human_review_recommended=True,
                    rejection_or_escalation_reason="Special circumstances require supervisor review.",
                )
            else:
                parsed = _LLMResolutionPayload(
                    resolution_type=ResolutionType.REFUND,
                    proposed_action="Issue full refund for Studio Headphones.",
                    explanation="Eligible under POL-RET-001 and POL-REF-001.",
                    missing_information=[],
                    human_review_recommended=True,
                    rejection_or_escalation_reason=None,
                )
            return StructuredOutputResult(
                parsed=parsed,
                raw_content="{}",
                attempts=1,
                model="qwen2.5:3b",
                provider="ollama",
                usage=LLMTokenUsage(),
            )

    res_agent = ResolutionAgent(_StubResLLM(), eligibility_service=elig_svc, refund_service=refund_svc)
    svc = SupportWorkflowService(
        investigation_agent=_StubInv(),
        policy_agent=pol_agent,
        resolution_agent=res_agent,
        checkpointer=MemorySaver(),
        risk_service=RiskAssessmentService(),
        approval_service=approval_svc,
        execution_service=exec_svc,
        audit_service=audit_svc,
        eligibility_service=elig_svc,
        refund_service=refund_svc,
    )

    out = await svc.start_workflow(
        WorkflowStartRequest(
            customer_request=customer_request,
            order_id=order.id,
            selected_refund_items=[{"order_item_id": item.id, "quantity": 1}],
        ),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )

    assert pol_llm.call_count == 0
    assert out.workflow_status == expected_status
    assert executed_payment is False
    if expected_refund_minor is not None:
        assert out.resolution_result is not None
        assert out.resolution_result.proposal is not None
        assert out.resolution_result.proposal.estimated_refund_minor == expected_refund_minor
        assert out.resolution_result.proposal.currency == "INR"
    else:
        approvals = db_session.scalars(
            select(ApprovalRequest).where(ApprovalRequest.workflow_id == out.thread_id)
        ).all()
        assert len(approvals) == 0

    audits = db_session.scalars(
        select(AuditEvent).where(AuditEvent.workflow_id == out.thread_id)
    ).all()
    assert not any("execution" in a.event_type for a in audits)

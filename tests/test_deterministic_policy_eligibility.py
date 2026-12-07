from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy.orm import Session

from app.agents.investigation_agent import InvestigationAgent
from app.agents.policy_agent import (
    PolicyAgent,
    _LLMAssessmentItem,
    _LLMCitationRef,
    _LLMPolicyAssessmentPayload,
)
from app.agents.policy_agent_schemas import (
    PolicyAgentErrorCode,
    PolicyAgentRequest,
    PolicyAgentStatus,
    PolicyEligibilityInterpretation,
)
from app.agents.resolution_agent import ResolutionAgent
from app.agents.schemas import (
    AgentStatus,
    InvestigationAgentResult,
    ToolInvocationAudit,
)
from app.db.models import (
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
from app.llm.schemas import LLMTokenUsage, StructuredOutputResult
from app.schemas.policy import PolicyRetrievalStatus
from app.schemas.return_eligibility import ReturnEligibilityReasonCode
from app.services.audit_service import AuditService
from app.services.dependencies import create_repository_bundle
from app.services.human_approval_service import HumanApprovalService
from app.services.refund_calculation_service import RefundCalculationService
from app.services.return_eligibility_service import ReturnEligibilityService
from app.services.risk_assessment_service import RiskAssessmentService
from app.tools import ToolStatus, create_trusted_customer_context
from app.tools.schemas import PolicyEvidenceItem, RetrievePolicyEvidenceOutput, ToolResult
from app.workflows import SupportWorkflowService, WorkflowStartRequest, WorkflowStatus

_RET_TEXT = (
    "Customers may request a return within 30 calendar days of the recorded delivery date. "
    "Orders missing a delivery timestamp or not yet delivered are ineligible for automated return approval."
)
_REF_TEXT = (
    "Approved returns are refunded to the original payment method within 5 business days."
)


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
    def __init__(self, evidence: list[PolicyEvidenceItem], *, status: PolicyRetrievalStatus = PolicyRetrievalStatus.EVIDENCE_FOUND) -> None:
        self._evidence = evidence
        self._status = status

    def has_tool(self, name: str) -> bool:
        return name == "retrieve_policy_evidence"

    def invoke(self, name: str, args: dict, **_kwargs) -> ToolResult[RetrievePolicyEvidenceOutput]:
        assert name == "retrieve_policy_evidence"
        if self._status == PolicyRetrievalStatus.RETRIEVAL_UNAVAILABLE:
            return ToolResult(
                tool_name=name,
                status=ToolStatus.INTERNAL_ERROR,
                summary="Vector store unavailable.",
            )
        cat = args.get("category")
        matched = [
            ev for ev in self._evidence if cat is None or ev.category.value == cat
        ]
        if not matched or self._status == PolicyRetrievalStatus.NO_RELEVANT_EVIDENCE:
            return ToolResult(
                tool_name=name,
                status=ToolStatus.SUCCESS,
                summary="No evidence.",
                data=RetrievePolicyEvidenceOutput(
                    query=args.get("query", ""),
                    retrieval_status=PolicyRetrievalStatus.NO_RELEVANT_EVIDENCE,
                    total_evidence_count=0,
                    retrieved_at=datetime.now(UTC),
                    evidence=[],
                ),
            )
        return ToolResult(
            tool_name=name,
            status=ToolStatus.SUCCESS,
            summary=f"Found {len(matched)} chunk(s).",
            data=RetrievePolicyEvidenceOutput(
                query=args.get("query", ""),
                retrieval_status=PolicyRetrievalStatus.EVIDENCE_FOUND,
                total_evidence_count=len(matched),
                retrieved_at=datetime.now(UTC),
                evidence=matched,
            ),
        )


class _ScriptedStructuredLLM:
    def __init__(self, payload: _LLMPolicyAssessmentPayload) -> None:
        self._payload = payload
        self.seen_prompts: list[str] = []

    async def generate(self, request):
        raise AssertionError("Not used in PolicyAgent.")

    async def generate_structured(self, messages, schema, *, config=None, max_retries=None):
        self.seen_prompts.append(messages[-1].content)
        return StructuredOutputResult(
            parsed=self._payload,
            raw_content="{}",
            attempts=1,
            model="qwen2.5:3b",
            provider="ollama",
            usage=LLMTokenUsage(),
        )


def _ret_ev(chunk_id: int = 543) -> PolicyEvidenceItem:
    return PolicyEvidenceItem(
        chunk_id=chunk_id,
        document_id=1,
        policy_id="POL-RET-001",
        title="Standard Electronics Return Policy",
        version="1.0.0",
        category=PolicyCategory.RETURN,
        section="1. Return Window",
        chunk_index=0,
        content=_RET_TEXT,
        cosine_distance=0.2,
        similarity_score=0.8,
        effective_from=datetime(2026, 1, 1, tzinfo=UTC),
        status=PolicyStatus.PUBLISHED,
        source_path="data/policies/return_policy.md",
    )


def _ref_ev(chunk_id: int = 540) -> PolicyEvidenceItem:
    return PolicyEvidenceItem(
        chunk_id=chunk_id,
        document_id=2,
        policy_id="POL-REF-001",
        title="Standard Refund Policy",
        version="1.0.0",
        category=PolicyCategory.REFUND,
        section="1. Refund Method",
        chunk_index=0,
        content=_REF_TEXT,
        cosine_distance=0.25,
        similarity_score=0.75,
        effective_from=datetime(2026, 1, 1, tzinfo=UTC),
        status=PolicyStatus.PUBLISHED,
        source_path="data/policies/refund_policy.md",
    )


def _seed_order_graph(
    db_session: Session,
    *,
    status: OrderStatus = OrderStatus.DELIVERED,
    delivered_at: datetime | None = None,
    return_status: ReturnStatus | None = None,
) -> tuple[Customer, Order, OrderItem, Payment]:
    cust = Customer(name="Elig Cust", email=f"elig.{datetime.now(UTC).timestamp()}@example.com")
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
        product_id="SKU-ELIG-1",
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
        provider_reference="pay_elig_1",
    )
    db_session.add_all([item, payment])
    if return_status is not None:
        db_session.add(
            Return(
                order_id=order.id,
                status=return_status,
            )
        )
    db_session.flush()
    return cust, order, item, payment


def _ret_cit(chunk_id: int = 543, text: str = "Customers may request a return within 30 calendar days of the recorded delivery date.") -> _LLMCitationRef:
    return _LLMCitationRef(
        policy_id="POL-RET-001",
        policy_version="1.0.0",
        chunk_id=chunk_id,
        section="1. Return Window",
        supporting_text=text,
    )


def _ref_cit(chunk_id: int = 540) -> _LLMCitationRef:
    return _LLMCitationRef(
        policy_id="POL-REF-001",
        policy_version="1.0.0",
        chunk_id=chunk_id,
        section="1. Refund Method",
        supporting_text="Approved returns are refunded to the original payment method within 5 business days.",
    )


@pytest.mark.anyio
@pytest.mark.parametrize("days_ago", [6, 30])
async def test_delivered_within_30_and_day_30_eligible_even_if_llm_hesitates(
    db_session: Session, days_ago: int
) -> None:
    now = datetime.now(UTC)
    cust, order, _, _ = _seed_order_graph(db_session, delivered_at=now - timedelta(days=days_ago))
    elig = ReturnEligibilityService(create_repository_bundle(db_session)).evaluate_return_eligibility(
        cust.id, order.id, evaluated_at=now
    )
    assert elig.eligible is True
    assert elig.reason_code == ReturnEligibilityReasonCode.ELIGIBLE

    # Even if LLM outputs UNDETERMINED despite valid citations, deterministic eligibility promotes to ELIGIBLE
    payload = _LLMPolicyAssessmentPayload(
        assessments=[
            _LLMAssessmentItem(
                policy_id="POL-RET-001",
                applicable=True,
                relevant_conditions=["30 calendar days"],
                supporting_evidence=["Delivered"],
                eligibility_interpretation=PolicyEligibilityInterpretation.UNDETERMINED,
                explanation="Uncertain about days.",
                citations=[_ret_cit()],
            ),
            _LLMAssessmentItem(
                policy_id="POL-REF-001",
                applicable=True,
                relevant_conditions=["Original payment method"],
                supporting_evidence=["Captured payment"],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="Eligible for refund.",
                citations=[_ref_cit()],
            ),
        ],
        uncertainty_explanation="Uncertain.",
    )
    llm = _ScriptedStructuredLLM(payload)
    agent = PolicyAgent(llm, _FakePolicyRegistry([_ret_ev(), _ref_ev()]))

    res = await agent.run(
        PolicyAgentRequest(
            customer_request="I want to return my item and get a refund.",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.RETURN, PolicyCategory.REFUND],
            return_eligibility=elig,
        )
    )
    assert res.status == PolicyAgentStatus.ASSESSED
    assert len(res.assessments) == 2
    assert {a.policy_id for a in res.assessments} == {"POL-RET-001", "POL-REF-001"}
    assert all(a.eligibility_interpretation == PolicyEligibilityInterpretation.ELIGIBLE for a in res.assessments)
    assert "POL-RET-001" not in llm.seen_prompts[0]
    assert "TRUSTED DETERMINISTIC RETURN ELIGIBILITY" not in llm.seen_prompts[0]


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("days_ago", "status", "return_status", "expected_code", "expected_status", "expected_interp"),
    [
        (31, OrderStatus.DELIVERED, None, ReturnEligibilityReasonCode.RETURN_WINDOW_EXPIRED, PolicyAgentStatus.UNDETERMINED, PolicyEligibilityInterpretation.UNDETERMINED),
        (-2, OrderStatus.DELIVERED, None, ReturnEligibilityReasonCode.INVALID_DELIVERY_TIMESTAMP, PolicyAgentStatus.UNDETERMINED, PolicyEligibilityInterpretation.UNDETERMINED),
        (5, OrderStatus.DELIVERED, ReturnStatus.REQUESTED, ReturnEligibilityReasonCode.EXISTING_ACTIVE_RETURN, PolicyAgentStatus.ASSESSED, PolicyEligibilityInterpretation.INELIGIBLE),
        (5, OrderStatus.DELIVERED, ReturnStatus.COMPLETED, ReturnEligibilityReasonCode.RETURN_ALREADY_COMPLETED, PolicyAgentStatus.ASSESSED, PolicyEligibilityInterpretation.INELIGIBLE),
    ],
)
async def test_ineligible_cases_cannot_be_overridden_by_llm(
    db_session: Session,
    days_ago: int,
    status: OrderStatus,
    return_status: ReturnStatus | None,
    expected_code: ReturnEligibilityReasonCode,
    expected_status: PolicyAgentStatus,
    expected_interp: PolicyEligibilityInterpretation,
) -> None:
    now = datetime.now(UTC)
    cust, order, _, _ = _seed_order_graph(
        db_session,
        status=status,
        delivered_at=now - timedelta(days=days_ago),
        return_status=return_status,
    )
    elig = ReturnEligibilityService(create_repository_bundle(db_session)).evaluate_return_eligibility(
        cust.id, order.id, evaluated_at=now
    )
    assert elig.eligible is False
    assert elig.reason_code == expected_code

    # LLM erroneously tries to say ELIGIBLE
    payload = _LLMPolicyAssessmentPayload(
        assessments=[
            _LLMAssessmentItem(
                policy_id="POL-RET-001",
                applicable=True,
                relevant_conditions=["30 calendar days"],
                supporting_evidence=["Delivered"],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="Looks eligible.",
                citations=[_ret_cit()],
            )
        ]
    )
    agent = PolicyAgent(_ScriptedStructuredLLM(payload), _FakePolicyRegistry([_ret_ev()]))
    res = await agent.run(
        PolicyAgentRequest(
            customer_request="Return item.",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.RETURN],
            return_eligibility=elig,
        )
    )
    assert res.status == expected_status
    assert res.assessments[0].eligibility_interpretation == expected_interp


@pytest.mark.anyio
async def test_missing_delivery_timestamp_stays_undetermined(db_session: Session) -> None:
    cust, order, _, _ = _seed_order_graph(db_session, status=OrderStatus.DELIVERED, delivered_at=None)
    elig = ReturnEligibilityService(create_repository_bundle(db_session)).evaluate_return_eligibility(
        cust.id, order.id
    )
    assert elig.eligible is False
    assert elig.reason_code == ReturnEligibilityReasonCode.DELIVERY_TIMESTAMP_MISSING

    payload = _LLMPolicyAssessmentPayload(
        assessments=[
            _LLMAssessmentItem(
                policy_id="POL-RET-001",
                applicable=True,
                relevant_conditions=["Delivery timestamp required"],
                supporting_evidence=[],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="Eligible.",
                citations=[_ret_cit()],
            )
        ]
    )
    agent = PolicyAgent(_ScriptedStructuredLLM(payload), _FakePolicyRegistry([_ret_ev()]))
    res = await agent.run(
        PolicyAgentRequest(
            customer_request="Return item.",
            verified_facts=[f"Order #{order.id}: status=delivered."],
            requested_categories=[PolicyCategory.RETURN],
            return_eligibility=elig,
        )
    )
    assert res.status == PolicyAgentStatus.UNDETERMINED
    assert res.assessments[0].eligibility_interpretation == PolicyEligibilityInterpretation.UNDETERMINED


@pytest.mark.anyio
async def test_missing_delivery_timestamp_citation_rejected_when_timestamp_exists(
    db_session: Session,
) -> None:
    now = datetime.now(UTC)
    cust, order, _, _ = _seed_order_graph(db_session, delivered_at=now - timedelta(days=5))
    elig = ReturnEligibilityService(create_repository_bundle(db_session)).evaluate_return_eligibility(
        cust.id, order.id, evaluated_at=now
    )
    assert elig.eligible is True

    # LLM cites the missing-delivery-timestamp clause even though delivered_at exists!
    payload = _LLMPolicyAssessmentPayload(
        assessments=[
            _LLMAssessmentItem(
                policy_id="POL-RET-001",
                applicable=True,
                relevant_conditions=["Missing timestamp"],
                supporting_evidence=[],
                eligibility_interpretation=PolicyEligibilityInterpretation.UNDETERMINED,
                explanation="Missing timestamp.",
                citations=[
                    _ret_cit(
                        text="Orders missing a delivery timestamp or not yet delivered are ineligible for automated return approval."
                    )
                ],
            )
        ]
    )
    agent = PolicyAgent(_ScriptedStructuredLLM(payload), _FakePolicyRegistry([_ret_ev()]))
    res = await agent.run(
        PolicyAgentRequest(
            customer_request="Return item.",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.RETURN],
            return_eligibility=None,
        )
    )
    assert res.status == PolicyAgentStatus.UNDETERMINED
    assert "missing-delivery-timestamp" in (res.uncertainty_explanation or "").lower()


@pytest.mark.anyio
async def test_omitted_policy_invalid_citation_and_retrieval_distinctions(
    db_session: Session,
) -> None:
    now = datetime.now(UTC)
    cust, order, _, _ = _seed_order_graph(db_session, delivered_at=now - timedelta(days=5))
    elig = ReturnEligibilityService(create_repository_bundle(db_session)).evaluate_return_eligibility(
        cust.id, order.id, evaluated_at=now
    )

    # 1. Both POL-RET-001 and POL-REF-001 retrieved, but LLM omits POL-REF-001 -> UNDETERMINED
    omitted_payload = _LLMPolicyAssessmentPayload(
        assessments=[
            _LLMAssessmentItem(
                policy_id="POL-RET-001",
                applicable=True,
                relevant_conditions=["30 calendar days"],
                supporting_evidence=["Delivered"],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="Eligible.",
                citations=[_ret_cit()],
            )
        ]
    )
    omitted_agent = PolicyAgent(
        _ScriptedStructuredLLM(omitted_payload), _FakePolicyRegistry([_ret_ev(), _ref_ev()])
    )
    omitted_res = await omitted_agent.run(
        PolicyAgentRequest(
            customer_request="Return and refund.",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.RETURN, PolicyCategory.REFUND],
            return_eligibility=elig,
        )
    )
    assert omitted_res.status == PolicyAgentStatus.UNDETERMINED
    assert any("POL-REF-001" in m for m in omitted_res.missing_information)

    # 2. Invalid citation -> INVALID_CITATION / UNDETERMINED
    bad_cit_payload = _LLMPolicyAssessmentPayload(
        assessments=[
            _LLMAssessmentItem(
                policy_id="POL-RET-001",
                applicable=True,
                relevant_conditions=["30 calendar days"],
                supporting_evidence=[],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="Eligible.",
                citations=[_ret_cit(text="Fabricated quote not in chunk.")],
            )
        ]
    )
    bad_cit_agent = PolicyAgent(_ScriptedStructuredLLM(bad_cit_payload), _FakePolicyRegistry([_ret_ev()]))
    bad_cit_res = await bad_cit_agent.run(
        PolicyAgentRequest(
            customer_request="Return.",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.RETURN],
            return_eligibility=None,
        )
    )
    assert bad_cit_res.status == PolicyAgentStatus.UNDETERMINED
    assert bad_cit_res.error is not None
    assert bad_cit_res.error.code == PolicyAgentErrorCode.INVALID_CITATION

    # 3. Retrieval unavailable vs No relevant evidence
    unavail_agent = PolicyAgent(
        _ScriptedStructuredLLM(omitted_payload),
        _FakePolicyRegistry([], status=PolicyRetrievalStatus.RETRIEVAL_UNAVAILABLE),
    )
    unavail_res = await unavail_agent.run(
        PolicyAgentRequest(
            customer_request="Return.",
            verified_facts=[f"Order #{order.id}."],
            requested_categories=[PolicyCategory.RETURN],
        )
    )
    assert unavail_res.status == PolicyAgentStatus.RETRIEVAL_UNAVAILABLE

    no_ev_agent = PolicyAgent(
        _ScriptedStructuredLLM(omitted_payload),
        _FakePolicyRegistry([], status=PolicyRetrievalStatus.NO_RELEVANT_EVIDENCE),
    )
    no_ev_res = await no_ev_agent.run(
        PolicyAgentRequest(
            customer_request="Return.",
            verified_facts=[f"Order #{order.id}."],
            requested_categories=[PolicyCategory.RETURN],
        )
    )
    assert no_ev_res.status == PolicyAgentStatus.NO_RELEVANT_EVIDENCE


@pytest.mark.anyio
async def test_workflow_e2e_policy_eligibility_to_refund_proposal_and_approval(
    db_session: Session,
) -> None:
    now = datetime.now(UTC)
    cust, order, item, _ = _seed_order_graph(db_session, delivered_at=now - timedelta(days=6))
    repos = create_repository_bundle(db_session)
    elig_svc = ReturnEligibilityService(repos)
    refund_svc = RefundCalculationService(repos)

    class _StubInv(InvestigationAgent):
        def __init__(self) -> None:
            pass

        async def run(self, request, *, context=None) -> InvestigationAgentResult:
            return InvestigationAgentResult(
                customer_id=context.customer_id,
                original_request=request.customer_request,
                status=AgentStatus.COMPLETED,
                investigation_summary="Verified Order #12975.",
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
                customer_facing_response="Order verified.",
            )

    pol_payload = _LLMPolicyAssessmentPayload(
        assessments=[
            _LLMAssessmentItem(
                policy_id="POL-RET-001",
                applicable=True,
                relevant_conditions=["30 calendar days"],
                supporting_evidence=["Delivered 6 days ago"],
                eligibility_interpretation=PolicyEligibilityInterpretation.UNDETERMINED,
                explanation="Within window.",
                citations=[_ret_cit()],
            ),
            _LLMAssessmentItem(
                policy_id="POL-REF-001",
                applicable=True,
                relevant_conditions=["Original payment method"],
                supporting_evidence=["Captured payment"],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="Refund eligible.",
                citations=[_ref_cit()],
            ),
        ]
    )
    pol_agent = PolicyAgent(_ScriptedStructuredLLM(pol_payload), _FakePolicyRegistry([_ret_ev(), _ref_ev()]))

    class _NoLLMRes:
        async def generate(self, request):
            raise AssertionError("Unused")

        async def generate_structured(self, messages, schema, *, config=None, max_retries=None):
            from app.agents.resolution_agent import _LLMResolutionPayload

            return StructuredOutputResult(
                parsed=_LLMResolutionPayload(
                    resolution_type=ResolutionType.REFUND,
                    proposed_action="Issue full refund for Audio Adapter.",
                    explanation="Eligible under POL-RET-001 and POL-REF-001.",
                    missing_information=[],
                    human_review_recommended=True,
                    rejection_or_escalation_reason=None,
                ),
                raw_content="{}",
                attempts=1,
                model="qwen2.5:3b",
                provider="ollama",
                usage=LLMTokenUsage(),
            )

    res_agent = ResolutionAgent(_NoLLMRes(), eligibility_service=elig_svc, refund_service=refund_svc)

    audit_svc = AuditService(db_session)
    svc = SupportWorkflowService(
        investigation_agent=_StubInv(),
        policy_agent=pol_agent,
        resolution_agent=res_agent,
        checkpointer=MemorySaver(),
        risk_service=RiskAssessmentService(),
        approval_service=HumanApprovalService(db_session, audit_service=audit_svc),
        audit_service=audit_svc,
        eligibility_service=elig_svc,
    )

    out = await svc.start_workflow(
        WorkflowStartRequest(
            customer_request="I received the product and would like to return it and request a refund.",
            order_id=order.id,
            selected_refund_items=[{"order_item_id": item.id, "quantity": 1}],
        ),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )

    assert out.workflow_status == WorkflowStatus.AWAITING_APPROVAL
    assert out.resolution_result is not None
    assert out.resolution_result.proposal is not None
    assert out.resolution_result.proposal.estimated_refund_minor == 150000
    assert out.resolution_result.proposal.currency == "INR"

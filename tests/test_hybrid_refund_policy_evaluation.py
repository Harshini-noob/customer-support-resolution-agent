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
from app.workflows.nodes import SupportWorkflowNodes

_RET_TEXT = (
    "Customers may request a return within 30 calendar days from the recorded UTC delivery date (Order.delivered_at)."
)
_REF_TEXT_BALANCE = (
    "## 2. Refundable Balance\n\n"
    "- Only `captured` and `partially_refunded` payments contribute to the remaining refundable balance (`amount_minor - refunded_amount_minor`).\n"
    "- `failed`, `pending`, `authorized`, and fully `refunded` payments have zero remaining refundable balance."
)
_REF_TEXT_APPROVAL = (
    "## 3. Allocation & Approval\n\n"
    "- Item refunds are calculated strictly from `requested_quantity * unit_price_minor`.\n"
    "- Refunds are allocated chronologically (FIFO) across verified captured payments.\n"
    "- All refund proposals require explicit human approval before external payment execution."
)
_WAR_TEXT = "## 1. Warranty\n\nManufacturer defects are covered for 12 months."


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


class _ScriptedPolicyLLM:
    def __init__(self, payload: _LLMPolicyAssessmentPayload) -> None:
        self._payload = payload
        self.seen_prompts: list[str] = []

    async def generate(self, request):
        raise AssertionError("Not used")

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


def _ret_ev() -> PolicyEvidenceItem:
    return PolicyEvidenceItem(
        chunk_id=543,
        document_id=1,
        policy_id="POL-RET-001",
        title="Standard Electronics Return Policy",
        version="1.0.0",
        category=PolicyCategory.RETURN,
        section="1. Eligibility Window",
        chunk_index=0,
        content=_RET_TEXT,
        cosine_distance=0.2,
        similarity_score=0.8,
        effective_from=datetime(2026, 1, 1, tzinfo=UTC),
        status=PolicyStatus.PUBLISHED,
        source_path="data/policies/return_policy.md",
    )


def _ref_ev_balance() -> PolicyEvidenceItem:
    return PolicyEvidenceItem(
        chunk_id=541,
        document_id=2,
        policy_id="POL-REF-001",
        title="Payment Verification and Refund Calculation Policy",
        version="1.0.0",
        category=PolicyCategory.REFUND,
        section="2. Refundable Balance",
        chunk_index=1,
        content=_REF_TEXT_BALANCE,
        cosine_distance=0.22,
        similarity_score=0.78,
        effective_from=datetime(2026, 1, 1, tzinfo=UTC),
        status=PolicyStatus.PUBLISHED,
        source_path="data/policies/refund_policy.md",
    )


def _ref_ev_approval() -> PolicyEvidenceItem:
    return PolicyEvidenceItem(
        chunk_id=542,
        document_id=2,
        policy_id="POL-REF-001",
        title="Payment Verification and Refund Calculation Policy",
        version="1.0.0",
        category=PolicyCategory.REFUND,
        section="3. Allocation & Approval",
        chunk_index=2,
        content=_REF_TEXT_APPROVAL,
        cosine_distance=0.24,
        similarity_score=0.76,
        effective_from=datetime(2026, 1, 1, tzinfo=UTC),
        status=PolicyStatus.PUBLISHED,
        source_path="data/policies/refund_policy.md",
    )


def _war_ev() -> PolicyEvidenceItem:
    return PolicyEvidenceItem(
        chunk_id=601,
        document_id=3,
        policy_id="POL-WAR-001",
        title="Warranty Policy",
        version="1.0.0",
        category=PolicyCategory.WARRANTY,
        section="1. Warranty",
        chunk_index=0,
        content=_WAR_TEXT,
        cosine_distance=0.3,
        similarity_score=0.7,
        effective_from=datetime(2026, 1, 1, tzinfo=UTC),
        status=PolicyStatus.PUBLISHED,
        source_path="data/policies/warranty_policy.md",
    )


def _ret_only_llm_payload() -> _LLMPolicyAssessmentPayload:
    return _LLMPolicyAssessmentPayload(
        assessments=[
            _LLMAssessmentItem(
                policy_id="POL-RET-001",
                applicable=True,
                relevant_conditions=["30 calendar days"],
                supporting_evidence=["Delivered 5 days ago"],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="Eligible for return.",
                citations=[
                    _LLMCitationRef(
                        policy_id="POL-RET-001",
                        policy_version="1.0.0",
                        chunk_id=543,
                        section="1. Eligibility Window",
                        supporting_text="Customers may request a return within 30 calendar days from the recorded UTC delivery date (Order.delivered_at).",
                    )
                ],
            )
        ]
    )


def _seed_order(
    db_session: Session,
    *,
    payments: list[tuple[PaymentStatus, int, int]] | None = None,
    unit_price_minor: int = 150000,
    quantity: int = 1,
) -> tuple[Customer, Order, OrderItem]:
    cust = Customer(name="Hybrid Cust", email=f"hybrid.{datetime.now(UTC).timestamp()}@example.com")
    db_session.add(cust)
    db_session.flush()

    order = Order(
        customer_id=cust.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=unit_price_minor * quantity,
        delivered_at=datetime.now(UTC) - timedelta(days=5),
    )
    db_session.add(order)
    db_session.flush()

    item = OrderItem(
        order_id=order.id,
        product_id="SKU-HYB-1",
        product_name="Audio Adapter",
        quantity=quantity,
        unit_price_minor=unit_price_minor,
    )
    db_session.add(item)
    if payments is not None:
        for idx, (p_status, amt, ref_amt) in enumerate(payments):
            db_session.add(
                Payment(
                    order_id=order.id,
                    amount_minor=amt,
                    refunded_amount_minor=ref_amt,
                    currency="INR",
                    status=p_status,
                    provider_reference=f"pay_hyb_{idx}",
                )
            )
    db_session.flush()
    return cust, order, item


def _make_nodes(db_session: Session, pol_agent: PolicyAgent) -> SupportWorkflowNodes:
    repos = create_repository_bundle(db_session)

    class _NoInv(InvestigationAgent):
        def __init__(self) -> None:
            pass

    class _NoRes(ResolutionAgent):
        def __init__(self) -> None:
            pass

    return SupportWorkflowNodes(
        investigation_agent=_NoInv(),
        policy_agent=pol_agent,
        resolution_agent=_NoRes(),
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )


# A & B: Both policies retrieved, model omits POL-REF-001, captured payment sufficient -> ASSESSED
@pytest.mark.anyio
async def test_case_a_b_omitted_pol_ref_assessed_deterministically_for_captured_payment(
    db_session: Session,
) -> None:
    cust, order, item = _seed_order(db_session, payments=[(PaymentStatus.CAPTURED, 150000, 0)])
    llm = _ScriptedPolicyLLM(_ret_only_llm_payload())
    pol_agent = PolicyAgent(llm, _FakePolicyRegistry([_ret_ev(), _ref_ev_balance(), _ref_ev_approval()]))
    nodes = _make_nodes(db_session, pol_agent)
    ctx = create_trusted_customer_context(cust.id, auth_source="test", authenticated=True)

    out = await nodes.policy_node(
        {
            "thread_id": "thr_case_ab",
            "customer_id": cust.id,
            "order_id": order.id,
            "selected_refund_items": [{"order_item_id": item.id, "quantity": 1}],
            "customer_request": "I received the product and would like to return it and request a refund.",
            "requested_policy_categories": ["return", "refund"],
            "investigation_result": InvestigationAgentResult(
                customer_id=cust.id,
                original_request="Return and refund",
                status=AgentStatus.COMPLETED,
                investigation_summary="Verified.",
                verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
                tools_invoked=["investigate_customer"],
                evidence_references=[],
                customer_facing_response="Verified.",
            ).model_dump(mode="json"),
            "node_sequence": ["investigation_node"],
            "errors": [],
            "policy_attempts": 0,
        },
        config={"configurable": {"trusted_customer_context": ctx}},
    )
    pol_res = out["policy_result"]
    assert len(llm.seen_prompts) == 0
    assert [r["evidence_policy_ids"] for r in pol_res["retrieval_audits"]] == [
        ["POL-RET-001"],
        ["POL-REF-001"],
    ]

    assert pol_res["status"] == PolicyAgentStatus.ASSESSED.value
    by_id = {a["policy_id"]: a for a in pol_res["assessments"]}
    assert set(by_id.keys()) == {"POL-RET-001", "POL-REF-001"}
    assert by_id["POL-REF-001"]["eligibility_interpretation"] == "eligible"
    assert "human approval" in by_id["POL-REF-001"]["explanation"].lower()
    assert len(by_id["POL-REF-001"]["citations"]) >= 1
    assert any(c["chunk_id"] in (541, 542) for c in pol_res["supporting_citations"])


# C & H: Partially refunded payment & FIFO allocation across multiple eligible payments
@pytest.mark.anyio
async def test_case_c_h_partially_refunded_and_fifo_multiple_payments(db_session: Session) -> None:
    cust, order, item = _seed_order(
        db_session,
        payments=[
            (PaymentStatus.PARTIALLY_REFUNDED, 100000, 40000),  # remaining: 60000
            (PaymentStatus.CAPTURED, 100000, 0),  # remaining: 100000
        ],
        unit_price_minor=150000,
    )
    nodes = _make_nodes(
        db_session,
        PolicyAgent(_ScriptedPolicyLLM(_ret_only_llm_payload()), _FakePolicyRegistry([_ret_ev(), _ref_ev_balance()])),
    )
    rv = nodes._build_refund_verification_context(
        customer_id=cust.id,
        order_id=order.id,
        raw_items=[{"order_item_id": item.id, "quantity": 1}],
    )
    assert rv.calculation_succeeded is True
    assert rv.eligible is True
    assert rv.total_remaining_refundable_minor == 160000
    assert rv.requested_refund_minor == 150000
    assert len(rv.fifo_allocations) == 2
    assert rv.fifo_allocations[0].allocated_refund_minor == 60000
    assert rv.fifo_allocations[1].allocated_refund_minor == 90000


# D & E: Insufficient balance and ineligible payment statuses (failed, pending, authorized, refunded)
@pytest.mark.anyio
@pytest.mark.parametrize(
    "payments",
    [
        [(PaymentStatus.CAPTURED, 50000, 0)],  # insufficient balance (< 150000)
        [(PaymentStatus.FAILED, 150000, 0)],
        [(PaymentStatus.PENDING, 150000, 0)],
        [(PaymentStatus.AUTHORIZED, 150000, 0)],
        [(PaymentStatus.REFUNDED, 150000, 150000)],
    ],
)
async def test_case_d_e_insufficient_or_ineligible_payment_statuses_become_ineligible(
    db_session: Session,
    payments: list[tuple[PaymentStatus, int, int]],
) -> None:
    cust, order, item = _seed_order(db_session, payments=payments)
    nodes = _make_nodes(
        db_session,
        PolicyAgent(_ScriptedPolicyLLM(_ret_only_llm_payload()), _FakePolicyRegistry([_ret_ev(), _ref_ev_balance()])),
    )
    rv = nodes._build_refund_verification_context(
        customer_id=cust.id,
        order_id=order.id,
        raw_items=[{"order_item_id": item.id, "quantity": 1}],
    )
    assert rv.ineligible is True
    assert rv.eligible is False

    # Even if LLM omits POL-REF-001 (or tries to mark it eligible), PolicyAgent enforces INELIGIBLE
    pol_res = await nodes._policy_agent.run(
        PolicyAgentRequest(
            customer_request="Return and refund",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.RETURN, PolicyCategory.REFUND],
            refund_verification=rv,
        )
    )
    by_id = {a.policy_id: a for a in pol_res.assessments}
    assert by_id["POL-REF-001"].eligibility_interpretation == PolicyEligibilityInterpretation.INELIGIBLE


# F & G: Missing payment data, missing selected items, or invalid quantity -> UNDETERMINED
@pytest.mark.anyio
@pytest.mark.parametrize(
    ("payments", "raw_items"),
    [
        (None, "use_valid_item"),  # missing payment data
        ([(PaymentStatus.CAPTURED, 150000, 0)], None),  # missing selected_refund_items
        ([(PaymentStatus.CAPTURED, 150000, 0)], [{"order_item_id": 1, "quantity": 0}]),  # invalid qty
    ],
)
async def test_case_f_g_missing_payment_or_items_fails_closed_undetermined(
    db_session: Session,
    payments: list[tuple[PaymentStatus, int, int]] | None,
    raw_items: list[dict] | str | None,
) -> None:
    cust, order, item = _seed_order(db_session, payments=payments)
    items_arg = [{"order_item_id": item.id, "quantity": 1}] if raw_items == "use_valid_item" else raw_items
    nodes = _make_nodes(
        db_session,
        PolicyAgent(_ScriptedPolicyLLM(_ret_only_llm_payload()), _FakePolicyRegistry([_ret_ev(), _ref_ev_balance()])),
    )
    rv = nodes._build_refund_verification_context(
        customer_id=cust.id, order_id=order.id, raw_items=items_arg
    )
    assert rv.calculation_succeeded is False
    assert rv.ineligible is False

    pol_res = await nodes._policy_agent.run(
        PolicyAgentRequest(
            customer_request="Return and refund",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.RETURN, PolicyCategory.REFUND],
            refund_verification=rv,
        )
    )
    assert pol_res.status == PolicyAgentStatus.UNDETERMINED


# I, J, K: POL-REF-001 not retrieved, omitted semantic policy, fabricated citation
@pytest.mark.anyio
async def test_case_i_j_k_safeguards_preserved(db_session: Session) -> None:
    cust, order, item = _seed_order(db_session, payments=[(PaymentStatus.CAPTURED, 150000, 0)])
    nodes = _make_nodes(
        db_session,
        PolicyAgent(_ScriptedPolicyLLM(_ret_only_llm_payload()), _FakePolicyRegistry([_ret_ev()])),
    )
    rv = nodes._build_refund_verification_context(
        customer_id=cust.id,
        order_id=order.id,
        raw_items=[{"order_item_id": item.id, "quantity": 1}],
    )
    assert rv.eligible is True

    # I: POL-REF-001 NOT retrieved -> no deterministic POL-REF-001 assessment added
    res_no_ref = await nodes._policy_agent.run(
        PolicyAgentRequest(
            customer_request="Return and refund",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.RETURN, PolicyCategory.REFUND],
            refund_verification=rv,
        )
    )
    assert [a.policy_id for a in res_no_ref.assessments] == ["POL-RET-001"]

    # J: Omitted semantic policy (POL-WAR-001) -> fails closed to UNDETERMINED
    war_agent = PolicyAgent(
        _ScriptedPolicyLLM(_ret_only_llm_payload()),
        _FakePolicyRegistry([_ret_ev(), _ref_ev_balance(), _war_ev()]),
    )
    res_war = await war_agent.run(
        PolicyAgentRequest(
            customer_request="Return, refund, and warranty",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.RETURN, PolicyCategory.REFUND, PolicyCategory.WARRANTY],
            return_eligibility=ReturnEligibilityService(create_repository_bundle(db_session)).evaluate_return_eligibility(
                cust.id, order.id
            ),
            refund_verification=rv,
        )
    )
    assert res_war.status == PolicyAgentStatus.UNDETERMINED
    assert any("POL-WAR-001" in m for m in res_war.missing_information)

    # K: Fabricated citation -> rejected
    bad_cit_payload = _LLMPolicyAssessmentPayload(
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
                        supporting_text="Completely fabricated quote.",
                    )
                ],
            )
        ]
    )
    bad_agent = PolicyAgent(_ScriptedPolicyLLM(bad_cit_payload), _FakePolicyRegistry([_ret_ev(), _ref_ev_balance()]))
    res_bad = await bad_agent.run(
        PolicyAgentRequest(
            customer_request="Return and refund",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.RETURN, PolicyCategory.REFUND],
            refund_verification=rv,
        )
    )
    assert res_bad.status == PolicyAgentStatus.UNDETERMINED
    assert res_bad.error is not None
    assert res_bad.error.code == PolicyAgentErrorCode.INVALID_CITATION

    # H (Conflict): Conflicting policy evidence remains CONFLICTING_EVIDENCE
    conflict_payload = _LLMPolicyAssessmentPayload(
        assessments=[
            _LLMAssessmentItem(
                policy_id="POL-RET-001",
                applicable=True,
                relevant_conditions=[],
                supporting_evidence=[],
                contradicting_evidence=["Exception clause conflicts with standard window."],
                eligibility_interpretation=PolicyEligibilityInterpretation.CONDITIONAL,
                explanation="Conflicting provisions.",
                citations=[
                    _LLMCitationRef(
                        policy_id="POL-RET-001",
                        policy_version="1.0.0",
                        chunk_id=543,
                        section="1. Eligibility Window",
                        supporting_text="Customers may request a return within 30 calendar days from the recorded UTC delivery date (Order.delivered_at).",
                    )
                ],
            )
        ],
        conflicting_evidence=["Exception clause conflicts with standard window."],
    )
    conflict_agent = PolicyAgent(
        _ScriptedPolicyLLM(conflict_payload),
        _FakePolicyRegistry([_ret_ev(), _ref_ev_balance()]),
    )
    res_conflict = await conflict_agent.run(
        PolicyAgentRequest(
            customer_request="Return and refund",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.RETURN, PolicyCategory.REFUND],
            refund_verification=rv,
        )
    )
    assert res_conflict.status == PolicyAgentStatus.CONFLICTING_EVIDENCE


# L & Req 11: Full E2E workflow where LLM omits POL-REF-001 -> AWAITING_APPROVAL, 150000 INR, no execution
@pytest.mark.anyio
async def test_case_l_e2e_workflow_reaches_awaiting_approval_without_execution(
    db_session: Session,
) -> None:
    cust, order, item = _seed_order(db_session, payments=[(PaymentStatus.CAPTURED, 150000, 0)])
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

    pol_agent = PolicyAgent(
        _ScriptedPolicyLLM(_ret_only_llm_payload()),
        _FakePolicyRegistry([_ret_ev(), _ref_ev_balance(), _ref_ev_approval()]),
    )

    class _StubResLLM:
        async def generate(self, request):
            raise AssertionError("Unused")

        async def generate_structured(self, messages, schema, *, config=None, max_retries=None):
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
    assert executed_payment is False

    approvals = db_session.scalars(
        select(ApprovalRequest).where(ApprovalRequest.workflow_id == out.thread_id)
    ).all()
    assert len(approvals) == 1
    assert approvals[0].status.value == "pending"

    audits = db_session.scalars(
        select(AuditEvent).where(AuditEvent.workflow_id == out.thread_id)
    ).all()
    assert not any("execution" in a.event_type for a in audits)


@pytest.mark.anyio
async def test_active_return_business_rule_violation_uses_deterministic_ineligible_fast_path(
    db_session: Session,
) -> None:
    """Orders with an active return must set rv.ineligible=True and use the zero-LLM fast path."""
    from app.db.models import Return, ReturnStatus

    cust, order, item = _seed_order(db_session, payments=[(PaymentStatus.CAPTURED, 150000, 0)])
    db_session.add(
        Return(
            order_id=order.id,
            status=ReturnStatus.RECEIVED,
        )
    )
    db_session.flush()

    class _FailIfCalledLLM(_ScriptedPolicyLLM):
        async def generate_structured(self, *args, **kwargs):
            raise AssertionError("LLM must not be called when POL-REF-001 is deterministically ineligible")

    nodes = _make_nodes(
        db_session,
        PolicyAgent(_FailIfCalledLLM(_ret_only_llm_payload()), _FakePolicyRegistry([_ref_ev_balance()])),
    )
    rv = nodes._build_refund_verification_context(
        customer_id=cust.id,
        order_id=order.id,
        raw_items=[{"order_item_id": item.id, "quantity": 1}],
    )
    assert rv.ineligible is True
    assert rv.calculation_succeeded is False
    assert rv.failure_reason and "already has an active return" in rv.failure_reason.lower()

    pol_res = await nodes._policy_agent.run(
        PolicyAgentRequest(
            customer_request="Requesting refund for this order item.",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.REFUND],
            refund_verification=rv,
        )
    )
    assert pol_res.status.value == "assessed"
    by_id = {a.policy_id: a for a in pol_res.assessments}
    assert by_id["POL-REF-001"].eligibility_interpretation == PolicyEligibilityInterpretation.INELIGIBLE


class _ForbiddenPolicyLLM:
    """Policy LLM that must never be called on a deterministic path."""

    async def generate(self, request):
        raise AssertionError("LLM must not be called")

    async def generate_structured(self, messages, schema, *, config=None, max_retries=None):
        raise AssertionError("LLM must not be called for a deterministic refund rejection")


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("return_status", "expected_reason"),
    [
        (ReturnStatus.COMPLETED, "already has a completed return"),
        (ReturnStatus.REQUESTED, "already has an active return"),
    ],
)
async def test_refund_on_order_with_existing_return_is_deterministically_ineligible(
    db_session: Session,
    return_status: ReturnStatus,
    expected_reason: str,
) -> None:
    """Regression: a completed return was misread as 'calculation failed' and sent to the LLM."""
    cust, order, item = _seed_order(db_session, payments=[(PaymentStatus.CAPTURED, 150000, 0)])
    db_session.add(Return(order_id=order.id, status=return_status))
    db_session.flush()

    nodes = _make_nodes(
        db_session,
        PolicyAgent(_ForbiddenPolicyLLM(), _FakePolicyRegistry([_ref_ev_balance()])),
    )
    rv = nodes._build_refund_verification_context(
        customer_id=cust.id,
        order_id=order.id,
        raw_items=[{"order_item_id": item.id, "quantity": 1}],
    )
    assert rv.calculation_succeeded is False
    assert rv.ineligible is True
    assert expected_reason in (rv.failure_reason or "")

    pol_res = await nodes._policy_agent.run(
        PolicyAgentRequest(
            customer_request=f"I want a refund for order #{order.id}",
            verified_facts=[f"Order #{order.id} delivered_at={order.delivered_at.isoformat()}."],
            requested_categories=[PolicyCategory.REFUND],
            refund_verification=rv,
        )
    )
    assert pol_res.status == PolicyAgentStatus.ASSESSED
    [ref] = [a for a in pol_res.assessments if a.policy_id == "POL-REF-001"]
    assert ref.eligibility_interpretation.value == "ineligible"
    assert ref.citations


@pytest.mark.anyio
async def test_refund_outside_return_window_is_not_marked_deterministically_ineligible(
    db_session: Session,
) -> None:
    """An expired window stays a supervisor-review case (POL-RET-001 Section 3)."""
    cust, order, item = _seed_order(db_session, payments=[(PaymentStatus.CAPTURED, 150000, 0)])
    order.delivered_at = datetime.now(UTC) - timedelta(days=45)
    db_session.flush()

    nodes = _make_nodes(
        db_session,
        PolicyAgent(_ForbiddenPolicyLLM(), _FakePolicyRegistry([_ref_ev_balance()])),
    )
    rv = nodes._build_refund_verification_context(
        customer_id=cust.id,
        order_id=order.id,
        raw_items=[{"order_item_id": item.id, "quantity": 1}],
    )
    assert rv.calculation_succeeded is False
    assert rv.ineligible is False


@pytest.mark.anyio
async def test_order_level_return_block_is_ineligible_even_without_selected_items(
    db_session: Session,
) -> None:
    """Regression: 'I'd like a refund' (no items) on a settled-return order went to the LLM."""
    cust, order, _item = _seed_order(db_session, payments=[(PaymentStatus.CAPTURED, 150000, 0)])
    db_session.add(Return(order_id=order.id, status=ReturnStatus.COMPLETED))
    db_session.flush()
    elig_service = ReturnEligibilityService(create_repository_bundle(db_session))
    eligibility = elig_service.evaluate_return_eligibility(cust.id, order.id)

    nodes = _make_nodes(
        db_session,
        PolicyAgent(_ForbiddenPolicyLLM(), _FakePolicyRegistry([_ref_ev_balance()])),
    )
    rv = nodes._build_refund_verification_context(
        customer_id=cust.id, order_id=order.id, raw_items=None, return_eligibility=eligibility
    )
    assert rv.ineligible is True
    assert rv.calculation_succeeded is False
    assert "already has a completed return" in (rv.failure_reason or "")

    # Eligibility for a different order must never be applied.
    rv_other = nodes._build_refund_verification_context(
        customer_id=cust.id,
        order_id=order.id + 10_000,
        raw_items=None,
        return_eligibility=eligibility,
    )
    assert rv_other.ineligible is False


@pytest.mark.anyio
async def test_expired_window_without_items_is_not_marked_ineligible(db_session: Session) -> None:
    cust, order, _item = _seed_order(db_session, payments=[(PaymentStatus.CAPTURED, 150000, 0)])
    order.delivered_at = datetime.now(UTC) - timedelta(days=45)
    db_session.flush()
    eligibility = ReturnEligibilityService(
        create_repository_bundle(db_session)
    ).evaluate_return_eligibility(cust.id, order.id)

    nodes = _make_nodes(
        db_session,
        PolicyAgent(_ForbiddenPolicyLLM(), _FakePolicyRegistry([_ref_ev_balance()])),
    )
    rv = nodes._build_refund_verification_context(
        customer_id=cust.id, order_id=order.id, raw_items=None, return_eligibility=eligibility
    )
    assert rv.ineligible is False

from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy import select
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
from app.agents.resolution_agent import ResolutionAgent, _LLMResolutionPayload
from app.agents.resolution_agent_schemas import (
    ResolutionAgentRequest,
    ResolutionErrorCode,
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
from app.schemas.refund import RefundItemRequest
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
    "Customers may request a return within 30 calendar days from the recorded UTC delivery date (Order.delivered_at)."
)
_CHUNK_544 = (
    "## 2. Mandatory Conditions\n\n"
    "- The order status must be delivered with a valid Order.delivered_at timestamp."
)
_REF_542 = (
    "## 3. Allocation & Approval\n\n"
    "- Refunds are allocated chronologically (FIFO) across verified captured payments.\n"
    "- All refund proposals require explicit human approval before external payment execution."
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


class _CountingResLLM:
    def __init__(self, payload: _LLMResolutionPayload | None = None) -> None:
        self._payload = payload or _LLMResolutionPayload(
            resolution_type=ResolutionType.ESCALATION,
            proposed_action="Escalate to human specialist.",
            explanation="Requires semantic review.",
            supporting_facts=[],
            citation_chunk_ids=[543],
            human_review_recommended=True,
        )
        self.call_count = 0

    async def generate(self, request):
        raise AssertionError("Not used")

    async def generate_structured(self, messages, schema, *, config=None, max_retries=None):
        self.call_count += 1
        return StructuredOutputResult(
            parsed=self._payload,
            raw_content="{}",
            attempts=1,
            model="qwen2.5:3b",
            provider="ollama",
            usage=LLMTokenUsage(),
        )


def _seed_order(
    db_session: Session,
    *,
    status: OrderStatus = OrderStatus.DELIVERED,
    days_ago: int = 5,
    unit_price_minor: int = 150000,
    return_status: ReturnStatus | None = None,
) -> tuple[Customer, Order, OrderItem]:
    cust = Customer(name="Res Fast", email=f"res.fast.{datetime.now(UTC).timestamp()}@example.com")
    db_session.add(cust)
    db_session.flush()

    delivered_at = datetime.now(UTC) - timedelta(days=days_ago) if status == OrderStatus.DELIVERED else None
    order = Order(
        customer_id=cust.id,
        status=status,
        currency="INR",
        total_amount_minor=unit_price_minor,
        delivered_at=delivered_at,
    )
    db_session.add(order)
    db_session.flush()

    item = OrderItem(
        order_id=order.id,
        product_id="SKU-RES-1",
        product_name="ResolveAI E2E Synthetic Audio Adapter",
        quantity=1,
        unit_price_minor=unit_price_minor,
    )
    db_session.add(item)
    db_session.add(
        Payment(
            order_id=order.id,
            amount_minor=unit_price_minor,
            refunded_amount_minor=0,
            currency="INR",
            status=PaymentStatus.CAPTURED,
            provider_reference="pay_res_fast",
        )
    )
    if return_status is not None:
        db_session.add(Return(order_id=order.id, status=return_status))
    db_session.flush()
    return cust, order, item


def _make_inv(cust_id: int, order_id: int, req: str) -> InvestigationAgentResult:
    return InvestigationAgentResult(
        customer_id=cust_id,
        original_request=req,
        status=AgentStatus.COMPLETED,
        investigation_summary="Verified.",
        verified_facts=[
            f"Target Order #{order_id}: status=delivered, payments=1, returns=0.",
            f"Order #{order_id} delivered_at=2026-12-01T07:08:25.981294+00:00.",
        ],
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


def _make_assessed_policy(*, include_citations: bool = True, human_review: bool = False) -> PolicyAgentResult:
    c_ret = PolicyCitation(
        policy_id="POL-RET-001",
        policy_title="Standard Electronics Return Policy",
        policy_version="1.0.0",
        chunk_id=543,
        section="1. Eligibility Window",
        supporting_text="Customers may request a return within 30 calendar days from the recorded UTC delivery date (Order.delivered_at).",
    )
    c_ref = PolicyCitation(
        policy_id="POL-REF-001",
        policy_title="Payment Verification and Refund Calculation Policy",
        policy_version="1.0.0",
        chunk_id=542,
        section="3. Allocation & Approval",
        supporting_text="All refund proposals require explicit human approval before external payment execution.",
    )
    return PolicyAgentResult(
        status=PolicyAgentStatus.ASSESSED,
        assessments=[
            PolicyAssessment(
                policy_id="POL-RET-001",
                applicable=True,
                relevant_conditions=["30 calendar days"],
                supporting_evidence=["6/30 days"],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="Within 30-day return window.",
                citations=[c_ret] if include_citations else [],
            ),
            PolicyAssessment(
                policy_id="POL-REF-001",
                applicable=True,
                relevant_conditions=["Captured payment balance"],
                supporting_evidence=["150000 INR"],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="Verified 150000 INR refund.",
                citations=[c_ref] if include_citations else [],
            ),
        ],
        supporting_citations=[c_ret, c_ref] if include_citations else [],
        human_review_recommended=human_review,
    )


@pytest.mark.anyio
async def test_normal_eligible_refund_fast_path_zero_llm_calls(db_session: Session) -> None:
    cust, order, item = _seed_order(db_session, unit_price_minor=150000)
    repos = create_repository_bundle(db_session)
    req_text = f"I received my item from order #{order.id} and want a full refund."
    llm = _CountingResLLM()
    agent = ResolutionAgent(
        llm,
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )
    res = await agent.run(
        ResolutionAgentRequest(
            customer_request=req_text,
            investigation_result=_make_inv(cust.id, order.id, req_text),
            policy_result=_make_assessed_policy(),
            order_id=order.id,
            selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        ),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )
    assert llm.call_count == 0
    assert res.status == ResolutionStatus.VALIDATED
    assert res.proposal is not None
    assert res.proposal.resolution_type == ResolutionType.REFUND
    assert res.proposal.estimated_refund_minor == 150000
    assert res.proposal.currency == "INR"
    assert res.proposal.approved is False
    assert res.proposal.executed is False
    assert res.human_review_recommended is True
    assert res.audit_metadata.get("llm_skipped") is True


@pytest.mark.anyio
async def test_wrong_order_or_item_reference_rejected(db_session: Session) -> None:
    cust, order, item = _seed_order(db_session)
    repos = create_repository_bundle(db_session)
    llm = _CountingResLLM()
    agent = ResolutionAgent(
        llm,
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )

    bad_order_req = f"Please refund order #{order.id + 999}."
    res_order = await agent.run(
        ResolutionAgentRequest(
            customer_request=bad_order_req,
            investigation_result=_make_inv(cust.id, order.id, bad_order_req),
            policy_result=_make_assessed_policy(),
            order_id=order.id,
            selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        ),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )
    assert llm.call_count == 0
    assert res_order.status == ResolutionStatus.REJECTED
    assert res_order.error is not None
    assert res_order.error.code == ResolutionErrorCode.CUSTOMER_REQUEST_MISMATCH

    bad_item_req = f"Please refund item #{item.id + 888} on order #{order.id}."
    res_item = await agent.run(
        ResolutionAgentRequest(
            customer_request=bad_item_req,
            investigation_result=_make_inv(cust.id, order.id, bad_item_req),
            policy_result=_make_assessed_policy(),
            order_id=order.id,
            selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        ),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )
    assert llm.call_count == 0
    assert res_item.status == ResolutionStatus.REJECTED
    assert res_item.error is not None
    assert res_item.error.code == ResolutionErrorCode.CUSTOMER_REQUEST_MISMATCH


@pytest.mark.anyio
async def test_missing_or_invalid_policy_evidence_fails_closed(db_session: Session) -> None:
    cust, order, item = _seed_order(db_session)
    repos = create_repository_bundle(db_session)
    req_text = f"I want a refund for order #{order.id}."
    llm = _CountingResLLM()
    agent = ResolutionAgent(
        llm,
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )

    # Undetermined policy -> fails closed without LLM
    res_undet = await agent.run(
        ResolutionAgentRequest(
            customer_request=req_text,
            investigation_result=_make_inv(cust.id, order.id, req_text),
            policy_result=PolicyAgentResult(status=PolicyAgentStatus.UNDETERMINED),
            order_id=order.id,
            selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        ),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )
    assert llm.call_count == 0
    assert res_undet.status == ResolutionStatus.UNDETERMINED

    # Missing citations -> does not trigger fast path (falls back to semantic/LLM check)
    res_no_cit = await agent.run(
        ResolutionAgentRequest(
            customer_request=req_text,
            investigation_result=_make_inv(cust.id, order.id, req_text),
            policy_result=_make_assessed_policy(include_citations=False),
            order_id=order.id,
            selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        ),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )
    assert llm.call_count == 2
    assert res_no_cit.error is not None
    assert res_no_cit.error.code == ResolutionErrorCode.INVALID_CITATION
    assert res_no_cit.proposal is None or res_no_cit.proposal.resolution_type != ResolutionType.REFUND


@pytest.mark.anyio
async def test_ineligible_return_cannot_generate_refund_proposal(db_session: Session) -> None:
    cust, order, item = _seed_order(db_session, return_status=ReturnStatus.COMPLETED)
    repos = create_repository_bundle(db_session)
    req_text = f"I want a refund for order #{order.id}."
    llm = _CountingResLLM()
    agent = ResolutionAgent(
        llm,
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )
    res = await agent.run(
        ResolutionAgentRequest(
            customer_request=req_text,
            investigation_result=_make_inv(cust.id, order.id, req_text),
            policy_result=_make_assessed_policy(),
            order_id=order.id,
            selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        ),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )
    assert llm.call_count == 0
    assert res.status == ResolutionStatus.REJECTED
    assert res.proposal is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    "request_text",
    [
        "I am not sure whether I want a refund or replacement for order #1.",
        "The item arrived damaged and defective, please refund order #1.",
        "Carrier delay caused late delivery, requesting supervisor review and refund for order #1.",
    ],
)
async def test_ambiguous_or_special_circumstances_bypass_fast_path_and_use_llm(
    db_session: Session,
    request_text: str,
) -> None:
    cust, order, item = _seed_order(db_session)
    repos = create_repository_bundle(db_session)
    req_text = request_text.replace("#1", f"#{order.id}")
    llm = _CountingResLLM(
        _LLMResolutionPayload(
            resolution_type=ResolutionType.ESCALATION,
            proposed_action="Escalate for human review.",
            explanation="Ambiguous or special circumstances require human review.",
            supporting_facts=[f"Target Order #{order.id}: status=delivered, payments=1, returns=0."],
            citation_chunk_ids=[543],
            human_review_recommended=True,
            rejection_or_escalation_reason="Requires human review.",
        )
    )
    agent = ResolutionAgent(
        llm,
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )
    res = await agent.run(
        ResolutionAgentRequest(
            customer_request=req_text,
            investigation_result=_make_inv(cust.id, order.id, req_text),
            policy_result=_make_assessed_policy(),
            order_id=order.id,
            selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        ),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )
    assert llm.call_count == 1
    assert res.status == ResolutionStatus.REQUIRES_HUMAN_REVIEW
    assert res.proposal is not None
    assert res.proposal.resolution_type == ResolutionType.ESCALATION


@pytest.mark.anyio
async def test_e2e_workflow_policy_and_resolution_zero_llm_reaches_awaiting_approval(
    db_session: Session,
) -> None:
    cust, order, item = _seed_order(db_session, unit_price_minor=150000)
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
            return _make_inv(context.customer_id, order.id, request.customer_request)

    class _FakePolReg:
        def has_tool(self, name: str) -> bool:
            return name == "retrieve_policy_evidence"

        def invoke(self, name: str, args: dict, **_kwargs) -> ToolResult[RetrievePolicyEvidenceOutput]:
            cat = args.get("category")
            evs = [
                PolicyEvidenceItem(
                    chunk_id=543, document_id=1, policy_id="POL-RET-001",
                    title="Standard Electronics Return Policy", version="1.0.0",
                    category=PolicyCategory.RETURN, section="1. Eligibility Window",
                    chunk_index=0, content=_CHUNK_543, cosine_distance=0.15, similarity_score=0.85,
                    effective_from=datetime(2026, 1, 1, tzinfo=UTC), status=PolicyStatus.PUBLISHED,
                    source_path="data/policies/return_policy.md",
                ),
                PolicyEvidenceItem(
                    chunk_id=544, document_id=1, policy_id="POL-RET-001",
                    title="Standard Electronics Return Policy", version="1.0.0",
                    category=PolicyCategory.RETURN, section="2. Mandatory Conditions",
                    chunk_index=1, content=_CHUNK_544, cosine_distance=0.18, similarity_score=0.82,
                    effective_from=datetime(2026, 1, 1, tzinfo=UTC), status=PolicyStatus.PUBLISHED,
                    source_path="data/policies/return_policy.md",
                ),
                PolicyEvidenceItem(
                    chunk_id=542, document_id=2, policy_id="POL-REF-001",
                    title="Payment Verification and Refund Calculation Policy", version="1.0.0",
                    category=PolicyCategory.REFUND, section="3. Allocation & Approval",
                    chunk_index=2, content=_REF_542, cosine_distance=0.20, similarity_score=0.80,
                    effective_from=datetime(2026, 1, 1, tzinfo=UTC), status=PolicyStatus.PUBLISHED,
                    source_path="data/policies/refund_policy.md",
                ),
            ]
            matched = [e for e in evs if cat is None or e.category.value == cat]
            return ToolResult(
                tool_name=name,
                status=ToolStatus.SUCCESS,
                summary=f"Found {len(matched)}.",
                data=RetrievePolicyEvidenceOutput(
                    query=args.get("query", ""),
                    retrieval_status=PolicyRetrievalStatus.EVIDENCE_FOUND,
                    total_evidence_count=len(matched),
                    retrieved_at=datetime.now(UTC),
                    evidence=matched,
                ),
            )

    pol_llm = _CountingResLLM()
    res_llm = _CountingResLLM()
    svc = SupportWorkflowService(
        investigation_agent=_StubInv(),
        policy_agent=PolicyAgent(pol_llm, _FakePolReg()),
        resolution_agent=ResolutionAgent(res_llm, eligibility_service=elig_svc, refund_service=refund_svc),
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
            customer_request=f"I received order #{order.id} and would like a full refund.",
            order_id=order.id,
            selected_refund_items=[{"order_item_id": item.id, "quantity": 1}],
        ),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )

    assert pol_llm.call_count == 0
    assert res_llm.call_count == 0
    assert out.workflow_status == WorkflowStatus.AWAITING_APPROVAL
    assert out.risk_assessment is not None
    assert out.risk_assessment.risk_level.value == "medium"
    assert out.resolution_result is not None
    assert out.resolution_result.proposal is not None
    assert out.resolution_result.proposal.estimated_refund_minor == 150000
    assert out.resolution_result.proposal.currency == "INR"
    assert out.resolution_result.proposal.approved is False
    assert out.resolution_result.proposal.executed is False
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
async def test_refund_vs_replacement_indecision_asks_customer_even_with_selected_items(
    db_session: Session,
) -> None:
    """Selecting line items in the form does not resolve an explicit refund-vs-replacement
    indecision: the result must be a deterministic NEEDS_INFORMATION with zero LLM calls
    and no refund amount."""
    cust, order, item = _seed_order(db_session)
    repos = create_repository_bundle(db_session)
    req_text = (
        f"My monitor from order #{order.id} arrived fine but I'm not sure whether I want "
        "a refund or a replacement."
    )
    policy = _make_assessed_policy()
    policy = policy.model_copy(
        update={
            "assessments": [
                policy.assessments[0],
                policy.assessments[1].model_copy(
                    update={
                        "eligibility_interpretation": PolicyEligibilityInterpretation.UNDETERMINED,
                        "explanation": "Customer has not yet selected whether they prefer a refund or a replacement.",
                    }
                ),
            ],
            "missing_information": [
                "Customer has not yet chosen between a refund or a replacement; "
                "please clarify preferred resolution."
            ],
        }
    )
    llm = _CountingResLLM(
        _LLMResolutionPayload(
            resolution_type=ResolutionType.REFUND,
            proposed_action="should never be called",
            explanation="should never be called",
            supporting_facts=[],
            citation_chunk_ids=[],
            human_review_recommended=True,
        )
    )
    agent = ResolutionAgent(
        llm,
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )
    res = await agent.run(
        ResolutionAgentRequest(
            customer_request=req_text,
            investigation_result=_make_inv(cust.id, order.id, req_text),
            policy_result=policy,
            order_id=order.id,
            selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        ),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )
    assert llm.call_count == 0
    assert res.status == ResolutionStatus.NEEDS_INFORMATION
    assert res.proposal is not None
    assert res.proposal.resolution_type == ResolutionType.REQUEST_INFORMATION
    assert res.proposal.estimated_refund_minor is None
    assert res.proposal.executed is False

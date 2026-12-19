from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import event
from sqlalchemy.orm import Session

from app.agents import (
    AgentStatus,
    InvestigationAgentResult,
    PolicyAgentResult,
    PolicyAgentStatus,
    PolicyAssessment,
    PolicyCitation,
    PolicyEligibilityInterpretation,
    ResolutionAgent,
    ResolutionAgentRequest,
    ResolutionErrorCode,
    ResolutionStatus,
    ResolutionType,
    ToolInvocationAudit,
)
from app.db.models import (
    Customer,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
    Return,
    ReturnStatus,
)
from app.db.session import SessionLocal, engine
from app.llm import (
    LLMProviderUnavailableError,
    LLMStructuredOutputError,
    StructuredOutputResult,
)
from app.schemas import RefundItemRequest
from app.services import (
    RefundCalculationService,
    ReturnEligibilityService,
    create_repository_bundle,
)
from app.tools import ToolStatus, TrustedCustomerContext, create_trusted_customer_context


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    """Provide a transactional session that rolls back all synthetic test data."""
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


def _ctx(customer_id: int) -> TrustedCustomerContext:
    return create_trusted_customer_context(
        customer_id, auth_source="test_server_auth", authenticated=True
    )


class _FakeResolutionLLM:
    def __init__(self, outcome) -> None:
        self._outcome = outcome
        self.calls = 0

    @property
    def provider_name(self) -> str:
        return "fake"

    @property
    def model_name(self) -> str:
        return "fake-model"

    async def generate(self, request):
        raise NotImplementedError

    async def generate_structured(
        self, messages, schema, *, config=None, max_retries=None
    ):
        self.calls += 1
        res = self._outcome(messages, schema) if callable(self._outcome) else self._outcome
        if isinstance(res, Exception):
            raise res
        parsed = schema.model_validate(res)
        return StructuredOutputResult(
            parsed=parsed,
            raw_content=parsed.model_dump_json(),
            model="fake-model",
            provider="fake",
            attempts=1,
        )


def _make_investigation_result(
    customer_id: int,
    order_id: int,
    *,
    request_text: str = "I want a refund for my order.",
    status: AgentStatus = AgentStatus.COMPLETED,
    facts: list[str] | None = None,
    with_audit: bool = True,
) -> InvestigationAgentResult:
    default_facts = [
        f"Order #{order_id}: status=delivered, delivered=True, total_minor=200000 INR.",
    ]
    audits = (
        [
            ToolInvocationAudit(
                round_number=1,
                tool_name="get_order_details",
                arguments={"customer_id": customer_id, "order_id": order_id},
                status=ToolStatus.SUCCESS,
                summary="Succeeded",
            )
        ]
        if with_audit
        else []
    )
    return InvestigationAgentResult(
        customer_id=customer_id,
        original_request=request_text,
        status=status,
        investigation_summary="Completed investigation.",
        verified_facts=default_facts if facts is None else facts,
        tools_invoked=["get_order_details"] if with_audit else [],
        evidence_references=audits,
        customer_facing_response="Checked order.",
    )


def _make_policy_result(
    *,
    status: PolicyAgentStatus = PolicyAgentStatus.ASSESSED,
    interpretation: PolicyEligibilityInterpretation = PolicyEligibilityInterpretation.ELIGIBLE,
) -> PolicyAgentResult:
    cit = PolicyCitation(
        policy_id="POL-RET-001",
        policy_title="Standard Return Policy",
        policy_version="1.0.0",
        chunk_id=101,
        section="Eligibility Window",
        supporting_text="Customers may request a return within 30 calendar days.",
        source_path="data/policies/return_policy.md",
    )
    return PolicyAgentResult(
        status=status,
        assessments=[
            PolicyAssessment(
                policy_id="POL-RET-001",
                applicable=True,
                relevant_conditions=["30 calendar days from delivery"],
                supporting_evidence=["Delivered 5 days ago"],
                contradicting_evidence=[],
                eligibility_interpretation=interpretation,
                explanation="Within 30-day window.",
                citations=[cit],
            )
        ],
        supporting_citations=[cit],
        human_review_recommended=False,
    )


def _seed_order(
    session: Session,
    *,
    delivered_days_ago: int | None = 5,
    status: OrderStatus = OrderStatus.DELIVERED,
    paid_minor: int = 200000,
    refunded_minor: int = 0,
    email: str = "res.user@example.com",
    payment_ref: str = "pay_res_1",
):
    c = Customer(name="Res User", email=email)
    delivered_at = (
        datetime.now(UTC) - timedelta(days=delivered_days_ago)
        if delivered_days_ago is not None
        else None
    )
    o = Order(
        customer=c,
        status=status,
        currency="INR",
        total_amount_minor=200000,
        delivered_at=delivered_at,
    )
    item = OrderItem(
        order=o,
        product_id="SKU-RES-1",
        product_name="Headphones",
        quantity=2,
        unit_price_minor=100000,
    )
    p = Payment(
        order=o,
        provider_reference=payment_ref,
        status=(
            PaymentStatus.PARTIALLY_REFUNDED
            if refunded_minor > 0
            else PaymentStatus.CAPTURED
        ),
        amount_minor=paid_minor,
        refunded_amount_minor=refunded_minor,
        currency="INR",
    )
    session.add_all([c, o, item, p])
    session.flush()
    return c, o, item, p


@pytest.mark.anyio
async def test_valid_refund_proposal_uses_deterministic_amount_and_read_only(
    db_session: Session,
) -> None:
    c, o, item, _p = _seed_order(db_session, delivered_days_ago=5)
    repos = create_repository_bundle(db_session)
    inv = _make_investigation_result(c.id, o.id)
    pol = _make_policy_result()

    # Notice _LLMResolutionPayload has NO amount field; LLM cannot override amount
    llm = _FakeResolutionLLM(
        {
            "resolution_type": "refund",
            "proposed_action": "Propose refund for 1 unit of Headphones.",
            "explanation": "Order is within 30-day return window.",
            "supporting_facts": inv.verified_facts,
            "citation_chunk_ids": [101],
            "required_conditions": ["Return item in original condition"],
            "human_review_recommended": True,
        }
    )

    agent = ResolutionAgent(
        llm,
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )

    executed_sql: list[str] = []

    def _rec(conn, cursor, statement, parameters, context, executemany):
        executed_sql.append(statement.strip().upper())

    event.listen(engine, "before_cursor_execute", _rec)
    try:
        res = await agent.run(
            ResolutionAgentRequest(
                customer_request="I want a refund for my order.",
                investigation_result=inv,
                policy_result=pol,
                order_id=o.id,
                selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
            ),
            context=_ctx(c.id),
        )
    finally:
        event.remove(engine, "before_cursor_execute", _rec)

    assert res.status == ResolutionStatus.VALIDATED
    assert res.proposal is not None
    assert res.proposal.resolution_type == ResolutionType.REFUND
    assert res.proposal.estimated_refund_minor == 100000
    assert res.proposal.currency == "INR"
    assert res.proposal.executed is False
    assert res.proposal.approved is False
    assert res.human_review_recommended is True
    assert any(
        v.validator_name == "RefundCalculationService" and v.passed
        for v in res.deterministic_validations
    )
    assert executed_sql
    assert all(not s.startswith(("INSERT", "UPDATE", "DELETE")) for s in executed_sql)
    assert not db_session.dirty
    assert not db_session.new
    assert not db_session.deleted


@pytest.mark.anyio
async def test_refund_exceeding_refundable_balance_is_rejected(
    db_session: Session,
) -> None:
    # Only 50,000 minor remaining refundable, but 1 unit costs 100,000 minor
    c, o, item, _p = _seed_order(
        db_session, delivered_days_ago=5, paid_minor=200000, refunded_minor=150000
    )
    repos = create_repository_bundle(db_session)
    inv = _make_investigation_result(c.id, o.id)
    pol = _make_policy_result()

    llm = _FakeResolutionLLM(
        {
            "resolution_type": "refund",
            "proposed_action": "Propose refund for 1 unit.",
            "explanation": "Within window.",
            "supporting_facts": inv.verified_facts,
            "citation_chunk_ids": [101],
        }
    )

    agent = ResolutionAgent(
        llm,
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )
    res = await agent.run(
        ResolutionAgentRequest(
            customer_request="I want a refund for my order.",
            investigation_result=inv,
            policy_result=pol,
            order_id=o.id,
            selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        ),
        context=_ctx(c.id),
    )

    assert res.status == ResolutionStatus.REJECTED
    assert res.error is not None
    assert res.error.code == ResolutionErrorCode.DETERMINISTIC_VALIDATION_FAILED
    assert res.proposal is not None
    assert res.proposal.estimated_refund_minor is None


@pytest.mark.anyio
async def test_return_rejection_and_delivery_timestamp_validation(
    db_session: Session,
) -> None:
    repos = create_repository_bundle(db_session)

    # 1. Outside 30-day window (35 days ago) -> ReturnRejection VALIDATED
    c1, o_old, _item1, _p1 = _seed_order(db_session, delivered_days_ago=35)
    inv1 = _make_investigation_result(c1.id, o_old.id, request_text="Return my old order.")
    pol_inelig = _make_policy_result(
        interpretation=PolicyEligibilityInterpretation.INELIGIBLE
    )
    llm_rej = _FakeResolutionLLM(
        {
            "resolution_type": "return_rejection",
            "proposed_action": "Reject return request as outside 30-day window.",
            "explanation": "Order was delivered 35 days ago.",
            "supporting_facts": inv1.verified_facts,
            "citation_chunk_ids": [101],
        }
    )
    agent = ResolutionAgent(
        llm_rej,
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )
    res_rej = await agent.run(
        ResolutionAgentRequest(
            customer_request="Return my old order.",
            investigation_result=inv1,
            policy_result=pol_inelig,
            order_id=o_old.id,
        ),
        context=_ctx(c1.id),
    )
    assert res_rej.status == ResolutionStatus.VALIDATED
    assert res_rej.proposal is not None
    assert res_rej.proposal.resolution_type == ResolutionType.RETURN_REJECTION

    # 2. Missing delivery timestamp -> refund/replacement must NOT be VALIDATED
    c2 = Customer(name="Missing TS", email="missing.ts@example.com")
    o_no_ts = Order(
        customer=c2,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=100000,
        delivered_at=None,
    )
    item2 = OrderItem(
        order=o_no_ts,
        product_id="SKU-2",
        product_name="Cable",
        quantity=1,
        unit_price_minor=100000,
    )
    p2 = Payment(
        order=o_no_ts,
        provider_reference="pay_no_ts",
        status=PaymentStatus.CAPTURED,
        amount_minor=100000,
        currency="INR",
    )
    db_session.add_all([c2, o_no_ts, item2, p2])
    db_session.flush()

    inv2 = _make_investigation_result(c2.id, o_no_ts.id, request_text="Refund missing ts.")
    pol_ok = _make_policy_result()
    llm_ref = _FakeResolutionLLM(
        {
            "resolution_type": "refund",
            "proposed_action": "Propose refund.",
            "explanation": "Attempting refund.",
            "supporting_facts": inv2.verified_facts,
            "citation_chunk_ids": [101],
        }
    )
    res_no_ts = await ResolutionAgent(
        llm_ref,
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    ).run(
        ResolutionAgentRequest(
            customer_request="Refund missing ts.",
            investigation_result=inv2,
            policy_result=pol_ok,
            order_id=o_no_ts.id,
            selected_refund_items=[RefundItemRequest(order_item_id=item2.id, quantity=1)],
        ),
        context=_ctx(c2.id),
    )
    assert res_no_ts.status == ResolutionStatus.REJECTED
    assert res_no_ts.error is not None
    assert res_no_ts.error.code == ResolutionErrorCode.DETERMINISTIC_VALIDATION_FAILED


@pytest.mark.anyio
async def test_undetermined_conflicting_missing_facts_and_unsupported_types(
    db_session: Session,
) -> None:
    inv = _make_investigation_result(1, 10)
    llm_unused = _FakeResolutionLLM({})
    agent_unused = ResolutionAgent(llm_unused)

    # 1. Policy status undetermined -> UNDETERMINED without calling LLM
    res_undet = await agent_unused.run(
        ResolutionAgentRequest(
            customer_request="I want a refund for my order.",
            investigation_result=inv,
            policy_result=_make_policy_result(status=PolicyAgentStatus.UNDETERMINED),
        ),
        context=_ctx(1),
    )
    assert res_undet.status == ResolutionStatus.UNDETERMINED
    assert res_undet.human_review_recommended is True
    assert llm_unused.calls == 0

    # 2. Conflicting policy evidence -> REQUIRES_HUMAN_REVIEW without calling LLM
    res_conf = await agent_unused.run(
        ResolutionAgentRequest(
            customer_request="I want a refund for my order.",
            investigation_result=inv,
            policy_result=_make_policy_result(
                status=PolicyAgentStatus.CONFLICTING_EVIDENCE
            ),
        ),
        context=_ctx(1),
    )
    assert res_conf.status == ResolutionStatus.REQUIRES_HUMAN_REVIEW
    assert res_conf.error is not None
    assert res_conf.error.code == ResolutionErrorCode.POLICY_CONFLICT
    assert llm_unused.calls == 0

    # 3. Missing investigation facts -> NEEDS_INFORMATION
    inv_empty = _make_investigation_result(1, 10, facts=[], with_audit=False)
    res_empty = await agent_unused.run(
        ResolutionAgentRequest(
            customer_request="I want a refund for my order.",
            investigation_result=inv_empty,
            policy_result=_make_policy_result(),
        ),
        context=_ctx(1),
    )
    assert res_empty.status == ResolutionStatus.NEEDS_INFORMATION
    assert res_empty.error is not None
    assert res_empty.error.code == ResolutionErrorCode.INSUFFICIENT_EVIDENCE

    # 4. Unsupported resolution type (LLM proposes REFUND when policy is INELIGIBLE)
    llm_bad_type = _FakeResolutionLLM(
        {
            "resolution_type": "refund",
            "proposed_action": "Give refund anyway.",
            "explanation": "Ignoring ineligibility.",
            "supporting_facts": inv.verified_facts,
            "citation_chunk_ids": [101],
        }
    )
    res_unsup = await ResolutionAgent(llm_bad_type).run(
        ResolutionAgentRequest(
            customer_request="I want a refund for my order.",
            investigation_result=inv,
            policy_result=_make_policy_result(
                interpretation=PolicyEligibilityInterpretation.INELIGIBLE
            ),
        ),
        context=_ctx(1),
    )
    assert res_unsup.status == ResolutionStatus.REJECTED
    assert res_unsup.error is not None
    assert res_unsup.error.code == ResolutionErrorCode.UNSUPPORTED_RESOLUTION


@pytest.mark.anyio
async def test_fabricated_citation_fact_mismatch_and_llm_failures() -> None:
    inv = _make_investigation_result(1, 10)
    pol = _make_policy_result()

    # 1. Fabricated policy citation chunk_id
    res_bad_cit = await ResolutionAgent(
        _FakeResolutionLLM(
            {
                "resolution_type": "escalation",
                "proposed_action": "Escalate",
                "explanation": "Escalate.",
                "supporting_facts": inv.verified_facts,
                "citation_chunk_ids": [999999],
            }
        )
    ).run(
        ResolutionAgentRequest(
            customer_request="I want a refund for my order.",
            investigation_result=inv,
            policy_result=pol,
        ),
        context=_ctx(1),
    )
    assert res_bad_cit.status == ResolutionStatus.FAILED
    assert res_bad_cit.error is not None
    assert res_bad_cit.error.code == ResolutionErrorCode.INVALID_CITATION

    # 2. Fabricated investigation fact
    res_bad_fact = await ResolutionAgent(
        _FakeResolutionLLM(
            {
                "resolution_type": "escalation",
                "proposed_action": "Escalate",
                "explanation": "Escalate.",
                "supporting_facts": ["Invented fact not in InvestigationAgentResult"],
                "citation_chunk_ids": [101],
            }
        )
    ).run(
        ResolutionAgentRequest(
            customer_request="I want a refund for my order.",
            investigation_result=inv,
            policy_result=pol,
        ),
        context=_ctx(1),
    )
    assert res_bad_fact.status == ResolutionStatus.FAILED
    assert res_bad_fact.error is not None
    assert res_bad_fact.error.code == ResolutionErrorCode.INVALID_FACT

    # 3. Customer/request mismatch & missing trusted context
    agent_ok = ResolutionAgent(_FakeResolutionLLM({}))
    assert (
        await agent_ok.run(
            ResolutionAgentRequest(
                customer_request="I want a refund for my order.",
                investigation_result=inv,
                policy_result=pol,
            ),
            context=None,
        )
    ).error.code == ResolutionErrorCode.MISSING_TRUSTED_CONTEXT

    assert (
        await agent_ok.run(
            ResolutionAgentRequest(
                customer_request="I want a refund for my order.",
                investigation_result=inv,
                policy_result=pol,
            ),
            context=_ctx(2),
        )
    ).error.code == ResolutionErrorCode.CUSTOMER_REQUEST_MISMATCH

    assert (
        await agent_ok.run(
            ResolutionAgentRequest(
                customer_request="Different customer request",
                investigation_result=inv,
                policy_result=pol,
            ),
            context=_ctx(1),
        )
    ).error.code == ResolutionErrorCode.CUSTOMER_REQUEST_MISMATCH

    # 4. Provider unavailable & malformed structured output
    assert (
        await ResolutionAgent(
            _FakeResolutionLLM(LLMProviderUnavailableError("Offline"))
        ).run(
            ResolutionAgentRequest(
                customer_request="I want a refund for my order.",
                investigation_result=inv,
                policy_result=pol,
            ),
            context=_ctx(1),
        )
    ).error.code == ResolutionErrorCode.PROVIDER_UNAVAILABLE

    assert (
        await ResolutionAgent(
            _FakeResolutionLLM(LLMStructuredOutputError("Bad JSON"))
        ).run(
            ResolutionAgentRequest(
                customer_request="I want a refund for my order.",
                investigation_result=inv,
                policy_result=pol,
            ),
            context=_ctx(1),
        )
    ).error.code == ResolutionErrorCode.MALFORMED_STRUCTURED_OUTPUT


@pytest.mark.anyio
async def test_request_info_escalation_no_action_and_non_validated_cancellation() -> None:
    inv = _make_investigation_result(1, 10)
    pol = _make_policy_result()

    # 1. REQUEST_INFORMATION
    res_info = await ResolutionAgent(
        _FakeResolutionLLM(
            {
                "resolution_type": "request_information",
                "proposed_action": "Ask customer which item they want to return.",
                "explanation": "Need item selection.",
                "supporting_facts": inv.verified_facts,
                "citation_chunk_ids": [101],
                "missing_information": ["Selected item ID"],
                "human_review_recommended": False,
            }
        )
    ).run(
        ResolutionAgentRequest(
            customer_request="I want a refund for my order.",
            investigation_result=inv,
            policy_result=pol,
        ),
        context=_ctx(1),
    )
    assert res_info.status == ResolutionStatus.NEEDS_INFORMATION

    # 2. ESCALATION
    res_esc = await ResolutionAgent(
        _FakeResolutionLLM(
            {
                "resolution_type": "escalation",
                "proposed_action": "Escalate to supervisor.",
                "explanation": "Special exception.",
                "supporting_facts": inv.verified_facts,
                "citation_chunk_ids": [101],
            }
        )
    ).run(
        ResolutionAgentRequest(
            customer_request="I want a refund for my order.",
            investigation_result=inv,
            policy_result=pol,
        ),
        context=_ctx(1),
    )
    assert res_esc.status == ResolutionStatus.REQUIRES_HUMAN_REVIEW
    assert res_esc.human_review_recommended is True

    # 3. NO_ACTION
    res_none = await ResolutionAgent(
        _FakeResolutionLLM(
            {
                "resolution_type": "no_action",
                "proposed_action": "No action needed.",
                "explanation": "Customer only inquired.",
                "supporting_facts": inv.verified_facts,
                "citation_chunk_ids": [101],
                "human_review_recommended": False,
            }
        )
    ).run(
        ResolutionAgentRequest(
            customer_request="I want a refund for my order.",
            investigation_result=inv,
            policy_result=pol,
        ),
        context=_ctx(1),
    )
    assert res_none.status == ResolutionStatus.PROPOSED

    # 4. CANCELLATION has no deterministic validator -> NEVER marked VALIDATED
    res_cancel = await ResolutionAgent(
        _FakeResolutionLLM(
            {
                "resolution_type": "cancellation",
                "proposed_action": "Cancel order.",
                "explanation": "Customer requested cancellation.",
                "supporting_facts": inv.verified_facts,
                "citation_chunk_ids": [101],
            }
        )
    ).run(
        ResolutionAgentRequest(
            customer_request="I want a refund for my order.",
            investigation_result=inv,
            policy_result=pol,
        ),
        context=_ctx(1),
    )
    assert res_cancel.status != ResolutionStatus.VALIDATED
    assert res_cancel.status == ResolutionStatus.REQUIRES_HUMAN_REVIEW
    assert res_cancel.human_review_recommended is True


def _make_mixed_return_refund_policy_result() -> PolicyAgentResult:
    ret_cit = PolicyCitation(
        policy_id="POL-RET-001",
        policy_title="Standard Return Policy",
        policy_version="1.0.0",
        chunk_id=101,
        section="Eligibility Window",
        supporting_text="Customers may request a return within 30 calendar days.",
        source_path="data/policies/return_policy.md",
    )
    ref_cit = PolicyCitation(
        policy_id="POL-REF-001",
        policy_title="Payment Verification and Refund Calculation Policy",
        policy_version="1.0.0",
        chunk_id=102,
        section="Refundable Balance",
        supporting_text="Only captured and partially_refunded payments contribute.",
        source_path="data/policies/refund_policy.md",
    )
    return PolicyAgentResult(
        status=PolicyAgentStatus.ASSESSED,
        assessments=[
            PolicyAssessment(
                policy_id="POL-RET-001",
                applicable=True,
                relevant_conditions=["30 calendar days from delivery"],
                supporting_evidence=["Delivered 12 days ago"],
                contradicting_evidence=[],
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="Within 30-day return window.",
                citations=[ret_cit],
            ),
            PolicyAssessment(
                policy_id="POL-REF-001",
                applicable=True,
                relevant_conditions=["Remaining refundable balance required"],
                supporting_evidence=[],
                contradicting_evidence=[
                    "Order has zero remaining refundable balance across captured or partially refunded payments."
                ],
                eligibility_interpretation=PolicyEligibilityInterpretation.INELIGIBLE,
                explanation=(
                    "Order has zero remaining refundable balance across captured "
                    "or partially refunded payments."
                ),
                citations=[ref_cit],
            ),
        ],
        supporting_citations=[ret_cit, ref_cit],
        human_review_recommended=False,
    )


@pytest.mark.anyio
async def test_return_rejection_validates_zero_refundable_balance_within_return_window(
    db_session: Session,
) -> None:
    """Reproduces WF-001977: return-eligible order that was already fully refunded."""
    from app.schemas.risk_approval import RiskLevel, RiskReasonCode
    from app.services.risk_assessment_service import RiskAssessmentService

    repos = create_repository_bundle(db_session)
    customer, order, item, payment = _seed_order(
        db_session, delivered_days_ago=12, paid_minor=75000, refunded_minor=75000
    )
    payment.status = PaymentStatus.REFUNDED
    db_session.flush()

    req_text = "I want a refund for my order as i dont like this color"
    inv = _make_investigation_result(customer.id, order.id, request_text=req_text)
    pol = _make_mixed_return_refund_policy_result()
    llm = _FakeResolutionLLM(
        {
            "resolution_type": "return_rejection",
            "proposed_action": "Reject refund request",
            "explanation": "Order has zero remaining refundable balance despite being within the 30-day return window.",
            "supporting_facts": inv.verified_facts,
            "citation_chunk_ids": [101, 102],
            "rejection_or_escalation_reason": "Already fully refunded (0 INR remaining refundable balance).",
        }
    )
    agent = ResolutionAgent(
        llm,
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )

    res = await agent.run(
        ResolutionAgentRequest(
            customer_request=req_text,
            investigation_result=inv,
            policy_result=pol,
            order_id=order.id,
            selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        ),
        context=_ctx(customer.id),
    )

    assert res.status == ResolutionStatus.VALIDATED
    assert res.error is None
    assert res.human_review_recommended is True
    assert res.proposal is not None
    assert res.proposal.resolution_type == ResolutionType.RETURN_REJECTION
    assert llm.calls == 0
    assert res.audit_metadata["fast_path"] == "deterministic_zero_balance_rejection"
    assert res.audit_metadata["llm_skipped"] is True
    assert res.proposal.rejection_or_escalation_reason == (
        f"Order {order.id} has 0 INR remaining refundable balance "
        "(captured=75000, refunded=75000)."
    )
    by_validator = {r.validator_name: r for r in res.deterministic_validations}
    assert by_validator["ReturnEligibilityService"].passed is True
    assert by_validator["ReturnEligibilityService"].eligibility_result is not None
    assert by_validator["ReturnEligibilityService"].eligibility_result.eligible is True
    assert "separately" in by_validator["ReturnEligibilityService"].message
    assert by_validator["PaymentService"].passed is True
    assert by_validator["PaymentService"].reason_code == "no_remaining_refundable_balance"
    assert "0 INR" in by_validator["PaymentService"].message
    assert "captured=75000" in by_validator["PaymentService"].message
    assert "refunded=75000" in by_validator["PaymentService"].message

    risk = RiskAssessmentService().assess(res, policy_result=pol)
    assert risk.risk_level == RiskLevel.MEDIUM
    assert RiskReasonCode.BUSINESS_VALIDATION_FAILED not in risk.reason_codes
    assert RiskReasonCode.UNSUPPORTED_AUTO_ACTION_TYPE in risk.reason_codes
    assert RiskReasonCode.INCOMPLETE_EVIDENCE not in risk.reason_codes


@pytest.mark.anyio
async def test_return_rejection_flags_available_balance_partial_balance_and_missing_payments(
    db_session: Session,
) -> None:
    repos = create_repository_bundle(db_session)

    # 1. Positive full refundable balance -> accurate conflict message (not just "found order eligible")
    c1, o1, item1, _p1 = _seed_order(
        db_session, delivered_days_ago=10, paid_minor=200000, refunded_minor=0
    )
    req1 = "I want a refund for my order."
    inv1 = _make_investigation_result(c1.id, o1.id, request_text=req1)
    pol1 = _make_mixed_return_refund_policy_result()
    llm1 = _FakeResolutionLLM(
        {
            "resolution_type": "return_rejection",
            "proposed_action": "Reject refund request",
            "explanation": "Proposed rejection.",
            "supporting_facts": inv1.verified_facts,
            "citation_chunk_ids": [101, 102],
        }
    )
    agent = ResolutionAgent(
        llm1,
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )
    res1 = await agent.run(
        ResolutionAgentRequest(
            customer_request=req1,
            investigation_result=inv1,
            policy_result=pol1,
            order_id=o1.id,
            selected_refund_items=[RefundItemRequest(order_item_id=item1.id, quantity=1)],
        ),
        context=_ctx(c1.id),
    )
    assert res1.status == ResolutionStatus.REQUIRES_HUMAN_REVIEW
    assert res1.error is not None
    assert res1.error.code == ResolutionErrorCode.DETERMINISTIC_VALIDATION_FAILED
    assert "eligible for return" in res1.error.message
    assert "200000 INR remaining refundable balance" in res1.error.message

    # 2. Partial refund leaves 40000 INR, selected item subtotal is 100000 INR -> partial refund review
    c2, o2, item2, _p2 = _seed_order(
        db_session,
        delivered_days_ago=10,
        paid_minor=100000,
        refunded_minor=60000,
        email="res.partial@example.com",
        payment_ref="pay_res_partial_1",
    )
    inv2 = _make_investigation_result(c2.id, o2.id, request_text=req1)
    llm2 = _FakeResolutionLLM(
        {
            "resolution_type": "return_rejection",
            "proposed_action": "Reject refund request",
            "explanation": "Proposed rejection.",
            "supporting_facts": inv2.verified_facts,
            "citation_chunk_ids": [101, 102],
        }
    )
    agent2 = ResolutionAgent(
        llm2,
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )
    res2 = await agent2.run(
        ResolutionAgentRequest(
            customer_request=req1,
            investigation_result=inv2,
            policy_result=pol1,
            order_id=o2.id,
            selected_refund_items=[RefundItemRequest(order_item_id=item2.id, quantity=1)],
        ),
        context=_ctx(c2.id),
    )
    assert res2.status == ResolutionStatus.REQUIRES_HUMAN_REVIEW
    assert res2.error is not None
    assert "partial refund review required" in res2.error.message
    assert "40000 INR" in res2.error.message

    # 3. Missing payment records -> fail safe, never treat as verified zero balance
    c3 = Customer(name="No Pay", email="no.pay@example.com")
    o3 = Order(
        customer=c3,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=50000,
        delivered_at=datetime.now(UTC) - timedelta(days=5),
    )
    item3 = OrderItem(
        order=o3,
        product_id="SKU-NP",
        product_name="Adapter",
        quantity=1,
        unit_price_minor=50000,
    )
    db_session.add_all([c3, o3, item3])
    db_session.flush()
    inv3 = _make_investigation_result(c3.id, o3.id, request_text=req1)
    llm3 = _FakeResolutionLLM(
        {
            "resolution_type": "return_rejection",
            "proposed_action": "Reject refund request",
            "explanation": "Proposed rejection.",
            "supporting_facts": inv3.verified_facts,
            "citation_chunk_ids": [101, 102],
        }
    )
    agent3 = ResolutionAgent(
        llm3,
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )
    res3 = await agent3.run(
        ResolutionAgentRequest(
            customer_request=req1,
            investigation_result=inv3,
            policy_result=pol1,
            order_id=o3.id,
            selected_refund_items=[RefundItemRequest(order_item_id=item3.id, quantity=1)],
        ),
        context=_ctx(c3.id),
    )
    assert res3.status == ResolutionStatus.REQUIRES_HUMAN_REVIEW
    assert any(r.reason_code == "no_payment_records" for r in res3.deterministic_validations)

    # 4. Pure return rejection (no refund intent, no selected items, no POL-REF-001 ineligible)
    req4 = "Please accept a return of my order."
    inv4 = _make_investigation_result(c1.id, o1.id, request_text=req4)
    pol4 = _make_policy_result(interpretation=PolicyEligibilityInterpretation.INELIGIBLE)
    llm4 = _FakeResolutionLLM(
        {
            "resolution_type": "return_rejection",
            "proposed_action": "Reject return request",
            "explanation": "Proposed return rejection.",
            "supporting_facts": inv4.verified_facts,
            "citation_chunk_ids": [101],
        }
    )
    agent4 = ResolutionAgent(
        llm4,
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )
    res4 = await agent4.run(
        ResolutionAgentRequest(
            customer_request=req4,
            investigation_result=inv4,
            policy_result=pol4,
            order_id=o1.id,
        ),
        context=_ctx(c1.id),
    )
    assert res4.status == ResolutionStatus.REQUIRES_HUMAN_REVIEW
    assert res4.error is not None
    assert "deterministic return-eligibility check found order" in res4.error.message
    assert "eligible for return" in res4.error.message


def test_policy_agent_ineligible_refund_omits_execution_approval_boilerplate() -> None:
    from app.agents.policy_agent import PolicyAgent
    from app.agents.policy_agent_schemas import RefundVerificationContext
    from app.db.models.enums import PolicyCategory, PolicyStatus
    from app.tools.schemas import PolicyEvidenceItem

    ev = PolicyEvidenceItem(
        chunk_id=542,
        document_id=1,
        policy_id="POL-REF-001",
        title="Payment Verification and Refund Calculation Policy",
        category=PolicyCategory.REFUND,
        version="1.0.0",
        section="3. Allocation & Approval",
        chunk_index=0,
        content="All refund proposals require explicit human approval before external payment execution.",
        source_path="data/policies/refund_policy.md",
        cosine_distance=0.1,
        similarity_score=0.9,
        effective_from=datetime(2026, 1, 1, tzinfo=UTC),
        status=PolicyStatus.PUBLISHED,
    )
    rv = RefundVerificationContext(
        order_id=20937,
        payment_verified=True,
        observed_payment_statuses=["refunded"],
        total_remaining_refundable_minor=0,
        currency="INR",
        calculation_succeeded=False,
        ineligible=True,
        failure_reason=(
            "Order has zero remaining refundable balance across captured or "
            "partially refunded payments."
        ),
    )
    assessment, _citations = PolicyAgent._build_deterministic_refund_assessment(
        {ev.chunk_id: ev}, rv
    )
    assert assessment is not None
    assert assessment.eligibility_interpretation == PolicyEligibilityInterpretation.INELIGIBLE
    assert "Payment execution remains subject to explicit human approval." not in (
        assessment.explanation
    )


@pytest.mark.anyio
async def test_approval_request_node_clears_stale_escalation_reason(
    db_session: Session,
) -> None:
    from app.services.audit_service import AuditService
    from app.services.human_approval_service import HumanApprovalService
    from app.services.risk_assessment_service import RiskAssessmentService
    from app.workflows.nodes import SupportWorkflowNodes
    from app.workflows.state import WorkflowStage, WorkflowStatus

    customer, order, _item, _payment = _seed_order(
        db_session, delivered_days_ago=12, paid_minor=75000, refunded_minor=75000
    )
    audit = AuditService(db_session)
    approval_svc = HumanApprovalService(db_session, audit_service=audit)

    pol = _make_mixed_return_refund_policy_result()
    inv = _make_investigation_result(customer.id, order.id)
    from app.agents.resolution_agent_schemas import (
        ResolutionAgentResult,
        ResolutionProposal,
    )

    res_result = ResolutionAgentResult(
        customer_id=customer.id,
        order_id=order.id,
        status=ResolutionStatus.VALIDATED,
        proposal=ResolutionProposal(
            resolution_type=ResolutionType.RETURN_REJECTION,
            proposed_action="Reject refund request",
            explanation="Zero remaining refundable balance.",
            applicable_policy_ids=["POL-REF-001", "POL-RET-001"],
            applicable_policy_versions=["1.0.0"],
            validation_status=ResolutionStatus.VALIDATED,
            human_review_recommended=True,
        ),
        human_review_recommended=True,
    )
    risk = RiskAssessmentService().assess(res_result, policy_result=pol)
    nodes = SupportWorkflowNodes(
        investigation_agent=object(),  # type: ignore[arg-type]
        policy_agent=object(),  # type: ignore[arg-type]
        resolution_agent=object(),  # type: ignore[arg-type]
        risk_service=RiskAssessmentService(),
        approval_service=approval_svc,
        audit_service=audit,
    )
    state = {
        "thread_id": "wf_clear_stale_esc_reason",
        "customer_id": customer.id,
        "customer_request": inv.original_request,
        "resolution_result": res_result.model_dump(mode="json"),
        "risk_assessment": risk.model_dump(mode="json"),
        "escalation_reason": "Stale reason from tentative resolution stage.",
        "node_sequence": ["investigation_node", "policy_node", "resolution_node", "risk_assessment_node"],
        "errors": [],
    }
    out = await nodes.approval_request_node(
        state,  # type: ignore[arg-type]
        config={"configurable": {"trusted_customer_context": _ctx(customer.id)}},
    )
    assert out["workflow_status"] == WorkflowStatus.AWAITING_APPROVAL.value
    assert out["current_stage"] == WorkflowStage.AWAITING_APPROVAL.value
    assert out["escalation_reason"] is None


@pytest.mark.anyio
async def test_zero_balance_return_wording_uses_deterministic_rejection_fast_path(
    db_session: Session,
) -> None:
    """Reproduces WF-001978: 'want to return' wording on an already-refunded order skips LLM."""
    from app.schemas.risk_approval import RiskLevel, RiskReasonCode
    from app.services.risk_assessment_service import RiskAssessmentService

    repos = create_repository_bundle(db_session)
    customer, order, item, payment = _seed_order(
        db_session,
        delivered_days_ago=12,
        paid_minor=75000,
        refunded_minor=75000,
        email="wf1978.return@example.com",
        payment_ref="pay_wf1978_1",
    )
    payment.status = PaymentStatus.REFUNDED
    db_session.flush()

    req_text = "i dont like the color so i want to return"
    inv = _make_investigation_result(customer.id, order.id, request_text=req_text)
    pol = _make_mixed_return_refund_policy_result()
    llm = _FakeResolutionLLM(AssertionError("LLM must not be called for zero-balance rejection"))
    agent = ResolutionAgent(
        llm,
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )

    res = await agent.run(
        ResolutionAgentRequest(
            customer_request=req_text,
            investigation_result=inv,
            policy_result=pol,
            order_id=order.id,
            selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        ),
        context=_ctx(customer.id),
    )

    assert llm.calls == 0
    assert res.status == ResolutionStatus.VALIDATED
    assert res.error is None
    assert res.proposal is not None
    assert res.proposal.resolution_type == ResolutionType.RETURN_REJECTION
    assert res.proposal.executed is False
    assert res.proposal.approved is False
    assert res.proposal.estimated_refund_minor is None
    assert res.proposal.supporting_facts == inv.verified_facts
    assert "ineligible" in res.proposal.explanation.lower()
    assert "0 INR remaining refundable balance" in res.proposal.explanation
    assert "payment execution requires" not in res.proposal.explanation.lower()
    assert res.audit_metadata == {
        "fast_path": "deterministic_zero_balance_rejection",
        "llm_skipped": True,
    }

    risk = RiskAssessmentService().assess(res, policy_result=pol)
    assert risk.risk_level == RiskLevel.MEDIUM
    assert RiskReasonCode.BUSINESS_VALIDATION_FAILED not in risk.reason_codes
    assert RiskReasonCode.UNSUPPORTED_AUTO_ACTION_TYPE in risk.reason_codes


@pytest.mark.anyio
async def test_resolution_llm_grounding_retry_recovers_and_fails_closed_when_repeated() -> None:
    inv = _make_investigation_result(1, 100)
    pol = _make_policy_result(interpretation=PolicyEligibilityInterpretation.INELIGIBLE)
    seen_messages: list[list] = []

    def _recover_on_retry(messages, _schema):
        seen_messages.append(messages)
        if len(seen_messages) == 1:
            return {
                "resolution_type": "escalation",
                "proposed_action": "Escalate",
                "explanation": "Escalate for review.",
                "supporting_facts": [
                    "Order has zero remaining refundable balance across captured or partially refunded payments."
                ],
                "citation_chunk_ids": [101],
            }
        return {
            "resolution_type": "escalation",
            "proposed_action": "Escalate",
            "explanation": "Escalate for review.",
            "supporting_facts": inv.verified_facts,
            "citation_chunk_ids": [101],
        }

    llm_retry_ok = _FakeResolutionLLM(_recover_on_retry)
    res_ok = await ResolutionAgent(llm_retry_ok).run(
        ResolutionAgentRequest(
            customer_request=inv.original_request,
            investigation_result=inv,
            policy_result=pol,
        ),
        context=_ctx(1),
    )
    assert llm_retry_ok.calls == 2
    assert res_ok.status == ResolutionStatus.REQUIRES_HUMAN_REVIEW
    assert res_ok.proposal is not None
    assert res_ok.proposal.supporting_facts == inv.verified_facts
    assert res_ok.audit_metadata["llm_attempts"] == 2
    assert (
        "Copy supporting_facts verbatim from the VERIFIED INVESTIGATION FACTS list ONLY"
        in seen_messages[0][1].content
    )
    assert "Do NOT copy lines from POLICY ASSESSMENTS" in seen_messages[0][1].content
    assert "VALIDATION ERROR (invalid_fact)" in seen_messages[1][-1].content

    llm_still_bad = _FakeResolutionLLM(
        {
            "resolution_type": "escalation",
            "proposed_action": "Escalate",
            "explanation": "Escalate for review.",
            "supporting_facts": ["Never in investigation result."],
            "citation_chunk_ids": [101],
        }
    )
    res_fail = await ResolutionAgent(llm_still_bad).run(
        ResolutionAgentRequest(
            customer_request=inv.original_request,
            investigation_result=inv,
            policy_result=pol,
        ),
        context=_ctx(1),
    )
    assert llm_still_bad.calls == 2
    assert res_fail.status == ResolutionStatus.FAILED
    assert res_fail.error is not None
    assert res_fail.error.code == ResolutionErrorCode.INVALID_FACT


@pytest.mark.anyio
async def test_refund_on_order_with_completed_return_uses_deterministic_rejection_fast_path(
    db_session: Session,
) -> None:
    """Regression: a completed return left the LLM to decide an already-settled refund."""
    repos = create_repository_bundle(db_session)
    customer, order, item, _payment = _seed_order(
        db_session,
        delivered_days_ago=10,
        email="completed.return@example.com",
        payment_ref="pay_completed_return_1",
    )
    db_session.add(Return(order_id=order.id, status=ReturnStatus.COMPLETED))
    db_session.flush()

    req_text = f"I want a refund for order #{order.id}"
    inv = _make_investigation_result(customer.id, order.id, request_text=req_text)
    pol = _make_mixed_return_refund_policy_result()
    llm = _FakeResolutionLLM(AssertionError("LLM must not be called for a settled return"))
    agent = ResolutionAgent(
        llm,
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )

    res = await agent.run(
        ResolutionAgentRequest(
            customer_request=req_text,
            investigation_result=inv,
            policy_result=pol,
            order_id=order.id,
            selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
        ),
        context=_ctx(customer.id),
    )

    assert llm.calls == 0
    assert res.status == ResolutionStatus.VALIDATED
    assert res.proposal is not None
    assert res.proposal.resolution_type == ResolutionType.RETURN_REJECTION
    assert res.proposal.executed is False
    assert res.proposal.approved is False
    assert res.proposal.estimated_refund_minor is None
    assert "already has a completed return" in res.proposal.explanation
    assert res.proposal.explanation.count("already has a completed return.") == 1
    assert res.audit_metadata == {
        "fast_path": "deterministic_return_status_rejection",
        "llm_skipped": True,
    }


def test_expired_return_window_does_not_take_deterministic_rejection_fast_path(
    db_session: Session,
) -> None:
    """Expired windows stay with supervisor review (POL-RET-001 Section 3), not auto-rejection."""
    repos = create_repository_bundle(db_session)
    customer, order, item, _payment = _seed_order(
        db_session,
        delivered_days_ago=45,
        email="expired.window@example.com",
        payment_ref="pay_expired_window_1",
    )
    req_text = f"I want a refund for order #{order.id}"
    agent = ResolutionAgent(
        _FakeResolutionLLM(AssertionError("not reached")),
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )
    request = ResolutionAgentRequest(
        customer_request=req_text,
        investigation_result=_make_investigation_result(customer.id, order.id, request_text=req_text),
        policy_result=_make_mixed_return_refund_policy_result(),
        order_id=order.id,
        selected_refund_items=[RefundItemRequest(order_item_id=item.id, quantity=1)],
    )
    assert (
        agent._try_deterministic_zero_balance_rejection_fast_path(
            request=request,
            customer_id=customer.id,
            order_id=order.id,
            permitted={ResolutionType.RETURN_REJECTION, ResolutionType.REFUND},
            evidence_refs=[],
        )
        is None
    )


_RESUMED_PREFIX = (
    "The headphones from order #{oid} work but I'm not sure whether I want a refund "
    "or a replacement.\n\nCustomer follow-up information:\n"
)


@pytest.mark.anyio
async def test_resumed_refund_choice_on_completed_return_order_skips_llm(
    db_session: Session,
) -> None:
    """Regression: the original 'refund or replacement' wording kept the resumed request on the LLM."""
    repos = create_repository_bundle(db_session)
    customer, order, _item, _payment = _seed_order(
        db_session,
        delivered_days_ago=9,
        email="resumed.refund@example.com",
        payment_ref="pay_resumed_refund_1",
    )
    db_session.add(Return(order_id=order.id, status=ReturnStatus.COMPLETED))
    db_session.flush()

    req_text = _RESUMED_PREFIX.format(oid=order.id) + "I would like a refund please."
    llm = _FakeResolutionLLM(AssertionError("LLM must not be called"))
    agent = ResolutionAgent(
        llm,
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )
    res = await agent.run(
        ResolutionAgentRequest(
            customer_request=req_text,
            investigation_result=_make_investigation_result(customer.id, order.id, request_text=req_text),
            policy_result=_make_mixed_return_refund_policy_result(),
            order_id=order.id,
        ),
        context=_ctx(customer.id),
    )
    assert llm.calls == 0
    assert res.proposal is not None
    assert res.proposal.resolution_type == ResolutionType.RETURN_REJECTION
    assert res.proposal.executed is False
    assert res.audit_metadata["fast_path"] == "deterministic_return_status_rejection"


def test_resumed_answer_that_is_still_ambiguous_does_not_take_rejection_fast_path(
    db_session: Session,
) -> None:
    repos = create_repository_bundle(db_session)
    customer, order, _item, _payment = _seed_order(
        db_session,
        delivered_days_ago=9,
        email="resumed.ambiguous@example.com",
        payment_ref="pay_resumed_ambiguous_1",
    )
    db_session.add(Return(order_id=order.id, status=ReturnStatus.COMPLETED))
    db_session.flush()

    req_text = _RESUMED_PREFIX.format(oid=order.id) + "Maybe a replacement instead."
    agent = ResolutionAgent(
        _FakeResolutionLLM(AssertionError("not reached")),
        eligibility_service=ReturnEligibilityService(repos),
        refund_service=RefundCalculationService(repos),
    )
    request = ResolutionAgentRequest(
        customer_request=req_text,
        investigation_result=_make_investigation_result(customer.id, order.id, request_text=req_text),
        policy_result=_make_mixed_return_refund_policy_result(),
        order_id=order.id,
    )
    assert (
        agent._try_deterministic_zero_balance_rejection_fast_path(
            request=request,
            customer_id=customer.id,
            order_id=order.id,
            permitted={ResolutionType.RETURN_REJECTION, ResolutionType.REFUND},
            evidence_refs=[],
        )
        is None
    )


def test_latest_customer_intent_text_uses_only_the_follow_up_answer() -> None:
    from app.agents.resolution_constants import latest_customer_intent_text

    assert latest_customer_intent_text("Refund order #5.") == "Refund order #5."
    resumed = "Not sure: refund or replacement?\n\nCustomer follow-up information:\nRefund please."
    assert latest_customer_intent_text(resumed) == "Refund please."
    # Empty follow-up falls back to the full request.
    assert latest_customer_intent_text("Original\n\nCustomer follow-up information:\n  ") == (
        "Original\n\nCustomer follow-up information:\n  "
    )

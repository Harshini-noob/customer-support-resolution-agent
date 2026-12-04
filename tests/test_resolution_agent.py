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
):
    c = Customer(name="Res User", email="res.user@example.com")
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
        provider_reference="pay_res_1",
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

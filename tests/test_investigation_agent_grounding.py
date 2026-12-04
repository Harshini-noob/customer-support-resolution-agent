from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.orm import Session

from app.agents import (
    AgentErrorCode,
    AgentStatus,
    InvestigationAgent,
    InvestigationAgentConfig,
    InvestigationAgentRequest,
)
from app.db.models import Customer, Order, OrderItem, OrderStatus, Payment, PaymentStatus
from app.db.session import SessionLocal, engine
from app.llm import (
    LLMProviderUnavailableError,
    LLMRequest,
    LLMResponse,
    LLMToolCall,
    LLMTokenUsage,
)
from app.services import create_repository_bundle
from app.tools import (
    ToolRegistry,
    ToolResult,
    ToolStatus,
    TrustedCustomerContext,
    create_investigation_tool_registry,
    create_trusted_customer_context,
)


class _ScriptedLLM:
    provider_name = "scripted"
    model_name = "scripted-model"

    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        self._responses = list(responses)
        self.requests: list[LLMRequest] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _SpyRegistry:
    """Wraps a real ToolRegistry to assert unsupported order IDs never reach it."""

    def __init__(self, inner: ToolRegistry) -> None:
        self._inner = inner
        self.invoked_calls: list[tuple[str, dict]] = []

    def list_tools(self):
        return self._inner.list_tools()

    def has_tool(self, name: str) -> bool:
        return self._inner.has_tool(name)

    def invoke(self, name: str, arguments: dict, *, context: TrustedCustomerContext) -> ToolResult:
        self.invoked_calls.append((name, dict(arguments)))
        return self._inner.invoke(name, arguments, context=context)


@pytest.fixture()
def db_session():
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


def _seed_two_customers(session: Session) -> tuple[Customer, Order, Order, Customer, Order]:
    now = datetime.now(UTC)
    c1 = Customer(name="Grounding User", email="grounding1@example.com")
    c2 = Customer(name="Other User", email="grounding2@example.com")
    o1 = Order(
        customer=c1,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=35000,
        delivered_at=now - timedelta(days=10),
    )
    o2 = Order(
        customer=c1,
        status=OrderStatus.PAID,
        currency="INR",
        total_amount_minor=20000,
    )
    c2_o1 = Order(
        customer=c2,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=50000,
        delivered_at=now - timedelta(days=2),
    )
    session.add_all(
        [
            c1,
            c2,
            o1,
            o2,
            c2_o1,
            OrderItem(
                order=o1,
                product_id="SKU-1",
                product_name="Headphones",
                quantity=1,
                unit_price_minor=35000,
            ),
            Payment(
                order=o1,
                provider_reference="pay_g1",
                status=PaymentStatus.CAPTURED,
                amount_minor=35000,
                currency="INR",
            ),
        ]
    )
    session.flush()
    return c1, o1, o2, c2, c2_o1


@pytest.mark.anyio
async def test_explicit_order_id_in_request_is_grounded(db_session: Session) -> None:
    c1, o1, _o2, _c2, _c2_o1 = _seed_two_customers(db_session)
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))
    llm = _ScriptedLLM(
        [
            LLMResponse(
                model="m",
                provider="p",
                tool_calls=[LLMToolCall(name="get_order_details", arguments={"order_id": o1.id})],
            ),
            LLMResponse(model="m", provider="p", content=f"Order #{o1.id} is delivered."),
        ]
    )
    res = await InvestigationAgent(llm, registry).run(
        InvestigationAgentRequest(customer_request=f"Please check order #{o1.id}."),
        context=_ctx(c1.id),
    )
    assert res.status == AgentStatus.COMPLETED
    assert res.needs_escalation is False
    assert any(f"Order #{o1.id}:" in f for f in res.verified_facts)


@pytest.mark.anyio
async def test_eval_001_invented_order_id_12345_never_reaches_repository_and_recovers(
    db_session: Session,
) -> None:
    now = datetime.now(UTC)
    c1 = Customer(name="Eval One", email="eval1_rec@example.com")
    o1 = Order(
        customer=c1,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=35000,
        delivered_at=now - timedelta(days=10),
    )
    db_session.add_all([c1, o1])
    db_session.flush()

    spy_registry = _SpyRegistry(
        create_investigation_tool_registry(create_repository_bundle(db_session))
    )
    llm = _ScriptedLLM(
        [
            # Reproduces exact live failure: model hallucinates order_id=12345 when request has none
            LLMResponse(
                model="qwen2.5:3b",
                provider="ollama",
                tool_calls=[
                    LLMToolCall(name="investigate_customer", arguments={"order_id": 12345})
                ],
            ),
            # After recovery discovers o1.id, model inspects o1.id
            LLMResponse(
                model="qwen2.5:3b",
                provider="ollama",
                tool_calls=[
                    LLMToolCall(name="get_order_details", arguments={"order_id": o1.id})
                ],
            ),
            LLMResponse(
                model="qwen2.5:3b",
                provider="ollama",
                content=f"Your order #{o1.id} was delivered and has no existing return.",
            ),
        ]
    )
    res = await InvestigationAgent(llm, spy_registry).run(
        InvestigationAgentRequest(
            customer_request="I ordered headphones 10 days ago and want to return them for a refund."
        ),
        context=_ctx(c1.id),
    )
    assert res.status == AgentStatus.COMPLETED
    # Unsupported order_id=12345 must NEVER reach ToolRegistry / repository
    assert all(args.get("order_id") != 12345 for _name, args in spy_registry.invoked_calls)
    assert any(name == "get_customer_orders" for name, _args in spy_registry.invoked_calls)
    assert any(
        name == "get_order_details" and args.get("order_id") == o1.id
        for name, args in spy_registry.invoked_calls
    )
    assert any(f"Order #{o1.id}:" in f for f in res.verified_facts)


@pytest.mark.anyio
async def test_order_id_from_prior_tool_evidence_is_grounded(db_session: Session) -> None:
    c1, o1, _o2, _c2, _c2_o1 = _seed_two_customers(db_session)
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))
    llm = _ScriptedLLM(
        [
            LLMResponse(
                model="m",
                provider="p",
                tool_calls=[LLMToolCall(name="get_customer_orders", arguments={})],
            ),
            LLMResponse(
                model="m",
                provider="p",
                tool_calls=[LLMToolCall(name="get_order_details", arguments={"order_id": o1.id})],
            ),
            LLMResponse(model="m", provider="p", content=f"Checked order #{o1.id}."),
        ]
    )
    res = await InvestigationAgent(llm, registry).run(
        InvestigationAgentRequest(customer_request="Check my recent headphones order."),
        context=_ctx(c1.id),
    )
    assert res.status == AgentStatus.COMPLETED
    assert len(res.verified_facts) >= 2


@pytest.mark.anyio
async def test_cross_customer_order_id_blocked_by_ownership(db_session: Session) -> None:
    c1, _o1, _o2, _c2, c2_o1 = _seed_two_customers(db_session)
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))
    llm = _ScriptedLLM(
        [
            LLMResponse(
                model="m",
                provider="p",
                tool_calls=[
                    LLMToolCall(name="get_order_details", arguments={"order_id": c2_o1.id})
                ],
            ),
            LLMResponse(
                model="m",
                provider="p",
                content="I could not access that order.",
            ),
        ]
    )
    res = await InvestigationAgent(llm, registry).run(
        InvestigationAgentRequest(customer_request=f"Check order #{c2_o1.id}."),
        context=_ctx(c1.id),
    )
    assert res.status == AgentStatus.FAILED
    assert res.needs_escalation is True
    assert res.verified_facts == []
    assert res.error is not None
    assert res.error.code == AgentErrorCode.TOOL_EXECUTION_FAILURE


@pytest.mark.anyio
async def test_multiple_plausible_orders_and_no_orders_and_clarification(
    db_session: Session,
) -> None:
    c1, o1, o2, _c2, _c2_o1 = _seed_two_customers(db_session)
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))

    # Multiple orders discovered after ungrounded order_id -> recovery lists both orders
    llm_multi = _ScriptedLLM(
        [
            LLMResponse(
                model="m",
                provider="p",
                tool_calls=[LLMToolCall(name="investigate_customer", arguments={"order_id": 12345})],
            ),
            LLMResponse(
                model="m",
                provider="p",
                content=f"I found orders #{o1.id} and #{o2.id}. Which one would you like to return?",
            ),
        ]
    )
    res_multi = await InvestigationAgent(llm_multi, registry).run(
        InvestigationAgentRequest(customer_request="I want to return my item."),
        context=_ctx(c1.id),
    )
    assert res_multi.status == AgentStatus.COMPLETED
    assert any("Retrieved 2 order(s)" in f for f in res_multi.verified_facts)

    # Customer with zero orders
    c_empty = Customer(name="No Orders", email="noorders@example.com")
    db_session.add(c_empty)
    db_session.flush()
    llm_empty = _ScriptedLLM(
        [
            LLMResponse(
                model="m",
                provider="p",
                tool_calls=[LLMToolCall(name="get_customer_orders", arguments={})],
            ),
            LLMResponse(model="m", provider="p", content="You have no orders on your account."),
        ]
    )
    res_empty = await InvestigationAgent(llm_empty, registry).run(
        InvestigationAgentRequest(customer_request="Where is my order?"),
        context=_ctx(c_empty.id),
    )
    assert res_empty.status == AgentStatus.COMPLETED
    assert any("Retrieved 0 order(s)" in f for f in res_empty.verified_facts)


@pytest.mark.anyio
async def test_empty_verified_facts_never_returns_completed(db_session: Session) -> None:
    c1, _o1, _o2, _c2, _c2_o1 = _seed_two_customers(db_session)
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))

    # 1. No tool calls, conversational clarification -> NEEDS_CLARIFICATION
    llm_clarify = _ScriptedLLM(
        [LLMResponse(model="m", provider="p", content="Could you provide your order number?")]
    )
    res_clarify = await InvestigationAgent(llm_clarify, registry).run(
        InvestigationAgentRequest(customer_request="Help with my return"),
        context=_ctx(c1.id),
    )
    assert res_clarify.status == AgentStatus.NEEDS_CLARIFICATION
    assert res_clarify.verified_facts == []

    # 2. Internal tool failure -> FAILED
    class _BrokenRegistry:
        def list_tools(self):
            return registry.list_tools()

        def has_tool(self, name: str) -> bool:
            return registry.has_tool(name)

        def invoke(self, name: str, arguments: dict, *, context: TrustedCustomerContext):
            return ToolResult(
                tool_name=name,
                status=ToolStatus.INTERNAL_ERROR,
                data=None,
            )

    llm_err = _ScriptedLLM(
        [
            LLMResponse(
                model="m",
                provider="p",
                tool_calls=[LLMToolCall(name="get_customer_orders", arguments={})],
            ),
            LLMResponse(model="m", provider="p", content="Sorry, the system is unavailable."),
        ]
    )
    res_err = await InvestigationAgent(llm_err, _BrokenRegistry()).run(
        InvestigationAgentRequest(customer_request="Check my order."),
        context=_ctx(c1.id),
    )
    assert res_err.status == AgentStatus.FAILED
    assert res_err.needs_escalation is True
    assert res_err.verified_facts == []

    # 3. Provider unavailable -> FAILED with PROVIDER_UNAVAILABLE
    llm_down = _ScriptedLLM([LLMProviderUnavailableError("Ollama down")])
    res_down = await InvestigationAgent(llm_down, registry).run(
        InvestigationAgentRequest(customer_request="Check my order."),
        context=_ctx(c1.id),
    )
    assert res_down.status == AgentStatus.FAILED
    assert res_down.error is not None
    assert res_down.error.code == AgentErrorCode.PROVIDER_UNAVAILABLE


@pytest.mark.anyio
async def test_partial_facts_with_tool_error_and_repeated_invalid_args(
    db_session: Session,
) -> None:
    c1, o1, _o2, _c2, _c2_o1 = _seed_two_customers(db_session)
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))

    # Partial facts + NOT_FOUND on second order -> PARTIAL
    llm_partial = _ScriptedLLM(
        [
            LLMResponse(
                model="m",
                provider="p",
                tool_calls=[
                    LLMToolCall(name="get_order_details", arguments={"order_id": o1.id}),
                    LLMToolCall(name="get_order_details", arguments={"order_id": 999999}),
                ],
            ),
            LLMResponse(
                model="m",
                provider="p",
                content=f"Found order #{o1.id}, but order #999999 was not found.",
            ),
        ]
    )
    res_partial = await InvestigationAgent(llm_partial, registry).run(
        InvestigationAgentRequest(
            customer_request=f"Check order #{o1.id} and order #999999."
        ),
        context=_ctx(c1.id),
    )
    assert res_partial.status == AgentStatus.PARTIAL
    assert res_partial.needs_escalation is True
    assert any(f"Order #{o1.id}:" in f for f in res_partial.verified_facts)
    assert res_partial.error is not None
    assert res_partial.error.code == AgentErrorCode.TOOL_EXECUTION_FAILURE

    # Repeated invalid/ungrounded order IDs -> stops at max_invalid_tool_calls=2 with FAILED
    llm_repeat_invalid = _ScriptedLLM(
        [
            LLMResponse(
                model="m",
                provider="p",
                tool_calls=[LLMToolCall(name="get_order_details", arguments={"order_id": 12345})],
            ),
            LLMResponse(
                model="m",
                provider="p",
                tool_calls=[LLMToolCall(name="get_order_details", arguments={"order_id": 67890})],
            ),
        ]
    )
    res_repeat = await InvestigationAgent(
        llm_repeat_invalid,
        registry,
        config=InvestigationAgentConfig(max_invalid_tool_calls=2),
    ).run(
        InvestigationAgentRequest(customer_request="I want a refund for my headphones."),
        context=_ctx(c1.id),
    )
    assert res_repeat.status == AgentStatus.FAILED
    assert res_repeat.needs_escalation is True
    assert res_repeat.error is not None
    assert res_repeat.error.code == AgentErrorCode.TOOL_VALIDATION_FAILURE

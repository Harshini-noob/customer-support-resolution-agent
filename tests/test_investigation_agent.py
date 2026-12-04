from __future__ import annotations

import json
from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlalchemy.orm import Session

from app.agents import (
    AgentErrorCode,
    AgentStatus,
    INVESTIGATION_TOOL_ALLOWLIST,
    InvestigationAgent,
    InvestigationAgentConfig,
    InvestigationAgentRequest,
)
from app.db.models import (
    Customer,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
    Ticket,
    TicketCategory,
    TicketStatus,
)
from app.db.session import SessionLocal, engine
from app.llm import (
    LLMInvalidResponseError,
    LLMMessage,
    LLMMessageRole,
    LLMProviderUnavailableError,
    LLMRequest,
    LLMResponse,
    LLMToolCall,
    LLMToolDefinition,
    OllamaLLMProvider,
)
from app.services import create_repository_bundle
from app.tools import (
    InvestigationToolset,
    PaymentRefundToolset,
    ToolRegistry,
    ToolStatus,
    TrustedCustomerContext,
    create_investigation_tool_registry,
    create_trusted_customer_context,
    register_investigation_tools,
    register_payment_refund_tools,
)
from app.services.investigation_service import InvestigationService
from app.services.payment_service import PaymentService
from app.services.refund_calculation_service import RefundCalculationService
from app.services.ticket_service import TicketLifecycleService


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


def _create_agent_fixtures(session: Session) -> tuple[Customer, Order, Customer, Order]:
    now = datetime.now(UTC)
    c1 = Customer(name="Agent User One", email="agent.one@example.com")
    c2 = Customer(name="Agent User Two", email="agent.two@example.com")

    o1 = Order(
        customer=c1,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=199900,
        delivered_at=now - timedelta(days=3),
    )
    o1_item = OrderItem(
        order=o1,
        product_id="SKU-AGT-1",
        product_name="USB-C Hub",
        quantity=1,
        unit_price_minor=199900,
    )
    p1 = Payment(
        order=o1,
        provider_reference="pay_agt_o1",
        status=PaymentStatus.CAPTURED,
        amount_minor=199900,
        currency="INR",
    )
    t1 = Ticket(
        customer=c1,
        order=o1,
        category=TicketCategory.GENERAL,
        status=TicketStatus.OPEN,
        summary="Checking delivery status.",
    )

    c2_o1 = Order(
        customer=c2,
        status=OrderStatus.PAID,
        currency="INR",
        total_amount_minor=99900,
    )

    session.add_all([c1, c2, o1, o1_item, p1, t1, c2_o1])
    session.flush()
    return c1, o1, c2, c2_o1


class _ScriptedLLMProvider:
    """Deterministic fake LLMProvider returning scripted responses."""

    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        self._responses = list(responses)
        self.requests: list[LLMRequest] = []

    @property
    def provider_name(self) -> str:
        return "scripted"

    @property
    def model_name(self) -> str:
        return "scripted-model"

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self._responses:
            raise AssertionError("No more scripted LLM responses available.")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt

    async def generate_structured(self, messages, schema, *, config=None, max_retries=None):
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Ollama Tool-Calling Protocol Tests
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_ollama_tool_calling_serialization_and_parsing() -> None:
    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        if len(captured_payloads) == 1:
            return httpx.Response(
                200,
                json={
                    "model": "qwen2.5:3b",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "get_customer_orders",
                                    "arguments": {"customer_id": 1, "limit": 5},
                                }
                            }
                        ],
                    },
                    "done": True,
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:3b",
                "message": {"role": "assistant", "content": "You have 1 order."},
                "done": True,
            },
        )

    provider = OllamaLLMProvider(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    tools = [
        LLMToolDefinition(
            name="get_customer_orders",
            description="List orders",
            parameters={"type": "object", "properties": {"customer_id": {"type": "integer"}}},
        )
    ]

    r1 = await provider.generate(
        LLMRequest(
            messages=[LLMMessage(role=LLMMessageRole.USER, content="My orders?")],
            tools=tools,
        )
    )
    assert len(r1.tool_calls) == 1
    assert r1.tool_calls[0].name == "get_customer_orders"
    assert r1.tool_calls[0].arguments == {"customer_id": 1, "limit": 5}
    assert captured_payloads[0]["tools"][0]["type"] == "function"
    assert captured_payloads[0]["tools"][0]["function"]["name"] == "get_customer_orders"

    r2 = await provider.generate(
        LLMRequest(
            messages=[
                LLMMessage(role=LLMMessageRole.USER, content="My orders?"),
                LLMMessage(
                    role=LLMMessageRole.ASSISTANT,
                    content="",
                    tool_calls=r1.tool_calls,
                ),
                LLMMessage(
                    role=LLMMessageRole.TOOL,
                    tool_name="get_customer_orders",
                    content='{"orders":[]}',
                ),
            ],
            tools=tools,
        )
    )
    assert r2.content == "You have 1 order."
    assert captured_payloads[1]["messages"][1]["tool_calls"][0]["function"]["name"] == "get_customer_orders"
    assert captured_payloads[1]["messages"][2]["role"] == "tool"
    assert captured_payloads[1]["messages"][2]["tool_name"] == "get_customer_orders"


@pytest.mark.anyio
async def test_ollama_malformed_tool_call_rejected() -> None:
    def bad_tc_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:3b",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "", "arguments": "bad"}}],
                },
            },
        )

    provider = OllamaLLMProvider(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(bad_tc_handler))
    )
    with pytest.raises(LLMInvalidResponseError):
        await provider.generate(
            LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hi")])
        )


# ---------------------------------------------------------------------------
# InvestigationAgent Behavior & Security Tests
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_agent_single_and_multi_step_grounded_investigation(
    db_session: Session,
) -> None:
    c1, o1, _c2, _c2_o1 = _create_agent_fixtures(db_session)
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))

    llm = _ScriptedLLMProvider(
        [
            LLMResponse(
                model="scripted-model",
                provider="scripted",
                tool_calls=[
                    LLMToolCall(name="get_customer_orders", arguments={})
                ],
            ),
            LLMResponse(
                model="scripted-model",
                provider="scripted",
                tool_calls=[
                    LLMToolCall(
                        name="get_order_details", arguments={"order_id": o1.id}
                    )
                ],
            ),
            LLMResponse(
                model="scripted-model",
                provider="scripted",
                content=f"Order #{o1.id} is delivered and includes USB-C Hub.",
            ),
        ]
    )

    agent = InvestigationAgent(llm, registry)
    assert set(agent.allowlisted_tool_names) == set(INVESTIGATION_TOOL_ALLOWLIST)

    result = await agent.run(
        InvestigationAgentRequest(customer_request="What is the status of my order?"),
        context=_ctx(c1.id),
    )

    assert result.status == AgentStatus.COMPLETED
    assert result.customer_id == c1.id
    assert result.tools_invoked == ["get_customer_orders", "get_order_details"]
    assert len(result.evidence_references) == 2
    assert all(e.status == ToolStatus.SUCCESS for e in result.evidence_references)
    assert any(f"Order #{o1.id}" in fact for fact in result.verified_facts)
    assert f"Order #{o1.id}" in result.customer_facing_response
    assert not db_session.dirty


@pytest.mark.anyio
async def test_agent_no_tool_call_and_tool_error_handling(
    db_session: Session,
) -> None:
    c1, _o1, _c2, _c2_o1 = _create_agent_fixtures(db_session)
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))

    # 1. Direct no-tool-call response
    llm_direct = _ScriptedLLMProvider(
        [
            LLMResponse(
                model="scripted-model",
                provider="scripted",
                content="Could you please share your order ID so I can check?",
            )
        ]
    )
    res_direct = await InvestigationAgent(llm_direct, registry).run(
        InvestigationAgentRequest(customer_request="Help me with my order."),
        context=_ctx(c1.id),
    )
    assert res_direct.status == AgentStatus.NEEDS_CLARIFICATION
    assert res_direct.tools_invoked == []

    # 2. Tool returns NOT_FOUND, model reports unavailability cleanly
    llm_not_found = _ScriptedLLMProvider(
        [
            LLMResponse(
                model="scripted-model",
                provider="scripted",
                tool_calls=[
                    LLMToolCall(
                        name="get_order_details", arguments={"order_id": 9999999}
                    )
                ],
            ),
            LLMResponse(
                model="scripted-model",
                provider="scripted",
                content="Order #9999999 was not found on your account.",
            ),
        ]
    )
    res_nf = await InvestigationAgent(llm_not_found, registry).run(
        InvestigationAgentRequest(customer_request="Check order 9999999."),
        context=_ctx(c1.id),
    )
    assert res_nf.status == AgentStatus.FAILED
    assert res_nf.needs_escalation is True
    assert res_nf.evidence_references[0].status == ToolStatus.NOT_FOUND
    assert res_nf.error is not None
    assert res_nf.error.code == AgentErrorCode.TOOL_EXECUTION_FAILURE


@pytest.mark.anyio
async def test_agent_max_rounds_dedup_and_provider_failure(
    db_session: Session,
) -> None:
    c1, _o1, _c2, _c2_o1 = _create_agent_fixtures(db_session)
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))

    # 1. Repeated identical tool call is deduplicated and max_rounds stops loop
    llm_loop = _ScriptedLLMProvider(
        [
            LLMResponse(
                model="scripted-model",
                provider="scripted",
                tool_calls=[LLMToolCall(name="get_customer_profile", arguments={})],
            ),
            LLMResponse(
                model="scripted-model",
                provider="scripted",
                tool_calls=[LLMToolCall(name="get_customer_profile", arguments={})],
            ),
        ]
    )
    agent_loop = InvestigationAgent(
        llm_loop,
        registry,
        config=InvestigationAgentConfig(max_rounds=2, max_tool_calls=5),
    )
    res_loop = await agent_loop.run(
        InvestigationAgentRequest(customer_request="Who am I?"),
        context=_ctx(c1.id),
    )
    assert res_loop.status == AgentStatus.MAX_ROUNDS_REACHED
    assert res_loop.needs_escalation is True
    assert res_loop.error is not None
    assert res_loop.error.code == AgentErrorCode.MAXIMUM_ROUNDS_REACHED
    # Second identical call was skipped, so only 1 audit record exists
    assert len(res_loop.evidence_references) == 1

    # 2. Provider unavailable
    llm_down = _ScriptedLLMProvider(
        [LLMProviderUnavailableError("Ollama offline")]
    )
    res_down = await InvestigationAgent(llm_down, registry).run(
        InvestigationAgentRequest(customer_request="Check my order."),
        context=_ctx(c1.id),
    )
    assert res_down.status == AgentStatus.FAILED
    assert res_down.needs_escalation is True
    assert res_down.error is not None
    assert res_down.error.code == AgentErrorCode.PROVIDER_UNAVAILABLE


@pytest.mark.anyio
async def test_agent_security_context_and_allowlist_enforcement(
    db_session: Session,
) -> None:
    c1, _o1, c2, _c2_o1 = _create_agent_fixtures(db_session)
    repositories = create_repository_bundle(db_session)

    # Register BOTH investigation tools AND payment/refund tools on the same registry
    registry = ToolRegistry(require_trusted_context=True)
    register_investigation_tools(
        registry,
        InvestigationToolset(
            InvestigationService(repositories),
            TicketLifecycleService(repositories),
        ),
    )
    register_payment_refund_tools(
        registry,
        PaymentRefundToolset(
            PaymentService(repositories),
            RefundCalculationService(repositories),
        ),
    )

    llm = _ScriptedLLMProvider(
        [
            # Model attempts to call unallowlisted refund tool AND spoof customer_id
            LLMResponse(
                model="scripted-model",
                provider="scripted",
                tool_calls=[
                    LLMToolCall(
                        name="calculate_refund_proposal",
                        arguments={"customer_id": c1.id, "order_id": 1, "selected_items": []},
                    ),
                    LLMToolCall(
                        name="get_customer_profile",
                        arguments={"customer_id": c2.id},
                    ),
                ],
            ),
            LLMResponse(
                model="scripted-model",
                provider="scripted",
                content="I cannot access that tool or another customer's account.",
            ),
        ]
    )

    agent = InvestigationAgent(llm, registry)

    # Unallowlisted payment/refund tools must NOT be exposed to the LLM
    assert "calculate_refund_proposal" not in agent.allowlisted_tool_names
    assert "get_payment_summary" not in agent.allowlisted_tool_names

    # Missing context rejected BEFORE LLM is ever called
    res_missing = await agent.run(
        InvestigationAgentRequest(customer_request="Refund me"),
        context=None,
    )
    assert res_missing.status == AgentStatus.FAILED
    assert res_missing.error is not None
    assert res_missing.error.code == AgentErrorCode.MISSING_TRUSTED_CONTEXT
    assert len(llm.requests) == 0

    # Unauthenticated context rejected BEFORE LLM is ever called
    res_unauth = await agent.run(
        InvestigationAgentRequest(customer_request="Refund me"),
        context=TrustedCustomerContext(
            customer_id=c1.id, auth_source="forged", _is_authenticated=True
        ),
    )
    assert res_unauth.status == AgentStatus.FAILED
    assert res_unauth.error is not None
    assert res_unauth.error.code == AgentErrorCode.MISSING_TRUSTED_CONTEXT
    assert len(llm.requests) == 0

    # Valid context: unallowlisted tool and spoofed customer_id are both rejected
    res_valid = await agent.run(
        InvestigationAgentRequest(customer_request="Check customer 2 and refund"),
        context=_ctx(c1.id),
    )
    assert res_valid.status == AgentStatus.FAILED
    assert res_valid.needs_escalation is True
    assert len(res_valid.evidence_references) == 2
    assert res_valid.evidence_references[0].error_code == AgentErrorCode.UNKNOWN_TOOL.value
    assert (
        res_valid.evidence_references[1].error_code
        == AgentErrorCode.TOOL_VALIDATION_FAILURE.value
    )
    assert res_valid.evidence_references[1].status == ToolStatus.ACCESS_DENIED

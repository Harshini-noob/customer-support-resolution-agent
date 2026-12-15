from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from sqlalchemy.orm import Session

from app.agents.investigation_agent import InvestigationAgent
from app.agents.schemas import (
    AgentErrorCode,
    AgentStatus,
    InvestigationAgentConfig,
    InvestigationAgentRequest,
)
from app.db.models import Customer, Order, OrderItem, OrderStatus, Payment, PaymentStatus
from app.llm.base import LLMProvider
from app.llm.schemas import (
    LLMMessage,
    LLMMessageRole,
    LLMRequest,
    LLMResponse,
    LLMTokenUsage,
    LLMToolCall,
)
from app.observability.tracing import configure_tracing, reset_tracing_for_tests
from app.services.dependencies import create_repository_bundle
from app.tools import (
    ToolDefinition,
    ToolRegistry,
    create_investigation_tool_registry,
    create_trusted_customer_context,
)
from app.tools.schemas import ToolResult, ToolStatus


class _ScriptedLLM(LLMProvider):
    """Deterministic test LLM that records every request."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.requests: list[LLMRequest] = []

    async def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self._responses:
            raise AssertionError("Unexpected LLM call in _ScriptedLLM")
        return self._responses.pop(0)

    async def generate_structured(self, request: LLMRequest, response_model: Any) -> Any:
        raise NotImplementedError


def _seed_customer_with_order(db_session: Session, *, email_prefix: str) -> tuple[Customer, Order]:
    cust = Customer(name=f"Cust {email_prefix}", email=f"{email_prefix}@example.com")
    db_session.add(cust)
    db_session.flush()
    order = Order(
        customer_id=cust.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=150000,
        delivered_at=datetime.now(UTC) - timedelta(days=4),
    )
    db_session.add(order)
    db_session.flush()
    db_session.add(
        OrderItem(
            order_id=order.id,
            product_id="SKU-FP-1",
            product_name="USB-C Dock",
            quantity=1,
            unit_price_minor=150000,
        )
    )
    db_session.add(
        Payment(
            order_id=order.id,
            provider_reference=f"pay_fp_{order.id}",
            status=PaymentStatus.CAPTURED,
            amount_minor=150000,
            currency="INR",
        )
    )
    db_session.flush()
    return cust, order


@pytest.mark.anyio
async def test_fast_path_positive_explicit_order_zero_llm_calls(
    isolated_db_session: Session,
) -> None:
    db_session = isolated_db_session
    cust, order = _seed_customer_with_order(db_session, email_prefix="fp_pos")
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))
    llm = _ScriptedLLM([])  # Any LLM call raises AssertionError

    exporter = InMemorySpanExporter()
    configure_tracing(enabled=True, exporter=exporter)
    try:
        agent = InvestigationAgent(llm, registry)
        res = await agent.run(
            InvestigationAgentRequest(
                customer_request=f"What is the delivery status of my order #{order.id}?",
                order_id=order.id,
            ),
            context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
        )
    finally:
        spans = exporter.get_finished_spans()
        reset_tracing_for_tests()

    assert res.status == AgentStatus.COMPLETED
    assert res.needs_escalation is False
    assert res.error is None
    assert res.customer_id == cust.id
    assert res.tools_invoked == ["investigate_customer"]
    assert len(res.evidence_references) == 1
    assert res.evidence_references[0].status == ToolStatus.SUCCESS
    assert any(f"Target Order #{order.id}" in fact for fact in res.verified_facts)
    assert res.customer_facing_response.strip()
    assert len(llm.requests) == 0

    fp_spans = [s for s in spans if s.name == "investigation.fast_path"]
    assert len(fp_spans) == 1
    attrs = dict(fp_spans[0].attributes or {})
    assert attrs["investigation.fast_path.eligible"] is True
    assert attrs["investigation.fast_path.used"] is True
    assert attrs["investigation.fast_path.reason"] == "eligible"
    assert attrs["investigation.llm_calls"] == 0


@pytest.mark.anyio
async def test_fast_path_missing_trusted_context_fails_closed(
    isolated_db_session: Session,
) -> None:
    db_session = isolated_db_session
    _cust, order = _seed_customer_with_order(db_session, email_prefix="fp_no_ctx")
    registry = create_investigation_tool_registry(create_repository_bundle(db_session))
    llm = _ScriptedLLM([])
    agent = InvestigationAgent(llm, registry)

    res = await agent.run(
        InvestigationAgentRequest(customer_request="Order status?", order_id=order.id),
        context=None,
    )
    assert res.status == AgentStatus.FAILED
    assert res.needs_escalation is True
    assert res.error is not None
    assert res.error.code == AgentErrorCode.MISSING_TRUSTED_CONTEXT
    assert res.tools_invoked == []
    assert len(llm.requests) == 0


@pytest.mark.anyio
async def test_fast_path_cross_customer_ownership_blocked_without_duplicate_tool_call(
    isolated_db_session: Session,
) -> None:
    db_session = isolated_db_session
    cust1, _o1 = _seed_customer_with_order(db_session, email_prefix="fp_own1")
    _cust2, o2 = _seed_customer_with_order(db_session, email_prefix="fp_own2")

    call_count = 0
    base_registry = create_investigation_tool_registry(create_repository_bundle(db_session))
    counting_registry = ToolRegistry()
    for meta in base_registry.list_tools():
        name = meta.name
        defn = base_registry.get_tool(name)
        if name == "investigate_customer":
            orig_handler = defn.handler

            def _wrapped(payload: Any, _orig=orig_handler) -> ToolResult[Any]:
                nonlocal call_count
                call_count += 1
                return _orig(payload)

            counting_registry.register(replace(defn, handler=_wrapped))
        else:
            counting_registry.register(defn)

    llm = _ScriptedLLM(
        [
            # Even if LLM attempts the same tool call again, seen_calls deduplicates it
            LLMResponse(
                content="",
                tool_calls=[
                    LLMToolCall(
                        id="dup_1",
                        name="investigate_customer",
                        arguments={"customer_id": cust1.id, "order_id": o2.id},
                    )
                ],
                model="m",
                provider="p",
                usage=LLMTokenUsage(),
            ),
            LLMResponse(
                content="I could not access that order.",
                tool_calls=[],
                model="m",
                provider="p",
                usage=LLMTokenUsage(),
            ),
        ]
    )

    agent = InvestigationAgent(llm, counting_registry)
    res = await agent.run(
        InvestigationAgentRequest(customer_request=f"Check order #{o2.id}", order_id=o2.id),
        context=create_trusted_customer_context(cust1.id, auth_source="test", authenticated=True),
    )

    assert res.status != AgentStatus.COMPLETED
    assert res.needs_escalation is True
    assert call_count == 1  # Executed once in fast-path attempt, NOT duplicated in fallback
    assert not any(f"Order #{o2.id}" in f for f in res.verified_facts)
    assert any(
        ref.status in (ToolStatus.NOT_FOUND, ToolStatus.ACCESS_DENIED)
        for ref in res.evidence_references
    )


@pytest.mark.anyio
async def test_fast_path_bypassed_for_missing_order_id_ambiguous_orders_and_history(
    isolated_db_session: Session,
) -> None:
    db_session = isolated_db_session
    cust, o1 = _seed_customer_with_order(db_session, email_prefix="fp_bypass")
    o2 = Order(
        customer_id=cust.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=10000,
        delivered_at=datetime.now(UTC) - timedelta(days=2),
    )
    db_session.add(o2)
    db_session.flush()

    registry = create_investigation_tool_registry(create_repository_bundle(db_session))

    # 1. Missing order_id (even if #o1 is in text)
    llm_missing = _ScriptedLLM(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    LLMToolCall(
                        id="t1",
                        name="investigate_customer",
                        arguments={"customer_id": cust.id, "order_id": o1.id},
                    )
                ],
                model="m",
                provider="p",
            ),
            LLMResponse(content=f"Order #{o1.id} is delivered.", tool_calls=[], model="m", provider="p"),
        ]
    )
    res_missing = await InvestigationAgent(llm_missing, registry).run(
        InvestigationAgentRequest(customer_request=f"Check order #{o1.id}"),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )
    assert res_missing.status == AgentStatus.COMPLETED
    assert len(llm_missing.requests) == 2

    # 2. Ambiguous order reference in text alongside explicit order_id
    llm_ambig = _ScriptedLLM(
        [
            LLMResponse(
                content=f"Please clarify whether you mean order #{o1.id} or #{o2.id}.",
                tool_calls=[],
                model="m",
                provider="p",
            ),
        ]
    )
    res_ambig = await InvestigationAgent(llm_ambig, registry).run(
        InvestigationAgentRequest(
            customer_request=f"Check order #{o1.id} or maybe order #{o2.id}.",
            order_id=o1.id,
        ),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )
    assert res_ambig.status == AgentStatus.NEEDS_CLARIFICATION
    assert len(llm_ambig.requests) == 1

    # 3. Non-empty conversation_history
    llm_hist = _ScriptedLLM(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    LLMToolCall(
                        id="t2",
                        name="investigate_customer",
                        arguments={"customer_id": cust.id, "order_id": o1.id},
                    )
                ],
                model="m",
                provider="p",
            ),
            LLMResponse(content=f"Order #{o1.id} is delivered.", tool_calls=[], model="m", provider="p"),
        ]
    )
    res_hist = await InvestigationAgent(llm_hist, registry).run(
        InvestigationAgentRequest(
            customer_request="Please check again.",
            order_id=o1.id,
            conversation_history=[
                LLMMessage(role=LLMMessageRole.USER, content="Hi"),
                LLMMessage(role=LLMMessageRole.ASSISTANT, content="Hello, how can I help?"),
            ],
        ),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )
    assert res_hist.status == AgentStatus.COMPLETED
    assert len(llm_hist.requests) == 2


@pytest.mark.anyio
async def test_fast_path_fallback_on_tool_failure_and_empty_facts(
    isolated_db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_session = isolated_db_session
    cust, order = _seed_customer_with_order(db_session, email_prefix="fp_fail")
    base_registry = create_investigation_tool_registry(create_repository_bundle(db_session))

    # 1. Tool execution failure -> fallback to LLM, no duplicate tool execution
    fail_calls = 0
    fail_registry = ToolRegistry()
    for meta in base_registry.list_tools():
        name = meta.name
        defn = base_registry.get_tool(name)
        if name == "investigate_customer":

            def _failing_handler(_payload: Any) -> ToolResult[Any]:
                nonlocal fail_calls
                fail_calls += 1
                return ToolResult(
                    tool_name="investigate_customer",
                    status=ToolStatus.ERROR,
                    error="Simulated transient repository failure.",
                )

            fail_registry.register(replace(defn, handler=_failing_handler))
        else:
            fail_registry.register(defn)

    llm_fail = _ScriptedLLM(
        [
            LLMResponse(
                content="",
                tool_calls=[
                    LLMToolCall(
                        id="dup_err",
                        name="investigate_customer",
                        arguments={"customer_id": cust.id, "order_id": order.id},
                    )
                ],
                model="m",
                provider="p",
            ),
            LLMResponse(
                content="We could not retrieve your order right now.",
                tool_calls=[],
                model="m",
                provider="p",
            ),
        ]
    )
    res_fail = await InvestigationAgent(llm_fail, fail_registry).run(
        InvestigationAgentRequest(customer_request="Order status?", order_id=order.id),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )
    assert res_fail.status == AgentStatus.FAILED
    assert res_fail.needs_escalation is True
    assert fail_calls == 1
    assert len(llm_fail.requests) == 2

    # 2. Empty verified facts -> fallback to LLM, never returns COMPLETED with 0 facts
    monkeypatch.setattr(
        "app.agents.investigation_agent._extract_verified_facts",
        lambda _tool_name, _result: [],
    )
    llm_empty = _ScriptedLLM(
        [
            LLMResponse(
                content="Could you confirm more details about your order?",
                tool_calls=[],
                model="m",
                provider="p",
            )
        ]
    )
    res_empty = await InvestigationAgent(llm_empty, base_registry).run(
        InvestigationAgentRequest(customer_request="Order status?", order_id=order.id),
        context=create_trusted_customer_context(cust.id, auth_source="test", authenticated=True),
    )
    assert res_empty.status != AgentStatus.COMPLETED
    assert res_empty.status == AgentStatus.NEEDS_CLARIFICATION
    assert len(llm_empty.requests) == 1

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from pydantic import BaseModel, Field, SecretStr

from app.agents.investigation_agent import InvestigationAgent
from app.agents.policy_agent_schemas import (
    PolicyAgentResult,
    PolicyAgentStatus,
    PolicyAssessment,
    PolicyCitation,
    PolicyEligibilityInterpretation,
)
from app.agents.resolution_agent import ResolutionAgent
from app.agents.resolution_agent_schemas import (
    ResolutionAgentRequest,
    ResolutionStatus,
)
from app.agents.schemas import AgentStatus, InvestigationAgentRequest, InvestigationAgentResult
from app.core.config import settings
from app.db.models.enums import PolicyCategory, ResolutionType
from app.llm import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitState,
    FallbackLLMProvider,
    GroqLLMProvider,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMMessage,
    LLMMessageRole,
    LLMProvider,
    LLMProviderUnavailableError,
    LLMRequest,
    LLMStructuredOutputError,
    OllamaLLMProvider,
    create_llm_provider,
    reset_circuit_breakers,
)
from app.schemas.refund import (
    PaymentAllocationItem,
    RefundItemDetail,
    RefundItemRequest,
    RefundProposal,
    RefundProposalStatus,
)
from app.schemas.return_eligibility import ReturnEligibilityReasonCode, ReturnEligibilityResult
from app.tools.context import create_trusted_customer_context
from app.tools.registry import ToolDefinition, ToolRegistry
from app.tools.schemas import ToolResult, ToolStatus


class _SmokeDecision(BaseModel):
    decision: str = Field(min_length=1)
    requires_human_approval: bool


@pytest.fixture(autouse=True)
def _clean_breakers():
    reset_circuit_breakers()
    yield
    reset_circuit_breakers()


def _groq(handler, *, rate_limit_max_retries: int = 0) -> GroqLLMProvider:
    async def _no_sleep(_d: float) -> None:
        return None

    return GroqLLMProvider(
        api_key="gsk_test_key_000000000000000",
        base_url="https://api.groq.com/openai/v1",
        model_name="openai/gpt-oss-20b",
        timeout_seconds=10.0,
        rate_limit_max_retries=rate_limit_max_retries,
        sleep_fn=_no_sleep,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _ollama(handler) -> OllamaLLMProvider:
    return OllamaLLMProvider(
        base_url="http://localhost:11434",
        model_name="qwen2.5:3b",
        timeout_seconds=10.0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


def _groq_ok(content: str = "Groq OK") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "openai/gpt-oss-20b",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )


def _ollama_ok(content: str = "Ollama OK") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "qwen2.5:3b",
            "message": {"role": "assistant", "content": content},
            "done_reason": "stop",
            "prompt_eval_count": 10,
            "eval_count": 5,
        },
    )


@pytest.mark.anyio
async def test_1_to_4_primary_success_and_transient_fallbacks() -> None:
    req = LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hello")])

    # 1. Groq success -> Ollama is NOT called
    ollama_calls = 0

    def ollama_spy(_r: httpx.Request) -> httpx.Response:
        nonlocal ollama_calls
        ollama_calls += 1
        return _ollama_ok()

    fb = FallbackLLMProvider(primary=_groq(lambda _r: _groq_ok()), fallback=_ollama(ollama_spy))
    assert isinstance(fb, LLMProvider)
    res = await fb.generate(req)
    assert res.provider == "groq"
    assert res.content == "Groq OK"
    assert ollama_calls == 0

    # 2. Groq 429 after bounded retries -> Ollama fallback succeeds
    groq_429_calls = 0

    def groq_429(_r: httpx.Request) -> httpx.Response:
        nonlocal groq_429_calls
        groq_429_calls += 1
        return httpx.Response(429, json={"error": {"message": "Rate limit"}})

    fb_429 = FallbackLLMProvider(
        primary=_groq(groq_429, rate_limit_max_retries=2),
        fallback=_ollama(lambda _r: _ollama_ok("Ollama after 429")),
    )
    res_429 = await fb_429.generate(req)
    assert groq_429_calls == 3  # 1 initial + 2 retries
    assert res_429.provider == "ollama"
    assert res_429.content == "Ollama after 429"

    # 3. Groq timeout -> Ollama fallback succeeds
    def groq_timeout(_r: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out")

    res_to = await FallbackLLMProvider(
        primary=_groq(groq_timeout),
        fallback=_ollama(lambda _r: _ollama_ok("Ollama after timeout")),
    ).generate(req)
    assert res_to.provider == "ollama"
    assert res_to.content == "Ollama after timeout"

    # 4. Groq 5xx -> Ollama fallback succeeds
    res_5xx = await FallbackLLMProvider(
        primary=_groq(lambda _r: httpx.Response(503, text="Unavailable")),
        fallback=_ollama(lambda _r: _ollama_ok("Ollama after 503")),
    ).generate(req)
    assert res_5xx.provider == "ollama"
    assert res_5xx.content == "Ollama after 503"


@pytest.mark.anyio
async def test_5_to_8_non_fallback_errors_structured_and_both_unavailable() -> None:
    req = LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hello")])
    ollama_calls = 0

    def ollama_spy(_r: httpx.Request) -> httpx.Response:
        nonlocal ollama_calls
        ollama_calls += 1
        return _ollama_ok(json.dumps({"decision": "pending", "requires_human_approval": True}))

    breaker = CircuitBreaker(config=CircuitBreakerConfig(failure_threshold=2, cooldown_seconds=30.0))

    # 5. Auth failure (401) -> NO fallback, breaker remains CLOSED
    fb_auth = FallbackLLMProvider(
        primary=_groq(lambda _r: httpx.Response(401, json={"error": {"message": "Bad key"}})),
        fallback=_ollama(ollama_spy),
        circuit_breaker=breaker,
    )
    with pytest.raises(LLMAuthenticationError):
        await fb_auth.generate(req)
    assert ollama_calls == 0
    assert breaker.state == CircuitState.CLOSED

    # 6. Structured-output fallback preserves Pydantic validation
    fb_struct = FallbackLLMProvider(
        primary=_groq(lambda _r: httpx.Response(503, text="Down")),
        fallback=_ollama(ollama_spy),
    )
    struct_res = await fb_struct.generate_structured(
        [LLMMessage(role=LLMMessageRole.USER, content="Check")],
        _SmokeDecision,
    )
    assert struct_res.provider == "ollama"
    assert struct_res.parsed.decision == "pending"
    assert struct_res.parsed.requires_human_approval is True
    assert ollama_calls == 1

    # 7. Invalid structured output (LLMStructuredOutputError) -> NO fallback, breaker stays CLOSED
    fb_bad_struct = FallbackLLMProvider(
        primary=_groq(lambda _r: _groq_ok("{bad json")),
        fallback=_ollama(ollama_spy),
        circuit_breaker=breaker,
    )
    with pytest.raises(LLMStructuredOutputError):
        await fb_bad_struct.generate_structured(
            [LLMMessage(role=LLMMessageRole.USER, content="Check")],
            _SmokeDecision,
            max_retries=0,
        )
    assert ollama_calls == 1
    assert breaker.state == CircuitState.CLOSED

    # 8. Both providers unavailable -> clean LLMProviderUnavailableError
    fb_both_down = FallbackLLMProvider(
        primary=_groq(lambda _r: httpx.Response(503, text="Groq down")),
        fallback=_ollama(lambda _r: httpx.Response(502, text="Ollama down")),
    )
    with pytest.raises(LLMProviderUnavailableError, match="both unavailable"):
        await fb_both_down.generate(req)


@pytest.mark.anyio
async def test_9_to_13_circuit_breaker_lifecycle_and_concurrency() -> None:
    req = LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hi")])
    now_t = [100.0]
    breaker = CircuitBreaker(
        name="test-breaker",
        config=CircuitBreakerConfig(failure_threshold=2, cooldown_seconds=30.0, half_open_max_probes=1),
        clock_fn=lambda: now_t[0],
    )

    groq_calls = 0
    groq_should_fail = True

    def groq_handler(_r: httpx.Request) -> httpx.Response:
        nonlocal groq_calls
        groq_calls += 1
        if groq_should_fail:
            return httpx.Response(503, text="Down")
        return _groq_ok("Groq recovered")

    fb = FallbackLLMProvider(
        primary=_groq(groq_handler),
        fallback=_ollama(lambda _r: _ollama_ok("Ollama fallback")),
        circuit_breaker=breaker,
    )

    # 9. Breaker opens after failure_threshold (2) eligible failures
    assert (await fb.generate(req)).provider == "ollama"
    assert breaker.state == CircuitState.CLOSED
    assert (await fb.generate(req)).provider == "ollama"
    assert breaker.state == CircuitState.OPEN
    assert groq_calls == 2

    # 10. Open breaker routes directly to Ollama without calling Groq
    assert (await fb.generate(req)).provider == "ollama"
    assert groq_calls == 2
    assert breaker.snapshot()["short_circuited_count"] == 1

    # 11 & 12. Cooldown elapses -> HALF_OPEN; failed probe reopens breaker
    now_t[0] += 31.0
    assert breaker.state == CircuitState.HALF_OPEN
    assert (await fb.generate(req)).provider == "ollama"  # failed probe
    assert groq_calls == 3
    assert breaker.state == CircuitState.OPEN

    # 11. Cooldown elapses again -> HALF_OPEN; successful probe closes breaker
    now_t[0] += 31.0
    groq_should_fail = False
    res_rec = await fb.generate(req)
    assert res_rec.provider == "groq"
    assert res_rec.content == "Groq recovered"
    assert breaker.state == CircuitState.CLOSED

    # 13. Concurrent requests do not exceed half_open_max_probes=1
    groq_should_fail = True
    breaker_conc = CircuitBreaker(
        name="conc-breaker",
        config=CircuitBreakerConfig(failure_threshold=1, cooldown_seconds=10.0, half_open_max_probes=1),
        clock_fn=lambda: now_t[0],
    )
    breaker_conc.record_eligible_failure()
    assert breaker_conc.state == CircuitState.OPEN
    now_t[0] += 11.0  # HALF_OPEN

    probe_started = asyncio.Event()
    release_probe = asyncio.Event()
    primary_conc_calls = 0

    class _SlowHalfOpenPrimary:
        provider_name = "groq"
        model_name = "openai/gpt-oss-20b"

        async def generate(self, request: LLMRequest):
            nonlocal primary_conc_calls
            primary_conc_calls += 1
            probe_started.set()
            await release_probe.wait()
            return await _groq(lambda _r: _groq_ok("Probe OK")).generate(request)

        async def generate_structured(self, messages, schema, *, config=None, max_retries=None):
            raise NotImplementedError

    fb_conc = FallbackLLMProvider(
        primary=_SlowHalfOpenPrimary(),
        fallback=_ollama(lambda _r: _ollama_ok("Concurrent fallback")),
        circuit_breaker=breaker_conc,
    )
    t1 = asyncio.create_task(fb_conc.generate(req))
    await probe_started.wait()
    # Second concurrent request while probe is in-flight must go straight to Ollama
    r2 = await fb_conc.generate(req)
    assert r2.provider == "ollama"
    assert primary_conc_calls == 1
    release_probe.set()
    r1 = await t1
    assert r1.provider == "groq"
    assert breaker_conc.state == CircuitState.CLOSED


@pytest.mark.anyio
async def test_14_to_16_fast_paths_no_duplicate_tools_and_factory_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 14. Deterministic fast path on ResolutionAgent executes with 0 LLM calls
    class _NeverCallLLM:
        provider_name = "groq+ollama"
        model_name = "openai/gpt-oss-20b"

        async def generate(self, request: LLMRequest):
            raise AssertionError("LLM should not be called on deterministic fast path")

        async def generate_structured(self, messages, schema, *, config=None, max_retries=None):
            raise AssertionError("LLM should not be called on deterministic fast path")

    class _StubEligibility:
        def evaluate_return_eligibility(self, customer_id: int, order_id: int):
            return ReturnEligibilityResult(
                customer_id=customer_id,
                order_id=order_id,
                eligible=True,
                reason_code=ReturnEligibilityReasonCode.ELIGIBLE,
                explanation="Within 30-day window.",
                delivered_at=datetime.now(UTC) - timedelta(days=3),
                evaluated_at=datetime.now(UTC),
                return_window_days=30,
                days_since_delivery=3,
                has_active_return=False,
            )

    class _StubRefund:
        def propose_refund(self, customer_id: int, order_id: int, selected_items, **kwargs):
            return RefundProposal(
                customer_id=customer_id,
                order_id=order_id,
                selected_items=[
                    RefundItemDetail(
                        order_item_id=7,
                        product_id="SKU-1",
                        product_name="Mouse",
                        requested_quantity=1,
                        purchased_quantity=1,
                        unit_price_minor=50000,
                        subtotal_minor=50000,
                    )
                ],
                item_subtotal_minor=50000,
                proposed_refund_minor=50000,
                currency="INR",
                payment_allocation=[
                    PaymentAllocationItem(
                        payment_id=1,
                        provider_reference="pay_stub_1",
                        allocated_refund_minor=50000,
                        currency="INR",
                    )
                ],
                eligibility_result=_StubEligibility().evaluate_return_eligibility(
                    customer_id, order_id
                ),
                reason="Eligible for deterministic refund.",
                proposal_status=RefundProposalStatus.PROPOSED,
            )

    res_agent = ResolutionAgent(
        _NeverCallLLM(),
        eligibility_service=_StubEligibility(),
        refund_service=_StubRefund(),
    )
    inv_ok = InvestigationAgentResult(
        customer_id=19,
        original_request="Please refund my order #18.",
        status=AgentStatus.COMPLETED,
        investigation_summary="Order #18 delivered.",
        verified_facts=["Target Order #18 delivered 3 days ago."],
        tools_invoked=["investigate_customer"],
        evidence_references=[],
        customer_facing_response="Order #18 checked.",
    )
    pol_ok = PolicyAgentResult(
        status=PolicyAgentStatus.ASSESSED,
        assessments=[
            PolicyAssessment(
                policy_id="POL-REF-001",
                policy_version="v1",
                category=PolicyCategory.REFUND,
                applicable=True,
                eligibility_interpretation=PolicyEligibilityInterpretation.ELIGIBLE,
                explanation="Eligible for refund.",
                relevant_conditions=[],
                supporting_evidence=[],
                citations=[
                    PolicyCitation(
                        chunk_id=2,
                        policy_id="POL-REF-001",
                        policy_title="Refund Policy",
                        policy_version="v1",
                        section="Eligibility",
                        supporting_text="Delivered orders are eligible for refund.",
                    )
                ],
            )
        ],
        supporting_citations=[
            PolicyCitation(
                chunk_id=2,
                policy_id="POL-REF-001",
                policy_title="Refund Policy",
                policy_version="v1",
                section="Eligibility",
                supporting_text="Delivered orders are eligible for refund.",
            )
        ],
    )
    fast_res = await res_agent.run(
        ResolutionAgentRequest(
            customer_request="Please refund my order #18.",
            investigation_result=inv_ok,
            policy_result=pol_ok,
            order_id=18,
            selected_refund_items=[RefundItemRequest(order_item_id=7, quantity=1)],
        ),
        context=create_trusted_customer_context(19, auth_source="test", authenticated=True),
    )
    assert fast_res.status == ResolutionStatus.VALIDATED, fast_res.error
    assert fast_res.audit_metadata.get("llm_skipped") is True

    # 15. No duplicate tool execution when InvestigationAgent round 2 falls back from Groq to Ollama
    tool_exec_count = 0

    class _InvInput(BaseModel):
        customer_id: int = 19

    class _InvOutput(BaseModel):
        customer_id: int
        name: str

    class _CountingRegistry(ToolRegistry):
        def __init__(self) -> None:
            super().__init__()
            self.register(
                ToolDefinition(
                    name="get_customer_profile",
                    description="Inspect customer profile",
                    input_schema=_InvInput,
                    output_schema=_InvOutput,
                    handler=self._run_tool,
                )
            )

        def _run_tool(self, payload: _InvInput) -> ToolResult[_InvOutput]:
            nonlocal tool_exec_count
            tool_exec_count += 1
            return ToolResult(
                tool_name="get_customer_profile",
                status=ToolStatus.SUCCESS,
                data=_InvOutput(customer_id=payload.customer_id, name="Test Customer"),
            )

    groq_round = 0

    def groq_r1_ok_r2_503(_r: httpx.Request) -> httpx.Response:
        nonlocal groq_round
        groq_round += 1
        if groq_round == 1:
            return httpx.Response(
                200,
                json={
                    "model": "openai/gpt-oss-20b",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_customer_profile",
                                            "arguments": '{"customer_id": 19}',
                                        },
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ],
                },
            )
        return httpx.Response(503, text="Groq transient outage on round 2")

    inv_agent = InvestigationAgent(
        FallbackLLMProvider(
            primary=_groq(groq_r1_ok_r2_503),
            fallback=_ollama(lambda _r: _ollama_ok("Order #18 is delivered.")),
        ),
        _CountingRegistry(),
    )
    inv_res = await inv_agent.run(
        InvestigationAgentRequest(customer_request="Check order #18", order_id=18),
        context=create_trusted_customer_context(19, auth_source="test", authenticated=True),
    )
    assert inv_res.status == AgentStatus.COMPLETED
    assert tool_exec_count == 1  # Tool executed ONCE despite round-2 fallback

    # 16. Ollama-only default compatibility & factory FallbackLLMProvider wiring
    # Isolate from ambient developer .env (e.g., LLM_PROVIDER=groq / LLM_FALLBACK_PROVIDER=ollama).
    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "LLM_FALLBACK_PROVIDER", "none")
    monkeypatch.setattr(settings, "LLM_MODEL", "qwen2.5:3b")
    default_p = create_llm_provider()
    assert isinstance(default_p, OllamaLLMProvider)
    assert default_p.model_name == "qwen2.5:3b"

    monkeypatch.setattr(settings, "GROQ_API_KEY", SecretStr("gsk_test_factory_key"))
    fb_factory = create_llm_provider(provider="groq", fallback_provider="ollama")
    assert isinstance(fb_factory, FallbackLLMProvider)
    assert isinstance(fb_factory.primary_provider, GroqLLMProvider)
    assert isinstance(fb_factory.fallback_provider, OllamaLLMProvider)
    with pytest.raises(LLMConfigurationError):
        create_llm_provider(provider="ollama", fallback_provider="ollama")

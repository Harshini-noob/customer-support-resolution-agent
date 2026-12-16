from __future__ import annotations

import json
import logging

import httpx
import pytest
from pydantic import BaseModel, Field, SecretStr

from app.agents.policy_agent_schemas import (
    PolicyAgentResult,
    PolicyAgentStatus,
    PolicyAssessment,
    PolicyCitation,
    PolicyEligibilityInterpretation,
)
from app.agents.resolution_agent import ResolutionAgent
from app.agents.resolution_agent_schemas import (
    ResolutionAgentConfig,
    ResolutionAgentRequest,
    ResolutionStatus,
)
from app.agents.schemas import AgentStatus, InvestigationAgentResult
from app.core.config import settings
from app.db.models.enums import PolicyCategory, ResolutionType
from app.llm import (
    GroqLLMProvider,
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMGenerationConfig,
    LLMInvalidResponseError,
    LLMMessage,
    LLMMessageRole,
    LLMModelNotFoundError,
    LLMProvider,
    LLMProviderUnavailableError,
    LLMRateLimitError,
    LLMRequest,
    LLMStructuredOutputError,
    LLMTimeoutError,
    LLMToolCall,
    LLMToolDefinition,
    OllamaLLMProvider,
    create_llm_provider,
)
from app.policies.embeddings import OllamaEmbeddingProvider, create_embedding_provider
from app.tools.context import create_trusted_customer_context


class _StructuredTriage(BaseModel):
    category: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    needs_human_review: bool


def _make_mock_groq_provider(
    handler,
    *,
    api_key: str = "gsk_test_dummy_key_0000000000",
    model_name: str = "openai/gpt-oss-20b",
    structured_max_retries: int = 2,
    rate_limit_max_retries: int = 0,
    rate_limit_base_delay_seconds: float = 0.5,
    rate_limit_max_delay_seconds: float = 8.0,
    timeout_seconds: float = 15.0,
    sleep_fn=None,
    random_fn=None,
) -> GroqLLMProvider:
    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    return GroqLLMProvider(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
        model_name=model_name,
        timeout_seconds=timeout_seconds,
        connect_timeout_seconds=5.0,
        structured_max_retries=structured_max_retries,
        rate_limit_max_retries=rate_limit_max_retries,
        rate_limit_base_delay_seconds=rate_limit_base_delay_seconds,
        rate_limit_max_delay_seconds=rate_limit_max_delay_seconds,
        sleep_fn=sleep_fn,
        random_fn=random_fn,
        http_client=client,
    )


def test_groq_protocol_conformance_and_factory_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Explicitly configure Ollama / qwen2.5:3b and no fallback (isolated from ambient .env)
    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "LLM_FALLBACK_PROVIDER", "none")
    monkeypatch.setattr(settings, "LLM_MODEL", "qwen2.5:3b")
    default_provider = create_llm_provider()
    assert isinstance(default_provider, LLMProvider)
    assert isinstance(default_provider, OllamaLLMProvider)
    assert default_provider.provider_name == "ollama"
    assert default_provider.model_name == "qwen2.5:3b"

    emb_provider = create_embedding_provider()
    assert isinstance(emb_provider, OllamaEmbeddingProvider)
    assert emb_provider.model_name == "nomic-embed-text"
    assert emb_provider.dimension == 768

    # Missing API key must fail closed with LLMConfigurationError
    monkeypatch.setattr(settings, "GROQ_API_KEY", None)
    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        create_llm_provider(provider="groq")

    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        GroqLLMProvider(api_key="   ", model_name="openai/gpt-oss-20b")

    # Invalid URL, model, timeouts, retries
    with pytest.raises(LLMConfigurationError):
        GroqLLMProvider(api_key="gsk_test", base_url="ftp://api.groq.com/openai/v1")
    with pytest.raises(LLMConfigurationError):
        GroqLLMProvider(api_key="gsk_test", model_name="   ")
    with pytest.raises(LLMConfigurationError):
        GroqLLMProvider(api_key="gsk_test", timeout_seconds=0)
    with pytest.raises(LLMConfigurationError):
        GroqLLMProvider(api_key="gsk_test", connect_timeout_seconds=-1)
    with pytest.raises(LLMConfigurationError):
        GroqLLMProvider(api_key="gsk_test", structured_max_retries=99)

    # Configured Groq selection via settings
    monkeypatch.setattr(settings, "GROQ_API_KEY", SecretStr("gsk_test_secret_12345"))
    monkeypatch.setattr(settings, "GROQ_MODEL", "openai/gpt-oss-20b")
    groq_provider = create_llm_provider(provider="groq")
    assert isinstance(groq_provider, LLMProvider)
    assert isinstance(groq_provider, GroqLLMProvider)
    assert groq_provider.provider_name == "groq"
    assert groq_provider.model_name == "openai/gpt-oss-20b"


@pytest.mark.anyio
async def test_groq_generate_text_and_tool_serialization_no_secret_leak(caplog) -> None:
    captured_requests: list[tuple[str, dict[str, str], dict]] = []
    secret_key = "gsk_super_secret_do_not_log_999"

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(
            (
                str(request.url),
                {k.lower(): v for k, v in request.headers.items()},
                json.loads(request.content.decode("utf-8")),
            )
        )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-123",
                "model": "openai/gpt-oss-20b",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_abc",
                                    "type": "function",
                                    "function": {
                                        "name": "investigate_customer",
                                        "arguments": '{"order_id": 18}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": 45,
                    "completion_tokens": 12,
                    "total_tokens": 57,
                },
            },
        )

    provider = _make_mock_groq_provider(handler, api_key=secret_key)
    req = LLMRequest(
        messages=[
            LLMMessage(role=LLMMessageRole.SYSTEM, content="Investigate order."),
            LLMMessage(role=LLMMessageRole.USER, content="Check order #18."),
            LLMMessage(
                role=LLMMessageRole.ASSISTANT,
                content="",
                tool_calls=[
                    LLMToolCall(
                        id="call_prev",
                        name="get_customer_orders",
                        arguments={"customer_id": 19},
                    )
                ],
            ),
            LLMMessage(
                role=LLMMessageRole.TOOL,
                content='{"orders": [18]}',
                tool_name="get_customer_orders",
                tool_call_id="call_prev",
            ),
        ],
        config=LLMGenerationConfig(
            temperature=0.0, max_tokens=256, top_p=0.9, stop=["END"]
        ),
        tools=[
            LLMToolDefinition(
                name="investigate_customer",
                description="Inspect order details.",
                parameters={"type": "object", "properties": {"order_id": {"type": "integer"}}},
            )
        ],
    )

    with caplog.at_level(logging.DEBUG):
        resp = await provider.generate(req)

    assert len(captured_requests) == 1
    url, headers, payload = captured_requests[0]
    assert url == "https://api.groq.com/openai/v1/chat/completions"
    assert headers["authorization"] == f"Bearer {secret_key}"
    assert payload["model"] == "openai/gpt-oss-20b"
    assert payload["temperature"] == 0.0
    assert payload["max_tokens"] == 256
    assert payload["top_p"] == 0.9
    assert payload["stop"] == ["END"]
    assert payload["stream"] is False
    assert payload["messages"][2]["tool_calls"][0]["id"] == "call_prev"
    assert payload["messages"][3]["tool_call_id"] == "call_prev"
    assert payload["tools"][0]["function"]["name"] == "investigate_customer"

    assert resp.provider == "groq"
    assert resp.model == "openai/gpt-oss-20b"
    assert resp.finish_reason == "tool_calls"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "call_abc"
    assert resp.tool_calls[0].name == "investigate_customer"
    assert resp.tool_calls[0].arguments == {"order_id": 18}
    assert resp.usage is not None
    assert resp.usage.prompt_tokens == 45
    assert resp.usage.completion_tokens == 12
    assert resp.usage.total_tokens == 57

    # Ensure API key and prompts are never logged
    assert secret_key not in caplog.text
    assert "Check order #18." not in caplog.text


@pytest.mark.anyio
async def test_groq_structured_output_success_and_retries() -> None:
    calls = 0
    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        content = (
            "{not valid json"
            if calls == 1
            else json.dumps(
                {
                    "category": "refund",
                    "confidence": 0.92,
                    "needs_human_review": False,
                }
            )
        )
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
                "usage": {"prompt_tokens": 30, "completion_tokens": 15, "total_tokens": 45},
            },
        )

    provider = _make_mock_groq_provider(handler, structured_max_retries=2)
    result = await provider.generate_structured(
        [LLMMessage(role=LLMMessageRole.USER, content="Classify this request.")],
        _StructuredTriage,
    )
    assert calls == 2
    assert result.attempts == 2
    assert result.provider == "groq"
    assert result.parsed.category == "refund"
    assert result.parsed.confidence == 0.92
    assert captured_payloads[0]["response_format"]["type"] == "json_schema"
    assert (
        captured_payloads[0]["response_format"]["json_schema"]["name"]
        == "_StructuredTriage"
    )

    # Exhausted retries raise LLMStructuredOutputError
    def always_bad(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-20b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"category": "refund"}'},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    failing_provider = _make_mock_groq_provider(always_bad, structured_max_retries=1)
    with pytest.raises(LLMStructuredOutputError):
        await failing_provider.generate_structured(
            [LLMMessage(role=LLMMessageRole.USER, content="Classify this request.")],
            _StructuredTriage,
        )


@pytest.mark.anyio
async def test_groq_error_mappings() -> None:
    secret_key = "gsk_secret_error_test_12345"
    req = LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hello")])

    # 1. Authentication errors (401 / 403) -> LLMAuthenticationError without key exposure
    with pytest.raises(LLMAuthenticationError) as auth_exc:
        await _make_mock_groq_provider(
            lambda _r: httpx.Response(401, json={"error": {"message": "Invalid API Key"}}),
            api_key=secret_key,
        ).generate(req)
    assert secret_key not in str(auth_exc.value)

    with pytest.raises(LLMAuthenticationError):
        await _make_mock_groq_provider(
            lambda _r: httpx.Response(403, json={"error": {"message": "Forbidden"}})
        ).generate(req)

    # 2. Rate limit (429) -> LLMRateLimitError with Retry-After
    with pytest.raises(LLMRateLimitError) as rl_exc:
        await _make_mock_groq_provider(
            lambda _r: httpx.Response(
                429,
                headers={"Retry-After": "12"},
                json={"error": {"message": "Rate limit exceeded"}},
            )
        ).generate(req)
    assert rl_exc.value.retry_after_seconds == 12.0
    assert isinstance(rl_exc.value, LLMProviderUnavailableError)

    # 3. Invalid request (400) -> LLMInvalidResponseError
    with pytest.raises(LLMInvalidResponseError):
        await _make_mock_groq_provider(
            lambda _r: httpx.Response(400, json={"error": {"message": "Invalid messages payload"}})
        ).generate(req)

    # 4. Model not found (404) -> LLMModelNotFoundError
    with pytest.raises(LLMModelNotFoundError):
        await _make_mock_groq_provider(
            lambda _r: httpx.Response(404, json={"error": {"message": "Model not found"}})
        ).generate(req)

    # 5. Server errors (500 / 503) -> LLMProviderUnavailableError
    with pytest.raises(LLMProviderUnavailableError):
        await _make_mock_groq_provider(
            lambda _r: httpx.Response(503, text="Service Unavailable")
        ).generate(req)

    # 6. Connection error -> LLMProviderUnavailableError
    def conn_err(_r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection failed")

    with pytest.raises(LLMProviderUnavailableError):
        await _make_mock_groq_provider(conn_err).generate(req)

    # 7. Timeout -> LLMTimeoutError
    def timeout_err(_r: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out")

    with pytest.raises(LLMTimeoutError):
        await _make_mock_groq_provider(timeout_err).generate(req)

    # 8. Malformed / empty / truncated responses -> LLMInvalidResponseError
    with pytest.raises(LLMInvalidResponseError):
        await _make_mock_groq_provider(
            lambda _r: httpx.Response(200, text="<html>bad gateway</html>")
        ).generate(req)

    with pytest.raises(LLMInvalidResponseError):
        await _make_mock_groq_provider(
            lambda _r: httpx.Response(200, json={"choices": []})
        ).generate(req)

    with pytest.raises(LLMInvalidResponseError):
        await _make_mock_groq_provider(
            lambda _r: httpx.Response(
                200,
                json={
                    "model": "openai/gpt-oss-20b",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": ""},
                            "finish_reason": "length",
                        }
                    ],
                },
            )
        ).generate(req)


@pytest.mark.anyio
async def test_resolution_agent_explicit_timeout_and_keep_alive_forwarded() -> None:
    captured_timeouts: list[float | None] = []
    captured_keep_alives: list[str | int | None] = []

    class _SpyLLM:
        provider_name = "groq"
        model_name = "openai/gpt-oss-20b"

        async def generate(self, request: LLMRequest):
            raise NotImplementedError

        async def generate_structured(
            self, messages, schema, *, config=None, max_retries=None
        ):
            captured_timeouts.append(config.timeout_seconds if config else None)
            captured_keep_alives.append(config.keep_alive if config else None)
            raise LLMTimeoutError("Simulated timeout")

    agent = ResolutionAgent(
        _SpyLLM(),
        config=ResolutionAgentConfig(timeout_seconds=42.5, keep_alive="5m"),
    )
    inv = InvestigationAgentResult(
        customer_id=19,
        original_request="Need clarification on order #18.",
        status=AgentStatus.COMPLETED,
        investigation_summary="Checked order #18.",
        verified_facts=["Order #18 is delivered."],
        tools_invoked=["investigate_customer"],
        evidence_references=[],
        customer_facing_response="Checked order #18.",
    )
    pol = PolicyAgentResult(
        status=PolicyAgentStatus.ASSESSED,
        assessments=[
            PolicyAssessment(
                policy_id="POL-RET-001",
                policy_version="v1",
                category=PolicyCategory.RETURN,
                applicable=True,
                eligibility_interpretation=PolicyEligibilityInterpretation.UNDETERMINED,
                explanation="Need additional details.",
                relevant_conditions=[],
                supporting_evidence=[],
                citations=[
                    PolicyCitation(
                        chunk_id=1,
                        policy_id="POL-RET-001",
                        policy_title="Return Policy",
                        policy_version="v1",
                        section="Eligibility",
                        supporting_text="Items may be returned within 30 days.",
                    )
                ],
            )
        ],
        supporting_citations=[
            PolicyCitation(
                chunk_id=1,
                policy_id="POL-RET-001",
                policy_title="Return Policy",
                policy_version="v1",
                section="Eligibility",
                supporting_text="Items may be returned within 30 days.",
            )
        ],
    )
    result = await agent.run(
        ResolutionAgentRequest(
            customer_request="Need clarification on order #18.",
            investigation_result=inv,
            policy_result=pol,
            order_id=18,
        ),
        context=create_trusted_customer_context(19, auth_source="test", authenticated=True),
    )
    assert captured_timeouts == [42.5]
    assert captured_keep_alives == ["5m"]
    assert result.status == ResolutionStatus.FAILED



@pytest.mark.anyio
async def test_groq_policy_payload_schema_rejection_falls_back_to_json_object() -> None:
    from app.agents.policy_agent import _LLMPolicyAssessmentPayload

    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        if body["response_format"]["type"] == "json_schema":
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Failed to validate JSON. Please adjust your prompt.",
                        "type": "invalid_request_error",
                        "code": "json_validate_failed",
                        "failed_generation": "",
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-20b",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "assessments": [
                                        {
                                            "policy_id": "POL-RET-001",
                                            "applicable": True,
                                            "eligibility_interpretation": "eligible",
                                            "explanation": "Delivered within 30 days.",
                                            "relevant_conditions": ["Within 30-day window"],
                                            "supporting_evidence": ["Delivered 3 days ago"],
                                            "contradicting_evidence": [],
                                            "citations": [
                                                {
                                                    "chunk_id": 1,
                                                    "policy_id": "POL-RET-001",
                                                    "policy_version": "v1",
                                                    "section": "Eligibility",
                                                    "supporting_text": "Items may be returned within 30 days.",
                                                }
                                            ],
                                        }
                                    ],
                                    "missing_information": [],
                                    "conflicting_evidence": [],
                                    "uncertainty_explanation": None,
                                    "human_review_recommended": False,
                                }
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 300, "completion_tokens": 120, "total_tokens": 420},
            },
        )

    provider = _make_mock_groq_provider(handler, structured_max_retries=2)
    result = await provider.generate_structured(
        [LLMMessage(role=LLMMessageRole.USER, content="Evaluate policy for order #18.")],
        _LLMPolicyAssessmentPayload,
        config=LLMGenerationConfig(temperature=0.0, max_tokens=512),
    )

    assert len(captured_payloads) == 2
    assert captured_payloads[0]["max_tokens"] == 2048
    assert captured_payloads[0]["response_format"]["type"] == "json_schema"
    assert captured_payloads[1]["max_tokens"] == 2048
    assert captured_payloads[1]["response_format"] == {"type": "json_object"}
    assert result.parsed.assessments[0].policy_id == "POL-RET-001"
    assert result.parsed.assessments[0].citations[0].chunk_id == 1


@pytest.mark.anyio
async def test_groq_resolution_payload_and_strict_validation_on_fallback() -> None:
    from app.agents.resolution_agent import _LLMResolutionPayload

    # 1. Valid nullable/optional fields succeed on fallback
    def valid_fallback_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body["response_format"]["type"] == "json_schema":
            return httpx.Response(
                400,
                json={"error": {"code": "json_validate_failed", "message": "Failed to validate JSON."}},
            )
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-20b",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "resolution_type": "request_information",
                                    "proposed_action": "Request clarification from customer.",
                                    "explanation": "Order has an active return.",
                                    "supporting_facts": ["Order #18 has active return."],
                                    "citation_chunk_ids": [1],
                                    "required_conditions": [],
                                    "missing_information": ["Confirm return tracking"],
                                    "human_review_recommended": True,
                                    "rejection_or_escalation_reason": None,
                                }
                            ),
                        },
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    ok_res = await _make_mock_groq_provider(valid_fallback_handler).generate_structured(
        [LLMMessage(role=LLMMessageRole.USER, content="Propose resolution.")],
        _LLMResolutionPayload,
        config=LLMGenerationConfig(temperature=0.0, max_tokens=1024),
    )
    assert ok_res.parsed.resolution_type == ResolutionType.REQUEST_INFORMATION
    assert ok_res.parsed.rejection_or_escalation_reason is None

    # 2. Missing required fields, invalid enum, and malformed JSON fail closed in fallback
    for bad_content in (
        '{"resolution_type": "request_information"}',  # missing proposed_action & explanation
        '{"resolution_type": "free_money", "proposed_action": "Pay", "explanation": "Yes"}',  # invalid enum
        "{not valid json",  # malformed JSON
    ):
        def bad_handler(request: httpx.Request, payload_str: str = bad_content) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if body["response_format"]["type"] == "json_schema":
                return httpx.Response(
                    400,
                    json={"error": {"code": "json_validate_failed", "message": "Failed to validate JSON."}},
                )
            return httpx.Response(
                200,
                json={
                    "model": "openai/gpt-oss-20b",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": payload_str},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

        with pytest.raises(LLMStructuredOutputError):
            await _make_mock_groq_provider(bad_handler, structured_max_retries=1).generate_structured(
                [LLMMessage(role=LLMMessageRole.USER, content="Propose resolution.")],
                _LLMResolutionPayload,
            )

    # 3. Non-schema HTTP 400 still raises LLMInvalidResponseError without fallback
    calls = 0

    def non_schema_400(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            400,
            json={"error": {"code": "invalid_request_error", "message": "Invalid messages array."}},
        )

    with pytest.raises(LLMInvalidResponseError):
        await _make_mock_groq_provider(non_schema_400).generate_structured(
            [LLMMessage(role=LLMMessageRole.USER, content="Propose resolution.")],
            _LLMResolutionPayload,
        )
    assert calls == 1



@pytest.mark.anyio
async def test_groq_rate_limit_retry_after_backoff_and_exhaustion(caplog) -> None:
    from datetime import UTC, datetime, timedelta
    from email.utils import format_datetime
    from app.llm.groq_provider import _parse_retry_after

    # 1. Retry-After parsing: numeric, HTTP-date, malformed, missing
    ref_now = datetime(2026, 12, 13, 12, 0, 0, tzinfo=UTC)
    assert _parse_retry_after("3.5", now=ref_now) == 3.5
    assert _parse_retry_after("0", now=ref_now) == 0.0
    http_date = format_datetime(ref_now + timedelta(seconds=7), usegmt=True)
    parsed_date = _parse_retry_after(http_date, now=ref_now)
    assert parsed_date is not None and abs(parsed_date - 7.0) < 0.01
    assert _parse_retry_after("not-a-date-or-number", now=ref_now) is None
    assert _parse_retry_after("-5", now=ref_now) is None
    assert _parse_retry_after("nan", now=ref_now) is None
    assert _parse_retry_after(None, now=ref_now) is None

    # 2. One 429 with numeric Retry-After followed by 200 OK
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    calls = 0

    def recover_handler(_r: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(
                429,
                headers={"Retry-After": "1.5"},
                json={"error": {"message": "Rate limit exceeded"}},
            )
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-20b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Recovered OK"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    secret_key = "gsk_secret_rl_test_12345"
    req = LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hi")])
    with caplog.at_level(logging.WARNING):
        resp = await _make_mock_groq_provider(
            recover_handler,
            api_key=secret_key,
            rate_limit_max_retries=2,
            sleep_fn=fake_sleep,
        ).generate(req)
    assert calls == 2
    assert sleeps == [1.5]
    assert resp.content == "Recovered OK"
    assert secret_key not in caplog.text

    # 3. 429 without Retry-After and malformed Retry-After use exponential backoff + jitter until exhaustion
    backoff_sleeps: list[float] = []

    async def fake_backoff_sleep(delay: float) -> None:
        backoff_sleeps.append(delay)

    exhaust_calls = 0

    def always_429(request: httpx.Request) -> httpx.Response:
        nonlocal exhaust_calls
        exhaust_calls += 1
        hdrs = {"Retry-After": "invalid-hdr"} if exhaust_calls == 2 else {}
        return httpx.Response(
            429,
            headers=hdrs,
            json={"error": {"message": "TPM limit exceeded"}},
        )

    with pytest.raises(LLMRateLimitError) as rl_exc:
        await _make_mock_groq_provider(
            always_429,
            api_key=secret_key,
            rate_limit_max_retries=2,
            rate_limit_base_delay_seconds=0.5,
            rate_limit_max_delay_seconds=8.0,
            sleep_fn=fake_backoff_sleep,
            random_fn=lambda: 1.0,  # deterministic full jitter = 1.0
        ).generate(req)
    assert exhaust_calls == 3
    assert backoff_sleeps == [0.5, 1.0]
    assert rl_exc.value.http_status == 429
    assert rl_exc.value.retry_count == 2
    assert secret_key not in str(rl_exc.value)

    # 4. Deadline exhaustion stops immediately without sleeping past deadline
    deadline_sleeps: list[float] = []

    async def fake_deadline_sleep(delay: float) -> None:
        deadline_sleeps.append(delay)

    deadline_calls = 0

    def big_retry_after(_r: httpx.Request) -> httpx.Response:
        nonlocal deadline_calls
        deadline_calls += 1
        return httpx.Response(429, headers={"Retry-After": "6.0"})

    with pytest.raises(LLMRateLimitError) as dl_exc:
        await _make_mock_groq_provider(
            big_retry_after,
            timeout_seconds=2.0,
            rate_limit_max_retries=2,
            rate_limit_max_delay_seconds=8.0,
            sleep_fn=fake_deadline_sleep,
        ).generate(req)
    assert deadline_calls == 1
    assert deadline_sleeps == []
    assert "exceeds remaining deadline" in str(dl_exc.value)

    # 5. Auth 401/403 is never retried even when rate_limit_max_retries > 0
    auth_calls = 0

    def auth_401(_r: httpx.Request) -> httpx.Response:
        nonlocal auth_calls
        auth_calls += 1
        return httpx.Response(401, json={"error": {"message": "Invalid API Key"}})

    with pytest.raises(LLMAuthenticationError):
        await _make_mock_groq_provider(
            auth_401,
            rate_limit_max_retries=2,
            sleep_fn=fake_sleep,
        ).generate(req)
    assert auth_calls == 1

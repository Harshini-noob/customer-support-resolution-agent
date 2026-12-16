from __future__ import annotations

import json
import logging

import httpx
import pytest
from pydantic import BaseModel, Field

from app.llm import (
    LLMConfigurationError,
    LLMGenerationConfig,
    LLMInvalidResponseError,
    LLMMessage,
    LLMMessageRole,
    LLMModelNotFoundError,
    LLMProvider,
    LLMProviderUnavailableError,
    LLMRequest,
    LLMStructuredOutputError,
    LLMTimeoutError,
    OllamaLLMProvider,
    create_llm_provider,
    get_llm_provider,
)


class _TicketTriageOutput(BaseModel):
    category: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    needs_human_review: bool


def _make_mock_provider(
    handler,
    *,
    model_name: str = "qwen2.5:3b",
    structured_max_retries: int = 2,
) -> OllamaLLMProvider:
    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(transport=transport)
    return OllamaLLMProvider(
        base_url="http://localhost:11434",
        model_name=model_name,
        timeout_seconds=10.0,
        structured_max_retries=structured_max_retries,
        http_client=client,
    )


def test_protocol_conformance_and_factory_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings

    # Isolate from ambient developer .env (e.g., LLM_PROVIDER=groq / LLM_FALLBACK_PROVIDER=ollama).
    monkeypatch.setattr(settings, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(settings, "LLM_FALLBACK_PROVIDER", "none")
    monkeypatch.setattr(settings, "LLM_MODEL", "qwen2.5:3b")

    provider = create_llm_provider()
    assert isinstance(provider, LLMProvider)
    assert provider.provider_name == "ollama"
    assert provider.model_name == "qwen2.5:3b"
    assert isinstance(get_llm_provider(), OllamaLLMProvider)

    with pytest.raises(LLMConfigurationError):
        create_llm_provider(provider="unknown_provider")
    with pytest.raises(LLMConfigurationError):
        OllamaLLMProvider(base_url="ftp://localhost:11434")
    with pytest.raises(LLMConfigurationError):
        OllamaLLMProvider(model_name="   ")
    with pytest.raises(LLMConfigurationError):
        OllamaLLMProvider(timeout_seconds=0)
    with pytest.raises(LLMConfigurationError):
        OllamaLLMProvider(structured_max_retries=99)


@pytest.mark.anyio
async def test_generate_text_success_and_no_prompt_logging(caplog) -> None:
    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:3b",
                "message": {"role": "assistant", "content": "Hello from Qwen."},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 12,
                "eval_count": 4,
            },
        )

    provider = _make_mock_provider(handler)
    secret_customer_prompt = "Customer secret order #998877"
    with caplog.at_level(logging.DEBUG):
        res = await provider.generate(
            LLMRequest(
                messages=[
                    LLMMessage(role=LLMMessageRole.SYSTEM, content="You are helpful."),
                    LLMMessage(role=LLMMessageRole.USER, content=secret_customer_prompt),
                ],
                config=LLMGenerationConfig(temperature=0.2, max_tokens=128),
            )
        )

    assert res.content == "Hello from Qwen."
    assert res.model == "qwen2.5:3b"
    assert res.provider == "ollama"
    assert res.finish_reason == "stop"
    assert res.usage is not None
    assert res.usage.total_tokens == 16
    assert captured_payloads[0]["options"]["temperature"] == 0.2
    assert captured_payloads[0]["options"]["num_predict"] == 128
    assert secret_customer_prompt not in caplog.text


@pytest.mark.anyio
async def test_generate_structured_success_and_bounded_retries() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        payload = json.loads(request.content.decode("utf-8"))
        assert "format" in payload

        if attempts == 1:
            # Malformed JSON on first attempt
            content = "{not valid json"
        elif attempts == 2:
            # Valid JSON but missing required Pydantic field
            content = json.dumps({"category": "damaged_item"})
        else:
            content = json.dumps(
                {
                    "category": "damaged_item",
                    "confidence": 0.92,
                    "needs_human_review": True,
                }
            )
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:3b",
                "message": {"role": "assistant", "content": content},
                "done": True,
            },
        )

    provider = _make_mock_provider(handler, structured_max_retries=2)
    res = await provider.generate_structured(
        [
            LLMMessage(role=LLMMessageRole.SYSTEM, content="Classify ticket."),
            LLMMessage(role=LLMMessageRole.USER, content="Screen is cracked."),
        ],
        _TicketTriageOutput,
    )

    assert res.attempts == 3
    assert res.parsed.category == "damaged_item"
    assert res.parsed.confidence == 0.92
    assert res.parsed.needs_human_review is True


@pytest.mark.anyio
async def test_generate_structured_exhausts_retries_on_malformed_or_invalid() -> None:
    call_count = 0

    def bad_json_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(
            200,
            json={"model": "qwen2.5:3b", "message": {"role": "assistant", "content": "not json"}},
        )

    provider = _make_mock_provider(bad_json_handler, structured_max_retries=1)
    with pytest.raises(LLMStructuredOutputError):
        await provider.generate_structured(
            [LLMMessage(role=LLMMessageRole.USER, content="Classify.")],
            _TicketTriageOutput,
        )
    assert call_count == 2  # 1 initial + 1 retry

    # Invalid Pydantic field values (confidence > 1.0)
    def invalid_schema_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:3b",
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "category": "refund",
                            "confidence": 5.0,
                            "needs_human_review": False,
                        }
                    ),
                },
            },
        )

    provider_schema = _make_mock_provider(invalid_schema_handler, structured_max_retries=0)
    with pytest.raises(LLMStructuredOutputError):
        await provider_schema.generate_structured(
            [LLMMessage(role=LLMMessageRole.USER, content="Classify.")],
            _TicketTriageOutput,
        )


@pytest.mark.anyio
async def test_provider_error_mappings() -> None:
    # 1. Connection error -> LLMProviderUnavailableError
    def conn_err(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    with pytest.raises(LLMProviderUnavailableError):
        await _make_mock_provider(conn_err).generate(
            LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hi")])
        )

    # 2. HTTP 503 -> LLMProviderUnavailableError
    with pytest.raises(LLMProviderUnavailableError):
        await _make_mock_provider(
            lambda _r: httpx.Response(503, text="Service Unavailable")
        ).generate(
            LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hi")])
        )

    # 3. Timeout -> LLMTimeoutError
    def timeout_err(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out")

    with pytest.raises(LLMTimeoutError):
        await _make_mock_provider(timeout_err).generate(
            LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hi")])
        )

    # 4. Model not found (404) -> LLMModelNotFoundError
    with pytest.raises(LLMModelNotFoundError):
        await _make_mock_provider(
            lambda _r: httpx.Response(404, json={"error": "model 'qwen2.5:3b' not found"})
        ).generate(
            LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hi")])
        )

    # 5. Empty response content -> LLMInvalidResponseError
    with pytest.raises(LLMInvalidResponseError):
        await _make_mock_provider(
            lambda _r: httpx.Response(
                200, json={"model": "qwen2.5:3b", "message": {"role": "assistant", "content": "   "}}
            )
        ).generate(
            LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hi")])
        )

    # 6. Non-JSON response -> LLMInvalidResponseError
    with pytest.raises(LLMInvalidResponseError):
        await _make_mock_provider(
            lambda _r: httpx.Response(200, text="<html>bad gateway</html>")
        ).generate(
            LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hi")])
        )

from __future__ import annotations

import ipaddress
import json
import logging
from collections.abc import Sequence
from time import perf_counter
from typing import Any, TypeVar
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel

from app.core.config import settings
from app.observability import get_metrics, mark_span_error, start_span
from app.llm.exceptions import (
    LLMConfigurationError,
    LLMInvalidResponseError,
    LLMModelNotFoundError,
    LLMProviderUnavailableError,
    LLMTimeoutError,
)
from app.llm.schemas import (
    LLMGenerationConfig,
    LLMMessage,
    LLMMessageRole,
    LLMRequest,
    LLMResponse,
    LLMTokenUsage,
    LLMToolCall,
    StructuredOutputResult,
)
from app.llm.structured import (
    MAX_ALLOWED_STRUCTURED_RETRIES,
    generate_structured_with_retries,
)

logger = logging.getLogger(__name__)

SchemaT = TypeVar("SchemaT", bound=BaseModel)


def is_loopback_url(base_url: str) -> bool:
    """Return True when base_url targets a local loopback host (localhost, 127.0.0.1, ::1)."""
    hostname = urlparse(base_url).hostname
    if not hostname:
        return False
    normalized = hostname.strip().lower()
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


class OllamaLLMProvider:
    """Local Ollama LLM provider using the /api/chat HTTP endpoint."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float | None = None,
        default_config: LLMGenerationConfig | None = None,
        structured_max_retries: int | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        raw_url = (base_url if base_url is not None else settings.OLLAMA_BASE_URL).strip().rstrip("/")
        if not raw_url.startswith(("http://", "https://")):
            raise LLMConfigurationError(
                "OLLAMA_BASE_URL must start with http:// or https://."
            )
        self._base_url = raw_url

        resolved_model = (
            model_name if model_name is not None else settings.LLM_MODEL
        ).strip()
        if not resolved_model:
            raise LLMConfigurationError("LLM_MODEL must not be empty.")
        self._model_name = resolved_model

        resolved_timeout = (
            settings.LLM_TIMEOUT_SECONDS
            if timeout_seconds is None
            else timeout_seconds
        )
        if isinstance(resolved_timeout, bool) or resolved_timeout <= 0:
            raise LLMConfigurationError("LLM_TIMEOUT_SECONDS must be positive.")
        self._timeout_seconds = float(resolved_timeout)

        resolved_retries = (
            settings.LLM_STRUCTURED_MAX_RETRIES
            if structured_max_retries is None
            else structured_max_retries
        )
        if (
            isinstance(resolved_retries, bool)
            or resolved_retries < 0
            or resolved_retries > MAX_ALLOWED_STRUCTURED_RETRIES
        ):
            raise LLMConfigurationError(
                f"LLM_STRUCTURED_MAX_RETRIES must be between 0 and {MAX_ALLOWED_STRUCTURED_RETRIES}."
            )
        self._structured_max_retries = resolved_retries

        self._default_config = default_config or LLMGenerationConfig(
            temperature=settings.LLM_TEMPERATURE,
            max_tokens=settings.LLM_MAX_TOKENS,
        )
        self._http_client = http_client

    @property
    def provider_name(self) -> str:
        return "ollama"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    def _build_payload(self, request: LLMRequest) -> dict[str, Any]:
        cfg = request.config or self._default_config
        options: dict[str, Any] = {
            "temperature": cfg.temperature,
            "num_predict": cfg.max_tokens,
        }
        if cfg.top_p is not None:
            options["top_p"] = cfg.top_p
        if cfg.stop:
            options["stop"] = cfg.stop

        serialized_messages: list[dict[str, Any]] = []
        for msg in request.messages:
            entry: dict[str, Any] = {
                "role": msg.role.value,
                "content": msg.content,
            }
            if msg.role == LLMMessageRole.ASSISTANT and msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        }
                    }
                    for tc in msg.tool_calls
                ]
            if msg.role == LLMMessageRole.TOOL and msg.tool_name:
                entry["tool_name"] = msg.tool_name
            serialized_messages.append(entry)

        payload: dict[str, Any] = {
            "model": self._model_name,
            "messages": serialized_messages,
            "stream": False,
            "options": options,
        }
        if cfg.keep_alive is not None:
            payload["keep_alive"] = cfg.keep_alive
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in request.tools
            ]
        if request.response_format is not None:
            payload["format"] = request.response_format
        return payload

    async def _post_chat(
        self, payload: dict[str, Any], *, timeout_seconds: float | None = None
    ) -> httpx.Response:
        endpoint = f"{self._base_url}/api/chat"
        effective_timeout = (
            self._timeout_seconds if timeout_seconds is None else float(timeout_seconds)
        )
        timeout = httpx.Timeout(effective_timeout)

        if self._http_client is not None:
            return await self._http_client.post(endpoint, json=payload, timeout=timeout)

        trust_env = not is_loopback_url(self._base_url)
        async with httpx.AsyncClient(timeout=timeout, trust_env=trust_env) as client:
            return await client.post(endpoint, json=payload)

    def _parse_response(self, response: httpx.Response) -> LLMResponse:
        if response.status_code == 404:
            raise LLMModelNotFoundError(
                f"Ollama model '{self._model_name}' was not found."
            )
        if response.status_code >= 500:
            raise LLMProviderUnavailableError(
                f"Ollama returned server error HTTP {response.status_code}."
            )
        if response.status_code >= 400:
            error_detail = ""
            try:
                err_body = response.json()
                if isinstance(err_body, dict) and isinstance(err_body.get("error"), str):
                    error_detail = err_body["error"]
            except ValueError:
                error_detail = ""
            if "not found" in error_detail.lower():
                raise LLMModelNotFoundError(
                    f"Ollama model '{self._model_name}' was not found."
                )
            raise LLMInvalidResponseError(
                f"Ollama rejected request with HTTP {response.status_code}."
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise LLMInvalidResponseError(
                "Ollama returned non-JSON HTTP response."
            ) from exc

        if not isinstance(body, dict):
            raise LLMInvalidResponseError("Ollama response payload must be a JSON object.")

        if isinstance(body.get("error"), str):
            err_msg = body["error"]
            if "not found" in err_msg.lower():
                raise LLMModelNotFoundError(
                    f"Ollama model '{self._model_name}' was not found."
                )
            raise LLMInvalidResponseError("Ollama returned an error payload.")

        message = body.get("message")
        if not isinstance(message, dict):
            raise LLMInvalidResponseError("Ollama response is missing 'message' object.")

        raw_tool_calls = message.get("tool_calls")
        parsed_tool_calls: list[LLMToolCall] = []
        if raw_tool_calls is not None:
            if not isinstance(raw_tool_calls, list):
                raise LLMInvalidResponseError(
                    "Ollama returned non-list 'tool_calls' field."
                )
            for idx, item in enumerate(raw_tool_calls):
                if not isinstance(item, dict):
                    raise LLMInvalidResponseError(
                        "Ollama returned malformed tool call entry."
                    )
                func = item.get("function")
                if not isinstance(func, dict):
                    raise LLMInvalidResponseError(
                        "Ollama tool call entry is missing 'function' object."
                    )
                tc_name = func.get("name")
                if not isinstance(tc_name, str) or not tc_name.strip():
                    raise LLMInvalidResponseError(
                        "Ollama tool call entry is missing valid function name."
                    )
                raw_args = func.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except json.JSONDecodeError as exc:
                        raise LLMInvalidResponseError(
                            "Ollama tool call arguments are not valid JSON."
                        ) from exc
                if not isinstance(raw_args, dict):
                    raise LLMInvalidResponseError(
                        "Ollama tool call arguments must be a JSON object."
                    )
                tc_id = item.get("id")
                parsed_tool_calls.append(
                    LLMToolCall(
                        id=tc_id if isinstance(tc_id, str) else f"call_{idx + 1}",
                        name=tc_name.strip(),
                        arguments=raw_args,
                    )
                )

        content = message.get("content")
        cleaned_content = content if isinstance(content, str) else ""
        if not cleaned_content.strip() and not parsed_tool_calls:
            raise LLMInvalidResponseError(
                "Ollama returned an empty message with no tool calls."
            )

        prompt_tokens = body.get("prompt_eval_count")
        completion_tokens = body.get("eval_count")
        total_tokens: int | None = None
        if isinstance(prompt_tokens, int) and isinstance(completion_tokens, int):
            total_tokens = prompt_tokens + completion_tokens

        usage = LLMTokenUsage(
            prompt_tokens=prompt_tokens if isinstance(prompt_tokens, int) else None,
            completion_tokens=(
                completion_tokens if isinstance(completion_tokens, int) else None
            ),
            total_tokens=total_tokens,
        )

        done_reason = body.get("done_reason")
        return LLMResponse(
            content=cleaned_content,
            tool_calls=parsed_tool_calls,
            model=str(body.get("model") or self._model_name),
            provider=self.provider_name,
            finish_reason=done_reason if isinstance(done_reason, str) else None,
            usage=usage,
        )

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a validated text response from local Ollama /api/chat."""
        payload = self._build_payload(request)
        effective_timeout = (
            request.config.timeout_seconds
            if request.config is not None and request.config.timeout_seconds is not None
            else self._timeout_seconds
        )
        start = perf_counter()
        with start_span(
            "llm.generate",
            attributes={
                "llm.provider": self.provider_name,
                "llm.model": self._model_name,
                "llm.mode": "chat",
            },
        ) as llm_span:
            try:
                response = await self._post_chat(
                    payload, timeout_seconds=effective_timeout
                )
            except httpx.TimeoutException as exc:
                elapsed_s = perf_counter() - start
                get_metrics().record_llm_request(
                    provider=self.provider_name,
                    model=self._model_name,
                    status="timeout",
                    duration_seconds=elapsed_s,
                    error_category="llm_timeout",
                )
                llm_span.set_attribute("llm.duration_ms", round(elapsed_s * 1000.0, 2))
                llm_span.set_attribute("llm.outcome", "timeout")
                mark_span_error(
                    llm_span,
                    code="llm_timeout",
                    message=f"Ollama request timed out after {effective_timeout:.1f}s.",
                    error_type="LLMTimeoutError",
                )
                logger.warning(
                    "Ollama request timed out for model '%s' after %.1fs.",
                    self._model_name,
                    effective_timeout,
                )
                raise LLMTimeoutError(
                    f"Ollama request timed out after {effective_timeout:.1f}s."
                ) from exc
            except httpx.RequestError as exc:
                elapsed_s = perf_counter() - start
                get_metrics().record_llm_request(
                    provider=self.provider_name,
                    model=self._model_name,
                    status="unavailable",
                    duration_seconds=elapsed_s,
                    error_category="llm_provider_unavailable",
                )
                llm_span.set_attribute("llm.duration_ms", round(elapsed_s * 1000.0, 2))
                llm_span.set_attribute("llm.outcome", "unavailable")
                mark_span_error(
                    llm_span,
                    code="llm_provider_unavailable",
                    message="Local Ollama service is unavailable.",
                    error_type="LLMProviderUnavailableError",
                )
                logger.error(
                    "Ollama connection error for model '%s' (%s).",
                    self._model_name,
                    exc.__class__.__name__,
                )
                raise LLMProviderUnavailableError(
                    "Local Ollama service is unavailable."
                ) from exc

            parsed = self._parse_response(response)
            elapsed_s = perf_counter() - start
            get_metrics().record_llm_request(
                provider=self.provider_name,
                model=self._model_name,
                status="ok",
                duration_seconds=elapsed_s,
                prompt_tokens=parsed.usage.prompt_tokens,
                completion_tokens=parsed.usage.completion_tokens,
            )
            llm_span.set_attribute("llm.duration_ms", round(elapsed_s * 1000.0, 2))
            llm_span.set_attribute("llm.outcome", "ok")
            usage_reported = (
                parsed.usage.prompt_tokens is not None
                and parsed.usage.completion_tokens is not None
            )
            llm_span.set_attribute("llm.usage_reported", usage_reported)
            if parsed.usage.prompt_tokens is not None:
                llm_span.set_attribute("llm.prompt_tokens", parsed.usage.prompt_tokens)
            if parsed.usage.completion_tokens is not None:
                llm_span.set_attribute(
                    "llm.completion_tokens", parsed.usage.completion_tokens
                )
            if parsed.usage.total_tokens is not None:
                llm_span.set_attribute("llm.total_tokens", parsed.usage.total_tokens)
            return parsed

    async def generate_structured(
        self,
        messages: Sequence[LLMMessage],
        schema: type[SchemaT],
        *,
        config: LLMGenerationConfig | None = None,
        max_retries: int | None = None,
    ) -> StructuredOutputResult[SchemaT]:
        """Generate and validate structured JSON output using Ollama native schema format."""
        retries = (
            self._structured_max_retries if max_retries is None else max_retries
        )
        effective_config = config or self._default_config
        start = perf_counter()
        with start_span(
            "llm.generate",
            attributes={
                "llm.provider": self.provider_name,
                "llm.model": self._model_name,
                "llm.mode": "structured",
            },
        ) as struct_span:
            try:
                result = await generate_structured_with_retries(
                    self.generate,
                    messages,
                    schema,
                    config=effective_config,
                    max_retries=retries,
                    use_native_json_schema=True,
                )
            except Exception as exc:
                struct_span.set_attribute(
                    "llm.duration_ms", round((perf_counter() - start) * 1000.0, 2)
                )
                struct_span.set_attribute("llm.outcome", "error")
                mark_span_error(
                    struct_span,
                    code=getattr(exc, "error_code", "invalid_structured_output"),
                    message=str(exc),
                    error_type=exc.__class__.__name__,
                )
                raise
            struct_span.set_attribute(
                "llm.duration_ms", round((perf_counter() - start) * 1000.0, 2)
            )
            struct_span.set_attribute("llm.outcome", "ok")
            struct_span.set_attribute("llm.attempts", result.attempts)
            usage_reported = (
                result.usage.prompt_tokens is not None
                and result.usage.completion_tokens is not None
            )
            struct_span.set_attribute("llm.usage_reported", usage_reported)
            if result.usage.prompt_tokens is not None:
                struct_span.set_attribute("llm.prompt_tokens", result.usage.prompt_tokens)
            if result.usage.completion_tokens is not None:
                struct_span.set_attribute(
                    "llm.completion_tokens", result.usage.completion_tokens
                )
            if result.usage.total_tokens is not None:
                struct_span.set_attribute("llm.total_tokens", result.usage.total_tokens)
            return result

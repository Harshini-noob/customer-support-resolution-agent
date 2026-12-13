from __future__ import annotations

import asyncio
import json
import logging
import math
import random
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from time import perf_counter
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from app.core.config import settings
from app.llm.exceptions import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMInvalidResponseError,
    LLMModelNotFoundError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
    LLMTimeoutError,
)
from app.llm.ollama_provider import is_loopback_url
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
from app.observability import get_metrics, mark_span_error, start_span

logger = logging.getLogger(__name__)

SchemaT = TypeVar("SchemaT", bound=BaseModel)

_GROQ_MIN_STRUCTURED_MAX_TOKENS = 2048
MAX_ALLOWED_GROQ_RATE_LIMIT_RETRIES = 5


class _GroqSchemaRejectedError(LLMInvalidResponseError):
    """Internal signal when Groq rejects a json_schema response_format with HTTP 400."""


def _parse_retry_after(
    header_value: str | None, *, now: datetime | None = None
) -> float | None:
    """Parse numeric seconds or HTTP-date Retry-After headers safely."""
    if not header_value or not isinstance(header_value, str):
        return None
    cleaned = header_value.strip()
    if not cleaned:
        return None
    try:
        parsed = float(cleaned)
        if math.isfinite(parsed) and parsed >= 0:
            return parsed
        return None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(cleaned)
    except (TypeError, ValueError, IndexError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    ref_now = now if now is not None else datetime.now(UTC)
    delta = (dt.astimezone(UTC) - ref_now.astimezone(UTC)).total_seconds()
    return max(0.0, delta)


class GroqLLMProvider:
    """Hosted Groq Cloud LLM provider using the OpenAI-compatible chat completions API."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model_name: str | None = None,
        timeout_seconds: float | None = None,
        connect_timeout_seconds: float | None = None,
        default_config: LLMGenerationConfig | None = None,
        structured_max_retries: int | None = None,
        rate_limit_max_retries: int | None = None,
        rate_limit_base_delay_seconds: float | None = None,
        rate_limit_max_delay_seconds: float | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        random_fn: Callable[[], float] | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        raw_key = (
            api_key
            if api_key is not None
            else (
                settings.GROQ_API_KEY.get_secret_value()
                if settings.GROQ_API_KEY is not None
                else ""
            )
        )
        cleaned_key = raw_key.strip()
        if not cleaned_key:
            raise LLMConfigurationError(
                "GROQ_API_KEY must be configured when using the Groq provider."
            )
        self._api_key = cleaned_key

        raw_url = (
            (base_url if base_url is not None else settings.GROQ_BASE_URL)
            .strip()
            .rstrip("/")
        )
        if not raw_url.startswith(("http://", "https://")):
            raise LLMConfigurationError(
                "GROQ_BASE_URL must start with http:// or https://."
            )
        self._base_url = raw_url

        resolved_model = (
            model_name if model_name is not None else settings.GROQ_MODEL
        ).strip()
        if not resolved_model:
            raise LLMConfigurationError("GROQ_MODEL must not be empty.")
        self._model_name = resolved_model

        resolved_timeout = (
            settings.GROQ_TIMEOUT_SECONDS
            if timeout_seconds is None
            else timeout_seconds
        )
        if isinstance(resolved_timeout, bool) or resolved_timeout <= 0:
            raise LLMConfigurationError("GROQ_TIMEOUT_SECONDS must be positive.")
        self._timeout_seconds = float(resolved_timeout)

        resolved_connect_timeout = (
            settings.GROQ_CONNECT_TIMEOUT_SECONDS
            if connect_timeout_seconds is None
            else connect_timeout_seconds
        )
        if isinstance(resolved_connect_timeout, bool) or resolved_connect_timeout <= 0:
            raise LLMConfigurationError(
                "GROQ_CONNECT_TIMEOUT_SECONDS must be positive."
            )
        self._connect_timeout_seconds = float(resolved_connect_timeout)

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

        resolved_rl_retries = (
            settings.GROQ_RATE_LIMIT_MAX_RETRIES
            if rate_limit_max_retries is None
            else rate_limit_max_retries
        )
        if (
            isinstance(resolved_rl_retries, bool)
            or resolved_rl_retries < 0
            or resolved_rl_retries > MAX_ALLOWED_GROQ_RATE_LIMIT_RETRIES
        ):
            raise LLMConfigurationError(
                f"GROQ_RATE_LIMIT_MAX_RETRIES must be between 0 and {MAX_ALLOWED_GROQ_RATE_LIMIT_RETRIES}."
            )
        self._rate_limit_max_retries = resolved_rl_retries

        resolved_rl_base = (
            settings.GROQ_RATE_LIMIT_BASE_DELAY_SECONDS
            if rate_limit_base_delay_seconds is None
            else rate_limit_base_delay_seconds
        )
        if isinstance(resolved_rl_base, bool) or resolved_rl_base <= 0:
            raise LLMConfigurationError(
                "GROQ_RATE_LIMIT_BASE_DELAY_SECONDS must be positive."
            )
        self._rate_limit_base_delay_seconds = float(resolved_rl_base)

        resolved_rl_max = (
            settings.GROQ_RATE_LIMIT_MAX_DELAY_SECONDS
            if rate_limit_max_delay_seconds is None
            else rate_limit_max_delay_seconds
        )
        if (
            isinstance(resolved_rl_max, bool)
            or resolved_rl_max < self._rate_limit_base_delay_seconds
        ):
            raise LLMConfigurationError(
                "GROQ_RATE_LIMIT_MAX_DELAY_SECONDS must be >= GROQ_RATE_LIMIT_BASE_DELAY_SECONDS."
            )
        self._rate_limit_max_delay_seconds = float(resolved_rl_max)

        self._sleep_fn = sleep_fn if sleep_fn is not None else asyncio.sleep
        self._random_fn = random_fn if random_fn is not None else random.random
        self._http_client = http_client

    @property
    def provider_name(self) -> str:
        return "groq"

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    @property
    def connect_timeout_seconds(self) -> float:
        return self._connect_timeout_seconds

    def _build_payload(self, request: LLMRequest) -> dict[str, Any]:
        cfg = request.config or self._default_config
        serialized_messages: list[dict[str, Any]] = []
        for msg in request.messages:
            if msg.role == LLMMessageRole.ASSISTANT and msg.tool_calls:
                entry: dict[str, Any] = {
                    "role": msg.role.value,
                    "content": msg.content if msg.content.strip() else None,
                    "tool_calls": [
                        {
                            "id": tc.id or f"call_{idx + 1}",
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for idx, tc in enumerate(msg.tool_calls)
                    ],
                }
            elif msg.role == LLMMessageRole.TOOL:
                entry = {
                    "role": msg.role.value,
                    "content": msg.content,
                    "tool_call_id": msg.tool_call_id or "call_1",
                }
                if msg.tool_name:
                    entry["name"] = msg.tool_name
            else:
                entry = {
                    "role": msg.role.value,
                    "content": msg.content,
                }
            serialized_messages.append(entry)

        payload: dict[str, Any] = {
            "model": self._model_name,
            "messages": serialized_messages,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "stream": False,
        }
        if cfg.top_p is not None:
            payload["top_p"] = cfg.top_p
        if cfg.stop:
            payload["stop"] = cfg.stop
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
            if request.response_format.get("type") == "json_object":
                payload["response_format"] = {"type": "json_object"}
            else:
                raw_title = request.response_format.get("title")
                schema_name = (
                    raw_title.strip()
                    if isinstance(raw_title, str) and raw_title.strip()
                    else "structured_output"
                )
                payload["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": False,
                        "schema": request.response_format,
                    },
                }
        return payload

    async def _post_chat(
        self, payload: dict[str, Any], *, timeout_seconds: float | None = None
    ) -> httpx.Response:
        endpoint = f"{self._base_url}/chat/completions"
        effective_timeout = (
            self._timeout_seconds if timeout_seconds is None else float(timeout_seconds)
        )
        timeout = httpx.Timeout(
            effective_timeout, connect=self._connect_timeout_seconds
        )
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        if self._http_client is not None:
            return await self._http_client.post(
                endpoint, json=payload, headers=headers, timeout=timeout
            )

        trust_env = not is_loopback_url(self._base_url)
        async with httpx.AsyncClient(timeout=timeout, trust_env=trust_env) as client:
            return await client.post(endpoint, json=payload, headers=headers)

    def _extract_error_info(self, response: httpx.Response) -> tuple[str, str]:
        try:
            err_body = response.json()
        except ValueError:
            return "", ""
        if not isinstance(err_body, dict):
            return "", ""
        err = err_body.get("error")
        if isinstance(err, dict):
            code = err.get("code") if isinstance(err.get("code"), str) else ""
            msg = err.get("message") if isinstance(err.get("message"), str) else ""
            return code, msg
        if isinstance(err, str):
            return "", err
        return "", ""

    def _parse_response(self, response: httpx.Response) -> LLMResponse:
        if response.status_code in (401, 403):
            raise LLMAuthenticationError(
                f"Groq authentication failed with HTTP {response.status_code}."
            )
        if response.status_code == 429:
            retry_after = _parse_retry_after(response.headers.get("retry-after"))
            raise LLMRateLimitError(
                "Groq rate limit exceeded (HTTP 429).",
                retry_after_seconds=retry_after,
            )
        if response.status_code == 404:
            raise LLMModelNotFoundError(
                f"Groq model '{self._model_name}' was not found."
            )
        if response.status_code >= 500:
            raise LLMProviderUnavailableError(
                f"Groq returned server error HTTP {response.status_code}."
            )
        if response.status_code >= 400:
            err_code, err_msg = self._extract_error_info(response)
            detail = err_msg.lower()
            if "model" in detail and (
                "not found" in detail or "does not exist" in detail
            ):
                raise LLMModelNotFoundError(
                    f"Groq model '{self._model_name}' was not found."
                )
            if response.status_code == 400 and (
                err_code == "json_validate_failed"
                or "json_schema" in detail
                or "response_format" in detail
                or "schema" in detail
            ):
                raise _GroqSchemaRejectedError(
                    f"Groq rejected structured schema request with HTTP 400 ({err_code or 'invalid_request_error'})."
                )
            raise LLMInvalidResponseError(
                f"Groq rejected request with HTTP {response.status_code}."
            )

        try:
            body = response.json()
        except ValueError as exc:
            raise LLMInvalidResponseError(
                "Groq returned non-JSON HTTP response."
            ) from exc

        if not isinstance(body, dict):
            raise LLMInvalidResponseError("Groq response payload must be a JSON object.")

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise LLMInvalidResponseError("Groq response is missing 'choices'.")

        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise LLMInvalidResponseError("Groq choice entry must be a JSON object.")

        message = first_choice.get("message")
        if not isinstance(message, dict):
            raise LLMInvalidResponseError("Groq choice is missing 'message' object.")

        finish_reason_raw = first_choice.get("finish_reason")
        finish_reason = (
            finish_reason_raw if isinstance(finish_reason_raw, str) else None
        )

        raw_tool_calls = message.get("tool_calls")
        parsed_tool_calls: list[LLMToolCall] = []
        if raw_tool_calls is not None:
            if not isinstance(raw_tool_calls, list):
                raise LLMInvalidResponseError(
                    "Groq returned non-list 'tool_calls' field."
                )
            for idx, item in enumerate(raw_tool_calls):
                if not isinstance(item, dict):
                    raise LLMInvalidResponseError(
                        "Groq returned malformed tool call entry."
                    )
                func = item.get("function")
                if not isinstance(func, dict):
                    raise LLMInvalidResponseError(
                        "Groq tool call entry is missing 'function' object."
                    )
                tc_name = func.get("name")
                if not isinstance(tc_name, str) or not tc_name.strip():
                    raise LLMInvalidResponseError(
                        "Groq tool call entry is missing valid function name."
                    )
                raw_args = func.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError as exc:
                        raise LLMInvalidResponseError(
                            "Groq tool call arguments are not valid JSON."
                        ) from exc
                if not isinstance(raw_args, dict):
                    raise LLMInvalidResponseError(
                        "Groq tool call arguments must be a JSON object."
                    )
                tc_id = item.get("id")
                parsed_tool_calls.append(
                    LLMToolCall(
                        id=tc_id if isinstance(tc_id, str) and tc_id else f"call_{idx + 1}",
                        name=tc_name.strip(),
                        arguments=raw_args,
                    )
                )

        content = message.get("content")
        cleaned_content = content if isinstance(content, str) else ""
        if not cleaned_content.strip() and not parsed_tool_calls:
            if finish_reason in ("length", "content_filter"):
                raise LLMInvalidResponseError(
                    f"Groq returned an incomplete empty response (finish_reason='{finish_reason}')."
                )
            raise LLMInvalidResponseError(
                "Groq returned an empty message with no tool calls."
            )

        raw_usage = body.get("usage")
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        total_tokens: int | None = None
        if isinstance(raw_usage, dict):
            pt = raw_usage.get("prompt_tokens")
            ct = raw_usage.get("completion_tokens")
            tt = raw_usage.get("total_tokens")
            if isinstance(pt, int) and not isinstance(pt, bool):
                prompt_tokens = pt
            if isinstance(ct, int) and not isinstance(ct, bool):
                completion_tokens = ct
            if isinstance(tt, int) and not isinstance(tt, bool):
                total_tokens = tt
            elif prompt_tokens is not None and completion_tokens is not None:
                total_tokens = prompt_tokens + completion_tokens

        usage = LLMTokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )

        return LLMResponse(
            content=cleaned_content,
            tool_calls=parsed_tool_calls,
            model=str(body.get("model") or self._model_name),
            provider=self.provider_name,
            finish_reason=finish_reason,
            usage=usage,
        )

    def _compute_rate_limit_delay(
        self, *, attempt: int, retry_after_seconds: float | None
    ) -> float:
        if retry_after_seconds is not None:
            return min(retry_after_seconds, self._rate_limit_max_delay_seconds)
        raw_backoff = min(
            self._rate_limit_max_delay_seconds,
            self._rate_limit_base_delay_seconds * (2**attempt),
        )
        jitter_factor = 0.5 + 0.5 * max(0.0, min(1.0, float(self._random_fn())))
        return raw_backoff * jitter_factor

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a validated text or tool-call response from Groq chat completions."""
        payload = self._build_payload(request)
        effective_timeout = (
            request.config.timeout_seconds
            if request.config is not None and request.config.timeout_seconds is not None
            else self._timeout_seconds
        )
        start = perf_counter()
        deadline = start + effective_timeout
        rate_limit_retries = 0
        with start_span(
            "llm.generate",
            attributes={
                "llm.provider": self.provider_name,
                "llm.model": self._model_name,
                "llm.mode": "chat",
            },
        ) as llm_span:
            parsed: LLMResponse | None = None
            for attempt in range(self._rate_limit_max_retries + 1):
                remaining = deadline - perf_counter()
                if remaining <= 0:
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
                    llm_span.set_attribute("llm.rate_limit_retries", rate_limit_retries)
                    raise LLMTimeoutError(
                        f"Groq request timed out after {effective_timeout:.1f}s."
                    )

                try:
                    response = await self._post_chat(
                        payload, timeout_seconds=remaining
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
                    llm_span.set_attribute("llm.rate_limit_retries", rate_limit_retries)
                    mark_span_error(
                        llm_span,
                        code="llm_timeout",
                        message=f"Groq request timed out after {effective_timeout:.1f}s.",
                        error_type="LLMTimeoutError",
                    )
                    logger.warning(
                        "Groq request timed out for model '%s' after %.1fs.",
                        self._model_name,
                        effective_timeout,
                    )
                    raise LLMTimeoutError(
                        f"Groq request timed out after {effective_timeout:.1f}s."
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
                    llm_span.set_attribute("llm.rate_limit_retries", rate_limit_retries)
                    mark_span_error(
                        llm_span,
                        code="llm_provider_unavailable",
                        message="Groq service is unavailable.",
                        error_type="LLMProviderUnavailableError",
                    )
                    logger.error(
                        "Groq connection error for model '%s' (%s).",
                        self._model_name,
                        exc.__class__.__name__,
                    )
                    raise LLMProviderUnavailableError(
                        "Groq service is unavailable."
                    ) from exc

                try:
                    parsed = self._parse_response(response)
                    break
                except LLMRateLimitError as exc:
                    if attempt >= self._rate_limit_max_retries:
                        final_exc = LLMRateLimitError(
                            f"Groq rate limit exceeded (HTTP 429) after {attempt} retry attempt(s).",
                            retry_after_seconds=exc.retry_after_seconds,
                            http_status=429,
                            retry_count=attempt,
                        )
                    else:
                        delay = self._compute_rate_limit_delay(
                            attempt=attempt,
                            retry_after_seconds=exc.retry_after_seconds,
                        )
                        remaining_after = deadline - perf_counter()
                        if remaining_after <= 0 or delay >= remaining_after:
                            final_exc = LLMRateLimitError(
                                (
                                    f"Groq rate limit exceeded (HTTP 429); retry delay ({delay:.2f}s) "
                                    f"exceeds remaining deadline ({max(0.0, remaining_after):.2f}s)."
                                ),
                                retry_after_seconds=exc.retry_after_seconds,
                                http_status=429,
                                retry_count=attempt,
                            )
                        else:
                            rate_limit_retries += 1
                            logger.warning(
                                "Groq rate limit (HTTP 429) for model '%s'; retrying in %.2fs (attempt %d/%d).",
                                self._model_name,
                                delay,
                                attempt + 1,
                                self._rate_limit_max_retries,
                            )
                            await self._sleep_fn(delay)
                            continue

                    elapsed_s = perf_counter() - start
                    get_metrics().record_llm_request(
                        provider=self.provider_name,
                        model=self._model_name,
                        status="error",
                        duration_seconds=elapsed_s,
                        error_category=final_exc.error_code,
                    )
                    llm_span.set_attribute("llm.duration_ms", round(elapsed_s * 1000.0, 2))
                    llm_span.set_attribute("llm.outcome", "error")
                    llm_span.set_attribute("llm.rate_limit_retries", rate_limit_retries)
                    mark_span_error(
                        llm_span,
                        code=final_exc.error_code,
                        message=str(final_exc),
                        error_type=final_exc.__class__.__name__,
                    )
                    raise final_exc from exc
                except Exception as exc:
                    elapsed_s = perf_counter() - start
                    error_code = getattr(exc, "error_code", "llm_provider_error")
                    get_metrics().record_llm_request(
                        provider=self.provider_name,
                        model=self._model_name,
                        status="error",
                        duration_seconds=elapsed_s,
                        error_category=error_code,
                    )
                    llm_span.set_attribute("llm.duration_ms", round(elapsed_s * 1000.0, 2))
                    llm_span.set_attribute("llm.outcome", "error")
                    llm_span.set_attribute("llm.rate_limit_retries", rate_limit_retries)
                    mark_span_error(
                        llm_span,
                        code=error_code,
                        message=str(exc),
                        error_type=exc.__class__.__name__,
                    )
                    raise

            assert parsed is not None
            elapsed_s = perf_counter() - start
            get_metrics().record_llm_request(
                provider=self.provider_name,
                model=self._model_name,
                status="ok",
                duration_seconds=elapsed_s,
                prompt_tokens=parsed.usage.prompt_tokens if parsed.usage else None,
                completion_tokens=(
                    parsed.usage.completion_tokens if parsed.usage else None
                ),
            )
            llm_span.set_attribute("llm.duration_ms", round(elapsed_s * 1000.0, 2))
            llm_span.set_attribute("llm.outcome", "ok")
            llm_span.set_attribute("llm.rate_limit_retries", rate_limit_retries)
            usage_reported = (
                parsed.usage is not None
                and parsed.usage.prompt_tokens is not None
                and parsed.usage.completion_tokens is not None
            )
            llm_span.set_attribute("llm.usage_reported", usage_reported)
            if parsed.usage is not None:
                if parsed.usage.prompt_tokens is not None:
                    llm_span.set_attribute(
                        "llm.prompt_tokens", parsed.usage.prompt_tokens
                    )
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
        """Generate and validate structured JSON output using Groq JSON schema mode."""
        retries = (
            self._structured_max_retries if max_retries is None else max_retries
        )
        effective_config = config or self._default_config
        structured_config = effective_config.model_copy(
            update={
                "max_tokens": max(
                    effective_config.max_tokens, _GROQ_MIN_STRUCTURED_MAX_TOKENS
                )
            }
        )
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
                try:
                    result = await generate_structured_with_retries(
                        self.generate,
                        messages,
                        schema,
                        config=structured_config,
                        max_retries=retries,
                        use_native_json_schema=True,
                    )
                except _GroqSchemaRejectedError:
                    logger.warning(
                        "Groq rejected native json_schema for %s; falling back to json_object mode.",
                        schema.__name__,
                    )
                    struct_span.set_attribute("llm.structured_fallback", "json_object")
                    schema_json = json.dumps(schema.model_json_schema())
                    fallback_messages = list(messages) + [
                        LLMMessage(
                            role=LLMMessageRole.USER,
                            content=(
                                "Respond with ONLY a valid JSON object matching this JSON schema:\n"
                                f"{schema_json}"
                            ),
                        )
                    ]

                    async def _generate_json_object(req: LLMRequest) -> LLMResponse:
                        return await self.generate(
                            req.model_copy(
                                update={"response_format": {"type": "json_object"}}
                            )
                        )

                    result = await generate_structured_with_retries(
                        _generate_json_object,
                        fallback_messages,
                        schema,
                        config=structured_config,
                        max_retries=retries,
                        use_native_json_schema=False,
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
                result.usage is not None
                and result.usage.prompt_tokens is not None
                and result.usage.completion_tokens is not None
            )
            struct_span.set_attribute("llm.usage_reported", usage_reported)
            if result.usage is not None:
                if result.usage.prompt_tokens is not None:
                    struct_span.set_attribute(
                        "llm.prompt_tokens", result.usage.prompt_tokens
                    )
                if result.usage.completion_tokens is not None:
                    struct_span.set_attribute(
                        "llm.completion_tokens", result.usage.completion_tokens
                    )
                if result.usage.total_tokens is not None:
                    struct_span.set_attribute(
                        "llm.total_tokens", result.usage.total_tokens
                    )
            return result

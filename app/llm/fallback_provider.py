from __future__ import annotations

import logging
from collections.abc import Sequence
from time import perf_counter
from typing import TypeVar

from pydantic import BaseModel

from app.llm.base import LLMProvider
from app.llm.circuit_breaker import CircuitBreaker
from app.llm.exceptions import (
    LLMProviderUnavailableError,
    LLMTimeoutError,
)
from app.llm.schemas import (
    LLMGenerationConfig,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    StructuredOutputResult,
)
from app.observability import mark_span_error, start_span

logger = logging.getLogger(__name__)

SchemaT = TypeVar("SchemaT", bound=BaseModel)

_ELIGIBLE_FALLBACK_ERRORS = (
    LLMProviderUnavailableError,
    LLMTimeoutError,
)


class FallbackLLMProvider:
    """Provider-neutral LLMProvider wrapper with circuit-breaker-guarded fallback."""

    def __init__(
        self,
        *,
        primary: LLMProvider,
        fallback: LLMProvider,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._breaker = circuit_breaker or CircuitBreaker(
            name=f"{primary.provider_name}:{primary.model_name}"
        )

    @property
    def provider_name(self) -> str:
        return f"{self._primary.provider_name}+{self._fallback.provider_name}"

    @property
    def model_name(self) -> str:
        return self._primary.model_name

    @property
    def timeout_seconds(self) -> float | None:
        return getattr(self._primary, "timeout_seconds", None)

    @property
    def primary_provider(self) -> LLMProvider:
        return self._primary

    @property
    def fallback_provider(self) -> LLMProvider:
        return self._fallback

    @property
    def circuit_breaker(self) -> CircuitBreaker:
        return self._breaker

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Execute text/tool generation on primary, falling back to secondary on eligible errors."""
        start = perf_counter()
        allowed, is_probe = self._breaker.allow_primary_request()
        with start_span(
            "llm.fallback",
            attributes={
                "llm.primary_provider": self._primary.provider_name,
                "llm.fallback_provider": self._fallback.provider_name,
                "llm.mode": "chat",
                "llm.circuit_state_before": self._breaker.state.value,
            },
        ) as span:
            if not allowed:
                span.set_attribute("llm.fallback_used", True)
                span.set_attribute("llm.circuit_short_circuited", True)
                logger.info(
                    "Circuit breaker open/saturated for '%s'; routing directly to fallback '%s'.",
                    self._primary.provider_name,
                    self._fallback.provider_name,
                )
                try:
                    resp = await self._fallback.generate(request)
                except Exception as fb_exc:
                    span.set_attribute(
                        "llm.duration_ms", round((perf_counter() - start) * 1000.0, 2)
                    )
                    mark_span_error(
                        span,
                        code=getattr(fb_exc, "error_code", "llm_provider_unavailable"),
                        message=str(fb_exc),
                        error_type=fb_exc.__class__.__name__,
                    )
                    raise
                span.set_attribute(
                    "llm.duration_ms", round((perf_counter() - start) * 1000.0, 2)
                )
                return resp

            try:
                resp = await self._primary.generate(request)
                self._breaker.record_success(is_half_open_probe=is_probe)
                span.set_attribute("llm.fallback_used", False)
                span.set_attribute("llm.circuit_short_circuited", False)
                span.set_attribute("llm.circuit_state_after", self._breaker.state.value)
                span.set_attribute(
                    "llm.duration_ms", round((perf_counter() - start) * 1000.0, 2)
                )
                return resp
            except _ELIGIBLE_FALLBACK_ERRORS as primary_exc:
                self._breaker.record_eligible_failure(is_half_open_probe=is_probe)
                span.set_attribute("llm.fallback_used", True)
                span.set_attribute("llm.circuit_short_circuited", False)
                span.set_attribute("llm.primary_error_type", primary_exc.__class__.__name__)
                span.set_attribute("llm.circuit_state_after", self._breaker.state.value)
                logger.warning(
                    "Primary provider '%s' failed (%s); falling back to '%s'.",
                    self._primary.provider_name,
                    primary_exc.__class__.__name__,
                    self._fallback.provider_name,
                )
                try:
                    fb_resp = await self._fallback.generate(request)
                    span.set_attribute(
                        "llm.duration_ms", round((perf_counter() - start) * 1000.0, 2)
                    )
                    return fb_resp
                except _ELIGIBLE_FALLBACK_ERRORS as fb_exc:
                    span.set_attribute(
                        "llm.duration_ms", round((perf_counter() - start) * 1000.0, 2)
                    )
                    mark_span_error(
                        span,
                        code="llm_provider_unavailable",
                        message=(
                            f"Primary '{self._primary.provider_name}' and fallback "
                            f"'{self._fallback.provider_name}' unavailable."
                        ),
                        error_type="LLMProviderUnavailableError",
                    )
                    raise LLMProviderUnavailableError(
                        f"Primary '{self._primary.provider_name}' ({primary_exc.__class__.__name__}) "
                        f"and fallback '{self._fallback.provider_name}' ({fb_exc.__class__.__name__}) "
                        "are both unavailable."
                    ) from fb_exc
            except BaseException:
                self._breaker.release_probe_without_tripping(is_half_open_probe=is_probe)
                raise

    async def generate_structured(
        self,
        messages: Sequence[LLMMessage],
        schema: type[SchemaT],
        *,
        config: LLMGenerationConfig | None = None,
        max_retries: int | None = None,
    ) -> StructuredOutputResult[SchemaT]:
        """Execute structured generation on primary, falling back to secondary on eligible errors."""
        start = perf_counter()
        allowed, is_probe = self._breaker.allow_primary_request()
        with start_span(
            "llm.fallback",
            attributes={
                "llm.primary_provider": self._primary.provider_name,
                "llm.fallback_provider": self._fallback.provider_name,
                "llm.mode": "structured",
                "llm.circuit_state_before": self._breaker.state.value,
            },
        ) as span:
            if not allowed:
                span.set_attribute("llm.fallback_used", True)
                span.set_attribute("llm.circuit_short_circuited", True)
                logger.info(
                    "Circuit breaker open/saturated for '%s'; routing structured output to fallback '%s'.",
                    self._primary.provider_name,
                    self._fallback.provider_name,
                )
                fb_res = await self._fallback.generate_structured(
                    messages, schema, config=config, max_retries=max_retries
                )
                span.set_attribute(
                    "llm.duration_ms", round((perf_counter() - start) * 1000.0, 2)
                )
                return fb_res

            try:
                res = await self._primary.generate_structured(
                    messages, schema, config=config, max_retries=max_retries
                )
                self._breaker.record_success(is_half_open_probe=is_probe)
                span.set_attribute("llm.fallback_used", False)
                span.set_attribute("llm.circuit_short_circuited", False)
                span.set_attribute("llm.circuit_state_after", self._breaker.state.value)
                span.set_attribute(
                    "llm.duration_ms", round((perf_counter() - start) * 1000.0, 2)
                )
                return res
            except _ELIGIBLE_FALLBACK_ERRORS as primary_exc:
                self._breaker.record_eligible_failure(is_half_open_probe=is_probe)
                span.set_attribute("llm.fallback_used", True)
                span.set_attribute("llm.circuit_short_circuited", False)
                span.set_attribute("llm.primary_error_type", primary_exc.__class__.__name__)
                span.set_attribute("llm.circuit_state_after", self._breaker.state.value)
                logger.warning(
                    "Primary provider '%s' failed structured generation (%s); falling back to '%s'.",
                    self._primary.provider_name,
                    primary_exc.__class__.__name__,
                    self._fallback.provider_name,
                )
                try:
                    fb_res = await self._fallback.generate_structured(
                        messages, schema, config=config, max_retries=max_retries
                    )
                    span.set_attribute(
                        "llm.duration_ms", round((perf_counter() - start) * 1000.0, 2)
                    )
                    return fb_res
                except _ELIGIBLE_FALLBACK_ERRORS as fb_exc:
                    span.set_attribute(
                        "llm.duration_ms", round((perf_counter() - start) * 1000.0, 2)
                    )
                    mark_span_error(
                        span,
                        code="llm_provider_unavailable",
                        message=(
                            f"Primary '{self._primary.provider_name}' and fallback "
                            f"'{self._fallback.provider_name}' unavailable."
                        ),
                        error_type="LLMProviderUnavailableError",
                    )
                    raise LLMProviderUnavailableError(
                        f"Primary '{self._primary.provider_name}' ({primary_exc.__class__.__name__}) "
                        f"and fallback '{self._fallback.provider_name}' ({fb_exc.__class__.__name__}) "
                        "are both unavailable."
                    ) from fb_exc
            except BaseException:
                self._breaker.release_probe_without_tripping(is_half_open_probe=is_probe)
                raise

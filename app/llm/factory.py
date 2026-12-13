from __future__ import annotations

from app.core.config import settings
from app.llm.base import LLMProvider
from app.llm.circuit_breaker import CircuitBreakerConfig, get_circuit_breaker
from app.llm.exceptions import LLMConfigurationError
from app.llm.fallback_provider import FallbackLLMProvider
from app.llm.groq_provider import GroqLLMProvider
from app.llm.ollama_provider import OllamaLLMProvider


def _build_single_provider(
    selected: str,
    *,
    model: str | None = None,
    base_url: str | None = None,
    timeout_seconds: float | None = None,
    api_key: str | None = None,
    connect_timeout_seconds: float | None = None,
) -> LLMProvider:
    if not selected:
        raise LLMConfigurationError("LLM_PROVIDER must not be empty.")

    if selected == "ollama":
        return OllamaLLMProvider(
            base_url=base_url,
            model_name=model,
            timeout_seconds=timeout_seconds,
        )

    if selected == "groq":
        return GroqLLMProvider(
            api_key=api_key,
            base_url=base_url,
            model_name=model,
            timeout_seconds=timeout_seconds,
            connect_timeout_seconds=connect_timeout_seconds,
        )

    raise LLMConfigurationError(
        f"Unsupported LLM_PROVIDER '{selected}'. Supported providers: ollama, groq."
    )


def create_llm_provider(
    *,
    provider: str | None = None,
    fallback_provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout_seconds: float | None = None,
    api_key: str | None = None,
    connect_timeout_seconds: float | None = None,
) -> LLMProvider:
    """Construct the configured LLMProvider instance, optionally wrapped with FallbackLLMProvider."""
    selected = (provider if provider is not None else settings.LLM_PROVIDER).strip().lower()
    primary = _build_single_provider(
        selected,
        model=model,
        base_url=base_url,
        timeout_seconds=timeout_seconds,
        api_key=api_key,
        connect_timeout_seconds=connect_timeout_seconds,
    )

    selected_fallback = (
        (
            fallback_provider
            if fallback_provider is not None
            else settings.LLM_FALLBACK_PROVIDER
        )
        .strip()
        .lower()
    )
    if selected_fallback in ("", "none"):
        return primary
    if selected_fallback == selected:
        raise LLMConfigurationError(
            "LLM_FALLBACK_PROVIDER must differ from LLM_PROVIDER."
        )

    fallback = _build_single_provider(selected_fallback)
    breaker = get_circuit_breaker(
        f"{primary.provider_name}:{primary.model_name}->{fallback.provider_name}:{fallback.model_name}",
        config=CircuitBreakerConfig(
            failure_threshold=settings.LLM_CIRCUIT_BREAKER_FAILURE_THRESHOLD,
            cooldown_seconds=settings.LLM_CIRCUIT_BREAKER_COOLDOWN_SECONDS,
            half_open_max_probes=settings.LLM_CIRCUIT_BREAKER_HALF_OPEN_MAX_PROBES,
        ),
    )
    return FallbackLLMProvider(
        primary=primary,
        fallback=fallback,
        circuit_breaker=breaker,
    )


def get_llm_provider() -> LLMProvider:
    """FastAPI dependency returning the configured LLMProvider."""
    return create_llm_provider()

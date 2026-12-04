from __future__ import annotations

from app.core.config import settings
from app.llm.base import LLMProvider
from app.llm.exceptions import LLMConfigurationError
from app.llm.ollama_provider import OllamaLLMProvider


def create_llm_provider(
    *,
    provider: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    timeout_seconds: float | None = None,
) -> LLMProvider:
    """Construct the configured LLMProvider instance (extensible for future providers)."""
    selected = (provider if provider is not None else settings.LLM_PROVIDER).strip().lower()
    if not selected:
        raise LLMConfigurationError("LLM_PROVIDER must not be empty.")

    if selected == "ollama":
        return OllamaLLMProvider(
            base_url=base_url,
            model_name=model,
            timeout_seconds=timeout_seconds,
        )

    raise LLMConfigurationError(
        f"Unsupported LLM_PROVIDER '{selected}'. Supported providers: ollama."
    )


def get_llm_provider() -> LLMProvider:
    """FastAPI dependency returning the configured LLMProvider."""
    return create_llm_provider()

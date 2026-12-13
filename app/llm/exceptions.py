from __future__ import annotations


class LLMProviderError(Exception):
    """Base exception for all normalized LLM runtime and provider errors."""

    error_code: str = "llm_provider_error"

    def __init__(self, message: str, *, error_code: str | None = None) -> None:
        self.message = message
        if error_code is not None:
            self.error_code = error_code
        super().__init__(message)


class LLMConfigurationError(LLMProviderError):
    """Raised when LLM runtime settings or provider selection are invalid."""

    error_code = "llm_configuration_error"


class LLMProviderUnavailableError(LLMProviderError):
    """Raised when the configured LLM provider cannot be reached or returns 5xx."""

    error_code = "llm_provider_unavailable"


class LLMRateLimitError(LLMProviderUnavailableError):
    """Raised when the configured LLM provider rejects a request due to rate limits (HTTP 429)."""

    error_code = "llm_rate_limit_error"

    def __init__(
        self,
        message: str,
        *,
        retry_after_seconds: float | None = None,
        http_status: int = 429,
        retry_count: int = 0,
        error_code: str | None = None,
    ) -> None:
        self.retry_after_seconds = retry_after_seconds
        self.http_status = http_status
        self.retry_count = retry_count
        super().__init__(message, error_code=error_code)


class LLMAuthenticationError(LLMProviderError):
    """Raised when the configured LLM provider rejects credentials (HTTP 401/403)."""

    error_code = "llm_authentication_error"


class LLMModelNotFoundError(LLMProviderError):
    """Raised when the requested LLM model is not installed or unavailable."""

    error_code = "llm_model_not_found"


class LLMTimeoutError(LLMProviderError):
    """Raised when an LLM inference request exceeds its configured timeout."""

    error_code = "llm_timeout"


class LLMInvalidResponseError(LLMProviderError):
    """Raised when an LLM provider returns malformed, empty, or unexpected output."""

    error_code = "llm_invalid_response"


class LLMStructuredOutputError(LLMProviderError):
    """Raised when structured JSON output fails parsing or Pydantic validation."""

    error_code = "llm_structured_output_error"

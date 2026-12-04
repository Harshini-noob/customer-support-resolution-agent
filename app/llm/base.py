from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from app.llm.schemas import (
    LLMGenerationConfig,
    LLMMessage,
    LLMRequest,
    LLMResponse,
    StructuredOutputResult,
)

SchemaT = TypeVar("SchemaT", bound=BaseModel)


@runtime_checkable
class LLMProvider(Protocol):
    """Provider-neutral asynchronous protocol for LLM text and structured inference."""

    @property
    def provider_name(self) -> str:
        """Identifier of the provider backend (e.g. 'ollama', 'groq')."""
        ...

    @property
    def model_name(self) -> str:
        """Identifier of the configured model."""
        ...

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Generate a text response from provider-neutral messages and config."""
        ...

    async def generate_structured(
        self,
        messages: Sequence[LLMMessage],
        schema: type[SchemaT],
        *,
        config: LLMGenerationConfig | None = None,
        max_retries: int | None = None,
    ) -> StructuredOutputResult[SchemaT]:
        """Generate and validate structured JSON output against a Pydantic schema."""
        ...

from __future__ import annotations

from enum import StrEnum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SchemaT = TypeVar("SchemaT", bound=BaseModel)


class LLMMessageRole(StrEnum):
    """Provider-neutral chat message roles."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class LLMToolDefinition(BaseModel):
    """Provider-neutral tool definition exposed to an LLM."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=128)
    description: str = Field(min_length=1, max_length=1024)
    parameters: dict[str, Any] = Field(default_factory=dict)


class LLMToolCall(BaseModel):
    """Provider-neutral tool invocation requested by an LLM."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str | None = None
    name: str = Field(min_length=1, max_length=128)
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMMessage(BaseModel):
    """Single chat message sent to an LLM provider."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: LLMMessageRole
    content: str = ""
    tool_calls: list[LLMToolCall] | None = None
    tool_name: str | None = None
    tool_call_id: str | None = None

    @model_validator(mode="after")
    def _validate_role_payload(self) -> LLMMessage:
        has_text = bool(self.content.strip())
        has_calls = bool(self.tool_calls)
        if self.role in (LLMMessageRole.SYSTEM, LLMMessageRole.USER) and not has_text:
            raise ValueError(f"{self.role.value} message content must not be empty.")
        if self.role == LLMMessageRole.ASSISTANT and not (has_text or has_calls):
            raise ValueError(
                "assistant message must contain either content or tool_calls."
            )
        if self.role == LLMMessageRole.TOOL and not has_text:
            raise ValueError("tool message content must not be empty.")
        return self


class LLMGenerationConfig(BaseModel):
    """Provider-neutral generation parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=512, ge=1, le=8192)
    top_p: float | None = Field(default=None, gt=0.0, le=1.0)
    stop: list[str] | None = None
    timeout_seconds: float | None = Field(default=None, gt=0.0, le=600.0)
    keep_alive: str | int | None = None


class LLMRequest(BaseModel):
    """Provider-neutral inference request."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    messages: list[LLMMessage] = Field(min_length=1)
    config: LLMGenerationConfig = Field(default_factory=LLMGenerationConfig)
    response_format: dict[str, Any] | None = None
    tools: list[LLMToolDefinition] | None = None


class LLMTokenUsage(BaseModel):
    """Normalized token usage counts when reported by a provider."""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None


class LLMResponse(BaseModel):
    """Provider-neutral text and/or tool-call inference response."""

    model_config = ConfigDict(frozen=True)

    content: str = ""
    tool_calls: list[LLMToolCall] = Field(default_factory=list)
    model: str
    provider: str
    finish_reason: str | None = None
    usage: LLMTokenUsage | None = None


class StructuredOutputResult(BaseModel, Generic[SchemaT]):
    """Validated structured output paired with bounded-retry metadata."""

    model_config = ConfigDict(frozen=True)

    parsed: SchemaT
    raw_content: str
    model: str
    provider: str
    attempts: int
    usage: LLMTokenUsage | None = None

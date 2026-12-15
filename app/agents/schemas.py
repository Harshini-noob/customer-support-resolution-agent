from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.llm.schemas import LLMMessage, LLMMessageRole
from app.tools.schemas import ToolStatus

INVESTIGATION_TOOL_ALLOWLIST: frozenset[str] = frozenset(
    {
        "get_customer_profile",
        "get_customer_orders",
        "get_order_details",
        "investigate_customer",
    }
)


class AgentStatus(StrEnum):
    """Execution outcome of an agent run."""

    COMPLETED = "completed"
    PARTIAL = "partial"
    NEEDS_CLARIFICATION = "needs_clarification"
    FAILED = "failed"
    MAX_ROUNDS_REACHED = "max_rounds_reached"
    ESCALATED = "escalated"


class AgentErrorCode(StrEnum):
    """Normalized error codes for agent execution failures."""

    MISSING_TRUSTED_CONTEXT = "missing_trusted_context"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    MALFORMED_TOOL_CALL = "malformed_tool_call"
    UNKNOWN_TOOL = "unknown_tool"
    TOOL_VALIDATION_FAILURE = "tool_validation_failure"
    TOOL_EXECUTION_FAILURE = "tool_execution_failure"
    MAXIMUM_ROUNDS_REACHED = "maximum_rounds_reached"
    MODEL_RESPONSE_FAILURE = "model_response_failure"


class AgentError(BaseModel):
    """Safe structured agent error without internal exception details."""

    model_config = ConfigDict(frozen=True)

    code: AgentErrorCode
    message: str


class ToolInvocationAudit(BaseModel):
    """Auditable record of a single tool call attempted during investigation."""

    model_config = ConfigDict(frozen=True)

    round_number: int
    tool_name: str
    arguments: dict[str, Any]
    status: ToolStatus
    summary: str
    error_code: str | None = None


class InvestigationAgentConfig(BaseModel):
    """Bounded execution configuration for InvestigationAgent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_rounds: int = Field(default=4, ge=1, le=10)
    max_tool_calls: int = Field(default=6, ge=1, le=20)
    max_invalid_tool_calls: int = Field(default=2, ge=1, le=10)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    max_tokens: int = Field(default=256, ge=64, le=4096)
    timeout_seconds: float | None = Field(default=None, gt=0.0, le=600.0)
    keep_alive: str | int | None = None
    deterministic_fast_path_enabled: bool = True


class InvestigationAgentRequest(BaseModel):
    """Validated customer support request for InvestigationAgent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    customer_request: str = Field(min_length=1, max_length=2000)
    order_id: int | None = Field(default=None, gt=0)
    conversation_history: list[LLMMessage] = Field(default_factory=list, max_length=20)

    @field_validator("customer_request")
    @classmethod
    def _clean_request(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("customer_request must not be empty.")
        return cleaned

    @field_validator("conversation_history")
    @classmethod
    def _validate_history_roles(cls, history: list[LLMMessage]) -> list[LLMMessage]:
        for msg in history:
            if msg.role not in (LLMMessageRole.USER, LLMMessageRole.ASSISTANT):
                raise ValueError(
                    "conversation_history may only contain user and assistant messages."
                )
            if msg.tool_calls:
                raise ValueError(
                    "conversation_history cannot inject pre-populated tool_calls."
                )
        return history


class InvestigationAgentResult(BaseModel):
    """Structured, grounded output returned by InvestigationAgent."""

    model_config = ConfigDict(frozen=True)

    customer_id: int
    original_request: str
    status: AgentStatus
    investigation_summary: str
    verified_facts: list[str]
    tools_invoked: list[str]
    evidence_references: list[ToolInvocationAudit]
    customer_facing_response: str
    needs_escalation: bool = False
    error: AgentError | None = None

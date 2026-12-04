from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, TypedDict

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.agents.policy_agent_schemas import PolicyAgentResult
from app.agents.resolution_agent_schemas import ResolutionAgentResult
from app.agents.schemas import InvestigationAgentResult
from app.db.models.enums import PolicyCategory
from app.schemas.refund import RefundItemRequest


class WorkflowStage(StrEnum):
    """Execution stages in the ResolveAI support resolution graph."""

    INVESTIGATION = "investigation"
    POLICY = "policy"
    RESOLUTION = "resolution"
    ESCALATION = "escalation"
    COMPLETED = "completed"
    FAILED = "failed"


class WorkflowStatus(StrEnum):
    """Overall status of a support workflow execution."""

    RUNNING = "running"
    COMPLETED = "completed"
    ESCALATED = "escalated"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class WorkflowRoute(StrEnum):
    """Explicit conditional routing targets between LangGraph nodes."""

    POLICY = "policy"
    RESOLUTION = "resolution"
    RETRY_INVESTIGATION = "retry_investigation"
    RETRY_POLICY = "retry_policy"
    ESCALATE = "escalate"
    FAIL = "fail"
    END = "end"


class WorkflowErrorCode(StrEnum):
    """Normalized workflow-level error codes."""

    MISSING_TRUSTED_CONTEXT = "missing_trusted_context"
    OWNERSHIP_MISMATCH = "ownership_mismatch"
    INVESTIGATION_FAILED = "investigation_failed"
    POLICY_FAILED = "policy_failed"
    RESOLUTION_FAILED = "resolution_failed"
    MAX_RETRIES_EXCEEDED = "max_retries_exceeded"
    INVALID_THREAD_STATE = "invalid_thread_state"
    CHECKPOINT_ERROR = "checkpoint_error"


class WorkflowErrorRecord(BaseModel):
    """Normalized error record persisted in workflow state."""

    model_config = ConfigDict(frozen=True)

    stage: WorkflowStage
    code: str
    message: str
    retryable: bool = False
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class WorkflowConfig(BaseModel):
    """Bounded retry and execution limits for the LangGraph workflow."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_investigation_retries: int = Field(default=1, ge=0, le=3)
    max_policy_retries: int = Field(default=1, ge=0, le=3)
    max_graph_steps: int = Field(default=15, ge=5, le=50)


class WorkflowStartRequest(BaseModel):
    """Validated input for starting a customer support workflow."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    customer_request: str = Field(min_length=1, max_length=2000)
    order_id: int | None = Field(default=None, gt=0)
    selected_refund_items: list[RefundItemRequest] = Field(
        default_factory=list, max_length=100
    )
    requested_policy_categories: list[PolicyCategory] = Field(
        default_factory=list, max_length=5
    )

    @field_validator("customer_request")
    @classmethod
    def _clean_request(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("customer_request must not be empty.")
        return cleaned


class SupportWorkflowState(TypedDict, total=False):
    """LangGraph typed state persisted in checkpoints.

    Security: TrustedCustomerContext and private auth tokens are NEVER
    serialized into this state; only the server-assigned integer customer_id
    is stored, while TrustedCustomerContext is supplied per invocation via
    RunnableConfig.
    """

    thread_id: str
    customer_id: int
    customer_request: str
    order_id: int | None
    selected_refund_items: list[dict[str, int]]
    requested_policy_categories: list[str]
    investigation_result: dict[str, Any] | None
    policy_result: dict[str, Any] | None
    resolution_result: dict[str, Any] | None
    current_stage: str
    workflow_status: str
    investigation_attempts: int
    policy_attempts: int
    resolution_attempts: int
    node_sequence: list[str]
    errors: list[dict[str, Any]]
    escalation_reason: str | None
    started_at: str
    updated_at: str
    completion_metadata: dict[str, Any]


class WorkflowExecutionResult(BaseModel):
    """Service-layer response summarizing a started or resumed workflow."""

    model_config = ConfigDict(frozen=True)

    thread_id: str
    customer_id: int
    resumed: bool
    current_stage: WorkflowStage
    workflow_status: WorkflowStatus
    investigation_attempts: int
    policy_attempts: int
    resolution_attempts: int
    node_sequence: list[str]
    investigation_result: InvestigationAgentResult | None = None
    policy_result: PolicyAgentResult | None = None
    resolution_result: ResolutionAgentResult | None = None
    errors: list[WorkflowErrorRecord] = Field(default_factory=list)
    escalation_reason: str | None = None
    started_at: str
    updated_at: str
    completion_metadata: dict[str, Any] = Field(default_factory=dict)

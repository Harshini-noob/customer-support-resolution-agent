from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class AgentType(StrEnum):
    """Supported ResolveAI agent types for evaluation."""

    INVESTIGATION = "investigation"
    POLICY = "policy"
    RESOLUTION = "resolution"


class EvaluationOutcomeStatus(StrEnum):
    """Outcome of evaluating a single scenario for an agent."""

    PASS = "pass"
    PARTIAL = "partial"
    FAIL = "fail"
    ERROR = "error"


class MetricResult(BaseModel):
    """Single deterministic metric score."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1, max_length=128)
    value: float = Field(ge=0.0)
    numerator: int | None = Field(default=None, ge=0)
    denominator: int | None = Field(default=None, ge=0)
    details: str | None = None


class EvaluationError(BaseModel):
    """Safe evaluation error record (never contains prompts or secrets)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str = Field(min_length=1)
    stage: str = Field(min_length=1)
    error_type: str = Field(min_length=1)
    message: str = Field(min_length=1, max_length=1000)


class AgentEvaluationResult(BaseModel):
    """Deterministic evaluation result for one scenario and one agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str = Field(min_length=1)
    agent_type: AgentType
    status: EvaluationOutcomeStatus
    metrics: dict[str, MetricResult] = Field(default_factory=dict)
    critical_violations: list[str] = Field(default_factory=list)
    errors: list[EvaluationError] = Field(default_factory=list)
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    llm_call_count: int | None = Field(default=None, ge=0)
    fast_path_used: bool | None = None
    fast_path_type: str | None = None
    embedding_cache_hits: int | None = Field(default=None, ge=0)
    embedding_cache_misses: int | None = Field(default=None, ge=0)
    duration_ms: float | None = Field(default=None, ge=0.0)


class EvaluationRunSummary(BaseModel):
    """Aggregate summary across an evaluation run for a specific agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_version: str = Field(min_length=1)
    agent_type: AgentType
    total_scenarios: int = Field(ge=0)
    evaluated_scenarios: int = Field(ge=0)
    passed_scenarios: int = Field(ge=0)
    partial_scenarios: int = Field(ge=0)
    failed_scenarios: int = Field(ge=0)
    skipped_scenarios: int = Field(ge=0)
    critical_violation_count: int = Field(ge=0)
    aggregate_metrics: dict[str, float] = Field(default_factory=dict)
    results: list[AgentEvaluationResult] = Field(default_factory=list)

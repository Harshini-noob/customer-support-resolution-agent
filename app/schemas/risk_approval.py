from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field

from app.db.models.enums import ApprovalStatus, ResolutionType

_REVIEWER_CONTEXT_TOKEN: Final[object] = object()


class RiskLevel(StrEnum):
    """Deterministic risk classification for a resolution proposal."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class RiskReasonCode(StrEnum):
    """Deterministic reason codes explaining risk classification."""

    ELIGIBLE_LOW_RISK = "eligible_low_risk"
    AMOUNT_ABOVE_AUTO_THRESHOLD = "amount_above_auto_threshold"
    AMOUNT_ABOVE_MANDATORY_THRESHOLD = "amount_above_mandatory_threshold"
    UNSUPPORTED_AUTO_ACTION_TYPE = "unsupported_auto_action_type"
    REPLACEMENT_REQUIRES_APPROVAL = "replacement_requires_approval"
    POLICY_CONFLICT = "policy_conflict"
    POLICY_EXCEPTION = "policy_exception"
    POLICY_UNDETERMINED = "policy_undetermined"
    INCOMPLETE_EVIDENCE = "incomplete_evidence"
    OWNERSHIP_MISMATCH = "ownership_mismatch"
    BUSINESS_VALIDATION_FAILED = "business_validation_failed"
    INVALID_OR_MISSING_CONFIG = "invalid_or_missing_config"
    UNKNOWN_RESOLUTION_TYPE = "unknown_resolution_type"
    NO_EXTERNAL_EXECUTION_REQUIRED = "no_external_execution_required"


class RiskAssessmentResult(BaseModel):
    """Deterministic risk assessment independent of LLM risk labels."""

    model_config = ConfigDict(frozen=True)

    risk_level: RiskLevel
    reason_codes: list[RiskReasonCode]
    risk_factors: list[str]
    automatic_execution_allowed: bool
    human_approval_required: bool
    explanation: str


class ApprovalPolicyConfig(BaseModel):
    """Server-side configuration for risk-based approval policies."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    auto_refund_max_minor: int = Field(ge=0)
    mandatory_approval_refund_minor: int = Field(ge=0)
    allowed_auto_resolution_types: list[ResolutionType] = Field(default_factory=list)
    approval_expiry_hours: int = Field(default=24, ge=1, le=720)
    enforce_separation_of_duties: bool = True


class ApprovalPolicyDecision(BaseModel):
    """Policy evaluation output for whether automation is permitted."""

    model_config = ConfigDict(frozen=True)

    config_valid: bool
    action_type_auto_allowed: bool
    within_auto_refund_threshold: bool
    exceeds_mandatory_approval_threshold: bool
    reasons: list[str] = Field(default_factory=list)


@dataclass(frozen=True, slots=True)
class TrustedReviewerContext:
    """Server-side authenticated reviewer identity (never from LLM or request body)."""

    reviewer_id: str
    auth_source: str
    role: str = "support_supervisor"
    _is_authenticated: bool = field(default=False, repr=False)
    _token: object = field(default=None, repr=False, compare=False)

    @property
    def is_authenticated(self) -> bool:
        return (
            self._is_authenticated is True
            and self._token is _REVIEWER_CONTEXT_TOKEN
            and isinstance(self.reviewer_id, str)
            and bool(self.reviewer_id.strip())
            and isinstance(self.auth_source, str)
            and bool(self.auth_source.strip())
        )


def create_trusted_reviewer_context(
    reviewer_id: str,
    *,
    auth_source: str,
    authenticated: bool,
    role: str = "support_supervisor",
) -> TrustedReviewerContext:
    """Trusted server-side factory for TrustedReviewerContext."""
    if not isinstance(reviewer_id, str) or not reviewer_id.strip():
        raise ValueError("reviewer_id must be a non-empty string.")
    if not isinstance(auth_source, str) or not auth_source.strip():
        raise ValueError("auth_source must be a non-empty string.")
    if not isinstance(authenticated, bool):
        raise ValueError("authenticated must be a boolean.")
    return TrustedReviewerContext(
        reviewer_id=reviewer_id.strip(),
        auth_source=auth_source.strip(),
        role=role.strip() or "support_supervisor",
        _is_authenticated=authenticated,
        _token=_REVIEWER_CONTEXT_TOKEN if authenticated else None,
    )


class ApprovalRequestRecord(BaseModel):
    """Serializable view of a persisted human-approval request."""

    model_config = ConfigDict(frozen=True, from_attributes=True)

    approval_id: str
    workflow_id: str
    customer_id: int
    proposal_fingerprint: str
    resolution_type: str
    amount_minor: int | None = None
    currency: str | None = None
    risk_level: str
    risk_assessment_json: dict[str, Any]
    status: ApprovalStatus
    requester_id: str | None = None
    reviewer_id: str | None = None
    reviewer_decision: str | None = None
    reviewer_comments: str | None = None
    decided_at: datetime | None = None
    expires_at: datetime
    consumed_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class VerificationOutcomeStatus(StrEnum):
    """Normalized external execution verification outcome."""

    SUCCEEDED = "succeeded"
    PENDING = "pending"
    FAILED = "failed"
    UNKNOWN = "unknown"


class OutcomeVerificationResult(BaseModel):
    """Normalized verification result from payment/shipping provider status lookup."""

    model_config = ConfigDict(frozen=True)

    status: VerificationOutcomeStatus
    provider_reference: str | None = None
    payment_id: int | None = None
    amount_minor: int | None = None
    currency: str | None = None
    confirmed: bool
    message: str
    verified_at: datetime


class RefundAllocationExecutionItem(BaseModel):
    """Execution outcome for a single FIFO payment allocation leg."""

    model_config = ConfigDict(frozen=True)

    payment_id: int
    provider_reference: str | None = None
    idempotency_key: str
    amount_minor: int
    currency: str
    verification_status: VerificationOutcomeStatus
    executed: bool
    idempotent_replay: bool = False
    message: str


class SafeExecutionResult(BaseModel):
    """Result of a safe, idempotent, authorized execution attempt."""

    model_config = ConfigDict(frozen=True)

    executed: bool
    verification_status: VerificationOutcomeStatus
    action_type: ResolutionType
    idempotency_key: str
    provider_reference: str | None = None
    payment_id: int | None = None
    amount_minor: int | None = None
    currency: str | None = None
    idempotent_replay: bool = False
    message: str
    allocations: list[RefundAllocationExecutionItem] = Field(default_factory=list)


class AuditEventRecord(BaseModel):
    """Serializable view of an append-only audit trail entry."""

    model_config = ConfigDict(frozen=True, from_attributes=True)

    event_id: str
    workflow_id: str
    customer_id: int
    event_type: str
    actor_type: str
    actor_id: str | None = None
    proposal_fingerprint: str | None = None
    metadata_json: dict[str, Any]
    created_at: datetime

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.agents.policy_agent_schemas import PolicyAgentResult, PolicyCitation
from app.agents.schemas import InvestigationAgentResult, ToolInvocationAudit
from app.schemas.refund import RefundItemRequest, RefundProposal
from app.schemas.return_eligibility import ReturnEligibilityResult


class ResolutionType(StrEnum):
    """Supported customer support resolution proposal types."""

    REFUND = "refund"
    REPLACEMENT = "replacement"
    CANCELLATION = "cancellation"
    RETURN_REJECTION = "return_rejection"
    REQUEST_INFORMATION = "request_information"
    ESCALATION = "escalation"
    NO_ACTION = "no_action"


class ResolutionStatus(StrEnum):
    """Validation and lifecycle status of a ResolutionAgentResult."""

    PROPOSED = "proposed"
    VALIDATED = "validated"
    NEEDS_INFORMATION = "needs_information"
    UNDETERMINED = "undetermined"
    REQUIRES_HUMAN_REVIEW = "requires_human_review"
    REJECTED = "rejected"
    FAILED = "failed"


class ResolutionErrorCode(StrEnum):
    """Normalized error codes for ResolutionAgent."""

    INVALID_INPUT = "invalid_input"
    MISSING_TRUSTED_CONTEXT = "missing_trusted_context"
    CUSTOMER_REQUEST_MISMATCH = "customer_request_mismatch"
    INVESTIGATION_FAILED = "investigation_failed"
    POLICY_FAILED = "policy_failed"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    MALFORMED_STRUCTURED_OUTPUT = "malformed_structured_output"
    INVALID_CITATION = "invalid_citation"
    INVALID_FACT = "invalid_fact"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    POLICY_CONFLICT = "policy_conflict"
    DETERMINISTIC_VALIDATION_FAILED = "deterministic_validation_failed"
    UNSUPPORTED_RESOLUTION = "unsupported_resolution"
    INTERNAL_SERVICE_ERROR = "internal_service_error"


class ResolutionAgentError(BaseModel):
    """Safe structured error payload for ResolutionAgent."""

    model_config = ConfigDict(frozen=True)

    code: ResolutionErrorCode
    message: str


class ResolutionAgentConfig(BaseModel):
    """Bounded LLM configuration for ResolutionAgent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    max_tokens: int = Field(default=1024, ge=128, le=4096)
    structured_max_retries: int = Field(default=2, ge=0, le=5)


class ResolutionAgentRequest(BaseModel):
    """Validated input to ResolutionAgent (no auth tokens or gateway credentials)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    customer_request: str = Field(min_length=1, max_length=2000)
    investigation_result: InvestigationAgentResult
    policy_result: PolicyAgentResult
    order_id: int | None = Field(default=None, gt=0)
    selected_refund_items: list[RefundItemRequest] = Field(
        default_factory=list, max_length=100
    )
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("customer_request")
    @classmethod
    def _clean_request(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("customer_request must not be empty.")
        return cleaned


class DeterministicValidationRecord(BaseModel):
    """Outcome of a deterministic T3 service or consistency check."""

    model_config = ConfigDict(frozen=True)

    validator_name: str
    passed: bool
    reason_code: str
    message: str
    eligibility_result: ReturnEligibilityResult | None = None
    refund_proposal: RefundProposal | None = None


class ResolutionProposal(BaseModel):
    """Non-executed, unapproved resolution proposal."""

    model_config = ConfigDict(frozen=True)

    resolution_type: ResolutionType
    proposed_action: str
    explanation: str
    supporting_facts: list[str] = Field(default_factory=list)
    supporting_citations: list[PolicyCitation] = Field(default_factory=list)
    applicable_policy_ids: list[str] = Field(default_factory=list)
    applicable_policy_versions: list[str] = Field(default_factory=list)
    required_conditions: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    estimated_refund_minor: int | None = None
    currency: str | None = None
    validation_status: ResolutionStatus
    human_review_recommended: bool
    rejection_or_escalation_reason: str | None = None
    executed: bool = False
    approved: bool = False


class ResolutionAgentResult(BaseModel):
    """Normalized output returned by ResolutionAgent."""

    model_config = ConfigDict(frozen=True)

    customer_id: int
    order_id: int | None = None
    status: ResolutionStatus
    proposal: ResolutionProposal | None = None
    deterministic_validations: list[DeterministicValidationRecord] = Field(
        default_factory=list
    )
    supporting_evidence_references: list[ToolInvocationAudit] = Field(
        default_factory=list
    )
    human_review_recommended: bool = True
    error: ResolutionAgentError | None = None
    audit_metadata: dict[str, Any] = Field(default_factory=dict)

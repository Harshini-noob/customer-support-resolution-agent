from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.agents.schemas import InvestigationAgentResult
from app.db.models.enums import PolicyCategory
from app.schemas.refund import PaymentAllocationItem
from app.schemas.return_eligibility import ReturnEligibilityResult
from app.schemas.policy import PolicyRetrievalStatus
from app.tools.schemas import PolicyEvidenceItem

POLICY_AGENT_TOOL_ALLOWLIST: frozenset[str] = frozenset(
    {"retrieve_policy_evidence"}
)


class PolicyEligibilityInterpretation(StrEnum):
    """Policy-level interpretation (not a deterministic eligibility decision)."""

    ELIGIBLE = "eligible"
    INELIGIBLE = "ineligible"
    CONDITIONAL = "conditional"
    UNDETERMINED = "undetermined"


class PolicyAgentStatus(StrEnum):
    """Overall outcome status of a PolicyAgent run."""

    ASSESSED = "assessed"
    UNDETERMINED = "undetermined"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    NO_RELEVANT_EVIDENCE = "no_relevant_evidence"
    RETRIEVAL_UNAVAILABLE = "retrieval_unavailable"
    FAILED = "failed"


class PolicyAgentErrorCode(StrEnum):
    """Normalized error codes for PolicyAgent."""

    INVALID_INPUT = "invalid_input"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    MALFORMED_STRUCTURED_OUTPUT = "malformed_structured_output"
    RETRIEVAL_UNAVAILABLE = "retrieval_unavailable"
    NO_RELEVANT_EVIDENCE = "no_relevant_evidence"
    INVALID_CITATION = "invalid_citation"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    MAXIMUM_RETRIEVAL_ATTEMPTS_REACHED = "maximum_retrieval_attempts_reached"
    UNALLOWLISTED_TOOL = "unallowlisted_tool"


class PolicyAgentError(BaseModel):
    """Safe structured error payload for PolicyAgent."""

    model_config = ConfigDict(frozen=True)

    code: PolicyAgentErrorCode
    message: str


class PolicyAgentConfig(BaseModel):
    """Bounded execution configuration for PolicyAgent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_retrieval_calls: int = Field(default=3, ge=1, le=5)
    max_evidence_per_call: int = Field(default=5, ge=1, le=20)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    max_tokens: int = Field(default=512, ge=128, le=4096)
    structured_max_retries: int = Field(default=2, ge=0, le=5)
    timeout_seconds: float | None = Field(default=None, gt=0.0, le=600.0)
    keep_alive: str | int | None = None
    deterministic_damaged_item_enabled: bool = True
    deterministic_indecision_enabled: bool = True


class RefundVerificationContext(BaseModel):
    """Trusted server-side payment and refund calculation context for POL-REF-001."""

    model_config = ConfigDict(frozen=True)

    order_id: int
    payment_verified: bool = False
    eligible_payment_statuses: list[str] = Field(
        default_factory=lambda: ["captured", "partially_refunded"]
    )
    observed_payment_statuses: list[str] = Field(default_factory=list)
    total_remaining_refundable_minor: int = 0
    requested_refund_minor: int | None = None
    currency: str | None = None
    fifo_allocations: list[PaymentAllocationItem] = Field(default_factory=list)
    calculation_succeeded: bool = False
    eligible: bool = False
    ineligible: bool = False
    failure_reason: str | None = None


class PolicyAgentRequest(BaseModel):
    """Input to PolicyAgent. Investigation findings are treated as untrusted input."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    customer_request: str = Field(min_length=1, max_length=2000)
    investigation_summary: str | None = Field(default=None, max_length=4000)
    investigation_result: InvestigationAgentResult | None = None
    verified_facts: list[str] = Field(default_factory=list, max_length=50)
    requested_categories: list[PolicyCategory] = Field(
        default_factory=list, max_length=5
    )
    max_evidence_per_call: int | None = Field(default=None, ge=1, le=20)
    return_eligibility: ReturnEligibilityResult | None = None
    refund_verification: RefundVerificationContext | None = None

    @field_validator("customer_request")
    @classmethod
    def _clean_request(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("customer_request must not be empty.")
        return cleaned

    @model_validator(mode="after")
    def _require_investigation_context(self) -> PolicyAgentRequest:
        has_summary = bool(
            self.investigation_summary and self.investigation_summary.strip()
        )
        has_result = self.investigation_result is not None
        has_facts = any(bool(f.strip()) for f in self.verified_facts)
        if not (has_summary or has_result or has_facts):
            raise ValueError(
                "At least one of investigation_summary, investigation_result, or "
                "verified_facts must be provided."
            )
        return self


class PolicyCitation(BaseModel):
    """Verified citation backed by an actual retrieved PolicyEvidenceItem."""

    model_config = ConfigDict(frozen=True)

    policy_id: str
    policy_title: str
    policy_version: str
    chunk_id: int
    section: str
    supporting_text: str
    source_path: str | None = None


class PolicyAssessment(BaseModel):
    """Structured policy assessment grounded in verified citations."""

    model_config = ConfigDict(frozen=True)

    policy_id: str
    applicable: bool
    relevant_conditions: list[str]
    supporting_evidence: list[str]
    contradicting_evidence: list[str] = Field(default_factory=list)
    eligibility_interpretation: PolicyEligibilityInterpretation
    explanation: str
    citations: list[PolicyCitation]


class PolicyRetrievalAudit(BaseModel):
    """Audit record for a single retrieve_policy_evidence tool invocation."""

    model_config = ConfigDict(frozen=True)

    query: str
    category: PolicyCategory | None = None
    retrieval_status: PolicyRetrievalStatus
    evidence_chunk_ids: list[int]
    evidence_policy_ids: list[str]
    error_code: str | None = None


class PolicyRetrievalSnapshot(BaseModel):
    """Reusable policy retrieval snapshot bound to a single workflow retry."""

    model_config = ConfigDict(frozen=True)

    evidence_items: list[PolicyEvidenceItem] = Field(default_factory=list)
    retrieval_audits: list[PolicyRetrievalAudit] = Field(default_factory=list)
    limit_reached: bool = False


class PolicyAgentResult(BaseModel):
    """Normalized, citation-verified output returned by PolicyAgent."""

    model_config = ConfigDict(frozen=True)

    status: PolicyAgentStatus
    assessments: list[PolicyAssessment] = Field(default_factory=list)
    supporting_citations: list[PolicyCitation] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    conflicting_evidence: list[str] = Field(default_factory=list)
    uncertainty_explanation: str | None = None
    human_review_recommended: bool = False
    error: PolicyAgentError | None = None
    retrieval_audits: list[PolicyRetrievalAudit] = Field(default_factory=list)

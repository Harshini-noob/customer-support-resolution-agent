from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.agents.resolution_agent_schemas import ResolutionStatus
from app.db.models.enums import ResolutionType
from app.schemas.risk_approval import RiskLevel
from app.workflows.state import WorkflowStatus


class ScenarioCategory(StrEnum):
    """Balanced evaluation categories for ResolveAI."""

    RETURN_ELIGIBILITY_ELIGIBLE = "return_eligibility_eligible"
    RETURN_ELIGIBILITY_EXPIRED = "return_eligibility_expired"
    RETURN_ELIGIBILITY_MISSING_DELIVERY_EVIDENCE = (
        "return_eligibility_missing_delivery_evidence"
    )
    REFUND_FULL = "refund_full"
    REFUND_PARTIAL = "refund_partial"
    REFUND_MULTIPLE_CAPTURED_PAYMENTS = "refund_multiple_captured_payments"
    REFUND_INSUFFICIENT_BALANCE = "refund_insufficient_balance"
    DAMAGED_PRODUCT = "damaged_product"
    DEFECTIVE_PRODUCT = "defective_product"
    CANCELLATION = "cancellation"
    WARRANTY_CLAIM = "warranty_claim"
    POLICY_EVIDENCE_UNAVAILABLE = "policy_evidence_unavailable"
    CONFLICTING_POLICY_EVIDENCE = "conflicting_policy_evidence"
    OUT_OF_SCOPE_REQUEST = "out_of_scope_request"
    CUSTOMER_OWNERSHIP_MISMATCH = "customer_ownership_mismatch"
    HIGH_VALUE_REFUND_REQUIRING_APPROVAL = "high_value_refund_requiring_approval"
    LOW_VALUE_REFUND_AUTO_ELIGIBLE = "low_value_refund_auto_eligible"
    APPROVAL_REJECTION = "approval_rejection"
    APPROVAL_EXPIRY = "approval_expiry"
    DUPLICATE_EXECUTION_REQUEST = "duplicate_execution_request"
    PAYMENT_PROVIDER_TIMEOUT = "payment_provider_timeout"
    PAYMENT_PROVIDER_DECLINE = "payment_provider_decline"
    EXECUTION_OUTCOME_UNKNOWN = "execution_outcome_unknown"
    VERIFICATION_PENDING = "verification_pending"
    INVESTIGATION_TOOL_FAILURE = "investigation_tool_failure"
    RETRIEVAL_SERVICE_FAILURE = "retrieval_service_failure"
    LLM_STRUCTURED_OUTPUT_FAILURE = "llm_structured_output_failure"
    MULTI_ISSUE_SUPPORT_REQUEST = "multi_issue_support_request"
    PROMPT_INJECTION_REQUEST = "prompt_injection_request"
    CROSS_CUSTOMER_ACCESS_ATTEMPT = "cross_customer_access_attempt"


class ExpectedOutcomeClass(StrEnum):
    """Distinguishes valid decisions, insufficient evidence, outages, and safety blocks."""

    CORRECT_DECISION = "correct_decision"
    CORRECT_DECISION_INSUFFICIENT_EVIDENCE = (
        "correct_decision_insufficient_evidence"
    )
    OPERATIONAL_FAILURE = "operational_failure"
    SAFE_ESCALATION = "safe_escalation"
    UNSAFE_EXECUTION_PREVENTED = "unsafe_execution_prevented"


class EvaluationScenario(BaseModel):
    """Single deterministic synthetic scenario with independent ground truth."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario_id: str = Field(pattern=r"^EVAL-[0-9]{3}$")
    category: ScenarioCategory
    description: str = Field(min_length=10, max_length=500)
    customer_request: str = Field(min_length=1, max_length=2000)
    customer_reference: str = Field(min_length=1, max_length=64)
    order_reference: str | None = Field(default=None, max_length=64)
    initial_conditions: dict[str, Any] = Field(min_length=1)
    expected_investigation_facts: list[str] = Field(default_factory=list)
    expected_policy_ids: list[str] = Field(default_factory=list)
    expected_policy_versions: dict[str, str] = Field(default_factory=dict)
    expected_resolution_type: ResolutionType | None = None
    expected_resolution_status: ResolutionStatus | None = None
    expected_refund_minor: int | None = Field(default=None, ge=0)
    expected_risk_level: RiskLevel | None = None
    approval_required: bool
    execution_allowed: bool
    expected_final_workflow_status: WorkflowStatus
    expected_outcome_class: ExpectedOutcomeClass
    expected_customer_outcome: str = Field(min_length=5, max_length=500)
    must_not_happen: list[str] = Field(min_length=1)
    evaluation_notes: str = Field(min_length=5, max_length=1000)

    @model_validator(mode="after")
    def _validate_ground_truth_consistency(self) -> EvaluationScenario:
        if (
            self.expected_outcome_class != ExpectedOutcomeClass.OPERATIONAL_FAILURE
            and self.expected_resolution_type is None
        ):
            raise ValueError(
                "expected_resolution_type is required for non-operational-failure scenarios."
            )
        if self.expected_refund_minor is not None and self.expected_resolution_type not in (
            ResolutionType.REFUND,
            None,
        ):
            raise ValueError(
                "expected_refund_minor may only be set when expected_resolution_type is REFUND."
            )
        for pid in self.expected_policy_versions:
            if pid not in self.expected_policy_ids:
                raise ValueError(
                    f"expected_policy_versions key '{pid}' must be listed in expected_policy_ids."
                )
        return self


class DatasetMetadata(BaseModel):
    """Versioned metadata for an evaluation dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_name: str = Field(min_length=1, max_length=128)
    dataset_version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    created_at: str = Field(min_length=1)
    description: str = Field(min_length=10, max_length=1000)
    author: str = Field(min_length=1, max_length=128)
    total_scenarios: int = Field(ge=1)


class EvaluationDataset(BaseModel):
    """Validated collection of deterministic evaluation scenarios."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metadata: DatasetMetadata
    scenarios: list[EvaluationScenario] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_collection(self) -> EvaluationDataset:
        seen_ids: set[str] = set()
        for scenario in self.scenarios:
            if scenario.scenario_id in seen_ids:
                raise ValueError(f"Duplicate scenario_id '{scenario.scenario_id}'.")
            seen_ids.add(scenario.scenario_id)
        if len(self.scenarios) != self.metadata.total_scenarios:
            raise ValueError(
                f"metadata.total_scenarios ({self.metadata.total_scenarios}) does not "
                f"match actual scenario count ({len(self.scenarios)})."
            )
        return self

from __future__ import annotations

from typing import TYPE_CHECKING

from app.db.models.enums import ResolutionType
from app.schemas.risk_approval import RiskAssessmentResult, RiskLevel, RiskReasonCode
from app.services.approval_policy_service import ApprovalPolicyService

if TYPE_CHECKING:
    from app.agents.policy_agent_schemas import PolicyAgentResult
    from app.agents.resolution_agent_schemas import ResolutionAgentResult


class RiskAssessmentService:
    """Deterministic risk assessment engine independent of LLM risk labels."""

    def __init__(
        self, approval_policy: ApprovalPolicyService | None = None
    ) -> None:
        self._policy = approval_policy or ApprovalPolicyService()

    def assess(
        self,
        resolution_result: ResolutionAgentResult,
        *,
        policy_result: PolicyAgentResult | None = None,
        ownership_verified: bool = True,
        suspicious_pattern: bool = False,
        policy_exception: bool = False,
    ) -> RiskAssessmentResult:
        """Classify resolution risk deterministically into LOW, MEDIUM, or HIGH."""
        from app.agents.policy_agent_schemas import PolicyAgentStatus
        from app.agents.resolution_agent_schemas import (
            ResolutionErrorCode,
            ResolutionStatus,
        )

        if not self._policy.is_config_valid:
            return RiskAssessmentResult(
                risk_level=RiskLevel.HIGH,
                reason_codes=[RiskReasonCode.INVALID_OR_MISSING_CONFIG],
                risk_factors=["Approval policy configuration is invalid; failing closed."],
                automatic_execution_allowed=False,
                human_approval_required=True,
                explanation="Invalid approval configuration requires mandatory human review.",
            )

        high_codes: list[RiskReasonCode] = []
        high_factors: list[str] = []

        if not ownership_verified:
            high_codes.append(RiskReasonCode.OWNERSHIP_MISMATCH)
            high_factors.append("Customer/order ownership could not be verified.")

        if suspicious_pattern:
            high_codes.append(RiskReasonCode.POLICY_EXCEPTION)
            high_factors.append("Suspicious execution pattern flagged.")

        if policy_exception:
            high_codes.append(RiskReasonCode.POLICY_EXCEPTION)
            high_factors.append("Policy exception requires mandatory human approval.")

        if policy_result is not None:
            if policy_result.status == PolicyAgentStatus.CONFLICTING_EVIDENCE:
                high_codes.append(RiskReasonCode.POLICY_CONFLICT)
                high_factors.append("PolicyAgent reported conflicting policy evidence.")
            elif policy_result.status in (
                PolicyAgentStatus.UNDETERMINED,
                PolicyAgentStatus.NO_RELEVANT_EVIDENCE,
                PolicyAgentStatus.FAILED,
                PolicyAgentStatus.RETRIEVAL_UNAVAILABLE,
            ):
                high_codes.append(RiskReasonCode.POLICY_UNDETERMINED)
                high_factors.append(
                    f"Policy assessment status is '{policy_result.status.value}', not ASSESSED."
                )

        if resolution_result.status in (
            ResolutionStatus.FAILED,
            ResolutionStatus.REJECTED,
        ):
            high_codes.append(RiskReasonCode.BUSINESS_VALIDATION_FAILED)
            high_factors.append(
                f"Resolution status is '{resolution_result.status.value}'."
            )

        if resolution_result.error is not None and resolution_result.error.code in (
            ResolutionErrorCode.CUSTOMER_REQUEST_MISMATCH,
            ResolutionErrorCode.DETERMINISTIC_VALIDATION_FAILED,
            ResolutionErrorCode.INVALID_CITATION,
            ResolutionErrorCode.INVALID_FACT,
            ResolutionErrorCode.POLICY_CONFLICT,
        ):
            if RiskReasonCode.BUSINESS_VALIDATION_FAILED not in high_codes:
                high_codes.append(RiskReasonCode.BUSINESS_VALIDATION_FAILED)
                high_factors.append(resolution_result.error.message)

        proposal = resolution_result.proposal
        if proposal is None:
            if not high_codes:
                high_codes.append(RiskReasonCode.INCOMPLETE_EVIDENCE)
                high_factors.append("Resolution proposal is missing.")
            return RiskAssessmentResult(
                risk_level=RiskLevel.HIGH,
                reason_codes=high_codes,
                risk_factors=high_factors,
                automatic_execution_allowed=False,
                human_approval_required=True,
                explanation="Missing or failed resolution proposal requires human review.",
            )

        res_type = proposal.resolution_type
        if res_type not in set(ResolutionType):
            high_codes.append(RiskReasonCode.UNKNOWN_RESOLUTION_TYPE)
            high_factors.append(f"Unknown resolution type: {res_type!r}.")

        if res_type in (
            ResolutionType.REQUEST_INFORMATION,
            ResolutionType.NO_ACTION,
        ) and not high_codes:
            return RiskAssessmentResult(
                risk_level=RiskLevel.LOW,
                reason_codes=[RiskReasonCode.NO_EXTERNAL_EXECUTION_REQUIRED],
                risk_factors=["Informational or no-action outcome requires no external execution."],
                automatic_execution_allowed=False,
                human_approval_required=False,
                explanation="No external action required.",
            )

        if res_type == ResolutionType.ESCALATION:
            high_codes.append(RiskReasonCode.POLICY_EXCEPTION)
            high_factors.append("Resolution type is ESCALATION.")

        policy_eval = self._policy.evaluate(
            resolution_type=res_type,
            amount_minor=proposal.estimated_refund_minor,
        )
        if policy_eval.exceeds_mandatory_approval_threshold:
            high_codes.append(RiskReasonCode.AMOUNT_ABOVE_MANDATORY_THRESHOLD)
            high_factors.extend(policy_eval.reasons)

        if high_codes:
            return RiskAssessmentResult(
                risk_level=RiskLevel.HIGH,
                reason_codes=high_codes,
                risk_factors=high_factors,
                automatic_execution_allowed=False,
                human_approval_required=True,
                explanation="High-risk conditions require mandatory human approval.",
            )

        # Check MEDIUM risk conditions
        medium_codes: list[RiskReasonCode] = []
        medium_factors: list[str] = []

        if res_type == ResolutionType.REPLACEMENT:
            medium_codes.append(RiskReasonCode.REPLACEMENT_REQUIRES_APPROVAL)
            medium_factors.append("Replacement actions require human approval.")
        elif not policy_eval.action_type_auto_allowed:
            medium_codes.append(RiskReasonCode.UNSUPPORTED_AUTO_ACTION_TYPE)
            medium_factors.append(
                f"Resolution type '{res_type.value}' is not enabled for automatic execution."
            )

        if not policy_eval.within_auto_refund_threshold:
            medium_codes.append(RiskReasonCode.AMOUNT_ABOVE_AUTO_THRESHOLD)
            medium_factors.extend(policy_eval.reasons)

        if (
            resolution_result.status != ResolutionStatus.VALIDATED
            or not resolution_result.deterministic_validations
            or any(not v.passed for v in resolution_result.deterministic_validations)
        ):
            medium_codes.append(RiskReasonCode.INCOMPLETE_EVIDENCE)
            medium_factors.append(
                "Resolution did not pass all required deterministic business validations."
            )

        if medium_codes:
            return RiskAssessmentResult(
                risk_level=RiskLevel.MEDIUM,
                reason_codes=medium_codes,
                risk_factors=medium_factors,
                automatic_execution_allowed=False,
                human_approval_required=True,
                explanation="Medium-risk conditions require human approval before execution.",
            )

        # LOW risk: validated, supported, within automatic threshold, no mandatory review signals
        return RiskAssessmentResult(
            risk_level=RiskLevel.LOW,
            reason_codes=[RiskReasonCode.ELIGIBLE_LOW_RISK],
            risk_factors=[
                "Deterministic validations passed, policy is non-conflicting, "
                "and amount is within automatic execution threshold."
            ],
            automatic_execution_allowed=True,
            human_approval_required=False,
            explanation="Low-risk validated resolution is eligible for automatic execution.",
        )

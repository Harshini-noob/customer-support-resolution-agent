from __future__ import annotations

from app.agents import (
    PolicyAgentResult,
    PolicyAgentStatus,
    ResolutionAgentError,
    ResolutionAgentResult,
    ResolutionErrorCode,
    ResolutionProposal,
    ResolutionStatus,
    ResolutionType,
)
from app.agents.resolution_agent_schemas import DeterministicValidationRecord
from app.schemas.risk_approval import (
    ApprovalPolicyConfig,
    RiskLevel,
    RiskReasonCode,
)
from app.services import ApprovalPolicyService, RiskAssessmentService


def _make_resolution(
    *,
    res_type: ResolutionType = ResolutionType.REFUND,
    status: ResolutionStatus = ResolutionStatus.VALIDATED,
    amount_minor: int | None = 25000,
    currency: str | None = "INR",
    passed_validation: bool = True,
    error: ResolutionAgentError | None = None,
) -> ResolutionAgentResult:
    return ResolutionAgentResult(
        customer_id=1,
        order_id=10,
        status=status,
        proposal=ResolutionProposal(
            resolution_type=res_type,
            proposed_action=f"Propose {res_type.value}",
            explanation="Deterministic check",
            estimated_refund_minor=amount_minor,
            currency=currency,
            validation_status=status,
            # LLM recommends no human review, which must NEVER override HIGH risk
            human_review_recommended=False,
            executed=False,
            approved=False,
        ),
        deterministic_validations=[
            DeterministicValidationRecord(
                validator_name="RefundCalculationService",
                passed=passed_validation,
                reason_code="proposed" if passed_validation else "failed",
                message="Checked",
            )
        ],
        human_review_recommended=False,
        error=error,
    )


def _policy_assessed() -> PolicyAgentResult:
    return PolicyAgentResult(status=PolicyAgentStatus.ASSESSED)


def test_low_risk_eligible_refund() -> None:
    policy_svc = ApprovalPolicyService(
        ApprovalPolicyConfig(
            auto_refund_max_minor=50000,
            mandatory_approval_refund_minor=200000,
            allowed_auto_resolution_types=[ResolutionType.REFUND],
        )
    )
    risk_svc = RiskAssessmentService(policy_svc)

    res = risk_svc.assess(
        _make_resolution(amount_minor=50000),
        policy_result=_policy_assessed(),
    )
    assert res.risk_level == RiskLevel.LOW
    assert res.automatic_execution_allowed is True
    assert res.human_approval_required is False
    assert RiskReasonCode.ELIGIBLE_LOW_RISK in res.reason_codes


def test_refund_thresholds_medium_and_high() -> None:
    policy_svc = ApprovalPolicyService(
        ApprovalPolicyConfig(
            auto_refund_max_minor=50000,
            mandatory_approval_refund_minor=200000,
            allowed_auto_resolution_types=[ResolutionType.REFUND],
        )
    )
    risk_svc = RiskAssessmentService(policy_svc)

    # Above auto threshold, within mandatory -> MEDIUM
    med = risk_svc.assess(
        _make_resolution(amount_minor=100000),
        policy_result=_policy_assessed(),
    )
    assert med.risk_level == RiskLevel.MEDIUM
    assert med.automatic_execution_allowed is False
    assert med.human_approval_required is True
    assert RiskReasonCode.AMOUNT_ABOVE_AUTO_THRESHOLD in med.reason_codes

    # Above mandatory threshold -> HIGH (cannot be downgraded by LLM human_review_recommended=False)
    high = risk_svc.assess(
        _make_resolution(amount_minor=250000),
        policy_result=_policy_assessed(),
    )
    assert high.risk_level == RiskLevel.HIGH
    assert high.automatic_execution_allowed is False
    assert high.human_approval_required is True
    assert RiskReasonCode.AMOUNT_ABOVE_MANDATORY_THRESHOLD in high.reason_codes


def test_replacement_policy_conflict_undetermined_and_failures() -> None:
    risk_svc = RiskAssessmentService(
        ApprovalPolicyService(
            ApprovalPolicyConfig(
                auto_refund_max_minor=50000,
                mandatory_approval_refund_minor=200000,
                allowed_auto_resolution_types=[
                    ResolutionType.REFUND,
                    ResolutionType.REPLACEMENT,  # Even if configured, replacement requires approval initially
                ],
            )
        )
    )

    # Replacement requires approval -> MEDIUM
    rep = risk_svc.assess(
        _make_resolution(res_type=ResolutionType.REPLACEMENT, amount_minor=None, currency=None),
        policy_result=_policy_assessed(),
    )
    assert rep.risk_level == RiskLevel.MEDIUM
    assert rep.automatic_execution_allowed is False
    assert rep.human_approval_required is True
    assert RiskReasonCode.REPLACEMENT_REQUIRES_APPROVAL in rep.reason_codes

    # Policy conflict -> HIGH
    conflict = risk_svc.assess(
        _make_resolution(amount_minor=1000),
        policy_result=PolicyAgentResult(status=PolicyAgentStatus.CONFLICTING_EVIDENCE),
    )
    assert conflict.risk_level == RiskLevel.HIGH
    assert conflict.automatic_execution_allowed is False
    assert RiskReasonCode.POLICY_CONFLICT in conflict.reason_codes

    # Undetermined policy -> HIGH, cannot auto-execute
    undet = risk_svc.assess(
        _make_resolution(amount_minor=1000),
        policy_result=PolicyAgentResult(status=PolicyAgentStatus.UNDETERMINED),
    )
    assert undet.risk_level == RiskLevel.HIGH
    assert undet.automatic_execution_allowed is False
    assert RiskReasonCode.POLICY_UNDETERMINED in undet.reason_codes

    # Incomplete deterministic validation -> MEDIUM, cannot auto-execute
    incomplete = risk_svc.assess(
        _make_resolution(
            amount_minor=1000, status=ResolutionStatus.PROPOSED, passed_validation=False
        ),
        policy_result=_policy_assessed(),
    )
    assert incomplete.automatic_execution_allowed is False
    assert incomplete.human_approval_required is True

    # Failed business validation -> HIGH
    failed = risk_svc.assess(
        _make_resolution(
            status=ResolutionStatus.REJECTED,
            passed_validation=False,
            error=ResolutionAgentError(
                code=ResolutionErrorCode.DETERMINISTIC_VALIDATION_FAILED,
                message="Exceeds balance",
            ),
        ),
        policy_result=_policy_assessed(),
    )
    assert failed.risk_level == RiskLevel.HIGH
    assert failed.automatic_execution_allowed is False
    assert RiskReasonCode.BUSINESS_VALIDATION_FAILED in failed.reason_codes


def test_invalid_approval_config_fails_closed() -> None:
    # auto_refund_max_minor > mandatory_approval_refund_minor is invalid -> fail closed HIGH
    bad_policy = ApprovalPolicyService(
        ApprovalPolicyConfig(
            auto_refund_max_minor=300000,
            mandatory_approval_refund_minor=100000,
            allowed_auto_resolution_types=[ResolutionType.REFUND],
        )
    )
    assert bad_policy.is_config_valid is False
    res = RiskAssessmentService(bad_policy).assess(
        _make_resolution(amount_minor=1000),
        policy_result=_policy_assessed(),
    )
    assert res.risk_level == RiskLevel.HIGH
    assert res.automatic_execution_allowed is False
    assert res.human_approval_required is True
    assert RiskReasonCode.INVALID_OR_MISSING_CONFIG in res.reason_codes

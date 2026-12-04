from __future__ import annotations

from app.db.models.enums import ResolutionType
from app.core.config import settings
from app.schemas.risk_approval import ApprovalPolicyConfig, ApprovalPolicyDecision


class ApprovalPolicyService:
    """Configuration-driven approval policy engine failing closed on invalid config."""

    def __init__(self, config: ApprovalPolicyConfig | None = None) -> None:
        self._config_valid = True
        if config is not None:
            self._config = config
        else:
            try:
                allowed = [
                    ResolutionType(t) for t in settings.ALLOWED_AUTO_RESOLUTION_TYPES
                ]
                self._config = ApprovalPolicyConfig(
                    auto_refund_max_minor=settings.AUTO_REFUND_MAX_MINOR,
                    mandatory_approval_refund_minor=settings.MANDATORY_APPROVAL_REFUND_MINOR,
                    allowed_auto_resolution_types=allowed,
                    approval_expiry_hours=settings.APPROVAL_EXPIRY_HOURS,
                    enforce_separation_of_duties=settings.ENFORCE_REVIEWER_SEPARATION_OF_DUTIES,
                )
            except Exception:
                self._config_valid = False
                self._config = ApprovalPolicyConfig(
                    auto_refund_max_minor=0,
                    mandatory_approval_refund_minor=0,
                    allowed_auto_resolution_types=[],
                )

        if (
            self._config.auto_refund_max_minor < 0
            or self._config.mandatory_approval_refund_minor < 0
            or self._config.auto_refund_max_minor
            > self._config.mandatory_approval_refund_minor
        ):
            self._config_valid = False

    @property
    def config(self) -> ApprovalPolicyConfig:
        return self._config

    @property
    def is_config_valid(self) -> bool:
        return self._config_valid

    def evaluate(
        self,
        *,
        resolution_type: ResolutionType,
        amount_minor: int | None,
    ) -> ApprovalPolicyDecision:
        """Evaluate whether action type and minor-unit amount satisfy automation policy."""
        if not self._config_valid:
            return ApprovalPolicyDecision(
                config_valid=False,
                action_type_auto_allowed=False,
                within_auto_refund_threshold=False,
                exceeds_mandatory_approval_threshold=True,
                reasons=["Approval policy configuration is invalid or missing; failing closed."],
            )

        reasons: list[str] = []
        # Replacements, cancellations, etc. require mandatory human approval unless explicitly enabled
        action_allowed = (
            resolution_type in self._config.allowed_auto_resolution_types
            and resolution_type != ResolutionType.REPLACEMENT
        )
        if not action_allowed:
            reasons.append(
                f"Resolution type '{resolution_type.value}' is not enabled for automatic execution."
            )

        within_auto = True
        exceeds_mandatory = False
        if resolution_type == ResolutionType.REFUND:
            if amount_minor is None or amount_minor <= 0:
                within_auto = False
                reasons.append("Refund amount is missing or non-positive.")
            else:
                if amount_minor > self._config.auto_refund_max_minor:
                    within_auto = False
                    reasons.append(
                        f"Refund amount ({amount_minor}) exceeds automatic threshold "
                        f"({self._config.auto_refund_max_minor})."
                    )
                if amount_minor > self._config.mandatory_approval_refund_minor:
                    exceeds_mandatory = True
                    reasons.append(
                        f"Refund amount ({amount_minor}) exceeds mandatory approval threshold "
                        f"({self._config.mandatory_approval_refund_minor})."
                    )

        return ApprovalPolicyDecision(
            config_valid=True,
            action_type_auto_allowed=action_allowed,
            within_auto_refund_threshold=within_auto,
            exceeds_mandatory_approval_threshold=exceeds_mandatory,
            reasons=reasons,
        )

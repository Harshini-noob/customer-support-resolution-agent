from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Final

from app.db.models.enums import ResolutionType
from app.schemas.risk_approval import RiskAssessmentResult
from app.core.exceptions import BusinessRuleViolationError

_EXECUTION_AUTH_TOKEN: Final[object] = object()

EXECUTABLE_RESOLUTION_TYPES: Final[frozenset[ResolutionType]] = frozenset(
    {
        ResolutionType.REFUND,
        ResolutionType.REPLACEMENT,
    }
)
WORKFLOW_EXECUTABLE_RESOLUTION_TYPES: Final[frozenset[ResolutionType]] = frozenset(
    {
        ResolutionType.REFUND,
    }
)


@dataclass(slots=True)
class ExecutionAuthorization:
    """Server-created, single-use authorization bound to a specific proposal.

    An LLM proposal or plain boolean `approved=True` can never create this
    authorization; only trusted server-side risk/approval services may call
    `issue_execution_authorization()`.
    """

    customer_id: int
    workflow_id: str
    proposal_fingerprint: str
    action_type: ResolutionType
    amount_minor: int | None
    currency: str | None
    risk_assessment: RiskAssessmentResult
    approval_id: str | None
    expires_at: datetime
    _authorized: bool = field(default=False, repr=False)
    _token: object = field(default=None, repr=False, compare=False)
    _consumed: bool = field(default=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @property
    def is_consumed(self) -> bool:
        with self._lock:
            return self._consumed

    def is_valid(self, *, now: datetime | None = None) -> bool:
        """Check token authenticity, expiry, and unconsumed state without consuming."""
        current = now or datetime.now(UTC)
        with self._lock:
            if not self._authorized or self._token is not _EXECUTION_AUTH_TOKEN:
                return False
            if self._consumed:
                return False
            if current >= self.expires_at:
                return False
            if (
                not isinstance(self.action_type, ResolutionType)
                or self.action_type not in EXECUTABLE_RESOLUTION_TYPES
            ):
                return False
            if self.risk_assessment.human_approval_required and not self.approval_id:
                return False
            return True

    def consume(self, *, now: datetime | None = None) -> None:
        """Atomically validate and mark this authorization as consumed (one-time use)."""
        current = now or datetime.now(UTC)
        with self._lock:
            if not self._authorized or self._token is not _EXECUTION_AUTH_TOKEN:
                raise BusinessRuleViolationError("Invalid execution authorization token.")
            if self._consumed:
                raise BusinessRuleViolationError(
                    "ExecutionAuthorization has already been consumed."
                )
            if current >= self.expires_at:
                raise BusinessRuleViolationError("ExecutionAuthorization has expired.")
            if (
                not isinstance(self.action_type, ResolutionType)
                or self.action_type not in EXECUTABLE_RESOLUTION_TYPES
            ):
                raise BusinessRuleViolationError(
                    "Resolution type is not eligible for ExecutionAuthorization."
                )
            if self.risk_assessment.human_approval_required and not self.approval_id:
                raise BusinessRuleViolationError(
                    "Human approval_id is required for this risk level."
                )
            self._consumed = True


def issue_execution_authorization(
    *,
    customer_id: int,
    workflow_id: str,
    proposal_fingerprint: str,
    action_type: ResolutionType,
    amount_minor: int | None,
    currency: str | None,
    risk_assessment: RiskAssessmentResult,
    approval_id: str | None = None,
    ttl_minutes: int = 15,
) -> ExecutionAuthorization:
    """Restricted server-side factory for ExecutionAuthorization."""
    if customer_id <= 0:
        raise BusinessRuleViolationError("customer_id must be a positive integer.")
    if not workflow_id.strip():
        raise BusinessRuleViolationError("workflow_id must not be empty.")
    if not proposal_fingerprint.strip():
        raise BusinessRuleViolationError("proposal_fingerprint must not be empty.")
    if (
        not isinstance(action_type, ResolutionType)
        or action_type not in EXECUTABLE_RESOLUTION_TYPES
    ):
        action_label = (
            action_type.value if isinstance(action_type, ResolutionType) else repr(action_type)
        )
        raise BusinessRuleViolationError(
            f"Resolution type '{action_label}' is not eligible for ExecutionAuthorization."
        )
    if risk_assessment.human_approval_required and not (approval_id and approval_id.strip()):
        raise BusinessRuleViolationError(
            "Cannot issue ExecutionAuthorization without approval_id when human approval is required."
        )
    if (
        not risk_assessment.human_approval_required
        and not risk_assessment.automatic_execution_allowed
    ):
        raise BusinessRuleViolationError(
            "Automatic execution is not permitted by risk assessment."
        )

    return ExecutionAuthorization(
        customer_id=customer_id,
        workflow_id=workflow_id.strip(),
        proposal_fingerprint=proposal_fingerprint.strip(),
        action_type=action_type,
        amount_minor=amount_minor,
        currency=currency,
        risk_assessment=risk_assessment,
        approval_id=approval_id.strip() if approval_id else None,
        expires_at=datetime.now(UTC) + timedelta(minutes=max(1, ttl_minutes)),
        _authorized=True,
        _token=_EXECUTION_AUTH_TOKEN,
    )

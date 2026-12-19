from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models.approval_request import ApprovalRequest
from app.db.models.enums import ApprovalStatus, ResolutionType

if TYPE_CHECKING:
    from app.agents.resolution_agent_schemas import ResolutionProposal
from app.integrations.execution_authorization import (
    EXECUTABLE_RESOLUTION_TYPES,
    ExecutionAuthorization,
    issue_execution_authorization,
)
from app.observability import get_metrics
from app.repositories.workflow_reference_repository import WorkflowReferenceRepository
from app.schemas.risk_approval import (
    ApprovalRequestRecord,
    RiskAssessmentResult,
    TrustedReviewerContext,
)
from app.services.audit_service import AuditService
from app.services.base import BaseService
from app.services.exceptions import (
    BusinessRuleViolationError,
    OwnershipError,
    ResourceNotFoundError,
    ValidationError,
)


def compute_proposal_fingerprint(
    proposal: ResolutionProposal,
    *,
    customer_id: int,
    workflow_id: str,
) -> str:
    """Compute a canonical SHA-256 fingerprint binding proposal, customer, and workflow."""
    payload = {
        "customer_id": customer_id,
        "workflow_id": workflow_id,
        "resolution_type": proposal.resolution_type.value,
        "proposed_action": proposal.proposed_action,
        "estimated_refund_minor": proposal.estimated_refund_minor,
        "currency": proposal.currency,
        "applicable_policy_ids": sorted(proposal.applicable_policy_ids),
        "applicable_policy_versions": sorted(proposal.applicable_policy_versions),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _to_utc(dt: datetime) -> datetime:
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _require_reviewer(
    reviewer: TrustedReviewerContext | None,
) -> TrustedReviewerContext:
    if (
        reviewer is None
        or not isinstance(reviewer, TrustedReviewerContext)
        or not reviewer.is_authenticated
    ):
        raise OwnershipError("ApprovalRequest", "unauthenticated_reviewer")
    return reviewer


class HumanApprovalService(BaseService):
    """Persistent, security-hardened human approval workflow service."""

    def __init__(
        self,
        session: Session,
        *,
        audit_service: AuditService | None = None,
        expiry_hours: int | None = None,
        enforce_separation_of_duties: bool | None = None,
    ) -> None:
        super().__init__(session)
        self._audit = audit_service or AuditService(session)
        self._expiry_hours = (
            settings.APPROVAL_EXPIRY_HOURS if expiry_hours is None else expiry_hours
        )
        self._enforce_sod = (
            settings.ENFORCE_REVIEWER_SEPARATION_OF_DUTIES
            if enforce_separation_of_duties is None
            else enforce_separation_of_duties
        )

    def submit_for_approval(
        self,
        *,
        workflow_id: str,
        customer_id: int,
        proposal: ResolutionProposal,
        risk_assessment: RiskAssessmentResult,
        requester_id: str | None = None,
        now: datetime | None = None,
    ) -> ApprovalRequestRecord:
        """Persist a new PENDING approval request bound to the proposal fingerprint."""
        if customer_id <= 0:
            raise ValidationError("customer_id must be a positive integer.")
        if not workflow_id.strip():
            raise ValidationError("workflow_id must not be empty.")

        current = _to_utc(now or datetime.now(UTC))
        fingerprint = compute_proposal_fingerprint(
            proposal, customer_id=customer_id, workflow_id=workflow_id
        )
        expires_at = current + timedelta(hours=max(1, self._expiry_hours))

        record = ApprovalRequest(
            approval_id=f"apr_{uuid.uuid4().hex}",
            workflow_id=workflow_id.strip(),
            customer_id=customer_id,
            proposal_fingerprint=fingerprint,
            resolution_type=proposal.resolution_type.value,
            amount_minor=proposal.estimated_refund_minor,
            currency=proposal.currency,
            risk_level=risk_assessment.risk_level.value,
            risk_assessment_json=risk_assessment.model_dump(mode="json"),
            status=ApprovalStatus.PENDING,
            requester_id=requester_id.strip() if requester_id else None,
            expires_at=expires_at,
        )
        self.session.add(record)
        self.session.flush()
        if isinstance(self.session, Session):
            WorkflowReferenceRepository(self.session).get_or_create_reference(
                record.workflow_id, customer_id=record.customer_id
            )
        get_metrics().record_approval_transition(status=ApprovalStatus.PENDING.value)

        self._audit.record_event(
            workflow_id=record.workflow_id,
            customer_id=record.customer_id,
            event_type="approval_requested",
            actor_type="system",
            actor_id=requester_id,
            proposal_fingerprint=fingerprint,
            metadata={
                "approval_id": record.approval_id,
                "resolution_type": record.resolution_type,
                "risk_level": record.risk_level,
                "amount_minor": record.amount_minor,
                "currency": record.currency,
            },
        )
        return ApprovalRequestRecord.model_validate(record)

    def _get_scoped_record(
        self,
        approval_id: str,
        customer_id: int,
        *,
        for_update: bool = False,
    ) -> ApprovalRequest:
        stmt = select(ApprovalRequest).where(ApprovalRequest.approval_id == approval_id)
        if for_update:
            stmt = stmt.with_for_update()
        record = self.session.scalar(stmt)
        if record is None:
            raise ResourceNotFoundError("ApprovalRequest", approval_id)
        if record.customer_id != customer_id:
            raise OwnershipError("ApprovalRequest", approval_id)
        return record

    def get_approval(
        self,
        approval_id: str,
        *,
        customer_id: int,
        now: datetime | None = None,
    ) -> ApprovalRequestRecord:
        """Retrieve an approval record, automatically marking expired PENDING records."""
        record = self._get_scoped_record(approval_id, customer_id)
        current = _to_utc(now or datetime.now(UTC))
        if (
            record.status == ApprovalStatus.PENDING
            and current >= _to_utc(record.expires_at)
        ):
            record.status = ApprovalStatus.EXPIRED
            self.session.flush()
        return ApprovalRequestRecord.model_validate(record)

    def get_pending_for_workflow(
        self, workflow_id: str, *, customer_id: int
    ) -> ApprovalRequestRecord | None:
        """Return the latest PENDING approval for a workflow and customer, if any."""
        stmt = (
            select(ApprovalRequest)
            .where(
                ApprovalRequest.workflow_id == workflow_id,
                ApprovalRequest.customer_id == customer_id,
                ApprovalRequest.status == ApprovalStatus.PENDING,
            )
            .order_by(ApprovalRequest.id.desc())
        )
        record = self.session.scalar(stmt)
        return ApprovalRequestRecord.model_validate(record) if record else None

    def approve(
        self,
        approval_id: str,
        *,
        reviewer: TrustedReviewerContext | None,
        customer_id: int,
        workflow_id: str,
        expected_fingerprint: str,
        comments: str | None = None,
        now: datetime | None = None,
    ) -> ApprovalRequestRecord:
        """Approve a PENDING request as an authenticated reviewer."""
        verified_reviewer = _require_reviewer(reviewer)
        current = _to_utc(now or datetime.now(UTC))
        record = self._get_scoped_record(approval_id, customer_id, for_update=True)

        if record.workflow_id != workflow_id:
            raise OwnershipError("ApprovalRequest", approval_id)

        if not hmac.compare_digest(record.proposal_fingerprint, expected_fingerprint):
            raise BusinessRuleViolationError(
                "Proposal fingerprint mismatch; approval cannot be applied to a modified proposal."
            )

        if (
            self._enforce_sod
            and record.requester_id is not None
            and hmac.compare_digest(record.requester_id, verified_reviewer.reviewer_id)
        ):
            raise BusinessRuleViolationError(
                "Separation of duties violation: requester cannot approve their own request."
            )

        if record.status == ApprovalStatus.PENDING and current >= _to_utc(record.expires_at):
            record.status = ApprovalStatus.EXPIRED
            self.session.flush()
            get_metrics().record_approval_transition(status=ApprovalStatus.EXPIRED.value)
            raise BusinessRuleViolationError("Approval request has expired.")

        if record.status != ApprovalStatus.PENDING:
            raise BusinessRuleViolationError(
                f"Cannot approve request in status '{record.status.value}'."
            )

        if record.consumed_at is not None:
            raise BusinessRuleViolationError("Approval request has already been consumed.")

        record.status = ApprovalStatus.APPROVED
        record.reviewer_id = verified_reviewer.reviewer_id
        record.reviewer_decision = "approved"
        record.reviewer_comments = comments
        record.decided_at = current
        self.session.flush()
        wait_seconds = (current - _to_utc(record.created_at)).total_seconds()
        get_metrics().record_approval_transition(
            status=ApprovalStatus.APPROVED.value,
            wait_duration_seconds=wait_seconds,
        )

        self._audit.record_event(
            workflow_id=record.workflow_id,
            customer_id=record.customer_id,
            event_type="approval_granted",
            actor_type="reviewer",
            actor_id=verified_reviewer.reviewer_id,
            proposal_fingerprint=record.proposal_fingerprint,
            metadata={
                "approval_id": record.approval_id,
                "comments": comments or "",
            },
        )
        return ApprovalRequestRecord.model_validate(record)

    def reject(
        self,
        approval_id: str,
        *,
        reviewer: TrustedReviewerContext | None,
        customer_id: int,
        workflow_id: str,
        comments: str | None = None,
        now: datetime | None = None,
    ) -> ApprovalRequestRecord:
        """Reject a PENDING approval request as an authenticated reviewer."""
        verified_reviewer = _require_reviewer(reviewer)
        current = _to_utc(now or datetime.now(UTC))
        record = self._get_scoped_record(approval_id, customer_id, for_update=True)

        if record.workflow_id != workflow_id:
            raise OwnershipError("ApprovalRequest", approval_id)
        if record.status != ApprovalStatus.PENDING:
            raise BusinessRuleViolationError(
                f"Cannot reject request in status '{record.status.value}'."
            )

        record.status = ApprovalStatus.REJECTED
        record.reviewer_id = verified_reviewer.reviewer_id
        record.reviewer_decision = "rejected"
        record.reviewer_comments = comments
        record.decided_at = current
        self.session.flush()
        wait_seconds = (current - _to_utc(record.created_at)).total_seconds()
        get_metrics().record_approval_transition(
            status=ApprovalStatus.REJECTED.value,
            wait_duration_seconds=wait_seconds,
        )

        self._audit.record_event(
            workflow_id=record.workflow_id,
            customer_id=record.customer_id,
            event_type="approval_rejected",
            actor_type="reviewer",
            actor_id=verified_reviewer.reviewer_id,
            proposal_fingerprint=record.proposal_fingerprint,
            metadata={"approval_id": record.approval_id, "comments": comments or ""},
        )
        return ApprovalRequestRecord.model_validate(record)

    def cancel(
        self,
        approval_id: str,
        *,
        customer_id: int,
        workflow_id: str,
        reason: str | None = None,
    ) -> ApprovalRequestRecord:
        """Cancel a PENDING approval request."""
        record = self._get_scoped_record(approval_id, customer_id)
        if record.workflow_id != workflow_id:
            raise OwnershipError("ApprovalRequest", approval_id)
        if record.status != ApprovalStatus.PENDING:
            raise BusinessRuleViolationError(
                f"Cannot cancel request in status '{record.status.value}'."
            )
        record.status = ApprovalStatus.CANCELLED
        record.reviewer_comments = reason
        self.session.flush()
        self._audit.record_event(
            workflow_id=record.workflow_id,
            customer_id=record.customer_id,
            event_type="approval_cancelled",
            actor_type="system",
            proposal_fingerprint=record.proposal_fingerprint,
            metadata={"approval_id": record.approval_id, "reason": reason or ""},
        )
        return ApprovalRequestRecord.model_validate(record)

    def authorize_from_approved_record(
        self,
        approval_id: str,
        *,
        customer_id: int,
        workflow_id: str,
        proposal: ResolutionProposal,
        risk_assessment: RiskAssessmentResult,
        now: datetime | None = None,
    ) -> ExecutionAuthorization:
        """Consume an APPROVED record once and issue an ExecutionAuthorization."""
        current = _to_utc(now or datetime.now(UTC))
        record = self._get_scoped_record(approval_id, customer_id, for_update=True)

        if record.workflow_id != workflow_id:
            raise OwnershipError("ApprovalRequest", approval_id)

        expected_fp = compute_proposal_fingerprint(
            proposal, customer_id=customer_id, workflow_id=workflow_id
        )
        if not hmac.compare_digest(record.proposal_fingerprint, expected_fp):
            raise BusinessRuleViolationError(
                "Proposal fingerprint does not match the approved record."
            )

        if record.status != ApprovalStatus.APPROVED:
            raise BusinessRuleViolationError(
                f"Approval '{approval_id}' is not approved (status={record.status.value})."
            )
        if record.consumed_at is not None:
            raise BusinessRuleViolationError(
                f"Approval '{approval_id}' has already been consumed."
            )
        if current >= _to_utc(record.expires_at):
            record.status = ApprovalStatus.EXPIRED
            self.session.flush()
            raise BusinessRuleViolationError(f"Approval '{approval_id}' has expired.")

        if (
            not isinstance(proposal.resolution_type, ResolutionType)
            or proposal.resolution_type not in EXECUTABLE_RESOLUTION_TYPES
            or record.resolution_type != proposal.resolution_type.value
        ):
            action_label = (
                proposal.resolution_type.value
                if isinstance(proposal.resolution_type, ResolutionType)
                else repr(proposal.resolution_type)
            )
            raise BusinessRuleViolationError(
                f"Resolution type '{action_label}' is not eligible for execution authorization."
            )

        record.consumed_at = current
        self.session.flush()

        auth = issue_execution_authorization(
            customer_id=customer_id,
            workflow_id=workflow_id,
            proposal_fingerprint=expected_fp,
            action_type=proposal.resolution_type,
            amount_minor=proposal.estimated_refund_minor,
            currency=proposal.currency,
            risk_assessment=risk_assessment,
            approval_id=record.approval_id,
        )
        self._audit.record_event(
            workflow_id=workflow_id,
            customer_id=customer_id,
            event_type="execution_authorization_issued",
            actor_type="system",
            actor_id=record.reviewer_id,
            proposal_fingerprint=expected_fp,
            metadata={"approval_id": record.approval_id, "risk_level": record.risk_level},
        )
        return auth

    def finalize_approved_rejection(
        self,
        approval_id: str,
        *,
        customer_id: int,
        workflow_id: str,
        proposal: ResolutionProposal,
        now: datetime | None = None,
    ) -> ApprovalRequestRecord:
        """Consume an APPROVED return_rejection decision exactly once, with no execution.

        A rejection has no external side effect, so no ExecutionAuthorization is issued.
        The same fail-closed checks as ``authorize_from_approved_record`` apply (scope,
        workflow binding, fingerprint, APPROVED, unconsumed, unexpired, matching type) so
        an approval can never be replayed or applied to a modified proposal.
        """
        current = _to_utc(now or datetime.now(UTC))
        record = self._get_scoped_record(approval_id, customer_id, for_update=True)

        if record.workflow_id != workflow_id:
            raise OwnershipError("ApprovalRequest", approval_id)
        if (
            proposal.resolution_type != ResolutionType.RETURN_REJECTION
            or record.resolution_type != ResolutionType.RETURN_REJECTION.value
        ):
            raise BusinessRuleViolationError(
                "Only an approved return_rejection decision can be finalized without execution."
            )
        expected_fp = compute_proposal_fingerprint(
            proposal, customer_id=customer_id, workflow_id=workflow_id
        )
        if not hmac.compare_digest(record.proposal_fingerprint, expected_fp):
            raise BusinessRuleViolationError(
                "Proposal fingerprint does not match the approved record."
            )
        if record.status != ApprovalStatus.APPROVED:
            raise BusinessRuleViolationError(
                f"Approval '{approval_id}' is not approved (status={record.status.value})."
            )
        if record.consumed_at is not None:
            raise BusinessRuleViolationError(
                f"Approval '{approval_id}' has already been consumed."
            )
        if current >= _to_utc(record.expires_at):
            record.status = ApprovalStatus.EXPIRED
            self.session.flush()
            raise BusinessRuleViolationError(f"Approval '{approval_id}' has expired.")

        record.consumed_at = current
        self.session.flush()
        self._audit.record_event(
            workflow_id=workflow_id,
            customer_id=customer_id,
            event_type="return_rejection_finalized",
            actor_type="system",
            actor_id=record.reviewer_id,
            proposal_fingerprint=expected_fp,
            metadata={
                "approval_id": record.approval_id,
                "policy_ids": list(proposal.applicable_policy_ids),
            },
        )
        return ApprovalRequestRecord.model_validate(record)

    def expire_stale_approvals(self, *, now: datetime | None = None) -> int:
        """Expire all PENDING approval records past their expires_at timestamp."""
        current = _to_utc(now or datetime.now(UTC))
        stmt = select(ApprovalRequest).where(
            ApprovalRequest.status == ApprovalStatus.PENDING,
            ApprovalRequest.expires_at <= current,
        )
        rows = list(self.session.scalars(stmt).all())
        for row in rows:
            row.status = ApprovalStatus.EXPIRED
        self.session.flush()
        return len(rows)

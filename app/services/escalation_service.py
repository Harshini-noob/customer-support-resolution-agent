from __future__ import annotations

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models.enums import EscalationStatus
from app.db.models.escalation_case import EscalationCase
from app.repositories.workflow_reference_repository import WorkflowReferenceRepository
from app.schemas.risk_approval import AuditEventRecord, TrustedReviewerContext
from app.services.audit_service import AuditService
from app.services.base import BaseService
from app.services.exceptions import (
    BusinessRuleViolationError,
    OwnershipError,
    ResourceNotFoundError,
    ValidationError,
)


def _require_reviewer(
    reviewer: TrustedReviewerContext | None,
) -> TrustedReviewerContext:
    if (
        reviewer is None
        or not isinstance(reviewer, TrustedReviewerContext)
        or not reviewer.is_authenticated
        or not reviewer.reviewer_id.strip()
    ):
        raise OwnershipError("EscalationCase", "unauthenticated_reviewer")
    return reviewer


class EscalationService(BaseService):
    """Idempotent persistence service for workflow EscalationCase records and audit events."""

    def __init__(
        self,
        session: Session,
        *,
        audit_service: AuditService | None = None,
    ) -> None:
        super().__init__(session)
        self._audit = audit_service or AuditService(session)

    def get_by_workflow_id(self, workflow_id: str) -> EscalationCase | None:
        """Return the EscalationCase for a workflow thread_id, if persisted."""
        if not isinstance(workflow_id, str) or not workflow_id.strip():
            return None
        stmt = select(EscalationCase).where(
            EscalationCase.workflow_id == workflow_id.strip()
        )
        return self.session.scalar(stmt)

    def get_by_escalation_id(self, escalation_id: str) -> EscalationCase | None:
        """Return the EscalationCase for a public escalation_id, if persisted."""
        if not isinstance(escalation_id, str) or not escalation_id.strip():
            return None
        stmt = select(EscalationCase).where(
            EscalationCase.escalation_id == escalation_id.strip()
        )
        return self.session.scalar(stmt)

    def list_escalations(
        self,
        *,
        reviewer: TrustedReviewerContext | None,
        status: EscalationStatus | None = None,
        category: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> list[EscalationCase]:
        """List persisted EscalationCase records for authenticated reviewers (newest first)."""
        _require_reviewer(reviewer)
        if offset < 0:
            raise ValidationError("offset must be non-negative.")
        if limit < 1 or limit > 100:
            raise ValidationError("limit must be between 1 and 100.")

        stmt = select(EscalationCase)
        if status is not None:
            stmt = stmt.where(EscalationCase.status == status)
        if category is not None and category.strip():
            stmt = stmt.where(
                EscalationCase.escalation_category == category.strip().lower()
            )

        stmt = (
            stmt.order_by(EscalationCase.created_at.desc(), EscalationCase.id.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def get_escalation_detail(
        self,
        *,
        reviewer: TrustedReviewerContext | None,
        escalation_id: str,
    ) -> tuple[EscalationCase, list[AuditEventRecord]]:
        """Return an EscalationCase and its chronological workflow audit events."""
        _require_reviewer(reviewer)
        cleaned_id = escalation_id.strip() if isinstance(escalation_id, str) else ""
        if not cleaned_id:
            raise ValidationError("escalation_id must not be empty.")

        case = self.get_by_escalation_id(cleaned_id)
        if case is None:
            raise ResourceNotFoundError("EscalationCase", cleaned_id)

        events = self._audit.list_events_for_workflow(case.workflow_id, case.customer_id)
        return case, events

    def _lock_case_for_update(self, escalation_id: str) -> EscalationCase:
        cleaned_id = escalation_id.strip() if isinstance(escalation_id, str) else ""
        if not cleaned_id:
            raise ValidationError("escalation_id must not be empty.")
        stmt = (
            select(EscalationCase)
            .where(EscalationCase.escalation_id == cleaned_id)
            .with_for_update()
        )
        case = self.session.scalar(stmt)
        if case is None:
            raise ResourceNotFoundError("EscalationCase", cleaned_id)
        return case

    def acknowledge_escalation(
        self,
        *,
        escalation_id: str,
        reviewer: TrustedReviewerContext | None,
    ) -> tuple[EscalationCase, bool]:
        """Transition OPEN -> ACKNOWLEDGED using server-derived reviewer identity."""
        trusted_reviewer = _require_reviewer(reviewer)
        with self.transaction():
            case = self._lock_case_for_update(escalation_id)
            if case.status == EscalationStatus.ACKNOWLEDGED:
                if case.assigned_reviewer_id == trusted_reviewer.reviewer_id:
                    return case, False
                raise BusinessRuleViolationError(
                    "Escalation is already acknowledged by another reviewer."
                )
            if case.status in (EscalationStatus.RESOLVED, EscalationStatus.DISMISSED):
                raise BusinessRuleViolationError(
                    f"Cannot acknowledge escalation in terminal status '{case.status.value}'."
                )

            previous_status = case.status.value
            case.status = EscalationStatus.ACKNOWLEDGED
            case.assigned_reviewer_id = trusted_reviewer.reviewer_id
            case.acknowledged_at = datetime.now(UTC)
            self.session.flush()

            self._audit.record_event(
                workflow_id=case.workflow_id,
                customer_id=case.customer_id,
                event_type="escalation_acknowledged",
                actor_type="reviewer",
                actor_id=trusted_reviewer.reviewer_id,
                metadata={
                    "escalation_id": case.escalation_id,
                    "workflow_reference": case.workflow_reference,
                    "previous_status": previous_status,
                    "new_status": case.status.value,
                },
            )
            return case, True

    def resolve_escalation(
        self,
        *,
        escalation_id: str,
        reviewer: TrustedReviewerContext | None,
        resolution_notes: str,
    ) -> tuple[EscalationCase, bool]:
        """Transition an active escalation (OPEN or ACKNOWLEDGED) -> RESOLVED."""
        trusted_reviewer = _require_reviewer(reviewer)
        cleaned_notes = (
            resolution_notes.strip() if isinstance(resolution_notes, str) else ""
        )
        if not cleaned_notes:
            raise ValidationError("resolution_notes must not be empty.")

        with self.transaction():
            case = self._lock_case_for_update(escalation_id)
            if case.status == EscalationStatus.RESOLVED:
                if (
                    case.assigned_reviewer_id == trusted_reviewer.reviewer_id
                    and case.resolution_notes == cleaned_notes
                ):
                    return case, False
                raise BusinessRuleViolationError("Escalation is already resolved.")
            if case.status == EscalationStatus.DISMISSED:
                raise BusinessRuleViolationError(
                    "Cannot resolve an escalation that has already been dismissed."
                )

            previous_status = case.status.value
            now = datetime.now(UTC)
            case.status = EscalationStatus.RESOLVED
            case.assigned_reviewer_id = trusted_reviewer.reviewer_id
            if case.acknowledged_at is None:
                case.acknowledged_at = now
            case.resolved_at = now
            case.resolution_notes = cleaned_notes
            self.session.flush()

            self._audit.record_event(
                workflow_id=case.workflow_id,
                customer_id=case.customer_id,
                event_type="escalation_resolved",
                actor_type="reviewer",
                actor_id=trusted_reviewer.reviewer_id,
                metadata={
                    "escalation_id": case.escalation_id,
                    "workflow_reference": case.workflow_reference,
                    "previous_status": previous_status,
                    "new_status": case.status.value,
                    "resolution_notes": cleaned_notes,
                },
            )
            return case, True

    def dismiss_escalation(
        self,
        *,
        escalation_id: str,
        reviewer: TrustedReviewerContext | None,
        reason: str,
    ) -> tuple[EscalationCase, bool]:
        """Transition an active escalation (OPEN or ACKNOWLEDGED) -> DISMISSED."""
        trusted_reviewer = _require_reviewer(reviewer)
        cleaned_reason = reason.strip() if isinstance(reason, str) else ""
        if not cleaned_reason:
            raise ValidationError("dismissal reason must not be empty.")

        with self.transaction():
            case = self._lock_case_for_update(escalation_id)
            if case.status == EscalationStatus.DISMISSED:
                if (
                    case.assigned_reviewer_id == trusted_reviewer.reviewer_id
                    and case.resolution_notes == cleaned_reason
                ):
                    return case, False
                raise BusinessRuleViolationError("Escalation is already dismissed.")
            if case.status == EscalationStatus.RESOLVED:
                raise BusinessRuleViolationError(
                    "Cannot dismiss an escalation that has already been resolved."
                )

            previous_status = case.status.value
            now = datetime.now(UTC)
            case.status = EscalationStatus.DISMISSED
            case.assigned_reviewer_id = trusted_reviewer.reviewer_id
            if case.acknowledged_at is None:
                case.acknowledged_at = now
            case.resolved_at = now
            case.resolution_notes = cleaned_reason
            self.session.flush()

            self._audit.record_event(
                workflow_id=case.workflow_id,
                customer_id=case.customer_id,
                event_type="escalation_dismissed",
                actor_type="reviewer",
                actor_id=trusted_reviewer.reviewer_id,
                metadata={
                    "escalation_id": case.escalation_id,
                    "workflow_reference": case.workflow_reference,
                    "previous_status": previous_status,
                    "new_status": case.status.value,
                    "dismissal_reason": cleaned_reason,
                },
            )
            return case, True

    def record_escalation(
        self,
        *,
        workflow_id: str,
        customer_id: int,
        escalation_reason: str,
        escalation_category: str,
        source_stage: str,
        policy_references: Sequence[str] = (),
        workflow_reference: str | None = None,
    ) -> tuple[EscalationCase, bool]:
        """Idempotently persist an OPEN EscalationCase and its workflow_escalated AuditEvent.

        Returns (case, created). Both records are committed atomically in a single transaction;
        if the audit event write fails, the EscalationCase is rolled back. Repeated calls for
        the same workflow_id return the existing row without modifying its status or reason or
        emitting duplicate audit events.
        """
        cleaned_wf_id = workflow_id.strip() if isinstance(workflow_id, str) else ""
        if not cleaned_wf_id:
            raise ValidationError("workflow_id must be a non-empty string.")
        if isinstance(customer_id, bool) or not isinstance(customer_id, int) or customer_id <= 0:
            raise ValidationError("customer_id must be a positive integer.")

        cleaned_reason = (
            escalation_reason.strip() if isinstance(escalation_reason, str) else ""
        )
        if not cleaned_reason:
            raise ValidationError("escalation_reason must not be empty.")

        cleaned_category = (
            escalation_category.strip()
            if isinstance(escalation_category, str) and escalation_category.strip()
            else "general"
        )
        cleaned_stage = (
            source_stage.strip()
            if isinstance(source_stage, str) and source_stage.strip()
            else "escalation"
        )
        clean_policy_refs = sorted(
            {
                str(ref).strip()
                for ref in policy_references
                if isinstance(ref, str) and ref.strip()
            }
        )

        existing = self.get_by_workflow_id(cleaned_wf_id)
        if existing is not None:
            return existing, False

        resolved_ref = (
            workflow_reference.strip()
            if isinstance(workflow_reference, str) and workflow_reference.strip()
            else None
        )
        if resolved_ref is None:
            ref_row = WorkflowReferenceRepository(self.session).get_by_thread_id(
                cleaned_wf_id
            )
            if ref_row is not None:
                resolved_ref = ref_row.reference_number

        case = EscalationCase(
            escalation_id=f"esc_{uuid.uuid4().hex}",
            workflow_id=cleaned_wf_id,
            workflow_reference=resolved_ref,
            customer_id=customer_id,
            escalation_reason=cleaned_reason,
            escalation_category=cleaned_category,
            source_stage=cleaned_stage,
            policy_references_json=clean_policy_refs,
            status=EscalationStatus.OPEN,
        )

        with self.transaction():
            try:
                with self.session.begin_nested():
                    self.session.add(case)
                    self.session.flush()
            except IntegrityError:
                existing_after_conflict = self.get_by_workflow_id(cleaned_wf_id)
                if existing_after_conflict is not None:
                    return existing_after_conflict, False
                raise

            self._audit.record_event(
                workflow_id=case.workflow_id,
                customer_id=case.customer_id,
                event_type="workflow_escalated",
                actor_type="system",
                metadata={
                    "escalation_id": case.escalation_id,
                    "workflow_reference": case.workflow_reference,
                    "escalation_category": case.escalation_category,
                    "source_stage": case.source_stage,
                    "status": case.status.value,
                    "policy_references": list(case.policy_references_json),
                },
            )

        return case, True

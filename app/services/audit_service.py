from __future__ import annotations

import hashlib
import uuid
from collections.abc import Sequence
from typing import Any

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models.audit_event import AuditEvent
from app.schemas.risk_approval import AuditEventRecord
from app.services.base import BaseService

WORKFLOW_RESUMED_EVENT = "workflow_resumed"
WORKFLOW_RESUME_FAILED_EVENT = "workflow_resume_failed"


def _deterministic_resume_event_id(
    *,
    workflow_id: str,
    customer_id: int,
    event_type: str,
    resume_key: str,
) -> str:
    digest = hashlib.sha256(
        f"{workflow_id}:{customer_id}:{event_type}:{resume_key}".encode("utf-8")
    ).hexdigest()[:32]
    return f"evt_res_{digest}"


class AuditService(BaseService):
    """Append-only audit trail service (no update or delete operations exposed)."""

    def __init__(self, session: Session) -> None:
        super().__init__(session)

    def record_event(
        self,
        *,
        workflow_id: str,
        customer_id: int,
        event_type: str,
        actor_type: str,
        actor_id: str | None = None,
        proposal_fingerprint: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AuditEventRecord:
        """Append an immutable audit event and flush to the database."""
        entry = AuditEvent(
            event_id=f"evt_{uuid.uuid4().hex}",
            workflow_id=workflow_id,
            customer_id=customer_id,
            event_type=event_type,
            actor_type=actor_type,
            actor_id=actor_id,
            proposal_fingerprint=proposal_fingerprint,
            metadata_json=dict(metadata or {}),
        )
        self.session.add(entry)
        self.session.flush()
        return AuditEventRecord.model_validate(entry)

    def record_workflow_resumed(
        self,
        *,
        workflow_id: str,
        customer_id: int,
        resume_source: str,
        resume_key: str,
        actor_type: str,
        actor_id: str | None = None,
        resulting_status: str,
        resulting_stage: str,
        proposal_fingerprint: str | None = None,
    ) -> AuditEventRecord:
        """Idempotently append a workflow_resumed event keyed to one resume invocation."""
        event_id = _deterministic_resume_event_id(
            workflow_id=workflow_id,
            customer_id=customer_id,
            event_type=WORKFLOW_RESUMED_EVENT,
            resume_key=resume_key,
        )
        existing = self.session.scalar(
            select(AuditEvent).where(AuditEvent.event_id == event_id)
        )
        if existing is not None:
            return AuditEventRecord.model_validate(existing)

        entry = AuditEvent(
            event_id=event_id,
            workflow_id=workflow_id,
            customer_id=customer_id,
            event_type=WORKFLOW_RESUMED_EVENT,
            actor_type=actor_type,
            actor_id=actor_id,
            proposal_fingerprint=proposal_fingerprint,
            metadata_json={
                "resume_source": resume_source,
                "resulting_status": resulting_status,
                "resulting_stage": resulting_stage,
            },
        )
        try:
            with self.session.begin_nested():
                self.session.add(entry)
                self.session.flush()
            return AuditEventRecord.model_validate(entry)
        except IntegrityError:
            existing_after_conflict = self.session.scalar(
                select(AuditEvent).where(AuditEvent.event_id == event_id)
            )
            if existing_after_conflict is not None:
                return AuditEventRecord.model_validate(existing_after_conflict)
            raise

    def record_workflow_resume_failed(
        self,
        *,
        workflow_id: str,
        customer_id: int,
        resume_source: str,
        resume_key: str | None = None,
        actor_type: str,
        actor_id: str | None = None,
        error_type: str,
        error_code: str | None = None,
    ) -> AuditEventRecord:
        """Idempotently append a workflow_resume_failed event (never counted as resumed=True)."""
        effective_key = (
            resume_key
            if resume_key is not None and resume_key.strip()
            else f"{resume_source}:{error_type}:{error_code or ''}"
        )
        event_id = _deterministic_resume_event_id(
            workflow_id=workflow_id,
            customer_id=customer_id,
            event_type=WORKFLOW_RESUME_FAILED_EVENT,
            resume_key=effective_key,
        )
        existing = self.session.scalar(
            select(AuditEvent).where(AuditEvent.event_id == event_id)
        )
        if existing is not None:
            return AuditEventRecord.model_validate(existing)

        metadata: dict[str, Any] = {
            "resume_source": resume_source,
            "error_type": error_type,
        }
        if error_code:
            metadata["error_code"] = error_code
        entry = AuditEvent(
            event_id=event_id,
            workflow_id=workflow_id,
            customer_id=customer_id,
            event_type=WORKFLOW_RESUME_FAILED_EVENT,
            actor_type=actor_type,
            actor_id=actor_id,
            metadata_json=metadata,
        )
        try:
            with self.session.begin_nested():
                self.session.add(entry)
                self.session.flush()
            return AuditEventRecord.model_validate(entry)
        except IntegrityError:
            existing_after_conflict = self.session.scalar(
                select(AuditEvent).where(AuditEvent.event_id == event_id)
            )
            if existing_after_conflict is not None:
                return AuditEventRecord.model_validate(existing_after_conflict)
            raise

    def has_event_type(
        self,
        workflow_id: str,
        customer_id: int,
        event_type: str,
    ) -> bool:
        """Return True when at least one matching audit event exists (indexed lookup)."""
        stmt = (
            select(AuditEvent.id)
            .where(
                AuditEvent.workflow_id == workflow_id,
                AuditEvent.customer_id == customer_id,
                AuditEvent.event_type == event_type,
            )
            .limit(1)
        )
        return self.session.scalar(stmt) is not None

    def get_workflow_ids_with_event_type(
        self,
        workflow_ids: Sequence[str],
        customer_id: int,
        event_type: str,
    ) -> set[str]:
        """Return workflow_ids that have at least one matching audit event in one query."""
        unique_ids = [wid for wid in dict.fromkeys(workflow_ids) if wid]
        if not unique_ids:
            return set()
        stmt = (
            select(AuditEvent.workflow_id)
            .where(
                AuditEvent.workflow_id.in_(unique_ids),
                AuditEvent.customer_id == customer_id,
                AuditEvent.event_type == event_type,
            )
            .distinct()
        )
        return set(self.session.scalars(stmt).all())

    def list_events_for_workflow(
        self, workflow_id: str, customer_id: int
    ) -> list[AuditEventRecord]:
        """Return chronological audit events scoped by workflow_id and customer_id."""
        stmt = (
            select(AuditEvent)
            .where(
                AuditEvent.workflow_id == workflow_id,
                AuditEvent.customer_id == customer_id,
            )
            .order_by(AuditEvent.id)
        )
        rows = self.session.scalars(stmt).all()
        return [AuditEventRecord.model_validate(r) for r in rows]

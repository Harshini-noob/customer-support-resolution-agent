from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models.audit_event import AuditEvent
from app.schemas.risk_approval import AuditEventRecord
from app.services.base import BaseService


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

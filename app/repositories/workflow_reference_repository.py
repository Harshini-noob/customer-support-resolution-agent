from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models.workflow_reference import WorkflowReference, format_workflow_reference


class WorkflowReferenceRepository:
    """Concurrency-safe repository for immutable human-readable workflow references."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def get_by_thread_id(self, thread_id: str) -> WorkflowReference | None:
        """Return the persisted reference record for a workflow thread_id, if any."""
        stmt = select(WorkflowReference).where(WorkflowReference.thread_id == thread_id)
        return self._session.scalar(stmt)

    def get_by_reference_number(self, reference_number: str) -> WorkflowReference | None:
        """Return the persisted reference record for a WF-XXXXXX reference, if any."""
        cleaned = reference_number.strip().upper()
        if not cleaned:
            return None
        stmt = select(WorkflowReference).where(
            WorkflowReference.reference_number == cleaned
        )
        return self._session.scalar(stmt)

    def resolve_thread_id(self, identifier: str) -> str:
        """Resolve a WF-XXXXXX reference to its internal thread_id, or return identifier."""
        cleaned = identifier.strip()
        if cleaned.upper().startswith("WF-"):
            row = self.get_by_reference_number(cleaned)
            if row is not None:
                return row.thread_id
        return cleaned

    def get_reference_map(self, thread_ids: Sequence[str]) -> dict[str, str]:
        """Return a mapping of thread_id -> reference_number for existing records."""
        unique_ids = [tid for tid in dict.fromkeys(thread_ids) if tid]
        if not unique_ids:
            return {}
        stmt = select(
            WorkflowReference.thread_id, WorkflowReference.reference_number
        ).where(WorkflowReference.thread_id.in_(unique_ids))
        return {tid: ref for tid, ref in self._session.execute(stmt).all()}

    def get_or_create_reference(
        self,
        thread_id: str,
        *,
        customer_id: int | None = None,
    ) -> WorkflowReference:
        """Idempotently assign an immutable sequential WF-XXXXXX reference for thread_id.

        Uses a database-backed autoincrement/sequence ID assigned inside a savepoint so
        concurrent workflow creations never collide and an existing reference is never mutated.
        """
        existing = self.get_by_thread_id(thread_id)
        if existing is not None:
            return existing

        placeholder = f"PENDING-{uuid.uuid4().hex[:20]}"
        row = WorkflowReference(
            thread_id=thread_id,
            reference_number=placeholder,
            customer_id=customer_id,
        )
        try:
            with self._session.begin_nested():
                self._session.add(row)
                self._session.flush()
                row.reference_number = format_workflow_reference(row.id)
                self._session.flush()
            return row
        except IntegrityError:
            existing_after_conflict = self.get_by_thread_id(thread_id)
            if existing_after_conflict is not None:
                return existing_after_conflict
            raise

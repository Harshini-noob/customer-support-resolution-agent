from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from app.db.models.workflow_record import WorkflowRecord


class WorkflowRecordRepository:
    """Concurrency-safe repository for indexed workflow metadata (eliminates alist(None) scans)."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def get_by_thread_id(self, thread_id: str) -> WorkflowRecord | None:
        stmt = select(WorkflowRecord).where(WorkflowRecord.thread_id == thread_id)
        return self._session.scalar(stmt)

    def list_by_customer(
        self,
        customer_id: int,
        *,
        offset: int = 0,
        limit: int = 20,
    ) -> list[WorkflowRecord]:
        """Return newest-first paginated workflow index rows scoped to customer_id."""
        if offset < 0:
            raise ValueError("offset must be non-negative.")
        if limit < 1 or limit > 100:
            raise ValueError("limit must be between 1 and 100.")
        stmt = (
            select(WorkflowRecord)
            .where(WorkflowRecord.customer_id == customer_id)
            .order_by(WorkflowRecord.created_at.desc(), WorkflowRecord.id.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self._session.scalars(stmt).all())

    def upsert(
        self,
        *,
        thread_id: str,
        customer_id: int,
        workflow_status: str,
        current_stage: str,
        workflow_reference: str | None = None,
        order_id: int | None = None,
        created_at: datetime | None = None,
        updated_at: datetime | None = None,
    ) -> WorkflowRecord:
        """Atomically insert or update a workflow index row without committing the outer tx."""
        now = datetime.now(UTC)
        insert_values: dict[str, object] = {
            "thread_id": thread_id,
            "workflow_reference": workflow_reference,
            "customer_id": customer_id,
            "order_id": order_id,
            "workflow_status": workflow_status,
            "current_stage": current_stage,
            "created_at": created_at or now,
            "updated_at": updated_at or now,
        }
        update_values: dict[str, object] = {
            "workflow_status": workflow_status,
            "current_stage": current_stage,
            "updated_at": updated_at or now,
        }
        if workflow_reference is not None:
            update_values["workflow_reference"] = func.coalesce(
                WorkflowRecord.workflow_reference, workflow_reference
            )
        if order_id is not None:
            update_values["order_id"] = order_id

        stmt = (
            pg_insert(WorkflowRecord)
            .values(**insert_values)
            .on_conflict_do_update(
                index_elements=[WorkflowRecord.thread_id],
                set_=update_values,
            )
            .returning(WorkflowRecord)
            .execution_options(populate_existing=True)
        )
        with self._session.begin_nested():
            row = self._session.scalars(stmt).one()
            self._session.flush()
        return row

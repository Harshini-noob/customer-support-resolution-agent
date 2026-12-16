from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
import sqlite3
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import (
    ApprovalRequest,
    AuditEvent,
    EscalationCase,
    WorkflowReference,
)
from app.db.session import SessionLocal
from app.repositories.workflow_reference_repository import WorkflowReferenceRepository


@dataclass(frozen=True)
class BackfillSummary:
    pre_existing_references: int
    highest_existing_id: int
    discovered_distinct_workflows: int
    workflows_assigned: int
    escalation_cases_updated: int
    applied: bool


def _read_sqlite_checkpoint_threads(checkpoint_path: Path) -> list[str]:
    if not checkpoint_path.exists():
        return []
    uri = f"file:{checkpoint_path.as_posix()}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        rows = con.execute("SELECT DISTINCT thread_id FROM checkpoints").fetchall()
        return [str(r[0]).strip() for r in rows if r and r[0]]
    finally:
        con.close()


def _collect_distinct_workflows(
    session: Session,
    *,
    checkpoint_path: Path,
) -> list[tuple[str, int | None, datetime]]:
    candidates: dict[str, tuple[int | None, datetime]] = {}
    fallback_dt = datetime(1970, 1, 1, tzinfo=UTC)

    def _register(tid: str | None, cid: int | None, dt: datetime | None) -> None:
        cleaned = tid.strip() if isinstance(tid, str) else ""
        if not cleaned:
            return
        ts = dt or fallback_dt
        if cleaned not in candidates:
            candidates[cleaned] = (cid, ts)
        else:
            prev_cid, prev_ts = candidates[cleaned]
            candidates[cleaned] = (
                prev_cid if prev_cid is not None else cid,
                min(prev_ts, ts),
            )

    for wid, cid, created_at in session.execute(
        select(
            ApprovalRequest.workflow_id,
            ApprovalRequest.customer_id,
            ApprovalRequest.created_at,
        )
    ).all():
        _register(wid, cid, created_at)

    for wid, cid, created_at in session.execute(
        select(
            EscalationCase.workflow_id,
            EscalationCase.customer_id,
            EscalationCase.created_at,
        )
    ).all():
        _register(wid, cid, created_at)

    for wid, cid, created_at in session.execute(
        select(
            AuditEvent.workflow_id,
            AuditEvent.customer_id,
            AuditEvent.created_at,
        )
    ).all():
        _register(wid, cid, created_at)

    for tid in _read_sqlite_checkpoint_threads(checkpoint_path):
        _register(tid, None, fallback_dt)

    return sorted(
        [(tid, cid, ts) for tid, (cid, ts) in candidates.items()],
        key=lambda item: (item[2], item[0]),
    )


def _sync_postgres_sequence(session: Session) -> None:
    bind = session.get_bind()
    if bind is not None and bind.dialect.name == "postgresql":
        session.execute(
            text(
                "SELECT setval("
                "pg_get_serial_sequence('workflow_references', 'id'), "
                "COALESCE((SELECT MAX(id) FROM workflow_references), 1), "
                "(SELECT COUNT(*) > 0 FROM workflow_references)"
                ")"
            )
        )


def run_backfill(
    session: Session,
    *,
    checkpoint_path: Path | None = None,
    apply: bool = False,
) -> BackfillSummary:
    """Safely and idempotently assign sequential WF-XXXXXX references to unreferenced workflows."""
    cp_path = checkpoint_path or Path(settings.WORKFLOW_CHECKPOINT_DB_PATH)
    existing_map = {
        r.thread_id: r.reference_number
        for r in session.scalars(select(WorkflowReference)).all()
    }
    pre_existing = len(existing_map)
    highest_id = int(session.scalar(select(func.max(WorkflowReference.id))) or 0)

    discovered = _collect_distinct_workflows(session, checkpoint_path=cp_path)
    missing = [(tid, cid) for tid, cid, _ in discovered if tid not in existing_map]
    null_esc_cases = list(
        session.scalars(
            select(EscalationCase).where(EscalationCase.workflow_reference.is_(None))
        ).all()
    )

    if not apply:
        return BackfillSummary(
            pre_existing_references=pre_existing,
            highest_existing_id=highest_id,
            discovered_distinct_workflows=len(discovered),
            workflows_assigned=len(missing),
            escalation_cases_updated=len(null_esc_cases),
            applied=False,
        )

    _sync_postgres_sequence(session)
    repo = WorkflowReferenceRepository(session)
    assigned_count = 0
    for tid, cid in missing:
        ref = repo.get_or_create_reference(tid, customer_id=cid)
        existing_map[tid] = ref.reference_number
        assigned_count += 1

    esc_updated = 0
    for case in null_esc_cases:
        resolved = existing_map.get(case.workflow_id)
        if resolved is None:
            resolved = repo.get_or_create_reference(
                case.workflow_id, customer_id=case.customer_id
            ).reference_number
            existing_map[case.workflow_id] = resolved
        case.workflow_reference = resolved
        esc_updated += 1

    session.flush()
    return BackfillSummary(
        pre_existing_references=pre_existing,
        highest_existing_id=highest_id,
        discovered_distinct_workflows=len(discovered),
        workflows_assigned=assigned_count,
        escalation_cases_updated=esc_updated,
        applied=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Idempotently backfill sequential WF-XXXXXX references for existing workflows."
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Commit changes to PostgreSQL (default is dry-run).",
    )
    args = parser.parse_args()

    if args.apply:
        with SessionLocal.begin() as session:
            summary = run_backfill(session, apply=True)
    else:
        with SessionLocal() as session:
            summary = run_backfill(session, apply=False)

    print(
        f"applied={summary.applied} "
        f"pre_existing_references={summary.pre_existing_references} "
        f"highest_existing_id={summary.highest_existing_id} "
        f"discovered_distinct_workflows={summary.discovered_distinct_workflows} "
        f"workflows_assigned={summary.workflows_assigned} "
        f"escalation_cases_updated={summary.escalation_cases_updated}"
    )


if __name__ == "__main__":
    main()

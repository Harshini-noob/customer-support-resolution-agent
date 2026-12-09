"""add workflow_references table and backfill historical workflows

Revision ID: f3b8c9d2e1a4
Revises: d8f3a1c2e4b5
Create Date: 2026-12-08 20:55:00.000000
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from alembic import op
import sqlalchemy as sa


revision = "f3b8c9d2e1a4"
down_revision = "d8f3a1c2e4b5"
branch_labels = None
depends_on = None


def _collect_checkpoint_threads(checkpoint_db: Path) -> dict[str, tuple[str, int | None]]:
    """Read historical thread_ids (and optional started_at/customer_id) from checkpoints.db read-only."""
    if not checkpoint_db.exists():
        return {}
    uri = f"file:{checkpoint_db.as_posix()}?mode=ro"
    found: dict[str, tuple[str, int | None]] = {}
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='checkpoints'"
        )
        if cur.fetchone() is None:
            return {}
        cur.execute(
            "SELECT thread_id, MIN(checkpoint_id) FROM checkpoints GROUP BY thread_id ORDER BY MIN(checkpoint_id) ASC"
        )
        for thread_id, min_cp_id in cur.fetchall():
            if thread_id and isinstance(thread_id, str):
                found[thread_id] = (str(min_cp_id or ""), None)
    finally:
        conn.close()
    return found


def upgrade() -> None:
    op.create_table(
        "workflow_references",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("thread_id", sa.String(length=128), nullable=False),
        sa.Column("reference_number", sa.String(length=32), nullable=False),
        sa.Column("customer_id", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_workflow_references")),
        sa.UniqueConstraint("thread_id", name=op.f("uq_workflow_references_thread_id")),
        sa.UniqueConstraint(
            "reference_number", name=op.f("uq_workflow_references_reference_number")
        ),
    )
    op.create_index(
        op.f("ix_workflow_references_thread_id"),
        "workflow_references",
        ["thread_id"],
        unique=True,
    )
    op.create_index(
        op.f("ix_workflow_references_reference_number"),
        "workflow_references",
        ["reference_number"],
        unique=True,
    )
    op.create_index(
        op.f("ix_workflow_references_customer_id"),
        "workflow_references",
        ["customer_id"],
        unique=False,
    )

    bind = op.get_bind()

    # Collect existing workflow_ids from PostgreSQL tables with earliest timestamps.
    pg_rows: dict[str, tuple[datetime, int | None]] = {}
    for sql in (
        "SELECT workflow_id, MIN(created_at), MIN(customer_id) FROM approval_requests GROUP BY workflow_id",
        "SELECT workflow_id, MIN(created_at), MIN(customer_id) FROM audit_events GROUP BY workflow_id",
        "SELECT workflow_id, MIN(created_at), MIN(customer_id) FROM refund_transactions GROUP BY workflow_id",
    ):
        for wf_id, ts, cust_id in bind.execute(sa.text(sql)).fetchall():
            if not wf_id:
                continue
            prev = pg_rows.get(wf_id)
            if prev is None or (ts is not None and ts < prev[0]):
                pg_rows[wf_id] = (ts or datetime.now(UTC), cust_id)

    cp_rows = _collect_checkpoint_threads(Path("data/workflows/checkpoints.db"))

    all_thread_ids = set(pg_rows.keys()) | set(cp_rows.keys())
    if all_thread_ids:
        def _sort_key(tid: str) -> tuple[int, str, str]:
            if tid in pg_rows:
                return (0, pg_rows[tid][0].isoformat(), tid)
            return (1, cp_rows[tid][0], tid)

        ordered_ids = sorted(all_thread_ids, key=_sort_key)
        insert_stmt = sa.text(
            "INSERT INTO workflow_references (id, thread_id, reference_number, customer_id) "
            "VALUES (:id, :thread_id, :reference_number, :customer_id)"
        )
        for seq_idx, tid in enumerate(ordered_ids, start=1):
            cust_id = pg_rows[tid][1] if tid in pg_rows else None
            bind.execute(
                insert_stmt,
                {
                    "id": seq_idx,
                    "thread_id": tid,
                    "reference_number": f"WF-{seq_idx:06d}",
                    "customer_id": cust_id,
                },
            )

        if bind.dialect.name == "postgresql":
            bind.execute(
                sa.text(
                    "SELECT setval(pg_get_serial_sequence('workflow_references', 'id'), :max_id, true)"
                ),
                {"max_id": len(ordered_ids)},
            )


def downgrade() -> None:
    op.drop_index(
        op.f("ix_workflow_references_customer_id"), table_name="workflow_references"
    )
    op.drop_index(
        op.f("ix_workflow_references_reference_number"), table_name="workflow_references"
    )
    op.drop_index(
        op.f("ix_workflow_references_thread_id"), table_name="workflow_references"
    )
    op.drop_table("workflow_references")

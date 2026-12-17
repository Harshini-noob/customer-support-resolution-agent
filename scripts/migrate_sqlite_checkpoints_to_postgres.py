"""Idempotent read-only SQLite -> PostgreSQL workflow checkpoint migration tool.

Default mode is dry-run (zero PostgreSQL writes). Pass --apply to copy latest
checkpoint tuples into LangGraph's PostgreSQL tables and populate the indexed
`workflows` projection table while leaving the source SQLite file untouched.
"""

from __future__ import annotations

import argparse
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.core.config import settings
from app.db.session import SessionLocal
from app.repositories.workflow_record_repository import WorkflowRecordRepository
from app.repositories.workflow_reference_repository import WorkflowReferenceRepository
from app.workflows.checkpointer import build_postgres_checkpointer_conninfo


def _parse_iso(raw: object) -> datetime | None:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo is not None else raw.replace(tzinfo=UTC)
    if isinstance(raw, str) and raw.strip():
        text = raw.strip()
        if text.endswith("Z"):
            text = f"{text[:-1]}+00:00"
        try:
            dt = datetime.fromisoformat(text)
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
        except ValueError:
            return None
    return None


def migrate_checkpoints(
    *,
    sqlite_path: Path,
    apply: bool = False,
) -> dict[str, int]:
    if not sqlite_path.exists():
        raise FileNotFoundError(f"SQLite checkpoint DB not found: {sqlite_path}")

    uri = f"file:{sqlite_path.resolve().as_posix()}?mode=ro"
    src_conn = sqlite3.connect(uri, uri=True)
    try:
        src_saver = SqliteSaver(src_conn)
        latest_by_thread = {}
        for cp_tuple in src_saver.list(None):
            tid = cp_tuple.config.get("configurable", {}).get("thread_id")
            if not isinstance(tid, str) or not tid or tid in latest_by_thread:
                continue
            latest_by_thread[tid] = cp_tuple
    finally:
        src_conn.close()

    stats = {
        "sqlite_threads": len(latest_by_thread),
        "checkpoints_migrated": 0,
        "checkpoints_skipped_existing": 0,
        "workflow_records_upserted": 0,
        "workflow_records_skipped_missing_customer": 0,
    }

    if not apply:
        return stats

    dsn = build_postgres_checkpointer_conninfo()
    with ConnectionPool(
        conninfo=dsn,
        min_size=1,
        max_size=2,
        timeout=10.0,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
            "connect_timeout": 5,
        },
        open=True,
    ) as pool:
        dst_saver = PostgresSaver(pool)
        dst_saver.setup()

        with SessionLocal.begin() as db:
            ref_repo = WorkflowReferenceRepository(db)
            rec_repo = WorkflowRecordRepository(db)
            ref_map = ref_repo.get_reference_map(list(latest_by_thread.keys()))

            for tid, cp_tuple in latest_by_thread.items():
                existing = dst_saver.get_tuple({"configurable": {"thread_id": tid}})
                if existing is not None:
                    stats["checkpoints_skipped_existing"] += 1
                else:
                    dst_saver.put(
                        {
                            "configurable": {
                                "thread_id": tid,
                                "checkpoint_ns": cp_tuple.config.get("configurable", {}).get(
                                    "checkpoint_ns", ""
                                ),
                            }
                        },
                        cp_tuple.checkpoint,
                        cp_tuple.metadata,
                        cp_tuple.checkpoint.get("channel_versions", {}),
                    )
                    stats["checkpoints_migrated"] += 1

                values = cp_tuple.checkpoint.get("channel_values", {})
                customer_id = values.get("customer_id")
                if not isinstance(customer_id, int):
                    stats["workflow_records_skipped_missing_customer"] += 1
                    continue
                rec_repo.upsert(
                    thread_id=tid,
                    customer_id=customer_id,
                    workflow_status=str(values.get("workflow_status") or "pending"),
                    current_stage=str(values.get("current_stage") or "initialization"),
                    workflow_reference=ref_map.get(tid),
                    order_id=values.get("order_id")
                    if isinstance(values.get("order_id"), int)
                    else None,
                    created_at=_parse_iso(values.get("started_at")),
                    updated_at=_parse_iso(values.get("updated_at")),
                )
                stats["workflow_records_upserted"] += 1

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copy latest LangGraph SQLite checkpoints into PostgreSQL."
    )
    parser.add_argument(
        "--sqlite-path",
        type=Path,
        default=Path(settings.WORKFLOW_CHECKPOINT_DB_PATH),
    )
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    result = migrate_checkpoints(sqlite_path=args.sqlite_path, apply=args.apply)
    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"[{mode}] Migration summary: {result}")


if __name__ == "__main__":
    main()

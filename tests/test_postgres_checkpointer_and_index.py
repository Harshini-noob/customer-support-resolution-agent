from __future__ import annotations

import uuid
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.deployment import validate_runtime_deployment
from app.db.session import SessionLocal, engine
from app.repositories.workflow_record_repository import WorkflowRecordRepository
from app.tools.context import create_trusted_customer_context
from app.workflows.checkpointer import (
    open_postgres_checkpointer,
    open_sqlite_checkpointer,
)
from app.workflows.service import SupportWorkflowService
from app.workflows.state import WorkflowStage, WorkflowStatus
from scripts.migrate_sqlite_checkpoints_to_postgres import migrate_checkpoints


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


@pytest.mark.anyio
async def test_postgres_checkpointer_round_trip_and_cleanup() -> None:
    tid = f"pg_ckpt_test_{uuid.uuid4().hex}"
    async with open_postgres_checkpointer(min_size=1, max_size=2, setup=True) as saver:
        cfg = {"configurable": {"thread_id": tid, "checkpoint_ns": ""}}
        await saver.aput(
            cfg,
            {
                "v": 1,
                "ts": datetime.now(UTC).isoformat(),
                "id": str(uuid.uuid4()),
                "channel_values": {
                    "thread_id": tid,
                    "customer_id": 777,
                    "workflow_status": WorkflowStatus.COMPLETED.value,
                    "current_stage": WorkflowStage.COMPLETED.value,
                },
                "channel_versions": {"workflow_status": "1"},
                "versions_seen": {},
            },
            {"source": "loop", "step": 1, "parents": {}},
            {"workflow_status": "1"},
        )
        loaded = await saver.aget_tuple({"configurable": {"thread_id": tid}})
        assert loaded is not None
        assert loaded.checkpoint["channel_values"]["customer_id"] == 777
        await saver.adelete_thread(tid)
        assert await saver.aget_tuple({"configurable": {"thread_id": tid}}) is None


def test_workflow_record_repository_upsert_and_paginated_listing(
    db_session: Session,
) -> None:
    repo = WorkflowRecordRepository(db_session)
    cid = 987654
    t0 = datetime.now(UTC) - timedelta(minutes=10)
    t1 = datetime.now(UTC) - timedelta(minutes=5)
    t2 = datetime.now(UTC)

    tid1 = f"idx_wf_{uuid.uuid4().hex[:12]}"
    tid2 = f"idx_wf_{uuid.uuid4().hex[:12]}"
    other_tid = f"idx_wf_{uuid.uuid4().hex[:12]}"

    row1 = repo.upsert(
        thread_id=tid1,
        customer_id=cid,
        workflow_status="awaiting_approval",
        current_stage="awaiting_approval",
        workflow_reference=f"WF-T{uuid.uuid4().hex[:6].upper()}",
        order_id=101,
        created_at=t0,
        updated_at=t0,
    )
    orig_ref = row1.workflow_reference
    # Updating status preserves immutable workflow_reference
    updated = repo.upsert(
        thread_id=tid1,
        customer_id=cid,
        workflow_status="completed",
        current_stage="completed",
        workflow_reference="WF-SHOULD-NOT-OVERWRITE",
        updated_at=t1,
    )
    assert updated.workflow_reference == orig_ref
    assert updated.workflow_status == "completed"

    repo.upsert(
        thread_id=tid2,
        customer_id=cid,
        workflow_status="escalated",
        current_stage="escalation",
        order_id=102,
        created_at=t2,
        updated_at=t2,
    )
    repo.upsert(
        thread_id=other_tid,
        customer_id=cid + 1,
        workflow_status="completed",
        current_stage="completed",
        created_at=t2,
        updated_at=t2,
    )

    page = repo.list_by_customer(cid, offset=0, limit=1)
    assert len(page) == 1
    assert page[0].thread_id == tid2
    page2 = repo.list_by_customer(cid, offset=1, limit=1)
    assert len(page2) == 1
    assert page2[0].thread_id == tid1


@pytest.mark.anyio
async def test_list_workflows_for_customer_uses_index_without_alist_scan(
    db_session: Session,
) -> None:
    repo = WorkflowRecordRepository(db_session)
    cid = 445566
    tid = f"fast_list_{uuid.uuid4().hex[:12]}"
    repo.upsert(
        thread_id=tid,
        customer_id=cid,
        workflow_status="completed",
        current_stage="completed",
        workflow_reference=f"WF-I{uuid.uuid4().hex[:6].upper()}",
    )

    class _NoScanCheckpointer:
        async def alist(self, *_args, **_kwargs):
            raise AssertionError("alist(None) must NOT be called when workflow_record_repo is wired")
            yield  # pragma: no cover

    class _FakeSnapshot:
        def __init__(self) -> None:
            now = datetime.now(UTC).isoformat()
            self.values = {
                "thread_id": tid,
                "customer_id": cid,
                "customer_request": "status check",
                "workflow_status": "completed",
                "current_stage": "completed",
                "started_at": now,
                "updated_at": now,
                "node_sequence": [],
                "errors": [],
            }
            self.next = ()

    class _FakeGraph:
        async def aget_state(self, cfg):
            assert cfg["configurable"]["thread_id"] == tid
            return _FakeSnapshot()

    svc = SupportWorkflowService.__new__(SupportWorkflowService)
    svc._checkpointer = _NoScanCheckpointer()
    svc._graph = _FakeGraph()
    svc._workflow_record_repo = repo
    svc._workflow_ref_repo = None
    svc._audit_service = None

    ctx = create_trusted_customer_context(cid, auth_source="test", authenticated=True)
    items = await svc.list_workflows_for_customer(context=ctx, offset=0, limit=10)
    assert len(items) == 1
    assert items[0].thread_id == tid


def test_postgres_backend_allows_multi_worker_deployment() -> None:
    cfg = Settings(
        _env_file=None,
        APP_ENV="production",
        DEBUG=False,
        WORKFLOW_CHECKPOINT_BACKEND="postgres",
        AUTH_JWT_SECRET="s3cr3t-prod-signing-key-with-more-than-32-bytes!",
        POSTGRES_PASSWORD="strong-db-pass-987654",
        METRICS_BEARER_TOKEN="metrics-scrape-token-with-enough-entropy-1234",
    )
    validate_runtime_deployment(
        cfg,
        env={"WEB_CONCURRENCY": "4", "UVICORN_WORKERS": "4"},
        argv=["uvicorn", "app.main:app", "--workers", "4"],
    )


@pytest.mark.anyio
async def test_migrate_sqlite_checkpoints_dry_run_and_apply_is_idempotent(
    tmp_path: Path,
) -> None:
    sqlite_file = tmp_path / "source.db"
    tid = f"mig_test_{uuid.uuid4().hex}"
    async with open_sqlite_checkpointer(sqlite_file) as src:
        await src.aput(
            {"configurable": {"thread_id": tid, "checkpoint_ns": ""}},
            {
                "v": 1,
                "ts": datetime.now(UTC).isoformat(),
                "id": str(uuid.uuid4()),
                "channel_values": {
                    "thread_id": tid,
                    "customer_id": 888999,
                    "order_id": 123,
                    "workflow_status": "escalated",
                    "current_stage": "escalation",
                    "started_at": datetime.now(UTC).isoformat(),
                    "updated_at": datetime.now(UTC).isoformat(),
                },
                "channel_versions": {"workflow_status": "1"},
                "versions_seen": {},
            },
            {"source": "loop", "step": 1, "parents": {}},
            {"workflow_status": "1"},
        )

    before_bytes = sqlite_file.read_bytes()
    dry = migrate_checkpoints(sqlite_path=sqlite_file, apply=False)
    assert dry["sqlite_threads"] == 1
    assert dry["checkpoints_migrated"] == 0

    try:
        applied = migrate_checkpoints(sqlite_path=sqlite_file, apply=True)
        assert applied["checkpoints_migrated"] == 1
        assert applied["workflow_records_upserted"] == 1

        rerun = migrate_checkpoints(sqlite_path=sqlite_file, apply=True)
        assert rerun["checkpoints_migrated"] == 0
        assert rerun["checkpoints_skipped_existing"] == 1
        assert sqlite_file.read_bytes() == before_bytes
    finally:
        async with open_postgres_checkpointer(min_size=1, max_size=2, setup=True) as dst:
            await dst.adelete_thread(tid)
        with SessionLocal.begin() as cleanup_db:
            cleanup_db.execute(
                text("DELETE FROM workflows WHERE thread_id = :t"), {"t": tid}
            )


def test_shared_checkpointer_pool_is_only_reused_on_its_owning_event_loop() -> None:
    """psycopg async pools hold loop-bound locks: a second event loop must get a scoped pool."""
    import asyncio

    from app.workflows import checkpointer as ckpt

    async def _init() -> object:
        return await ckpt.init_app_checkpointer(
            Settings(WORKFLOW_CHECKPOINT_BACKEND="postgres")
        )

    owner_loop = asyncio.new_event_loop()
    try:
        shared = owner_loop.run_until_complete(_init())
        assert shared is not None

        async def _same_loop() -> object:
            return ckpt.get_app_checkpointer()

        assert owner_loop.run_until_complete(_same_loop()) is shared

        async def _other_loop() -> tuple[object, bool]:
            assert ckpt.get_app_checkpointer() is None
            async with ckpt.open_workflow_checkpointer() as scoped:
                tid = f"pg_ckpt_loop_{uuid.uuid4().hex}"
                await scoped.aget_tuple({"configurable": {"thread_id": tid, "checkpoint_ns": ""}})
                return scoped, scoped is shared

        scoped, reused = asyncio.run(_other_loop())
        assert scoped is not None
        assert reused is False
    finally:
        owner_loop.run_until_complete(ckpt.close_app_checkpointer())
        owner_loop.close()
    assert ckpt.get_app_checkpointer() is None

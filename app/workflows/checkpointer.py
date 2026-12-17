from __future__ import annotations

import asyncio
import sys
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool, ConnectionPool

from app.core.config import Settings, settings
from app.db.session import build_database_url

_app_checkpointer: BaseCheckpointSaver[Any] | None = None
_app_pool: AsyncConnectionPool[Any] | ConnectionPool[Any] | None = None


def _normalize_host(host: str | None) -> str | None:
    if sys.platform == "win32" and host and host.strip().lower() == "localhost":
        return "127.0.0.1"
    return host


def build_postgres_checkpointer_conninfo(cfg: Settings | None = None) -> str:
    """Build a psycopg libpq URL from configured database settings (never log this string)."""
    url = build_database_url() if cfg is None else _url_from_settings(cfg)
    driver = url.drivername.split("+", 1)[0] if url.drivername else "postgresql"
    pg_url = url.set(drivername=driver or "postgresql", host=_normalize_host(url.host))
    return pg_url.render_as_string(hide_password=False)


def _url_from_settings(cfg: Settings):
    from sqlalchemy import URL
    from sqlalchemy.engine import make_url

    if cfg.DATABASE_URL is not None:
        parsed = make_url(cfg.DATABASE_URL.get_secret_value())
        return URL.create(
            drivername="postgresql",
            username=parsed.username or cfg.POSTGRES_USER,
            password=parsed.password
            or (
                cfg.POSTGRES_PASSWORD.get_secret_value()
                if cfg.POSTGRES_PASSWORD is not None
                else None
            ),
            host=parsed.host or cfg.POSTGRES_HOST,
            port=parsed.port or cfg.POSTGRES_PORT,
            database=parsed.database or cfg.POSTGRES_DB,
        )
    return URL.create(
        drivername="postgresql",
        username=cfg.POSTGRES_USER,
        password=(
            cfg.POSTGRES_PASSWORD.get_secret_value()
            if cfg.POSTGRES_PASSWORD is not None
            else None
        ),
        host=cfg.POSTGRES_HOST,
        port=cfg.POSTGRES_PORT,
        database=cfg.POSTGRES_DB,
    )


def _is_windows_proactor_loop() -> bool:
    if sys.platform != "win32":
        return False
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return False
    return isinstance(loop, asyncio.ProactorEventLoop)


class _ThreadPoolPostgresCheckpointer(BaseCheckpointSaver[Any]):
    """Async wrapper over PostgresSaver for Windows ProactorEventLoop compatibility.

    Uses the exact same PostgreSQL schema and psycopg ConnectionPool as AsyncPostgresSaver,
    offloading blocking driver calls via asyncio.to_thread so default `uvicorn` works on
    Windows without forcing SelectorEventLoop flags.
    """

    def __init__(self, pool: ConnectionPool[Any]) -> None:
        self._saver = PostgresSaver(pool)
        super().__init__(serde=self._saver.serde)

    def setup(self) -> None:
        self._saver.setup()

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self._saver.get_tuple(config)

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        return self._saver.list(config, filter=filter, before=before, limit=limit)

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return self._saver.put(config, checkpoint, metadata, new_versions)

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self._saver.put_writes(config, writes, task_id, task_path=task_path)

    def delete_thread(self, thread_id: str) -> None:
        self._saver.delete_thread(thread_id)

    def get_next_version(self, current: str | None, channel: None) -> str:
        return self._saver.get_next_version(current, channel)

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.to_thread(self._saver.get_tuple, config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        items = await asyncio.to_thread(
            lambda: list(
                self._saver.list(config, filter=filter, before=before, limit=limit)
            )
        )
        for item in items:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.to_thread(
            self._saver.put, config, checkpoint, metadata, new_versions
        )

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.to_thread(
            self._saver.put_writes, config, writes, task_id, task_path
        )

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.to_thread(self._saver.delete_thread, thread_id)


@asynccontextmanager
async def open_postgres_checkpointer(
    conninfo: str | None = None,
    *,
    min_size: int | None = None,
    max_size: int | None = None,
    setup: bool = True,
) -> AsyncIterator[BaseCheckpointSaver[Any]]:
    """Open a pooled PostgreSQL LangGraph checkpointer safe for multi-worker deployments."""
    dsn = conninfo or build_postgres_checkpointer_conninfo()
    pool_min = (
        settings.WORKFLOW_CHECKPOINT_POOL_MIN_SIZE if min_size is None else min_size
    )
    pool_max = (
        settings.WORKFLOW_CHECKPOINT_POOL_MAX_SIZE if max_size is None else max_size
    )
    conn_kwargs: dict[str, Any] = {
        "autocommit": True,
        "prepare_threshold": 0,
        "row_factory": dict_row,
        "connect_timeout": 5,
    }

    if _is_windows_proactor_loop():
        pool = ConnectionPool(
            conninfo=dsn,
            min_size=pool_min,
            max_size=pool_max,
            timeout=10.0,
            kwargs=conn_kwargs,
            open=False,
        )
        await asyncio.to_thread(pool.open, True, 10.0)
        try:
            wrapper = _ThreadPoolPostgresCheckpointer(pool)
            if setup:
                await asyncio.to_thread(wrapper.setup)
            yield wrapper
        finally:
            await asyncio.to_thread(pool.close)
        return

    async with AsyncConnectionPool(
        conninfo=dsn,
        min_size=pool_min,
        max_size=pool_max,
        kwargs=conn_kwargs,
        open=True,
    ) as pool:
        saver = AsyncPostgresSaver(pool)
        if setup:
            await saver.setup()
        yield saver


@asynccontextmanager
async def open_sqlite_checkpointer(
    db_path: str | Path | None = None,
) -> AsyncIterator[AsyncSqliteSaver]:
    """Open a legacy AsyncSqliteSaver (single-worker local fallback and fast unit tests)."""
    raw_path = str(db_path or settings.WORKFLOW_CHECKPOINT_DB_PATH)
    if raw_path != ":memory:":
        Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(raw_path) as saver:
        yield saver


async def init_app_checkpointer(cfg: Settings | None = None) -> BaseCheckpointSaver[Any] | None:
    """Initialize a process-shared PostgreSQL checkpointer pool during FastAPI lifespan."""
    global _app_checkpointer, _app_pool
    active = cfg or settings
    if active.WORKFLOW_CHECKPOINT_BACKEND != "postgres":
        return None
    if _app_checkpointer is not None:
        return _app_checkpointer

    dsn = build_postgres_checkpointer_conninfo(active)
    conn_kwargs: dict[str, Any] = {
        "autocommit": True,
        "prepare_threshold": 0,
        "row_factory": dict_row,
        "connect_timeout": 5,
    }

    if _is_windows_proactor_loop():
        pool = ConnectionPool(
            conninfo=dsn,
            min_size=active.WORKFLOW_CHECKPOINT_POOL_MIN_SIZE,
            max_size=active.WORKFLOW_CHECKPOINT_POOL_MAX_SIZE,
            timeout=10.0,
            kwargs=conn_kwargs,
            open=False,
        )
        await asyncio.to_thread(pool.open, True, 10.0)
        wrapper = _ThreadPoolPostgresCheckpointer(pool)
        await asyncio.to_thread(wrapper.setup)
        _app_pool = pool
        _app_checkpointer = wrapper
        return wrapper

    apool = AsyncConnectionPool(
        conninfo=dsn,
        min_size=active.WORKFLOW_CHECKPOINT_POOL_MIN_SIZE,
        max_size=active.WORKFLOW_CHECKPOINT_POOL_MAX_SIZE,
        kwargs=conn_kwargs,
        open=False,
    )
    await apool.open(wait=True)
    saver = AsyncPostgresSaver(apool)
    await saver.setup()
    _app_pool = apool
    _app_checkpointer = saver
    return saver


def get_app_checkpointer() -> BaseCheckpointSaver[Any] | None:
    """Return the lifespan-managed checkpointer pool when active."""
    return _app_checkpointer


async def close_app_checkpointer() -> None:
    """Close the process-shared PostgreSQL checkpointer pool on shutdown."""
    global _app_checkpointer, _app_pool
    pool = _app_pool
    _app_checkpointer = None
    _app_pool = None
    if pool is None:
        return
    if isinstance(pool, AsyncConnectionPool):
        await pool.close()
    else:
        await asyncio.to_thread(pool.close)


@asynccontextmanager
async def open_workflow_checkpointer(
    cfg: Settings | None = None,
) -> AsyncIterator[BaseCheckpointSaver[Any]]:
    """Yield the lifespan checkpointer pool, or open a scoped one matching config."""
    active = cfg or settings
    shared = get_app_checkpointer()
    if shared is not None and active.WORKFLOW_CHECKPOINT_BACKEND == "postgres":
        yield shared
        return
    if active.WORKFLOW_CHECKPOINT_BACKEND == "postgres":
        async with open_postgres_checkpointer(
            build_postgres_checkpointer_conninfo(active),
            min_size=active.WORKFLOW_CHECKPOINT_POOL_MIN_SIZE,
            max_size=active.WORKFLOW_CHECKPOINT_POOL_MAX_SIZE,
        ) as saver:
            yield saver
        return
    async with open_sqlite_checkpointer(active.WORKFLOW_CHECKPOINT_DB_PATH) as saver:
        yield saver

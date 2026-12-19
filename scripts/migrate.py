"""One-shot schema migration step for deployments.

Runs, in order:
  1. ``alembic upgrade head`` (application schema, incl. the pgvector extension), and
  2. LangGraph's PostgreSQL checkpoint-table setup (idempotent).

Run it once per release *before* starting the web workers (which should then use
WORKFLOW_CHECKPOINT_AUTO_SETUP=false). It never deletes or rewrites existing rows and
never migrates legacy SQLite checkpoints (see scripts/migrate_sqlite_checkpoints_to_postgres.py).

    python -m scripts.migrate            # apply
    python -m scripts.migrate --check    # print current vs head revision, change nothing
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine

from app.core.config import settings
from app.db.session import build_database_url
from app.workflows.checkpointer import build_postgres_checkpointer_conninfo, open_postgres_checkpointer

_ROOT = Path(__file__).resolve().parents[1]


def _alembic_config() -> Config:
    cfg = Config(str(_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(_ROOT / "alembic"))
    return cfg


def _revisions() -> tuple[str | None, str | None]:
    head = ScriptDirectory.from_config(_alembic_config()).get_current_head()
    engine = create_engine(build_database_url(), pool_pre_ping=True)
    try:
        with engine.connect() as conn:
            current = MigrationContext.configure(conn).get_current_revision()
    finally:
        engine.dispose()
    return current, head


async def _setup_checkpointer() -> None:
    async with open_postgres_checkpointer(
        build_postgres_checkpointer_conninfo(settings), min_size=1, max_size=1, setup=True
    ):
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="report revisions only")
    args = parser.parse_args(argv)

    db_name = build_database_url().database
    current, head = _revisions()
    print(f"database={db_name} current_revision={current} head_revision={head}")
    if args.check:
        return 0 if current == head else 1

    command.upgrade(_alembic_config(), "head")
    if settings.WORKFLOW_CHECKPOINT_BACKEND == "postgres":
        asyncio.run(_setup_checkpointer())
        print("checkpoint tables: ok")
    current, head = _revisions()
    print(f"database={db_name} current_revision={current} head_revision={head}")
    return 0 if current == head else 1


if __name__ == "__main__":
    sys.exit(main())

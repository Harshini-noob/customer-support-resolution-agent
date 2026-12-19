import pytest
from unittest.mock import patch

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db.session import SessionLocal, engine, get_db


def test_database_engine_connection() -> None:
    with engine.connect() as connection:
        result = connection.execute(text("SELECT 1"))
        assert result.scalar_one() == 1


def test_database_session_select_one() -> None:
    db = SessionLocal()
    try:
        result = db.execute(text("SELECT 1"))
        assert result.scalar_one() == 1
    finally:
        db.close()


def test_get_db_yields_session_and_closes_on_cleanup() -> None:
    gen = get_db()
    db = next(gen)
    assert isinstance(db, Session)
    assert db.execute(text("SELECT 1")).scalar_one() == 1

    with patch.object(db, "close", wraps=db.close) as close_spy:
        gen.close()
        close_spy.assert_called_once()


@pytest.mark.parametrize(
    "raw",
    [
        "postgres://u:pw@db.example.com:5432/resolveai",
        "postgresql://u:pw@db.example.com:5432/resolveai",
        "postgresql+psycopg://u:pw@db.example.com:5432/resolveai",
    ],
)
def test_platform_database_urls_use_installed_psycopg3_driver(monkeypatch, raw: str) -> None:
    from pydantic import SecretStr

    import app.db.session as session_mod
    from app.core.config import Settings
    from app.workflows.checkpointer import build_postgres_checkpointer_conninfo

    monkeypatch.setattr(session_mod.settings, "DATABASE_URL", SecretStr(raw))
    url = session_mod.build_database_url()
    assert url.drivername == "postgresql+psycopg"
    assert (url.host, url.port, url.database, url.password) == ("db.example.com", 5432, "resolveai", "pw")
    conninfo = build_postgres_checkpointer_conninfo(Settings(_env_file=None, DATABASE_URL=SecretStr(raw)))
    assert conninfo.startswith("postgresql://") and "db.example.com:5432/resolveai" in conninfo

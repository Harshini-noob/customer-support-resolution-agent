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

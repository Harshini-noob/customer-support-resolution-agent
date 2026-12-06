from __future__ import annotations

import os
from collections.abc import Generator

import pytest
from sqlalchemy import URL, create_engine, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import Base
from app.db.session import build_database_url


def build_isolated_test_database_url() -> URL:
    """Build a dedicated test database URL and fail closed if it matches dev DB."""
    dev_url = build_database_url()
    dev_db_name = (dev_url.database or "").strip()

    raw_test_url = os.getenv("TEST_DATABASE_URL", "").strip()
    if raw_test_url:
        parsed = make_url(raw_test_url)
        test_url = URL.create(
            drivername=parsed.drivername or dev_url.drivername,
            username=parsed.username or dev_url.username,
            password=parsed.password or dev_url.password,
            host=parsed.host or dev_url.host,
            port=parsed.port or dev_url.port,
            database=parsed.database,
        )
    else:
        test_db_name = os.getenv("TEST_POSTGRES_DB", "resolveai_test").strip()
        if not test_db_name:
            raise RuntimeError(
                "TEST_POSTGRES_DB must not be empty; refusing to fall back to development DB."
            )
        test_url = dev_url.set(database=test_db_name)

    resolved_db = (test_url.database or "").strip()
    if not resolved_db or resolved_db == dev_db_name or resolved_db == "resolveai":
        raise RuntimeError(
            f"Test database ({resolved_db!r}) must be isolated from development database ({dev_db_name!r})."
        )
    return test_url


@pytest.fixture(scope="session")
def test_db_engine() -> Generator[Engine, None, None]:
    """Provide a dedicated, isolated SQLAlchemy engine for tests requiring a clean DB."""
    dev_db_name = (build_database_url().database or "").strip()
    test_url = build_isolated_test_database_url()
    eng = create_engine(
        test_url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 2},
    )
    try:
        with eng.connect() as conn:
            actual_db = conn.execute(text("SELECT current_database()")).scalar()
            if not actual_db or actual_db == dev_db_name or actual_db == "resolveai":
                raise RuntimeError(
                    f"Connected database {actual_db!r} is not isolated from development database."
                )
        Base.metadata.create_all(bind=eng, checkfirst=True)
        yield eng
    finally:
        eng.dispose()


@pytest.fixture()
def isolated_db_session(test_db_engine: Engine) -> Generator[Session, None, None]:
    """Provide a transactional session on the isolated test database."""
    connection = test_db_engine.connect()
    transaction = connection.begin()
    TestSessionLocal = sessionmaker(
        bind=connection,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )
    session = TestSessionLocal()
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()

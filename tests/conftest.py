from __future__ import annotations

import os
import sys
from collections.abc import Generator

import pytest
from pydantic import SecretStr
from sqlalchemy import URL, create_engine, text
from sqlalchemy.engine import Engine, make_url
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

import app.core.config as app_config

# Import langgraph's serializer now, while app/__init__.py's narrow filter for its
# import-time allowed_objects pending-deprecation notice is active (pytest resets warning
# filters per collection phase, so a first import during collection would re-surface it).
import langgraph.checkpoint.serde.jsonplus  # noqa: E402,F401

_FORBIDDEN_TEST_DB_NAMES: frozenset[str] = frozenset(
    {"resolveai", "prod", "production"}
)
_PRODUCTION_ENV_NAMES: frozenset[str] = frozenset({"production", "prod"})


def _build_url_from_settings(cfg: app_config.Settings) -> URL:
    """Build a SQLAlchemy URL from Settings without importing app.db.session."""
    if cfg.DATABASE_URL is not None:
        parsed = make_url(cfg.DATABASE_URL.get_secret_value())
        return URL.create(
            drivername=parsed.drivername or "postgresql+psycopg",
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
        drivername="postgresql+psycopg",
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


# Capture original configured DB identity BEFORE redirecting process settings to test DB.
_INITIAL_SETTINGS = app_config.Settings()
_CONFIGURED_APP_ENV = (_INITIAL_SETTINGS.APP_ENV or "").strip().lower()
_CONFIGURED_DEV_URL = _build_url_from_settings(_INITIAL_SETTINGS)
_CONFIGURED_DEV_DB_NAME = (_CONFIGURED_DEV_URL.database or "").strip()


def _validate_isolated_db_name(db_name: str, *, dev_db_name: str) -> None:
    cleaned = db_name.strip()
    lowered = cleaned.lower()
    if not cleaned:
        raise RuntimeError(
            "Test database name must not be empty; refusing to fall back to development DB."
        )
    if lowered == dev_db_name.strip().lower() or lowered in _FORBIDDEN_TEST_DB_NAMES:
        raise RuntimeError(
            f"Test database ({cleaned!r}) must be isolated from development database ({dev_db_name!r})."
        )


def build_isolated_test_database_url() -> URL:
    """Build a dedicated test database URL and fail closed if it matches dev or prod DB."""
    if _CONFIGURED_APP_ENV in _PRODUCTION_ENV_NAMES and not os.getenv(
        "TEST_DATABASE_URL", ""
    ).strip():
        raise RuntimeError(
            "Refusing to run automated tests while APP_ENV is production without an explicit "
            "isolated TEST_DATABASE_URL."
        )

    has_raw_test_url = "TEST_DATABASE_URL" in os.environ
    raw_test_url = os.getenv("TEST_DATABASE_URL", "").strip()
    if has_raw_test_url:
        if not raw_test_url:
            raise RuntimeError(
                "TEST_DATABASE_URL must not be empty; refusing to fall back to development DB."
            )
        parsed = make_url(raw_test_url)
        test_url = URL.create(
            drivername=parsed.drivername or _CONFIGURED_DEV_URL.drivername,
            username=parsed.username or _CONFIGURED_DEV_URL.username,
            password=parsed.password or _CONFIGURED_DEV_URL.password,
            host=parsed.host or _CONFIGURED_DEV_URL.host,
            port=parsed.port or _CONFIGURED_DEV_URL.port,
            database=parsed.database,
        )
    else:
        has_test_db = "TEST_POSTGRES_DB" in os.environ
        test_db_name = os.getenv("TEST_POSTGRES_DB", "resolveai_test").strip()
        if has_test_db and not test_db_name:
            raise RuntimeError(
                "TEST_POSTGRES_DB must not be empty; refusing to fall back to development DB."
            )
        if not test_db_name:
            raise RuntimeError(
                "TEST_POSTGRES_DB must not be empty; refusing to fall back to development DB."
            )
        test_url = _CONFIGURED_DEV_URL.set(database=test_db_name)

    _validate_isolated_db_name(test_url.database or "", dev_db_name=_CONFIGURED_DEV_DB_NAME)
    return test_url


def _activate_isolated_test_database() -> URL:
    """Redirect app config and SQLAlchemy session defaults to the isolated test DB."""
    test_url = build_isolated_test_database_url()
    rendered = test_url.render_as_string(hide_password=False)
    test_db_name = str(test_url.database)

    os.environ["POSTGRES_DB"] = test_db_name
    os.environ["DATABASE_URL"] = rendered
    app_config.get_settings.cache_clear()
    app_config.settings.POSTGRES_DB = test_db_name
    app_config.settings.DATABASE_URL = SecretStr(rendered)

    if "app.db.session" in sys.modules:
        import app.db.session as db_session_mod

        current_db = (db_session_mod.engine.url.database or "").strip()
        if current_db.lower() != test_db_name.lower():
            old_engine = db_session_mod.engine
            new_engine = create_engine(
                test_url,
                pool_pre_ping=True,
                pool_size=5,
                max_overflow=10,
                pool_recycle=1800,
                connect_args={"connect_timeout": 2},
            )
            db_session_mod.engine = new_engine
            db_session_mod.SessionLocal.configure(bind=new_engine)
            old_engine.dispose()

    return test_url


_ISOLATED_TEST_URL = _activate_isolated_test_database()

from app.db.models import Base  # noqa: E402
import app.db.session as _db_session_mod  # noqa: E402


def _ensure_isolated_test_schema(eng: Engine) -> None:
    """Ensure tables plus Alembic-managed PG trigger and HNSW index exist on test DB only."""
    with eng.begin() as conn:
        actual_db = conn.execute(text("SELECT current_database()")).scalar()
        _validate_isolated_db_name(str(actual_db or ""), dev_db_name=_CONFIGURED_DEV_DB_NAME)
        if eng.dialect.name == "postgresql":
            # policy_chunks.embedding is VECTOR(768); a fresh test database (e.g. the CI
            # service container) does not have pgvector enabled yet.
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

    Base.metadata.create_all(bind=eng, checkfirst=True)
    if eng.dialect.name != "postgresql":
        return

    with eng.begin() as conn:
        actual_db = conn.execute(text("SELECT current_database()")).scalar()
        _validate_isolated_db_name(str(actual_db or ""), dev_db_name=_CONFIGURED_DEV_DB_NAME)
        conn.execute(
            text(
                """
                CREATE OR REPLACE FUNCTION prevent_published_policy_delete()
                RETURNS TRIGGER AS $$
                BEGIN
                    IF OLD.status IN ('published', 'archived') THEN
                        RAISE EXCEPTION 'Cannot delete published or archived policy document (id=%)', OLD.id
                            USING ERRCODE = 'restrict_violation';
                    END IF;
                    RETURN OLD;
                END;
                $$ LANGUAGE plpgsql;
                """
            )
        )
        conn.execute(
            text(
                """
                DO $$
                BEGIN
                    IF NOT EXISTS (
                        SELECT 1 FROM pg_trigger
                        WHERE tgname = 'trg_prevent_published_policy_delete'
                    ) THEN
                        CREATE TRIGGER trg_prevent_published_policy_delete
                        BEFORE DELETE ON policy_documents
                        FOR EACH ROW
                        EXECUTE FUNCTION prevent_published_policy_delete();
                    END IF;
                END;
                $$;
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE INDEX IF NOT EXISTS ix_policy_chunks_embedding_hnsw
                ON policy_chunks
                USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64);
                """
            )
        )


@pytest.fixture(scope="session", autouse=True)
def _verify_test_database_isolation() -> None:
    """Abort the pytest session immediately if app.db.session does not hit isolated test DB."""
    expected_db = (_ISOLATED_TEST_URL.database or "").strip()
    _validate_isolated_db_name(expected_db, dev_db_name=_CONFIGURED_DEV_DB_NAME)

    try:
        with _db_session_mod.engine.connect() as conn:
            actual_db = conn.execute(text("SELECT current_database()")).scalar()
    except SQLAlchemyError as exc:
        raise RuntimeError(
            f"Isolated test database {expected_db!r} is unavailable; refusing to fall back "
            "to development database. Ensure PostgreSQL is running and the dedicated test "
            "database exists."
        ) from exc

    _validate_isolated_db_name(str(actual_db or ""), dev_db_name=_CONFIGURED_DEV_DB_NAME)
    _ensure_isolated_test_schema(_db_session_mod.engine)


@pytest.fixture(scope="session")
def test_db_engine() -> Generator[Engine, None, None]:
    """Provide a dedicated, isolated SQLAlchemy engine for tests requiring a clean DB."""
    test_url = build_isolated_test_database_url()
    eng = create_engine(
        test_url,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 2},
    )
    try:
        try:
            with eng.connect() as conn:
                actual_db = conn.execute(text("SELECT current_database()")).scalar()
        except SQLAlchemyError as exc:
            raise RuntimeError(
                f"Isolated test database {test_url.database!r} is unavailable; refusing to "
                "fall back to development database."
            ) from exc
        _validate_isolated_db_name(str(actual_db or ""), dev_db_name=_CONFIGURED_DEV_DB_NAME)
        _ensure_isolated_test_schema(eng)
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

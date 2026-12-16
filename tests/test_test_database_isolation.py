from __future__ import annotations

import uuid

import pytest
from sqlalchemy import select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

import tests.conftest as test_conftest
from app.db.models import Customer, WorkflowReference
from app.db.session import SessionLocal, engine
from app.repositories.workflow_reference_repository import WorkflowReferenceRepository


def test_app_db_session_targets_isolated_test_database() -> None:
    with engine.connect() as conn:
        assert conn.execute(text("SELECT current_database()")).scalar() == "resolveai_test"
    with SessionLocal() as s:
        assert s.execute(text("SELECT current_database()")).scalar() == "resolveai_test"


@pytest.mark.parametrize(
    ("env_updates", "expected_substr"),
    [
        ({"TEST_POSTGRES_DB": "resolveai"}, "isolated from development database"),
        ({"TEST_POSTGRES_DB": "production"}, "isolated from development database"),
        ({"TEST_POSTGRES_DB": "prod"}, "isolated from development database"),
        ({"TEST_POSTGRES_DB": "   "}, "must not be empty"),
        (
            {"TEST_DATABASE_URL": "postgresql+psycopg://u:supersecret@localhost:5432/resolveai"},
            "isolated from development database",
        ),
        (
            {"TEST_DATABASE_URL": "postgresql+psycopg://u:supersecret@localhost:5432/production"},
            "isolated from development database",
        ),
        ({"TEST_DATABASE_URL": "   "}, "must not be empty"),
    ],
)
def test_unsafe_or_empty_test_db_configuration_fails_closed_without_leaking_secrets(
    monkeypatch: pytest.MonkeyPatch,
    env_updates: dict[str, str],
    expected_substr: str,
) -> None:
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    monkeypatch.delenv("TEST_POSTGRES_DB", raising=False)
    for k, v in env_updates.items():
        monkeypatch.setenv(k, v)

    with pytest.raises(RuntimeError) as exc_info:
        test_conftest.build_isolated_test_database_url()
    msg = str(exc_info.value)
    assert expected_substr in msg
    assert "supersecret" not in msg


def test_production_env_without_explicit_test_url_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    monkeypatch.setattr(test_conftest, "_CONFIGURED_APP_ENV", "production")
    with pytest.raises(RuntimeError, match="APP_ENV is production"):
        test_conftest.build_isolated_test_database_url()


def test_nested_repo_savepoint_and_internal_commit_cannot_escape_test_transaction(
    test_db_engine: Engine,
) -> None:
    tid = f"iso_nested_{uuid.uuid4().hex[:16]}"
    email = f"iso.commit.{uuid.uuid4().hex[:10]}@example.com"

    connection = test_db_engine.connect()
    outer_tx = connection.begin()
    SessionFactory = sessionmaker(
        bind=connection,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )
    session = SessionFactory()
    try:
        # 1. Nested savepoint inside repository
        repo = WorkflowReferenceRepository(session)
        row1 = repo.get_or_create_reference(tid, customer_id=42)
        row2 = repo.get_or_create_reference(tid, customer_id=99)
        assert row1.id == row2.id
        assert row1.reference_number == row2.reference_number

        # 2. Internal session.commit() must only release savepoint, not outer tx
        session.add(Customer(name="Isolated Commit Test", email=email))
        session.commit()

        # Invisible to an independent connection before rollback
        with Session(test_db_engine) as verifier:
            assert (
                verifier.scalar(
                    select(WorkflowReference).where(WorkflowReference.thread_id == tid)
                )
                is None
            )
            assert (
                verifier.scalar(select(Customer).where(Customer.email == email))
                is None
            )
    finally:
        session.close()
        outer_tx.rollback()
        connection.close()

    # Still absent after teardown rollback
    with Session(test_db_engine) as verifier_after:
        assert (
            verifier_after.scalar(
                select(WorkflowReference).where(WorkflowReference.thread_id == tid)
            )
            is None
        )
        assert (
            verifier_after.scalar(select(Customer).where(Customer.email == email))
            is None
        )


def test_pgvector_extension_available_on_isolated_test_database(
    isolated_db_session: Session,
) -> None:
    ext = isolated_db_session.execute(
        text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
    ).scalar()
    assert ext == "vector"

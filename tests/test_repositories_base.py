from collections.abc import Generator

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import Customer
from app.db.session import SessionLocal, engine
from app.repositories import BaseRepository, RecordNotFoundError


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    """Provide a transactional session that rolls back all test changes."""
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


def test_base_repository_initialization(db_session: Session) -> None:
    repo = BaseRepository(db_session, Customer)
    assert repo.session is db_session
    assert repo.model is Customer


def test_base_repository_add_and_get_by_id(db_session: Session) -> None:
    repo = BaseRepository(db_session, Customer)
    customer = Customer(name="Repo Test User", email="repo.test.user@example.com")

    added = repo.add(customer)
    assert added.id is not None

    fetched = repo.get_by_id(added.id)
    assert fetched is not None
    assert fetched.id == added.id
    assert fetched.email == "repo.test.user@example.com"


def test_base_repository_get_by_id_missing_and_or_raise(db_session: Session) -> None:
    repo = BaseRepository(db_session, Customer)
    assert repo.get_by_id(-999999) is None

    with pytest.raises(RecordNotFoundError) as exc_info:
        repo.get_by_id_or_raise(-999999)
    assert "Customer" in str(exc_info.value)


def test_base_repository_list_with_pagination(db_session: Session) -> None:
    repo = BaseRepository(db_session, Customer)
    for i in range(4):
        repo.add(
            Customer(
                name=f"Page User {i}",
                email=f"page.user.{i}@example.com",
            )
        )

    page_1 = repo.list(offset=0, limit=2)
    page_2 = repo.list(offset=2, limit=2)
    assert len(page_1) == 2
    assert len(page_2) == 2
    assert {c.id for c in page_1}.isdisjoint({c.id for c in page_2})

    with pytest.raises(ValueError):
        repo.list(offset=-1, limit=10)
    with pytest.raises(ValueError):
        repo.list(offset=0, limit=0)


def test_base_repository_delete(db_session: Session) -> None:
    repo = BaseRepository(db_session, Customer)
    customer = repo.add(
        Customer(name="Delete Me", email="delete.me.repo@example.com")
    )
    record_id = customer.id

    repo.delete(customer)
    assert repo.get_by_id(record_id) is None


def test_base_repository_does_not_commit_and_propagates_db_errors(
    db_session: Session,
) -> None:
    repo = BaseRepository(db_session, Customer)
    repo.add(Customer(name="Tx User", email="tx.user.repo@example.com"))

    # Because add() does not commit, rolling back the savepoint/session removes it.
    db_session.rollback()
    assert (
        db_session.scalar(
            select(Customer).where(Customer.email == "tx.user.repo@example.com")
        )
        is None
    )

    # Database errors (e.g., duplicate unique email) are not swallowed.
    repo.add(Customer(name="Dup 1", email="dup.repo@example.com"))
    with pytest.raises(IntegrityError):
        repo.add(Customer(name="Dup 2", email="dup.repo@example.com"))
    db_session.rollback()

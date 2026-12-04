from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.orm import Session

from app.db.models import (
    Customer,
    InspectionStatus,
    Order,
    OrderStatus,
    Payment,
    PaymentStatus,
    Return,
    ReturnStatus,
)
from app.db.session import SessionLocal, engine
from app.repositories import PaymentRepository, ReturnRepository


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


def _create_order_fixture(session: Session, suffix: str) -> Order:
    customer = Customer(
        name=f"PR User {suffix}",
        email=f"pr.{suffix}@example.com",
    )
    order = Order(
        customer=customer,
        status=OrderStatus.PROCESSING,
        currency="INR",
        total_amount_minor=150000,
    )
    session.add_all([customer, order])
    session.flush()
    return order


def test_payment_lookup_and_multiple_attempts_history(db_session: Session) -> None:
    repo = PaymentRepository(db_session)
    order = _create_order_fixture(db_session, "pay_hist")
    now = datetime.now(UTC)

    p_failed = Payment(
        order_id=order.id,
        provider_reference="pay_test_attempt_1",
        status=PaymentStatus.FAILED,
        amount_minor=150000,
        currency="INR",
        created_at=now - timedelta(minutes=10),
    )
    p_captured = Payment(
        order_id=order.id,
        provider_reference="pay_test_attempt_2",
        status=PaymentStatus.CAPTURED,
        amount_minor=150000,
        currency="INR",
        created_at=now - timedelta(minutes=5),
    )
    db_session.add_all([p_failed, p_captured])
    db_session.flush()

    assert repo.get_by_id(p_failed.id) is p_failed
    assert repo.get_by_id(-999999) is None

    by_ref = repo.get_by_provider_reference("pay_test_attempt_2")
    assert by_ref is not None
    assert by_ref.id == p_captured.id
    assert repo.get_by_provider_reference("pay_nonexistent_ref") is None

    history = repo.list_by_order(order.id)
    assert [p.id for p in history] == [p_failed.id, p_captured.id]

    latest = repo.get_latest_for_order(order.id)
    assert latest is not None
    assert latest.id == p_captured.id
    assert latest.status == PaymentStatus.CAPTURED

    failed_only = repo.list_by_status(order.id, PaymentStatus.FAILED)
    assert [p.id for p in failed_only] == [p_failed.id]

    captured_only = repo.list_by_status(order.id, PaymentStatus.CAPTURED)
    assert [p.id for p in captured_only] == [p_captured.id]

    # Missing order records
    assert repo.list_by_order(-999999) == []
    assert repo.get_latest_for_order(-999999) is None

    # Read operations do not dirty the session
    assert not db_session.dirty


def test_return_lookup_and_status_inspection_filtering(db_session: Session) -> None:
    repo = ReturnRepository(db_session)
    order = _create_order_fixture(db_session, "ret_hist")
    now = datetime.now(UTC)

    r_rejected = Return(
        order_id=order.id,
        status=ReturnStatus.REJECTED,
        inspection_status=InspectionStatus.FAILED,
        received_at=None,
        created_at=now - timedelta(days=2),
    )
    r_received = Return(
        order_id=order.id,
        status=ReturnStatus.RECEIVED,
        inspection_status=InspectionStatus.PENDING,
        received_at=now - timedelta(hours=3),
        created_at=now - timedelta(days=1),
    )
    db_session.add_all([r_rejected, r_received])
    db_session.flush()

    assert repo.get_by_id(r_rejected.id) is r_rejected
    assert repo.get_by_id(-999999) is None

    history = repo.list_by_order(order.id)
    assert [r.id for r in history] == [r_rejected.id, r_received.id]

    latest = repo.get_latest_for_order(order.id)
    assert latest is not None
    assert latest.id == r_received.id
    assert latest.inspection_status == InspectionStatus.PENDING

    assert [r.id for r in repo.list_by_status(order.id, ReturnStatus.RECEIVED)] == [
        r_received.id
    ]
    assert [
        r.id for r in repo.list_by_inspection_status(order.id, InspectionStatus.FAILED)
    ] == [r_rejected.id]

    # Missing order records
    assert repo.list_by_order(-999999) == []
    assert repo.get_latest_for_order(-999999) is None

    # Read operations do not modify records
    assert not db_session.dirty

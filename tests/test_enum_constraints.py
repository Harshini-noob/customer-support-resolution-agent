from collections.abc import Generator

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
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
    Ticket,
    TicketCategory,
    TicketStatus,
)
from app.db.session import SessionLocal, engine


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


def test_enum_check_constraints_exist_in_postgres(db_session: Session) -> None:
    rows = db_session.execute(
        text(
            """
            SELECT conname, conrelid::regclass::text AS table_name
            FROM pg_constraint
            WHERE contype = 'c'
              AND connamespace = 'public'::regnamespace
            """
        )
    ).all()
    found = {(row.table_name, row.conname) for row in rows}
    expected = {
        ("orders", "ck_orders_order_status"),
        ("returns", "ck_returns_return_status"),
        ("returns", "ck_returns_inspection_status"),
        ("payments", "ck_payments_payment_status"),
        ("tickets", "ck_tickets_ticket_category"),
        ("tickets", "ck_tickets_ticket_status"),
    }
    assert expected.issubset(found)


def test_orm_persists_strenum_lowercase_values(db_session: Session) -> None:
    customer = Customer(name="Enum User", email="enum.valid@example.com")
    order = Order(
        customer=customer,
        status=OrderStatus.PAID,
        currency="USD",
        total_amount_minor=10000,
    )
    ret = Return(
        order=order,
        status=ReturnStatus.APPROVED,
        inspection_status=InspectionStatus.PASSED,
    )
    payment = Payment(
        order=order,
        provider_reference="ch_enum_valid_1",
        status=PaymentStatus.CAPTURED,
        amount_minor=10000,
        currency="USD",
    )
    ticket = Ticket(
        customer=customer,
        order=order,
        category=TicketCategory.RETURN_REQUEST,
        status=TicketStatus.AWAITING_APPROVAL,
        summary="Valid enum values test.",
    )
    db_session.add_all([ret, payment, ticket])
    db_session.flush()

    raw_order_status = db_session.execute(
        text("SELECT status FROM orders WHERE id = :id"), {"id": order.id}
    ).scalar_one()
    raw_return = db_session.execute(
        text("SELECT status, inspection_status FROM returns WHERE id = :id"),
        {"id": ret.id},
    ).one()
    raw_payment_status = db_session.execute(
        text("SELECT status FROM payments WHERE id = :id"), {"id": payment.id}
    ).scalar_one()
    raw_ticket = db_session.execute(
        text("SELECT category, status FROM tickets WHERE id = :id"),
        {"id": ticket.id},
    ).one()

    assert raw_order_status == "paid"
    assert raw_return.status == "approved"
    assert raw_return.inspection_status == "passed"
    assert raw_payment_status == "captured"
    assert raw_ticket.category == "return_request"
    assert raw_ticket.status == "awaiting_approval"


def test_raw_sql_rejects_invalid_enum_values_for_all_columns(
    db_session: Session,
) -> None:
    customer = Customer(name="Invalid Enum", email="enum.invalid@example.com")
    order = Order(
        customer=customer,
        status=OrderStatus.PENDING,
        currency="USD",
        total_amount_minor=5000,
    )
    db_session.add(order)
    db_session.flush()

    # 1. orders.status
    with pytest.raises(IntegrityError):
        db_session.execute(
            text(
                "INSERT INTO orders (customer_id, status, currency, total_amount_minor) "
                "VALUES (:cid, 'INVALID_STATUS', 'USD', 1000)"
            ),
            {"cid": customer.id},
        )
    db_session.rollback()

    # 2. returns.status
    with pytest.raises(IntegrityError):
        db_session.execute(
            text(
                "INSERT INTO returns (order_id, status, inspection_status) "
                "VALUES (:oid, 'invalid_return_status', 'pending')"
            ),
            {"oid": order.id},
        )
    db_session.rollback()

    # 3. returns.inspection_status
    with pytest.raises(IntegrityError):
        db_session.execute(
            text(
                "INSERT INTO returns (order_id, status, inspection_status) "
                "VALUES (:oid, 'requested', 'invalid_inspection_status')"
            ),
            {"oid": order.id},
        )
    db_session.rollback()

    # 4. payments.status
    with pytest.raises(IntegrityError):
        db_session.execute(
            text(
                "INSERT INTO payments (order_id, provider_reference, status, amount_minor, currency) "
                "VALUES (:oid, 'ch_invalid_status', 'invalid_payment_status', 1000, 'USD')"
            ),
            {"oid": order.id},
        )
    db_session.rollback()

    # 5. tickets.category
    with pytest.raises(IntegrityError):
        db_session.execute(
            text(
                "INSERT INTO tickets (customer_id, order_id, category, status, summary) "
                "VALUES (:cid, :oid, 'invalid_category', 'open', 'Invalid category test')"
            ),
            {"cid": customer.id, "oid": order.id},
        )
    db_session.rollback()

    # 6. tickets.status
    with pytest.raises(IntegrityError):
        db_session.execute(
            text(
                "INSERT INTO tickets (customer_id, order_id, category, status, summary) "
                "VALUES (:cid, :oid, 'general', 'invalid_ticket_status', 'Invalid status test')"
            ),
            {"cid": customer.id, "oid": order.id},
        )
    db_session.rollback()

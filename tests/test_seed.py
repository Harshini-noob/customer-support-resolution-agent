from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.db.models import (
    Customer,
    InspectionStatus,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
    Return,
    ReturnStatus,
    Ticket,
    TicketCategory,
    TicketStatus,
)
from scripts.seed import seed_database
from tests.conftest import build_isolated_test_database_url


@pytest.fixture()
def db_session(isolated_db_session: Session) -> Generator[Session, None, None]:
    """Provide an isolated transactional session on the dedicated test database."""
    yield isolated_db_session


def test_seed_uses_isolated_test_database_and_fails_closed(
    db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    current_db = db_session.execute(text("SELECT current_database()")).scalar()
    assert current_db == "resolveai_test"

    # TEST_DATABASE_URL takes precedence over TEST_POSTGRES_DB (CI sets it), so clear it
    # to actually exercise the unsafe TEST_POSTGRES_DB path.
    monkeypatch.delenv("TEST_DATABASE_URL", raising=False)
    monkeypatch.setenv("TEST_POSTGRES_DB", "resolveai")
    with pytest.raises(RuntimeError, match="isolated from development database"):
        build_isolated_test_database_url()

    monkeypatch.delenv("TEST_POSTGRES_DB", raising=False)
    monkeypatch.setenv("TEST_DATABASE_URL", "postgresql+psycopg://u:p@localhost:5432/resolveai")
    with pytest.raises(RuntimeError, match="isolated from development database"):
        build_isolated_test_database_url()


def test_seed_is_idempotent_and_has_expected_counts(db_session: Session) -> None:
    seed_database(db_session)
    second_summary = seed_database(db_session)

    assert second_summary.customers_created == 0
    assert second_summary.orders_created == 0
    assert second_summary.order_items_created == 0
    assert second_summary.payments_created == 0
    assert second_summary.returns_created == 0
    assert second_summary.tickets_created == 0

    assert db_session.scalar(select(func.count(Customer.id))) == 5
    assert db_session.scalar(select(func.count(Order.id))) == 8
    assert db_session.scalar(select(func.count(OrderItem.id))) == 12
    assert db_session.scalar(select(func.count(Payment.id))) == 9
    assert db_session.scalar(select(func.count(Return.id))) == 4
    assert db_session.scalar(select(func.count(Ticket.id))) == 6


def test_seed_monetary_totals_and_relationships(db_session: Session) -> None:
    seed_database(db_session)

    orders = db_session.scalars(select(Order)).all()
    assert len(orders) == 8
    for order in orders:
        assert order.customer is not None
        assert len(order.items) >= 1
        assert len(order.payments) >= 1
        items_total = sum(item.quantity * item.unit_price_minor for item in order.items)
        assert order.total_amount_minor == items_total
        assert order.currency == "INR"
        for payment in order.payments:
            assert payment.amount_minor == order.total_amount_minor
            assert payment.currency == "INR"

    tickets = db_session.scalars(select(Ticket)).all()
    assert len(tickets) == 6
    for ticket in tickets:
        assert ticket.customer is not None


def test_seed_covers_all_required_business_scenarios(db_session: Session) -> None:
    seed_database(db_session)
    now = datetime.now(UTC)

    orders = db_session.scalars(select(Order)).all()
    statuses = {order.status for order in orders}
    assert OrderStatus.PAID in statuses
    assert OrderStatus.SHIPPED in statuses
    assert OrderStatus.DELIVERED in statuses

    # Delivered orders within (<= 30d) and outside (> 30d) return window
    delivered_orders = [o for o in orders if o.status == OrderStatus.DELIVERED]
    assert any((now - o.created_at) <= timedelta(days=30) for o in delivered_orders)
    assert any((now - o.created_at) > timedelta(days=30) for o in delivered_orders)

    # Multiple items in one order
    assert any(len(o.items) > 1 for o in orders)

    # Multiple orders belonging to one customer
    customers = db_session.scalars(select(Customer)).all()
    assert any(len(c.orders) > 1 for c in customers)

    # Damaged item / return awaiting inspection
    returns = db_session.scalars(select(Return)).all()
    assert any(
        r.status == ReturnStatus.RECEIVED
        and r.inspection_status == InspectionStatus.PENDING
        for r in returns
    )

    # Failed payment & partially refunded payment
    payment_statuses = {
        p.status for p in db_session.scalars(select(Payment)).all()
    }
    assert PaymentStatus.FAILED in payment_statuses
    assert PaymentStatus.PARTIALLY_REFUNDED in payment_statuses


def test_seed_restores_missing_child_records_without_duplicating_others(
    db_session: Session,
) -> None:
    seed_database(db_session)

    # Deliberately delete one child record of each type
    item_to_delete = db_session.scalar(
        select(OrderItem).where(OrderItem.product_id == "SKU-ACC-CASE01")
    )
    payment_to_delete = db_session.scalar(
        select(Payment).where(Payment.provider_reference == "pay_seed_o6_captured_2")
    )
    return_to_delete = db_session.scalar(
        select(Return).where(Return.status == ReturnStatus.IN_TRANSIT)
    )
    ticket_to_delete = db_session.scalar(
        select(Ticket).where(Ticket.summary.like("[SEED-T1]%"))
    )
    assert item_to_delete is not None
    assert payment_to_delete is not None
    assert return_to_delete is not None
    assert ticket_to_delete is not None

    db_session.delete(item_to_delete)
    db_session.delete(payment_to_delete)
    db_session.delete(return_to_delete)
    db_session.delete(ticket_to_delete)
    db_session.flush()

    repair_summary = seed_database(db_session)
    assert repair_summary.customers_created == 0
    assert repair_summary.orders_created == 0
    assert repair_summary.order_items_created == 1
    assert repair_summary.payments_created == 1
    assert repair_summary.returns_created == 1
    assert repair_summary.tickets_created == 1

    assert db_session.scalar(select(func.count(Customer.id))) == 5
    assert db_session.scalar(select(func.count(Order.id))) == 8
    assert db_session.scalar(select(func.count(OrderItem.id))) == 12
    assert db_session.scalar(select(func.count(Payment.id))) == 9
    assert db_session.scalar(select(func.count(Return.id))) == 4
    assert db_session.scalar(select(func.count(Ticket.id))) == 6


def test_seed_preserves_unrelated_non_seed_records(db_session: Session) -> None:
    seed_database(db_session)

    custom_customer = Customer(
        name="Non-Seed Customer", email="nonseed.user@example.com"
    )
    custom_order = Order(
        customer=custom_customer,
        status=OrderStatus.PAID,
        currency="INR",
        total_amount_minor=123400,
    )
    custom_ticket = Ticket(
        customer=custom_customer,
        order=custom_order,
        category=TicketCategory.GENERAL,
        status=TicketStatus.OPEN,
        summary="Unrelated user-created ticket",
    )
    db_session.add_all([custom_customer, custom_order, custom_ticket])
    db_session.flush()

    summary = seed_database(db_session)
    assert summary.customers_created == 0
    assert summary.orders_created == 0

    preserved_customer = db_session.scalar(
        select(Customer).where(Customer.email == "nonseed.user@example.com")
    )
    assert preserved_customer is not None
    assert preserved_customer.name == "Non-Seed Customer"
    assert db_session.scalar(select(func.count(Customer.id))) == 6
    assert db_session.scalar(select(func.count(Order.id))) == 9
    assert db_session.scalar(select(func.count(Ticket.id))) == 7

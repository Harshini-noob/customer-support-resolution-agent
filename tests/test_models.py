from collections.abc import Generator
from datetime import UTC, datetime

import pytest
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import (
    Base,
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
from app.db.session import SessionLocal, engine


@pytest.fixture(scope="module", autouse=True)
def ensure_tables() -> None:
    """Ensure model tables exist in the development database without dropping data."""
    Base.metadata.create_all(bind=engine, checkfirst=True)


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


def test_model_table_metadata_registration() -> None:
    expected_tables = {
        "customers",
        "orders",
        "order_items",
        "returns",
        "payments",
        "tickets",
    }
    assert expected_tables.issubset(set(Base.metadata.tables.keys()))


def test_customer_creation(db_session: Session) -> None:
    customer = Customer(name="Alice Johnson", email="alice.modeltest@example.com")
    db_session.add(customer)
    db_session.flush()

    assert customer.id is not None
    assert customer.created_at is not None
    assert customer.updated_at is not None
    assert customer.created_at.tzinfo is not None


def test_customer_to_order_relationship(db_session: Session) -> None:
    customer = Customer(name="Bob Smith", email="bob.modeltest@example.com")
    order = Order(
        customer=customer,
        status=OrderStatus.PAID,
        currency="USD",
        total_amount_minor=49999,
    )
    db_session.add(order)
    db_session.flush()

    assert order.customer_id == customer.id
    assert order.customer is customer
    assert order in customer.orders


def test_order_to_item_relationship(db_session: Session) -> None:
    customer = Customer(name="Cara Lee", email="cara.modeltest@example.com")
    order = Order(
        customer=customer,
        status=OrderStatus.PROCESSING,
        currency="USD",
        total_amount_minor=129900,
    )
    item = OrderItem(
        order=order,
        product_id="ELEC-LAPTOP-15",
        product_name="UltraBook 15 Pro",
        quantity=1,
        unit_price_minor=129900,
    )
    db_session.add(item)
    db_session.flush()

    assert item.order_id == order.id
    assert item.order is order
    assert item in order.items


def test_order_to_payment_and_return_relationships(db_session: Session) -> None:
    customer = Customer(name="Dan Kim", email="dan.modeltest@example.com")
    order = Order(
        customer=customer,
        status=OrderStatus.DELIVERED,
        currency="USD",
        total_amount_minor=29900,
    )
    payment = Payment(
        order=order,
        provider_reference="ch_test_ref_12345",
        status=PaymentStatus.CAPTURED,
        amount_minor=29900,
        currency="USD",
    )
    ret = Return(
        order=order,
        status=ReturnStatus.RECEIVED,
        inspection_status=InspectionStatus.IN_PROGRESS,
        received_at=datetime.now(UTC),
    )
    db_session.add_all([payment, ret])
    db_session.flush()

    assert payment.order_id == order.id
    assert payment in order.payments
    assert ret.order_id == order.id
    assert ret in order.returns


def test_ticket_ownership_relationships(db_session: Session) -> None:
    customer = Customer(name="Eva Chen", email="eva.modeltest@example.com")
    order = Order(
        customer=customer,
        status=OrderStatus.DELIVERED,
        currency="USD",
        total_amount_minor=19900,
    )
    order_ticket = Ticket(
        customer=customer,
        order=order,
        category=TicketCategory.DAMAGED_ITEM,
        status=TicketStatus.OPEN,
        summary="Headphones arrived with cracked earcup.",
    )
    general_ticket = Ticket(
        customer=customer,
        order=None,
        category=TicketCategory.GENERAL,
        status=TicketStatus.OPEN,
        summary="Question about warranty coverage.",
    )
    db_session.add_all([order_ticket, general_ticket])
    db_session.flush()

    assert order_ticket.customer is customer
    assert order_ticket.order is order
    assert general_ticket.customer is customer
    assert general_ticket.order is None
    assert order_ticket in customer.tickets
    assert general_ticket in customer.tickets
    assert order_ticket in order.tickets


def test_unique_customer_email_constraint(db_session: Session) -> None:
    c1 = Customer(name="First User", email="dup.modeltest@example.com")
    db_session.add(c1)
    db_session.flush()

    c2 = Customer(name="Second User", email="dup.modeltest@example.com")
    db_session.add(c2)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()


def test_foreign_key_and_restrict_deletion_behavior(db_session: Session) -> None:
    # Invalid foreign key raises IntegrityError
    orphan_order = Order(
        customer_id=99999999,
        status=OrderStatus.PENDING,
        currency="USD",
        total_amount_minor=1000,
    )
    db_session.add(orphan_order)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()

    # RESTRICT prevents accidental deletion of order with payment record
    customer = Customer(name="Frank Wu", email="frank.modeltest@example.com")
    order = Order(
        customer=customer,
        status=OrderStatus.PAID,
        currency="USD",
        total_amount_minor=5000,
    )
    payment = Payment(
        order=order,
        provider_reference="ch_test_restrict_999",
        status=PaymentStatus.CAPTURED,
        amount_minor=5000,
        currency="USD",
    )
    db_session.add(payment)
    db_session.flush()

    db_session.delete(order)
    with pytest.raises(IntegrityError):
        db_session.flush()
    db_session.rollback()

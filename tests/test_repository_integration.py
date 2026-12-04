from collections.abc import Generator

import pytest
from sqlalchemy import event, inspect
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
from app.db.session import SessionLocal, engine
from app.repositories import (
    CustomerRepository,
    OrderRepository,
    PaymentRepository,
    ReturnRepository,
    TicketRepository,
)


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


def _seed_investigation_pair(
    session: Session,
) -> tuple[Customer, Order, Order, Customer, Order]:
    c1 = Customer(name="Investigate One", email="inv.one@example.com")
    c2 = Customer(name="Investigate Two", email="inv.two@example.com")

    c1_o1 = Order(
        customer=c1,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=2999800,
    )
    c1_o2 = Order(
        customer=c1,
        status=OrderStatus.SHIPPED,
        currency="INR",
        total_amount_minor=499900,
    )
    c2_o1 = Order(
        customer=c2,
        status=OrderStatus.PAID,
        currency="INR",
        total_amount_minor=199900,
    )

    items = [
        OrderItem(
            order=c1_o1,
            product_id="SKU-INV-1",
            product_name="4K Monitor",
            quantity=1,
            unit_price_minor=2499900,
        ),
        OrderItem(
            order=c1_o1,
            product_id="SKU-INV-2",
            product_name="USB-C Cable",
            quantity=1,
            unit_price_minor=499900,
        ),
        OrderItem(
            order=c1_o2,
            product_id="SKU-INV-3",
            product_name="Wireless Mouse",
            quantity=1,
            unit_price_minor=499900,
        ),
        OrderItem(
            order=c2_o1,
            product_id="SKU-INV-4",
            product_name="Laptop Stand",
            quantity=1,
            unit_price_minor=199900,
        ),
    ]

    payments = [
        Payment(
            order=c1_o1,
            provider_reference="pay_inv_1_failed",
            status=PaymentStatus.FAILED,
            amount_minor=2999800,
            currency="INR",
        ),
        Payment(
            order=c1_o1,
            provider_reference="pay_inv_1_captured",
            status=PaymentStatus.CAPTURED,
            amount_minor=2999800,
            currency="INR",
        ),
        Payment(
            order=c1_o2,
            provider_reference="pay_inv_2_captured",
            status=PaymentStatus.CAPTURED,
            amount_minor=499900,
            currency="INR",
        ),
        Payment(
            order=c2_o1,
            provider_reference="pay_inv_c2_captured",
            status=PaymentStatus.CAPTURED,
            amount_minor=199900,
            currency="INR",
        ),
    ]

    ret = Return(
        order=c1_o1,
        status=ReturnStatus.RECEIVED,
        inspection_status=InspectionStatus.PENDING,
    )

    t1 = Ticket(
        customer=c1,
        order=c1_o1,
        category=TicketCategory.DAMAGED_ITEM,
        status=TicketStatus.OPEN,
        summary="Monitor arrived damaged.",
    )
    t2 = Ticket(
        customer=c1,
        order=None,
        category=TicketCategory.GENERAL,
        status=TicketStatus.OPEN,
        summary="General account question (no order).",
    )
    t_other = Ticket(
        customer=c2,
        order=c2_o1,
        category=TicketCategory.ORDER_ISSUE,
        status=TicketStatus.OPEN,
        summary="Customer 2 private ticket.",
    )

    session.add_all([c1, c2, c1_o1, c1_o2, c2_o1, *items, *payments, ret, t1, t2, t_other])
    session.flush()
    return c1, c1_o1, c1_o2, c2, c2_o1


def test_cross_repository_support_investigation_and_isolation(
    db_session: Session,
) -> None:
    c1, c1_o1, _c1_o2, c2, c2_o1 = _seed_investigation_pair(db_session)

    customer_repo = CustomerRepository(db_session)
    order_repo = OrderRepository(db_session)
    payment_repo = PaymentRepository(db_session)
    return_repo = ReturnRepository(db_session)
    ticket_repo = TicketRepository(db_session)

    # 1. Customer details & multiple orders
    customer = customer_repo.get_by_id(c1.id)
    assert customer is not None
    assert len(order_repo.list_by_customer(c1.id)) == 2

    # 2. Order + items (ownership enforced)
    order = order_repo.get_order_with_items(c1_o1.id, c1.id)
    assert order is not None
    assert len(order.items) == 2

    # 3. Multiple payment attempts for the order
    payments = payment_repo.list_by_order(order.id)
    assert len(payments) == 2
    assert {p.status for p in payments} == {
        PaymentStatus.FAILED,
        PaymentStatus.CAPTURED,
    }

    # 4. Return records & inspection statuses
    returns = return_repo.list_by_order(order.id)
    assert len(returns) == 1
    assert returns[0].inspection_status == InspectionStatus.PENDING

    # 5. Related tickets (order-linked and order-independent)
    order_tickets = ticket_repo.list_by_order_for_customer(order.id, c1.id)
    assert len(order_tickets) == 1
    assert order_tickets[0].order_id == order.id

    all_customer_tickets = ticket_repo.list_by_customer(c1.id)
    assert len(all_customer_tickets) == 2
    assert any(t.order_id is None for t in all_customer_tickets)

    # 6. Ownership isolation: c2 cannot access c1's order or tickets, and vice versa
    assert order_repo.get_order_with_items(c1_o1.id, c2.id) is None
    assert order_repo.get_order_with_items(c2_o1.id, c1.id) is None
    assert ticket_repo.list_by_order_for_customer(c1_o1.id, c2.id) == []

    # 7. Missing records
    assert customer_repo.get_by_id(-999999) is None
    assert order_repo.get_order_with_items(-999999, c1.id) is None


def test_order_with_details_eager_loads_without_n_plus_one(
    db_session: Session,
) -> None:
    c1, c1_o1, _c1_o2, c2, _c2_o1 = _seed_investigation_pair(db_session)
    order_id = c1_o1.id
    customer_id = c1.id
    other_customer_id = c2.id
    order_repo = OrderRepository(db_session)

    db_session.expire_all()
    query_count = 0

    def count_queries(conn, cursor, statement, parameters, context, executemany):
        nonlocal query_count
        query_count += 1

    event.listen(engine, "before_cursor_execute", count_queries)
    try:
        order = order_repo.get_order_with_details(order_id, customer_id)
    finally:
        event.remove(engine, "before_cursor_execute", count_queries)

    assert order is not None
    # 1 main query (Order + joined Customer) + 4 selectinload queries (items, payments, returns, tickets)
    assert query_count == 5

    state = inspect(order)
    for rel in ("customer", "items", "payments", "returns", "tickets"):
        assert rel not in state.unloaded

    db_session.expunge(order)
    assert order.customer.email == "inv.one@example.com"
    assert len(order.items) == 2
    assert len(order.payments) == 2
    assert len(order.returns) == 1
    assert len(order.tickets) == 1

    # Ownership enforced on get_order_with_details
    assert order_repo.get_order_with_details(order_id, other_customer_id) is None

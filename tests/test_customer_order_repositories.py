from collections.abc import Generator

import pytest
from sqlalchemy import inspect
from sqlalchemy.orm import Session

from app.db.models import Customer, Order, OrderItem, OrderStatus
from app.db.session import SessionLocal, engine
from app.repositories import CustomerRepository, OrderRepository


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


def _create_customer_with_orders(session: Session, suffix: str) -> tuple[Customer, list[Order]]:
    customer = Customer(
        name=f"Customer {suffix}",
        email=f"cust.{suffix}@example.com",
    )
    o1 = Order(
        customer=customer,
        status=OrderStatus.PAID,
        currency="INR",
        total_amount_minor=10000,
    )
    o2 = Order(
        customer=customer,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=20000,
    )
    o3 = Order(
        customer=customer,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=30000,
    )
    item1 = OrderItem(
        order=o1,
        product_id=f"SKU-{suffix}-1",
        product_name="Test Headphones",
        quantity=1,
        unit_price_minor=10000,
    )
    item2 = OrderItem(
        order=o2,
        product_id=f"SKU-{suffix}-2",
        product_name="Test Keyboard",
        quantity=2,
        unit_price_minor=10000,
    )
    session.add_all([customer, o1, o2, o3, item1, item2])
    session.flush()
    return customer, [o1, o2, o3]


def test_customer_lookup_by_id_and_email(db_session: Session) -> None:
    repo = CustomerRepository(db_session)
    customer, _ = _create_customer_with_orders(db_session, "lookup")

    assert repo.get_by_id(customer.id) is customer
    assert repo.get_by_id(-999999) is None

    by_email = repo.get_by_email("cust.lookup@example.com")
    assert by_email is not None
    assert by_email.id == customer.id
    assert repo.get_by_email("missing.user@example.com") is None


def test_customer_get_with_orders_eager_loads_and_isolates(
    db_session: Session,
) -> None:
    repo = CustomerRepository(db_session)
    c1, c1_orders = _create_customer_with_orders(db_session, "c1")
    _c2, _c2_orders = _create_customer_with_orders(db_session, "c2")

    db_session.expire_all()
    loaded = repo.get_with_orders(c1.id)
    assert loaded is not None
    assert "orders" not in inspect(loaded).unloaded

    # Detach to prove orders are already loaded in memory without N+1 queries
    db_session.expunge(loaded)
    assert {o.id for o in loaded.orders} == {o.id for o in c1_orders}
    assert repo.get_with_orders(-999999) is None


def test_order_repository_ownership_isolation(db_session: Session) -> None:
    repo = OrderRepository(db_session)
    c1, c1_orders = _create_customer_with_orders(db_session, "iso1")
    c2, c2_orders = _create_customer_with_orders(db_session, "iso2")

    # Global lookup by ID works
    assert repo.get_by_id(c1_orders[0].id) is not None
    assert repo.get_by_id(-999999) is None

    # Customer-scoped lookup enforces ownership in the DB query
    assert repo.get_by_id_for_customer(c1_orders[0].id, c1.id) is not None
    assert repo.get_by_id_for_customer(c1_orders[0].id, c2.id) is None
    assert repo.get_by_id_for_customer(c2_orders[0].id, c1.id) is None


def test_order_repository_get_order_with_items_eager_and_isolated(
    db_session: Session,
) -> None:
    repo = OrderRepository(db_session)
    c1, c1_orders = _create_customer_with_orders(db_session, "items1")
    c2, _ = _create_customer_with_orders(db_session, "items2")

    db_session.expire_all()
    order = repo.get_order_with_items(c1_orders[0].id, c1.id)
    assert order is not None
    assert "items" not in inspect(order).unloaded

    db_session.expunge(order)
    assert len(order.items) == 1
    assert order.items[0].product_id == "SKU-items1-1"

    # Non-owning customer cannot retrieve order or its items
    assert repo.get_order_with_items(c1_orders[0].id, c2.id) is None


def test_order_repository_status_filter_and_pagination(db_session: Session) -> None:
    repo = OrderRepository(db_session)
    c1, _ = _create_customer_with_orders(db_session, "page1")
    _c2, _ = _create_customer_with_orders(db_session, "page2")

    all_c1 = repo.list_by_customer(c1.id, limit=10, offset=0)
    assert len(all_c1) == 3

    page_1 = repo.list_by_customer(c1.id, limit=2, offset=0)
    page_2 = repo.list_by_customer(c1.id, limit=2, offset=2)
    assert len(page_1) == 2
    assert len(page_2) == 1
    assert {o.id for o in page_1}.isdisjoint({o.id for o in page_2})

    delivered = repo.get_by_status(c1.id, OrderStatus.DELIVERED, limit=10, offset=0)
    assert len(delivered) == 2
    assert all(o.customer_id == c1.id and o.status == OrderStatus.DELIVERED for o in delivered)

    delivered_p2 = repo.get_by_status(c1.id, OrderStatus.DELIVERED, limit=1, offset=1)
    assert len(delivered_p2) == 1

    with pytest.raises(ValueError):
        repo.list_by_customer(c1.id, limit=0, offset=0)
    with pytest.raises(ValueError):
        repo.get_by_status(c1.id, OrderStatus.PAID, limit=10, offset=-1)

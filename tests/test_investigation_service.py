from collections.abc import Generator

import pytest
from sqlalchemy import event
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
from app.schemas import InvestigationResult
from app.services import (
    InvestigationService,
    ResourceNotFoundError,
    ValidationError,
    create_repository_bundle,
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


def _create_investigation_fixtures(
    session: Session,
) -> tuple[Customer, Order, Order, Customer, Order, Customer]:
    c1 = Customer(name="Service Inv One", email="svc.inv.one@example.com")
    c2 = Customer(name="Service Inv Two", email="svc.inv.two@example.com")
    c_empty = Customer(name="No Orders User", email="svc.inv.empty@example.com")

    # c1 order 1: multiple items, multiple payments, return, ticket
    o1 = Order(
        customer=c1,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=2999800,
    )
    # c1 order 2: no return, single payment
    o2 = Order(
        customer=c1,
        status=OrderStatus.SHIPPED,
        currency="INR",
        total_amount_minor=499900,
    )
    # c1 order 3: for pagination
    o3 = Order(
        customer=c1,
        status=OrderStatus.PAID,
        currency="INR",
        total_amount_minor=199900,
    )
    # c2 order 1: isolated to c2
    c2_o1 = Order(
        customer=c2,
        status=OrderStatus.PAID,
        currency="INR",
        total_amount_minor=99900,
    )

    items = [
        OrderItem(
            order=o1,
            product_id="SKU-SVC-1",
            product_name="UltraMonitor 27",
            quantity=1,
            unit_price_minor=2499900,
        ),
        OrderItem(
            order=o1,
            product_id="SKU-SVC-2",
            product_name="Braided USB-C Cable",
            quantity=1,
            unit_price_minor=499900,
        ),
        OrderItem(
            order=o2,
            product_id="SKU-SVC-3",
            product_name="Wireless Mouse",
            quantity=1,
            unit_price_minor=499900,
        ),
        OrderItem(
            order=o3,
            product_id="SKU-SVC-4",
            product_name="Desk Mat",
            quantity=1,
            unit_price_minor=199900,
        ),
        OrderItem(
            order=c2_o1,
            product_id="SKU-SVC-5",
            product_name="Phone Stand",
            quantity=1,
            unit_price_minor=99900,
        ),
    ]

    payments = [
        Payment(
            order=o1,
            provider_reference="pay_svc_o1_fail",
            status=PaymentStatus.FAILED,
            amount_minor=2999800,
            currency="INR",
        ),
        Payment(
            order=o1,
            provider_reference="pay_svc_o1_ok",
            status=PaymentStatus.CAPTURED,
            amount_minor=2999800,
            currency="INR",
        ),
        Payment(
            order=o2,
            provider_reference="pay_svc_o2_ok",
            status=PaymentStatus.CAPTURED,
            amount_minor=499900,
            currency="INR",
        ),
        Payment(
            order=c2_o1,
            provider_reference="pay_svc_c2_ok",
            status=PaymentStatus.CAPTURED,
            amount_minor=99900,
            currency="INR",
        ),
    ]

    ret = Return(
        order=o1,
        status=ReturnStatus.RECEIVED,
        inspection_status=InspectionStatus.PENDING,
    )

    ticket = Ticket(
        customer=c1,
        order=o1,
        category=TicketCategory.DAMAGED_ITEM,
        status=TicketStatus.OPEN,
        summary="Monitor arrived with scratch.",
    )

    session.add_all(
        [c1, c2, c_empty, o1, o2, o3, c2_o1, *items, *payments, ret, ticket]
    )
    session.flush()
    return c1, o1, o2, c2, c2_o1, c_empty


def test_investigate_order_success_and_query_count(db_session: Session) -> None:
    c1, o1, _o2, _c2, _c2_o1, _c_empty = _create_investigation_fixtures(db_session)
    c1_id = c1.id
    o1_id = o1.id
    service = InvestigationService(create_repository_bundle(db_session))

    db_session.expire_all()
    query_count = 0

    def count_queries(conn, cursor, statement, parameters, context, executemany):
        nonlocal query_count
        query_count += 1

    event.listen(engine, "before_cursor_execute", count_queries)
    try:
        result = service.investigate_order(c1_id, o1_id)
    finally:
        event.remove(engine, "before_cursor_execute", count_queries)

    assert isinstance(result, InvestigationResult)
    assert result.customer.id == c1_id
    assert result.customer.email == "svc.inv.one@example.com"
    assert result.order.id == o1_id
    assert result.order.status == OrderStatus.DELIVERED
    assert result.order.currency == "INR"
    assert result.order.total_amount_minor == 2999800

    assert len(result.items) == 2
    assert {i.product_name for i in result.items} == {
        "UltraMonitor 27",
        "Braided USB-C Cable",
    }

    assert len(result.payments) == 2
    assert {p.status for p in result.payments} == {
        PaymentStatus.FAILED,
        PaymentStatus.CAPTURED,
    }

    assert len(result.returns) == 1
    assert result.returns[0].status == ReturnStatus.RECEIVED
    assert result.returns[0].inspection_status == InspectionStatus.PENDING

    assert len(result.tickets) == 1
    assert result.tickets[0].category == TicketCategory.DAMAGED_ITEM
    assert result.tickets[0].status == TicketStatus.OPEN

    # 1 customer lookup + 5 eager-loaded queries from get_order_with_details
    assert query_count <= 6
    # Read-only guarantee
    assert not db_session.dirty
    assert not db_session.new
    assert not db_session.deleted


def test_investigate_order_without_returns(db_session: Session) -> None:
    c1, _o1, o2, _c2, _c2_o1, _c_empty = _create_investigation_fixtures(db_session)
    service = InvestigationService(create_repository_bundle(db_session))

    result = service.investigate_order(c1.id, o2.id)
    assert result.order.id == o2.id
    assert result.returns == []
    assert result.tickets == []
    assert len(result.payments) == 1


def test_investigate_order_ownership_and_missing_records(
    db_session: Session,
) -> None:
    c1, o1, _o2, c2, c2_o1, _c_empty = _create_investigation_fixtures(db_session)
    service = InvestigationService(create_repository_bundle(db_session))

    # Missing customer
    with pytest.raises(ResourceNotFoundError):
        service.investigate_order(9999999, o1.id)

    # Nonexistent order
    with pytest.raises(ResourceNotFoundError):
        service.investigate_order(c1.id, 9999999)

    # Cross-customer access raises ResourceNotFoundError (does not reveal order existence)
    with pytest.raises(ResourceNotFoundError):
        service.investigate_order(c2.id, o1.id)
    with pytest.raises(ResourceNotFoundError):
        service.investigate_order(c1.id, c2_o1.id)

    # Invalid IDs raise ValidationError
    with pytest.raises(ValidationError):
        service.investigate_order(0, o1.id)
    with pytest.raises(ValidationError):
        service.investigate_order(c1.id, -1)


def test_get_customer_order_history_pagination_and_empty_customer(
    db_session: Session,
) -> None:
    c1, _o1, _o2, _c2, c2_o1, c_empty = _create_investigation_fixtures(db_session)
    service = InvestigationService(create_repository_bundle(db_session))

    page_1 = service.get_customer_order_history(c1.id, limit=2, offset=0)
    page_2 = service.get_customer_order_history(c1.id, limit=2, offset=2)

    assert page_1.customer.id == c1.id
    assert len(page_1.orders) == 2
    assert len(page_2.orders) == 1
    returned_ids = {o.id for o in page_1.orders} | {o.id for o in page_2.orders}
    assert len(returned_ids) == 3
    assert c2_o1.id not in returned_ids

    empty_history = service.get_customer_order_history(c_empty.id)
    assert empty_history.customer.id == c_empty.id
    assert empty_history.orders == []

    with pytest.raises(ResourceNotFoundError):
        service.get_customer_order_history(9999999)

    with pytest.raises(ValidationError):
        service.get_customer_order_history(c1.id, limit=0)
    with pytest.raises(ValidationError):
        service.get_customer_order_history(c1.id, offset=-1)

    assert not db_session.dirty

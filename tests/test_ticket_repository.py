from collections.abc import Generator

import pytest
from sqlalchemy import inspect, select
from sqlalchemy.orm import Session

from app.db.models import (
    Customer,
    Order,
    OrderStatus,
    Ticket,
    TicketCategory,
    TicketStatus,
)
from app.db.session import SessionLocal, engine
from app.repositories import RecordNotFoundError, TicketRepository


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


def _create_customer_and_order(session: Session, suffix: str) -> tuple[Customer, Order]:
    customer = Customer(
        name=f"Ticket User {suffix}",
        email=f"ticket.{suffix}@example.com",
    )
    order = Order(
        customer=customer,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=50000,
    )
    session.add_all([customer, order])
    session.flush()
    return customer, order


def test_ticket_creation_and_validation(db_session: Session) -> None:
    repo = TicketRepository(db_session)
    customer, order = _create_customer_and_order(db_session, "create")

    t_with_order = repo.create_ticket(
        customer_id=customer.id,
        order_id=order.id,
        category=TicketCategory.DAMAGED_ITEM,
        status=TicketStatus.OPEN,
        summary="  Screen has a crack on arrival.  ",
    )
    t_without_order = repo.create_ticket(
        customer_id=customer.id,
        summary="General warranty inquiry.",
    )

    assert t_with_order.id is not None
    assert t_with_order.order_id == order.id
    assert t_with_order.summary == "Screen has a crack on arrival."
    assert t_without_order.id is not None
    assert t_without_order.order_id is None
    assert t_without_order.category == TicketCategory.GENERAL
    assert t_without_order.status == TicketStatus.OPEN

    with pytest.raises(ValueError):
        repo.create_ticket(customer_id=customer.id, summary="   ")


def test_ticket_lookup_and_ownership_isolation(db_session: Session) -> None:
    repo = TicketRepository(db_session)
    c1, o1 = _create_customer_and_order(db_session, "own1")
    c2, _ = _create_customer_and_order(db_session, "own2")

    ticket = repo.create_ticket(
        customer_id=c1.id,
        order_id=o1.id,
        summary="Ownership test ticket",
    )

    assert repo.get_by_id(ticket.id) is ticket
    assert repo.get_by_id(-999999) is None

    assert repo.get_by_id_for_customer(ticket.id, c1.id) is ticket
    assert repo.get_by_id_for_customer(ticket.id, c2.id) is None
    assert repo.get_by_id_for_customer(-999999, c1.id) is None


def test_get_ticket_with_order_eager_loads_and_handles_none_order(
    db_session: Session,
) -> None:
    repo = TicketRepository(db_session)
    c1, o1 = _create_customer_and_order(db_session, "eager1")
    c2, _ = _create_customer_and_order(db_session, "eager2")

    t_with_order = repo.create_ticket(
        customer_id=c1.id,
        order_id=o1.id,
        summary="Ticket with order",
    )
    t_no_order = repo.create_ticket(
        customer_id=c1.id,
        order_id=None,
        summary="Ticket without order",
    )

    db_session.expire_all()
    loaded_with_order = repo.get_ticket_with_order(t_with_order.id, c1.id)
    assert loaded_with_order is not None
    assert "order" not in inspect(loaded_with_order).unloaded
    db_session.expunge(loaded_with_order)
    assert loaded_with_order.order is not None
    assert loaded_with_order.order.id == o1.id

    loaded_no_order = repo.get_ticket_with_order(t_no_order.id, c1.id)
    assert loaded_no_order is not None
    assert "order" not in inspect(loaded_no_order).unloaded
    assert loaded_no_order.order is None

    # Non-owning customer cannot retrieve
    assert repo.get_ticket_with_order(t_with_order.id, c2.id) is None


def test_ticket_filtering_and_pagination(db_session: Session) -> None:
    repo = TicketRepository(db_session)
    c1, o1 = _create_customer_and_order(db_session, "filt1")
    c2, _ = _create_customer_and_order(db_session, "filt2")

    t1 = repo.create_ticket(
        customer_id=c1.id,
        order_id=o1.id,
        category=TicketCategory.WARRANTY,
        status=TicketStatus.AWAITING_APPROVAL,
        summary="Filter test 1",
    )
    t2 = repo.create_ticket(
        customer_id=c1.id,
        category=TicketCategory.WARRANTY,
        status=TicketStatus.AWAITING_APPROVAL,
        summary="Filter test 2",
    )
    t3 = repo.create_ticket(
        customer_id=c1.id,
        category=TicketCategory.BILLING,
        status=TicketStatus.OPEN,
        summary="Filter test 3",
    )
    repo.create_ticket(
        customer_id=c2.id,
        category=TicketCategory.BILLING,
        status=TicketStatus.OPEN,
        summary="Other customer ticket",
    )

    p1 = repo.list_by_customer(c1.id, limit=2, offset=0)
    p2 = repo.list_by_customer(c1.id, limit=2, offset=2)
    assert [t.id for t in p1] == [t1.id, t2.id]
    assert [t.id for t in p2] == [t3.id]

    awaiting = repo.list_by_status(TicketStatus.AWAITING_APPROVAL, limit=100, offset=0)
    awaiting_ids = {t.id for t in awaiting}
    assert {t1.id, t2.id}.issubset(awaiting_ids)

    warranty = repo.list_by_category(TicketCategory.WARRANTY, limit=100, offset=0)
    warranty_ids = {t.id for t in warranty}
    assert {t1.id, t2.id}.issubset(warranty_ids)

    with pytest.raises(ValueError):
        repo.list_by_customer(c1.id, limit=0, offset=0)
    with pytest.raises(ValueError):
        repo.list_by_status(TicketStatus.OPEN, limit=10, offset=-1)


def test_ticket_update_status_and_transaction_rollback(db_session: Session) -> None:
    repo = TicketRepository(db_session)
    customer, _ = _create_customer_and_order(db_session, "status_tx")

    ticket = repo.create_ticket(
        customer_id=customer.id,
        status=TicketStatus.OPEN,
        summary="Rollback status test",
    )
    ticket_id = ticket.id

    updated = repo.update_status(ticket_id, TicketStatus.IN_PROGRESS)
    assert updated.status == TicketStatus.IN_PROGRESS

    with pytest.raises(RecordNotFoundError):
        repo.update_status(-999999, TicketStatus.CLOSED)

    # Repository methods do not commit; rollback reverts creation & status update.
    db_session.rollback()
    assert db_session.scalar(select(Ticket).where(Ticket.id == ticket_id)) is None

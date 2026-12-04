from collections.abc import Generator

import pytest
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
from app.schemas import TicketActor
from app.services import (
    BusinessRuleViolationError,
    ResourceNotFoundError,
    TicketLifecycleService,
    ValidationError,
    create_repository_bundle,
)
from app.services.ticket_service import ALLOWED_TICKET_TRANSITIONS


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


def _make_customer_and_order(
    session: Session, suffix: str
) -> tuple[Customer, Order]:
    customer = Customer(name=f"Tkt User {suffix}", email=f"tkt.{suffix}@example.com")
    order = Order(
        customer=customer,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=50000,
    )
    session.add_all([customer, order])
    session.flush()
    return customer, order


def test_create_ticket_with_and_without_order_and_retry_dedup(
    db_session: Session,
) -> None:
    c1, o1 = _make_customer_and_order(db_session, "create1")
    c2, o2 = _make_customer_and_order(db_session, "create2")
    service = TicketLifecycleService(create_repository_bundle(db_session))

    t_no_order = service.create_ticket(
        c1.id, TicketCategory.GENERAL, "Warranty question"
    )
    assert t_no_order.order_id is None
    assert t_no_order.status == TicketStatus.OPEN
    assert t_no_order.order is None

    t_with_order = service.create_ticket(
        c1.id,
        TicketCategory.DAMAGED_ITEM,
        "Cracked screen on arrival",
        order_id=o1.id,
    )
    assert t_with_order.order_id == o1.id
    assert t_with_order.order is not None
    assert t_with_order.order.id == o1.id

    # Idempotent retry returns the same open ticket
    t_retry = service.create_ticket(
        c1.id,
        TicketCategory.DAMAGED_ITEM,
        "Cracked screen on arrival",
        order_id=o1.id,
    )
    assert t_retry.id == t_with_order.id

    # Cross-customer order association rejected
    with pytest.raises(ResourceNotFoundError):
        service.create_ticket(
            c1.id, TicketCategory.ORDER_ISSUE, "Other order", order_id=o2.id
        )

    # Nonexistent customer rejected
    with pytest.raises(ResourceNotFoundError):
        service.create_ticket(9999999, TicketCategory.GENERAL, "Missing customer")


def test_get_and_list_customer_tickets_with_filters_and_pagination(
    db_session: Session,
) -> None:
    c1, o1 = _make_customer_and_order(db_session, "list1")
    c2, o2 = _make_customer_and_order(db_session, "list2")
    service = TicketLifecycleService(create_repository_bundle(db_session))

    t1 = service.create_ticket(c1.id, TicketCategory.BILLING, "Billing 1", order_id=o1.id)
    t2 = service.create_ticket(c1.id, TicketCategory.BILLING, "Billing 2")
    t3 = service.create_ticket(c1.id, TicketCategory.WARRANTY, "Warranty 1")
    c2_t = service.create_ticket(c2.id, TicketCategory.BILLING, "C2 Billing", order_id=o2.id)

    # Retrieval & ownership isolation
    fetched = service.get_ticket(c1.id, t1.id)
    assert fetched.id == t1.id
    with pytest.raises(ResourceNotFoundError):
        service.get_ticket(c2.id, t1.id)
    with pytest.raises(ResourceNotFoundError):
        service.get_ticket(c1.id, c2_t.id)

    # Pagination
    p1 = service.list_customer_tickets(c1.id, limit=2, offset=0)
    p2 = service.list_customer_tickets(c1.id, limit=2, offset=2)
    assert [t.id for t in p1.tickets] == [t1.id, t2.id]
    assert [t.id for t in p2.tickets] == [t3.id]

    # Status & category filtering
    billing = service.list_customer_tickets(
        c1.id, category=TicketCategory.BILLING, status=TicketStatus.OPEN
    )
    assert {t.id for t in billing.tickets} == {t1.id, t2.id}


def test_all_permitted_and_prohibited_status_transitions(
    db_session: Session,
) -> None:
    c1, _ = _make_customer_and_order(db_session, "matrix")
    service = TicketLifecycleService(create_repository_bundle(db_session))

    # Test every permitted transition in ALLOWED_TICKET_TRANSITIONS
    # 1. OPEN -> IN_PROGRESS -> AWAITING_APPROVAL -> IN_PROGRESS -> RESOLVED -> CLOSED
    t1 = service.create_ticket(c1.id, TicketCategory.ORDER_ISSUE, "Matrix path 1")
    assert (
        service.update_ticket_status(
            c1.id, t1.id, TicketStatus.IN_PROGRESS, actor=TicketActor.INTERNAL
        ).status
        == TicketStatus.IN_PROGRESS
    )
    assert (
        service.update_ticket_status(
            c1.id, t1.id, TicketStatus.AWAITING_APPROVAL, actor=TicketActor.INTERNAL
        ).status
        == TicketStatus.AWAITING_APPROVAL
    )
    assert (
        service.update_ticket_status(
            c1.id, t1.id, TicketStatus.IN_PROGRESS, actor=TicketActor.INTERNAL
        ).status
        == TicketStatus.IN_PROGRESS
    )
    assert (
        service.update_ticket_status(
            c1.id, t1.id, TicketStatus.RESOLVED, actor=TicketActor.INTERNAL
        ).status
        == TicketStatus.RESOLVED
    )
    assert (
        service.update_ticket_status(
            c1.id, t1.id, TicketStatus.CLOSED, actor=TicketActor.INTERNAL
        ).status
        == TicketStatus.CLOSED
    )

    # 2. AWAITING_APPROVAL -> RESOLVED, and RESOLVED -> IN_PROGRESS (with allow_reopen=True)
    t2 = service.create_ticket(c1.id, TicketCategory.ORDER_ISSUE, "Matrix path 2")
    service.update_ticket_status(
        c1.id, t2.id, TicketStatus.IN_PROGRESS, actor=TicketActor.INTERNAL
    )
    service.update_ticket_status(
        c1.id, t2.id, TicketStatus.AWAITING_APPROVAL, actor=TicketActor.INTERNAL
    )
    assert (
        service.update_ticket_status(
            c1.id, t2.id, TicketStatus.RESOLVED, actor=TicketActor.INTERNAL
        ).status
        == TicketStatus.RESOLVED
    )
    # Without allow_reopen=True, RESOLVED -> IN_PROGRESS is rejected
    with pytest.raises(BusinessRuleViolationError):
        service.update_ticket_status(
            c1.id,
            t2.id,
            TicketStatus.IN_PROGRESS,
            actor=TicketActor.INTERNAL,
            allow_reopen=False,
        )
    assert (
        service.update_ticket_status(
            c1.id,
            t2.id,
            TicketStatus.IN_PROGRESS,
            actor=TicketActor.INTERNAL,
            allow_reopen=True,
        ).status
        == TicketStatus.IN_PROGRESS
    )

    # Exhaustively test every prohibited (from_status, to_status) pair
    all_statuses = list(TicketStatus)
    for from_status in all_statuses:
        allowed = ALLOWED_TICKET_TRANSITIONS[from_status]
        for to_status in all_statuses:
            if to_status in allowed:
                continue
            ticket = Ticket(
                customer_id=c1.id,
                category=TicketCategory.GENERAL,
                status=from_status,
                summary=f"Prohibited {from_status.value}->{to_status.value}",
            )
            db_session.add(ticket)
            db_session.commit()

            with pytest.raises(BusinessRuleViolationError):
                service.update_ticket_status(
                    c1.id,
                    ticket.id,
                    to_status,
                    actor=TicketActor.INTERNAL,
                    allow_reopen=True,
                )
            # Status remains unchanged after failed transition
            db_session.refresh(ticket)
            assert ticket.status == from_status


def test_customer_actor_restrictions_and_unknown_status_validation(
    db_session: Session,
) -> None:
    c1, _ = _make_customer_and_order(db_session, "cust_act")
    service = TicketLifecycleService(create_repository_bundle(db_session))
    ticket = service.create_ticket(c1.id, TicketCategory.GENERAL, "Actor guard")

    for forbidden in (
        TicketStatus.IN_PROGRESS,
        TicketStatus.AWAITING_APPROVAL,
        TicketStatus.RESOLVED,
        TicketStatus.CLOSED,
    ):
        with pytest.raises(BusinessRuleViolationError):
            service.update_ticket_status(
                c1.id, ticket.id, forbidden, actor=TicketActor.CUSTOMER
            )

    with pytest.raises(ValidationError):
        service.update_ticket_status(
            c1.id,
            ticket.id,
            "not_a_real_status",  # type: ignore[arg-type]
            actor=TicketActor.INTERNAL,
        )

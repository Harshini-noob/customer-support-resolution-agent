from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import (
    Customer,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
)
from app.db.session import SessionLocal, engine
from app.schemas import RefundItemRequest, RefundProposalStatus
from app.services import (
    BusinessRuleViolationError,
    PaymentService,
    RefundCalculationService,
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


def _make_customer(session: Session, suffix: str) -> Customer:
    c = Customer(name=f"Ref User {suffix}", email=f"ref.{suffix}@example.com")
    session.add(c)
    session.flush()
    return c


def _make_delivered_order(
    session: Session,
    customer: Customer,
    *,
    now: datetime,
    items: list[tuple[str, str, int, int]],
    payments: list[tuple[str, PaymentStatus, int, int, str]],
    status: OrderStatus = OrderStatus.DELIVERED,
    days_ago: int = 5,
) -> tuple[Order, list[OrderItem]]:
    total = sum(q * p for _, _, q, p in items)
    order = Order(
        customer_id=customer.id,
        status=status,
        currency="INR",
        total_amount_minor=total,
        delivered_at=now - timedelta(days=days_ago) if status == OrderStatus.DELIVERED else None,
    )
    session.add(order)
    session.flush()

    created_items: list[OrderItem] = []
    for pid, pname, qty, price in items:
        oi = OrderItem(
            order_id=order.id,
            product_id=pid,
            product_name=pname,
            quantity=qty,
            unit_price_minor=price,
        )
        session.add(oi)
        created_items.append(oi)

    for ref, pay_status, amt, refunded, curr in payments:
        session.add(
            Payment(
                order_id=order.id,
                provider_reference=ref,
                status=pay_status,
                amount_minor=amt,
                refunded_amount_minor=refunded,
                currency=curr,
            )
        )
    session.flush()
    return order, created_items


def test_payment_refunded_amount_db_constraints(db_session: Session) -> None:
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    customer = _make_customer(db_session, "dbchk")
    order, _ = _make_delivered_order(
        db_session,
        customer,
        now=now,
        items=[("SKU-1", "Item 1", 1, 10000)],
        payments=[],
    )

    # Negative refunded_amount_minor rejected by PostgreSQL CHECK constraint
    with pytest.raises(IntegrityError):
        db_session.execute(
            text(
                "INSERT INTO payments (order_id, provider_reference, status, amount_minor, refunded_amount_minor, currency) "
                "VALUES (:oid, 'pay_chk_neg', 'captured', 10000, -1, 'INR')"
            ),
            {"oid": order.id},
        )
    db_session.rollback()

    # refunded_amount_minor > amount_minor rejected by PostgreSQL CHECK constraint
    with pytest.raises(IntegrityError):
        db_session.execute(
            text(
                "INSERT INTO payments (order_id, provider_reference, status, amount_minor, refunded_amount_minor, currency) "
                "VALUES (:oid, 'pay_chk_over', 'captured', 10000, 10001, 'INR')"
            ),
            {"oid": order.id},
        )
    db_session.rollback()


def test_payment_verification_statuses_and_multiple_attempts(
    db_session: Session,
) -> None:
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    customer = _make_customer(db_session, "payver")
    order, _ = _make_delivered_order(
        db_session,
        customer,
        now=now,
        items=[("SKU-1", "Monitor", 1, 200000)],
        payments=[
            ("pay_v_fail", PaymentStatus.FAILED, 200000, 0, "INR"),
            ("pay_v_pend", PaymentStatus.PENDING, 200000, 0, "INR"),
            ("pay_v_auth", PaymentStatus.AUTHORIZED, 200000, 0, "INR"),
            ("pay_v_part", PaymentStatus.PARTIALLY_REFUNDED, 120000, 20000, "INR"),
            ("pay_v_cap", PaymentStatus.CAPTURED, 80000, 0, "INR"),
            ("pay_v_full_ref", PaymentStatus.REFUNDED, 50000, 50000, "INR"),
        ],
    )

    service = PaymentService(create_repository_bundle(db_session))
    verification = service.get_payment_verification(customer.id, order.id)

    assert verification.total_captured_minor == 250000
    assert verification.total_refunded_minor == 70000
    assert verification.total_remaining_refundable_minor == 180000
    assert len(verification.payments) == 6
    assert not db_session.dirty


def test_propose_refund_single_and_multiple_items_fifo_allocation(
    db_session: Session,
) -> None:
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    customer = _make_customer(db_session, "fifo")
    order, items = _make_delivered_order(
        db_session,
        customer,
        now=now,
        items=[
            ("SKU-A", "Headphones", 2, 50000),
            ("SKU-B", "Case", 1, 20000),
        ],
        payments=[
            ("pay_fifo_fail", PaymentStatus.FAILED, 120000, 0, "INR"),
            ("pay_fifo_1", PaymentStatus.PARTIALLY_REFUNDED, 70000, 20000, "INR"),
            ("pay_fifo_2", PaymentStatus.CAPTURED, 70000, 0, "INR"),
        ],
    )

    service = RefundCalculationService(create_repository_bundle(db_session))
    proposal = service.propose_refund(
        customer.id,
        order.id,
        [
            RefundItemRequest(order_item_id=items[0].id, quantity=1),
            RefundItemRequest(order_item_id=items[1].id, quantity=1),
        ],
        evaluated_at=now,
    )

    assert proposal.proposal_status == RefundProposalStatus.PROPOSED
    assert proposal.executed is False
    assert proposal.approved is False
    assert proposal.item_subtotal_minor == 70000
    assert proposal.proposed_refund_minor == 70000
    assert proposal.currency == "INR"
    assert [(a.provider_reference, a.allocated_refund_minor) for a in proposal.payment_allocation] == [
        ("pay_fifo_1", 50000),
        ("pay_fifo_2", 20000),
    ]
    assert not db_session.dirty
    assert not db_session.new
    assert not db_session.deleted


def test_refund_validation_and_business_rule_failures(db_session: Session) -> None:
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    c1 = _make_customer(db_session, "err1")
    c2 = _make_customer(db_session, "err2")

    o_ok, items_ok = _make_delivered_order(
        db_session,
        c1,
        now=now,
        items=[("SKU-1", "Keyboard", 2, 50000)],
        payments=[("pay_ok_1", PaymentStatus.PARTIALLY_REFUNDED, 100000, 60000, "INR")],
    )
    o_no_cap, items_nocap = _make_delivered_order(
        db_session,
        c1,
        now=now,
        items=[("SKU-2", "Mouse", 1, 30000)],
        payments=[("pay_fail_only", PaymentStatus.FAILED, 30000, 0, "INR")],
    )
    o_curr_mismatch, items_curr = _make_delivered_order(
        db_session,
        c1,
        now=now,
        items=[("SKU-3", "Stand", 1, 30000)],
        payments=[("pay_usd", PaymentStatus.CAPTURED, 30000, 0, "USD")],
    )
    o_expired, items_exp = _make_delivered_order(
        db_session,
        c1,
        now=now,
        items=[("SKU-4", "Cable", 1, 10000)],
        payments=[("pay_exp", PaymentStatus.CAPTURED, 10000, 0, "INR")],
        days_ago=45,
    )
    o_zero_price, items_zero = _make_delivered_order(
        db_session,
        c1,
        now=now,
        items=[("SKU-5", "Free Promo", 1, 0)],
        payments=[("pay_zero", PaymentStatus.CAPTURED, 10000, 0, "INR")],
    )

    service = RefundCalculationService(create_repository_bundle(db_session))

    # Zero or negative quantities
    with pytest.raises(ValidationError):
        service.propose_refund(
            c1.id, o_ok.id, [RefundItemRequest(order_item_id=items_ok[0].id, quantity=0)], evaluated_at=now
        )
    with pytest.raises(ValidationError):
        service.propose_refund(
            c1.id, o_ok.id, [RefundItemRequest(order_item_id=items_ok[0].id, quantity=-1)], evaluated_at=now
        )

    # Zero total refund amount
    with pytest.raises(ValidationError):
        service.propose_refund(
            c1.id, o_zero_price.id, [RefundItemRequest(order_item_id=items_zero[0].id, quantity=1)], evaluated_at=now
        )

    # Invalid item ID (does not belong to order)
    with pytest.raises(ValidationError):
        service.propose_refund(
            c1.id, o_ok.id, [RefundItemRequest(order_item_id=items_nocap[0].id, quantity=1)], evaluated_at=now
        )

    # Quantity exceeding purchased quantity
    with pytest.raises(ValidationError):
        service.propose_refund(
            c1.id, o_ok.id, [RefundItemRequest(order_item_id=items_ok[0].id, quantity=3)], evaluated_at=now
        )

    # Cross-customer access
    with pytest.raises(ResourceNotFoundError):
        service.propose_refund(
            c2.id, o_ok.id, [RefundItemRequest(order_item_id=items_ok[0].id, quantity=1)], evaluated_at=now
        )

    # Requested refund (50000) exceeds remaining refundable balance (40000)
    with pytest.raises(BusinessRuleViolationError):
        service.propose_refund(
            c1.id, o_ok.id, [RefundItemRequest(order_item_id=items_ok[0].id, quantity=1)], evaluated_at=now
        )

    # No captured payment
    with pytest.raises(BusinessRuleViolationError):
        service.propose_refund(
            c1.id, o_no_cap.id, [RefundItemRequest(order_item_id=items_nocap[0].id, quantity=1)], evaluated_at=now
        )

    # Currency mismatch
    with pytest.raises(BusinessRuleViolationError):
        service.propose_refund(
            c1.id, o_curr_mismatch.id, [RefundItemRequest(order_item_id=items_curr[0].id, quantity=1)], evaluated_at=now
        )

    # Return eligibility failure (outside 30-day window)
    with pytest.raises(BusinessRuleViolationError):
        service.propose_refund(
            c1.id, o_expired.id, [RefundItemRequest(order_item_id=items_exp[0].id, quantity=1)], evaluated_at=now
        )

    assert not db_session.dirty

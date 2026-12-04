from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import event
from sqlalchemy.orm import Session

from app.db.models import (
    Customer,
    Order,
    OrderItem,
    OrderStatus,
    Payment,
    PaymentStatus,
    TicketCategory,
    TicketStatus,
)
from app.db.session import SessionLocal, engine
from app.schemas import (
    RefundItemRequest,
    RefundProposalStatus,
    ReturnEligibilityReasonCode,
    TicketActor,
)
from app.services import (
    BusinessRuleViolationError,
    InvestigationService,
    PaymentService,
    RefundCalculationService,
    ResourceNotFoundError,
    ReturnEligibilityService,
    TicketLifecycleService,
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


def _seed_e2e_fixtures(
    session: Session, now: datetime
) -> tuple[Customer, Customer, Order, list[OrderItem], Order, list[OrderItem], Order]:
    c1 = Customer(name="E2E Customer One", email="e2e.one@example.com")
    c2 = Customer(name="E2E Customer Two", email="e2e.two@example.com")
    session.add_all([c1, c2])
    session.flush()

    # Order 1: delivered within return window (10 days ago), 2 items, failed + 2 captured payments
    o_eligible = Order(
        customer_id=c1.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=180000,
        delivered_at=now - timedelta(days=10),
    )
    # Order 2: delivered outside return window (45 days ago)
    o_expired = Order(
        customer_id=c1.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=50000,
        delivered_at=now - timedelta(days=45),
    )
    # Order 3: delivered, no captured payments (failed only)
    o_no_pay = Order(
        customer_id=c1.id,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=30000,
        delivered_at=now - timedelta(days=3),
    )
    session.add_all([o_eligible, o_expired, o_no_pay])
    session.flush()

    o1_items = [
        OrderItem(
            order_id=o_eligible.id,
            product_id="SKU-E2E-1",
            product_name="Studio Monitor",
            quantity=1,
            unit_price_minor=120000,
        ),
        OrderItem(
            order_id=o_eligible.id,
            product_id="SKU-E2E-2",
            product_name="Audio Interface",
            quantity=2,
            unit_price_minor=30000,
        ),
    ]
    o2_items = [
        OrderItem(
            order_id=o_expired.id,
            product_id="SKU-E2E-3",
            product_name="USB Microphone",
            quantity=1,
            unit_price_minor=50000,
        )
    ]
    o3_items = [
        OrderItem(
            order_id=o_no_pay.id,
            product_id="SKU-E2E-4",
            product_name="XLR Cable",
            quantity=1,
            unit_price_minor=30000,
        )
    ]

    payments = [
        Payment(
            order_id=o_eligible.id,
            provider_reference="pay_e2e_fail",
            status=PaymentStatus.FAILED,
            amount_minor=180000,
            refunded_amount_minor=0,
            currency="INR",
        ),
        Payment(
            order_id=o_eligible.id,
            provider_reference="pay_e2e_cap1",
            status=PaymentStatus.PARTIALLY_REFUNDED,
            amount_minor=100000,
            refunded_amount_minor=20000,
            currency="INR",
        ),
        Payment(
            order_id=o_eligible.id,
            provider_reference="pay_e2e_cap2",
            status=PaymentStatus.CAPTURED,
            amount_minor=80000,
            refunded_amount_minor=0,
            currency="INR",
        ),
        Payment(
            order_id=o_expired.id,
            provider_reference="pay_e2e_exp",
            status=PaymentStatus.CAPTURED,
            amount_minor=50000,
            refunded_amount_minor=0,
            currency="INR",
        ),
        Payment(
            order_id=o_no_pay.id,
            provider_reference="pay_e2e_nopay_fail",
            status=PaymentStatus.FAILED,
            amount_minor=30000,
            refunded_amount_minor=0,
            currency="INR",
        ),
    ]
    session.add_all([*o1_items, *o2_items, *o3_items, *payments])
    session.flush()
    return c1, c2, o_eligible, o1_items, o_expired, o2_items, o_no_pay


def test_scenario_a_normal_order_investigation_read_only(
    db_session: Session,
) -> None:
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    c1, _c2, o_eligible, _o1_items, _o_exp, _o2_items, _o_nopay = _seed_e2e_fixtures(
        db_session, now
    )
    c1_id, o_id = c1.id, o_eligible.id
    bundle = create_repository_bundle(db_session)
    inv_service = InvestigationService(bundle)

    db_session.expire_all()
    query_count = 0

    def count_queries(conn, cursor, statement, parameters, context, executemany):
        nonlocal query_count
        query_count += 1

    event.listen(engine, "before_cursor_execute", count_queries)
    try:
        result = inv_service.investigate_order(c1_id, o_id)
    finally:
        event.remove(engine, "before_cursor_execute", count_queries)

    assert result.customer.id == c1_id
    assert result.order.id == o_id
    assert len(result.items) == 2
    assert len(result.payments) == 3
    assert result.returns == []
    assert result.tickets == []
    assert query_count <= 6
    assert not db_session.dirty
    assert not db_session.new
    assert not db_session.deleted


def test_scenario_b_eligible_return_and_refund_proposal(
    db_session: Session,
) -> None:
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    c1, _c2, o_eligible, o1_items, _o_exp, _o2_items, _o_nopay = _seed_e2e_fixtures(
        db_session, now
    )
    bundle = create_repository_bundle(db_session)
    eligibility_service = ReturnEligibilityService(bundle)
    payment_service = PaymentService(bundle)
    refund_service = RefundCalculationService(
        bundle,
        eligibility_service=eligibility_service,
        payment_service=payment_service,
    )

    eligibility = eligibility_service.evaluate_return_eligibility(
        c1.id, o_eligible.id, evaluated_at=now
    )
    assert eligibility.eligible is True
    assert eligibility.reason_code == ReturnEligibilityReasonCode.ELIGIBLE

    verification = payment_service.get_payment_verification(c1.id, o_eligible.id)
    # 100000 + 80000 captured (failed ignored), 20000 already refunded -> 160000 remaining
    assert verification.total_captured_minor == 180000
    assert verification.total_refunded_minor == 20000
    assert verification.total_remaining_refundable_minor == 160000

    # Request refund for Studio Monitor (120000) + 1 Audio Interface (30000) = 150000
    proposal = refund_service.propose_refund(
        c1.id,
        o_eligible.id,
        [
            RefundItemRequest(order_item_id=o1_items[0].id, quantity=1),
            RefundItemRequest(order_item_id=o1_items[1].id, quantity=1),
        ],
        evaluated_at=now,
    )
    assert proposal.proposal_status == RefundProposalStatus.PROPOSED
    assert proposal.proposed_refund_minor == 150000
    assert proposal.executed is False
    assert proposal.approved is False
    assert [(a.provider_reference, a.allocated_refund_minor) for a in proposal.payment_allocation] == [
        ("pay_e2e_cap1", 80000),
        ("pay_e2e_cap2", 70000),
    ]

    # Verify payment records remain unmodified
    after = payment_service.get_payment_verification(c1.id, o_eligible.id)
    assert after.total_remaining_refundable_minor == 160000
    assert not db_session.dirty


def test_scenario_c_expired_return_rejects_refund_proposal(
    db_session: Session,
) -> None:
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    c1, _c2, _o_el, _o1_items, o_expired, o2_items, _o_nopay = _seed_e2e_fixtures(
        db_session, now
    )
    bundle = create_repository_bundle(db_session)
    eligibility_service = ReturnEligibilityService(bundle)
    refund_service = RefundCalculationService(
        bundle, eligibility_service=eligibility_service
    )

    eligibility = eligibility_service.evaluate_return_eligibility(
        c1.id, o_expired.id, evaluated_at=now
    )
    assert eligibility.eligible is False
    assert eligibility.reason_code == ReturnEligibilityReasonCode.RETURN_WINDOW_EXPIRED

    with pytest.raises(BusinessRuleViolationError):
        refund_service.propose_refund(
            c1.id,
            o_expired.id,
            [RefundItemRequest(order_item_id=o2_items[0].id, quantity=1)],
            evaluated_at=now,
        )
    assert not db_session.dirty


def test_scenario_d_and_e_damaged_item_ticket_and_awaiting_approval(
    db_session: Session,
) -> None:
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    c1, _c2, o_eligible, o1_items, _o_exp, _o2_items, _o_nopay = _seed_e2e_fixtures(
        db_session, now
    )
    bundle = create_repository_bundle(db_session)
    inv_service = InvestigationService(bundle)
    refund_service = RefundCalculationService(bundle)
    ticket_service = TicketLifecycleService(bundle)
    payment_service = PaymentService(bundle)

    # Scenario D: Investigate order, open damaged-item ticket, transition internally
    inv = inv_service.investigate_order(c1.id, o_eligible.id)
    assert inv.order.id == o_eligible.id

    ticket = ticket_service.create_ticket(
        c1.id,
        TicketCategory.DAMAGED_ITEM,
        "Studio Monitor speaker cone dented.",
        order_id=o_eligible.id,
    )
    assert ticket.status == TicketStatus.OPEN
    assert ticket.customer_id == c1.id
    assert ticket.order_id == o_eligible.id

    fetched = ticket_service.get_ticket(c1.id, ticket.id)
    assert fetched.order is not None
    assert fetched.order.id == o_eligible.id

    # Scenario E: Calculate refund proposal & move ticket to AWAITING_APPROVAL
    proposal = refund_service.propose_refund(
        c1.id,
        o_eligible.id,
        [RefundItemRequest(order_item_id=o1_items[0].id, quantity=1)],
        evaluated_at=now,
    )
    assert proposal.executed is False
    assert proposal.approved is False

    in_prog = ticket_service.update_ticket_status(
        c1.id, ticket.id, TicketStatus.IN_PROGRESS, actor=TicketActor.INTERNAL
    )
    assert in_prog.status == TicketStatus.IN_PROGRESS

    awaiting = ticket_service.update_ticket_status(
        c1.id, ticket.id, TicketStatus.AWAITING_APPROVAL, actor=TicketActor.INTERNAL
    )
    assert awaiting.status == TicketStatus.AWAITING_APPROVAL
    assert awaiting.status != TicketStatus.RESOLVED

    # Payment status & balance remain completely unchanged
    verification = payment_service.get_payment_verification(c1.id, o_eligible.id)
    assert verification.total_remaining_refundable_minor == 160000


def test_security_integration_isolation_and_error_guards(
    db_session: Session,
) -> None:
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    c1, c2, o_eligible, o1_items, _o_exp, _o2_items, o_no_pay = _seed_e2e_fixtures(
        db_session, now
    )
    bundle = create_repository_bundle(db_session)
    inv_service = InvestigationService(bundle)
    refund_service = RefundCalculationService(bundle)
    ticket_service = TicketLifecycleService(bundle)
    payment_service = PaymentService(bundle)

    ticket = ticket_service.create_ticket(
        c1.id, TicketCategory.ORDER_ISSUE, "C1 private ticket", order_id=o_eligible.id
    )

    # Cross-customer order investigation
    with pytest.raises(ResourceNotFoundError):
        inv_service.investigate_order(c2.id, o_eligible.id)

    # Cross-customer ticket retrieval & modification
    with pytest.raises(ResourceNotFoundError):
        ticket_service.get_ticket(c2.id, ticket.id)
    with pytest.raises(ResourceNotFoundError):
        ticket_service.update_ticket_status(
            c2.id, ticket.id, TicketStatus.IN_PROGRESS, actor=TicketActor.INTERNAL
        )

    # Cross-customer refund proposal
    with pytest.raises(ResourceNotFoundError):
        refund_service.propose_refund(
            c2.id,
            o_eligible.id,
            [RefundItemRequest(order_item_id=o1_items[0].id, quantity=1)],
            evaluated_at=now,
        )

    # Invalid customer ID & missing order
    with pytest.raises(ValidationError):
        inv_service.investigate_order(0, o_eligible.id)
    with pytest.raises(ResourceNotFoundError):
        inv_service.investigate_order(c1.id, 9999999)

    # Missing captured payment records (failed-only order)
    no_pay_ver = payment_service.get_payment_verification(c1.id, o_no_pay.id)
    assert no_pay_ver.total_remaining_refundable_minor == 0

    # Customer actor cannot perform internal transitions; invalid transitions rejected
    with pytest.raises(BusinessRuleViolationError):
        ticket_service.update_ticket_status(
            c1.id, ticket.id, TicketStatus.RESOLVED, actor=TicketActor.CUSTOMER
        )
    with pytest.raises(BusinessRuleViolationError):
        ticket_service.update_ticket_status(
            c1.id, ticket.id, TicketStatus.CLOSED, actor=TicketActor.INTERNAL
        )

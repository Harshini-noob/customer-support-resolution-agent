from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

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
)
from app.db.session import SessionLocal, engine
from app.schemas import RefundProposalStatus
from app.services import (
    DatabaseOperationError,
    PaymentService,
    RefundCalculationService,
    create_repository_bundle,
)
from app.tools import (
    PaymentRefundToolset,
    PaymentSummaryOutput,
    RefundProposalOutput,
    ToolRegistry,
    ToolStatus,
    TrustedCustomerContext,
    create_payment_refund_tool_registry,
    create_trusted_customer_context,
    get_payment_refund_tool_registry,
    register_payment_refund_tools,
)


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    """Provide a transactional session that rolls back all synthetic test data."""
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


def _ctx(customer_id: int) -> TrustedCustomerContext:
    return create_trusted_customer_context(
        customer_id, auth_source="test_server_auth", authenticated=True
    )


def _create_payment_fixtures(session: Session):
    now = datetime.now(UTC)
    c1 = Customer(name="Pay User One", email="pay.one@example.com")
    c2 = Customer(name="Pay User Two", email="pay.two@example.com")

    # o1: multiple payments (failed + partially refunded + captured) for FIFO testing
    o1 = Order(
        customer=c1,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=300000,
        delivered_at=now - timedelta(days=5),
    )
    o1_item1 = OrderItem(
        order=o1,
        product_id="SKU-PAY-1",
        product_name="Item One",
        quantity=2,
        unit_price_minor=100000,
    )
    o1_item2 = OrderItem(
        order=o1,
        product_id="SKU-PAY-2",
        product_name="Item Two",
        quantity=1,
        unit_price_minor=100000,
    )
    p1_fail = Payment(
        order=o1,
        provider_reference="pay_o1_fail",
        status=PaymentStatus.FAILED,
        amount_minor=150000,
        refunded_amount_minor=0,
        currency="INR",
    )
    p1_part = Payment(
        order=o1,
        provider_reference="pay_o1_partial",
        status=PaymentStatus.PARTIALLY_REFUNDED,
        amount_minor=150000,
        refunded_amount_minor=50000,
        currency="INR",
    )
    p1_cap = Payment(
        order=o1,
        provider_reference="pay_o1_captured",
        status=PaymentStatus.CAPTURED,
        amount_minor=150000,
        refunded_amount_minor=0,
        currency="INR",
    )

    # o2: fully refunded payment
    o2 = Order(
        customer=c1,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=100000,
        delivered_at=now - timedelta(days=5),
    )
    o2_item = OrderItem(
        order=o2,
        product_id="SKU-PAY-3",
        product_name="Fully Refunded Item",
        quantity=1,
        unit_price_minor=100000,
    )
    p2_full = Payment(
        order=o2,
        provider_reference="pay_o2_refunded",
        status=PaymentStatus.REFUNDED,
        amount_minor=100000,
        refunded_amount_minor=100000,
        currency="INR",
    )

    # o3: order with no payments
    o3 = Order(
        customer=c1,
        status=OrderStatus.PAID,
        currency="INR",
        total_amount_minor=50000,
    )

    # c2_o1: isolated customer 2 order
    c2_o1 = Order(
        customer=c2,
        status=OrderStatus.DELIVERED,
        currency="INR",
        total_amount_minor=80000,
        delivered_at=now - timedelta(days=2),
    )
    c2_p1 = Payment(
        order=c2_o1,
        provider_reference="pay_c2_ok",
        status=PaymentStatus.CAPTURED,
        amount_minor=80000,
        refunded_amount_minor=0,
        currency="INR",
    )

    session.add_all(
        [
            c1,
            c2,
            o1,
            o1_item1,
            o1_item2,
            p1_fail,
            p1_part,
            p1_cap,
            o2,
            o2_item,
            p2_full,
            o3,
            c2_o1,
            c2_p1,
        ]
    )
    session.flush()
    return c1, c2, o1, o1_item1, o1_item2, o2, o2_item, o3, c2_o1


def test_get_payment_summary_multi_partial_full_and_missing(
    db_session: Session,
) -> None:
    c1, _c2, o1, _i1, _i2, o2, _o2_i, o3, _c2_o1 = _create_payment_fixtures(
        db_session
    )
    registry = create_payment_refund_tool_registry(
        create_repository_bundle(db_session)
    )
    assert registry.require_trusted_context is True
    assert (
        get_payment_refund_tool_registry(
            create_repository_bundle(db_session)
        ).require_trusted_context
        is True
    )
    ctx = _ctx(c1.id)

    # Multiple payments (failed + partially refunded + captured)
    res_o1 = registry.invoke(
        "get_payment_summary",
        {"customer_id": c1.id, "order_id": o1.id},
        context=ctx,
    )
    assert res_o1.status == ToolStatus.SUCCESS
    assert isinstance(res_o1.data, PaymentSummaryOutput)
    assert res_o1.data.currency == "INR"
    assert res_o1.data.total_captured_minor == 300000
    assert res_o1.data.total_refunded_minor == 50000
    assert res_o1.data.total_remaining_refundable_minor == 250000
    assert len(res_o1.data.payments) == 3

    # Sensitive fields must not be present
    dumped = res_o1.model_dump(mode="json")
    for p in dumped["data"]["payments"]:
        assert set(p.keys()) == {
            "payment_id",
            "provider_reference",
            "status",
            "amount_minor",
            "refunded_amount_minor",
            "remaining_refundable_minor",
            "currency",
        }

    # Fully refunded payment
    res_o2 = registry.invoke(
        "get_payment_summary",
        {"customer_id": c1.id, "order_id": o2.id},
        context=ctx,
    )
    assert res_o2.status == ToolStatus.SUCCESS
    assert res_o2.data is not None
    assert res_o2.data.total_captured_minor == 100000
    assert res_o2.data.total_refunded_minor == 100000
    assert res_o2.data.total_remaining_refundable_minor == 0

    # Missing payment records
    res_o3 = registry.invoke(
        "get_payment_summary",
        {"customer_id": c1.id, "order_id": o3.id},
        context=ctx,
    )
    assert res_o3.status == ToolStatus.SUCCESS
    assert res_o3.data is not None
    assert res_o3.data.payments == []
    assert res_o3.data.total_remaining_refundable_minor == 0


def test_calculate_refund_proposal_fifo_and_read_only(db_session: Session) -> None:
    c1, _c2, o1, o1_item1, o1_item2, _o2, _o2_i, _o3, _c2_o1 = (
        _create_payment_fixtures(db_session)
    )
    registry = create_payment_refund_tool_registry(
        create_repository_bundle(db_session)
    )
    ctx = _ctx(c1.id)

    executed_statements: list[str] = []

    def record_sql(conn, cursor, statement, parameters, context, executemany):
        executed_statements.append(statement.strip().upper())

    event.listen(engine, "before_cursor_execute", record_sql)
    try:
        # Request 2 units of item1 (200,000 minor) -> FIFO across p1_part (100,000 left) + p1_cap (100,000)
        res = registry.invoke(
            "calculate_refund_proposal",
            {
                "customer_id": c1.id,
                "order_id": o1.id,
                "selected_items": [
                    {"order_item_id": o1_item1.id, "quantity": 2},
                ],
            },
            context=ctx,
        )
    finally:
        event.remove(engine, "before_cursor_execute", record_sql)

    assert res.status == ToolStatus.SUCCESS
    assert isinstance(res.data, RefundProposalOutput)
    assert isinstance(res.data.proposed_refund_minor, int)
    assert res.data.proposed_refund_minor == 200000
    assert res.data.currency == "INR"
    assert res.data.proposal_status == RefundProposalStatus.PROPOSED
    assert res.data.executed is False
    assert res.data.approved is False
    assert len(res.data.payment_allocation) == 2
    assert res.data.payment_allocation[0].provider_reference == "pay_o1_partial"
    assert res.data.payment_allocation[0].allocated_refund_minor == 100000
    assert res.data.payment_allocation[1].provider_reference == "pay_o1_captured"
    assert res.data.payment_allocation[1].allocated_refund_minor == 100000

    assert executed_statements
    assert all(
        not stmt.startswith(("INSERT", "UPDATE", "DELETE"))
        for stmt in executed_statements
    )
    assert not db_session.dirty
    assert not db_session.new
    assert not db_session.deleted

    # Exceeding remaining refundable balance (300,000 > 250,000) is rejected
    exceed = registry.invoke(
        "calculate_refund_proposal",
        {
            "customer_id": c1.id,
            "order_id": o1.id,
            "selected_items": [
                {"order_item_id": o1_item1.id, "quantity": 2},
                {"order_item_id": o1_item2.id, "quantity": 1},
            ],
        },
        context=ctx,
    )
    assert exceed.status == ToolStatus.INVALID_INPUT
    assert exceed.data is None
    assert exceed.error is not None
    assert exceed.error.code == "business_rule_violation"


def test_calculate_refund_proposal_fully_refunded_and_invalid_inputs(
    db_session: Session,
) -> None:
    c1, _c2, o1, o1_item1, _o1_item2, o2, o2_item, _o3, _c2_o1 = (
        _create_payment_fixtures(db_session)
    )
    registry = create_payment_refund_tool_registry(
        create_repository_bundle(db_session)
    )
    ctx = _ctx(c1.id)

    # Fully refunded order has 0 remaining refundable balance
    fully_ref = registry.invoke(
        "calculate_refund_proposal",
        {
            "customer_id": c1.id,
            "order_id": o2.id,
            "selected_items": [{"order_item_id": o2_item.id, "quantity": 1}],
        },
        context=ctx,
    )
    assert fully_ref.status == ToolStatus.INVALID_INPUT
    assert fully_ref.data is None

    # Zero quantity, empty items, boolean IDs, extra fields
    assert (
        registry.invoke(
            "calculate_refund_proposal",
            {
                "customer_id": c1.id,
                "order_id": o1.id,
                "selected_items": [{"order_item_id": o1_item1.id, "quantity": 0}],
            },
            context=ctx,
        ).status
        == ToolStatus.INVALID_INPUT
    )
    assert (
        registry.invoke(
            "calculate_refund_proposal",
            {"customer_id": c1.id, "order_id": o1.id, "selected_items": []},
            context=ctx,
        ).status
        == ToolStatus.INVALID_INPUT
    )
    assert (
        registry.invoke(
            "get_payment_summary",
            {"customer_id": True, "order_id": o1.id},
            context=ctx,
        ).status
        == ToolStatus.INVALID_INPUT
    )
    assert (
        registry.invoke(
            "get_payment_summary",
            {"customer_id": c1.id, "order_id": o1.id, "extra": 1},
            context=ctx,
        ).status
        == ToolStatus.INVALID_INPUT
    )


def test_ownership_missing_records_and_trusted_context_enforcement(
    db_session: Session,
) -> None:
    c1, c2, o1, o1_item1, _i2, _o2, _o2_i, _o3, c2_o1 = _create_payment_fixtures(
        db_session
    )
    registry = create_payment_refund_tool_registry(
        create_repository_bundle(db_session)
    )

    # Nonexistent customer / order
    assert (
        registry.invoke(
            "get_payment_summary",
            {"customer_id": 9999999, "order_id": o1.id},
            context=_ctx(9999999),
        ).status
        == ToolStatus.NOT_FOUND
    )
    assert (
        registry.invoke(
            "get_payment_summary",
            {"customer_id": c1.id, "order_id": 9999999},
            context=_ctx(c1.id),
        ).status
        == ToolStatus.NOT_FOUND
    )

    # Cross-customer access hides order existence
    assert (
        registry.invoke(
            "get_payment_summary",
            {"customer_id": c1.id, "order_id": c2_o1.id},
            context=_ctx(c1.id),
        ).status
        == ToolStatus.NOT_FOUND
    )

    # Missing, forged, or mismatched context -> ACCESS_DENIED
    assert (
        registry.invoke(
            "get_payment_summary", {"customer_id": c1.id, "order_id": o1.id}
        ).status
        == ToolStatus.ACCESS_DENIED
    )
    assert (
        registry.invoke(
            "calculate_refund_proposal",
            {
                "customer_id": c1.id,
                "order_id": o1.id,
                "selected_items": [{"order_item_id": o1_item1.id, "quantity": 1}],
            },
        ).status
        == ToolStatus.ACCESS_DENIED
    )
    assert (
        registry.invoke(
            "get_payment_summary",
            {"customer_id": c1.id, "order_id": o1.id},
            context=TrustedCustomerContext(
                customer_id=c1.id, auth_source="forged", _is_authenticated=True
            ),
        ).status
        == ToolStatus.ACCESS_DENIED
    )
    assert (
        registry.invoke(
            "get_payment_summary",
            {"customer_id": c2.id, "order_id": c2_o1.id},
            context=_ctx(c1.id),
        ).status
        == ToolStatus.ACCESS_DENIED
    )


def test_safe_internal_error_handling() -> None:
    mock_pay = MagicMock(spec=PaymentService)
    mock_pay.get_payment_verification.side_effect = DatabaseOperationError(
        "postgresql://admin:secret@db/resolveai"
    )
    mock_ref = MagicMock(spec=RefundCalculationService)
    registry = ToolRegistry()
    register_payment_refund_tools(registry, PaymentRefundToolset(mock_pay, mock_ref))

    res = registry.invoke(
        "get_payment_summary",
        {"customer_id": 1, "order_id": 1},
        context=_ctx(1),
    )
    assert res.status == ToolStatus.INTERNAL_ERROR
    assert res.error is not None
    assert res.error.code == "internal_error"
    assert "secret" not in res.error.message
    assert "postgresql://" not in res.error.message

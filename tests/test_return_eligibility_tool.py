from __future__ import annotations

from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest
from sqlalchemy import event
from sqlalchemy.orm import Session

from app.db.models import (
    Customer,
    InspectionStatus,
    Order,
    OrderStatus,
    Return,
    ReturnStatus,
)
from app.db.session import SessionLocal, engine
from app.schemas import ReturnEligibilityReasonCode
from app.services import (
    DatabaseOperationError,
    ReturnEligibilityService,
    create_repository_bundle,
)
from app.tools import (
    ReturnEligibilityOutput,
    ReturnEligibilityToolset,
    ToolRegistry,
    ToolStatus,
    TrustedCustomerContext,
    create_return_eligibility_tool_registry,
    create_trusted_customer_context,
    get_return_eligibility_tool_registry,
    register_return_eligibility_tools,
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


def _create_order(
    session: Session,
    customer: Customer,
    *,
    status: OrderStatus = OrderStatus.DELIVERED,
    delivered_at: datetime | None = None,
    return_status: ReturnStatus | None = None,
) -> Order:
    order = Order(
        customer=customer,
        status=status,
        currency="INR",
        total_amount_minor=150000,
        delivered_at=delivered_at,
    )
    session.add(order)
    session.flush()
    if return_status is not None:
        ret = Return(
            order=order,
            status=return_status,
            inspection_status=InspectionStatus.PENDING,
        )
        session.add(ret)
        session.flush()
    return order


def test_registry_metadata_and_eligible_order(db_session: Session) -> None:
    c1 = Customer(name="Elig User", email="elig.user@example.com")
    db_session.add(c1)
    db_session.flush()

    now = datetime.now(UTC)
    o_ok = _create_order(db_session, c1, delivered_at=now - timedelta(days=5))

    registry = create_return_eligibility_tool_registry(
        create_repository_bundle(db_session)
    )
    assert registry.require_trusted_context is True
    assert (
        get_return_eligibility_tool_registry(
            create_repository_bundle(db_session)
        ).require_trusted_context
        is True
    )

    meta = registry.list_tools()
    assert [m.name for m in meta] == ["check_return_eligibility"]
    assert meta[0].read_only is True
    assert meta[0].requires_customer_context is True

    executed_statements: list[str] = []

    def record_sql(conn, cursor, statement, parameters, context, executemany):
        executed_statements.append(statement.strip().upper())

    event.listen(engine, "before_cursor_execute", record_sql)
    try:
        result = registry.invoke(
            "check_return_eligibility",
            {"customer_id": c1.id, "order_id": o_ok.id},
            context=_ctx(c1.id),
        )
    finally:
        event.remove(engine, "before_cursor_execute", record_sql)

    assert result.status == ToolStatus.SUCCESS
    assert result.error is None
    assert isinstance(result.data, ReturnEligibilityOutput)
    assert result.data.customer_id == c1.id
    assert result.data.order_id == o_ok.id
    assert result.data.eligible is True
    assert result.data.reason_code == ReturnEligibilityReasonCode.ELIGIBLE
    assert result.data.return_window_days == 30
    assert result.data.days_since_delivery == 5
    assert result.data.existing_return_status is None

    assert executed_statements
    assert all(
        not stmt.startswith(("INSERT", "UPDATE", "DELETE"))
        for stmt in executed_statements
    )
    assert not db_session.dirty
    assert not db_session.new
    assert not db_session.deleted


def test_return_window_boundaries_day_30_and_day_31(db_session: Session) -> None:
    c1 = Customer(name="Window User", email="window.user@example.com")
    db_session.add(c1)
    db_session.flush()

    now = datetime.now(UTC)
    o_day_30 = _create_order(db_session, c1, delivered_at=now - timedelta(days=30))
    o_day_31 = _create_order(db_session, c1, delivered_at=now - timedelta(days=31))

    registry = create_return_eligibility_tool_registry(
        create_repository_bundle(db_session)
    )
    ctx = _ctx(c1.id)

    res_30 = registry.invoke(
        "check_return_eligibility",
        {"customer_id": c1.id, "order_id": o_day_30.id},
        context=ctx,
    )
    assert res_30.status == ToolStatus.SUCCESS
    assert res_30.data is not None
    assert res_30.data.eligible is True
    assert res_30.data.reason_code == ReturnEligibilityReasonCode.ELIGIBLE
    assert res_30.data.days_since_delivery == 30

    # Day 31 is ineligible, which is still ToolStatus.SUCCESS
    res_31 = registry.invoke(
        "check_return_eligibility",
        {"customer_id": c1.id, "order_id": o_day_31.id},
        context=ctx,
    )
    assert res_31.status == ToolStatus.SUCCESS
    assert res_31.data is not None
    assert res_31.data.eligible is False
    assert res_31.data.reason_code == ReturnEligibilityReasonCode.RETURN_WINDOW_EXPIRED
    assert res_31.data.days_since_delivery == 31


def test_delivery_timestamp_and_status_edge_cases(db_session: Session) -> None:
    c1 = Customer(name="Timestamp User", email="ts.user@example.com")
    db_session.add(c1)
    db_session.flush()

    now = datetime.now(UTC)
    o_shipped = _create_order(
        db_session, c1, status=OrderStatus.SHIPPED, delivered_at=None
    )
    o_missing_ts = _create_order(
        db_session, c1, status=OrderStatus.DELIVERED, delivered_at=None
    )
    o_future_ts = _create_order(
        db_session,
        c1,
        status=OrderStatus.DELIVERED,
        delivered_at=now + timedelta(days=2),
    )

    registry = create_return_eligibility_tool_registry(
        create_repository_bundle(db_session)
    )
    ctx = _ctx(c1.id)

    r_shipped = registry.invoke(
        "check_return_eligibility",
        {"customer_id": c1.id, "order_id": o_shipped.id},
        context=ctx,
    )
    assert r_shipped.status == ToolStatus.SUCCESS
    assert r_shipped.data is not None
    assert r_shipped.data.eligible is False
    assert r_shipped.data.reason_code == ReturnEligibilityReasonCode.ORDER_NOT_DELIVERED

    r_missing = registry.invoke(
        "check_return_eligibility",
        {"customer_id": c1.id, "order_id": o_missing_ts.id},
        context=ctx,
    )
    assert r_missing.status == ToolStatus.SUCCESS
    assert r_missing.data is not None
    assert r_missing.data.eligible is False
    assert (
        r_missing.data.reason_code
        == ReturnEligibilityReasonCode.DELIVERY_TIMESTAMP_MISSING
    )

    r_future = registry.invoke(
        "check_return_eligibility",
        {"customer_id": c1.id, "order_id": o_future_ts.id},
        context=ctx,
    )
    assert r_future.status == ToolStatus.SUCCESS
    assert r_future.data is not None
    assert r_future.data.eligible is False
    assert (
        r_future.data.reason_code
        == ReturnEligibilityReasonCode.INVALID_DELIVERY_TIMESTAMP
    )


def test_existing_return_statuses(db_session: Session) -> None:
    c1 = Customer(name="Return State User", email="ret.state@example.com")
    db_session.add(c1)
    db_session.flush()

    now = datetime.now(UTC)
    o_active = _create_order(
        db_session,
        c1,
        delivered_at=now - timedelta(days=3),
        return_status=ReturnStatus.APPROVED,
    )
    o_completed = _create_order(
        db_session,
        c1,
        delivered_at=now - timedelta(days=3),
        return_status=ReturnStatus.COMPLETED,
    )
    o_rejected = _create_order(
        db_session,
        c1,
        delivered_at=now - timedelta(days=3),
        return_status=ReturnStatus.REJECTED,
    )

    registry = create_return_eligibility_tool_registry(
        create_repository_bundle(db_session)
    )
    ctx = _ctx(c1.id)

    r_active = registry.invoke(
        "check_return_eligibility",
        {"customer_id": c1.id, "order_id": o_active.id},
        context=ctx,
    )
    assert r_active.status == ToolStatus.SUCCESS
    assert r_active.data is not None
    assert r_active.data.eligible is False
    assert (
        r_active.data.reason_code
        == ReturnEligibilityReasonCode.EXISTING_ACTIVE_RETURN
    )
    assert r_active.data.existing_return_status == ReturnStatus.APPROVED

    r_completed = registry.invoke(
        "check_return_eligibility",
        {"customer_id": c1.id, "order_id": o_completed.id},
        context=ctx,
    )
    assert r_completed.status == ToolStatus.SUCCESS
    assert r_completed.data is not None
    assert r_completed.data.eligible is False
    assert (
        r_completed.data.reason_code
        == ReturnEligibilityReasonCode.RETURN_ALREADY_COMPLETED
    )
    assert r_completed.data.existing_return_status == ReturnStatus.COMPLETED

    r_rejected = registry.invoke(
        "check_return_eligibility",
        {"customer_id": c1.id, "order_id": o_rejected.id},
        context=ctx,
    )
    assert r_rejected.status == ToolStatus.SUCCESS
    assert r_rejected.data is not None
    assert r_rejected.data.eligible is True
    assert r_rejected.data.reason_code == ReturnEligibilityReasonCode.ELIGIBLE
    assert r_rejected.data.existing_return_status == ReturnStatus.REJECTED


def test_missing_records_cross_customer_and_trusted_context(
    db_session: Session,
) -> None:
    c1 = Customer(name="Owner One", email="owner.one@example.com")
    c2 = Customer(name="Owner Two", email="owner.two@example.com")
    db_session.add_all([c1, c2])
    db_session.flush()

    now = datetime.now(UTC)
    c2_order = _create_order(db_session, c2, delivered_at=now - timedelta(days=2))

    registry = create_return_eligibility_tool_registry(
        create_repository_bundle(db_session)
    )

    # Nonexistent customer / order
    assert (
        registry.invoke(
            "check_return_eligibility",
            {"customer_id": 9999999, "order_id": c2_order.id},
            context=_ctx(9999999),
        ).status
        == ToolStatus.NOT_FOUND
    )
    assert (
        registry.invoke(
            "check_return_eligibility",
            {"customer_id": c1.id, "order_id": 9999999},
            context=_ctx(c1.id),
        ).status
        == ToolStatus.NOT_FOUND
    )

    # Cross-customer order lookup hides order existence
    cross = registry.invoke(
        "check_return_eligibility",
        {"customer_id": c1.id, "order_id": c2_order.id},
        context=_ctx(c1.id),
    )
    assert cross.status == ToolStatus.NOT_FOUND

    # Missing context
    assert (
        registry.invoke(
            "check_return_eligibility",
            {"customer_id": c2.id, "order_id": c2_order.id},
        ).status
        == ToolStatus.ACCESS_DENIED
    )

    # Unauthenticated / forged context
    assert (
        registry.invoke(
            "check_return_eligibility",
            {"customer_id": c2.id, "order_id": c2_order.id},
            context=TrustedCustomerContext(
                customer_id=c2.id, auth_source="forged", _is_authenticated=True
            ),
        ).status
        == ToolStatus.ACCESS_DENIED
    )

    # Mismatched customer identity
    assert (
        registry.invoke(
            "check_return_eligibility",
            {"customer_id": c2.id, "order_id": c2_order.id},
            context=_ctx(c1.id),
        ).status
        == ToolStatus.ACCESS_DENIED
    )


def test_invalid_inputs_and_safe_internal_errors(db_session: Session) -> None:
    registry = create_return_eligibility_tool_registry(
        create_repository_bundle(db_session)
    )
    ctx = _ctx(1)

    assert (
        registry.invoke(
            "check_return_eligibility",
            {"customer_id": 0, "order_id": 1},
            context=ctx,
        ).status
        == ToolStatus.INVALID_INPUT
    )
    assert (
        registry.invoke(
            "check_return_eligibility",
            {"customer_id": True, "order_id": 1},
            context=ctx,
        ).status
        == ToolStatus.INVALID_INPUT
    )
    assert (
        registry.invoke(
            "check_return_eligibility",
            {"customer_id": 1, "order_id": -5},
            context=ctx,
        ).status
        == ToolStatus.INVALID_INPUT
    )
    assert (
        registry.invoke(
            "check_return_eligibility",
            {"customer_id": 1, "order_id": 1, "evaluated_at": "2026-01-01"},
            context=ctx,
        ).status
        == ToolStatus.INVALID_INPUT
    )

    # Safe internal error handling
    mock_service = MagicMock(spec=ReturnEligibilityService)
    mock_service.evaluate_return_eligibility.side_effect = DatabaseOperationError(
        "postgresql://admin:secret@db/resolveai"
    )
    mock_registry = ToolRegistry()
    register_return_eligibility_tools(
        mock_registry, ReturnEligibilityToolset(mock_service)
    )
    err_res = mock_registry.invoke(
        "check_return_eligibility",
        {"customer_id": 1, "order_id": 10},
        context=ctx,
    )
    assert err_res.status == ToolStatus.INTERNAL_ERROR
    assert err_res.error is not None
    assert err_res.error.code == "internal_error"
    assert "secret" not in err_res.error.message
    assert "postgresql://" not in err_res.error.message

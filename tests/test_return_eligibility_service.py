from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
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
    ResourceNotFoundError,
    ReturnEligibilityService,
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
    customer = Customer(name=f"Ret User {suffix}", email=f"ret.{suffix}@example.com")
    session.add(customer)
    session.flush()
    return customer


def _make_order(
    session: Session,
    customer: Customer,
    *,
    status: OrderStatus,
    delivered_at: datetime | None,
) -> Order:
    order = Order(
        customer_id=customer.id,
        status=status,
        currency="INR",
        total_amount_minor=100000,
        delivered_at=delivered_at,
    )
    session.add(order)
    session.flush()
    return order


def test_delivered_order_within_window_and_read_only(db_session: Session) -> None:
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    customer = _make_customer(db_session, "within")
    order = _make_order(
        db_session,
        customer,
        status=OrderStatus.DELIVERED,
        delivered_at=now - timedelta(days=10),
    )

    service = ReturnEligibilityService(create_repository_bundle(db_session))
    result = service.evaluate_return_eligibility(
        customer.id, order.id, evaluated_at=now
    )

    assert result.eligible is True
    assert result.reason_code == ReturnEligibilityReasonCode.ELIGIBLE
    assert result.days_since_delivery == 10
    assert result.return_window_days == 30
    assert result.existing_return_status is None
    assert not db_session.dirty
    assert not db_session.new
    assert not db_session.deleted


def test_return_window_boundary_day_30_vs_day_31(db_session: Session) -> None:
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    customer = _make_customer(db_session, "boundary")
    order_day_30 = _make_order(
        db_session,
        customer,
        status=OrderStatus.DELIVERED,
        delivered_at=now - timedelta(days=30),
    )
    order_day_31 = _make_order(
        db_session,
        customer,
        status=OrderStatus.DELIVERED,
        delivered_at=now - timedelta(days=31),
    )

    service = ReturnEligibilityService(create_repository_bundle(db_session))

    res_30 = service.evaluate_return_eligibility(
        customer.id, order_day_30.id, evaluated_at=now
    )
    assert res_30.eligible is True
    assert res_30.reason_code == ReturnEligibilityReasonCode.ELIGIBLE
    assert res_30.days_since_delivery == 30

    res_31 = service.evaluate_return_eligibility(
        customer.id, order_day_31.id, evaluated_at=now
    )
    assert res_31.eligible is False
    assert res_31.reason_code == ReturnEligibilityReasonCode.RETURN_WINDOW_EXPIRED
    assert res_31.days_since_delivery == 31


def test_order_not_delivered_and_missing_delivery_timestamp(
    db_session: Session,
) -> None:
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    customer = _make_customer(db_session, "notdeliv")
    shipped_order = _make_order(
        db_session,
        customer,
        status=OrderStatus.SHIPPED,
        delivered_at=None,
    )
    missing_ts_order = _make_order(
        db_session,
        customer,
        status=OrderStatus.DELIVERED,
        delivered_at=None,
    )

    service = ReturnEligibilityService(create_repository_bundle(db_session))

    res_shipped = service.evaluate_return_eligibility(
        customer.id, shipped_order.id, evaluated_at=now
    )
    assert res_shipped.eligible is False
    assert res_shipped.reason_code == ReturnEligibilityReasonCode.ORDER_NOT_DELIVERED

    res_missing = service.evaluate_return_eligibility(
        customer.id, missing_ts_order.id, evaluated_at=now
    )
    assert res_missing.eligible is False
    assert (
        res_missing.reason_code == ReturnEligibilityReasonCode.DELIVERY_TIMESTAMP_MISSING
    )


def test_existing_active_completed_and_rejected_returns(db_session: Session) -> None:
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    customer = _make_customer(db_session, "retstates")
    o_active = _make_order(
        db_session,
        customer,
        status=OrderStatus.DELIVERED,
        delivered_at=now - timedelta(days=5),
    )
    o_completed = _make_order(
        db_session,
        customer,
        status=OrderStatus.DELIVERED,
        delivered_at=now - timedelta(days=5),
    )
    o_rejected = _make_order(
        db_session,
        customer,
        status=OrderStatus.DELIVERED,
        delivered_at=now - timedelta(days=5),
    )

    db_session.add_all(
        [
            Return(
                order_id=o_active.id,
                status=ReturnStatus.IN_TRANSIT,
                inspection_status=InspectionStatus.PENDING,
            ),
            Return(
                order_id=o_completed.id,
                status=ReturnStatus.COMPLETED,
                inspection_status=InspectionStatus.PASSED,
            ),
            Return(
                order_id=o_rejected.id,
                status=ReturnStatus.REJECTED,
                inspection_status=InspectionStatus.FAILED,
            ),
        ]
    )
    db_session.flush()

    service = ReturnEligibilityService(create_repository_bundle(db_session))

    res_active = service.evaluate_return_eligibility(
        customer.id, o_active.id, evaluated_at=now
    )
    assert res_active.eligible is False
    assert res_active.reason_code == ReturnEligibilityReasonCode.EXISTING_ACTIVE_RETURN
    assert res_active.existing_return_status == ReturnStatus.IN_TRANSIT

    res_completed = service.evaluate_return_eligibility(
        customer.id, o_completed.id, evaluated_at=now
    )
    assert res_completed.eligible is False
    assert (
        res_completed.reason_code
        == ReturnEligibilityReasonCode.RETURN_ALREADY_COMPLETED
    )
    assert res_completed.existing_return_status == ReturnStatus.COMPLETED

    res_rejected = service.evaluate_return_eligibility(
        customer.id, o_rejected.id, evaluated_at=now
    )
    assert res_rejected.eligible is True
    assert res_rejected.reason_code == ReturnEligibilityReasonCode.ELIGIBLE
    assert res_rejected.existing_return_status == ReturnStatus.REJECTED


def test_future_delivery_ownership_missing_and_configurable_window(
    db_session: Session,
) -> None:
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    c1 = _make_customer(db_session, "edge1")
    c2 = _make_customer(db_session, "edge2")

    o_future = _make_order(
        db_session,
        c1,
        status=OrderStatus.DELIVERED,
        delivered_at=now + timedelta(days=2),
    )
    o_10d = _make_order(
        db_session,
        c1,
        status=OrderStatus.DELIVERED,
        delivered_at=now - timedelta(days=10),
    )

    service = ReturnEligibilityService(create_repository_bundle(db_session))

    # Future delivery timestamp
    res_future = service.evaluate_return_eligibility(
        c1.id, o_future.id, evaluated_at=now
    )
    assert res_future.eligible is False
    assert (
        res_future.reason_code == ReturnEligibilityReasonCode.INVALID_DELIVERY_TIMESTAMP
    )
    assert res_future.days_since_delivery is None

    # Customer ownership isolation & missing records
    with pytest.raises(ResourceNotFoundError):
        service.evaluate_return_eligibility(c2.id, o_10d.id, evaluated_at=now)
    with pytest.raises(ResourceNotFoundError):
        service.evaluate_return_eligibility(9999999, o_10d.id, evaluated_at=now)
    with pytest.raises(ResourceNotFoundError):
        service.evaluate_return_eligibility(c1.id, 9999999, evaluated_at=now)

    # Configurable return window (e.g., 7 days -> 10-day-old order is expired)
    strict_service = ReturnEligibilityService(
        create_repository_bundle(db_session), return_window_days=7
    )
    res_strict = strict_service.evaluate_return_eligibility(
        c1.id, o_10d.id, evaluated_at=now
    )
    assert res_strict.eligible is False
    assert res_strict.reason_code == ReturnEligibilityReasonCode.RETURN_WINDOW_EXPIRED
    assert res_strict.return_window_days == 7

    with pytest.raises(ValidationError):
        ReturnEligibilityService(
            create_repository_bundle(db_session), return_window_days=0
        )

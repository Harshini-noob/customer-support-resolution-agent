from __future__ import annotations

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import (
    Customer,
    Order,
    OrderItem,
    Payment,
    Return,
    ReturnStatus,
)
from scripts.seed_e2e_refund_order import (
    FIXTURE_AMOUNT_MINOR,
    FIXTURE_CURRENCY,
    FIXTURE_CUSTOMER_ID,
    FIXTURE_PROVIDER_REF,
    FIXTURE_SKU,
    FixtureConsistencyError,
    FixtureSafetyError,
    ensure_dev_refund_fixture,
    main,
)


def _ensure_customer_19_in_tx(session: Session) -> Customer:
    cust = session.get(Customer, FIXTURE_CUSTOMER_ID)
    if cust is None:
        cust = Customer(
            id=FIXTURE_CUSTOMER_ID,
            name="Test Customer 19",
            email="test.cust19@example.com",
        )
        session.add(cust)
        session.flush()
    return cust


def test_fixture_creation_idempotency_and_existing_records_untouched(
    isolated_db_session: Session,
) -> None:
    _ensure_customer_19_in_tx(isolated_db_session)

    # Snapshot existing orders/payments/returns for customer 19
    before_orders = {
        o.id: (o.status, o.total_amount_minor)
        for o in isolated_db_session.scalars(
            select(Order).where(Order.customer_id == FIXTURE_CUSTOMER_ID)
        ).all()
    }

    # Verify creation + idempotency in isolated test DB
    existing_pay = isolated_db_session.scalar(
        select(Payment).where(Payment.provider_reference == FIXTURE_PROVIDER_REF)
    )

    res1 = ensure_dev_refund_fixture(
        isolated_db_session,
        app_env="development",
        confirm_dev_fixture=True,
    )
    assert res1.created is (existing_pay is None)
    assert res1.customer_id == FIXTURE_CUSTOMER_ID
    assert res1.eligible is True
    assert res1.eligibility_reason_code == "eligible"
    assert res1.proposed_refund_minor == FIXTURE_AMOUNT_MINOR
    assert res1.currency == FIXTURE_CURRENCY
    assert res1.risk_level == "medium"
    assert res1.human_approval_required is True

    # Repeated execution must not duplicate records
    res2 = ensure_dev_refund_fixture(
        isolated_db_session,
        app_env="development",
        confirm_dev_fixture=True,
    )
    assert res2.created is False
    assert res2.order_id == res1.order_id
    assert res2.order_item_id == res1.order_item_id
    assert res2.payment_id == res1.payment_id

    item_count = isolated_db_session.scalar(
        select(func.count(OrderItem.id))
        .join(Order, OrderItem.order_id == Order.id)
        .where(
            Order.customer_id == FIXTURE_CUSTOMER_ID,
            OrderItem.product_id == FIXTURE_SKU,
        )
    )
    assert item_count == 1

    # Previously existing orders remain completely unchanged
    for oid, snapshot in before_orders.items():
        if oid == res1.order_id:
            continue
        order = isolated_db_session.get(Order, oid)
        assert order is not None
        assert (order.status, order.total_amount_minor) == snapshot


def test_inconsistent_existing_fixture_fails_safely(
    isolated_db_session: Session,
) -> None:
    _ensure_customer_19_in_tx(isolated_db_session)
    res = ensure_dev_refund_fixture(
        isolated_db_session,
        app_env="development",
        confirm_dev_fixture=True,
    )

    # Corrupt fixture inside savepoint (add an active return) -> must fail closed
    isolated_db_session.add(
        Return(
            order_id=res.order_id,
            status=ReturnStatus.REQUESTED,
        )
    )
    isolated_db_session.flush()

    with pytest.raises(FixtureConsistencyError):
        ensure_dev_refund_fixture(
            isolated_db_session,
            app_env="development",
            confirm_dev_fixture=True,
        )


def test_production_and_missing_confirmation_rejected(
    isolated_db_session: Session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ensure_customer_19_in_tx(isolated_db_session)

    with pytest.raises(FixtureSafetyError):
        ensure_dev_refund_fixture(
            isolated_db_session,
            app_env="development",
            confirm_dev_fixture=False,
        )

    for bad_env in ("production", "prod", "staging", "", None):
        with pytest.raises(FixtureSafetyError):
            ensure_dev_refund_fixture(
                isolated_db_session,
                app_env=bad_env,
                confirm_dev_fixture=True,
            )

    # CLI without --confirm-dev-fixture returns non-zero
    assert main([]) == 1

    # Rollback on failure in CLI main()
    rolled_back = False

    class _TrackingSession:
        def __init__(self) -> None:
            self._inner = isolated_db_session

        def rollback(self) -> None:
            nonlocal rolled_back
            rolled_back = True

        def commit(self) -> None:
            raise AssertionError("commit must not be called on failure")

        def close(self) -> None:
            pass

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

    monkeypatch.setattr("scripts.seed_e2e_refund_order.SessionLocal", _TrackingSession)
    from scripts import seed_e2e_refund_order

    monkeypatch.setattr(seed_e2e_refund_order.settings, "APP_ENV", "production")
    assert main(["--confirm-dev-fixture"]) == 1
    assert rolled_back is True

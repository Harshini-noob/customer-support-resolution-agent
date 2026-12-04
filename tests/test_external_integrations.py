from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError as PydanticValidationError

from app.integrations import (
    ExecutionOutcome,
    IdempotencyConflictError,
    IntegrationAuthorization,
    IntegrationTimeoutError,
    IntegrationValidationError,
    MockPaymentProvider,
    MockPaymentScenario,
    MockRefundStatus,
    MockShippingProvider,
    MockShippingScenario,
    OperationNotFoundError,
    OperationRejectedError,
    PaymentIntegrationGateway,
    PaymentProvider,
    PickupAddress,
    ProviderUnavailableError,
    RefundExecutionRequest,
    ReturnPickupRequest,
    ShipmentStatus,
    ShippingIntegrationGateway,
    ShippingProvider,
    create_integration_authorization,
)


def _fixed_clock() -> datetime:
    return datetime(2026, 12, 4, 10, 0, 0, tzinfo=UTC)


def _sample_address(city: str = "Bengaluru") -> PickupAddress:
    return PickupAddress(
        recipient_name="Asha Rao",
        street="100 MG Road",
        city=city,
        state="KA",
        postal_code="560001",
        country_code="IN",
    )


# ---------------------------------------------------------------------------
# Protocol Conformance & Gateway Authorization
# ---------------------------------------------------------------------------


def test_provider_protocol_conformance_and_gateway_authorization() -> None:
    pay = MockPaymentProvider(clock=_fixed_clock())
    ship = MockShippingProvider(clock=_fixed_clock())

    assert isinstance(pay, PaymentProvider)
    assert isinstance(ship, ShippingProvider)

    pay_gw = PaymentIntegrationGateway(pay)
    ship_gw = ShippingIntegrationGateway(ship)

    unauth = IntegrationAuthorization(
        authorized_by="system", authorization_reference="ref-1", _authorized=True
    )
    assert unauth.is_authorized is False

    req_pay = RefundExecutionRequest(
        payment_reference="pay_ok_1",
        amount_minor=5000,
        currency="INR",
        idempotency_key="idem-gw-1",
    )
    with pytest.raises(OperationRejectedError):
        pay_gw.execute_authorized_refund(unauth, req_pay)

    req_ship = ReturnPickupRequest(
        order_reference="ord_ok_1",
        customer_reference="cust_1",
        pickup_address=_sample_address(),
        idempotency_key="idem-ship-gw-1",
    )
    with pytest.raises(OperationRejectedError):
        ship_gw.create_authorized_return_pickup(unauth, req_ship)

    auth = create_integration_authorization(
        authorized_by="approval_workflow",
        authorization_reference="APR-1001",
        authorized=True,
    )
    pay_res = pay_gw.execute_authorized_refund(auth, req_pay)
    assert pay_res.outcome == ExecutionOutcome.SUCCESS
    assert pay_res.simulated is True

    ship_res = ship_gw.create_authorized_return_pickup(auth, req_ship)
    assert ship_res.outcome == ExecutionOutcome.SUCCESS
    assert ship_res.simulated is True


# ---------------------------------------------------------------------------
# Payment Provider Tests
# ---------------------------------------------------------------------------


def test_mock_payment_outcomes_and_status_lookup() -> None:
    provider = MockPaymentProvider(clock=_fixed_clock())

    # 1. Successful refund with integer minor units
    ok = provider.execute_refund(
        RefundExecutionRequest(
            payment_reference="pay_ok_100",
            amount_minor=249950,
            currency="inr",
            idempotency_key="idem-ok-1",
        )
    )
    assert ok.status == MockRefundStatus.SUCCEEDED
    assert ok.outcome == ExecutionOutcome.SUCCESS
    assert ok.amount_minor == 249950
    assert ok.currency == "INR"
    assert ok.simulated is True
    assert ok.idempotent_replay is False

    status = provider.get_refund_status(ok.provider_refund_reference)
    assert status.status == MockRefundStatus.SUCCEEDED
    assert status.amount_minor == 249950
    assert status.simulated is True

    # 2. Pending refund -> transitions to succeeded
    pending = provider.execute_refund(
        RefundExecutionRequest(
            payment_reference="pay_pending_200",
            amount_minor=10000,
            currency="INR",
            idempotency_key="idem-pend-1",
        )
    )
    assert pending.status == MockRefundStatus.PENDING
    assert pending.outcome == ExecutionOutcome.PENDING
    assert (
        provider.get_refund_status(pending.provider_refund_reference).status
        == MockRefundStatus.PENDING
    )
    updated = provider.update_mock_refund_status(
        pending.provider_refund_reference, MockRefundStatus.SUCCEEDED
    )
    assert updated.status == MockRefundStatus.SUCCEEDED
    assert updated.outcome == ExecutionOutcome.SUCCESS

    # 3. Declined refund
    declined = provider.execute_refund(
        RefundExecutionRequest(
            payment_reference="pay_declined_300",
            amount_minor=10000,
            currency="INR",
            idempotency_key="idem-dec-1",
        )
    )
    assert declined.status == MockRefundStatus.DECLINED
    assert declined.outcome == ExecutionOutcome.REJECTED

    # 4. Provider unavailable
    provider.configure_scenario("pay_custom_unavail", MockPaymentScenario.UNAVAILABLE)
    with pytest.raises(ProviderUnavailableError) as unavail_exc:
        provider.execute_refund(
            RefundExecutionRequest(
                payment_reference="pay_custom_unavail",
                amount_minor=10000,
                currency="INR",
                idempotency_key="idem-unavail-1",
            )
        )
    assert unavail_exc.value.outcome == ExecutionOutcome.UNKNOWN

    # 5. Timeout -> unknown outcome
    with pytest.raises(IntegrationTimeoutError) as timeout_exc:
        provider.execute_refund(
            RefundExecutionRequest(
                payment_reference="pay_timeout_400",
                amount_minor=10000,
                currency="INR",
                idempotency_key="idem-to-1",
            )
        )
    assert timeout_exc.value.outcome == ExecutionOutcome.UNKNOWN

    # 6. Unknown refund reference
    with pytest.raises(OperationNotFoundError):
        provider.get_refund_status("mock_ref_does_not_exist")


def test_mock_payment_idempotency_conflict_and_concurrency() -> None:
    provider = MockPaymentProvider(clock=_fixed_clock())
    req = RefundExecutionRequest(
        payment_reference="pay_conc_1",
        amount_minor=50000,
        currency="INR",
        idempotency_key="idem-pay-conc",
    )

    # Concurrent duplicate requests
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: provider.execute_refund(req), range(8)))

    refs = {r.provider_refund_reference for r in results}
    assert len(refs) == 1
    assert sum(1 for r in results if not r.idempotent_replay) == 1
    assert sum(1 for r in results if r.idempotent_replay) == 7

    # Same key with different payload -> IdempotencyConflictError
    with pytest.raises(IdempotencyConflictError):
        provider.execute_refund(
            RefundExecutionRequest(
                payment_reference="pay_conc_1",
                amount_minor=60000,
                currency="INR",
                idempotency_key="idem-pay-conc",
            )
        )


def test_mock_payment_validation_and_currency_precision() -> None:
    with pytest.raises(PydanticValidationError):
        RefundExecutionRequest(
            payment_reference="pay_1",
            amount_minor=0,
            currency="INR",
            idempotency_key="k1",
        )
    with pytest.raises(PydanticValidationError):
        RefundExecutionRequest(
            payment_reference="pay_1",
            amount_minor=True,  # type: ignore[arg-type]
            currency="INR",
            idempotency_key="k1",
        )
    with pytest.raises(PydanticValidationError):
        RefundExecutionRequest(
            payment_reference="pay_1",
            amount_minor=100,
            currency="INVALID",
            idempotency_key="k1",
        )

    provider = MockPaymentProvider()
    with pytest.raises(IntegrationValidationError):
        provider.get_refund_status("   ")


# ---------------------------------------------------------------------------
# Shipping Provider Tests
# ---------------------------------------------------------------------------


def test_mock_shipping_pickup_tracking_and_failures() -> None:
    provider = MockShippingProvider(clock=_fixed_clock())

    # 1. Successful pickup creation & full tracking lifecycle
    created = provider.create_return_pickup(
        ReturnPickupRequest(
            order_reference="ord_100",
            customer_reference="cust_100",
            pickup_address=_sample_address(),
            idempotency_key="idem-ship-1",
        )
    )
    assert created.pickup_status == ShipmentStatus.PICKUP_SCHEDULED
    assert created.outcome == ExecutionOutcome.SUCCESS
    assert created.simulated is True
    assert created.idempotent_replay is False

    for next_status, expected_outcome in [
        (ShipmentStatus.PICKUP_COMPLETED, ExecutionOutcome.SUCCESS),
        (ShipmentStatus.IN_TRANSIT, ExecutionOutcome.PENDING),
        (ShipmentStatus.DELIVERED, ExecutionOutcome.SUCCESS),
    ]:
        tracked = provider.update_mock_shipment_status(
            created.tracking_reference, next_status
        )
        assert tracked.status == next_status
        assert tracked.outcome == expected_outcome
        assert provider.track_shipment(created.tracking_reference).status == next_status

    # 2. Failed pickup
    failed = provider.create_return_pickup(
        ReturnPickupRequest(
            order_reference="ord_failed_200",
            customer_reference="cust_200",
            pickup_address=_sample_address(),
            idempotency_key="idem-ship-fail",
        )
    )
    assert failed.pickup_status == ShipmentStatus.FAILED_PICKUP
    assert failed.outcome == ExecutionOutcome.REJECTED

    # 3. Provider unavailable
    provider.configure_scenario("ord_unavail_300", MockShippingScenario.UNAVAILABLE)
    with pytest.raises(ProviderUnavailableError) as unavail_exc:
        provider.create_return_pickup(
            ReturnPickupRequest(
                order_reference="ord_unavail_300",
                customer_reference="cust_300",
                pickup_address=_sample_address(),
                idempotency_key="idem-ship-unavail",
            )
        )
    assert unavail_exc.value.outcome == ExecutionOutcome.UNKNOWN

    # 4. Timeout -> unknown outcome
    with pytest.raises(IntegrationTimeoutError) as timeout_exc:
        provider.create_return_pickup(
            ReturnPickupRequest(
                order_reference="ord_timeout_400",
                customer_reference="cust_400",
                pickup_address=_sample_address(),
                idempotency_key="idem-ship-to",
            )
        )
    assert timeout_exc.value.outcome == ExecutionOutcome.UNKNOWN

    # 5. Unknown tracking reference
    with pytest.raises(OperationNotFoundError):
        provider.track_shipment("mock_trk_missing")


def test_mock_shipping_idempotency_conflict_and_concurrency() -> None:
    provider = MockShippingProvider(clock=_fixed_clock())
    req = ReturnPickupRequest(
        order_reference="ord_conc_1",
        customer_reference="cust_conc_1",
        pickup_address=_sample_address(),
        idempotency_key="idem-ship-conc",
    )

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: provider.create_return_pickup(req), range(8)))

    tracking_refs = {r.tracking_reference for r in results}
    assert len(tracking_refs) == 1
    assert sum(1 for r in results if not r.idempotent_replay) == 1
    assert sum(1 for r in results if r.idempotent_replay) == 7

    # Same key with different address -> IdempotencyConflictError
    with pytest.raises(IdempotencyConflictError):
        provider.create_return_pickup(
            ReturnPickupRequest(
                order_reference="ord_conc_1",
                customer_reference="cust_conc_1",
                pickup_address=_sample_address(city="Mumbai"),
                idempotency_key="idem-ship-conc",
            )
        )

from __future__ import annotations

from app.integrations import (
    MockPaymentProvider,
    MockPaymentScenario,
    MockRefundStatus,
    MockShippingProvider,
    MockShippingScenario,
    PaymentIntegrationGateway,
    PickupAddress,
    RefundExecutionRequest,
    ReturnPickupRequest,
    ShipmentStatus,
    ShippingIntegrationGateway,
    create_integration_authorization,
)
from app.schemas.risk_approval import VerificationOutcomeStatus
from app.services import OutcomeVerificationService


def test_outcome_verification_payment_and_shipping_states() -> None:
    pay = MockPaymentProvider()
    ship = MockShippingProvider()
    pay_gw = PaymentIntegrationGateway(pay)
    ship_gw = ShippingIntegrationGateway(ship)
    verifier = OutcomeVerificationService(
        payment_gateway=pay_gw, shipping_gateway=ship_gw
    )
    auth = create_integration_authorization(
        authorized_by="test", authorization_reference="apr-1", authorized=True
    )

    # 1. Payment succeeded, pending, declined, unavailable
    ok_res = pay_gw.execute_authorized_refund(
        auth,
        RefundExecutionRequest(
            payment_reference="pay_ok_1",
            amount_minor=10000,
            currency="INR",
            idempotency_key="v-ok-1",
        ),
    )
    v_ok = verifier.verify_payment_refund(ok_res.provider_refund_reference)
    assert v_ok.status == VerificationOutcomeStatus.SUCCEEDED
    assert v_ok.confirmed is True

    pend_res = pay_gw.execute_authorized_refund(
        auth,
        RefundExecutionRequest(
            payment_reference="pay_pending_1",
            amount_minor=10000,
            currency="INR",
            idempotency_key="v-pend-1",
        ),
    )
    v_pend = verifier.verify_payment_refund(pend_res.provider_refund_reference)
    assert v_pend.status == VerificationOutcomeStatus.PENDING
    assert v_pend.confirmed is False

    # Reconcile after provider transitions pending -> succeeded
    pay.update_mock_refund_status(
        pend_res.provider_refund_reference, MockRefundStatus.SUCCEEDED
    )
    v_reconciled = verifier.verify_payment_refund(pend_res.provider_refund_reference)
    assert v_reconciled.status == VerificationOutcomeStatus.SUCCEEDED
    assert v_reconciled.confirmed is True

    # Provider unavailable -> UNKNOWN (never SUCCEEDED or definite FAILED)
    pay.set_available(False)
    v_unavail = verifier.verify_payment_refund(ok_res.provider_refund_reference)
    assert v_unavail.status == VerificationOutcomeStatus.UNKNOWN
    assert v_unavail.confirmed is False
    pay.set_available(True)

    # Unknown reference -> UNKNOWN
    assert (
        verifier.verify_payment_refund("mock_ref_unknown").status
        == VerificationOutcomeStatus.UNKNOWN
    )

    # 2. Shipping tracking verification
    ship_res = ship_gw.create_authorized_return_pickup(
        auth,
        ReturnPickupRequest(
            order_reference="ord_1",
            customer_reference="cust_1",
            pickup_address=PickupAddress(
                recipient_name="Asha",
                street="100 MG Rd",
                city="Bengaluru",
                state="KA",
                postal_code="560001",
                country_code="IN",
            ),
            idempotency_key="v-ship-1",
        ),
    )
    assert (
        verifier.verify_shipment(ship_res.tracking_reference).status
        == VerificationOutcomeStatus.SUCCEEDED
    )
    ship.update_mock_shipment_status(
        ship_res.tracking_reference, ShipmentStatus.IN_TRANSIT
    )
    assert (
        verifier.verify_shipment(ship_res.tracking_reference).status
        == VerificationOutcomeStatus.PENDING
    )
    ship.update_mock_shipment_status(
        ship_res.tracking_reference, ShipmentStatus.FAILED_PICKUP
    )
    assert (
        verifier.verify_shipment(ship_res.tracking_reference).status
        == VerificationOutcomeStatus.FAILED
    )

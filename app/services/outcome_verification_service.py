from __future__ import annotations

from datetime import UTC, datetime

from app.integrations.exceptions import (
    ExecutionOutcome,
    IntegrationTimeoutError,
    OperationNotFoundError,
    ProviderUnavailableError,
)
from app.integrations.gateway import PaymentIntegrationGateway, ShippingIntegrationGateway
from app.integrations.schemas import ShipmentStatus
from app.observability import get_metrics, mark_span_error, start_span
from app.schemas.risk_approval import (
    OutcomeVerificationResult,
    VerificationOutcomeStatus,
)


class OutcomeVerificationService:
    """Verifies external payment and shipping outcomes without masking uncertainty."""

    def __init__(
        self,
        *,
        payment_gateway: PaymentIntegrationGateway | None = None,
        shipping_gateway: ShippingIntegrationGateway | None = None,
    ) -> None:
        self._payment_gateway = payment_gateway
        self._shipping_gateway = shipping_gateway

    def verify_payment_refund(
        self, provider_refund_reference: str
    ) -> OutcomeVerificationResult:
        """Verify refund outcome via PaymentIntegrationGateway."""
        now = datetime.now(UTC)
        if self._payment_gateway is None:
            return OutcomeVerificationResult(
                status=VerificationOutcomeStatus.UNKNOWN,
                provider_reference=provider_refund_reference,
                confirmed=False,
                message="Payment gateway unavailable for verification.",
                verified_at=now,
            )

        with start_span("payment.verify") as ver_span:
            try:
                res = self._payment_gateway.get_refund_status(provider_refund_reference)
            except (ProviderUnavailableError, IntegrationTimeoutError):
                get_metrics().record_payment_verification(VerificationOutcomeStatus.UNKNOWN.value)
                ver_span.set_attribute(
                    "verification.status", VerificationOutcomeStatus.UNKNOWN.value
                )
                mark_span_error(
                    ver_span,
                    code="verification_unavailable",
                    message="Payment provider unavailable or timed out.",
                )
                return OutcomeVerificationResult(
                    status=VerificationOutcomeStatus.UNKNOWN,
                    provider_reference=provider_refund_reference,
                    confirmed=False,
                    message="Payment provider unavailable or timed out; outcome is unknown.",
                    verified_at=now,
                )
            except OperationNotFoundError:
                get_metrics().record_payment_verification(VerificationOutcomeStatus.UNKNOWN.value)
                ver_span.set_attribute(
                    "verification.status", VerificationOutcomeStatus.UNKNOWN.value
                )
                mark_span_error(
                    ver_span,
                    code="operation_not_found",
                    message="Refund reference not found at provider.",
                )
                return OutcomeVerificationResult(
                    status=VerificationOutcomeStatus.UNKNOWN,
                    provider_reference=provider_refund_reference,
                    confirmed=False,
                    message="Refund reference not found at provider; outcome requires reconciliation.",
                    verified_at=now,
                )

            if res.outcome == ExecutionOutcome.SUCCESS:
                status = VerificationOutcomeStatus.SUCCEEDED
                confirmed = True
            elif res.outcome == ExecutionOutcome.PENDING:
                status = VerificationOutcomeStatus.PENDING
                confirmed = False
            elif res.outcome == ExecutionOutcome.REJECTED:
                status = VerificationOutcomeStatus.FAILED
                confirmed = True
            else:
                status = VerificationOutcomeStatus.UNKNOWN
                confirmed = False

            ver_span.set_attribute("verification.status", status.value)
            ver_span.set_attribute("verification.confirmed", confirmed)
            get_metrics().record_payment_verification(status.value)
            if status in (
                VerificationOutcomeStatus.FAILED,
                VerificationOutcomeStatus.UNKNOWN,
            ):
                mark_span_error(
                    ver_span,
                    code=status.value,
                    message=f"Provider refund status is '{res.status.value}'.",
                )

            return OutcomeVerificationResult(
                status=status,
                provider_reference=res.provider_refund_reference,
                amount_minor=res.amount_minor,
                currency=res.currency,
                confirmed=confirmed,
                message=f"Provider refund status is '{res.status.value}'.",
                verified_at=now,
            )

    def verify_shipment(
        self, tracking_reference: str
    ) -> OutcomeVerificationResult:
        """Verify return pickup / shipment outcome via ShippingIntegrationGateway."""
        now = datetime.now(UTC)
        if self._shipping_gateway is None:
            return OutcomeVerificationResult(
                status=VerificationOutcomeStatus.UNKNOWN,
                provider_reference=tracking_reference,
                confirmed=False,
                message="Shipping gateway unavailable for verification.",
                verified_at=now,
            )

        try:
            res = self._shipping_gateway.track_shipment(tracking_reference)
        except (ProviderUnavailableError, IntegrationTimeoutError, OperationNotFoundError):
            return OutcomeVerificationResult(
                status=VerificationOutcomeStatus.UNKNOWN,
                provider_reference=tracking_reference,
                confirmed=False,
                message="Shipping provider unavailable or reference not found; outcome is unknown.",
                verified_at=now,
            )

        if res.status in (
            ShipmentStatus.PICKUP_SCHEDULED,
            ShipmentStatus.PICKUP_COMPLETED,
            ShipmentStatus.DELIVERED,
        ):
            status = VerificationOutcomeStatus.SUCCEEDED
            confirmed = True
        elif res.status == ShipmentStatus.IN_TRANSIT:
            status = VerificationOutcomeStatus.PENDING
            confirmed = False
        elif res.status == ShipmentStatus.FAILED_PICKUP:
            status = VerificationOutcomeStatus.FAILED
            confirmed = True
        else:
            status = VerificationOutcomeStatus.UNKNOWN
            confirmed = False

        return OutcomeVerificationResult(
            status=status,
            provider_reference=res.tracking_reference,
            confirmed=confirmed,
            message=f"Shipment status is '{res.status.value}'.",
            verified_at=now,
        )

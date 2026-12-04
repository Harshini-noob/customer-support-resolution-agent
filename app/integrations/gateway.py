from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

from app.integrations.base import PaymentProvider, ShippingProvider
from app.integrations.exceptions import IntegrationValidationError, OperationRejectedError
from app.integrations.schemas import (
    PaymentRefundResult,
    RefundExecutionRequest,
    RefundStatusResult,
    ReturnPickupRequest,
    ReturnPickupResult,
    ShipmentTrackingResult,
)

_GATEWAY_AUTH_TOKEN: Final[object] = object()


@dataclass(frozen=True, slots=True)
class IntegrationAuthorization:
    """Server-side authorization required for mutating integration operations."""

    authorized_by: str
    authorization_reference: str
    _authorized: bool = field(default=False, repr=False)
    _token: object = field(default=None, repr=False, compare=False)

    @property
    def is_authorized(self) -> bool:
        return (
            self._authorized is True
            and self._token is _GATEWAY_AUTH_TOKEN
            and bool(self.authorized_by.strip())
            and bool(self.authorization_reference.strip())
        )


def create_integration_authorization(
    *,
    authorized_by: str,
    authorization_reference: str,
    authorized: bool,
) -> IntegrationAuthorization:
    """Trusted server-side factory for IntegrationAuthorization."""
    if not isinstance(authorized_by, str) or not authorized_by.strip():
        raise IntegrationValidationError("authorized_by must be a non-empty string.")
    if (
        not isinstance(authorization_reference, str)
        or not authorization_reference.strip()
    ):
        raise IntegrationValidationError(
            "authorization_reference must be a non-empty string."
        )
    if not isinstance(authorized, bool):
        raise IntegrationValidationError("authorized must be a boolean.")
    return IntegrationAuthorization(
        authorized_by=authorized_by.strip(),
        authorization_reference=authorization_reference.strip(),
        _authorized=authorized,
        _token=_GATEWAY_AUTH_TOKEN if authorized else None,
    )


class PaymentIntegrationGateway:
    """Application-level boundary for payment provider operations (not LLM-exposed)."""

    def __init__(self, provider: PaymentProvider) -> None:
        self._provider = provider

    def execute_authorized_refund(
        self,
        authorization: IntegrationAuthorization,
        request: RefundExecutionRequest,
    ) -> PaymentRefundResult:
        """Execute a refund only with explicit server-side application authorization."""
        if (
            not isinstance(authorization, IntegrationAuthorization)
            or not authorization.is_authorized
        ):
            raise OperationRejectedError(
                "Refund execution requires valid application authorization."
            )
        return self._provider.execute_refund(request)

    def get_refund_status(self, provider_refund_reference: str) -> RefundStatusResult:
        """Verify refund status by provider refund reference."""
        return self._provider.get_refund_status(provider_refund_reference)


class ShippingIntegrationGateway:
    """Application-level boundary for shipping provider operations (not LLM-exposed)."""

    def __init__(self, provider: ShippingProvider) -> None:
        self._provider = provider

    def create_authorized_return_pickup(
        self,
        authorization: IntegrationAuthorization,
        request: ReturnPickupRequest,
    ) -> ReturnPickupResult:
        """Create a return pickup only with explicit application authorization."""
        if (
            not isinstance(authorization, IntegrationAuthorization)
            or not authorization.is_authorized
        ):
            raise OperationRejectedError(
                "Return pickup creation requires valid application authorization."
            )
        return self._provider.create_return_pickup(request)

    def track_shipment(self, tracking_reference: str) -> ShipmentTrackingResult:
        """Track a return shipment by tracking reference."""
        return self._provider.track_shipment(tracking_reference)

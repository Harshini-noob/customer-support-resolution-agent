from __future__ import annotations

import hashlib
import threading
from datetime import UTC, datetime, timedelta
from enum import StrEnum

from app.integrations.base import (
    InMemoryIdempotencyStore,
    compute_request_fingerprint,
)
from app.integrations.exceptions import (
    ExecutionOutcome,
    IntegrationTimeoutError,
    IntegrationValidationError,
    OperationNotFoundError,
    ProviderUnavailableError,
)
from app.integrations.schemas import (
    ReturnPickupRequest,
    ReturnPickupResult,
    ShipmentStatus,
    ShipmentTrackingResult,
)


class MockShippingScenario(StrEnum):
    """Deterministic simulation scenarios for MockShippingProvider."""

    PICKUP_SCHEDULED = "pickup_scheduled"
    FAILED_PICKUP = "failed_pickup"
    UNAVAILABLE = "unavailable"
    TIMEOUT = "timeout"


def _status_to_outcome(status: ShipmentStatus) -> ExecutionOutcome:
    return {
        ShipmentStatus.PICKUP_SCHEDULED: ExecutionOutcome.SUCCESS,
        ShipmentStatus.PICKUP_COMPLETED: ExecutionOutcome.SUCCESS,
        ShipmentStatus.IN_TRANSIT: ExecutionOutcome.PENDING,
        ShipmentStatus.DELIVERED: ExecutionOutcome.SUCCESS,
        ShipmentStatus.FAILED_PICKUP: ExecutionOutcome.REJECTED,
        ShipmentStatus.SHIPMENT_UNAVAILABLE: ExecutionOutcome.UNKNOWN,
    }[status]


class MockShippingProvider:
    """Simulated, deterministic, thread-safe shipping provider (NO real shipments)."""

    def __init__(
        self,
        *,
        idempotency_store: InMemoryIdempotencyStore | None = None,
        clock: datetime | None = None,
    ) -> None:
        self._idempotency = idempotency_store or InMemoryIdempotencyStore()
        self._lock = threading.RLock()
        self._available = True
        self._scenario_overrides: dict[str, MockShippingScenario] = {}
        self._shipments: dict[str, ShipmentTrackingResult] = {}
        self._fixed_clock = clock

    def _now(self) -> datetime:
        return self._fixed_clock or datetime.now(UTC)

    def set_available(self, available: bool) -> None:
        """Toggle simulated shipping provider availability."""
        with self._lock:
            self._available = available

    def configure_scenario(
        self, order_reference: str, scenario: MockShippingScenario
    ) -> None:
        """Configure a deterministic outcome for a given order_reference."""
        with self._lock:
            self._scenario_overrides[order_reference] = scenario

    def update_mock_shipment_status(
        self, tracking_reference: str, status: ShipmentStatus
    ) -> ShipmentTrackingResult:
        """Advance a stored mock shipment status for testing tracking states."""
        with self._lock:
            existing = self._shipments.get(tracking_reference)
            if existing is None:
                raise OperationNotFoundError(
                    f"Mock shipment '{tracking_reference}' was not found."
                )
            updated = ShipmentTrackingResult(
                tracking_reference=existing.tracking_reference,
                pickup_reference=existing.pickup_reference,
                status=status,
                outcome=_status_to_outcome(status),
                last_updated_at=self._now(),
                metadata={**existing.metadata, "simulated": True},
            )
            self._shipments[tracking_reference] = updated
            return updated

    def _resolve_scenario(self, order_reference: str) -> MockShippingScenario:
        if not self._available:
            return MockShippingScenario.UNAVAILABLE
        if order_reference in self._scenario_overrides:
            return self._scenario_overrides[order_reference]
        if order_reference.startswith("ord_unavailable_"):
            return MockShippingScenario.UNAVAILABLE
        if order_reference.startswith("ord_timeout_"):
            return MockShippingScenario.TIMEOUT
        if order_reference.startswith("ord_failed_"):
            return MockShippingScenario.FAILED_PICKUP
        return MockShippingScenario.PICKUP_SCHEDULED

    @staticmethod
    def _deterministic_refs(
        order_reference: str, idempotency_key: str
    ) -> tuple[str, str]:
        digest = hashlib.sha256(
            f"{order_reference}:{idempotency_key}".encode("utf-8")
        ).hexdigest()[:12]
        return f"mock_pkp_{digest}", f"mock_trk_{digest}"

    def create_return_pickup(self, request: ReturnPickupRequest) -> ReturnPickupResult:
        """Simulate return pickup creation with strict idempotency."""
        if not isinstance(request, ReturnPickupRequest):
            raise IntegrationValidationError("Invalid return pickup request.")

        fingerprint = compute_request_fingerprint(
            {
                "order_reference": request.order_reference,
                "customer_reference": request.customer_reference,
                "pickup_address": request.pickup_address.model_dump(mode="json"),
            }
        )

        def _action() -> ReturnPickupResult:
            with self._lock:
                scenario = self._resolve_scenario(request.order_reference)
                if scenario == MockShippingScenario.UNAVAILABLE:
                    raise ProviderUnavailableError(
                        "Mock shipping provider is temporarily unavailable."
                    )
                if scenario == MockShippingScenario.TIMEOUT:
                    raise IntegrationTimeoutError(
                        "Mock shipping provider request timed out; outcome is unknown."
                    )

                pickup_ref, tracking_ref = self._deterministic_refs(
                    request.order_reference, request.idempotency_key
                )
                now = self._now()

                if scenario == MockShippingScenario.FAILED_PICKUP:
                    status = ShipmentStatus.FAILED_PICKUP
                else:
                    status = ShipmentStatus.PICKUP_SCHEDULED

                outcome = _status_to_outcome(status)
                metadata = {
                    "carrier": "MockCourier",
                    "simulated": True,
                    "city": request.pickup_address.city,
                }

                self._shipments[tracking_ref] = ShipmentTrackingResult(
                    tracking_reference=tracking_ref,
                    pickup_reference=pickup_ref,
                    status=status,
                    outcome=outcome,
                    last_updated_at=now,
                    metadata=metadata,
                )

                return ReturnPickupResult(
                    pickup_reference=pickup_ref,
                    tracking_reference=tracking_ref,
                    order_reference=request.order_reference,
                    customer_reference=request.customer_reference,
                    pickup_status=status,
                    outcome=outcome,
                    estimated_pickup_date=now + timedelta(days=1),
                    idempotency_key=request.idempotency_key,
                    idempotent_replay=False,
                    metadata=metadata,
                )

        return self._idempotency.execute_once(
            operation="shipping.create_return_pickup",
            idempotency_key=request.idempotency_key,
            fingerprint=fingerprint,
            action=_action,
            replay_transform=lambda stored: stored.model_copy(
                update={"idempotent_replay": True}
            ),
        )

    def track_shipment(self, tracking_reference: str) -> ShipmentTrackingResult:
        """Look up the simulated tracking status of a mock shipment."""
        if not isinstance(tracking_reference, str) or not tracking_reference.strip():
            raise IntegrationValidationError(
                "tracking_reference must be a non-empty string."
            )
        with self._lock:
            if not self._available:
                raise ProviderUnavailableError(
                    "Mock shipping provider is temporarily unavailable."
                )
            record = self._shipments.get(tracking_reference.strip())
            if record is None:
                raise OperationNotFoundError(
                    f"Mock shipment '{tracking_reference}' was not found."
                )
            return record

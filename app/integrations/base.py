from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from app.integrations.exceptions import IdempotencyConflictError
from app.integrations.schemas import (
    PaymentRefundResult,
    RefundExecutionRequest,
    RefundStatusResult,
    ReturnPickupRequest,
    ReturnPickupResult,
    ShipmentTrackingResult,
)

ResultT = TypeVar("ResultT", bound=BaseModel)


@runtime_checkable
class PaymentProvider(Protocol):
    """Protocol for external payment providers (mock or real)."""

    def execute_refund(self, request: RefundExecutionRequest) -> PaymentRefundResult:
        """Execute (or simulate) a refund for a payment reference."""
        ...

    def get_refund_status(self, provider_refund_reference: str) -> RefundStatusResult:
        """Look up the current status of a previously submitted refund."""
        ...


@runtime_checkable
class ShippingProvider(Protocol):
    """Protocol for external shipping providers (mock or real)."""

    def create_return_pickup(self, request: ReturnPickupRequest) -> ReturnPickupResult:
        """Schedule (or simulate) a return pickup for an order."""
        ...

    def track_shipment(self, tracking_reference: str) -> ShipmentTrackingResult:
        """Look up tracking status for a shipment."""
        ...


@dataclass(frozen=True)
class _IdempotencyRecord:
    fingerprint: str
    result: BaseModel


def compute_request_fingerprint(payload: BaseModel | dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 fingerprint for idempotency comparison."""
    data = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class InMemoryIdempotencyStore:
    """Thread-safe idempotency store scoped by (operation, idempotency_key)."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: dict[tuple[str, str], _IdempotencyRecord] = {}

    def execute_once(
        self,
        *,
        operation: str,
        idempotency_key: str,
        fingerprint: str,
        action: Callable[[], ResultT],
        replay_transform: Callable[[ResultT], ResultT] | None = None,
    ) -> ResultT:
        """Execute action once per (operation, idempotency_key) under lock.

        - Replaying the same key with the same fingerprint returns the stored result.
        - Reusing the same key with a different fingerprint raises IdempotencyConflictError.
        """
        scope_key = (operation, idempotency_key)
        with self._lock:
            existing = self._records.get(scope_key)
            if existing is not None:
                if existing.fingerprint != fingerprint:
                    raise IdempotencyConflictError(
                        f"Idempotency key '{idempotency_key}' was already used for "
                        f"'{operation}' with different request parameters."
                    )
                stored: ResultT = existing.result  # type: ignore[assignment]
                return replay_transform(stored) if replay_transform else stored

            result = action()
            self._records[scope_key] = _IdempotencyRecord(
                fingerprint=fingerprint, result=result
            )
            return result

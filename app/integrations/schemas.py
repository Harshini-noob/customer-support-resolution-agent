from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from app.integrations.exceptions import ExecutionOutcome


def _reject_bool_for_int(value: Any) -> Any:
    if isinstance(value, bool):
        raise ValueError("Boolean values are not valid integers.")
    return value


PositiveInt = Annotated[int, BeforeValidator(_reject_bool_for_int), Field(gt=0)]


def _normalize_currency(value: Any) -> Any:
    if isinstance(value, str):
        cleaned = value.strip().upper()
        if len(cleaned) != 3 or not cleaned.isalpha():
            raise ValueError("currency must be a 3-letter ISO code.")
        return cleaned
    return value


CurrencyCode = Annotated[str, BeforeValidator(_normalize_currency)]


def _validate_non_empty(value: Any) -> Any:
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Value must not be empty.")
        return cleaned
    return value


NonEmptyStr = Annotated[
    str, BeforeValidator(_validate_non_empty), Field(min_length=1, max_length=128)
]


# ---------------------------------------------------------------------------
# Payment Integration Schemas (Simulated)
# ---------------------------------------------------------------------------


class MockRefundStatus(StrEnum):
    """Simulated provider refund statuses."""

    SUCCEEDED = "succeeded"
    PENDING = "pending"
    DECLINED = "declined"


class RefundExecutionRequest(BaseModel):
    """Validated request to simulate a refund against a payment reference."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    payment_reference: NonEmptyStr
    amount_minor: PositiveInt
    currency: CurrencyCode
    idempotency_key: NonEmptyStr


class PaymentRefundResult(BaseModel):
    """Result of a simulated payment refund execution."""

    model_config = ConfigDict(frozen=True)

    provider_refund_reference: str
    payment_reference: str
    amount_minor: int
    currency: str
    status: MockRefundStatus
    outcome: ExecutionOutcome
    timestamp: datetime
    idempotency_key: str
    idempotent_replay: bool = False
    simulated: Literal[True] = True
    message: str = "Simulated mock refund operation (no real funds moved)."


class RefundStatusResult(BaseModel):
    """Result of a simulated refund status lookup."""

    model_config = ConfigDict(frozen=True)

    provider_refund_reference: str
    amount_minor: int
    currency: str
    status: MockRefundStatus
    outcome: ExecutionOutcome
    last_updated_at: datetime
    simulated: Literal[True] = True


# ---------------------------------------------------------------------------
# Shipping Integration Schemas (Simulated)
# ---------------------------------------------------------------------------


class ShipmentStatus(StrEnum):
    """Simulated return pickup and shipment tracking statuses."""

    PICKUP_SCHEDULED = "pickup_scheduled"
    PICKUP_COMPLETED = "pickup_completed"
    IN_TRANSIT = "in_transit"
    DELIVERED = "delivered"
    FAILED_PICKUP = "failed_pickup"
    SHIPMENT_UNAVAILABLE = "shipment_unavailable"


class PickupAddress(BaseModel):
    """Validated pickup address sourced from trusted application context."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    recipient_name: NonEmptyStr
    street: NonEmptyStr
    city: NonEmptyStr
    state: NonEmptyStr
    postal_code: NonEmptyStr
    country_code: CurrencyCode | str = Field(min_length=2, max_length=2)


class ReturnPickupRequest(BaseModel):
    """Validated request to simulate scheduling a return pickup."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    order_reference: NonEmptyStr
    customer_reference: NonEmptyStr
    pickup_address: PickupAddress
    idempotency_key: NonEmptyStr


class ReturnPickupResult(BaseModel):
    """Result of a simulated return pickup creation."""

    model_config = ConfigDict(frozen=True)

    pickup_reference: str
    tracking_reference: str
    order_reference: str
    customer_reference: str
    pickup_status: ShipmentStatus
    outcome: ExecutionOutcome
    estimated_pickup_date: datetime
    idempotency_key: str
    idempotent_replay: bool = False
    simulated: Literal[True] = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class ShipmentTrackingResult(BaseModel):
    """Result of a simulated shipment tracking lookup."""

    model_config = ConfigDict(frozen=True)

    tracking_reference: str
    pickup_reference: str
    status: ShipmentStatus
    outcome: ExecutionOutcome
    last_updated_at: datetime
    simulated: Literal[True] = True
    metadata: dict[str, Any] = Field(default_factory=dict)

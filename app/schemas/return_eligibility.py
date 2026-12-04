from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel

from app.db.models.enums import ReturnStatus


class ReturnEligibilityReasonCode(StrEnum):
    """Deterministic reason codes for return eligibility evaluations."""

    ELIGIBLE = "eligible"
    ORDER_NOT_DELIVERED = "order_not_delivered"
    DELIVERY_TIMESTAMP_MISSING = "delivery_timestamp_missing"
    INVALID_DELIVERY_TIMESTAMP = "invalid_delivery_timestamp"
    RETURN_WINDOW_EXPIRED = "return_window_expired"
    EXISTING_ACTIVE_RETURN = "existing_active_return"
    RETURN_ALREADY_COMPLETED = "return_already_completed"


class ReturnEligibilityResult(BaseModel):
    """Structured read-only return eligibility evaluation."""

    customer_id: int
    order_id: int
    eligible: bool
    reason_code: ReturnEligibilityReasonCode
    explanation: str
    delivered_at: datetime | None = None
    return_window_days: int
    days_since_delivery: int | None = None
    existing_return_status: ReturnStatus | None = None
    evaluated_at: datetime

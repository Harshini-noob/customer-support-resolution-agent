from __future__ import annotations

from datetime import UTC, datetime

from app.core.config import settings
from app.db.models.enums import OrderStatus, ReturnStatus
from app.schemas.return_eligibility import (
    ReturnEligibilityReasonCode,
    ReturnEligibilityResult,
)
from app.services.base import BaseService
from app.services.dependencies import RepositoryBundle
from app.services.exceptions import ResourceNotFoundError, ValidationError

ACTIVE_RETURN_STATUSES: frozenset[ReturnStatus] = frozenset(
    {
        ReturnStatus.REQUESTED,
        ReturnStatus.APPROVED,
        ReturnStatus.IN_TRANSIT,
        ReturnStatus.RECEIVED,
    }
)


def _to_utc(dt: datetime) -> datetime:
    """Normalize a datetime to UTC, attaching UTC if naive."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class ReturnEligibilityService(BaseService):
    """Deterministic, read-only service evaluating order return eligibility."""

    def __init__(
        self,
        repositories: RepositoryBundle,
        *,
        return_window_days: int | None = None,
    ) -> None:
        super().__init__(repositories.session)
        self._repositories = repositories
        self._return_window_days = (
            settings.RETURN_WINDOW_DAYS
            if return_window_days is None
            else return_window_days
        )
        if self._return_window_days < 1:
            raise ValidationError("return_window_days must be at least 1.")

    @property
    def return_window_days(self) -> int:
        """Return the configured return window in calendar days."""
        return self._return_window_days

    def evaluate_return_eligibility(
        self,
        customer_id: int,
        order_id: int,
        *,
        evaluated_at: datetime | None = None,
    ) -> ReturnEligibilityResult:
        """Evaluate whether a customer-owned order is eligible for a return."""
        if customer_id <= 0:
            raise ValidationError("customer_id must be a positive integer.")
        if order_id <= 0:
            raise ValidationError("order_id must be a positive integer.")

        eval_utc = _to_utc(evaluated_at or datetime.now(UTC))

        customer = self._repositories.customers.get_by_id(customer_id)
        if customer is None:
            raise ResourceNotFoundError("Customer", customer_id)

        order = self._repositories.orders.get_by_id_for_customer(
            order_id, customer_id
        )
        if order is None:
            raise ResourceNotFoundError("Order", order_id)

        existing_returns = self._repositories.returns.list_by_order(order.id)
        latest_return = existing_returns[-1] if existing_returns else None
        existing_return_status = (
            latest_return.status if latest_return is not None else None
        )

        delivered_utc = (
            _to_utc(order.delivered_at)
            if order.delivered_at is not None
            else None
        )

        if order.status != OrderStatus.DELIVERED:
            return ReturnEligibilityResult(
                customer_id=customer_id,
                order_id=order.id,
                eligible=False,
                reason_code=ReturnEligibilityReasonCode.ORDER_NOT_DELIVERED,
                explanation=(
                    f"Order {order.id} is not delivered (current status: {order.status.value})."
                ),
                delivered_at=delivered_utc,
                return_window_days=self._return_window_days,
                days_since_delivery=None,
                existing_return_status=existing_return_status,
                evaluated_at=eval_utc,
            )

        if delivered_utc is None:
            return ReturnEligibilityResult(
                customer_id=customer_id,
                order_id=order.id,
                eligible=False,
                reason_code=ReturnEligibilityReasonCode.DELIVERY_TIMESTAMP_MISSING,
                explanation=(
                    f"Order {order.id} is marked delivered but is missing a delivery timestamp."
                ),
                delivered_at=None,
                return_window_days=self._return_window_days,
                days_since_delivery=None,
                existing_return_status=existing_return_status,
                evaluated_at=eval_utc,
            )

        if delivered_utc > eval_utc:
            return ReturnEligibilityResult(
                customer_id=customer_id,
                order_id=order.id,
                eligible=False,
                reason_code=ReturnEligibilityReasonCode.INVALID_DELIVERY_TIMESTAMP,
                explanation=(
                    f"Order {order.id} has a delivery timestamp in the future."
                ),
                delivered_at=delivered_utc,
                return_window_days=self._return_window_days,
                days_since_delivery=None,
                existing_return_status=existing_return_status,
                evaluated_at=eval_utc,
            )

        days_since_delivery = (eval_utc.date() - delivered_utc.date()).days

        active_return = next(
            (r for r in existing_returns if r.status in ACTIVE_RETURN_STATUSES),
            None,
        )
        if active_return is not None:
            return ReturnEligibilityResult(
                customer_id=customer_id,
                order_id=order.id,
                eligible=False,
                reason_code=ReturnEligibilityReasonCode.EXISTING_ACTIVE_RETURN,
                explanation=(
                    f"Order {order.id} already has an active return ({active_return.status.value})."
                ),
                delivered_at=delivered_utc,
                return_window_days=self._return_window_days,
                days_since_delivery=days_since_delivery,
                existing_return_status=active_return.status,
                evaluated_at=eval_utc,
            )

        completed_return = next(
            (r for r in existing_returns if r.status == ReturnStatus.COMPLETED),
            None,
        )
        if completed_return is not None:
            return ReturnEligibilityResult(
                customer_id=customer_id,
                order_id=order.id,
                eligible=False,
                reason_code=ReturnEligibilityReasonCode.RETURN_ALREADY_COMPLETED,
                explanation=(
                    f"Order {order.id} already has a completed return."
                ),
                delivered_at=delivered_utc,
                return_window_days=self._return_window_days,
                days_since_delivery=days_since_delivery,
                existing_return_status=completed_return.status,
                evaluated_at=eval_utc,
            )

        if days_since_delivery > self._return_window_days:
            return ReturnEligibilityResult(
                customer_id=customer_id,
                order_id=order.id,
                eligible=False,
                reason_code=ReturnEligibilityReasonCode.RETURN_WINDOW_EXPIRED,
                explanation=(
                    f"Order {order.id} was delivered {days_since_delivery} calendar days ago, "
                    f"exceeding the {self._return_window_days}-day return window."
                ),
                delivered_at=delivered_utc,
                return_window_days=self._return_window_days,
                days_since_delivery=days_since_delivery,
                existing_return_status=existing_return_status,
                evaluated_at=eval_utc,
            )

        rejection_note = (
            " (a previous return request was rejected)"
            if existing_return_status == ReturnStatus.REJECTED
            else ""
        )
        return ReturnEligibilityResult(
            customer_id=customer_id,
            order_id=order.id,
            eligible=True,
            reason_code=ReturnEligibilityReasonCode.ELIGIBLE,
            explanation=(
                f"Order {order.id} is within the {self._return_window_days}-day return window "
                f"({days_since_delivery} calendar days since delivery){rejection_note}."
            ),
            delivered_at=delivered_utc,
            return_window_days=self._return_window_days,
            days_since_delivery=days_since_delivery,
            existing_return_status=existing_return_status,
            evaluated_at=eval_utc,
        )

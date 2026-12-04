from __future__ import annotations

from app.db.models.enums import PaymentStatus
from app.schemas.refund import OrderPaymentVerification, PaymentSummary
from app.services.base import BaseService
from app.services.dependencies import RepositoryBundle
from app.services.exceptions import (
    BusinessRuleViolationError,
    ResourceNotFoundError,
    ValidationError,
)

CAPTURED_PAYMENT_STATUSES: frozenset[PaymentStatus] = frozenset(
    {
        PaymentStatus.CAPTURED,
        PaymentStatus.PARTIALLY_REFUNDED,
        PaymentStatus.REFUNDED,
    }
)

REFUNDABLE_PAYMENT_STATUSES: frozenset[PaymentStatus] = frozenset(
    {
        PaymentStatus.CAPTURED,
        PaymentStatus.PARTIALLY_REFUNDED,
    }
)


class PaymentService(BaseService):
    """Read-only service for verifying captured payments and refundable balances."""

    def __init__(self, repositories: RepositoryBundle) -> None:
        super().__init__(repositories.session)
        self._repositories = repositories

    def get_payment_verification(
        self, customer_id: int, order_id: int
    ) -> OrderPaymentVerification:
        """Retrieve payment history and remaining refundable balance for a customer order."""
        if customer_id <= 0:
            raise ValidationError("customer_id must be a positive integer.")
        if order_id <= 0:
            raise ValidationError("order_id must be a positive integer.")

        customer = self._repositories.customers.get_by_id(customer_id)
        if customer is None:
            raise ResourceNotFoundError("Customer", customer_id)

        order = self._repositories.orders.get_by_id_for_customer(
            order_id, customer_id
        )
        if order is None:
            raise ResourceNotFoundError("Order", order_id)

        payments = self._repositories.payments.list_by_order(order.id)
        summaries: list[PaymentSummary] = []
        seen_payment_ids: set[int] = set()

        total_captured_minor = 0
        total_refunded_minor = 0
        total_remaining_refundable_minor = 0

        for payment in payments:
            if payment.id in seen_payment_ids:
                continue
            seen_payment_ids.add(payment.id)

            if payment.status in CAPTURED_PAYMENT_STATUSES:
                if payment.currency != order.currency:
                    raise BusinessRuleViolationError(
                        f"Payment {payment.id} currency ({payment.currency}) does not match "
                        f"order currency ({order.currency})."
                    )
                total_captured_minor += payment.amount_minor
                total_refunded_minor += payment.refunded_amount_minor

            if payment.status in REFUNDABLE_PAYMENT_STATUSES:
                remaining = max(0, payment.amount_minor - payment.refunded_amount_minor)
            else:
                remaining = 0

            total_remaining_refundable_minor += remaining
            summaries.append(
                PaymentSummary(
                    payment_id=payment.id,
                    provider_reference=payment.provider_reference,
                    status=payment.status,
                    amount_minor=payment.amount_minor,
                    refunded_amount_minor=payment.refunded_amount_minor,
                    remaining_refundable_minor=remaining,
                    currency=payment.currency,
                )
            )

        return OrderPaymentVerification(
            customer_id=customer_id,
            order_id=order.id,
            currency=order.currency,
            total_captured_minor=total_captured_minor,
            total_refunded_minor=total_refunded_minor,
            total_remaining_refundable_minor=total_remaining_refundable_minor,
            payments=summaries,
        )

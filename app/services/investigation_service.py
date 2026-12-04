from __future__ import annotations

from app.schemas.investigation import (
    CustomerOrderHistoryResult,
    CustomerSummarySchema,
    InvestigationResult,
    OrderItemSchema,
    OrderSummarySchema,
    PaymentSummarySchema,
    ReturnSummarySchema,
    TicketSummarySchema,
)
from app.services.base import BaseService
from app.services.dependencies import RepositoryBundle
from app.services.exceptions import ResourceNotFoundError, ValidationError


class InvestigationService(BaseService):
    """Read-only service for investigating customer orders and order history."""

    def __init__(self, repositories: RepositoryBundle) -> None:
        super().__init__(repositories.session)
        self._repositories = repositories

    def investigate_order(
        self, customer_id: int, order_id: int
    ) -> InvestigationResult:
        """Retrieve complete read-only investigation details for a customer-owned order."""
        if customer_id <= 0:
            raise ValidationError("customer_id must be a positive integer.")
        if order_id <= 0:
            raise ValidationError("order_id must be a positive integer.")

        customer = self._repositories.customers.get_by_id(customer_id)
        if customer is None:
            raise ResourceNotFoundError("Customer", customer_id)

        order = self._repositories.orders.get_order_with_details(
            order_id, customer_id
        )
        if order is None:
            raise ResourceNotFoundError("Order", order_id)

        return InvestigationResult(
            customer=CustomerSummarySchema.model_validate(order.customer),
            order=OrderSummarySchema.model_validate(order),
            items=[
                OrderItemSchema.model_validate(item) for item in order.items
            ],
            payments=[
                PaymentSummarySchema.model_validate(payment)
                for payment in order.payments
            ],
            returns=[
                ReturnSummarySchema.model_validate(ret) for ret in order.returns
            ],
            tickets=[
                TicketSummarySchema.model_validate(ticket)
                for ticket in order.tickets
            ],
        )

    def get_customer_order_history(
        self,
        customer_id: int,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> CustomerOrderHistoryResult:
        """Retrieve paginated order summaries for an authenticated customer."""
        if customer_id <= 0:
            raise ValidationError("customer_id must be a positive integer.")
        if offset < 0:
            raise ValidationError("offset must be non-negative.")
        if limit < 1 or limit > 1000:
            raise ValidationError("limit must be between 1 and 1000.")

        customer = self._repositories.customers.get_by_id(customer_id)
        if customer is None:
            raise ResourceNotFoundError("Customer", customer_id)

        orders = self._repositories.orders.list_by_customer(
            customer_id, limit=limit, offset=offset
        )
        return CustomerOrderHistoryResult(
            customer=CustomerSummarySchema.model_validate(customer),
            orders=[OrderSummarySchema.model_validate(o) for o in orders],
            limit=limit,
            offset=offset,
        )

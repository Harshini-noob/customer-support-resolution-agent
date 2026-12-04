from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.db.models.enums import (
    InspectionStatus,
    OrderStatus,
    PaymentStatus,
    ReturnStatus,
    TicketCategory,
    TicketStatus,
)


class CustomerSummarySchema(BaseModel):
    """Public customer summary returned by investigation operations."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    name: str
    email: str
    created_at: datetime


class OrderSummarySchema(BaseModel):
    """Order summary with minor-unit monetary totals."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    status: OrderStatus
    currency: str
    total_amount_minor: int
    delivered_at: datetime | None = None
    created_at: datetime
    updated_at: datetime


class OrderItemSchema(BaseModel):
    """Order line item summary."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    product_id: str
    product_name: str
    quantity: int
    unit_price_minor: int


class PaymentSummarySchema(BaseModel):
    """Payment attempt summary."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    provider_reference: str
    status: PaymentStatus
    amount_minor: int
    currency: str
    created_at: datetime


class ReturnSummarySchema(BaseModel):
    """Return and warehouse inspection summary."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    status: ReturnStatus
    inspection_status: InspectionStatus
    received_at: datetime | None = None
    created_at: datetime


class TicketSummarySchema(BaseModel):
    """Support ticket summary."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    order_id: int | None = None
    category: TicketCategory
    status: TicketStatus
    summary: str
    created_at: datetime
    updated_at: datetime


class InvestigationResult(BaseModel):
    """Complete read-only investigation payload for a customer-owned order."""

    customer: CustomerSummarySchema
    order: OrderSummarySchema
    items: list[OrderItemSchema]
    payments: list[PaymentSummarySchema]
    returns: list[ReturnSummarySchema]
    tickets: list[TicketSummarySchema]


class CustomerOrderHistoryResult(BaseModel):
    """Paginated order history for an authenticated customer."""

    customer: CustomerSummarySchema
    orders: list[OrderSummarySchema]
    limit: int
    offset: int

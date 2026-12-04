from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from app.db.models.enums import TicketCategory, TicketStatus
from app.schemas.investigation import OrderSummarySchema


class TicketActor(StrEnum):
    """Trusted caller boundary context for ticket lifecycle operations."""

    CUSTOMER = "customer"
    INTERNAL = "internal"


class TicketCreateRequest(BaseModel):
    """Validated input for creating a support ticket."""

    order_id: int | None = Field(default=None, gt=0)
    category: TicketCategory = TicketCategory.GENERAL
    summary: str = Field(min_length=1, max_length=2000)


class TicketSummary(BaseModel):
    """Public ticket summary."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    customer_id: int
    order_id: int | None = None
    category: TicketCategory
    status: TicketStatus
    summary: str
    created_at: datetime
    updated_at: datetime


class TicketDetail(TicketSummary):
    """Ticket details with optional associated order summary."""

    order: OrderSummarySchema | None = None


class TicketListResult(BaseModel):
    """Paginated list of tickets for a customer."""

    customer_id: int
    tickets: list[TicketSummary]
    limit: int
    offset: int


class TicketStatusUpdate(BaseModel):
    """Requested ticket status transition."""

    new_status: TicketStatus
    allow_reopen: bool = False

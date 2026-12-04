from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel

from app.db.models.enums import PaymentStatus
from app.schemas.return_eligibility import ReturnEligibilityResult


class PaymentSummary(BaseModel):
    """Safe summary of a payment attempt and its remaining refundable balance."""

    payment_id: int
    provider_reference: str
    status: PaymentStatus
    amount_minor: int
    refunded_amount_minor: int
    remaining_refundable_minor: int
    currency: str


class OrderPaymentVerification(BaseModel):
    """Verified payment totals and attempt breakdown for a customer-owned order."""

    customer_id: int
    order_id: int
    currency: str
    total_captured_minor: int
    total_refunded_minor: int
    total_remaining_refundable_minor: int
    payments: list[PaymentSummary]


class RefundItemRequest(BaseModel):
    """Requested order line item and quantity for refund calculation."""

    order_item_id: int
    quantity: int


class RefundItemDetail(BaseModel):
    """Validated refund line item calculation in integer minor units."""

    order_item_id: int
    product_id: str
    product_name: str
    requested_quantity: int
    purchased_quantity: int
    unit_price_minor: int
    subtotal_minor: int


class PaymentAllocationItem(BaseModel):
    """Allocation of a proposed refund against a specific captured payment."""

    payment_id: int
    provider_reference: str
    allocated_refund_minor: int
    currency: str


class RefundProposalStatus(StrEnum):
    """Status of a refund calculation proposal."""

    PROPOSED = "proposed"
    REJECTED = "rejected"


class RefundProposal(BaseModel):
    """Non-executed, unapproved deterministic refund calculation proposal."""

    customer_id: int
    order_id: int
    selected_items: list[RefundItemDetail]
    item_subtotal_minor: int
    proposed_refund_minor: int
    currency: str
    payment_allocation: list[PaymentAllocationItem]
    eligibility_result: ReturnEligibilityResult
    reason: str
    proposal_status: RefundProposalStatus
    executed: bool = False
    approved: bool = False

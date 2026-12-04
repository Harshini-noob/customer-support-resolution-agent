from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Generic, TypeVar

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field

from app.db.models.enums import (
    InspectionStatus,
    OrderStatus,
    PaymentStatus,
    PolicyCategory,
    PolicyStatus,
    ReturnStatus,
    TicketCategory,
    TicketStatus,
)
from app.schemas.policy import PolicyRetrievalStatus
from app.schemas.refund import RefundProposalStatus
from app.schemas.return_eligibility import ReturnEligibilityReasonCode

MAX_ORDER_LIST_LIMIT = 100
DEFAULT_ORDER_LIST_LIMIT = 20
DEFAULT_INVESTIGATION_HISTORY_LIMIT = 20
MAX_POLICY_EVIDENCE_COUNT = 20
DEFAULT_POLICY_EVIDENCE_COUNT = 5
MAX_POLICY_QUERY_LENGTH = 1000

OutputT = TypeVar("OutputT", bound=BaseModel)


def _reject_bool_for_int(value: Any) -> Any:
    """Prevent booleans (e.g. True/False) from being coerced into integers."""
    if isinstance(value, bool):
        raise ValueError("Boolean values are not valid integers.")
    return value


PositiveInt = Annotated[int, BeforeValidator(_reject_bool_for_int), Field(gt=0)]
NonNegativeInt = Annotated[int, BeforeValidator(_reject_bool_for_int), Field(ge=0)]
BoundedOrderLimit = Annotated[
    int,
    BeforeValidator(_reject_bool_for_int),
    Field(default=DEFAULT_ORDER_LIST_LIMIT, ge=1, le=MAX_ORDER_LIST_LIMIT),
]
BoundedEvidenceCount = Annotated[
    int,
    BeforeValidator(_reject_bool_for_int),
    Field(default=DEFAULT_POLICY_EVIDENCE_COUNT, ge=1, le=MAX_POLICY_EVIDENCE_COUNT),
]


def _validate_non_empty_query(value: Any) -> Any:
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("query must not be empty or whitespace.")
        return cleaned
    return value


NonEmptyPolicyQuery = Annotated[
    str,
    BeforeValidator(_validate_non_empty_query),
    Field(min_length=1, max_length=MAX_POLICY_QUERY_LENGTH),
]


class ToolStatus(StrEnum):
    """Standardized execution status for all ResolveAI tools."""

    SUCCESS = "success"
    NOT_FOUND = "not_found"
    INVALID_INPUT = "invalid_input"
    ACCESS_DENIED = "access_denied"
    INTERNAL_ERROR = "internal_error"


class ToolError(BaseModel):
    """Safe, structured error payload without internal details or stack traces."""

    model_config = ConfigDict(frozen=True)

    code: str
    message: str


class ToolResult(BaseModel, Generic[OutputT]):
    """Consistent envelope returned by all tool invocations."""

    model_config = ConfigDict(frozen=True)

    tool_name: str
    status: ToolStatus
    data: OutputT | None = None
    error: ToolError | None = None


class ToolMetadata(BaseModel):
    """Serializable metadata describing a registered tool."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    input_json_schema: dict[str, Any]
    output_json_schema: dict[str, Any]
    read_only: bool = True
    requires_customer_context: bool = True


# ---------------------------------------------------------------------------
# Tool Input Schemas
# ---------------------------------------------------------------------------


class GetCustomerProfileInput(BaseModel):
    """Validated input for get_customer_profile."""

    model_config = ConfigDict(extra="forbid")

    customer_id: PositiveInt = Field(
        description="Unique positive identifier of the customer."
    )


class GetCustomerOrdersInput(BaseModel):
    """Validated input for get_customer_orders."""

    model_config = ConfigDict(extra="forbid")

    customer_id: PositiveInt = Field(
        description="Unique positive identifier of the customer."
    )
    limit: BoundedOrderLimit = Field(
        default=DEFAULT_ORDER_LIST_LIMIT,
        description=f"Maximum number of orders to return (1-{MAX_ORDER_LIST_LIMIT}).",
    )
    offset: NonNegativeInt = Field(
        default=0,
        description="Number of orders to skip for pagination (>= 0).",
    )


class GetOrderDetailsInput(BaseModel):
    """Validated input for get_order_details."""

    model_config = ConfigDict(extra="forbid")

    customer_id: PositiveInt = Field(
        description="Unique positive identifier of the owning customer."
    )
    order_id: PositiveInt = Field(
        description="Unique positive identifier of the order."
    )


class InvestigateCustomerInput(BaseModel):
    """Validated input for investigate_customer."""

    model_config = ConfigDict(extra="forbid")

    customer_id: PositiveInt = Field(
        description="Unique positive identifier of the customer."
    )
    order_id: PositiveInt | None = Field(
        default=None,
        description="Optional order ID to focus the investigation on a specific order.",
    )


# ---------------------------------------------------------------------------
# Tool Output Schemas
# ---------------------------------------------------------------------------


class CustomerProfileOutput(BaseModel):
    """Minimal non-sensitive customer profile returned by investigation tools."""

    model_config = ConfigDict(frozen=True)

    customer_id: int
    name: str
    created_at: datetime


class ToolOrderSummary(BaseModel):
    """Bounded order summary for customer order listings."""

    model_config = ConfigDict(frozen=True)

    order_id: int
    status: OrderStatus
    order_date: datetime
    delivery_date: datetime | None = None
    total_amount_minor: int
    currency: str


class CustomerOrdersOutput(BaseModel):
    """Paginated list of customer orders."""

    model_config = ConfigDict(frozen=True)

    customer_id: int
    orders: list[ToolOrderSummary]
    limit: int
    offset: int
    returned_count: int
    has_more: bool


class ToolOrderDetail(BaseModel):
    """Detailed order header and delivery status."""

    model_config = ConfigDict(frozen=True)

    order_id: int
    status: OrderStatus
    currency: str
    total_amount_minor: int
    order_date: datetime
    updated_at: datetime
    delivery_date: datetime | None = None
    is_delivered: bool


class ToolOrderItem(BaseModel):
    """Line item belonging to an order."""

    model_config = ConfigDict(frozen=True)

    item_id: int
    product_id: str
    product_name: str
    quantity: int
    unit_price_minor: int


class ToolPaymentSummary(BaseModel):
    """Non-sensitive payment summary for an order."""

    model_config = ConfigDict(frozen=True)

    payment_id: int
    provider_reference: str
    status: PaymentStatus
    amount_minor: int
    currency: str
    created_at: datetime


class ToolReturnSummary(BaseModel):
    """Return and inspection summary for an order."""

    model_config = ConfigDict(frozen=True)

    return_id: int
    status: ReturnStatus
    inspection_status: InspectionStatus
    received_at: datetime | None = None
    created_at: datetime


class ToolTicketSummary(BaseModel):
    """Customer-safe support ticket summary (no internal-only fields)."""

    model_config = ConfigDict(frozen=True)

    ticket_id: int
    order_id: int | None = None
    category: TicketCategory
    status: TicketStatus
    summary: str
    created_at: datetime
    updated_at: datetime


class OrderDetailsOutput(BaseModel):
    """Complete read-only details for a customer-owned order."""

    model_config = ConfigDict(frozen=True)

    customer_id: int
    order: ToolOrderDetail
    items: list[ToolOrderItem]
    payments: list[ToolPaymentSummary]
    returns: list[ToolReturnSummary]
    tickets: list[ToolTicketSummary]


class InvestigationSummary(BaseModel):
    """High-level structured counts and status for customer investigation."""

    model_config = ConfigDict(frozen=True)

    has_target_order: bool
    target_order_id: int | None = None
    target_order_status: OrderStatus | None = None
    recent_orders_count: int
    ticket_history_count: int
    open_tickets_count: int
    payments_count: int
    returns_count: int


class InvestigateCustomerOutput(BaseModel):
    """Structured customer investigation output reusing InvestigationService."""

    model_config = ConfigDict(frozen=True)

    customer: CustomerProfileOutput
    summary: InvestigationSummary
    target_order: OrderDetailsOutput | None = None
    recent_orders: list[ToolOrderSummary]
    ticket_history: list[ToolTicketSummary]
    payments: list[ToolPaymentSummary]
    returns: list[ToolReturnSummary]


# ---------------------------------------------------------------------------
# Policy Retrieval Tool Schemas
# ---------------------------------------------------------------------------


class RetrievePolicyEvidenceInput(BaseModel):
    """Validated input for retrieve_policy_evidence."""

    model_config = ConfigDict(extra="forbid")

    query: NonEmptyPolicyQuery = Field(
        description="Natural-language policy search query (1-1000 characters)."
    )
    category: PolicyCategory | None = Field(
        default=None,
        description="Optional policy category filter.",
    )
    policy_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Z0-9][A-Z0-9_-]*$",
        description="Optional exact policy identifier filter (e.g. POL-RET-001).",
    )
    version: str | None = Field(
        default=None,
        min_length=1,
        max_length=32,
        pattern=r"^\d+\.\d+\.\d+$",
        description="Optional semantic version filter (e.g. 1.0.0).",
    )
    max_evidence_count: BoundedEvidenceCount = Field(
        default=DEFAULT_POLICY_EVIDENCE_COUNT,
        description=(
            f"Maximum number of policy evidence chunks to return "
            f"(1-{MAX_POLICY_EVIDENCE_COUNT})."
        ),
    )
    effective_at: datetime | None = Field(
        default=None,
        description="Optional UTC timestamp to filter policies effective at that time.",
    )


class PolicyEvidenceItem(BaseModel):
    """Source-grounded policy evidence chunk preserving all T4 citation fields."""

    model_config = ConfigDict(frozen=True)

    chunk_id: int
    document_id: int
    policy_id: str
    title: str
    category: PolicyCategory
    version: str
    source_path: str
    section: str
    chunk_index: int
    content: str
    cosine_distance: float
    similarity_score: float
    effective_from: datetime
    effective_to: datetime | None = None
    status: PolicyStatus


class RetrievePolicyEvidenceOutput(BaseModel):
    """Structured policy evidence package returned by retrieve_policy_evidence."""

    model_config = ConfigDict(frozen=True)

    query: str
    retrieved_at: datetime
    retrieval_status: PolicyRetrievalStatus
    evidence: list[PolicyEvidenceItem]
    total_evidence_count: int
    diagnostics: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Return Eligibility Tool Schemas
# ---------------------------------------------------------------------------


class CheckReturnEligibilityInput(BaseModel):
    """Validated input for check_return_eligibility."""

    model_config = ConfigDict(extra="forbid")

    customer_id: PositiveInt = Field(
        description="Unique positive identifier of the owning customer."
    )
    order_id: PositiveInt = Field(
        description="Unique positive identifier of the order to evaluate."
    )


class ReturnEligibilityOutput(BaseModel):
    """Deterministic read-only return eligibility evaluation output."""

    model_config = ConfigDict(frozen=True)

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


# ---------------------------------------------------------------------------
# Payment & Refund Proposal Tool Schemas
# ---------------------------------------------------------------------------


class GetPaymentSummaryInput(BaseModel):
    """Validated input for get_payment_summary."""

    model_config = ConfigDict(extra="forbid")

    customer_id: PositiveInt = Field(
        description="Unique positive identifier of the owning customer."
    )
    order_id: PositiveInt = Field(
        description="Unique positive identifier of the order."
    )


class ToolOrderPaymentItem(BaseModel):
    """Safe summary of a payment attempt and remaining refundable balance."""

    model_config = ConfigDict(frozen=True)

    payment_id: int
    provider_reference: str
    status: PaymentStatus
    amount_minor: int
    refunded_amount_minor: int
    remaining_refundable_minor: int
    currency: str


class PaymentSummaryOutput(BaseModel):
    """Read-only payment verification and refundable balance summary for an order."""

    model_config = ConfigDict(frozen=True)

    customer_id: int
    order_id: int
    currency: str
    total_captured_minor: int
    total_refunded_minor: int
    total_remaining_refundable_minor: int
    payments: list[ToolOrderPaymentItem]


class ToolRefundItemRequest(BaseModel):
    """Validated line-item selection for refund proposal calculation."""

    model_config = ConfigDict(extra="forbid")

    order_item_id: PositiveInt = Field(
        description="Unique positive identifier of the order line item."
    )
    quantity: PositiveInt = Field(
        description="Positive quantity of units to include in the refund proposal."
    )


class CalculateRefundProposalInput(BaseModel):
    """Validated input for calculate_refund_proposal."""

    model_config = ConfigDict(extra="forbid")

    customer_id: PositiveInt = Field(
        description="Unique positive identifier of the owning customer."
    )
    order_id: PositiveInt = Field(
        description="Unique positive identifier of the order."
    )
    selected_items: list[ToolRefundItemRequest] = Field(
        min_length=1,
        max_length=100,
        description="Non-empty list of order items and quantities to calculate refund for.",
    )


class ToolRefundItemDetail(BaseModel):
    """Validated refund line-item calculation in integer minor units."""

    model_config = ConfigDict(frozen=True)

    order_item_id: int
    product_id: str
    product_name: str
    requested_quantity: int
    purchased_quantity: int
    unit_price_minor: int
    subtotal_minor: int


class ToolPaymentAllocation(BaseModel):
    """FIFO allocation of a proposed refund against a captured payment."""

    model_config = ConfigDict(frozen=True)

    payment_id: int
    provider_reference: str
    allocated_refund_minor: int
    currency: str


class RefundProposalOutput(BaseModel):
    """Non-executed, unapproved deterministic refund calculation proposal."""

    model_config = ConfigDict(frozen=True)

    customer_id: int
    order_id: int
    selected_items: list[ToolRefundItemDetail]
    item_subtotal_minor: int
    proposed_refund_minor: int
    currency: str
    payment_allocation: list[ToolPaymentAllocation]
    eligibility_result: ReturnEligibilityOutput
    reason: str
    proposal_status: RefundProposalStatus
    executed: bool = False
    approved: bool = False

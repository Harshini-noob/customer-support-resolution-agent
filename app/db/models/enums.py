from enum import StrEnum


class OrderStatus(StrEnum):
    PENDING = "pending"
    PAID = "paid"
    PROCESSING = "processing"
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"
    REFUNDED = "refunded"


class ReturnStatus(StrEnum):
    REQUESTED = "requested"
    APPROVED = "approved"
    IN_TRANSIT = "in_transit"
    RECEIVED = "received"
    COMPLETED = "completed"
    REJECTED = "rejected"


class InspectionStatus(StrEnum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    PASSED = "passed"
    FAILED = "failed"
    DAMAGED = "damaged"


class PaymentStatus(StrEnum):
    PENDING = "pending"
    AUTHORIZED = "authorized"
    CAPTURED = "captured"
    FAILED = "failed"
    REFUNDED = "refunded"
    PARTIALLY_REFUNDED = "partially_refunded"


class TicketCategory(StrEnum):
    ORDER_ISSUE = "order_issue"
    RETURN_REQUEST = "return_request"
    REFUND_REQUEST = "refund_request"
    WARRANTY = "warranty"
    DAMAGED_ITEM = "damaged_item"
    BILLING = "billing"
    GENERAL = "general"


class TicketStatus(StrEnum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    AWAITING_APPROVAL = "awaiting_approval"
    RESOLVED = "resolved"
    CLOSED = "closed"


class PolicyCategory(StrEnum):
    RETURN = "return"
    REFUND = "refund"
    DAMAGED_PRODUCT = "damaged_product"
    CANCELLATION = "cancellation"
    WARRANTY = "warranty"


class PolicyStatus(StrEnum):
    DRAFT = "draft"
    PUBLISHED = "published"
    ARCHIVED = "archived"


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


class EscalationStatus(StrEnum):
    OPEN = "open"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"
    DISMISSED = "dismissed"


class ResolutionType(StrEnum):
    """Supported customer support resolution proposal types."""

    REFUND = "refund"
    REPLACEMENT = "replacement"
    CANCELLATION = "cancellation"
    RETURN_REJECTION = "return_rejection"
    REQUEST_INFORMATION = "request_information"
    ESCALATION = "escalation"
    NO_ACTION = "no_action"


class AccountRole(StrEnum):
    """Authenticated user account roles."""

    CUSTOMER = "customer"
    REVIEWER = "reviewer"


def enum_values(enum_cls: type[StrEnum]) -> list[str]:
    """Return StrEnum .value strings so SQLAlchemy persists lowercase values."""
    return [member.value for member in enum_cls]

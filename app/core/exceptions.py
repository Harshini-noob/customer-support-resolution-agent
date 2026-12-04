from __future__ import annotations


class ServiceError(Exception):
    """Base exception for all business service layer errors."""

    error_code: str = "service_error"

    def __init__(self, message: str, *, error_code: str | None = None) -> None:
        self.message = message
        if error_code is not None:
            self.error_code = error_code
        super().__init__(message)


class ResourceNotFoundError(ServiceError):
    """Raised when a requested domain resource does not exist."""

    error_code = "resource_not_found"

    def __init__(self, resource_type: str, resource_id: object) -> None:
        self.resource_type = resource_type
        self.resource_id = resource_id
        super().__init__(f"{resource_type} ({resource_id!r}) was not found.")


class OwnershipError(ServiceError):
    """Raised when a caller attempts to access a resource they do not own."""

    error_code = "ownership_denied"

    def __init__(self, resource_type: str, resource_id: object) -> None:
        self.resource_type = resource_type
        self.resource_id = resource_id
        super().__init__(
            f"Access denied for {resource_type} ({resource_id!r})."
        )


class ValidationError(ServiceError):
    """Raised when service input fails domain validation."""

    error_code = "validation_error"


class BusinessRuleViolationError(ServiceError):
    """Raised when an operation violates a business rule or state constraint."""

    error_code = "business_rule_violation"


class DatabaseOperationError(ServiceError):
    """Safe wrapper for unexpected database failures without leaking internals."""

    error_code = "database_error"

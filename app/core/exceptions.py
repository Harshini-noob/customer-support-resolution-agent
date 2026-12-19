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


class RefundIneligibleError(BusinessRuleViolationError):
    """A refund proposal was refused by a deterministic eligibility rule.

    ``reason_code`` is a stable machine-readable reason (for example
    ``return_already_completed`` or ``item_already_refunded``) so callers can classify
    the refusal without matching on human-readable message text.
    """

    def __init__(self, message: str, *, reason_code: str) -> None:
        self.reason_code = reason_code
        super().__init__(message)


class DatabaseOperationError(ServiceError):
    """Safe wrapper for unexpected database failures without leaking internals."""

    error_code = "database_error"


class ResumeAuditPersistenceError(ServiceError):
    """Raised when graph resume succeeded but durable resume audit persistence failed."""

    error_code = "workflow_resume_audit_failed"

    def __init__(
        self,
        workflow_id: str,
        *,
        resume_source: str,
        resulting_status: str,
        resulting_stage: str,
    ) -> None:
        self.workflow_id = workflow_id
        self.resume_source = resume_source
        self.resulting_status = resulting_status
        self.resulting_stage = resulting_stage
        super().__init__(
            "Workflow execution resumed and checkpoint updated, but persisting the durable "
            "workflow_resumed audit event failed. Do not rerun the workflow; reconcile audit history."
        )


class AuthenticationError(ServiceError):
    """Raised when authentication fails (invalid credentials, token, or inactive account)."""

    error_code = "authentication_failed"


class AuthorizationError(ServiceError):
    """Raised when an authenticated principal lacks the required role or permission."""

    error_code = "authorization_denied"


class AuthConfigurationError(ServiceError):
    """Raised when required authentication configuration is missing or invalid."""

    error_code = "auth_configuration_error"

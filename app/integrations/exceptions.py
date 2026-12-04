from __future__ import annotations

from enum import StrEnum


class ExecutionOutcome(StrEnum):
    """Normalized execution outcome preserving unknown vs confirmed states."""

    SUCCESS = "success"
    PENDING = "pending"
    REJECTED = "rejected"
    UNKNOWN = "unknown"


class IntegrationError(Exception):
    """Base exception for all normalized external integration errors."""

    error_code: str = "integration_error"
    outcome: ExecutionOutcome = ExecutionOutcome.UNKNOWN

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        outcome: ExecutionOutcome | None = None,
    ) -> None:
        self.message = message
        if error_code is not None:
            self.error_code = error_code
        if outcome is not None:
            self.outcome = outcome
        super().__init__(message)


class ProviderUnavailableError(IntegrationError):
    """Raised when an external provider is unreachable or returning 5xx."""

    error_code = "provider_unavailable"
    outcome = ExecutionOutcome.UNKNOWN


class IntegrationValidationError(IntegrationError):
    """Raised when a provider request fails schema or domain validation."""

    error_code = "integration_validation_error"
    outcome = ExecutionOutcome.REJECTED


class IdempotencyConflictError(IntegrationError):
    """Raised when an idempotency key is reused with different parameters."""

    error_code = "idempotency_conflict"
    outcome = ExecutionOutcome.REJECTED


class OperationRejectedError(IntegrationError):
    """Raised when a provider explicitly rejects/declines an operation."""

    error_code = "operation_rejected"
    outcome = ExecutionOutcome.REJECTED


class OperationPendingError(IntegrationError):
    """Raised when an operation is still pending external completion."""

    error_code = "operation_pending"
    outcome = ExecutionOutcome.PENDING


class OperationNotFoundError(IntegrationError):
    """Raised when a refund or tracking reference does not exist at the provider."""

    error_code = "operation_not_found"
    outcome = ExecutionOutcome.UNKNOWN


class IntegrationTimeoutError(IntegrationError):
    """Raised when an external provider call times out (outcome is unknown)."""

    error_code = "integration_timeout"
    outcome = ExecutionOutcome.UNKNOWN

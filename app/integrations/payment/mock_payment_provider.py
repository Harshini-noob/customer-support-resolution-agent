from __future__ import annotations

import hashlib
import threading
from datetime import UTC, datetime
from enum import StrEnum

from app.integrations.base import (
    InMemoryIdempotencyStore,
    compute_request_fingerprint,
)
from app.integrations.exceptions import (
    ExecutionOutcome,
    IntegrationTimeoutError,
    IntegrationValidationError,
    OperationNotFoundError,
    ProviderUnavailableError,
)
from app.integrations.schemas import (
    MockRefundStatus,
    PaymentRefundResult,
    RefundExecutionRequest,
    RefundStatusResult,
)


class MockPaymentScenario(StrEnum):
    """Deterministic simulation scenarios for MockPaymentProvider."""

    SUCCEEDED = "succeeded"
    PENDING = "pending"
    DECLINED = "declined"
    UNAVAILABLE = "unavailable"
    TIMEOUT = "timeout"


class MockPaymentProvider:
    """Simulated, deterministic, thread-safe payment provider (NO real transactions)."""

    def __init__(
        self,
        *,
        idempotency_store: InMemoryIdempotencyStore | None = None,
        clock: datetime | None = None,
    ) -> None:
        self._idempotency = idempotency_store or InMemoryIdempotencyStore()
        self._lock = threading.RLock()
        self._available = True
        self._scenario_overrides: dict[str, MockPaymentScenario] = {}
        self._refunds: dict[str, RefundStatusResult] = {}
        self._fixed_clock = clock

    def _now(self) -> datetime:
        return self._fixed_clock or datetime.now(UTC)

    def set_available(self, available: bool) -> None:
        """Toggle simulated provider availability."""
        with self._lock:
            self._available = available

    def configure_scenario(
        self, payment_reference: str, scenario: MockPaymentScenario
    ) -> None:
        """Configure a deterministic outcome for a given payment_reference."""
        with self._lock:
            self._scenario_overrides[payment_reference] = scenario

    def update_mock_refund_status(
        self, provider_refund_reference: str, status: MockRefundStatus
    ) -> RefundStatusResult:
        """Advance a stored mock refund status for testing status verification."""
        with self._lock:
            existing = self._refunds.get(provider_refund_reference)
            if existing is None:
                raise OperationNotFoundError(
                    f"Mock refund '{provider_refund_reference}' was not found."
                )
            outcome = {
                MockRefundStatus.SUCCEEDED: ExecutionOutcome.SUCCESS,
                MockRefundStatus.PENDING: ExecutionOutcome.PENDING,
                MockRefundStatus.DECLINED: ExecutionOutcome.REJECTED,
            }[status]
            updated = RefundStatusResult(
                provider_refund_reference=existing.provider_refund_reference,
                amount_minor=existing.amount_minor,
                currency=existing.currency,
                status=status,
                outcome=outcome,
                last_updated_at=self._now(),
            )
            self._refunds[provider_refund_reference] = updated
            return updated

    def _resolve_scenario(self, payment_reference: str) -> MockPaymentScenario:
        if not self._available:
            return MockPaymentScenario.UNAVAILABLE
        if payment_reference in self._scenario_overrides:
            return self._scenario_overrides[payment_reference]
        if payment_reference.startswith("pay_unavailable_"):
            return MockPaymentScenario.UNAVAILABLE
        if payment_reference.startswith("pay_timeout_"):
            return MockPaymentScenario.TIMEOUT
        if payment_reference.startswith("pay_pending_"):
            return MockPaymentScenario.PENDING
        if payment_reference.startswith("pay_declined_"):
            return MockPaymentScenario.DECLINED
        return MockPaymentScenario.SUCCEEDED

    @staticmethod
    def _deterministic_refund_ref(payment_reference: str, idempotency_key: str) -> str:
        digest = hashlib.sha256(
            f"{payment_reference}:{idempotency_key}".encode("utf-8")
        ).hexdigest()[:12]
        return f"mock_ref_{digest}"

    def execute_refund(self, request: RefundExecutionRequest) -> PaymentRefundResult:
        """Simulate a refund with strict idempotency and minor-unit precision."""
        if not isinstance(request, RefundExecutionRequest):
            raise IntegrationValidationError("Invalid refund execution request.")

        fingerprint = compute_request_fingerprint(
            {
                "payment_reference": request.payment_reference,
                "amount_minor": request.amount_minor,
                "currency": request.currency,
            }
        )

        def _action() -> PaymentRefundResult:
            with self._lock:
                scenario = self._resolve_scenario(request.payment_reference)
                if scenario == MockPaymentScenario.UNAVAILABLE:
                    raise ProviderUnavailableError(
                        "Mock payment provider is temporarily unavailable."
                    )
                if scenario == MockPaymentScenario.TIMEOUT:
                    raise IntegrationTimeoutError(
                        "Mock payment provider request timed out; outcome is unknown."
                    )

                refund_ref = self._deterministic_refund_ref(
                    request.payment_reference, request.idempotency_key
                )
                now = self._now()

                if scenario == MockPaymentScenario.PENDING:
                    status = MockRefundStatus.PENDING
                    outcome = ExecutionOutcome.PENDING
                    msg = "Simulated mock refund is pending confirmation."
                elif scenario == MockPaymentScenario.DECLINED:
                    status = MockRefundStatus.DECLINED
                    outcome = ExecutionOutcome.REJECTED
                    msg = "Simulated mock refund was declined."
                else:
                    status = MockRefundStatus.SUCCEEDED
                    outcome = ExecutionOutcome.SUCCESS
                    msg = "Simulated mock refund succeeded (no real funds moved)."

                self._refunds[refund_ref] = RefundStatusResult(
                    provider_refund_reference=refund_ref,
                    amount_minor=request.amount_minor,
                    currency=request.currency,
                    status=status,
                    outcome=outcome,
                    last_updated_at=now,
                )

                return PaymentRefundResult(
                    provider_refund_reference=refund_ref,
                    payment_reference=request.payment_reference,
                    amount_minor=request.amount_minor,
                    currency=request.currency,
                    status=status,
                    outcome=outcome,
                    timestamp=now,
                    idempotency_key=request.idempotency_key,
                    idempotent_replay=False,
                    message=msg,
                )

        return self._idempotency.execute_once(
            operation="payment.execute_refund",
            idempotency_key=request.idempotency_key,
            fingerprint=fingerprint,
            action=_action,
            replay_transform=lambda stored: stored.model_copy(
                update={"idempotent_replay": True}
            ),
        )

    def get_refund_status(self, provider_refund_reference: str) -> RefundStatusResult:
        """Look up the simulated status of a previously submitted mock refund."""
        if (
            not isinstance(provider_refund_reference, str)
            or not provider_refund_reference.strip()
        ):
            raise IntegrationValidationError(
                "provider_refund_reference must be a non-empty string."
            )
        with self._lock:
            if not self._available:
                raise ProviderUnavailableError(
                    "Mock payment provider is temporarily unavailable."
                )
            record = self._refunds.get(provider_refund_reference.strip())
            if record is None:
                raise OperationNotFoundError(
                    f"Mock refund '{provider_refund_reference}' was not found."
                )
            return record

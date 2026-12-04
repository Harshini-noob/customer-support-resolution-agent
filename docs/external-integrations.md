# ResolveAI External Integrations (T5.5 — Simulated Providers)

## 1. Overview

The `app/integrations/` package defines provider protocols, normalized error handling, thread-safe idempotency, and simulated payment and shipping providers.

> **Simulation Notice:** All providers currently implemented (`MockPaymentProvider`, `MockShippingProvider`) are **simulated mock providers**. They make **no** real network calls, move **no** real money, and schedule **no** real shipments.

## 2. Architecture

- `app/integrations/base.py` — `PaymentProvider` and `ShippingProvider` `Protocol` interfaces, `InMemoryIdempotencyStore`, and `compute_request_fingerprint`.
- `app/integrations/schemas.py` — Validated Pydantic v2 request/response models (`RefundExecutionRequest`, `PaymentRefundResult`, `RefundStatusResult`, `ReturnPickupRequest`, `ReturnPickupResult`, `ShipmentTrackingResult`). Every result carries `simulated=True`.
- `app/integrations/exceptions.py` — `ExecutionOutcome` (`success`, `pending`, `rejected`, `unknown`) and normalized `IntegrationError` subclasses (`ProviderUnavailableError`, `IntegrationValidationError`, `IdempotencyConflictError`, `OperationRejectedError`, `OperationPendingError`, `OperationNotFoundError`, `IntegrationTimeoutError`).
- `app/integrations/payment/mock_payment_provider.py` — `MockPaymentProvider`.
- `app/integrations/shipping/mock_shipping_provider.py` — `MockShippingProvider`.
- `app/integrations/gateway.py` — Controlled application-level boundary (`PaymentIntegrationGateway`, `ShippingIntegrationGateway`, `IntegrationAuthorization`).

## 3. Payment Provider Interface (`PaymentProvider`)

- `execute_refund(RefundExecutionRequest) -> PaymentRefundResult`: Simulates `succeeded`, `pending`, `declined`, `unavailable` (`ProviderUnavailableError`), and `timeout` (`IntegrationTimeoutError`) outcomes using integer minor units (`amount_minor > 0`) and 3-letter ISO currency codes.
- `get_refund_status(provider_refund_reference) -> RefundStatusResult`: Deterministic lookup of previously submitted mock refunds.

## 4. Shipping Provider Interface (`ShippingProvider`)

- `create_return_pickup(ReturnPickupRequest) -> ReturnPickupResult`: Simulates return pickup scheduling with deterministic `pickup_reference` and `tracking_reference`.
- `track_shipment(tracking_reference) -> ShipmentTrackingResult`: Supports `pickup_scheduled`, `pickup_completed`, `in_transit`, `delivered`, `failed_pickup`, and `shipment_unavailable`.

## 5. Idempotency Semantics

- Scoped by `(operation, idempotency_key)` in `InMemoryIdempotencyStore` protected by `threading.RLock`.
- **Replay:** Repeating the exact same request payload with the same `idempotency_key` returns the stored result with `idempotent_replay=True` without executing a duplicate operation.
- **Conflict:** Reusing an `idempotency_key` with a different canonical SHA-256 request fingerprint raises `IdempotencyConflictError`.
- **Concurrency:** Concurrent duplicate calls are serialized under the store lock so only one simulated execution occurs.

## 6. Execution State & Error Handling

| Outcome | Meaning | Handling |
| --- | --- | --- |
| `ExecutionOutcome.SUCCESS` | Confirmed completion | Safe to record completion |
| `ExecutionOutcome.PENDING` | Submitted, awaiting confirmation | Poll status; do not assume success or failure |
| `ExecutionOutcome.REJECTED` | Explicitly declined/failed | Safe to record rejection |
| `ExecutionOutcome.UNKNOWN` | Timeout / unavailable | Never treat as confirmed success or failure |

## 7. Security & Application Boundary

- Providers and gateways are **not** registered in `app/tools/` (`ToolRegistry`) and cannot be invoked directly by an LLM.
- `PaymentIntegrationGateway.execute_authorized_refund` and `ShippingIntegrationGateway.create_authorized_return_pickup` require an explicit server-side `IntegrationAuthorization` issued by `create_integration_authorization(...)`.
- A calculated `RefundProposal` alone does not authorize refund execution.

## 8. Replacement Path & Limitations

- **Replacement Path:** Implement `PaymentProvider` / `ShippingProvider` for real gateways (e.g., Stripe/Razorpay, Shiprocket/FedEx) and inject them into `PaymentIntegrationGateway` / `ShippingIntegrationGateway` without changing business services.
- **Limitations:** Idempotency and mock state are currently stored in-process (`InMemoryIdempotencyStore`) and reset on process restart; database-backed idempotency tables and human-approval orchestration belong to T6.

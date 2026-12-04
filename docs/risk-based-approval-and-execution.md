# ResolveAI Risk-Based Human Approval & Safe Execution (T8)

## 1. Overview

T8 adds deterministic risk classification, configuration-driven approval policies, persistent PostgreSQL human-approval records, single-use server-side execution authorizations, idempotent safe execution through T5 mock gateways, outcome verification, and an append-only audit trail integrated into the LangGraph workflow.

## 2. Risk Model & Configurable Thresholds

Configured in `app/core/config.py` (integer minor units):
- `AUTO_REFUND_MAX_MINOR = 50000` (default)
- `MANDATORY_APPROVAL_REFUND_MINOR = 200000` (default)
- `ALLOWED_AUTO_RESOLUTION_TYPES = ["refund"]` (replacements, cancellations, and policy exceptions require human approval)
- `APPROVAL_EXPIRY_HOURS = 24`
- `ENFORCE_REVIEWER_SEPARATION_OF_DUTIES = True`

`RiskAssessmentService` (`app/services/risk_assessment_service.py`) classifies proposals deterministically into `LOW`, `MEDIUM`, or `HIGH`, independent of LLM risk labels, failing closed on invalid/missing configuration.

## 3. Approval Persistence & Reviewer Security

- `ApprovalRequest` (`approval_requests` table) binds `approval_id`, `workflow_id`, `customer_id`, `proposal_fingerprint` (canonical SHA-256), `resolution_type`, `amount_minor`, `currency`, `risk_level`, `status` (`pending`, `approved`, `rejected`, `expired`, `cancelled`), `requester_id`, `reviewer_id`, `decided_at`, `expires_at`, and `consumed_at`.
- `HumanApprovalService` (`app/services/human_approval_service.py`) requires `TrustedReviewerContext` (constructed only by `create_trusted_reviewer_context()`), checks separation of duties, validates expiry, uses `hmac.compare_digest` for fingerprint matching, and rejects reuse across proposals, customers, or workflows.

## 4. Execution Authorization, Idempotency & Verification

- `ExecutionAuthorization` (`app/integrations/execution_authorization.py`) is a single-use, time-bounded capability issued only by `issue_execution_authorization()` and never serialized into LangGraph checkpoints.
- `SafeExecutionService` (`app/services/safe_execution_service.py`) revalidates `RefundCalculationService.propose_refund()` immediately before execution and derives deterministic idempotency keys (`wf:{workflow_id}:{action_type}:{fingerprint[:16]}`).
- `OutcomeVerificationService` (`app/services/outcome_verification_service.py`) maps provider status to `SUCCEEDED`, `PENDING`, `FAILED`, or `UNKNOWN` (timeouts and provider outages map to `UNKNOWN`, never confirmed success or definite failure).

## 5. Append-Only Audit Trail & LangGraph Integration

- `AuditService` (`app/services/audit_service.py`) persists immutable `AuditEvent` rows (`audit_events` table) with no update or delete methods.
- `SupportWorkflowService` routes `LOW`-risk automated proposals through `risk_assessment_node` → `execution_node` → `verification_node`, and pauses `MEDIUM`/`HIGH`-risk proposals after `approval_request_node` until `approve_workflow_and_resume()` or `reject_workflow()` is called by an authenticated reviewer.

## 6. Known Limitations

- Execution uses simulated T5 `MockPaymentProvider` and `MockShippingProvider` (no real money or shipments).
- Reviewer authentication middleware and customer-facing HTTP/UI endpoints belong to T10.

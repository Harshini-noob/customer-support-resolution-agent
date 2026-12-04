# ResolveAI Controlled Return Eligibility Tool (T5.3)

## 1. Purpose

`check_return_eligibility` (`app/tools/return_eligibility_tools.py`) exposes ResolveAI's deterministic T3 `ReturnEligibilityService` through the controlled `ToolRegistry`.

It is a **read-only, internal application capability** that evaluates whether a customer-owned order is eligible for a return. It **does not** create return records, modify order or return statuses, or authorize/execute refunds.

## 2. Input & Output Contracts

### Input Schema (`CheckReturnEligibilityInput`, `extra="forbid"`)
- `customer_id`: Required positive integer (booleans rejected).
- `order_id`: Required positive integer (booleans rejected).

No authentication context fields or `evaluated_at` overrides are permitted in the input schema.

### Output Schema (`ToolResult[ReturnEligibilityOutput]`)
- `tool_name`: `"check_return_eligibility"`
- `status`: `ToolStatus.SUCCESS`, `ToolStatus.NOT_FOUND`, `ToolStatus.INVALID_INPUT`, `ToolStatus.ACCESS_DENIED`, or `ToolStatus.INTERNAL_ERROR`.
- `data`: `ReturnEligibilityOutput` (present on `ToolStatus.SUCCESS` for both eligible and ineligible outcomes):
  - `customer_id`, `order_id`
  - `eligible` (`bool`)
  - `reason_code` (`ReturnEligibilityReasonCode`: `eligible`, `order_not_delivered`, `delivery_timestamp_missing`, `invalid_delivery_timestamp`, `return_window_expired`, `existing_active_return`, `return_already_completed`)
  - `explanation` (`str`)
  - `delivered_at`, `return_window_days`, `days_since_delivery`, `existing_return_status`, `evaluated_at`
- `error`: `ToolError(code, message)` on `NOT_FOUND`, `INVALID_INPUT`, `ACCESS_DENIED`, or `INTERNAL_ERROR`.

An **ineligible** return evaluation returns `ToolStatus.SUCCESS` with `data.eligible == False` and the deterministic `reason_code`.

## 3. Trusted Context Requirements

- `check_return_eligibility` sets `requires_customer_context=True`.
- Every invocation through `ToolRegistry` requires a verified `TrustedCustomerContext` created via `create_trusted_customer_context()`, and `context.customer_id` must match `input.customer_id`.
- Missing, unauthenticated, forged, or mismatched contexts are rejected with `ToolStatus.ACCESS_DENIED`.

## 4. Policy Evidence Retrieval vs. Deterministic Eligibility

- **`retrieve_policy_evidence` (T5.2):** Semantic search over published policy text for citations and context. It never decides whether a specific order qualifies for a return.
- **`check_return_eligibility` (T5.3):** Authoritative deterministic evaluation backed by T3 `ReturnEligibilityService` (30-day UTC calendar window inclusive of day 30, day 31 expired, delivery timestamp checks, and active/completed/rejected return checks).

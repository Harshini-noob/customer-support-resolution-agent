# ResolveAI Payment & Refund Proposal Tools (T5.4)

## 1. Overview

`app/tools/payment_tools.py` exposes ResolveAI's T3 `PaymentService` and `RefundCalculationService` through the controlled `ToolRegistry`:

- `get_payment_summary` — Read-only payment history and remaining refundable balance lookup.
- `calculate_refund_proposal` — Read-only deterministic refund proposal calculation with FIFO payment allocation.

> **Important Financial Boundary:** Neither tool moves money, calls a payment provider, creates refund records, or modifies `Payment` / `Order` records. `calculate_refund_proposal` always returns `executed=False` and `approved=False`.

## 2. Tool Contracts

### `get_payment_summary`
- **Input (`GetPaymentSummaryInput`, `extra="forbid"`):** `customer_id` (`PositiveInt`), `order_id` (`PositiveInt`).
- **Output (`ToolResult[PaymentSummaryOutput]`):** `customer_id`, `order_id`, `currency`, `total_captured_minor`, `total_refunded_minor`, `total_remaining_refundable_minor`, and `payments` (`payment_id`, `provider_reference`, `status`, `amount_minor`, `refunded_amount_minor`, `remaining_refundable_minor`, `currency`).
- **Data Minimization:** No card numbers, CVVs, credentials, or sensitive provider tokens are stored or exposed.

### `calculate_refund_proposal`
- **Input (`CalculateRefundProposalInput`, `extra="forbid"`):** `customer_id` (`PositiveInt`), `order_id` (`PositiveInt`), `selected_items` (`list[ToolRefundItemRequest]`, 1–100 items of `order_item_id` and `quantity`).
- **Output (`ToolResult[RefundProposalOutput]`):** `customer_id`, `order_id`, `selected_items`, `item_subtotal_minor`, `proposed_refund_minor`, `currency`, `payment_allocation` (FIFO across captured/partially refunded payments), `eligibility_result`, `reason`, `proposal_status`, `executed=False`, `approved=False`.
- **Validation & Business Rules:** Ineligible orders, zero/excess quantities, or amounts exceeding `total_remaining_refundable_minor` return `ToolStatus.INVALID_INPUT` (`data=None`) and are never presented as valid proposals.

## 3. Trusted Identity & Financial Safeguards

- Both tools set `requires_customer_context=True` and require a verified `TrustedCustomerContext` matching `input.customer_id`.
- All monetary values use integer minor units (`*_minor`), with no floating-point arithmetic.
- **Known Financial Limitations (from T3):** Separate tax, shipping, discount, and restocking-fee breakdowns are not modeled in the current `orders`/`order_items` schema; `PaymentSummary` does not expose `created_at` timestamps in the T3 schema.

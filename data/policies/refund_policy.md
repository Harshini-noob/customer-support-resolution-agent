---
policy_id: POL-REF-001
title: Payment Verification and Refund Calculation Policy
category: refund
version: 1.0.0
status: published
effective_from: 2026-01-01T00:00:00Z
---

# Payment Verification and Refund Calculation Policy

## 1. Minor-Unit Accounting
All monetary calculations are performed in integer minor units (paise, `INR`) without floating-point rounding.

## 2. Refundable Balance
- Only `captured` and `partially_refunded` payments contribute to the remaining refundable balance (`amount_minor - refunded_amount_minor`).
- `failed`, `pending`, `authorized`, and fully `refunded` payments have zero remaining refundable balance.
- Cumulative refunds on any payment must never exceed its original captured `amount_minor`.

## 3. Allocation & Approval
- Item refunds are calculated strictly from `requested_quantity * unit_price_minor`.
- Refunds are allocated chronologically (FIFO) across verified captured payments.
- All refund proposals require explicit human approval before external payment execution.

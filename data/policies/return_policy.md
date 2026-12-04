---
policy_id: POL-RET-001
title: Standard Electronics Return Policy
category: return
version: 1.0.0
status: published
effective_from: 2026-01-01T00:00:00Z
---

# Standard Electronics Return Policy

## 1. Eligibility Window
Customers may request a return within **30 calendar days** from the recorded UTC delivery date (`Order.delivered_at`) for eligible electronics purchases.

## 2. Mandatory Conditions
- The order must have status `delivered` and a valid recorded `delivered_at` timestamp.
- Orders missing a delivery timestamp or not yet delivered are ineligible for automated return approval.
- Only one active return (`requested`, `approved`, `in_transit`, `received`) may exist per order at a time.
- Orders with a `completed` return are ineligible for duplicate return requests.

## 3. Exceptions
Return requests submitted outside the 30-day window or involving special circumstances require human supervisor review and are never auto-approved.

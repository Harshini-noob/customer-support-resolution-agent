# ResolveAI Business Services (T3)

## 1. Overview
The business service layer (`app/services/`) coordinates domain repositories, enforces ownership and business rules, and owns database transaction boundaries. All services are synchronous, typed, decoupled from FastAPI HTTP primitives, and free of LLM/agent orchestration.

## 2. Services Implemented

| Service | File | Responsibility | Repositories Used |
| --- | --- | --- | --- |
| `InvestigationService` | `app/services/investigation_service.py` | Read-only order investigation and paginated customer order history | `CustomerRepository`, `OrderRepository` |
| `ReturnEligibilityService` | `app/services/return_eligibility_service.py` | Deterministic UTC return-window & return-state eligibility evaluation | `CustomerRepository`, `OrderRepository`, `ReturnRepository` |
| `PaymentService` | `app/services/payment_service.py` | Read-only payment attempt verification and remaining refundable balance calculation | `CustomerRepository`, `OrderRepository`, `PaymentRepository` |
| `RefundCalculationService` | `app/services/refund_calculation_service.py` | Read-only minor-unit refund proposal and FIFO payment allocation | `CustomerRepository`, `OrderRepository`, plus `ReturnEligibilityService` & `PaymentService` |
| `TicketLifecycleService` | `app/services/ticket_service.py` | Customer-scoped ticket creation, retrieval, listing, and controlled status transitions | `CustomerRepository`, `OrderRepository`, `TicketRepository` |

## 3. Dependencies & Transaction Boundaries
- Services receive a `RepositoryBundle` (built via `create_repository_bundle(session)` or `Depends(get_repository_bundle)` reusing `get_db()`).
- Repositories never call `session.commit()`; they only `flush()`.
- `BaseService.transaction()` manages commit/rollback for write operations (`TicketLifecycleService.create_ticket`, `update_ticket_status`) and translates raw `SQLAlchemyError`s into `DatabaseOperationError`.
- Read-only services (`InvestigationService`, `ReturnEligibilityService`, `PaymentService`, `RefundCalculationService`) never mutate records or commit writes.

## 4. Security & Ownership Enforcement
- Authenticated `customer_id` must be supplied by the trusted application boundary, never from LLM-generated arguments.
- Order and ticket lookups enforce `customer_id` directly inside PostgreSQL `WHERE` clauses (`get_by_id_for_customer`, `get_order_with_details`, `get_ticket_with_order`, `update_status_for_customer`).
- Cross-customer access attempts raise `ResourceNotFoundError` without revealing resource existence.
- `TicketLifecycleService.update_ticket_status` defaults to `TicketActor.CUSTOMER`, blocking customer transitions to `awaiting_approval`, `resolved`, or `closed`.

## 5. Return Eligibility & Refund Calculation Rules
- **Return Eligibility:** Configurable `RETURN_WINDOW_DAYS` (default `30` UTC calendar days, inclusive of day 30). Requires `Order.status == DELIVERED`, non-null `Order.delivered_at <= evaluated_at`, no active return (`requested`, `approved`, `in_transit`, `received`), and no `completed` return.
- **Refund Calculation:** Uses integer minor units (paise) only (`requested_quantity * unit_price_minor`), checks eligibility and currency consistency, excludes `failed`/`pending`/`authorized` payments, tracks cumulative `Payment.refunded_amount_minor`, and allocates refunds FIFO across captured/partially refunded payments. Proposals are always marked `executed=False, approved=False`.
- **Limitations:** Separate tax, shipping, discount, and restocking-fee breakdowns are not stored in the current `orders`/`order_items` schema and are therefore not modeled in refund calculations.

## 6. Ticket Lifecycle
- `open` → `in_progress` (internal)
- `in_progress` → `awaiting_approval`, `resolved` (internal)
- `awaiting_approval` → `in_progress`, `resolved` (internal; never treated as `resolved`)
- `resolved` → `closed` (internal), `in_progress` (requires `allow_reopen=True`)
- `closed` → terminal (no transitions)

## 7. Integrated Support Workflow Example
1. `InvestigationService.investigate_order(customer_id, order_id)` gathers customer, order, items, payments, returns, and tickets.
2. `TicketLifecycleService.create_ticket(customer_id, TicketCategory.DAMAGED_ITEM, summary, order_id=order_id)` opens a support ticket.
3. `RefundCalculationService.propose_refund(customer_id, order_id, selected_items)` verifies eligibility and payment balances and produces an unapproved, non-executed `RefundProposal`.
4. Internal workflow transitions the ticket `open` → `in_progress` → `awaiting_approval` via `TicketLifecycleService.update_ticket_status(..., actor=TicketActor.INTERNAL)` pending human approval in a future phase.

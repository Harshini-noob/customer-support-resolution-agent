# Ticket Lifecycle & Permissions

## 1. Overview
`TicketLifecycleService` (`app/services/ticket_service.py`) manages customer-scoped ticket creation, retrieval, listing, and controlled status transitions.

## 2. Allowed Status Transition Matrix
| Current Status | Permitted Target Statuses | Notes |
| --- | --- | --- |
| `open` | `in_progress` | Internal workflow only |
| `in_progress` | `awaiting_approval`, `resolved` | Internal workflow only |
| `awaiting_approval` | `in_progress`, `resolved` | Internal workflow only; `awaiting_approval` is never treated as `resolved` |
| `resolved` | `closed`, `in_progress` | `in_progress` requires explicit `allow_reopen=True` |
| `closed` | *(none)* | Terminal state; all transitions rejected |

## 3. Customer vs. Internal Permissions
- **`TicketActor.INTERNAL`:** Trusted application/workflow boundary. May execute all transitions permitted by the matrix above.
- **`TicketActor.CUSTOMER`:** Default safe actor. Customers cannot transition tickets into `awaiting_approval`, `resolved`, or `closed`, nor drive internal workflow transitions (`open -> in_progress`, etc.). Customer-initiated reopening (`resolved -> in_progress`) requires explicit `allow_reopen=True`.
- Actor context must come from a trusted application boundary, never from LLM-generated arguments.

## 4. Ownership & Transaction Ownership
- `TicketRepository.get_by_id_for_customer`, `get_ticket_with_order`, `list_by_customer`, and `update_status_for_customer` enforce `customer_id` directly inside PostgreSQL `WHERE` clauses.
- `TicketRepository.update_status` (unscoped) is reserved strictly for internal/admin use.
- `TicketLifecycleService` wraps writes in `BaseService.transaction()`, committing on success and rolling back on any validation, business-rule, or database error.
- Retrying an identical `create_ticket` call (same `customer_id`, `order_id`, `category`, `summary` while still `open`) returns the existing open ticket rather than creating duplicates.

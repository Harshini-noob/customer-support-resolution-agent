# Repository Transaction Conventions

## 1. Transaction Boundary Ownership
- **Service and API dependency layers own transaction boundaries.**
- The FastAPI `get_db()` dependency in `app/db/session.py` provides a `Session` per request and guarantees `session.close()` in a `finally` block.
- Services (or CLI scripts such as `scripts/seed.py`) are responsible for calling `session.commit()` on success and `session.rollback()` on failure.

## 2. How Repositories Participate in Transactions
- Every repository receives an injected `Session` via `__init__(self, session: Session)`.
- Repositories **must not** call `session.commit()` inside individual repository methods.
- Write methods (`add`, `delete`, `create_ticket`, `update_status`) call `session.flush()` so database constraints (`CHECK`, `UNIQUE`, `FOREIGN KEY`) are validated and primary keys are populated immediately while keeping the outer transaction open.

## 3. Rollback Handling
- If any database error (`SQLAlchemyError` / `IntegrityError`) or domain validation error occurs, repositories do not swallow exceptions.
- The owning service or request handler catches the error (or lets it unwind) and executes `session.rollback()`, reverting all flushed writes across every repository that participated in that unit of work.

## 4. Combining Multiple Repositories in Services
- A service instantiates multiple repositories with the **same** `Session` instance:
  ```python
  customer_repo = CustomerRepository(db)
  order_repo = OrderRepository(db)
  ticket_repo = TicketRepository(db)
  ```
- All reads and writes share one database transaction, ensuring atomic multi-entity updates (for example, creating a ticket and updating a related record together) and consistent read snapshots.

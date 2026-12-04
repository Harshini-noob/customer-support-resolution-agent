# ResolveAI Service Layer Architecture

## 1. Responsibilities of the Service Layer
The service layer (`app/services/`) implements business capabilities by coordinating domain repositories, enforcing business rules and ownership invariants, and managing explicit database transaction boundaries.

Services remain decoupled from FastAPI HTTP primitives (`Request`, `Response`, `HTTPException`) and from LLM/agent orchestration code.

## 2. Repository vs. Service Responsibilities
- **Repositories (`app/repositories/`):**
  - Execute typed, synchronous SQLAlchemy 2.x queries and persistence operations.
  - Enforce database-level customer ownership filters (`customer_id`) in SQL `WHERE` clauses.
  - Flush changes (`session.flush()`) without calling `session.commit()`.
  - Never implement business policies, workflow state machines, or LLM calls.
- **Services (`app/services/`):**
  - Coordinate one or more repositories for a business use case.
  - Validate domain inputs and enforce business rules.
  - Own transaction boundaries (`commit()` / `rollback()`).
  - Translate internal/database failures into safe `ServiceError` exceptions.

## 3. Dependency Injection
Services receive their SQLAlchemy `Session` and repository dependencies through constructor injection, making them straightforward to instantiate in unit tests, integration tests, and FastAPI routes:
- `create_repository_bundle(session)` builds a `RepositoryBundle` containing `CustomerRepository`, `OrderRepository`, `PaymentRepository`, `ReturnRepository`, and `TicketRepository` sharing one `Session`.
- `get_repository_bundle(session=Depends(get_db))` reuses the existing `get_db()` dependency from `app/db/session.py` without creating additional engines, session factories, or global mutable sessions.

## 4. Transaction Ownership
- `BaseService.transaction()` provides an explicit unit-of-work context manager around a `Session`.
- On normal exit, `transaction()` calls `session.commit()`.
- On any exception, `transaction()` calls `session.rollback()` so partial writes across multiple repositories are never left behind.
- Repositories must never call `session.commit()` internally; all multi-repository writes participate in the service's single transaction.

## 5. Exception Handling & Logging
All service-layer failures inherit from `ServiceError` (`app/services/exceptions.py`):
- `ResourceNotFoundError` — requested entity does not exist.
- `OwnershipError` — caller does not own the requested resource.
- `ValidationError` — domain input validation failed.
- `BusinessRuleViolationError` — operation violates a business rule.
- `DatabaseOperationError` — safe wrapper for unexpected `SQLAlchemyError` failures.

`BaseService.transaction()` catches `SQLAlchemyError`, rolls back the transaction, logs only the service name and exception class (never credentials, connection strings, payment details, or unnecessary customer PII), and raises `DatabaseOperationError` so raw SQLAlchemy details are not exposed to API clients.

## 6. Implementing Future Services
```python
from sqlalchemy.orm import Session

from app.repositories import OrderRepository, TicketRepository
from app.services.base import BaseService
from app.services.exceptions import ResourceNotFoundError


class ExampleSupportService(BaseService):
    def __init__(
        self,
        session: Session,
        orders: OrderRepository,
        tickets: TicketRepository,
    ) -> None:
        super().__init__(session)
        self._orders = orders
        self._tickets = tickets

    def attach_ticket(self, *, customer_id: int, order_id: int, summary: str) -> int:
        with self.transaction():
            order = self._orders.get_by_id_for_customer(order_id, customer_id)
            if order is None:
                raise ResourceNotFoundError("Order", order_id)
            ticket = self._tickets.create_ticket(
                customer_id=customer_id,
                order_id=order.id,
                summary=summary,
            )
            return ticket.id
```

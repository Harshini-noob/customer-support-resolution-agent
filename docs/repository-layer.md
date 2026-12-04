# ResolveAI Repository Layer

## 1. Architecture Overview
The repository layer lives in `app/repositories/` and provides synchronous, typed SQLAlchemy 2.x data-access classes built on top of a single shared `BaseRepository[ModelT]`:

- `app/repositories/base.py` — `BaseRepository[ModelT]`, `RecordNotFoundError`
- `app/repositories/customer_repository.py` — `CustomerRepository`
- `app/repositories/order_repository.py` — `OrderRepository`
- `app/repositories/payment_repository.py` — `PaymentRepository`
- `app/repositories/return_repository.py` — `ReturnRepository`
- `app/repositories/ticket_repository.py` — `TicketRepository`

All repositories share the single SQLAlchemy `engine` and `SessionLocal` configured in `app/db/session.py` and never import FastAPI request objects, LLM clients, or agent orchestration code.

## 2. Repository Responsibilities & Available Methods

### `BaseRepository[ModelT]`
- `get_by_id(record_id: int) -> ModelT | None`
- `get_by_id_or_raise(record_id: int) -> ModelT` (raises `RecordNotFoundError`)
- `list(*, offset: int = 0, limit: int = 100) -> list[ModelT]`
- `add(instance: ModelT, *, flush: bool = True) -> ModelT`
- `delete(instance: ModelT, *, flush: bool = True) -> None`
- `validate_pagination(offset: int, limit: int) -> None` (`offset >= 0`, `1 <= limit <= 1000`)

### `CustomerRepository`
- Inherits `BaseRepository[Customer]` (`get_by_id`, `get_by_id_or_raise`, `list`, `add`, `delete`)
- `get_by_email(email: str) -> Customer | None`
- `get_with_orders(customer_id: int) -> Customer | None` (uses `selectinload(Customer.orders)`)

### `OrderRepository`
- Inherits `BaseRepository[Order]`
- `get_by_id_for_customer(order_id: int, customer_id: int) -> Order | None`
- `list_by_customer(customer_id: int, limit: int = 100, offset: int = 0) -> list[Order]`
- `get_order_with_items(order_id: int, customer_id: int) -> Order | None` (uses `selectinload(Order.items)`)
- `get_by_status(customer_id: int, status: OrderStatus, limit: int = 100, offset: int = 0) -> list[Order]`
- `get_order_with_details(order_id: int, customer_id: int) -> Order | None` (uses `joinedload(Order.customer)` and `selectinload` for `items`, `payments`, `returns`, and `tickets`)

### `PaymentRepository`
- Inherits `BaseRepository[Payment]`
- `get_by_provider_reference(provider_reference: str) -> Payment | None`
- `list_by_order(order_id: int) -> list[Payment]`
- `get_latest_for_order(order_id: int) -> Payment | None`
- `list_by_status(order_id: int, status: PaymentStatus) -> list[Payment]`

### `ReturnRepository`
- Inherits `BaseRepository[Return]`
- `list_by_order(order_id: int) -> list[Return]`
- `get_latest_for_order(order_id: int) -> Return | None`
- `list_by_status(order_id: int, status: ReturnStatus) -> list[Return]`
- `list_by_inspection_status(order_id: int, inspection_status: InspectionStatus) -> list[Return]`

### `TicketRepository`
- Inherits `BaseRepository[Ticket]`
- `get_by_id_for_customer(ticket_id: int, customer_id: int) -> Ticket | None`
- `list_by_customer(customer_id: int, limit: int = 100, offset: int = 0) -> list[Ticket]`
- `list_by_order_for_customer(order_id: int, customer_id: int, limit: int = 100, offset: int = 0) -> list[Ticket]`
- `list_by_status(status: TicketStatus, limit: int = 100, offset: int = 0) -> list[Ticket]`
- `list_by_category(category: TicketCategory, limit: int = 100, offset: int = 0) -> list[Ticket]`
- `create_ticket(*, customer_id: int, summary: str, category: TicketCategory = TicketCategory.GENERAL, status: TicketStatus = TicketStatus.OPEN, order_id: int | None = None) -> Ticket`
- `update_status(ticket_id: int, new_status: TicketStatus) -> Ticket`
- `get_ticket_with_order(ticket_id: int, customer_id: int) -> Ticket | None` (uses `selectinload(Ticket.order)`)

## 3. Session Injection & Transaction Ownership
- Repositories receive an active SQLAlchemy `Session` via constructor injection (`__init__(self, session: Session)`).
- Repositories **never** call `session.commit()`. Write methods (`add`, `delete`, `create_ticket`, `update_status`) call `session.flush()` so constraints and primary keys are resolved while keeping the transaction open.
- Services and API dependencies (using `get_db()` from `app/db/session.py`) own `session.commit()`, `session.rollback()`, and `session.close()`.
- See [repository_transaction_conventions.md](file:///d:/customer-support-resolution-agent/docs/repository_transaction_conventions.md) for detailed transaction rules.

## 4. Ownership Enforcement
- Customer-scoped `OrderRepository` and `TicketRepository` methods enforce `customer_id` directly inside the SQL `WHERE` clause rather than fetching globally and filtering in Python.
- `PaymentRepository` and `ReturnRepository` scope queries by `order_id`; services must obtain the verified `Order` for the authenticated `customer_id` (via `OrderRepository.get_by_id_for_customer` or `OrderRepository.get_order_with_details`) before querying payments or returns by `order_id`.
- Unscoped `BaseRepository.get_by_id` / `list` and admin queue filters (`TicketRepository.list_by_status`, `TicketRepository.list_by_category`) are reserved for internal/admin workflows, never unverified customer-facing requests.

## 5. Multi-Repository Service Example
```python
from sqlalchemy.orm import Session

from app.db.models import TicketCategory
from app.repositories import (
    OrderRepository,
    RecordNotFoundError,
    TicketRepository,
)


def open_order_support_ticket(
    session: Session,
    *,
    customer_id: int,
    order_id: int,
    summary: str,
) -> int:
    order_repo = OrderRepository(session)
    ticket_repo = TicketRepository(session)

    try:
        order = order_repo.get_order_with_details(order_id, customer_id)
        if order is None:
            raise RecordNotFoundError("Order", order_id)

        ticket = ticket_repo.create_ticket(
            customer_id=customer_id,
            order_id=order.id,
            category=TicketCategory.ORDER_ISSUE,
            summary=summary,
        )
        session.commit()
        return ticket.id
    except Exception:
        session.rollback()
        raise
```

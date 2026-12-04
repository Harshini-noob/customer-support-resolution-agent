from __future__ import annotations

from sqlalchemy import select

from app.db.models import Ticket
from app.db.models.enums import TicketCategory, TicketStatus
from app.schemas.ticket import (
    TicketActor,
    TicketDetail,
    TicketListResult,
    TicketSummary,
)
from app.services.base import BaseService
from app.services.dependencies import RepositoryBundle
from app.services.exceptions import (
    BusinessRuleViolationError,
    ResourceNotFoundError,
    ValidationError,
)

ALLOWED_TICKET_TRANSITIONS: dict[TicketStatus, frozenset[TicketStatus]] = {
    TicketStatus.OPEN: frozenset({TicketStatus.IN_PROGRESS}),
    TicketStatus.IN_PROGRESS: frozenset(
        {TicketStatus.AWAITING_APPROVAL, TicketStatus.RESOLVED}
    ),
    TicketStatus.AWAITING_APPROVAL: frozenset(
        {TicketStatus.IN_PROGRESS, TicketStatus.RESOLVED}
    ),
    TicketStatus.RESOLVED: frozenset(
        {TicketStatus.CLOSED, TicketStatus.IN_PROGRESS}
    ),
    TicketStatus.CLOSED: frozenset(),
}

INTERNAL_ONLY_TARGET_STATUSES: frozenset[TicketStatus] = frozenset(
    {
        TicketStatus.AWAITING_APPROVAL,
        TicketStatus.RESOLVED,
        TicketStatus.CLOSED,
    }
)


class TicketLifecycleService(BaseService):
    """Service managing customer-scoped ticket creation, retrieval, and lifecycle transitions."""

    def __init__(self, repositories: RepositoryBundle) -> None:
        super().__init__(repositories.session)
        self._repositories = repositories

    def create_ticket(
        self,
        customer_id: int,
        category: TicketCategory,
        summary: str,
        order_id: int | None = None,
    ) -> TicketDetail:
        """Create a customer-owned ticket in OPEN status with optional order association."""
        if customer_id <= 0:
            raise ValidationError("customer_id must be a positive integer.")
        if order_id is not None and order_id <= 0:
            raise ValidationError("order_id must be a positive integer when provided.")
        if not isinstance(category, TicketCategory):
            try:
                category = TicketCategory(category)
            except ValueError as exc:
                raise ValidationError(f"Unknown ticket category: {category!r}.") from exc

        cleaned_summary = summary.strip()
        if not cleaned_summary:
            raise ValidationError("Ticket summary must not be empty.")
        if len(cleaned_summary) > 2000:
            raise ValidationError("Ticket summary must not exceed 2000 characters.")

        with self.transaction():
            customer = self._repositories.customers.get_by_id(customer_id)
            if customer is None:
                raise ResourceNotFoundError("Customer", customer_id)

            if order_id is not None:
                order = self._repositories.orders.get_by_id_for_customer(
                    order_id, customer_id
                )
                if order is None:
                    raise ResourceNotFoundError("Order", order_id)

            # Retry deduplication: return an existing identical OPEN ticket rather than duplicating.
            existing_open = self.session.scalar(
                select(Ticket).where(
                    Ticket.customer_id == customer_id,
                    Ticket.order_id == order_id,
                    Ticket.category == category,
                    Ticket.status == TicketStatus.OPEN,
                    Ticket.summary == cleaned_summary,
                )
            )
            if existing_open is not None:
                loaded = self._repositories.tickets.get_ticket_with_order(
                    existing_open.id, customer_id
                )
                return TicketDetail.model_validate(loaded or existing_open)

            ticket = self._repositories.tickets.create_ticket(
                customer_id=customer_id,
                order_id=order_id,
                category=category,
                status=TicketStatus.OPEN,
                summary=cleaned_summary,
            )
            loaded = self._repositories.tickets.get_ticket_with_order(
                ticket.id, customer_id
            )
            return TicketDetail.model_validate(loaded or ticket)

    def get_ticket(self, customer_id: int, ticket_id: int) -> TicketDetail:
        """Retrieve a customer-owned ticket, enforcing ownership in the DB query."""
        if customer_id <= 0:
            raise ValidationError("customer_id must be a positive integer.")
        if ticket_id <= 0:
            raise ValidationError("ticket_id must be a positive integer.")

        ticket = self._repositories.tickets.get_ticket_with_order(
            ticket_id, customer_id
        )
        if ticket is None:
            raise ResourceNotFoundError("Ticket", ticket_id)
        return TicketDetail.model_validate(ticket)

    def list_customer_tickets(
        self,
        customer_id: int,
        *,
        limit: int = 50,
        offset: int = 0,
        status: TicketStatus | None = None,
        category: TicketCategory | None = None,
    ) -> TicketListResult:
        """List paginated tickets belonging to an authenticated customer."""
        if customer_id <= 0:
            raise ValidationError("customer_id must be a positive integer.")
        if offset < 0:
            raise ValidationError("offset must be non-negative.")
        if limit < 1 or limit > 1000:
            raise ValidationError("limit must be between 1 and 1000.")

        customer = self._repositories.customers.get_by_id(customer_id)
        if customer is None:
            raise ResourceNotFoundError("Customer", customer_id)

        tickets = self._repositories.tickets.list_by_customer(
            customer_id,
            limit=limit,
            offset=offset,
            status=status,
            category=category,
        )
        return TicketListResult(
            customer_id=customer_id,
            tickets=[TicketSummary.model_validate(t) for t in tickets],
            limit=limit,
            offset=offset,
        )

    def update_ticket_status(
        self,
        customer_id: int,
        ticket_id: int,
        new_status: TicketStatus,
        *,
        actor: TicketActor = TicketActor.CUSTOMER,
        allow_reopen: bool = False,
    ) -> TicketSummary:
        """Transition a ticket's status according to the lifecycle matrix and actor boundary."""
        if customer_id <= 0:
            raise ValidationError("customer_id must be a positive integer.")
        if ticket_id <= 0:
            raise ValidationError("ticket_id must be a positive integer.")

        if not isinstance(new_status, TicketStatus):
            try:
                new_status = TicketStatus(new_status)
            except ValueError as exc:
                raise ValidationError(f"Unknown ticket status: {new_status!r}.") from exc

        with self.transaction():
            ticket = self._repositories.tickets.get_by_id_for_customer(
                ticket_id, customer_id
            )
            if ticket is None:
                raise ResourceNotFoundError("Ticket", ticket_id)

            if actor == TicketActor.CUSTOMER:
                if new_status in INTERNAL_ONLY_TARGET_STATUSES:
                    raise BusinessRuleViolationError(
                        f"Customers cannot transition a ticket to '{new_status.value}'."
                    )
                if not (
                    ticket.status == TicketStatus.RESOLVED
                    and new_status == TicketStatus.IN_PROGRESS
                    and allow_reopen
                ):
                    raise BusinessRuleViolationError(
                        "Customers cannot perform internal workflow status transitions."
                    )

            if ticket.status == TicketStatus.CLOSED:
                raise BusinessRuleViolationError(
                    "Closed tickets are terminal and cannot be modified."
                )

            allowed_targets = ALLOWED_TICKET_TRANSITIONS[ticket.status]
            if new_status not in allowed_targets:
                raise BusinessRuleViolationError(
                    f"Transition from '{ticket.status.value}' to '{new_status.value}' is not permitted."
                )

            if (
                ticket.status == TicketStatus.RESOLVED
                and new_status == TicketStatus.IN_PROGRESS
                and not allow_reopen
            ):
                raise BusinessRuleViolationError(
                    "Reopening a resolved ticket requires explicit allow_reopen=True."
                )

            updated = self._repositories.tickets.update_status_for_customer(
                ticket.id, customer_id, new_status
            )
            return TicketSummary.model_validate(updated)

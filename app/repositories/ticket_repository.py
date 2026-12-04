from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db.models import Ticket, TicketCategory, TicketStatus
from app.repositories.base import BaseRepository


class TicketRepository(BaseRepository[Ticket]):
    """Repository for Ticket persistence and customer-scoped queries."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, Ticket)

    def get_by_id_for_customer(
        self, ticket_id: int, customer_id: int
    ) -> Ticket | None:
        """Return a ticket only if it belongs to the specified customer."""
        stmt = select(Ticket).where(
            Ticket.id == ticket_id,
            Ticket.customer_id == customer_id,
        )
        return self.session.scalar(stmt)

    def list_by_customer(
        self,
        customer_id: int,
        limit: int = 100,
        offset: int = 0,
        *,
        status: TicketStatus | None = None,
        category: TicketCategory | None = None,
    ) -> list[Ticket]:
        """Return a paginated list of tickets belonging to a customer."""
        self.validate_pagination(offset, limit)
        stmt = select(Ticket).where(Ticket.customer_id == customer_id)
        if status is not None:
            stmt = stmt.where(Ticket.status == status)
        if category is not None:
            stmt = stmt.where(Ticket.category == category)
        stmt = stmt.order_by(Ticket.id).offset(offset).limit(limit)
        return list(self.session.scalars(stmt).all())

    def list_by_order_for_customer(
        self,
        order_id: int,
        customer_id: int,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Ticket]:
        """Return paginated tickets for an order, enforcing customer ownership."""
        self.validate_pagination(offset, limit)
        stmt = (
            select(Ticket)
            .where(
                Ticket.order_id == order_id,
                Ticket.customer_id == customer_id,
            )
            .order_by(Ticket.id)
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def list_by_status(
        self, status: TicketStatus, limit: int = 100, offset: int = 0
    ) -> list[Ticket]:
        """Return a paginated list of tickets filtered by TicketStatus."""
        self.validate_pagination(offset, limit)
        stmt = (
            select(Ticket)
            .where(Ticket.status == status)
            .order_by(Ticket.id)
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def list_by_category(
        self, category: TicketCategory, limit: int = 100, offset: int = 0
    ) -> list[Ticket]:
        """Return a paginated list of tickets filtered by TicketCategory."""
        self.validate_pagination(offset, limit)
        stmt = (
            select(Ticket)
            .where(Ticket.category == category)
            .order_by(Ticket.id)
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def create_ticket(
        self,
        *,
        customer_id: int,
        summary: str,
        category: TicketCategory = TicketCategory.GENERAL,
        status: TicketStatus = TicketStatus.OPEN,
        order_id: int | None = None,
    ) -> Ticket:
        """Create and flush a new Ticket without committing the transaction."""
        if customer_id <= 0:
            raise ValueError("customer_id must be a positive integer.")
        if order_id is not None and order_id <= 0:
            raise ValueError("order_id must be a positive integer when provided.")

        cleaned_summary = summary.strip()
        if not cleaned_summary:
            raise ValueError("summary must not be empty.")

        ticket = Ticket(
            customer_id=customer_id,
            order_id=order_id,
            category=category,
            status=status,
            summary=cleaned_summary,
        )
        return self.add(ticket)

    def update_status(self, ticket_id: int, new_status: TicketStatus) -> Ticket:
        """Internal/admin-only status update without customer scoping; do not expose to customer workflows."""
        ticket = self.get_by_id_or_raise(ticket_id)
        ticket.status = new_status
        self.session.flush()
        return ticket

    def update_status_for_customer(
        self, ticket_id: int, customer_id: int, new_status: TicketStatus
    ) -> Ticket:
        """Update a ticket's status while enforcing customer ownership in the DB query."""
        ticket = self.get_by_id_for_customer(ticket_id, customer_id)
        if ticket is None:
            from app.repositories.base import RecordNotFoundError

            raise RecordNotFoundError("Ticket", ticket_id)
        ticket.status = new_status
        self.session.flush()
        return ticket

    def get_ticket_with_order(
        self, ticket_id: int, customer_id: int
    ) -> Ticket | None:
        """Return a ticket with its optional order eagerly loaded, enforcing ownership."""
        stmt = (
            select(Ticket)
            .options(selectinload(Ticket.order))
            .where(
                Ticket.id == ticket_id,
                Ticket.customer_id == customer_id,
            )
        )
        return self.session.scalar(stmt)

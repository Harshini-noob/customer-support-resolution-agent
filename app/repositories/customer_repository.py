from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.db.models import Customer
from app.repositories.base import BaseRepository


class CustomerRepository(BaseRepository[Customer]):
    """Repository for Customer persistence and lookup operations."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, Customer)

    def get_by_email(self, email: str) -> Customer | None:
        """Return a customer by unique email address, or None if not found."""
        stmt = select(Customer).where(Customer.email == email)
        return self.session.scalar(stmt)

    def get_with_orders(self, customer_id: int) -> Customer | None:
        """Return a customer with their orders eagerly loaded."""
        stmt = (
            select(Customer)
            .options(selectinload(Customer.orders))
            .where(Customer.id == customer_id)
        )
        return self.session.scalar(stmt)

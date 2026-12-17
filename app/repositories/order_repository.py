from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload, selectinload

from app.db.models import Order, OrderStatus
from app.repositories.base import BaseRepository


class OrderRepository(BaseRepository[Order]):
    """Repository for Order queries with database-enforced customer ownership."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, Order)

    def get_by_id_for_customer(
        self, order_id: int, customer_id: int
    ) -> Order | None:
        """Return an order only if it belongs to the specified customer."""
        stmt = select(Order).where(
            Order.id == order_id,
            Order.customer_id == customer_id,
        )
        return self.session.scalar(stmt)

    def list_by_customer(
        self, customer_id: int, limit: int = 100, offset: int = 0
    ) -> list[Order]:
        """Return a paginated list of orders belonging to a customer."""
        self.validate_pagination(offset, limit)
        stmt = (
            select(Order)
            .options(selectinload(Order.items))
            .where(Order.customer_id == customer_id)
            .order_by(Order.created_at.desc(), Order.id.desc())
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def get_order_with_details(
        self, order_id: int, customer_id: int
    ) -> Order | None:
        """Return an order with customer, items, payments, returns, and tickets eagerly loaded."""
        stmt = (
            select(Order)
            .options(
                joinedload(Order.customer),
                selectinload(Order.items),
                selectinload(Order.payments),
                selectinload(Order.returns),
                selectinload(Order.tickets),
            )
            .where(
                Order.id == order_id,
                Order.customer_id == customer_id,
            )
        )
        return self.session.scalar(stmt)

    def get_order_with_items(
        self, order_id: int, customer_id: int
    ) -> Order | None:
        """Return an order with items eagerly loaded, enforcing customer ownership."""
        stmt = (
            select(Order)
            .options(selectinload(Order.items))
            .where(
                Order.id == order_id,
                Order.customer_id == customer_id,
            )
        )
        return self.session.scalar(stmt)

    def get_by_status(
        self,
        customer_id: int,
        status: OrderStatus,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Order]:
        """Return a paginated list of a customer's orders filtered by status."""
        self.validate_pagination(offset, limit)
        stmt = (
            select(Order)
            .where(
                Order.customer_id == customer_id,
                Order.status == status,
            )
            .order_by(Order.id)
            .offset(offset)
            .limit(limit)
        )
        return list(self.session.scalars(stmt).all())

    def get_order_with_details(
        self, order_id: int, customer_id: int
    ) -> Order | None:
        """Return an order with customer, items, payments, returns, and tickets eagerly loaded."""
        stmt = (
            select(Order)
            .options(
                joinedload(Order.customer),
                selectinload(Order.items),
                selectinload(Order.payments),
                selectinload(Order.returns),
                selectinload(Order.tickets),
            )
            .where(
                Order.id == order_id,
                Order.customer_id == customer_id,
            )
        )
        return self.session.scalar(stmt)

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Payment, PaymentStatus
from app.repositories.base import BaseRepository


class PaymentRepository(BaseRepository[Payment]):
    """Read and persistence repository for Payment records."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, Payment)

    def get_by_provider_reference(self, provider_reference: str) -> Payment | None:
        """Return a payment by its unique provider reference, or None if not found."""
        stmt = select(Payment).where(Payment.provider_reference == provider_reference)
        return self.session.scalar(stmt)

    def list_by_order(self, order_id: int) -> list[Payment]:
        """Return all payment attempts for an order in chronological order."""
        stmt = (
            select(Payment)
            .where(Payment.order_id == order_id)
            .order_by(Payment.created_at.asc(), Payment.id.asc())
        )
        return list(self.session.scalars(stmt).all())

    def get_latest_for_order(self, order_id: int) -> Payment | None:
        """Return the most recent payment attempt for an order, or None if none exist."""
        stmt = (
            select(Payment)
            .where(Payment.order_id == order_id)
            .order_by(Payment.created_at.desc(), Payment.id.desc())
            .limit(1)
        )
        return self.session.scalar(stmt)

    def list_by_status(
        self, order_id: int, status: PaymentStatus
    ) -> list[Payment]:
        """Return payment attempts for an order filtered by PaymentStatus."""
        stmt = (
            select(Payment)
            .where(
                Payment.order_id == order_id,
                Payment.status == status,
            )
            .order_by(Payment.created_at.asc(), Payment.id.asc())
        )
        return list(self.session.scalars(stmt).all())

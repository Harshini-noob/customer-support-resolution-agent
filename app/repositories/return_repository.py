from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import InspectionStatus, Return, ReturnStatus
from app.repositories.base import BaseRepository


class ReturnRepository(BaseRepository[Return]):
    """Read and persistence repository for Return records."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, Return)

    def list_by_order(self, order_id: int) -> list[Return]:
        """Return all return records for an order in chronological order."""
        stmt = (
            select(Return)
            .where(Return.order_id == order_id)
            .order_by(Return.created_at.asc(), Return.id.asc())
        )
        return list(self.session.scalars(stmt).all())

    def get_latest_for_order(self, order_id: int) -> Return | None:
        """Return the most recent return record for an order, or None if none exist."""
        stmt = (
            select(Return)
            .where(Return.order_id == order_id)
            .order_by(Return.created_at.desc(), Return.id.desc())
            .limit(1)
        )
        return self.session.scalar(stmt)

    def list_by_status(self, order_id: int, status: ReturnStatus) -> list[Return]:
        """Return return records for an order filtered by ReturnStatus."""
        stmt = (
            select(Return)
            .where(
                Return.order_id == order_id,
                Return.status == status,
            )
            .order_by(Return.created_at.asc(), Return.id.asc())
        )
        return list(self.session.scalars(stmt).all())

    def list_by_inspection_status(
        self, order_id: int, inspection_status: InspectionStatus
    ) -> list[Return]:
        """Return return records for an order filtered by InspectionStatus."""
        stmt = (
            select(Return)
            .where(
                Return.order_id == order_id,
                Return.inspection_status == inspection_status,
            )
            .order_by(Return.created_at.asc(), Return.id.asc())
        )
        return list(self.session.scalars(stmt).all())

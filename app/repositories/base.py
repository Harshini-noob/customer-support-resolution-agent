from __future__ import annotations

from typing import Generic, TypeVar

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.base import Base

ModelT = TypeVar("ModelT", bound=Base)


class RecordNotFoundError(Exception):
    """Raised when a requested database record does not exist."""

    def __init__(self, model_name: str, record_id: object) -> None:
        self.model_name = model_name
        self.record_id = record_id
        super().__init__(f"{model_name} with id={record_id!r} was not found.")


class BaseRepository(Generic[ModelT]):
    """Reusable synchronous SQLAlchemy 2.x repository base."""

    def __init__(self, session: Session, model: type[ModelT]) -> None:
        self.session = session
        self.model = model

    def get_by_id(self, record_id: int) -> ModelT | None:
        """Return a record by primary key, or None if not found."""
        return self.session.get(self.model, record_id)

    def get_by_id_or_raise(self, record_id: int) -> ModelT:
        """Return a record by primary key, raising RecordNotFoundError if missing."""
        record = self.get_by_id(record_id)
        if record is None:
            raise RecordNotFoundError(self.model.__name__, record_id)
        return record

    @staticmethod
    def validate_pagination(offset: int, limit: int) -> None:
        """Validate pagination bounds."""
        if offset < 0:
            raise ValueError("offset must be non-negative.")
        if limit < 1 or limit > 1000:
            raise ValueError("limit must be between 1 and 1000.")

    def list(self, *, offset: int = 0, limit: int = 100) -> list[ModelT]:
        """Return a deterministically ordered, paginated list of records."""
        self.validate_pagination(offset, limit)

        stmt = select(self.model)
        if hasattr(self.model, "id"):
            stmt = stmt.order_by(getattr(self.model, "id"))
        stmt = stmt.offset(offset).limit(limit)
        return list(self.session.scalars(stmt).all())

    def add(self, instance: ModelT, *, flush: bool = True) -> ModelT:
        """Stage a model instance in the session without committing the transaction."""
        self.session.add(instance)
        if flush:
            self.session.flush()
        return instance

    def delete(self, instance: ModelT, *, flush: bool = True) -> None:
        """Mark a model instance for deletion without committing the transaction."""
        self.session.delete(instance)
        if flush:
            self.session.flush()

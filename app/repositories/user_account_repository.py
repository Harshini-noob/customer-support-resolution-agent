from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import UserAccount
from app.repositories.base import BaseRepository


def normalize_login_email(email: str) -> str:
    """Normalize an email login identifier to lowercase with surrounding whitespace removed."""
    return email.strip().lower()


class UserAccountRepository(BaseRepository[UserAccount]):
    """Repository for UserAccount persistence and lookup operations."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, UserAccount)

    def get_by_email(self, email: str) -> UserAccount | None:
        """Return a user account by normalized email, or None if not found."""
        normalized = normalize_login_email(email)
        if not normalized:
            return None
        stmt = select(UserAccount).where(UserAccount.email == normalized)
        return self.session.scalar(stmt)

    def get_by_customer_id(self, customer_id: int) -> UserAccount | None:
        """Return a user account mapped to a customer_id, or None if not found."""
        stmt = select(UserAccount).where(UserAccount.customer_id == customer_id)
        return self.session.scalar(stmt)

    def get_by_reviewer_id(self, reviewer_id: str) -> UserAccount | None:
        """Return a user account mapped to a reviewer_id, or None if not found."""
        stmt = select(UserAccount).where(UserAccount.reviewer_id == reviewer_id.strip())
        return self.session.scalar(stmt)

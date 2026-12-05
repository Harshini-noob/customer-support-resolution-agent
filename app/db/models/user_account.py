from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Enum as SQLEnum,
    ForeignKey,
    String,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.db.models.enums import AccountRole, enum_values

if TYPE_CHECKING:
    from app.db.models.customer import Customer


class UserAccount(Base):
    """Persistent authentication account for CUSTOMER and REVIEWER principals."""

    __tablename__ = "user_accounts"
    __table_args__ = (
        CheckConstraint(
            "(role = 'customer' AND customer_id IS NOT NULL AND reviewer_id IS NULL) "
            "OR (role = 'reviewer' AND reviewer_id IS NOT NULL AND customer_id IS NULL)",
            name="role_identity_invariant",
        ),
        CheckConstraint("email = lower(email)", name="email_lowercase"),
        CheckConstraint("length(trim(email)) > 0", name="email_non_empty"),
        CheckConstraint("length(password_hash) > 0", name="password_hash_non_empty"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    email: Mapped[str] = mapped_column(
        String(320), nullable=False, unique=True, index=True
    )
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[AccountRole] = mapped_column(
        SQLEnum(
            AccountRole,
            name="account_role",
            native_enum=False,
            create_constraint=True,
            length=32,
            values_callable=enum_values,
        ),
        nullable=False,
        index=True,
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, server_default=text("true")
    )
    customer_id: Mapped[int | None] = mapped_column(
        ForeignKey("customers.id", ondelete="RESTRICT"),
        nullable=True,
        unique=True,
        index=True,
    )
    reviewer_id: Mapped[str | None] = mapped_column(
        String(128), nullable=True, unique=True, index=True
    )
    reviewer_role: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    customer: Mapped[Customer | None] = relationship()

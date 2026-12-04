from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, DateTime, Enum as SQLEnum, ForeignKey, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.db.models.enums import OrderStatus, enum_values

if TYPE_CHECKING:
    from app.db.models.customer import Customer
    from app.db.models.order_item import OrderItem
    from app.db.models.payment import Payment
    from app.db.models.return_request import Return
    from app.db.models.ticket import Ticket


class Order(Base):
    """Customer purchase order with integer minor-unit monetary totals."""

    __tablename__ = "orders"
    __table_args__ = (
        CheckConstraint("total_amount_minor >= 0", name="non_negative_total_amount"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    customer_id: Mapped[int] = mapped_column(
        ForeignKey("customers.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    status: Mapped[OrderStatus] = mapped_column(
        SQLEnum(
            OrderStatus,
            name="order_status",
            native_enum=False,
            create_constraint=True,
            length=32,
            values_callable=enum_values,
        ),
        default=OrderStatus.PENDING,
        nullable=False,
        index=True,
    )
    currency: Mapped[str] = mapped_column(String(3), default="USD", nullable=False)
    total_amount_minor: Mapped[int] = mapped_column(Integer, nullable=False)
    delivered_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    customer: Mapped[Customer] = relationship(back_populates="orders")
    items: Mapped[list[OrderItem]] = relationship(
        back_populates="order", cascade="all, delete-orphan"
    )
    returns: Mapped[list[Return]] = relationship(
        back_populates="order", passive_deletes=True
    )
    payments: Mapped[list[Payment]] = relationship(
        back_populates="order", passive_deletes=True
    )
    tickets: Mapped[list[Ticket]] = relationship(
        back_populates="order", passive_deletes=True
    )

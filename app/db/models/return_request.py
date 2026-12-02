from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import DateTime, Enum as SQLEnum, ForeignKey, func
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.db.models.enums import InspectionStatus, ReturnStatus, enum_values

if TYPE_CHECKING:
    from app.db.models.order import Order


class Return(Base):
    """Product return and warehouse inspection record for an order."""

    __tablename__ = "returns"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    order_id: Mapped[int] = mapped_column(
        ForeignKey("orders.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    status: Mapped[ReturnStatus] = mapped_column(
        SQLEnum(
            ReturnStatus,
            name="return_status",
            native_enum=False,
            create_constraint=True,
            length=32,
            values_callable=enum_values,
        ),
        default=ReturnStatus.REQUESTED,
        nullable=False,
        index=True,
    )
    inspection_status: Mapped[InspectionStatus] = mapped_column(
        SQLEnum(
            InspectionStatus,
            name="inspection_status",
            native_enum=False,
            create_constraint=True,
            length=32,
            values_callable=enum_values,
        ),
        default=InspectionStatus.PENDING,
        nullable=False,
        index=True,
    )
    received_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    order: Mapped[Order] = relationship(back_populates="returns")

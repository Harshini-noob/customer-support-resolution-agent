from __future__ import annotations

from datetime import datetime

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class RefundTransaction(Base):
    """Durable, idempotent ledger record for a confirmed executed refund."""

    __tablename__ = "refund_transactions"
    __table_args__ = (
        CheckConstraint("amount_minor > 0", name="positive_refund_amount"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    provider_refund_reference: Mapped[str] = mapped_column(
        String(255), nullable=False, unique=True, index=True
    )
    idempotency_key: Mapped[str] = mapped_column(
        String(255), nullable=False, unique=True, index=True
    )
    workflow_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    approval_id: Mapped[str | None] = mapped_column(
        String(128), nullable=True, index=True
    )
    payment_id: Mapped[int] = mapped_column(
        ForeignKey("payments.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    order_id: Mapped[int] = mapped_column(
        ForeignKey("orders.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    customer_id: Mapped[int] = mapped_column(
        ForeignKey("customers.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    amount_minor: Mapped[int] = mapped_column(Integer, nullable=False)
    currency: Mapped[str] = mapped_column(String(3), nullable=False)
    provider_outcome: Mapped[str] = mapped_column(String(32), nullable=False)
    reconciliation_status: Mapped[str] = mapped_column(
        String(32), default="reconciled", nullable=False
    )
    reconciled_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

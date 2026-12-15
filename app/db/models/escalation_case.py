from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    DateTime,
    Enum as SQLEnum,
    ForeignKey,
    Index,
    JSON,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.db.models.enums import EscalationStatus, enum_values


class EscalationCase(Base):
    """Persistent reviewer-visible escalation case bound 1:1 to an escalated workflow."""

    __tablename__ = "escalation_cases"
    __table_args__ = (
        Index("ix_escalation_cases_status_created_at", "status", "created_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    escalation_id: Mapped[str] = mapped_column(
        String(64), nullable=False, unique=True, index=True
    )
    workflow_id: Mapped[str] = mapped_column(
        String(128), nullable=False, unique=True, index=True
    )
    workflow_reference: Mapped[str | None] = mapped_column(
        String(32), nullable=True, index=True
    )
    customer_id: Mapped[int] = mapped_column(
        ForeignKey("customers.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    escalation_reason: Mapped[str] = mapped_column(Text, nullable=False)
    escalation_category: Mapped[str] = mapped_column(String(64), nullable=False)
    source_stage: Mapped[str] = mapped_column(String(32), nullable=False)
    policy_references_json: Mapped[list[str]] = mapped_column(
        JSON, nullable=False, default=list
    )
    status: Mapped[EscalationStatus] = mapped_column(
        SQLEnum(
            EscalationStatus,
            name="escalation_status",
            native_enum=False,
            create_constraint=True,
            length=32,
            values_callable=enum_values,
        ),
        default=EscalationStatus.OPEN,
        nullable=False,
        index=True,
    )
    assigned_reviewer_id: Mapped[str | None] = mapped_column(
        String(128), nullable=True
    )
    resolution_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    acknowledged_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    resolved_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False, index=True
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

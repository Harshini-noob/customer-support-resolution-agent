from __future__ import annotations

from datetime import datetime

from sqlalchemy import DateTime, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


def format_workflow_reference(sequence_id: int) -> str:
    """Format a positive integer sequence ID as WF-000001."""
    if sequence_id < 1:
        raise ValueError("sequence_id must be a positive integer.")
    return f"WF-{sequence_id:06d}"


class WorkflowReference(Base):
    """Persistent, immutable human-readable reference mapped 1:1 to a workflow thread UUID."""

    __tablename__ = "workflow_references"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    thread_id: Mapped[str] = mapped_column(
        String(128), nullable=False, unique=True, index=True
    )
    reference_number: Mapped[str] = mapped_column(
        String(32), nullable=False, unique=True, index=True
    )
    customer_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

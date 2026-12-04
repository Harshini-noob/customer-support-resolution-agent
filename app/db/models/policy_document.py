from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Enum as SQLEnum,
    String,
    Text,
    UniqueConstraint,
    event,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base
from app.db.models.enums import PolicyCategory, PolicyStatus, enum_values

if TYPE_CHECKING:
    from app.db.models.policy_chunk import PolicyChunk


class PolicyDocument(Base):
    """Versioned business policy document stored for RAG ingestion and auditability."""

    __tablename__ = "policy_documents"
    __table_args__ = (
        UniqueConstraint("policy_id", "version", name="policy_id_version"),
        CheckConstraint(
            "effective_to IS NULL OR effective_to > effective_from",
            name="valid_effective_range",
        ),
        CheckConstraint("length(trim(policy_id)) > 0", name="non_empty_policy_id"),
        CheckConstraint("length(trim(version)) > 0", name="non_empty_version"),
        CheckConstraint(
            "length(trim(content_hash)) > 0", name="non_empty_content_hash"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    policy_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    category: Mapped[PolicyCategory] = mapped_column(
        SQLEnum(
            PolicyCategory,
            name="policy_category",
            native_enum=False,
            create_constraint=True,
            length=32,
            values_callable=enum_values,
        ),
        nullable=False,
        index=True,
    )
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    source_path: Mapped[str] = mapped_column(String(500), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    status: Mapped[PolicyStatus] = mapped_column(
        SQLEnum(
            PolicyStatus,
            name="policy_status",
            native_enum=False,
            create_constraint=True,
            length=32,
            values_callable=enum_values,
        ),
        default=PolicyStatus.DRAFT,
        nullable=False,
        index=True,
    )
    effective_from: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    effective_to: Mapped[datetime | None] = mapped_column(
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

    chunks: Mapped[list[PolicyChunk]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


@event.listens_for(PolicyDocument, "before_delete")
def _prevent_published_policy_deletion(
    _mapper: object, _connection: object, target: PolicyDocument
) -> None:
    """Prevent accidental deletion of published or archived policy history."""
    if target.status in (PolicyStatus.PUBLISHED, PolicyStatus.ARCHIVED):
        raise ValueError(
            f"PolicyDocument {target.policy_id} v{target.version} with status "
            f"'{target.status.value}' cannot be deleted."
        )

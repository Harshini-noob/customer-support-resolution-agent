from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy import delete, or_, select
from sqlalchemy.orm import Session, selectinload

from app.db.models import PolicyCategory, PolicyChunk, PolicyDocument, PolicyStatus
from app.repositories.base import BaseRepository


class PolicyRepository(BaseRepository[PolicyDocument]):
    """Repository for PolicyDocument, PolicyChunk persistence, and pgvector retrieval."""

    def __init__(self, session: Session) -> None:
        super().__init__(session, PolicyDocument)

    def get_by_policy_id_and_version(
        self, policy_id: str, version: str, *, include_chunks: bool = False
    ) -> PolicyDocument | None:
        """Return a PolicyDocument by (policy_id, version), or None if not found."""
        stmt = select(PolicyDocument).where(
            PolicyDocument.policy_id == policy_id,
            PolicyDocument.version == version,
        )
        if include_chunks:
            stmt = stmt.options(selectinload(PolicyDocument.chunks))
        return self.session.scalar(stmt)

    def list_by_policy_id(self, policy_id: str) -> list[PolicyDocument]:
        """Return all versions of a policy ordered by effective_from ascending."""
        stmt = (
            select(PolicyDocument)
            .where(PolicyDocument.policy_id == policy_id)
            .order_by(PolicyDocument.effective_from.asc(), PolicyDocument.id.asc())
        )
        return list(self.session.scalars(stmt).all())

    def get_chunks_for_document(self, document_id: int) -> list[PolicyChunk]:
        """Return chunks for a document ordered by chunk_index ascending."""
        stmt = (
            select(PolicyChunk)
            .where(PolicyChunk.document_id == document_id)
            .order_by(PolicyChunk.chunk_index.asc())
        )
        return list(self.session.scalars(stmt).all())

    def delete_chunks_for_document(self, document_id: int) -> int:
        """Delete all chunks for a document and flush without committing."""
        result = self.session.execute(
            delete(PolicyChunk).where(PolicyChunk.document_id == document_id)
        )
        self.session.flush()
        return int(result.rowcount or 0)

    def add_chunks(self, chunks: list[PolicyChunk]) -> list[PolicyChunk]:
        """Stage and flush PolicyChunk records without committing."""
        self.session.add_all(chunks)
        self.session.flush()
        return chunks

    def list_chunks_paginated(
        self,
        *,
        document_id: int | None = None,
        offset: int = 0,
        limit: int = 100,
    ) -> list[PolicyChunk]:
        """Return PolicyChunk records in bounded pages ordered by primary key."""
        self.validate_pagination(offset, limit)
        stmt = select(PolicyChunk)
        if document_id is not None:
            stmt = stmt.where(PolicyChunk.document_id == document_id)
        stmt = stmt.order_by(PolicyChunk.id.asc()).offset(offset).limit(limit)
        return list(self.session.scalars(stmt).all())

    def list_chunks_by_ids(self, chunk_ids: Sequence[int]) -> list[PolicyChunk]:
        """Return PolicyChunk records matching the given IDs ordered by primary key."""
        if not chunk_ids:
            return []
        stmt = (
            select(PolicyChunk)
            .where(PolicyChunk.id.in_(list(chunk_ids)))
            .order_by(PolicyChunk.id.asc())
        )
        return list(self.session.scalars(stmt).all())

    def search_similar_chunks(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int = 5,
        max_cosine_distance: float | None = None,
        category: PolicyCategory | None = None,
        policy_id: str | None = None,
        version: str | None = None,
        status: PolicyStatus | None = None,
        effective_at: datetime | None = None,
        include_historical: bool = False,
        embedding_model: str | None = None,
    ) -> list[tuple[PolicyChunk, PolicyDocument, float]]:
        """Execute pgvector cosine-distance similarity search in PostgreSQL."""
        if top_k < 1 or top_k > 50:
            raise ValueError("top_k must be between 1 and 50.")
        if max_cosine_distance is not None and not (0.0 <= max_cosine_distance <= 2.0):
            raise ValueError("max_cosine_distance must be between 0.0 and 2.0.")

        if not include_historical and status is not None and status != PolicyStatus.PUBLISHED:
            raise ValueError(
                "Retrieving non-published policy statuses requires include_historical=True."
            )

        distance_expr = PolicyChunk.embedding.cosine_distance(
            list(query_embedding)
        ).label("cosine_distance")

        stmt = (
            select(PolicyChunk, PolicyDocument, distance_expr)
            .join(PolicyDocument, PolicyChunk.document_id == PolicyDocument.id)
            .where(PolicyChunk.embedding.is_not(None))
        )

        if not include_historical:
            eval_utc = (
                effective_at.astimezone(UTC)
                if effective_at is not None and effective_at.tzinfo is not None
                else (effective_at.replace(tzinfo=UTC) if effective_at is not None else datetime.now(UTC))
            )
            stmt = stmt.where(
                PolicyDocument.status == PolicyStatus.PUBLISHED,
                PolicyDocument.effective_from <= eval_utc,
                or_(
                    PolicyDocument.effective_to.is_(None),
                    PolicyDocument.effective_to > eval_utc,
                ),
            )
        else:
            if status is not None:
                stmt = stmt.where(PolicyDocument.status == status)
            if effective_at is not None:
                eval_utc = (
                    effective_at.astimezone(UTC)
                    if effective_at.tzinfo is not None
                    else effective_at.replace(tzinfo=UTC)
                )
                stmt = stmt.where(
                    PolicyDocument.effective_from <= eval_utc,
                    or_(
                        PolicyDocument.effective_to.is_(None),
                        PolicyDocument.effective_to > eval_utc,
                    ),
                )

        if category is not None:
            stmt = stmt.where(PolicyDocument.category == category)
        if policy_id is not None:
            stmt = stmt.where(PolicyDocument.policy_id == policy_id)
        if version is not None:
            stmt = stmt.where(PolicyDocument.version == version)
        if embedding_model is not None:
            stmt = stmt.where(PolicyChunk.embedding_model == embedding_model)
        if max_cosine_distance is not None:
            stmt = stmt.where(distance_expr <= max_cosine_distance)

        stmt = stmt.order_by(distance_expr.asc(), PolicyChunk.id.asc()).limit(top_k)
        rows = self.session.execute(stmt).all()
        return [(row[0], row[1], float(row[2])) for row in rows]

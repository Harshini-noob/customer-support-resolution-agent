from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import PolicyChunk
from app.policies.embeddings import EmbeddingProvider, validate_embedding_vectors
from app.policies.extractor import compute_sha256
from app.repositories import PolicyRepository
from app.schemas.policy import EmbeddingGenerationResult
from app.services.base import BaseService
from app.services.exceptions import ValidationError


class PolicyEmbeddingService(BaseService):
    """Service generating and persisting pgvector embeddings for PolicyChunk rows."""

    def __init__(
        self,
        session: Session,
        provider: EmbeddingProvider,
        *,
        batch_size: int | None = None,
        policy_repository: PolicyRepository | None = None,
    ) -> None:
        super().__init__(session)
        self._provider = provider
        self._batch_size = (
            settings.EMBEDDING_BATCH_SIZE if batch_size is None else batch_size
        )
        if self._batch_size < 1 or self._batch_size > 1000:
            raise ValidationError("batch_size must be between 1 and 1000.")
        self._policies = policy_repository or PolicyRepository(session)

    def embed_chunks(
        self,
        *,
        document_id: int | None = None,
        chunk_ids: Sequence[int] | None = None,
    ) -> EmbeddingGenerationResult:
        """Generate and store embeddings in bounded batches, skipping up-to-date chunks."""
        if document_id is not None and document_id <= 0:
            raise ValidationError("document_id must be a positive integer.")

        total_inspected = 0
        chunks_embedded = 0
        chunks_skipped = 0
        batches_processed = 0

        if chunk_ids is not None:
            for cid in chunk_ids:
                if cid <= 0:
                    raise ValidationError("All chunk_ids must be positive integers.")
            all_target_ids = list(dict.fromkeys(chunk_ids))
            for i in range(0, len(all_target_ids), self._batch_size):
                page_ids = all_target_ids[i : i + self._batch_size]
                page = self._policies.list_chunks_by_ids(page_ids)
                total_inspected += len(page)
                embedded, skipped, batched = self._process_page(page)
                chunks_embedded += embedded
                chunks_skipped += skipped
                batches_processed += batched
        else:
            offset = 0
            while True:
                page = self._policies.list_chunks_paginated(
                    document_id=document_id,
                    offset=offset,
                    limit=self._batch_size,
                )
                if not page:
                    break
                total_inspected += len(page)
                embedded, skipped, batched = self._process_page(page)
                chunks_embedded += embedded
                chunks_skipped += skipped
                batches_processed += batched
                if len(page) < self._batch_size:
                    break
                offset += self._batch_size

        return EmbeddingGenerationResult(
            total_chunks_inspected=total_inspected,
            chunks_embedded=chunks_embedded,
            chunks_skipped=chunks_skipped,
            batches_processed=batches_processed,
            embedding_model=self._provider.model_name,
            embedding_dimension=self._provider.dimension,
        )

    def _needs_embedding(self, chunk: PolicyChunk, chunk_hash: str) -> bool:
        if chunk.embedding is None:
            return True
        if chunk.embedding_model != self._provider.model_name:
            return True
        if chunk.embedding_dimension != self._provider.dimension:
            return True
        if chunk.content_hash != chunk_hash:
            return True
        return False

    def _process_page(self, page: list[PolicyChunk]) -> tuple[int, int, int]:
        to_embed: list[tuple[PolicyChunk, str]] = []
        skipped = 0
        for chunk in page:
            chunk_hash = compute_sha256(chunk.content)
            if self._needs_embedding(chunk, chunk_hash):
                to_embed.append((chunk, chunk_hash))
            else:
                skipped += 1

        if not to_embed:
            return 0, skipped, 0

        texts = [chunk.content for chunk, _ in to_embed]
        raw_vectors = self._provider.embed_texts(texts)
        vectors = validate_embedding_vectors(
            raw_vectors,
            expected_count=len(to_embed),
            expected_dimension=self._provider.dimension,
        )

        now = datetime.now(UTC)
        with self.transaction():
            for (chunk, chunk_hash), vector in zip(to_embed, vectors, strict=True):
                chunk.embedding = vector
                chunk.embedding_model = self._provider.model_name
                chunk.embedding_dimension = self._provider.dimension
                chunk.content_hash = chunk_hash
                chunk.embedded_at = now
            self.session.flush()

        return len(to_embed), skipped, 1

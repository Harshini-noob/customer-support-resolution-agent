from __future__ import annotations

from datetime import datetime

from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import PolicyCategory, PolicyStatus
from app.policies.embeddings import EmbeddingProvider, validate_embedding_vectors
from app.repositories import PolicyRepository
from app.schemas.policy import PolicyRetrievalResponse, PolicySearchResultItem
from app.core.exceptions import ValidationError


class PolicyRetriever:
    """Semantic similarity retriever over embedded PolicyChunk rows."""

    def __init__(
        self,
        session: Session,
        provider: EmbeddingProvider,
        *,
        policy_repository: PolicyRepository | None = None,
    ) -> None:
        self._session = session
        self._provider = provider
        self._policies = policy_repository or PolicyRepository(session)

    def embed_query(self, query: str) -> list[float]:
        """Convert a natural-language query into a validated embedding vector."""
        if not isinstance(query, str) or not query.strip():
            raise ValidationError("Query must be a non-empty string.")

        cleaned = query.strip()
        vectors = self._provider.embed_texts([cleaned])
        validated = validate_embedding_vectors(
            vectors,
            expected_count=1,
            expected_dimension=self._provider.dimension,
        )
        return validated[0]

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        max_cosine_distance: float | None = None,
        category: PolicyCategory | None = None,
        policy_id: str | None = None,
        version: str | None = None,
        status: PolicyStatus | None = None,
        effective_at: datetime | None = None,
        include_historical: bool = False,
    ) -> PolicyRetrievalResponse:
        """Embed the query and return ranked policy chunks from pgvector."""
        resolved_top_k = (
            settings.POLICY_RETRIEVAL_TOP_K if top_k is None else top_k
        )
        if resolved_top_k < 1 or resolved_top_k > 50:
            raise ValidationError("top_k must be between 1 and 50.")

        resolved_max_dist = (
            settings.POLICY_RETRIEVAL_MAX_DISTANCE
            if max_cosine_distance is None
            else max_cosine_distance
        )
        if resolved_max_dist is not None and not (0.0 <= resolved_max_dist <= 2.0):
            raise ValidationError("max_cosine_distance must be between 0.0 and 2.0.")

        if (
            not include_historical
            and status is not None
            and status != PolicyStatus.PUBLISHED
        ):
            raise ValidationError(
                "Normal retrieval only supports published policies; set include_historical=True for draft/archived."
            )

        query_vector = self.embed_query(query)
        matches = self._policies.search_similar_chunks(
            query_vector,
            top_k=resolved_top_k,
            max_cosine_distance=resolved_max_dist,
            category=category,
            policy_id=policy_id,
            version=version,
            status=status,
            effective_at=effective_at,
            include_historical=include_historical,
            embedding_model=self._provider.model_name,
        )

        items = [
            PolicySearchResultItem(
                chunk_id=chunk.id,
                document_id=doc.id,
                policy_id=doc.policy_id,
                title=doc.title,
                category=doc.category,
                version=doc.version,
                source_path=doc.source_path,
                status=doc.status,
                effective_from=doc.effective_from,
                effective_to=doc.effective_to,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                metadata_json=chunk.metadata_json,
                cosine_distance=distance,
                similarity_score=1.0 - distance,
            )
            for chunk, doc, distance in matches
        ]

        return PolicyRetrievalResponse(
            query=query.strip(),
            top_k=resolved_top_k,
            max_cosine_distance=resolved_max_dist,
            embedding_model=self._provider.model_name,
            results=items,
        )

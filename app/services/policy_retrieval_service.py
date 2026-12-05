from __future__ import annotations

import logging
from datetime import UTC, datetime
from time import perf_counter

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import PolicyCategory
from app.observability import get_metrics, log_event, mark_span_error, start_span
from app.policies.embeddings import EmbeddingProvider, EmbeddingProviderError
from app.policies.retriever import PolicyRetriever
from app.schemas.policy import (
    PolicyEvidence,
    PolicyRetrievalResult,
    PolicyRetrievalStatus,
)
from app.services.base import BaseService
from app.services.exceptions import ValidationError


class PolicyRetrievalService(BaseService):
    """Application-level service returning traceable, policy-grounded evidence."""

    def __init__(
        self,
        session: Session,
        provider: EmbeddingProvider,
        *,
        retriever: PolicyRetriever | None = None,
        max_evidence_count: int | None = None,
        max_chunks_per_section: int = 1,
    ) -> None:
        super().__init__(session)
        self._provider = provider
        self._retriever = retriever or PolicyRetriever(session, provider)
        self._max_evidence_count = (
            settings.POLICY_RETRIEVAL_TOP_K
            if max_evidence_count is None
            else max_evidence_count
        )
        if self._max_evidence_count < 1 or self._max_evidence_count > 20:
            raise ValidationError("max_evidence_count must be between 1 and 20.")
        if max_chunks_per_section < 1:
            raise ValidationError("max_chunks_per_section must be at least 1.")
        self._max_chunks_per_section = max_chunks_per_section

    def retrieve_policy_evidence(
        self,
        query: str,
        *,
        max_evidence_count: int | None = None,
        max_cosine_distance: float | None = None,
        category: PolicyCategory | None = None,
        policy_id: str | None = None,
        version: str | None = None,
        effective_at: datetime | None = None,
        include_historical: bool = False,
    ) -> PolicyRetrievalResult:
        """Retrieve ranked, deduplicated policy evidence with full source citations."""
        if not isinstance(query, str) or not query.strip():
            raise ValidationError("Query must be a non-empty string.")

        resolved_limit = (
            self._max_evidence_count
            if max_evidence_count is None
            else max_evidence_count
        )
        if resolved_limit < 1 or resolved_limit > 20:
            raise ValidationError("max_evidence_count must be between 1 and 20.")

        if max_cosine_distance is not None and not (0.0 <= max_cosine_distance <= 2.0):
            raise ValidationError("max_cosine_distance must be between 0.0 and 2.0.")

        cleaned_query = query.strip()
        retrieved_at = datetime.now(UTC)
        start = perf_counter()
        candidate_top_k = min(50, resolved_limit * 3)

        with start_span(
            "policy.retrieve",
            attributes={"retrieval.top_k": candidate_top_k},
        ) as ret_span:
            try:
                response = self._retriever.retrieve(
                    cleaned_query,
                    top_k=candidate_top_k,
                    max_cosine_distance=max_cosine_distance,
                    category=category,
                    policy_id=policy_id,
                    version=version,
                    effective_at=effective_at,
                    include_historical=include_historical,
                )
            except ValidationError:
                raise
            except EmbeddingProviderError as exc:
                elapsed_s = perf_counter() - start
                get_metrics().record_policy_retrieval(
                    status=PolicyRetrievalStatus.RETRIEVAL_UNAVAILABLE.value,
                    duration_seconds=elapsed_s,
                    evidence_count=0,
                    candidates_evaluated=0,
                )
                ret_span.set_attribute(
                    "retrieval.status", PolicyRetrievalStatus.RETRIEVAL_UNAVAILABLE.value
                )
                ret_span.set_attribute(
                    "retrieval.duration_ms", round(elapsed_s * 1000.0, 2)
                )
                mark_span_error(
                    ret_span,
                    code=exc.error_code,
                    message="Embedding provider unavailable.",
                    error_type=exc.__class__.__name__,
                )
                self.logger.error(
                    "Policy retrieval embedding failed (%s).", exc.__class__.__name__
                )
                return PolicyRetrievalResult(
                    query=cleaned_query,
                    retrieved_at=retrieved_at,
                    status=PolicyRetrievalStatus.RETRIEVAL_UNAVAILABLE,
                    evidence=[],
                    total_evidence_count=0,
                    diagnostics={
                        "error_code": exc.error_code,
                        "reason": "Embedding provider unavailable.",
                    },
                )
            except SQLAlchemyError as exc:
                self.session.rollback()
                elapsed_s = perf_counter() - start
                get_metrics().record_policy_retrieval(
                    status=PolicyRetrievalStatus.RETRIEVAL_UNAVAILABLE.value,
                    duration_seconds=elapsed_s,
                    evidence_count=0,
                    candidates_evaluated=0,
                )
                ret_span.set_attribute(
                    "retrieval.status", PolicyRetrievalStatus.RETRIEVAL_UNAVAILABLE.value
                )
                ret_span.set_attribute(
                    "retrieval.duration_ms", round(elapsed_s * 1000.0, 2)
                )
                mark_span_error(
                    ret_span,
                    code="database_error",
                    message="Policy store temporarily unavailable.",
                    error_type=exc.__class__.__name__,
                )
                self.logger.error(
                    "Policy retrieval database query failed (%s).", exc.__class__.__name__
                )
                return PolicyRetrievalResult(
                    query=cleaned_query,
                    retrieved_at=retrieved_at,
                    status=PolicyRetrievalStatus.RETRIEVAL_UNAVAILABLE,
                    evidence=[],
                    total_evidence_count=0,
                    diagnostics={
                        "error_code": "database_error",
                        "reason": "Policy store temporarily unavailable.",
                    },
                )

            evidence: list[PolicyEvidence] = []
            seen_chunk_ids: set[int] = set()
            section_counts: dict[tuple[str, str, str], int] = {}

            for item in response.results:
                if item.chunk_id in seen_chunk_ids:
                    continue

                section_name = item.metadata_json.get("section")
                if not isinstance(section_name, str) or not section_name.strip():
                    raise ValidationError(
                        f"PolicyChunk {item.chunk_id} is missing required section metadata."
                    )
                if not item.source_path.strip() or not item.content.strip():
                    raise ValidationError(
                        f"PolicyChunk {item.chunk_id} is missing required source or content."
                    )

                section_key = (item.policy_id, item.version, section_name)
                current_section_count = section_counts.get(section_key, 0)
                if current_section_count >= self._max_chunks_per_section:
                    continue

                seen_chunk_ids.add(item.chunk_id)
                section_counts[section_key] = current_section_count + 1
                evidence.append(
                    PolicyEvidence(
                        chunk_id=item.chunk_id,
                        document_id=item.document_id,
                        policy_id=item.policy_id,
                        title=item.title,
                        category=item.category,
                        version=item.version,
                        source_path=item.source_path,
                        section=section_name,
                        chunk_index=item.chunk_index,
                        content=item.content,
                        cosine_distance=item.cosine_distance,
                        similarity_score=item.similarity_score,
                        effective_from=item.effective_from,
                        effective_to=item.effective_to,
                        status=item.status,
                    )
                )
                if len(evidence) >= resolved_limit:
                    break

            status = (
                PolicyRetrievalStatus.EVIDENCE_FOUND
                if evidence
                else PolicyRetrievalStatus.NO_RELEVANT_EVIDENCE
            )
            elapsed_s = perf_counter() - start
            duration_ms = round(elapsed_s * 1000.0, 2)
            get_metrics().record_policy_retrieval(
                status=status.value,
                duration_seconds=elapsed_s,
                evidence_count=len(evidence),
                candidates_evaluated=len(response.results),
            )
            ret_span.set_attribute("retrieval.status", status.value)
            ret_span.set_attribute("retrieval.evidence_count", len(evidence))
            ret_span.set_attribute("retrieval.candidates_evaluated", len(response.results))
            ret_span.set_attribute("retrieval.duration_ms", duration_ms)
            log_event(
                self.logger,
                logging.INFO,
                "policy.retrieval_completed",
                "Completed policy evidence retrieval.",
                attributes={
                    "status": status.value,
                    "evidence_count": len(evidence),
                    "candidates_evaluated": len(response.results),
                    "duration_ms": duration_ms,
                },
            )
            return PolicyRetrievalResult(
                query=cleaned_query,
                retrieved_at=retrieved_at,
                status=status,
                evidence=evidence,
                total_evidence_count=len(evidence),
                diagnostics={
                    "embedding_model": response.embedding_model,
                    "candidates_evaluated": len(response.results),
                    "max_cosine_distance": response.max_cosine_distance,
                },
            )

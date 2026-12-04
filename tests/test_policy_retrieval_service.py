from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.db.models import PolicyChunk, PolicyStatus
from app.db.session import SessionLocal, engine
from app.policies import EmbeddingProviderError, FakeEmbeddingProvider
from app.repositories import PolicyRepository
from app.schemas import PolicyRetrievalStatus
from app.services import (
    PolicyEmbeddingService,
    PolicyIngestionService,
    PolicyRetrievalService,
    ValidationError,
)


@pytest.fixture()
def db_session() -> Generator[Session, None, None]:
    """Provide a transactional session that rolls back all test changes."""
    connection = engine.connect()
    transaction = connection.begin()
    session = SessionLocal(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


class _SectionTopicProvider(FakeEmbeddingProvider):
    """Deterministic fake provider aligning queries with policy topics."""

    _TOPICS = ("eligibility", "refund", "damaged", "cancellation", "warranty")

    def _embed_one(self, text_val: str) -> list[float]:
        lower = text_val.lower()
        vec = [0.0] * self.dimension
        matched = False
        for idx, topic in enumerate(self._TOPICS):
            if topic in lower:
                vec[idx] = float(lower.count(topic))
                matched = True
        if "unrelated" in lower:
            vec[11] = 1.0
        elif not matched:
            vec[10] = 1.0
        norm = sum(x * x for x in vec) ** 0.5
        return [x / norm for x in vec]


class _FailingProvider(FakeEmbeddingProvider):
    def embed_texts(self, texts):
        raise EmbeddingProviderError("Simulated provider outage.")


def test_multi_policy_retrieval_citations_and_read_only(
    db_session: Session,
) -> None:
    provider = _SectionTopicProvider(model_name="svc-fake-v1", dimension=768)
    PolicyIngestionService(db_session).ingest_directory("data/policies")
    PolicyEmbeddingService(db_session, provider).embed_chunks()

    service = PolicyRetrievalService(db_session, provider)
    eval_time = datetime(2026, 6, 1, tzinfo=UTC)

    result = service.retrieve_policy_evidence(
        "damaged refund eligibility",
        max_evidence_count=4,
        max_cosine_distance=1.5,
        effective_at=eval_time,
    )

    assert result.status == PolicyRetrievalStatus.EVIDENCE_FOUND
    assert result.total_evidence_count == len(result.evidence)
    assert 1 <= result.total_evidence_count <= 4

    # Relevance ordering preserved
    distances = [e.cosine_distance for e in result.evidence]
    assert distances == sorted(distances)

    # Every evidence item matches its real persisted PolicyChunk record
    for ev in result.evidence:
        chunk = db_session.get(PolicyChunk, ev.chunk_id)
        assert chunk is not None
        assert ev.content == chunk.content
        assert ev.chunk_index == chunk.chunk_index
        assert ev.document_id == chunk.document_id
        assert ev.status == PolicyStatus.PUBLISHED
        assert ev.source_path.startswith("data/policies/")
        assert ev.section

    assert not db_session.dirty
    assert not db_session.new
    assert not db_session.deleted


def test_section_deduplication_and_configurable_limit(
    db_session: Session, tmp_path: Path
) -> None:
    doc_path = tmp_path / "long_section.md"
    doc_path.write_text(
        "---\n"
        "policy_id: POL-DEDUP-001\n"
        "title: Long Section Policy\n"
        "category: refund\n"
        "version: 1.0.0\n"
        "status: published\n"
        "effective_from: 2026-01-01T00:00:00Z\n"
        "---\n\n"
        "## Refund Rules\n\n"
        "First refund rule sentence with details. "
        "Second refund rule sentence with more details. "
        "Third refund rule sentence with extra details. "
        "Fourth refund rule sentence with final details.\n\n"
        "## Exceptions\n\n"
        "Refund exception details here.\n",
        encoding="utf-8",
    )

    from app.policies import ChunkConfig

    provider = _SectionTopicProvider(model_name="svc-fake-v1", dimension=768)
    ing = PolicyIngestionService(
        db_session, chunk_config=ChunkConfig(max_tokens=24, overlap_tokens=6)
    ).ingest_file(doc_path)
    PolicyEmbeddingService(db_session, provider).embed_chunks(document_id=ing.document_id)

    # max_chunks_per_section=1 collapses multiple chunks from "Refund Rules" to 1
    service = PolicyRetrievalService(
        db_session, provider, max_chunks_per_section=1
    )
    res = service.retrieve_policy_evidence(
        "refund",
        policy_id="POL-DEDUP-001",
        max_evidence_count=5,
        max_cosine_distance=1.5,
        effective_at=datetime(2026, 6, 1, tzinfo=UTC),
    )
    sections = [e.section for e in res.evidence]
    assert len(sections) == len(set(sections))
    assert "Refund Rules" in sections
    assert "Exceptions" in sections


def test_no_evidence_invalid_query_and_operational_failures(
    db_session: Session, tmp_path: Path
) -> None:
    provider = _SectionTopicProvider(model_name="svc-fake-v1", dimension=768)
    PolicyIngestionService(db_session).ingest_directory("data/policies")
    PolicyEmbeddingService(db_session, provider).embed_chunks()

    # Draft/archived/expired exclusion
    expired_file = tmp_path / "expired.md"
    expired_file.write_text(
        "---\n"
        "policy_id: POL-EXP-SVC\n"
        "title: Expired Policy\n"
        "category: warranty\n"
        "version: 1.0.0\n"
        "status: published\n"
        "effective_from: 2025-01-01T00:00:00Z\n"
        "effective_to: 2025-12-31T00:00:00Z\n"
        "---\n\n## Scope\n\nExpired warranty text.\n",
        encoding="utf-8",
    )
    ing_exp = PolicyIngestionService(db_session).ingest_file(expired_file)
    PolicyEmbeddingService(db_session, provider).embed_chunks(
        document_id=ing_exp.document_id
    )

    service = PolicyRetrievalService(db_session, provider)
    eval_time = datetime(2026, 6, 1, tzinfo=UTC)

    # Expired policy yields NO_RELEVANT_EVIDENCE
    no_ev = service.retrieve_policy_evidence(
        "warranty",
        policy_id="POL-EXP-SVC",
        max_cosine_distance=1.5,
        effective_at=eval_time,
    )
    assert no_ev.status == PolicyRetrievalStatus.NO_RELEVANT_EVIDENCE
    assert no_ev.evidence == []
    assert no_ev.total_evidence_count == 0

    # Invalid queries raise ValidationError
    with pytest.raises(ValidationError):
        service.retrieve_policy_evidence("   ")
    with pytest.raises(ValidationError):
        service.retrieve_policy_evidence("refund", max_evidence_count=0)

    # Embedding provider failure returns RETRIEVAL_UNAVAILABLE (not empty success)
    failing_service = PolicyRetrievalService(db_session, _FailingProvider())
    prov_err = failing_service.retrieve_policy_evidence("refund")
    assert prov_err.status == PolicyRetrievalStatus.RETRIEVAL_UNAVAILABLE
    assert prov_err.evidence == []
    assert prov_err.diagnostics["error_code"] == "embedding_provider_error"

    # Database failure returns RETRIEVAL_UNAVAILABLE (not empty success)
    with patch.object(
        PolicyRepository,
        "search_similar_chunks",
        side_effect=SQLAlchemyError("db connection lost"),
    ):
        db_err = service.retrieve_policy_evidence("refund")
    assert db_err.status == PolicyRetrievalStatus.RETRIEVAL_UNAVAILABLE
    assert db_err.evidence == []
    assert db_err.diagnostics["error_code"] == "database_error"

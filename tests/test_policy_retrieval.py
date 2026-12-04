from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db.models import PolicyCategory, PolicyStatus
from app.db.session import SessionLocal, engine
from app.policies import (
    EmbeddingProviderError,
    FakeEmbeddingProvider,
    PolicyRetriever,
)
from app.repositories import PolicyRepository
from app.services import (
    PolicyEmbeddingService,
    PolicyIngestionService,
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


class _KeywordFakeProvider(FakeEmbeddingProvider):
    """Deterministic fake provider that aligns vectors by topic keywords for ranking tests."""

    _TOPICS = ("eligibility", "refund", "damaged", "cancellation", "warranty")

    def _embed_one(self, text_val: str) -> list[float]:
        lower = text_val.lower()
        vec = [0.0] * self.dimension
        matched = False
        for idx, topic in enumerate(self._TOPICS):
            count = lower.count(topic)
            if count > 0:
                vec[idx] = float(count)
                matched = True
        if "unrelated" in lower:
            vec[11] = 1.0
        elif not matched:
            vec[10] = 1.0
        # Slight deterministic tie-breaker
        vec[20] = 0.01
        norm = sum(x * x for x in vec) ** 0.5
        return [x / norm for x in vec]


class _FailingProvider(FakeEmbeddingProvider):
    def embed_texts(self, texts):
        raise EmbeddingProviderError("Simulated query embedding failure.")


def test_query_embedding_validation_and_provider_failure(db_session: Session) -> None:
    provider = FakeEmbeddingProvider(dimension=768)
    retriever = PolicyRetriever(db_session, provider)

    vec = retriever.embed_query("What is the 30 day return policy?")
    assert len(vec) == 768

    with pytest.raises(ValidationError):
        retriever.embed_query("")
    with pytest.raises(ValidationError):
        retriever.embed_query("   ")
    with pytest.raises(ValidationError):
        retriever.retrieve("return policy", top_k=0)
    with pytest.raises(ValidationError):
        retriever.retrieve("return policy", max_cosine_distance=-0.1)

    failing_retriever = PolicyRetriever(db_session, _FailingProvider())
    with pytest.raises(EmbeddingProviderError):
        failing_retriever.retrieve("return policy")


def test_pgvector_cosine_ranking_top_k_threshold_and_hnsw_index(
    db_session: Session,
) -> None:
    provider = _KeywordFakeProvider(model_name="kw-fake-v1", dimension=768)
    PolicyIngestionService(db_session).ingest_directory("data/policies")
    PolicyEmbeddingService(db_session, provider).embed_chunks()

    retriever = PolicyRetriever(db_session, provider)
    eval_time = datetime(2026, 6, 1, tzinfo=UTC)

    resp = retriever.retrieve(
        "eligibility window",
        top_k=3,
        max_cosine_distance=1.5,
        effective_at=eval_time,
    )
    assert len(resp.results) == 3
    # Sorted ascending by cosine_distance (descending by similarity_score)
    distances = [r.cosine_distance for r in resp.results]
    assert distances == sorted(distances)
    assert resp.results[0].category == PolicyCategory.RETURN
    assert resp.results[0].similarity_score == pytest.approx(
        1.0 - resp.results[0].cosine_distance
    )

    # Strict threshold filters out unrelated chunks
    strict_resp = retriever.retrieve(
        "eligibility window",
        top_k=10,
        max_cosine_distance=0.2,
        effective_at=eval_time,
    )
    assert len(strict_resp.results) >= 1
    assert all(r.cosine_distance <= 0.2 for r in strict_resp.results)
    assert all(r.category == PolicyCategory.RETURN for r in strict_resp.results)

    # Impossible threshold yields empty results
    empty_resp = retriever.retrieve(
        "unrelated query xyz",
        top_k=5,
        max_cosine_distance=0.0,
        effective_at=eval_time,
    )
    assert empty_resp.results == []

    # Verify HNSW index exists in PostgreSQL and returns identical ranking with seqscan off
    idx_exists = db_session.execute(
        text(
            "SELECT count(*) FROM pg_indexes "
            "WHERE schemaname = 'public' AND indexname = 'ix_policy_chunks_embedding_hnsw'"
        )
    ).scalar_one()
    assert idx_exists == 1

    db_session.execute(text("SET LOCAL enable_seqscan = off"))
    indexed_resp = retriever.retrieve(
        "eligibility window",
        top_k=3,
        max_cosine_distance=1.5,
        effective_at=eval_time,
    )
    assert [r.chunk_id for r in indexed_resp.results] == [
        r.chunk_id for r in resp.results
    ]


def test_metadata_filters_version_isolation_and_unembedded_exclusion(
    db_session: Session, tmp_path: Path
) -> None:
    provider = _KeywordFakeProvider(model_name="kw-fake-v1", dimension=768)
    ingestion = PolicyIngestionService(db_session)
    embedder = PolicyEmbeddingService(db_session, provider)
    retriever = PolicyRetriever(db_session, provider)

    # Create draft, archived v1, published v2, and unembedded published doc
    draft_file = tmp_path / "draft.md"
    draft_file.write_text(
        "---\n"
        "policy_id: POL-RET-HIST\n"
        "title: Return Policy Draft\n"
        "category: return\n"
        "version: 0.9.0\n"
        "status: draft\n"
        "effective_from: 2026-01-01T00:00:00Z\n"
        "---\n\n## Draft\n\nDraft return text.\n",
        encoding="utf-8",
    )
    v1_arch = tmp_path / "v1_arch.md"
    v1_arch.write_text(
        "---\n"
        "policy_id: POL-RET-HIST\n"
        "title: Return Policy v1\n"
        "category: return\n"
        "version: 1.0.0\n"
        "status: archived\n"
        "effective_from: 2026-01-01T00:00:00Z\n"
        "effective_to: 2026-05-01T00:00:00Z\n"
        "---\n\n## Rules\n\nArchived return v1 text.\n",
        encoding="utf-8",
    )
    v2_pub = tmp_path / "v2_pub.md"
    v2_pub.write_text(
        "---\n"
        "policy_id: POL-RET-HIST\n"
        "title: Return Policy v2\n"
        "category: return\n"
        "version: 2.0.0\n"
        "status: published\n"
        "effective_from: 2026-05-01T00:00:00Z\n"
        "---\n\n## Rules\n\nPublished return v2 text.\n",
        encoding="utf-8",
    )
    unembedded_pub = tmp_path / "unembedded.md"
    unembedded_pub.write_text(
        "---\n"
        "policy_id: POL-UNEMB\n"
        "title: Unembedded Policy\n"
        "category: warranty\n"
        "version: 1.0.0\n"
        "status: published\n"
        "effective_from: 2026-01-01T00:00:00Z\n"
        "---\n\n## Scope\n\nUnembedded warranty text.\n",
        encoding="utf-8",
    )

    r_draft = ingestion.ingest_file(draft_file)
    r_v1 = ingestion.ingest_file(v1_arch)
    r_v2 = ingestion.ingest_file(v2_pub)
    r_unemb = ingestion.ingest_file(unembedded_pub)

    # Embed draft, archived v1, and published v2 — leave r_unemb unembedded
    embedder.embed_chunks(document_id=r_draft.document_id)
    embedder.embed_chunks(document_id=r_v1.document_id)
    embedder.embed_chunks(document_id=r_v2.document_id)

    # 1. Normal retrieval excludes draft, archived, and unembedded chunks
    res_now = retriever.retrieve(
        "return",
        policy_id="POL-RET-HIST",
        max_cosine_distance=1.5,
        effective_at=datetime(2026, 6, 1, tzinfo=UTC),
    )
    assert len(res_now.results) == 1
    assert res_now.results[0].version == "2.0.0"
    assert res_now.results[0].status == PolicyStatus.PUBLISHED

    # 2. Before v2 effective_from, v2 is excluded in normal retrieval
    res_early = retriever.retrieve(
        "return",
        policy_id="POL-RET-HIST",
        max_cosine_distance=1.5,
        effective_at=datetime(2026, 3, 1, tzinfo=UTC),
    )
    assert res_early.results == []

    # 3. Normal retrieval rejects non-published status filter without include_historical=True
    with pytest.raises(ValidationError):
        retriever.retrieve("return", status=PolicyStatus.DRAFT)

    # 4. Historical/admin mode can retrieve archived v1 explicitly
    res_hist = retriever.retrieve(
        "return",
        policy_id="POL-RET-HIST",
        version="1.0.0",
        status=PolicyStatus.ARCHIVED,
        include_historical=True,
        max_cosine_distance=1.5,
    )
    assert len(res_hist.results) == 1
    assert res_hist.results[0].version == "1.0.0"
    assert res_hist.results[0].status == PolicyStatus.ARCHIVED

    # 5. Unembedded policy returns empty
    res_unemb = retriever.retrieve(
        "warranty",
        policy_id="POL-UNEMB",
        max_cosine_distance=1.5,
        effective_at=datetime(2026, 6, 1, tzinfo=UTC),
    )
    assert res_unemb.results == []
    assert r_unemb.document_id > 0

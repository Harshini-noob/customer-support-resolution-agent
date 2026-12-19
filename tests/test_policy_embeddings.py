from collections.abc import Generator
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import PolicyChunk, PolicyDocument
from app.db.session import SessionLocal, engine
from app.policies import (
    EmbeddingProvider,
    EmbeddingProviderError,
    FakeEmbeddingProvider,
    OpenAIEmbeddingProvider,
    validate_embedding_vectors,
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


class _CountingFakeProvider(FakeEmbeddingProvider):
    def __init__(self, *, model_name: str = "fake-embedding-v1", dimension: int = 768):
        super().__init__(model_name=model_name, dimension=dimension)
        self.calls = 0

    def embed_texts(self, texts):
        self.calls += 1
        return super().embed_texts(texts)


class _FlakyProvider(FakeEmbeddingProvider):
    def __init__(self, *, fail_on_call: int = 2):
        super().__init__(model_name="fake-flaky-v1", dimension=768)
        self.calls = 0
        self.fail_on_call = fail_on_call

    def embed_texts(self, texts):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise EmbeddingProviderError("Simulated transient provider failure.")
        return super().embed_texts(texts)


def test_embedding_provider_protocol_fake_and_validation() -> None:
    provider = FakeEmbeddingProvider(dimension=768)
    assert isinstance(provider, EmbeddingProvider)

    vectors = provider.embed_texts(["Return within 30 days", "Refund in minor units"])
    assert len(vectors) == 2
    assert len(vectors[0]) == 768
    assert len(vectors[1]) == 768
    assert vectors[0] != vectors[1]

    # Deterministic output
    assert provider.embed_texts(["Return within 30 days"])[0] == vectors[0]

    # Empty input rejected
    with pytest.raises(ValidationError):
        provider.embed_texts([])
    with pytest.raises(ValidationError):
        provider.embed_texts(["   "])

    # OpenAI provider fails safely when API key is missing
    openai_provider = OpenAIEmbeddingProvider(api_key="")
    with pytest.raises(EmbeddingProviderError):
        openai_provider.embed_texts(["hello"])

    # Validation rejects wrong count, wrong dimension, NaN, and Inf
    with pytest.raises(EmbeddingProviderError):
        validate_embedding_vectors([[0.1, 0.2]], expected_count=2, expected_dimension=2)
    with pytest.raises(EmbeddingProviderError):
        validate_embedding_vectors([[0.1]], expected_count=1, expected_dimension=2)
    with pytest.raises(EmbeddingProviderError):
        validate_embedding_vectors(
            [[float("nan"), 0.1]], expected_count=1, expected_dimension=2
        )
    with pytest.raises(EmbeddingProviderError):
        validate_embedding_vectors(
            [[float("inf"), 0.1]], expected_count=1, expected_dimension=2
        )


def test_batch_embedding_persistence_idempotency_and_reembedding(
    db_session: Session, tmp_path: Path
) -> None:
    iso_file = tmp_path / "iso_embed.md"
    iso_file.write_text(
        "---\n"
        "policy_id: POL-EMB-ISO\n"
        "title: Isolated Embedding Policy\n"
        "category: return\n"
        "version: 1.0.0\n"
        "status: published\n"
        "effective_from: 2026-01-01T00:00:00Z\n"
        "---\n\n"
        "## Section 1\n\nFirst section content.\n\n"
        "## Section 2\n\nSecond section content.\n\n"
        "## Section 3\n\nThird section content.\n\n"
        "## Section 4\n\nFourth section content.\n\n"
        "## Section 5\n\nFifth section content.\n",
        encoding="utf-8",
    )
    ingestion = PolicyIngestionService(db_session)
    # Ensure the real published return policy exists in this (rolled-back) transaction so
    # the final "published content unchanged" check never depends on pre-seeded DB state.
    ingestion.ingest_file(
        Path(__file__).resolve().parents[1] / "data" / "policies" / "return_policy.md"
    )
    ing_iso = ingestion.ingest_file(iso_file)
    doc_id = ing_iso.document_id

    # Verify chunks start with embedding=None safely
    repo = PolicyRepository(db_session)
    all_chunks_before = repo.list_chunks_paginated(
        document_id=doc_id, offset=0, limit=100
    )
    assert len(all_chunks_before) == 5
    assert all(c.embedding is None for c in all_chunks_before)

    # 1. Batch embedding generation (batch_size=2 exercises multi-batch paging)
    provider_v1 = _CountingFakeProvider(model_name="fake-model-v1", dimension=768)
    embed_service = PolicyEmbeddingService(db_session, provider_v1, batch_size=2)
    res_1 = embed_service.embed_chunks(document_id=doc_id)

    assert res_1.total_chunks_inspected == len(all_chunks_before)
    assert res_1.chunks_embedded == len(all_chunks_before)
    assert res_1.chunks_skipped == 0
    assert res_1.batches_processed >= 2
    assert provider_v1.calls == res_1.batches_processed

    # Verify pgvector persistence in PostgreSQL
    db_session.expire_all()
    persisted = repo.list_chunks_paginated(document_id=doc_id, offset=0, limit=100)
    for chunk in persisted:
        assert chunk.embedding is not None
        assert len(chunk.embedding) == 768
        assert chunk.embedding_model == "fake-model-v1"
        assert chunk.embedding_dimension == 768
        assert chunk.content_hash is not None
        assert chunk.embedded_at is not None

    # 2. Repeated run is idempotent (0 provider calls)
    calls_before = provider_v1.calls
    res_repeat = embed_service.embed_chunks(document_id=doc_id)
    assert res_repeat.chunks_embedded == 0
    assert res_repeat.chunks_skipped == len(all_chunks_before)
    assert provider_v1.calls == calls_before

    # 3. Model change triggers re-embedding
    provider_v2 = _CountingFakeProvider(model_name="fake-model-v2", dimension=768)
    embed_service_v2 = PolicyEmbeddingService(db_session, provider_v2, batch_size=4)
    res_v2 = embed_service_v2.embed_chunks(document_id=doc_id)
    assert res_v2.chunks_embedded == len(all_chunks_before)
    assert provider_v2.calls >= 1

    # 4. Draft chunk content change triggers re-embedding without mutating published docs
    draft_file = tmp_path / "draft_embed.md"
    draft_file.write_text(
        "---\n"
        "policy_id: POL-EMB-DRF\n"
        "title: Draft Embed Policy\n"
        "category: refund\n"
        "version: 1.0.0\n"
        "status: draft\n"
        "effective_from: 2026-01-01T00:00:00Z\n"
        "---\n\n"
        "## Rules\n\nInitial draft embedding text.\n",
        encoding="utf-8",
    )
    ing_draft = ingestion.ingest_file(draft_file)
    embed_service_v2.embed_chunks(document_id=ing_draft.document_id)

    draft_file.write_text(
        "---\n"
        "policy_id: POL-EMB-DRF\n"
        "title: Draft Embed Policy\n"
        "category: refund\n"
        "version: 1.0.0\n"
        "status: draft\n"
        "effective_from: 2026-01-01T00:00:00Z\n"
        "---\n\n"
        "## Rules\n\nUpdated draft embedding text.\n",
        encoding="utf-8",
    )
    ingestion.ingest_file(draft_file)
    res_draft_reembed = embed_service_v2.embed_chunks(document_id=ing_draft.document_id)
    assert res_draft_reembed.chunks_embedded == 1

    # Published policy content remains unchanged
    pub_doc = db_session.scalar(
        select(PolicyDocument).where(PolicyDocument.policy_id == "POL-RET-001")
    )
    assert pub_doc is not None
    assert "30 calendar days" in pub_doc.content


def test_provider_failure_rolls_back_failed_batch_and_recovers(
    db_session: Session, tmp_path: Path
) -> None:
    flaky_file = tmp_path / "flaky_embed.md"
    flaky_file.write_text(
        "---\n"
        "policy_id: POL-EMB-FLAKY\n"
        "title: Flaky Embedding Policy\n"
        "category: refund\n"
        "version: 1.0.0\n"
        "status: published\n"
        "effective_from: 2026-01-01T00:00:00Z\n"
        "---\n\n"
        "## S1\n\nSection 1.\n\n"
        "## S2\n\nSection 2.\n\n"
        "## S3\n\nSection 3.\n\n"
        "## S4\n\nSection 4.\n\n"
        "## S5\n\nSection 5.\n",
        encoding="utf-8",
    )
    ing = PolicyIngestionService(db_session).ingest_file(flaky_file)
    doc_id = ing.document_id

    flaky = _FlakyProvider(fail_on_call=2)
    service = PolicyEmbeddingService(db_session, flaky, batch_size=3)

    with pytest.raises(EmbeddingProviderError):
        service.embed_chunks(document_id=doc_id)

    # Batch 1 committed in savepoint; batch 2 failed and was NOT falsely marked embedded
    db_session.expire_all()
    chunks = PolicyRepository(db_session).list_chunks_paginated(
        document_id=doc_id, offset=0, limit=100
    )
    embedded_count = sum(1 for c in chunks if c.embedding is not None)
    unembedded_count = sum(1 for c in chunks if c.embedding is None)
    assert embedded_count == 3
    assert unembedded_count == 2

    # Recovery run embeds only the remaining unembedded chunks
    flaky.fail_on_call = 999
    recovery = service.embed_chunks(document_id=doc_id)
    assert recovery.chunks_embedded == unembedded_count
    assert recovery.chunks_skipped == 3

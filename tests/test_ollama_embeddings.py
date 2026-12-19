from collections.abc import Generator
from datetime import UTC, datetime
from unittest.mock import MagicMock

import httpx
import pytest
from sqlalchemy.orm import Session

from app.db.session import SessionLocal, engine
from app.policies import (
    EmbeddingProvider,
    EmbeddingProviderError,
    OllamaEmbeddingProvider,
    OpenAIEmbeddingProvider,
    PolicyRetriever,
    create_embedding_provider,
)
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


def _mock_httpx_response(status_code: int, payload: object) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    if status_code >= 400:
        resp.raise_for_status.side_effect = httpx.HTTPStatusError(
            "HTTP error", request=MagicMock(), response=resp
        )
    else:
        resp.raise_for_status.return_value = None
    return resp


def test_ollama_provider_success_batching_and_factory() -> None:
    provider = create_embedding_provider(
        provider="ollama", model_name="nomic-embed-text", dimension=768
    )
    assert isinstance(provider, OllamaEmbeddingProvider)
    assert isinstance(provider, EmbeddingProvider)
    assert provider.model_name == "nomic-embed-text"
    assert provider.dimension == 768

    openai_p = create_embedding_provider(
        provider="openai", model_name="text-embedding-3-small", dimension=768
    )
    assert isinstance(openai_p, OpenAIEmbeddingProvider)

    with pytest.raises(ValidationError):
        create_embedding_provider(provider="unsupported_provider")
    with pytest.raises(ValidationError):
        OllamaEmbeddingProvider(base_url="ftp://localhost:11434")
    with pytest.raises(ValidationError):
        OllamaEmbeddingProvider(dimension=0)

    fake_vecs = [[0.1] * 768, [0.2] * 768]
    mock_client = MagicMock()
    mock_client.is_closed = False
    mock_client.post.return_value = _mock_httpx_response(200, {"embeddings": fake_vecs})
    provider = OllamaEmbeddingProvider(
        model_name="nomic-embed-text",
        dimension=768,
        cache_enabled=False,
        http_client=mock_client,
    )
    out = provider.embed_texts(["chunk one", "chunk two"])

    assert len(out) == 2
    assert len(out[0]) == 768
    assert len(out[1]) == 768
    mock_client.post.assert_called_once()
    call_kwargs = mock_client.post.call_args.kwargs
    assert call_kwargs["json"] == {
        "model": "nomic-embed-text",
        "input": ["chunk one", "chunk two"],
        "keep_alive": "10m",
    }


def test_ollama_provider_error_and_dimension_validation() -> None:
    mock_client = MagicMock()
    mock_client.is_closed = False
    provider = OllamaEmbeddingProvider(
        base_url="http://localhost:11434",
        model_name="nomic-embed-text",
        dimension=768,
        cache_enabled=False,
        http_client=mock_client,
    )

    # Connection error -> EmbeddingProviderError (never fake embeddings)
    mock_client.post.side_effect = httpx.ConnectError("Connection refused")
    with pytest.raises(EmbeddingProviderError):
        provider.embed_texts(["hello"])

    # Timeout -> EmbeddingProviderError
    mock_client.post.side_effect = httpx.ReadTimeout("Read timed out")
    with pytest.raises(EmbeddingProviderError):
        provider.embed_texts(["hello"])

    # HTTP 500 -> EmbeddingProviderError
    mock_client.post.side_effect = None
    mock_client.post.return_value = _mock_httpx_response(500, {"error": "server error"})
    with pytest.raises(EmbeddingProviderError):
        provider.embed_texts(["hello"])

    # Wrong dimension (1536 instead of 768) -> EmbeddingProviderError
    mock_client.post.return_value = _mock_httpx_response(200, {"embeddings": [[0.1] * 1536]})
    with pytest.raises(EmbeddingProviderError):
        provider.embed_texts(["hello"])

    # Missing embeddings key -> EmbeddingProviderError
    mock_client.post.return_value = _mock_httpx_response(200, {"unexpected": []})
    with pytest.raises(EmbeddingProviderError):
        provider.embed_texts(["hello"])

    # NaN value -> EmbeddingProviderError
    mock_client.post.return_value = _mock_httpx_response(
        200, {"embeddings": [[float("nan")] + [0.1] * 767]}
    )
    with pytest.raises(EmbeddingProviderError):
        provider.embed_texts(["hello"])


def test_ollama_768_reembedding_and_retrieval_integration(
    db_session: Session, tmp_path
) -> None:
    # The provider uses a persistent httpx.Client (T13.6.2), so inject the fake transport
    # through ``http_client`` rather than patching module-level ``httpx.post``; otherwise
    # this test silently performs a real network call to a local Ollama daemon.
    fake_client = MagicMock()
    fake_client.is_closed = False
    provider = OllamaEmbeddingProvider(
        base_url="http://localhost:11434",
        model_name="nomic-embed-text",
        dimension=768,
        cache_enabled=False,
        http_client=fake_client,
    )

    doc_path = tmp_path / "ollama_test_policy.md"
    doc_path.write_text(
        "---\n"
        "policy_id: POL-OLLAMA-TEST\n"
        "title: Ollama Integration Return Policy\n"
        "category: return\n"
        "version: 1.0.0\n"
        "status: published\n"
        "effective_from: 2026-01-01T00:00:00Z\n"
        "---\n\n"
        "## 1. Eligibility Window\n\n"
        "Customers may return eligible items within 30 calendar days.\n\n"
        "## 2. Conditions\n\n"
        "Order must be delivered with a valid timestamp.\n",
        encoding="utf-8",
    )

    def _fake_ollama_post(url, *, json, timeout, **_kwargs):
        inputs = json["input"]
        vecs = []
        for idx, text_val in enumerate(inputs):
            v = [0.0] * 768
            if "return" in text_val.lower() or "30 calendar days" in text_val.lower():
                v[0] = 1.0
            else:
                v[(idx + 1) % 768] = 1.0
            vecs.append(v)
        return _mock_httpx_response(200, {"embeddings": vecs})

    fake_client.post.side_effect = _fake_ollama_post
    ing = PolicyIngestionService(db_session).ingest_file(doc_path)
    emb_res = PolicyEmbeddingService(
        db_session, provider, batch_size=1
    ).embed_chunks(document_id=ing.document_id)
    assert emb_res.chunks_embedded == 2
    assert emb_res.embedding_dimension == 768

    # Idempotent second run
    emb_res_2 = PolicyEmbeddingService(
        db_session, provider, batch_size=1
    ).embed_chunks(document_id=ing.document_id)
    assert emb_res_2.chunks_embedded == 0
    assert emb_res_2.chunks_skipped == 2

    # Retrieval with 768-dim vectors
    svc = PolicyRetrievalService(db_session, provider)
    ret = svc.retrieve_policy_evidence(
        "30 calendar days return",
        policy_id="POL-OLLAMA-TEST",
        max_evidence_count=3,
        max_cosine_distance=0.5,
        effective_at=datetime(2026, 6, 1, tzinfo=UTC),
    )
    assert ret.status == PolicyRetrievalStatus.EVIDENCE_FOUND
    assert len(ret.evidence) >= 1
    assert ret.diagnostics["embedding_model"] == "nomic-embed-text"

    chunks = PolicyRepository(db_session).list_chunks_paginated(
        document_id=ing.document_id, offset=0, limit=20
    )
    assert all(len(c.embedding) == 768 for c in chunks if c.embedding is not None)

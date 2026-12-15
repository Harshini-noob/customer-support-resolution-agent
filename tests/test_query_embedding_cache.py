from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
import json
import threading
import time
from typing import Any

import httpx
import pytest
from sqlalchemy.orm import Session

from app.db.models import PolicyCategory, PolicyChunk, PolicyDocument, PolicyStatus
from app.policies.embeddings import (
    EmbeddingProviderError,
    OllamaEmbeddingProvider,
    QueryEmbeddingCache,
    close_shared_embedding_clients,
    normalize_embedding_query,
    reset_shared_embedding_cache_for_tests,
)
from app.schemas.policy import PolicyRetrievalStatus
from app.services.policy_retrieval_service import PolicyRetrievalService


def _make_vec(seed: float, dim: int = 768) -> list[float]:
    return [seed] * dim


def test_normalize_embedding_query_preserves_meaningful_terms() -> None:
    raw = "  I do   not want  a refund   for order #12345!  "
    assert normalize_embedding_query(raw) == "I do not want a refund for order #12345!"


def test_cache_lru_eviction_and_ttl_expiration() -> None:
    now = [100.0]
    cache = QueryEmbeddingCache(max_size=2, ttl_seconds=10.0, clock=lambda: now[0])

    k1 = ("nomic-embed-text", 768, "q1")
    k2 = ("nomic-embed-text", 768, "q2")
    k3 = ("nomic-embed-text", 768, "q3")

    cache.put(k1, _make_vec(0.1))
    cache.put(k2, _make_vec(0.2))
    # Touch k1 so k2 becomes least-recently-used
    assert cache.get(k1) == _make_vec(0.1)

    cache.put(k3, _make_vec(0.3))
    assert cache.get(k2) is None  # k2 evicted
    assert cache.get(k1) == _make_vec(0.1)
    assert cache.get(k3) == _make_vec(0.3)

    # Advance past TTL -> expired
    now[0] = 111.0
    assert cache.get(k1) is None

    stats = cache.stats()
    assert stats["evictions"] == 1
    assert stats["expirations"] == 1
    assert stats["hits"] == 3
    assert stats["misses"] == 2


def test_cache_model_and_dimension_isolation() -> None:
    cache = QueryEmbeddingCache(max_size=10, ttl_seconds=60.0)
    k_a = ("nomic-embed-text", 768, "return policy")
    k_b = ("other-embed-model", 768, "return policy")
    k_c = ("nomic-embed-text", 384, "return policy")

    cache.put(k_a, _make_vec(0.1, 768))
    assert cache.get(k_b) is None
    assert cache.get(k_c) is None

    cache.put(k_b, _make_vec(0.2, 768))
    cache.put(k_c, _make_vec(0.3, 384))
    assert cache.get(k_a) == _make_vec(0.1, 768)
    assert cache.get(k_b) == _make_vec(0.2, 768)
    assert cache.get(k_c) == _make_vec(0.3, 384)


def test_provider_http_client_pooling_keep_alive_and_failures() -> None:
    seen_payloads: list[dict[str, Any]] = []
    client_ids: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"embeddings": [_make_vec(0.25, 4)]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cache = QueryEmbeddingCache(max_size=16, ttl_seconds=60.0)
    provider = OllamaEmbeddingProvider(
        base_url="http://localhost:11434",
        model_name="nomic-embed-text",
        dimension=4,
        keep_alive="15m",
        cache=cache,
        http_client=client,
    )
    try:
        # First call -> HTTP miss, second with extra whitespace -> cache hit
        v1 = provider.embed_texts(["refund   policy"])
        v2 = provider.embed_texts(["  refund policy  "])
        assert v1 == [_make_vec(0.25, 4)]
        assert v2 == [_make_vec(0.25, 4)]
        assert len(seen_payloads) == 1
        assert seen_payloads[0]["keep_alive"] == "15m"
        assert seen_payloads[0]["model"] == "nomic-embed-text"

        # Distinct query -> reuses same persistent client
        client_ids.append(id(provider._get_http_client()))
        provider.embed_texts(["return policy"])
        client_ids.append(id(provider._get_http_client()))
        assert len(seen_payloads) == 2
        assert client_ids[0] == client_ids[1]
    finally:
        provider.close()
        assert client.is_closed

    # Failed / invalid-dimension responses are rejected and NEVER cached
    def bad_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2]]})  # wrong dim

    bad_client = httpx.Client(transport=httpx.MockTransport(bad_handler))
    bad_cache = QueryEmbeddingCache(max_size=16, ttl_seconds=60.0)
    bad_provider = OllamaEmbeddingProvider(
        base_url="http://localhost:11434",
        model_name="nomic-embed-text",
        dimension=4,
        cache=bad_cache,
        http_client=bad_client,
    )
    try:
        with pytest.raises(EmbeddingProviderError):
            bad_provider.embed_texts(["broken dim"])
        assert bad_cache.stats()["size"] == 0
    finally:
        bad_provider.close()


def test_concurrent_identical_cache_misses_deduplicated() -> None:
    calls = 0
    calls_lock = threading.Lock()

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        with calls_lock:
            calls += 1
        time.sleep(0.05)
        return httpx.Response(200, json={"embeddings": [_make_vec(0.5, 4)]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cache = QueryEmbeddingCache(max_size=16, ttl_seconds=60.0)
    provider = OllamaEmbeddingProvider(
        base_url="http://localhost:11434",
        model_name="nomic-embed-text",
        dimension=4,
        cache=cache,
        http_client=client,
    )
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(lambda _i: provider.embed_texts(["same concurrent query"]), range(6)))
        assert calls == 1
        assert all(r == [_make_vec(0.5, 4)] for r in results)
    finally:
        provider.close()
        close_shared_embedding_clients()
        reset_shared_embedding_cache_for_tests()


def test_cached_embedding_preserves_live_policy_versions_expiration_and_citations(
    isolated_db_session: Session,
) -> None:
    now = datetime.now(UTC)
    vec = _make_vec(0.1, 768)

    # Seed v1 published policy
    doc_v1 = PolicyDocument(
        policy_id="POL-CACHE-TEST",
        title="Cache Test Return Policy v1",
        category=PolicyCategory.RETURN,
        version="v1",
        source_path="policies/cache_test_v1.md",
        content="Items may be returned within 14 days under v1.",
        content_hash="hash_cache_test_v1",
        status=PolicyStatus.PUBLISHED,
        effective_from=now - timedelta(days=5),
    )
    isolated_db_session.add(doc_v1)
    isolated_db_session.flush()
    isolated_db_session.add(
        PolicyChunk(
            document_id=doc_v1.id,
            chunk_index=0,
            content="Items may be returned within 14 days under v1.",
            token_count=10,
            embedding_model="nomic-embed-text",
            embedding=vec,
            metadata_json={"section": "Eligibility"},
        )
    )
    isolated_db_session.flush()

    http_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(200, json={"embeddings": [vec]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cache = QueryEmbeddingCache(max_size=16, ttl_seconds=60.0)
    provider = OllamaEmbeddingProvider(
        base_url="http://localhost:11434",
        model_name="nomic-embed-text",
        dimension=768,
        cache=cache,
        http_client=client,
    )
    try:
        svc = PolicyRetrievalService(isolated_db_session, provider)
        r1 = svc.retrieve_policy_evidence("return window", category=PolicyCategory.RETURN)
        assert r1.status == PolicyRetrievalStatus.EVIDENCE_FOUND
        assert r1.evidence[0].version == "v1"
        assert http_calls == 1

        # Expire v1 and publish v2 WITHOUT clearing the embedding cache
        doc_v1.effective_to = now - timedelta(minutes=1)
        doc_v2 = PolicyDocument(
            policy_id="POL-CACHE-TEST",
            title="Cache Test Return Policy v2",
            category=PolicyCategory.RETURN,
            version="v2",
            source_path="policies/cache_test_v2.md",
            content="Items may be returned within 30 days under v2.",
            content_hash="hash_cache_test_v2",
            status=PolicyStatus.PUBLISHED,
            effective_from=now - timedelta(minutes=1),
        )
        isolated_db_session.add(doc_v2)
        isolated_db_session.flush()
        isolated_db_session.add(
            PolicyChunk(
                document_id=doc_v2.id,
                chunk_index=0,
                content="Items may be returned within 30 days under v2.",
                token_count=10,
                embedding_model="nomic-embed-text",
                embedding=vec,
                metadata_json={"section": "Eligibility"},
            )
        )
        isolated_db_session.flush()

        # Second call hits embedding cache (http_calls stays 1), yet sees v2 and excludes expired v1!
        r2 = svc.retrieve_policy_evidence("return window", category=PolicyCategory.RETURN)
        assert http_calls == 1
        assert r2.status == PolicyRetrievalStatus.EVIDENCE_FOUND
        assert [e.version for e in r2.evidence] == ["v2"]
        assert "30 days under v2" in r2.evidence[0].content
    finally:
        provider.close()

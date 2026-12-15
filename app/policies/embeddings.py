from __future__ import annotations

import atexit
from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import logging
import math
import struct
import threading
from time import monotonic, perf_counter
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

import httpx

from app.core.config import settings
from app.core.exceptions import ServiceError, ValidationError
from app.llm.ollama_provider import is_loopback_url
from app.observability import log_event, start_span

logger = logging.getLogger(__name__)


class EmbeddingProviderError(ServiceError):
    """Raised when an embedding provider fails or returns malformed output."""

    error_code = "embedding_provider_error"


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Protocol for text-to-vector embedding providers."""

    @property
    def model_name(self) -> str:
        """Identifier of the embedding model."""
        ...

    @property
    def dimension(self) -> int:
        """Fixed vector dimension produced by this provider."""
        ...

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate embedding vectors for a non-empty sequence of texts."""
        ...


def validate_embedding_vectors(
    vectors: Sequence[Sequence[float]],
    *,
    expected_count: int,
    expected_dimension: int,
) -> list[list[float]]:
    """Validate vector count, dimension, and finite float values."""
    if expected_count < 0:
        raise ValidationError("expected_count must be non-negative.")
    if expected_dimension < 1:
        raise ValidationError("expected_dimension must be at least 1.")
    if len(vectors) != expected_count:
        raise EmbeddingProviderError(
            f"Embedding provider returned {len(vectors)} vectors, expected {expected_count}."
        )

    validated: list[list[float]] = []
    for idx, vec in enumerate(vectors):
        if len(vec) != expected_dimension:
            raise EmbeddingProviderError(
                f"Embedding vector at index {idx} has dimension {len(vec)}, "
                f"expected {expected_dimension}."
            )
        clean_vec: list[float] = []
        for elem in vec:
            if isinstance(elem, bool) or not isinstance(elem, (int, float)):
                raise EmbeddingProviderError(
                    f"Embedding vector at index {idx} contains non-numeric value."
                )
            fval = float(elem)
            if not math.isfinite(fval):
                raise EmbeddingProviderError(
                    f"Embedding vector at index {idx} contains NaN or infinite value."
                )
            clean_vec.append(fval)
        validated.append(clean_vec)
    return validated


def normalize_embedding_query(query: str) -> str:
    """Conservatively normalize whitespace without altering terms, IDs, or negations."""
    return " ".join(query.strip().split())


@dataclass
class _CacheEntry:
    vector: tuple[float, ...]
    expires_at: float


@dataclass
class _InFlightEntry:
    event: threading.Event = field(default_factory=threading.Event)
    vector: tuple[float, ...] | None = None
    error: BaseException | None = None


class QueryEmbeddingCache:
    """Bounded, thread-safe LRU + TTL cache for query embeddings with single-flight misses."""

    def __init__(
        self,
        *,
        max_size: int = 512,
        ttl_seconds: float = 3600.0,
        clock: Callable[[], float] = monotonic,
    ) -> None:
        if max_size < 1:
            raise ValidationError("Embedding cache max_size must be at least 1.")
        if ttl_seconds <= 0:
            raise ValidationError("Embedding cache ttl_seconds must be positive.")
        self._max_size = max_size
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._entries: OrderedDict[tuple[str, int, str], _CacheEntry] = OrderedDict()
        self._inflight: dict[tuple[str, int, str], _InFlightEntry] = {}
        self._hits = 0
        self._misses = 0
        self._expirations = 0
        self._evictions = 0

    def get(self, key: tuple[str, int, str]) -> list[float] | None:
        now = self._clock()
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            if now >= entry.expires_at:
                del self._entries[key]
                self._expirations += 1
                self._misses += 1
                return None
            self._entries.move_to_end(key)
            self._hits += 1
            return list(entry.vector)

    def put(self, key: tuple[str, int, str], vector: Sequence[float]) -> None:
        if len(vector) != key[1]:
            raise ValidationError(
                f"Cannot cache embedding with dimension {len(vector)}; expected {key[1]}."
            )
        expires_at = self._clock() + self._ttl_seconds
        frozen = tuple(float(v) for v in vector)
        with self._lock:
            if key in self._entries:
                self._entries[key] = _CacheEntry(vector=frozen, expires_at=expires_at)
                self._entries.move_to_end(key)
                return
            while len(self._entries) >= self._max_size:
                self._entries.popitem(last=False)
                self._evictions += 1
            self._entries[key] = _CacheEntry(vector=frozen, expires_at=expires_at)

    def get_or_compute(
        self,
        key: tuple[str, int, str],
        compute_fn: Callable[[], list[float]],
    ) -> tuple[list[float], bool]:
        """Return (vector, cache_hit), deduplicating concurrent identical misses."""
        now = self._clock()
        inflight: _InFlightEntry | None = None
        is_leader = False

        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                if now < entry.expires_at:
                    self._entries.move_to_end(key)
                    self._hits += 1
                    return list(entry.vector), True
                del self._entries[key]
                self._expirations += 1

            self._misses += 1
            existing = self._inflight.get(key)
            if existing is not None:
                inflight = existing
            else:
                inflight = _InFlightEntry()
                self._inflight[key] = inflight
                is_leader = True

        if not is_leader:
            inflight.event.wait()
            if inflight.error is not None:
                raise inflight.error
            if inflight.vector is None:
                raise EmbeddingProviderError("Concurrent embedding computation produced no vector.")
            return list(inflight.vector), True

        try:
            vec = compute_fn()
            if len(vec) != key[1]:
                raise EmbeddingProviderError(
                    f"Embedding vector has dimension {len(vec)}, expected {key[1]}."
                )
            frozen = tuple(float(v) for v in vec)
            expires_at = self._clock() + self._ttl_seconds
            with self._lock:
                if key in self._entries:
                    self._entries[key] = _CacheEntry(vector=frozen, expires_at=expires_at)
                    self._entries.move_to_end(key)
                else:
                    while len(self._entries) >= self._max_size:
                        self._entries.popitem(last=False)
                        self._evictions += 1
                    self._entries[key] = _CacheEntry(vector=frozen, expires_at=expires_at)
                inflight.vector = frozen
            return list(frozen), False
        except BaseException as exc:
            inflight.error = exc
            raise
        finally:
            with self._lock:
                self._inflight.pop(key, None)
            inflight.event.set()

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0
            self._expirations = 0
            self._evictions = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "size": len(self._entries),
                "max_size": self._max_size,
                "hits": self._hits,
                "misses": self._misses,
                "expirations": self._expirations,
                "evictions": self._evictions,
            }


_SHARED_EMBEDDING_CACHE: QueryEmbeddingCache | None = None
_SHARED_CACHE_LOCK = threading.Lock()
_SHARED_HTTP_CLIENTS: dict[tuple[str, float, bool], httpx.Client] = {}
_SHARED_HTTP_LOCK = threading.Lock()


def get_shared_embedding_cache() -> QueryEmbeddingCache:
    """Return the process-local shared QueryEmbeddingCache instance."""
    global _SHARED_EMBEDDING_CACHE
    with _SHARED_CACHE_LOCK:
        if _SHARED_EMBEDDING_CACHE is None:
            _SHARED_EMBEDDING_CACHE = QueryEmbeddingCache(
                max_size=settings.EMBEDDING_CACHE_MAX_SIZE,
                ttl_seconds=settings.EMBEDDING_CACHE_TTL_SECONDS,
            )
        return _SHARED_EMBEDDING_CACHE


def reset_shared_embedding_cache_for_tests() -> None:
    """Clear the process-local shared embedding cache (intended for tests)."""
    global _SHARED_EMBEDDING_CACHE
    with _SHARED_CACHE_LOCK:
        if _SHARED_EMBEDDING_CACHE is not None:
            _SHARED_EMBEDDING_CACHE.clear()
        _SHARED_EMBEDDING_CACHE = None


def _get_shared_http_client(
    *,
    base_url: str,
    timeout_seconds: float,
    trust_env: bool,
) -> httpx.Client:
    key = (base_url, timeout_seconds, trust_env)
    with _SHARED_HTTP_LOCK:
        client = _SHARED_HTTP_CLIENTS.get(key)
        if client is None or client.is_closed:
            client = httpx.Client(
                timeout=timeout_seconds,
                trust_env=trust_env,
                limits=httpx.Limits(max_keepalive_connections=10, max_connections=20),
            )
            _SHARED_HTTP_CLIENTS[key] = client
        return client


def close_shared_embedding_clients() -> None:
    """Close all shared persistent httpx.Client instances cleanly."""
    with _SHARED_HTTP_LOCK:
        for client in _SHARED_HTTP_CLIENTS.values():
            if not client.is_closed:
                client.close()
        _SHARED_HTTP_CLIENTS.clear()


atexit.register(close_shared_embedding_clients)


class OllamaEmbeddingProvider:
    """Local Ollama embedding provider using /api/embed (nomic-embed-text, 768 dims)."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model_name: str | None = None,
        dimension: int | None = None,
        timeout_seconds: float | None = None,
        keep_alive: str | int | None = None,
        cache: QueryEmbeddingCache | None = None,
        cache_enabled: bool | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        raw_url = (base_url or settings.OLLAMA_BASE_URL).strip().rstrip("/")
        if not raw_url.startswith(("http://", "https://")):
            raise ValidationError("OLLAMA_BASE_URL must start with http:// or https://.")
        self._base_url = raw_url
        self._model_name = (model_name or settings.EMBEDDING_MODEL).strip()
        if not self._model_name:
            raise ValidationError("Embedding model_name must not be empty.")
        self._dimension = (
            settings.EMBEDDING_DIMENSION if dimension is None else dimension
        )
        if self._dimension < 1:
            raise ValidationError("Embedding dimension must be at least 1.")
        self._timeout_seconds = (
            settings.OLLAMA_TIMEOUT_SECONDS
            if timeout_seconds is None
            else timeout_seconds
        )
        if self._timeout_seconds <= 0:
            raise ValidationError("OLLAMA_TIMEOUT_SECONDS must be positive.")
        self._keep_alive: str | int | None = (
            settings.EMBEDDING_KEEP_ALIVE if keep_alive is None else keep_alive
        )
        self._cache_enabled = (
            settings.EMBEDDING_CACHE_ENABLED if cache_enabled is None else cache_enabled
        )
        self._cache = cache
        self._owns_http_client = http_client is not None
        self._http_client = http_client

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def keep_alive(self) -> str | int | None:
        return self._keep_alive

    @property
    def cache(self) -> QueryEmbeddingCache | None:
        if not self._cache_enabled:
            return None
        return self._cache if self._cache is not None else get_shared_embedding_cache()

    def close(self) -> None:
        """Close an instance-owned HTTP client, if one was injected."""
        if self._owns_http_client and self._http_client is not None and not self._http_client.is_closed:
            self._http_client.close()

    def _get_http_client(self) -> httpx.Client:
        if self._http_client is not None and not self._http_client.is_closed:
            return self._http_client
        trust_env = not is_loopback_url(self._base_url)
        return _get_shared_http_client(
            base_url=self._base_url,
            timeout_seconds=self._timeout_seconds,
            trust_env=trust_env,
        )

    def _request_embeddings(self, texts: Sequence[str]) -> list[list[float]]:
        endpoint = f"{self._base_url}/api/embed"
        body: dict[str, Any] = {"model": self._model_name, "input": list(texts)}
        if self._keep_alive is not None:
            body["keep_alive"] = self._keep_alive
        client = self._get_http_client()
        try:
            response = client.post(endpoint, json=body, timeout=self._timeout_seconds)
            response.raise_for_status()
            payload = response.json()
        except httpx.TimeoutException as exc:
            raise EmbeddingProviderError(
                "Ollama embedding request timed out."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise EmbeddingProviderError(
                f"Ollama embedding request failed with HTTP {exc.response.status_code}."
            ) from exc
        except httpx.RequestError as exc:
            raise EmbeddingProviderError(
                f"Ollama embedding connection failed ({exc.__class__.__name__})."
            ) from exc
        except ValueError as exc:
            raise EmbeddingProviderError(
                "Ollama returned invalid JSON response."
            ) from exc

        if not isinstance(payload, dict) or not isinstance(
            payload.get("embeddings"), list
        ):
            raise EmbeddingProviderError(
                "Ollama response missing 'embeddings' list."
            )

        return validate_embedding_vectors(
            payload["embeddings"],
            expected_count=len(texts),
            expected_dimension=self._dimension,
        )

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            raise ValidationError("texts must not be empty.")
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValidationError("All input texts must be non-empty strings.")

        t0 = perf_counter()
        active_cache = self.cache
        if active_cache is None:
            vectors = self._request_embeddings(texts)
            self._record_embed_telemetry(
                cache_enabled=False,
                cache_hit=False,
                batch_size=len(texts),
                duration_ms=round((perf_counter() - t0) * 1000.0, 2),
                cache_stats=None,
            )
            return vectors

        if len(texts) == 1:
            norm_q = normalize_embedding_query(texts[0])
            key = (self._model_name, self._dimension, norm_q)
            vec, cache_hit = active_cache.get_or_compute(
                key, lambda: self._request_embeddings([norm_q])[0]
            )
            self._record_embed_telemetry(
                cache_enabled=True,
                cache_hit=cache_hit,
                batch_size=1,
                duration_ms=round((perf_counter() - t0) * 1000.0, 2),
                cache_stats=active_cache.stats(),
            )
            return [vec]

        results: list[list[float] | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_queries: list[str] = []
        missing_keys: list[tuple[str, int, str]] = []
        for idx, raw in enumerate(texts):
            norm_q = normalize_embedding_query(raw)
            key = (self._model_name, self._dimension, norm_q)
            cached_vec = active_cache.get(key)
            if cached_vec is not None:
                results[idx] = cached_vec
            else:
                missing_indices.append(idx)
                missing_queries.append(norm_q)
                missing_keys.append(key)

        all_hit = len(missing_indices) == 0
        if missing_queries:
            fetched = self._request_embeddings(missing_queries)
            for idx, key, vec in zip(missing_indices, missing_keys, fetched, strict=True):
                active_cache.put(key, vec)
                results[idx] = vec

        self._record_embed_telemetry(
            cache_enabled=True,
            cache_hit=all_hit,
            batch_size=len(texts),
            duration_ms=round((perf_counter() - t0) * 1000.0, 2),
            cache_stats=active_cache.stats(),
        )
        return [vec for vec in results if vec is not None]

    def _record_embed_telemetry(
        self,
        *,
        cache_enabled: bool,
        cache_hit: bool,
        batch_size: int,
        duration_ms: float,
        cache_stats: dict[str, int] | None,
    ) -> None:
        attrs: dict[str, Any] = {
            "embedding.provider": "ollama",
            "embedding.model": self._model_name,
            "embedding.dimension": self._dimension,
            "embedding.cache_enabled": cache_enabled,
            "embedding.cache_hit": cache_hit,
            "embedding.batch_size": batch_size,
            "embedding.duration_ms": duration_ms,
        }
        if cache_stats is not None:
            attrs["embedding.cache_hits"] = cache_stats["hits"]
            attrs["embedding.cache_misses"] = cache_stats["misses"]
            attrs["embedding.cache_expirations"] = cache_stats["expirations"]
            attrs["embedding.cache_evictions"] = cache_stats["evictions"]
            attrs["embedding.cache_size"] = cache_stats["size"]
        with start_span("embedding.embed_texts", attributes=attrs):
            pass
        log_event(
            logger,
            logging.DEBUG,
            "embedding.embed_texts",
            "Completed query embedding.",
            attributes=attrs,
        )


class OpenAIEmbeddingProvider:
    """OpenAI embedding provider using text-embedding-3-small by default."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model_name: str | None = None,
        dimension: int | None = None,
    ) -> None:
        self._api_key = (
            api_key
            if api_key is not None
            else (
                settings.EMBEDDING_API_KEY.get_secret_value()
                if settings.EMBEDDING_API_KEY is not None
                else None
            )
        )
        self._model_name = model_name or settings.EMBEDDING_MODEL
        self._dimension = (
            settings.EMBEDDING_DIMENSION if dimension is None else dimension
        )
        if self._dimension < 1:
            raise ValidationError("Embedding dimension must be at least 1.")

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            raise ValidationError("texts must not be empty.")
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValidationError("All input texts must be non-empty strings.")
        if not self._api_key:
            raise EmbeddingProviderError(
                "EMBEDDING_API_KEY is not configured for OpenAIEmbeddingProvider."
            )

        try:
            from openai import OpenAI

            client = OpenAI(api_key=self._api_key)
            response = client.embeddings.create(
                model=self._model_name,
                input=list(texts),
                dimensions=self._dimension,
            )
            sorted_data = sorted(response.data, key=lambda item: item.index)
            raw_vectors = [item.embedding for item in sorted_data]
        except EmbeddingProviderError:
            raise
        except Exception as exc:
            raise EmbeddingProviderError(
                f"OpenAI embedding request failed ({exc.__class__.__name__})."
            ) from exc

        return validate_embedding_vectors(
            raw_vectors,
            expected_count=len(texts),
            expected_dimension=self._dimension,
        )


class FakeEmbeddingProvider:
    """Deterministic, zero-network embedding provider for automated tests."""

    def __init__(
        self,
        *,
        model_name: str = "fake-embedding-v1",
        dimension: int = settings.EMBEDDING_DIMENSION,
    ) -> None:
        if dimension < 1:
            raise ValidationError("Embedding dimension must be at least 1.")
        self._model_name = model_name
        self._dimension = dimension

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            raise ValidationError("texts must not be empty.")
        if any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValidationError("All input texts must be non-empty strings.")

        vectors = [self._embed_one(t) for t in texts]
        return validate_embedding_vectors(
            vectors,
            expected_count=len(texts),
            expected_dimension=self._dimension,
        )

    def _embed_one(self, text: str) -> list[float]:
        raw_floats: list[float] = []
        counter = 0
        while len(raw_floats) < self._dimension:
            digest = hashlib.sha256(
                f"{self._model_name}:{counter}:{text}".encode("utf-8")
            ).digest()
            for i in range(0, len(digest), 4):
                if len(raw_floats) >= self._dimension:
                    break
                val = struct.unpack(">I", digest[i : i + 4])[0]
                raw_floats.append((val / 2147483647.5) - 1.0)
            counter += 1

        norm = math.sqrt(sum(x * x for x in raw_floats)) or 1.0
        return [x / norm for x in raw_floats]


def create_embedding_provider(
    *,
    provider: str | None = None,
    model_name: str | None = None,
    dimension: int | None = None,
) -> EmbeddingProvider:
    """Construct the configured EmbeddingProvider ('ollama' or 'openai')."""
    selected = (provider or settings.EMBEDDING_PROVIDER).strip().lower()
    if selected == "ollama":
        return OllamaEmbeddingProvider(
            model_name=model_name,
            dimension=dimension,
        )
    if selected == "openai":
        return OpenAIEmbeddingProvider(
            model_name=model_name,
            dimension=dimension,
        )
    raise ValidationError(
        f"Unsupported EMBEDDING_PROVIDER {selected!r}; expected 'ollama' or 'openai'."
    )

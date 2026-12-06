from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Sequence
from typing import Any, Protocol, runtime_checkable

import httpx

from app.core.config import settings
from app.core.exceptions import ServiceError, ValidationError
from app.llm.ollama_provider import is_loopback_url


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


class OllamaEmbeddingProvider:
    """Local Ollama embedding provider using /api/embed (nomic-embed-text, 768 dims)."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model_name: str | None = None,
        dimension: int | None = None,
        timeout_seconds: float | None = None,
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

    @property
    def base_url(self) -> str:
        return self._base_url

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

        endpoint = f"{self._base_url}/api/embed"
        post_kwargs: dict[str, Any] = {
            "json": {"model": self._model_name, "input": list(texts)},
            "timeout": self._timeout_seconds,
        }
        if is_loopback_url(self._base_url):
            post_kwargs["trust_env"] = False
        try:
            response = httpx.post(endpoint, **post_kwargs)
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

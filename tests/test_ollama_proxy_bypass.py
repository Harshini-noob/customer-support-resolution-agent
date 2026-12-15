from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest

from app.llm import (
    LLMInvalidResponseError,
    LLMMessage,
    LLMMessageRole,
    LLMRequest,
    LLMTimeoutError,
    OllamaLLMProvider,
)
from app.llm.ollama_provider import is_loopback_url
from app.policies.embeddings import EmbeddingProviderError, OllamaEmbeddingProvider


def _fake_chat_response(status_code: int = 200, payload: dict[str, Any] | None = None) -> httpx.Response:
    body = payload if payload is not None else {
        "message": {"role": "assistant", "content": "OK"},
        "done": True,
    }
    return httpx.Response(status_code=status_code, json=body)


def test_is_loopback_url_variants() -> None:
    assert is_loopback_url("http://localhost:11434") is True
    assert is_loopback_url("http://LOCALHOST:11434") is True
    assert is_loopback_url("http://127.0.0.1:11434") is True
    assert is_loopback_url("http://[::1]:11434") is True
    assert is_loopback_url("https://[::1]:11434") is True
    assert is_loopback_url("http://ollama.internal:11434") is False
    assert is_loopback_url("https://api.example.com") is False


@pytest.mark.anyio
@pytest.mark.parametrize(
    "base_url",
    [
        "http://localhost:11434",
        "http://127.0.0.1:11434",
        "http://[::1]:11434",
    ],
)
async def test_ollama_chat_loopback_uses_trust_env_false(base_url: str) -> None:
    captured: list[dict[str, Any]] = []

    class _FakeAsyncClient:
        def __init__(self, *, timeout: httpx.Timeout, trust_env: bool = True) -> None:
            captured.append({"timeout": timeout, "trust_env": trust_env})

        async def __aenter__(self) -> _FakeAsyncClient:
            return self

        async def __aexit__(self, exc_type, exc, tb) -> None:
            return None

        async def post(self, endpoint: str, *, json: dict[str, Any]) -> httpx.Response:
            assert endpoint == f"{base_url}/api/chat"
            assert json["model"] == "qwen2.5:3b"
            return _fake_chat_response()

    provider = OllamaLLMProvider(base_url=base_url, model_name="qwen2.5:3b", timeout_seconds=12.0)
    req = LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hello")])

    with patch("app.llm.ollama_provider.httpx.AsyncClient", _FakeAsyncClient):
        resp = await provider.generate(req)

    assert resp.content == "OK"
    assert len(captured) == 1
    assert captured[0]["trust_env"] is False
    assert captured[0]["timeout"].read == 12.0


@pytest.mark.anyio
async def test_ollama_chat_remote_url_preserves_trust_env_true() -> None:
    captured: list[dict[str, Any]] = []

    class _FakeAsyncClient:
        def __init__(self, *, timeout: httpx.Timeout, trust_env: bool = True) -> None:
            captured.append({"timeout": timeout, "trust_env": trust_env})

        async def __aenter__(self) -> _FakeAsyncClient:
            return self

        async def __aexit__(self, exc_type, exc, tb) -> None:
            return None

        async def post(self, endpoint: str, *, json: dict[str, Any]) -> httpx.Response:
            return _fake_chat_response()

    provider = OllamaLLMProvider(
        base_url="https://ollama.example.com:11434",
        model_name="qwen2.5:3b",
    )
    req = LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hello")])

    with patch("app.llm.ollama_provider.httpx.AsyncClient", _FakeAsyncClient):
        await provider.generate(req)

    assert len(captured) == 1
    assert captured[0]["trust_env"] is True


@pytest.mark.anyio
async def test_ollama_chat_preserves_403_and_timeout_error_handling() -> None:
    class _ForbiddenClient:
        def __init__(self, *, timeout: httpx.Timeout, trust_env: bool = True) -> None:
            assert trust_env is False

        async def __aenter__(self) -> _ForbiddenClient:
            return self

        async def __aexit__(self, exc_type, exc, tb) -> None:
            return None

        async def post(self, endpoint: str, *, json: dict[str, Any]) -> httpx.Response:
            return httpx.Response(status_code=403, text="Forbidden")

    provider = OllamaLLMProvider(base_url="http://localhost:11434", model_name="qwen2.5:3b")
    req = LLMRequest(messages=[LLMMessage(role=LLMMessageRole.USER, content="Hello")])

    with patch("app.llm.ollama_provider.httpx.AsyncClient", _ForbiddenClient):
        with pytest.raises(LLMInvalidResponseError):
            await provider.generate(req)

    class _TimeoutClient:
        def __init__(self, *, timeout: httpx.Timeout, trust_env: bool = True) -> None:
            assert trust_env is False

        async def __aenter__(self) -> _TimeoutClient:
            return self

        async def __aexit__(self, exc_type, exc, tb) -> None:
            return None

        async def post(self, endpoint: str, *, json: dict[str, Any]) -> httpx.Response:
            raise httpx.ReadTimeout("Timed out")

    with patch("app.llm.ollama_provider.httpx.AsyncClient", _TimeoutClient):
        with pytest.raises(LLMTimeoutError):
            await provider.generate(req)


@pytest.mark.parametrize(
    "base_url",
    [
        "http://localhost:11434",
        "http://127.0.0.1:11434",
        "http://[::1]:11434",
    ],
)
def test_ollama_embeddings_loopback_passes_trust_env_false(base_url: str) -> None:
    from app.policies.embeddings import close_shared_embedding_clients

    close_shared_embedding_clients()
    provider = OllamaEmbeddingProvider(
        base_url=base_url,
        model_name="nomic-embed-text",
        dimension=4,
        timeout_seconds=9.0,
        cache_enabled=False,
    )
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {"embeddings": [[0.1, 0.2, 0.3, 0.4]]}
    mock_client = MagicMock()
    mock_client.is_closed = False
    mock_client.post.return_value = mock_resp

    with patch("app.policies.embeddings.httpx.Client", return_value=mock_client) as mock_cls:
        vecs = provider.embed_texts(["return policy"])

    close_shared_embedding_clients()
    assert vecs == [[0.1, 0.2, 0.3, 0.4]]
    mock_cls.assert_called_once()
    assert mock_cls.call_args.kwargs["trust_env"] is False
    assert mock_cls.call_args.kwargs["timeout"] == 9.0


def test_ollama_embeddings_remote_url_retains_default_proxy_behavior() -> None:
    from app.policies.embeddings import close_shared_embedding_clients

    close_shared_embedding_clients()
    provider = OllamaEmbeddingProvider(
        base_url="https://ollama.example.com:11434",
        model_name="nomic-embed-text",
        dimension=4,
        cache_enabled=False,
    )
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {"embeddings": [[0.1, 0.2, 0.3, 0.4]]}
    mock_client = MagicMock()
    mock_client.is_closed = False
    mock_client.post.return_value = mock_resp

    with patch("app.policies.embeddings.httpx.Client", return_value=mock_client) as mock_cls:
        provider.embed_texts(["return policy"])

    close_shared_embedding_clients()
    assert mock_cls.call_args.kwargs["trust_env"] is True

    mock_client.post.side_effect = httpx.ConnectError("Connection refused")
    with patch("app.policies.embeddings.httpx.Client", return_value=mock_client):
        with pytest.raises(EmbeddingProviderError):
            provider.embed_texts(["return policy"])
    close_shared_embedding_clients()

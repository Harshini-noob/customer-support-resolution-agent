from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.core.config import Settings
from app.core.deployment import (
    DeploymentGuardrailError,
    detect_configured_worker_count,
    validate_runtime_deployment,
)
from app.main import app
from app.workflows import open_sqlite_checkpointer

_STRONG_SECRET = "s3cr3t-prod-signing-key-with-more-than-32-bytes!"


def _make_settings(**overrides) -> Settings:
    defaults = dict(
        _env_file=None,
        APP_ENV="development",
        DEBUG=True,
        AUTH_JWT_SECRET=None,
        POSTGRES_PASSWORD=None,
        DATABASE_URL=None,
        WORKFLOW_CHECKPOINT_BACKEND="sqlite",
        WORKFLOW_CHECKPOINT_DB_PATH="data/workflows/checkpoints.db",
    )
    defaults.update(overrides)
    return Settings(**defaults)


def _valid_prod_settings(**overrides) -> Settings:
    defaults = dict(
        _env_file=None,
        APP_ENV="production",
        DEBUG=False,
        AUTH_JWT_SECRET=SecretStr(_STRONG_SECRET),
        POSTGRES_PASSWORD=SecretStr("strong-db-pass-987654"),
        DATABASE_URL=None,
        WORKFLOW_CHECKPOINT_BACKEND="sqlite",
        WORKFLOW_CHECKPOINT_DB_PATH="data/workflows/checkpoints.db",
        METRICS_BEARER_TOKEN=SecretStr("metrics-scrape-token-0123456789"),
    )
    defaults.update(overrides)
    return Settings(**defaults)


def test_single_worker_and_dev_config_supported() -> None:
    cfg = _make_settings()
    validate_runtime_deployment(cfg, env={}, argv=["uvicorn", "app.main:app"])
    validate_runtime_deployment(
        cfg,
        env={"WEB_CONCURRENCY": "1", "UVICORN_WORKERS": "1"},
        argv=["uvicorn", "app.main:app", "--workers", "1"],
    )
    assert detect_configured_worker_count(env={}, argv=["pytest", "-w", "4"]) == (1, None)
    assert detect_configured_worker_count(env={}, argv=["python", "script.py", "--workers", "4"]) == (1, None)


@pytest.mark.parametrize(
    ("env", "argv", "expected_source"),
    [
        ({"WEB_CONCURRENCY": "2"}, ["uvicorn", "app.main:app"], "WEB_CONCURRENCY"),
        ({"UVICORN_WORKERS": "4"}, ["uvicorn", "app.main:app"], "UVICORN_WORKERS"),
        ({"GUNICORN_WORKERS": "2"}, ["gunicorn", "app.main:app"], "GUNICORN_WORKERS"),
        ({}, ["uvicorn", "app.main:app", "--workers", "2"], "cli:--workers"),
        ({}, ["uvicorn", "app.main:app", "--workers=3"], "cli:--workers"),
        ({}, ["python", "-m", "uvicorn", "app.main:app", "--workers", "2"], "cli:--workers"),
        ({}, ["gunicorn", "app.main:app", "-w", "2"], "cli:-w"),
        ({}, ["gunicorn", "app.main:app", "-w3"], "cli:-w"),
    ],
)
def test_multi_worker_configurations_fail_safely_with_actionable_message(
    env: dict[str, str],
    argv: list[str],
    expected_source: str,
) -> None:
    cfg = _valid_prod_settings()
    with pytest.raises(DeploymentGuardrailError) as exc_info:
        validate_runtime_deployment(cfg, env=env, argv=argv)
    msg = str(exc_info.value)
    assert expected_source in msg
    assert "AsyncSqliteSaver" in msg
    assert "workers=1" in msg
    assert "PostgreSQL" in msg
    assert _STRONG_SECRET not in msg
    assert "strong-db-pass-987654" not in msg


@pytest.mark.parametrize(
    ("env", "argv"),
    [
        ({"WEB_CONCURRENCY": "abc"}, ["uvicorn", "app.main:app"]),
        ({"UVICORN_WORKERS": "0"}, ["uvicorn", "app.main:app"]),
        ({}, ["uvicorn", "app.main:app", "--workers", "0"]),
        ({}, ["uvicorn", "app.main:app", "--workers", "invalid"]),
    ],
)
def test_invalid_worker_counts_fail_safely(
    env: dict[str, str], argv: list[str]
) -> None:
    with pytest.raises(DeploymentGuardrailError, match="workers=1"):
        validate_runtime_deployment(_make_settings(), env=env, argv=argv)


def test_production_debug_and_secret_safeguards_enforced_without_leaking_secrets() -> None:
    # Valid prod passes
    validate_runtime_deployment(_valid_prod_settings(), env={}, argv=["uvicorn", "app.main:app"])

    # DEBUG=True rejected
    with pytest.raises(DeploymentGuardrailError, match="DEBUG must be set to false"):
        validate_runtime_deployment(_valid_prod_settings(DEBUG=True), env={}, argv=[])

    # Missing AUTH_JWT_SECRET rejected
    with pytest.raises(DeploymentGuardrailError, match="AUTH_JWT_SECRET is not configured"):
        validate_runtime_deployment(_valid_prod_settings(AUTH_JWT_SECRET=None), env={}, argv=[])

    # Short AUTH_JWT_SECRET rejected without printing secret
    short_secret = "too-short-secret-value!"
    with pytest.raises(DeploymentGuardrailError) as exc_short:
        validate_runtime_deployment(
            _valid_prod_settings(AUTH_JWT_SECRET=SecretStr(short_secret)),
            env={},
            argv=[],
        )
    assert "at least 32 bytes" in str(exc_short.value)
    assert short_secret not in str(exc_short.value)

    # Placeholder AUTH_JWT_SECRET rejected without printing placeholder
    placeholder_jwt = "replace_with_a_strong_random_jwt_signing_secret"
    with pytest.raises(DeploymentGuardrailError) as exc_ph:
        validate_runtime_deployment(
            _valid_prod_settings(AUTH_JWT_SECRET=SecretStr(placeholder_jwt)),
            env={},
            argv=[],
        )
    assert "placeholder" in str(exc_ph.value).lower()
    assert placeholder_jwt not in str(exc_ph.value)

    # Missing DB password rejected
    with pytest.raises(DeploymentGuardrailError, match="POSTGRES_PASSWORD"):
        validate_runtime_deployment(
            _valid_prod_settings(POSTGRES_PASSWORD=None, DATABASE_URL=None),
            env={},
            argv=[],
        )

    # Placeholder DATABASE_URL rejected without leaking URL
    placeholder_url = "postgresql+psycopg://resolveai_user:your_postgres_password_here@db:5432/resolveai"
    with pytest.raises(DeploymentGuardrailError) as exc_url:
        validate_runtime_deployment(
            _valid_prod_settings(DATABASE_URL=SecretStr(placeholder_url)),
            env={},
            argv=[],
        )
    assert "DATABASE_URL" in str(exc_url.value)
    assert "your_postgres_password_here" not in str(exc_url.value)

    # Ephemeral :memory: checkpoint rejected in production
    with pytest.raises(DeploymentGuardrailError, match="WORKFLOW_CHECKPOINT_DB_PATH"):
        validate_runtime_deployment(
            _valid_prod_settings(WORKFLOW_CHECKPOINT_DB_PATH=":memory:"),
            env={},
            argv=[],
        )


def test_lifespan_startup_accepts_single_worker_and_rejects_multi_worker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("WEB_CONCURRENCY", raising=False)
    monkeypatch.delenv("UVICORN_WORKERS", raising=False)
    monkeypatch.delenv("GUNICORN_WORKERS", raising=False)

    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    monkeypatch.setenv("WEB_CONCURRENCY", "2")
    monkeypatch.setattr("app.main.settings.WORKFLOW_CHECKPOINT_BACKEND", "sqlite")
    with pytest.raises(DeploymentGuardrailError, match="WEB_CONCURRENCY=2"):
        with TestClient(app):
            pass

    monkeypatch.setattr("app.main.settings.WORKFLOW_CHECKPOINT_BACKEND", "postgres")
    validate_runtime_deployment(
        _valid_prod_settings(WORKFLOW_CHECKPOINT_BACKEND="postgres"),
        env={"WEB_CONCURRENCY": "4"},
        argv=["uvicorn", "app.main:app", "--workers", "4"],
    )


@pytest.mark.anyio
async def test_sqlite_checkpointer_lifecycle_opens_and_closes_cleanly(
    tmp_path: Path,
) -> None:
    ckpt_file = tmp_path / "nested" / "checkpoints.db"
    async with open_sqlite_checkpointer(ckpt_file) as saver:
        assert ckpt_file.exists()
        tup = await saver.aget_tuple({"configurable": {"thread_id": "nonexistent_t5"}})
        assert tup is None


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"AUTH_COOKIE_SECURE": False}, "AUTH_COOKIE_SECURE must not be false"),
        (
            {"AUTH_COOKIE_TRUSTED_ORIGINS": ["http://shop.example.com"]},
            "must use https://",
        ),
        (
            {"LLM_PROVIDER": "groq", "GROQ_API_KEY": None},
            "GROQ_API_KEY must be configured",
        ),
        (
            {"LLM_PROVIDER": "groq", "GROQ_API_KEY": SecretStr("your_groq_api_key_here")},
            "GROQ_API_KEY must be configured",
        ),
        ({"METRICS_BEARER_TOKEN": None}, "METRICS_BEARER_TOKEN must be set"),
        (
            {
                "POSTGRES_PASSWORD": None,
                "DATABASE_URL": SecretStr("postgresql+psycopg://u:changeme@db:5432/resolveai"),
            },
            "weak default password",
        ),
        (
            {
                "POSTGRES_PASSWORD": None,
                "DATABASE_URL": SecretStr("postgresql+psycopg://u@db:5432/resolveai"),
            },
            "must include a database password",
        ),
    ],
)
def test_extended_production_guardrails_fail_closed(overrides, expected) -> None:
    with pytest.raises(DeploymentGuardrailError) as exc_info:
        validate_runtime_deployment(_valid_prod_settings(**overrides), env={}, argv=["uvicorn"])
    assert expected in str(exc_info.value)
    assert "changeme" not in str(exc_info.value)


def test_extended_production_guardrails_accept_hardened_configuration() -> None:
    validate_runtime_deployment(
        _valid_prod_settings(
            AUTH_COOKIE_TRUSTED_ORIGINS=["https://support.example.com"],
            LLM_PROVIDER="groq",
            GROQ_API_KEY=SecretStr("gsk_live_example_key_value_123"),
            POSTGRES_PASSWORD=None,
            DATABASE_URL=SecretStr("postgresql+psycopg://u:Very-Strong-Pw-42@db:5432/resolveai"),
        ),
        env={},
        argv=["uvicorn"],
    )
    # Private-network metrics may be explicitly allowed without a token.
    validate_runtime_deployment(
        _valid_prod_settings(METRICS_BEARER_TOKEN=None, METRICS_ALLOW_UNAUTHENTICATED=True),
        env={},
        argv=["uvicorn"],
    )

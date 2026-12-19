from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from typing import Final

from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from app.auth.tokens import _resolve_signing_config
from app.core.config import Settings, settings
from app.core.exceptions import AuthConfigurationError

CHECKPOINT_BACKEND_TYPE: Final[str] = "sqlite_single_worker"
POSTGRES_CHECKPOINT_BACKEND_TYPE: Final[str] = "postgres_multi_worker"
SUPPORTED_DEPLOYMENT_TOPOLOGY: Final[str] = "single_instance_single_worker"
MULTI_WORKER_DEPLOYMENT_TOPOLOGY: Final[str] = "multi_worker_ready"


def get_checkpoint_backend_type(cfg: Settings | None = None) -> str:
    active = cfg or settings
    if (active.WORKFLOW_CHECKPOINT_BACKEND or "postgres").strip().lower() == "postgres":
        return POSTGRES_CHECKPOINT_BACKEND_TYPE
    return CHECKPOINT_BACKEND_TYPE


def get_deployment_topology(cfg: Settings | None = None) -> str:
    active = cfg or settings
    if (active.WORKFLOW_CHECKPOINT_BACKEND or "postgres").strip().lower() == "postgres":
        return MULTI_WORKER_DEPLOYMENT_TOPOLOGY
    return SUPPORTED_DEPLOYMENT_TOPOLOGY
MULTI_WORKER_ENV_VARS: Final[tuple[str, ...]] = (
    "WEB_CONCURRENCY",
    "UVICORN_WORKERS",
    "GUNICORN_WORKERS",
)
PRODUCTION_ENVIRONMENTS: Final[frozenset[str]] = frozenset({"production", "prod"})
MIN_PRODUCTION_JWT_SECRET_BYTES: Final[int] = 32
_WEAK_SECRET_EXACT: Final[frozenset[str]] = frozenset(
    {
        "changeme",
        "secret",
        "dev-secret",
        "test-secret",
        "password",
        "replace_with_a_strong_random_jwt_signing_secret",
        "your_postgres_password_here",
        "postgres",
        "admin",
    }
)


class DeploymentGuardrailError(RuntimeError):
    """Raised when startup detects an unsupported worker or unsafe production config."""


def _is_placeholder_secret(value: str) -> bool:
    lowered = value.strip().lower()
    if lowered in _WEAK_SECRET_EXACT:
        return True
    if lowered.startswith("replace_with_"):
        return True
    if lowered.startswith("your_") and lowered.endswith("_here"):
        return True
    return False


def _detect_cli_workers(argv: Sequence[str]) -> tuple[int, str | None]:
    if not argv:
        return 1, None
    exe = os.path.basename(argv[0]).lower()
    is_uvicorn = "uvicorn" in exe or any(
        "uvicorn" in part.lower() for part in argv[1:3]
    )
    is_gunicorn = "gunicorn" in exe or any(
        "gunicorn" in part.lower() for part in argv[1:3]
    )
    if not (is_uvicorn or is_gunicorn):
        return 1, None

    for idx, arg in enumerate(argv[1:], start=1):
        raw_val: str | None = None
        source: str | None = None
        if arg == "--workers" and idx + 1 < len(argv):
            raw_val = argv[idx + 1]
            source = "cli:--workers"
        elif arg.startswith("--workers="):
            raw_val = arg.split("=", 1)[1]
            source = "cli:--workers"
        elif is_gunicorn and arg == "-w" and idx + 1 < len(argv):
            raw_val = argv[idx + 1]
            source = "cli:-w"
        elif is_gunicorn and arg.startswith("-w") and len(arg) > 2:
            raw_val = arg[2:].lstrip("=")
            source = "cli:-w"

        if raw_val is not None and source is not None:
            try:
                parsed = int(raw_val.strip())
            except ValueError as exc:
                raise DeploymentGuardrailError(
                    f"Invalid worker count configured via {source}. "
                    "ResolveAI v1.0 supports only single-worker deployment (workers=1)."
                ) from exc
            if parsed <= 0:
                raise DeploymentGuardrailError(
                    f"Invalid worker count ({parsed}) configured via {source}. "
                    "ResolveAI v1.0 supports only single-worker deployment (workers=1)."
                )
            if parsed > 1:
                return parsed, source
    return 1, None


def detect_configured_worker_count(
    *,
    env: Mapping[str, str] | None = None,
    argv: Sequence[str] | None = None,
) -> tuple[int, str | None]:
    """Detect reliably observable multi-worker configuration from env or ASGI/WSGI CLI flags.

    Note: This cannot detect multiple independent OS processes, containers, or hosts
    running behind a load balancer without shared coordination.
    """
    active_env = os.environ if env is None else env
    for var_name in MULTI_WORKER_ENV_VARS:
        raw = active_env.get(var_name)
        if raw is None or not str(raw).strip():
            continue
        try:
            count = int(str(raw).strip())
        except ValueError as exc:
            raise DeploymentGuardrailError(
                f"Invalid integer value for {var_name}. "
                "ResolveAI v1.0 supports only single-worker deployment (workers=1)."
            ) from exc
        if count <= 0:
            raise DeploymentGuardrailError(
                f"Invalid worker count ({count}) in {var_name}. "
                "ResolveAI v1.0 supports only single-worker deployment (workers=1)."
            )
        if count > 1:
            return count, var_name

    active_argv = sys.argv if argv is None else argv
    return _detect_cli_workers(active_argv)


def _validate_production_settings(cfg: Settings) -> list[str]:
    violations: list[str] = []

    if cfg.DEBUG:
        violations.append(
            "DEBUG must be set to false when APP_ENV is production."
        )

    try:
        secret, _alg, _iss, _aud, _exp = _resolve_signing_config(cfg)
        if len(secret.encode("utf-8")) < MIN_PRODUCTION_JWT_SECRET_BYTES:
            violations.append(
                f"AUTH_JWT_SECRET must be at least {MIN_PRODUCTION_JWT_SECRET_BYTES} bytes in production."
            )
        if _is_placeholder_secret(secret):
            violations.append(
                "AUTH_JWT_SECRET must not use a placeholder or weak default value in production."
            )
    except AuthConfigurationError as exc:
        violations.append(exc.message)

    db_url = cfg.DATABASE_URL.get_secret_value().strip() if cfg.DATABASE_URL else ""
    pg_pw = (
        cfg.POSTGRES_PASSWORD.get_secret_value().strip()
        if cfg.POSTGRES_PASSWORD
        else ""
    )
    if db_url:
        try:
            url_pw = (make_url(db_url.replace("postgres://", "postgresql://", 1)).password or "").strip()
        except ArgumentError:
            url_pw = ""
            violations.append("DATABASE_URL could not be parsed.")
        if "your_postgres_password_here" in db_url.lower():
            violations.append(
                "DATABASE_URL must not contain the example placeholder password in production."
            )
        elif not url_pw and not pg_pw:
            violations.append(
                "DATABASE_URL must include a database password in production."
            )
        elif _is_placeholder_secret(url_pw or pg_pw):
            violations.append(
                "DATABASE_URL must not use a placeholder or weak default password in production."
            )
    elif not pg_pw or _is_placeholder_secret(pg_pw):
        violations.append(
            "POSTGRES_PASSWORD (or DATABASE_URL) must be configured with a non-placeholder value in production."
        )

    if cfg.AUTH_COOKIE_SECURE is False:
        violations.append(
            "AUTH_COOKIE_SECURE must not be false in production (session cookies require HTTPS)."
        )
    for origin in cfg.AUTH_COOKIE_TRUSTED_ORIGINS:
        if not origin.strip().lower().startswith("https://"):
            violations.append(
                f"AUTH_COOKIE_TRUSTED_ORIGINS entries must use https:// in production (got {origin!r})."
            )

    if cfg.LLM_PROVIDER.strip().lower() == "groq" or cfg.LLM_FALLBACK_PROVIDER.strip().lower() == "groq":
        groq_key = (
            cfg.GROQ_API_KEY.get_secret_value().strip() if cfg.GROQ_API_KEY is not None else ""
        )
        if not groq_key or _is_placeholder_secret(groq_key):
            violations.append(
                "GROQ_API_KEY must be configured when Groq is the primary or fallback LLM provider."
            )

    if cfg.METRICS_ENABLED and not cfg.METRICS_ALLOW_UNAUTHENTICATED:
        metrics_token = (
            cfg.METRICS_BEARER_TOKEN.get_secret_value().strip()
            if cfg.METRICS_BEARER_TOKEN is not None
            else ""
        )
        if not metrics_token:
            violations.append(
                "METRICS_BEARER_TOKEN must be set in production, or set "
                "METRICS_ALLOW_UNAUTHENTICATED=true when /metrics is only reachable on a private network."
            )

    backend_mode = (cfg.WORKFLOW_CHECKPOINT_BACKEND or "postgres").strip().lower()
    if backend_mode == "sqlite":
        ckpt_path = (cfg.WORKFLOW_CHECKPOINT_DB_PATH or "").strip()
        if not ckpt_path or ckpt_path == ":memory:":
            violations.append(
                "WORKFLOW_CHECKPOINT_DB_PATH must point to a persistent file path in production (not empty or ':memory:')."
            )
    elif backend_mode == "postgres":
        if cfg.WORKFLOW_CHECKPOINT_POOL_MAX_SIZE < 1 or (
            cfg.WORKFLOW_CHECKPOINT_POOL_MIN_SIZE > cfg.WORKFLOW_CHECKPOINT_POOL_MAX_SIZE
        ):
            violations.append(
                "WORKFLOW_CHECKPOINT_POOL_MIN_SIZE/MAX_SIZE must satisfy 0 <= min <= max and max >= 1."
            )
    else:
        violations.append(
            f"Unsupported WORKFLOW_CHECKPOINT_BACKEND: {backend_mode!r}."
        )

    return violations


def validate_runtime_deployment(
    cfg: Settings | None = None,
    *,
    env: Mapping[str, str] | None = None,
    argv: Sequence[str] | None = None,
) -> None:
    """Validate single-worker checkpoint constraints and production safeguards at startup."""
    active_settings = cfg or settings

    backend_mode = (active_settings.WORKFLOW_CHECKPOINT_BACKEND or "postgres").strip().lower()
    if backend_mode == "sqlite":
        worker_count, worker_source = detect_configured_worker_count(env=env, argv=argv)
        if worker_count > 1:
            raise DeploymentGuardrailError(
                f"Unsupported multi-worker configuration detected ({worker_source}={worker_count}). "
                f"ResolveAI uses AsyncSqliteSaver ({CHECKPOINT_BACKEND_TYPE}) at "
                f"'{active_settings.WORKFLOW_CHECKPOINT_DB_PATH}', which supports only "
                "single-instance, single-worker deployment (workers=1). "
                "Set worker count to 1, or set WORKFLOW_CHECKPOINT_BACKEND=postgres "
                "(PostgreSQL) before enabling multi-worker scaling."
            )

    if active_settings.APP_ENV.strip().lower() in PRODUCTION_ENVIRONMENTS:
        violations = _validate_production_settings(active_settings)
        if violations:
            details = "\n- ".join(violations)
            raise DeploymentGuardrailError(
                f"Production deployment configuration failed validation:\n- {details}"
            )

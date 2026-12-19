from functools import lru_cache
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    APP_NAME: str = "ResolveAI"
    APP_ENV: str = "development"
    DEBUG: bool = True
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "json"
    TRACING_ENABLED: bool = False
    TRACING_SERVICE_NAME: str = "resolveai"
    OTEL_EXPORTER_OTLP_ENDPOINT: str | None = None
    OTEL_EXPORTER_OTLP_PROTOCOL: str = "http/protobuf"
    METRICS_ENABLED: bool = True
    RETURN_WINDOW_DAYS: int = 30
    POLICY_CHUNK_MAX_TOKENS: int = 180
    POLICY_CHUNK_OVERLAP_TOKENS: int = 30

    POSTGRES_HOST: str = "127.0.0.1"
    POSTGRES_PORT: int = 5432
    POSTGRES_DB: str = "resolveai"
    POSTGRES_USER: str = "resolveai_user"
    POSTGRES_PASSWORD: SecretStr | None = None
    DATABASE_URL: SecretStr | None = None

    LLM_PROVIDER: str = "ollama"
    LLM_FALLBACK_PROVIDER: str = "none"
    LLM_MODEL: str = "qwen2.5:3b"
    LLM_CIRCUIT_BREAKER_FAILURE_THRESHOLD: int = 3
    LLM_CIRCUIT_BREAKER_COOLDOWN_SECONDS: float = 30.0
    LLM_CIRCUIT_BREAKER_HALF_OPEN_MAX_PROBES: int = 1
    LLM_API_KEY: SecretStr | None = None
    LLM_TIMEOUT_SECONDS: float = 60.0
    INVESTIGATION_AGENT_TIMEOUT_SECONDS: float = 120.0
    POLICY_AGENT_TIMEOUT_SECONDS: float = 120.0
    RESOLUTION_AGENT_TIMEOUT_SECONDS: float = 60.0
    LLM_TEMPERATURE: float = 0.0
    LLM_MAX_TOKENS: int = 512
    LLM_STRUCTURED_MAX_RETRIES: int = 2

    GROQ_API_KEY: SecretStr | None = None
    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    GROQ_MODEL: str = "openai/gpt-oss-20b"
    GROQ_CONNECT_TIMEOUT_SECONDS: float = 5.0
    GROQ_TIMEOUT_SECONDS: float = 30.0
    GROQ_RATE_LIMIT_MAX_RETRIES: int = 2
    GROQ_RATE_LIMIT_BASE_DELAY_SECONDS: float = 0.5
    GROQ_RATE_LIMIT_MAX_DELAY_SECONDS: float = 8.0

    EMBEDDING_PROVIDER: str = "ollama"
    EMBEDDING_MODEL: str = "nomic-embed-text"
    EMBEDDING_DIMENSION: int = 768
    EMBEDDING_API_KEY: SecretStr | None = None
    EMBEDDING_BATCH_SIZE: int = 16
    EMBEDDING_KEEP_ALIVE: str = "10m"
    EMBEDDING_CACHE_ENABLED: bool = True
    EMBEDDING_CACHE_MAX_SIZE: int = 512
    EMBEDDING_CACHE_TTL_SECONDS: float = 3600.0
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_TIMEOUT_SECONDS: float = 30.0
    POLICY_RETRIEVAL_TOP_K: int = 5
    POLICY_RETRIEVAL_MAX_DISTANCE: float = 0.85

    WORKFLOW_CHECKPOINT_BACKEND: Literal["postgres", "sqlite"] = "postgres"
    WORKFLOW_CHECKPOINT_DB_PATH: str = "data/workflows/checkpoints.db"
    WORKFLOW_CHECKPOINT_POOL_MIN_SIZE: int = 1
    WORKFLOW_CHECKPOINT_POOL_MAX_SIZE: int = 10
    # Run LangGraph's checkpoint-table DDL when each process opens its pool. Set false in
    # multi-worker deployments and run `python -m scripts.migrate` once instead, so
    # concurrent workers never race on the checkpoint migrations table.
    WORKFLOW_CHECKPOINT_AUTO_SETUP: bool = True
    WORKFLOW_MAX_INVESTIGATION_RETRIES: int = 1
    WORKFLOW_MAX_POLICY_RETRIES: int = 1
    WORKFLOW_MAX_GRAPH_STEPS: int = 15

    # T8 Risk-Based Approval & Safe Execution (integer minor units)
    AUTO_REFUND_MAX_MINOR: int = 50000
    MANDATORY_APPROVAL_REFUND_MINOR: int = 200000
    ALLOWED_AUTO_RESOLUTION_TYPES: list[str] = ["refund"]
    APPROVAL_EXPIRY_HOURS: int = 24
    ENFORCE_REVIEWER_SEPARATION_OF_DUTIES: bool = True

    # T10.2 Authentication Foundation
    AUTH_JWT_SECRET: SecretStr | None = None
    AUTH_JWT_ALGORITHM: str = "HS256"
    AUTH_JWT_ISSUER: str = "resolveai"
    AUTH_JWT_AUDIENCE: str = "resolveai-api"
    AUTH_ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    AUTH_PASSWORD_MIN_LENGTH: int = 8
    AUTH_PASSWORD_MAX_LENGTH: int = 128
    AUTH_COOKIE_NAME: str = "resolveai_access_token"
    AUTH_COOKIE_SAMESITE: Literal["lax", "strict", "none"] = "lax"
    AUTH_COOKIE_SECURE: bool | None = None
    AUTH_COOKIE_TRUSTED_ORIGINS: list[str] = []
    # Failed-login throttling per client address + email (0 disables).
    AUTH_LOGIN_MAX_FAILED_ATTEMPTS: int = 5
    AUTH_LOGIN_LOCKOUT_SECONDS: float = 900.0

    # HTTP hardening
    MAX_REQUEST_BODY_BYTES: int = 1_048_576
    SECURITY_HEADERS_ENABLED: bool = True
    # When set, GET /metrics requires "Authorization: Bearer <token>".
    METRICS_BEARER_TOKEN: SecretStr | None = None
    # Production refuses an unauthenticated /metrics unless this is explicitly true
    # (e.g. when /metrics is only reachable on a private network).
    METRICS_ALLOW_UNAUTHENTICATED: bool = False

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


settings = get_settings()

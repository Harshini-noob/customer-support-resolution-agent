from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    APP_NAME: str = "ResolveAI"
    APP_ENV: str = "development"
    DEBUG: bool = True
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
    LLM_MODEL: str = "qwen2.5:3b"
    LLM_API_KEY: SecretStr | None = None
    LLM_TIMEOUT_SECONDS: float = 60.0
    LLM_TEMPERATURE: float = 0.0
    LLM_MAX_TOKENS: int = 512
    LLM_STRUCTURED_MAX_RETRIES: int = 2

    EMBEDDING_PROVIDER: str = "ollama"
    EMBEDDING_MODEL: str = "nomic-embed-text"
    EMBEDDING_DIMENSION: int = 768
    EMBEDDING_API_KEY: SecretStr | None = None
    EMBEDDING_BATCH_SIZE: int = 16
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_TIMEOUT_SECONDS: float = 30.0
    POLICY_RETRIEVAL_TOP_K: int = 5
    POLICY_RETRIEVAL_MAX_DISTANCE: float = 0.85

    WORKFLOW_CHECKPOINT_DB_PATH: str = "data/workflows/checkpoints.db"
    WORKFLOW_MAX_INVESTIGATION_RETRIES: int = 1
    WORKFLOW_MAX_POLICY_RETRIES: int = 1
    WORKFLOW_MAX_GRAPH_STEPS: int = 15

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

"""Application configuration using Pydantic Settings."""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Medical RAG & Clinical AI Assistant"
    app_env: str = "development"
    debug: bool = True

    storage_backend: str = "memory"
    ai_provider_mode: str = "mock"  # "mock" or "cloud"
    embedding_provider_mode: str = "local"  # "local" or "cloud"

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    gemini_api_key: str = ""
    anthropic_api_key: str = ""

    model_1_name: str = "gpt-4o-mini"
    model_2_name: str = "gpt-4o"
    model_3_name: str = "gpt-4o-mini"
    model_3_base_url: str = ""
    model_3_api_key: str = ""
    model_4_name: str = ""
    fallback_models: str = ""
    medgemma_base_url: str = ""
    medgemma_api_key: str = "ollama"
    medgemma_model_name: str = "medgemma2:e4b"
    medgemma_admin_token: str = ""
    embedding_model: str = "text-embedding-3-small"

    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/medical_rag"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "medical_knowledge_v1"

    chunk_size_chars: int = 1200
    chunk_overlap_chars: int = 200


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()

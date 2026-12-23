"""Application settings loaded from environment variables and .env."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime configuration for the AI Tutor backend."""

    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AI Tutor RAG API"
    app_version: str = "1.0.0"

    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")
    llm_timeout_seconds: float = Field(default=30.0, alias="LLM_TIMEOUT_SECONDS")

    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", alias="EMBEDDING_MODEL")
    top_k: int = Field(default=4, ge=1, le=20, alias="TOP_K")
    image_top_k: int = Field(default=4, ge=1, le=10, alias="IMAGE_TOP_K")
    chunk_size: int = Field(default=600, ge=150, le=2000, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=100, ge=0, le=500, alias="CHUNK_OVERLAP")
    max_extracted_images: int = Field(
        default=40, ge=1, le=100, alias="MAX_EXTRACTED_IMAGES"
    )
    caption_batch_size: int = Field(
        default=5, ge=1, le=10, alias="CAPTION_BATCH_SIZE"
    )
    min_extracted_chars: int = Field(default=50, ge=10, alias="MIN_EXTRACTED_CHARS")
    max_upload_mb: int = Field(default=25, ge=1, le=100, alias="MAX_UPLOAD_MB")

    similarity_threshold: float = Field(
        default=0.55, ge=0.0, le=1.0, alias="SIMILARITY_THRESHOLD"
    )
    image_similarity_threshold: float = Field(
        default=0.40, ge=0.0, le=1.0, alias="IMAGE_SIMILARITY_THRESHOLD"
    )

    storage_dir: str = Field(default="storage", alias="STORAGE_DIR")
    allowed_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        alias="ALLOWED_ORIGINS",
    )

    @property
    def storage_path(self) -> Path:
        """Resolved absolute path to the FAISS topic storage directory."""
        path = Path(self.storage_dir)
        return path if path.is_absolute() else (BACKEND_DIR / path).resolve()

    @property
    def cors_origins(self) -> list[str]:
        """Parse comma-separated or JSON-array ALLOWED_ORIGINS safely."""
        raw = self.allowed_origins.strip()
        if not raw:
            return []
        if raw.startswith("["):
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return [str(item).strip() for item in parsed if str(item).strip()]
            except json.JSONDecodeError:
                pass
        return [origin.strip() for origin in raw.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()

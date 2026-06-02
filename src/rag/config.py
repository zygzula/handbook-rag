from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_base_url: str | None = Field(default=None, alias="OPENAI_BASE_URL")

    chat_model: str = Field(default="gpt-4o-mini", alias="RAG_CHAT_MODEL")
    embedding_model: str = Field(
        default="text-embedding-3-small", alias="RAG_EMBEDDING_MODEL"
    )

    pdf_path: str = Field(default="data/employee_handbook.pdf", alias="RAG_PDF_PATH")
    persist_dir: str = Field(default=".chroma", alias="RAG_PERSIST_DIR")
    collection_name: str = Field(
        default="employee_handbook", alias="RAG_COLLECTION_NAME"
    )

    chunk_size: int = Field(default=1000, alias="RAG_CHUNK_SIZE")
    chunk_overlap: int = Field(default=150, alias="RAG_CHUNK_OVERLAP")
    retrieval_k: int = Field(default=4, alias="RAG_RETRIEVAL_K")
    min_relevance: float = Field(default=0.2, alias="RAG_MIN_RELEVANCE")


@lru_cache
def get_settings() -> Settings:
    return Settings()

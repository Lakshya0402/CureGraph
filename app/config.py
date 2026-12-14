from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "CureGraph Medical RAG API"
    app_version: str = "1.0.0"
    environment: str = Field(default="development", description="development | staging | production")
    debug: bool = False
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: str = "*"

    # Security
    api_key: Optional[str] = Field(
        default=None,
        description="Optional API key required in X-API-Key or Authorization: Bearer header",
    )

    # External LLM / Search / Tracing Keys
    cohere_api_key: Optional[str] = None
    tavily_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    langchain_api_key: Optional[str] = None
    langchain_tracing_v2: bool = False
    langchain_endpoint: str = "https://api.smith.langchain.com"
    langchain_project: str = "curegraph-rag"
    user_agent: str = "CureGraphRAG/1.0"

    # Model Settings
    cohere_model: str = "command-r-plus-08-2024"
    cohere_embedding_model: str = "embed-english-v3.0"
    llm_temperature: float = 0.0

    # Vector Store (ChromaDB)
    chroma_persist_dir: str = "./chroma_db"
    chroma_collection_name: str = "medical_files"
    chroma_host: Optional[str] = Field(
        default=None,
        description="Optional remote Chroma HTTP server host (overrides local persist dir)",
    )
    chroma_port: int = 8000
    chroma_ssl: bool = False

    # AWS S3 Persistence for ChromaDB (optional)
    aws_region: str = "us-east-1"
    s3_chroma_bucket: Optional[str] = None
    s3_chroma_prefix: str = "chroma_db"

    # RAG Graph Behavior
    retriever_k: int = 5
    max_retries: int = 2
    use_final_answer_grader: bool = False
    graph_recursion_limit: int = 15
    tavily_max_results: int = 5

    @property
    def cors_origins_list(self) -> List[str]:
        raw = self.cors_origins.strip()
        if not raw or raw == "*":
            return ["*"]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]

    @property
    def chroma_path(self) -> Path:
        return Path(self.chroma_persist_dir).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

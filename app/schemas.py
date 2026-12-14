from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, HttpUrl


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="User question for CureGraph RAG")
    include_sources: bool = Field(default=True, description="Include retrieved source snippets and URLs")


class SourceDocument(BaseModel):
    source: Optional[str] = None
    title: Optional[str] = None
    content_preview: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    question: str
    resolved_question: str
    answer: str
    safety: str = Field(description="safe | unsafe | unknown")
    route: Optional[str] = Field(default=None, description="vectorstore | web_search | llm_fallback | safety_block")
    retries: int = 0
    warning: Optional[str] = None
    steps: List[str] = Field(default_factory=list)
    sources: List[SourceDocument] = Field(default_factory=list)
    latency_ms: float


class IngestRequest(BaseModel):
    urls: List[HttpUrl] = Field(default_factory=list, description="Medical guideline/article URLs to ingest")
    texts: List[str] = Field(default_factory=list, description="Raw text documents to ingest directly")
    source_label: str = Field(default="manual_ingest", description="Source metadata label for raw texts")
    sync_to_s3: bool = Field(default=True, description="If S3_CHROMA_BUCKET is set, sync updated DB to S3")


class IngestResponse(BaseModel):
    status: str
    documents_loaded: int
    chunks_added: int
    failed_urls: List[Dict[str, str]] = Field(default_factory=list)
    s3_synced: bool = False


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    environment: str


class ReadinessResponse(BaseModel):
    status: str
    checks: Dict[str, bool]
    details: Dict[str, str] = Field(default_factory=dict)


class StatsResponse(BaseModel):
    collection_name: str
    document_count: int
    storage_mode: str
    s3_bucket: Optional[str] = None

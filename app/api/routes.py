from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.documents import Document

from app.api.deps import (
    get_app_settings,
    get_graph_service,
    get_vectorstore_manager,
    require_api_key,
)
from app.config import Settings
from app.graph import CureGraphService
from app.ingest import ingest_content
from app.schemas import (
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    ReadinessResponse,
    SourceDocument,
    StatsResponse,
)
from app.vectorstore import VectorStoreManager

logger = logging.getLogger(__name__)

router = APIRouter()


def _serialize_sources(documents: List[Document]) -> List[SourceDocument]:
    sources: List[SourceDocument] = []
    seen = set()
    for doc in documents:
        meta = dict(doc.metadata or {})
        source_id = (meta.get("source"), doc.page_content[:120])
        if source_id in seen:
            continue
        seen.add(source_id)
        sources.append(
            SourceDocument(
                source=meta.get("source"),
                title=meta.get("title"),
                content_preview=doc.page_content[:400],
                metadata=meta,
            )
        )
    return sources


def _build_query_response(
    original_question: str,
    state: Dict[str, Any],
    include_sources: bool,
    latency_ms: float,
) -> QueryResponse:
    docs = state.get("documents") or []
    return QueryResponse(
        question=original_question,
        resolved_question=state.get("question", original_question),
        answer=state.get("generation", ""),
        safety=state.get("safety", "unknown"),
        route=state.get("route"),
        retries=int(state.get("retries", 0)),
        warning=state.get("warning"),
        steps=list(state.get("steps", [])),
        sources=_serialize_sources(docs) if include_sources else [],
        latency_ms=round(latency_ms, 2),
    )


@router.get("/health", response_model=HealthResponse, tags=["System"])
async def health(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
    """Fast liveness probe for AWS ALB / ECS / App Runner."""
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
    )


@router.get("/ready", response_model=ReadinessResponse, tags=["System"])
async def ready(
    settings: Settings = Depends(get_app_settings),
    vectorstore_manager: VectorStoreManager = Depends(get_vectorstore_manager),
):
    """Readiness probe verifying API keys and Chroma vectorstore connectivity."""
    checks: Dict[str, bool] = {
        "cohere_api_key": bool(settings.cohere_api_key),
        "tavily_api_key": bool(settings.tavily_api_key),
        "vectorstore": False,
    }
    details: Dict[str, str] = {}

    if checks["cohere_api_key"]:
        try:
            count = await run_in_threadpool(vectorstore_manager.get_document_count)
            checks["vectorstore"] = True
            details["collection"] = settings.chroma_collection_name
            details["document_count"] = str(count)
        except Exception as exc:
            logger.warning("Readiness vectorstore check failed: %s", exc)
            details["vectorstore_error"] = str(exc)
    else:
        details["vectorstore_error"] = "Skipped because COHERE_API_KEY is not configured."

    all_ready = all(checks.values())
    payload = ReadinessResponse(
        status="ready" if all_ready else "not_ready",
        checks=checks,
        details=details,
    )
    if not all_ready:
        return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=payload.model_dump())
    return payload


@router.get(
    "/api/v1/stats",
    response_model=StatsResponse,
    dependencies=[Depends(require_api_key)],
    tags=["Vectorstore"],
)
async def stats(
    settings: Settings = Depends(get_app_settings),
    vectorstore_manager: VectorStoreManager = Depends(get_vectorstore_manager),
) -> StatsResponse:
    """Return vectorstore statistics."""
    try:
        count = await run_in_threadpool(vectorstore_manager.get_document_count)
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    return StatsResponse(
        collection_name=settings.chroma_collection_name,
        document_count=count,
        storage_mode=vectorstore_manager.storage_mode,
        s3_bucket=settings.s3_chroma_bucket,
    )


@router.post(
    "/api/v1/query",
    response_model=QueryResponse,
    dependencies=[Depends(require_api_key)],
    tags=["RAG"],
)
async def query_rag(
    payload: QueryRequest,
    graph_service: CureGraphService = Depends(get_graph_service),
) -> QueryResponse:
    """Execute the CureGraph Adaptive Medical RAG workflow."""
    started = time.perf_counter()
    try:
        state = await run_in_threadpool(graph_service.invoke, payload.question)
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Error processing RAG query")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    latency_ms = (time.perf_counter() - started) * 1000
    return _build_query_response(payload.question, state, payload.include_sources, latency_ms)


@router.post(
    "/api/v1/query/stream",
    dependencies=[Depends(require_api_key)],
    tags=["RAG"],
)
async def query_rag_stream(
    payload: QueryRequest,
    graph_service: CureGraphService = Depends(get_graph_service),
) -> StreamingResponse:
    """Stream node-by-node LangGraph execution via Server-Sent Events (SSE)."""

    def event_generator():
        started = time.perf_counter()
        merged_state: Dict[str, Any] = dict(graph_service.initial_state(payload.question))
        try:
            for chunk in graph_service.stream(payload.question):
                for node_name, node_update in chunk.items():
                    if isinstance(node_update, dict):
                        merged_state.update(node_update)
                    event_data = {
                        "node": node_name,
                        "safety": merged_state.get("safety"),
                        "route": merged_state.get("route"),
                        "retries": merged_state.get("retries", 0),
                    }
                    yield f"event: step\ndata: {json.dumps(event_data)}\n\n"

            latency_ms = (time.perf_counter() - started) * 1000
            final_payload = _build_query_response(
                payload.question,
                merged_state,
                payload.include_sources,
                latency_ms,
            ).model_dump()
            yield f"event: complete\ndata: {json.dumps(final_payload)}\n\n"
        except Exception as exc:
            logger.exception("Error streaming RAG query")
            yield f"event: error\ndata: {json.dumps({'detail': str(exc)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@router.post(
    "/api/v1/ingest",
    response_model=IngestResponse,
    dependencies=[Depends(require_api_key)],
    tags=["Ingestion"],
)
async def ingest_documents(
    payload: IngestRequest,
    settings: Settings = Depends(get_app_settings),
    vectorstore_manager: VectorStoreManager = Depends(get_vectorstore_manager),
) -> IngestResponse:
    """Ingest medical URLs or raw text documents into the Chroma vectorstore."""
    if not payload.urls and not payload.texts:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide at least one URL or text snippet to ingest.",
        )
    try:
        result = await run_in_threadpool(
            ingest_content,
            settings,
            vectorstore_manager,
            [str(u) for u in payload.urls],
            payload.texts,
            payload.source_label,
            payload.sync_to_s3,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Error ingesting documents")
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc

    return IngestResponse(**result)

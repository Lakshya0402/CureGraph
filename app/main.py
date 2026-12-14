from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from app.api.routes import router as api_router
from app.config import Settings, get_settings
from app.graph import CureGraphService
from app.logging_config import configure_logging
from app.vectorstore import VectorStoreManager, sync_chroma_from_s3

logger = logging.getLogger(__name__)
BASE_DIR = Path(__file__).resolve().parent.parent


def _configure_runtime_env(settings: Settings) -> None:
    os.environ.setdefault("USER_AGENT", settings.user_agent)
    if settings.langchain_tracing_v2 and settings.langchain_api_key:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_ENDPOINT"] = settings.langchain_endpoint
        os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key
        os.environ["LANGCHAIN_PROJECT"] = settings.langchain_project


def create_app(settings: Settings | None = None) -> FastAPI:
    active_settings = settings or get_settings()
    configure_logging(level=active_settings.log_level, environment=active_settings.environment)
    _configure_runtime_env(active_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("Starting %s (%s)", active_settings.app_name, active_settings.environment)
        if active_settings.s3_chroma_bucket and not active_settings.chroma_host:
            try:
                sync_chroma_from_s3(active_settings)
            except Exception as exc:
                logger.warning("Initial S3 Chroma sync failed: %s", exc)
        yield
        logger.info("Shutting down %s", active_settings.app_name)

    app = FastAPI(
        title=active_settings.app_name,
        version=active_settings.app_version,
        description="Production backend for CureGraph Adaptive Medical RAG (LangGraph + Chroma + Cohere + Tavily).",
        lifespan=lifespan,
    )

    app.state.settings = active_settings
    app.state.vectorstore_manager = VectorStoreManager(active_settings)
    app.state.graph_service = CureGraphService(
        settings=active_settings,
        vectorstore_manager=app.state.vectorstore_manager,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        started = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - started) * 1000, 2)
        response.headers["X-Request-ID"] = request_id
        if request.url.path != "/health":
            logger.info(
                "%s %s -> %s (%.2fms)",
                request.method,
                request.url.path,
                response.status_code,
                duration_ms,
                extra={"request_id": request_id},
            )
        return response

    app.include_router(api_router)

    @app.get("/", include_in_schema=False)
    async def root():
        return JSONResponse(
            {
                "service": active_settings.app_name,
                "version": active_settings.app_version,
                "docs": "/docs",
                "health": "/health",
                "ready": "/ready",
                "graph_viewer": "/graph",
            }
        )

    @app.get("/graph", include_in_schema=False)
    async def graph_viewer():
        viewer = BASE_DIR / "mediguru_graph_viewer.html"
        if viewer.exists():
            return FileResponse(viewer)
        return JSONResponse({"detail": "Graph viewer not found"}, status_code=404)

    @app.get("/mediguru_adaptive_rag_graph.svg", include_in_schema=False)
    async def graph_svg():
        svg = BASE_DIR / "mediguru_adaptive_rag_graph.svg"
        if svg.exists():
            return FileResponse(svg, media_type="image/svg+xml")
        return JSONResponse({"detail": "Graph SVG not found"}, status_code=404)

    return app


app = create_app()

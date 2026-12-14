from __future__ import annotations

import secrets
from typing import Optional

from fastapi import Depends, Header, HTTPException, Request, status

from app.config import Settings
from app.graph import CureGraphService
from app.vectorstore import VectorStoreManager


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_vectorstore_manager(request: Request) -> VectorStoreManager:
    return request.app.state.vectorstore_manager


def get_graph_service(request: Request) -> CureGraphService:
    return request.app.state.graph_service


def require_api_key(
    settings: Settings = Depends(get_app_settings),
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> None:
    """Enforce API key authentication when API_KEY is configured."""
    expected = settings.api_key
    if not expected:
        return

    candidate = x_api_key
    if not candidate and authorization and authorization.lower().startswith("bearer "):
        candidate = authorization[7:].strip()

    if not candidate or not secrets.compare_digest(candidate, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )

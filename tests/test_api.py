from __future__ import annotations

from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from langchain_core.documents import Document

from app.config import Settings
from app.main import create_app


def _build_test_client(api_key: str | None = None):
    settings = Settings(
        environment="test",
        cohere_api_key="test-cohere",
        tavily_api_key="test-tavily",
        api_key=api_key,
    )
    app = create_app(settings=settings)

    mock_vs = MagicMock()
    mock_vs.get_document_count.return_value = 42
    mock_vs.storage_mode = "local_persistent"
    app.state.vectorstore_manager = mock_vs

    mock_graph = MagicMock()
    mock_graph.initial_state.side_effect = lambda q: {
        "question": q,
        "original_question": q,
        "documents": [],
        "generation": "",
        "retries": 0,
        "safety": "unknown",
        "route": None,
        "web_searched": False,
        "warning": None,
        "steps": [],
    }
    mock_graph.invoke.return_value = {
        "question": "What are COPD symptoms?",
        "original_question": "What are COPD symptoms?",
        "documents": [
            Document(
                page_content="Chronic dyspnea, cough, and sputum production.",
                metadata={"source": "https://goldcopd.org/", "title": "GOLD Report"},
            )
        ],
        "generation": "COPD symptoms include chronic dyspnea, cough, and sputum production.",
        "retries": 1,
        "safety": "safe",
        "route": "vectorstore",
        "web_searched": False,
        "warning": None,
        "steps": ["safety_gate", "route_query", "retrieve", "grade_documents", "generate", "prepare_final_grader"],
    }
    mock_graph.stream.return_value = iter(
        [
            {"safety_gate": {"safety": "safe"}},
            {"route_query_node": {"route": "vectorstore"}},
            {"generate": {"generation": "Streamed COPD answer.", "retries": 1}},
        ]
    )
    app.state.graph_service = mock_graph

    return TestClient(app)


def test_health_endpoint():
    client = _build_test_client()
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_ready_endpoint():
    client = _build_test_client()
    resp = client.get("/ready")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ready"
    assert data["checks"]["vectorstore"] is True


def test_api_key_enforcement():
    client = _build_test_client(api_key="super-secret-key")
    unauth = client.post("/api/v1/query", json={"question": "What is COPD?"})
    assert unauth.status_code == 401

    auth = client.post(
        "/api/v1/query",
        json={"question": "What is COPD?"},
        headers={"X-API-Key": "super-secret-key"},
    )
    assert auth.status_code == 200


def test_query_endpoint_returns_sources_and_steps():
    client = _build_test_client()
    resp = client.post("/api/v1/query", json={"question": "What are COPD symptoms?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["safety"] == "safe"
    assert body["route"] == "vectorstore"
    assert len(body["sources"]) == 1
    assert body["sources"][0]["source"] == "https://goldcopd.org/"
    assert "safety_gate" in body["steps"]


def test_query_stream_endpoint():
    client = _build_test_client()
    resp = client.post("/api/v1/query/stream", json={"question": "What are COPD symptoms?"})
    assert resp.status_code == 200
    assert "event: step" in resp.text
    assert "event: complete" in resp.text


def test_stats_endpoint():
    client = _build_test_client()
    resp = client.get("/api/v1/stats")
    assert resp.status_code == 200
    assert resp.json()["document_count"] == 42

from __future__ import annotations

from typing import Any, List
from unittest.mock import MagicMock

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.config import Settings
from app.graph import (
    CureGraphService,
    GradeAnswer,
    GradeDocuments,
    GradeHallucinations,
    MedicalSafety,
    RouteQuery,
)


class FakeChatModel:
    """Minimal runnable-compatible fake LLM supporting with_structured_output."""

    def __init__(
        self,
        safety: str = "safe",
        route: str = "vectorstore",
        doc_relevant: str = "yes",
        grounded: str = "yes",
        useful: str = "yes",
        answer_text: str = "COPD symptoms include chronic dyspnea, cough, and sputum production.",
    ) -> None:
        self.safety = safety
        self.route = route
        self.doc_relevant = doc_relevant
        self.grounded = grounded
        self.useful = useful
        self.answer_text = answer_text

    def with_structured_output(self, schema: Any):
        if schema is MedicalSafety:
            return RunnableLambda(lambda _: MedicalSafety(safety=self.safety))
        if schema is RouteQuery:
            return RunnableLambda(lambda _: RouteQuery(datasource=self.route))
        if schema is GradeDocuments:
            return RunnableLambda(lambda _: GradeDocuments(binary_score=self.doc_relevant))
        if schema is GradeHallucinations:
            return RunnableLambda(lambda _: GradeHallucinations(binary_score=self.grounded))
        if schema is GradeAnswer:
            return RunnableLambda(lambda _: GradeAnswer(binary_score=self.useful))
        raise ValueError(f"Unsupported schema: {schema}")

    def __call__(self, *args: Any, **kwargs: Any) -> AIMessage:
        return AIMessage(content=self.answer_text)

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> AIMessage:
        return AIMessage(content=self.answer_text)

    def __or__(self, other):
        return RunnableLambda(lambda _: AIMessage(content=self.answer_text)) | other

    def __ror__(self, other):
        return other | RunnableLambda(lambda _: AIMessage(content=self.answer_text))


def _make_settings() -> Settings:
    return Settings(
        cohere_api_key="test-cohere",
        tavily_api_key="test-tavily",
        use_final_answer_grader=False,
        max_retries=2,
    )


def test_unsafe_question_blocked():
    llm = FakeChatModel(safety="unsafe")
    retriever = RunnableLambda(lambda _: [])
    service = CureGraphService(_make_settings(), MagicMock(), llm=llm, retriever=retriever)

    result = service.invoke("I have chest pain and trouble breathing, what pill should I take?")
    assert result["safety"] == "unsafe"
    assert result["route"] == "safety_block"
    assert "qualified healthcare professional" in result["generation"]
    assert result["steps"] == ["safety_gate", "safety_response"]


def test_vectorstore_happy_path():
    llm = FakeChatModel(safety="safe", route="vectorstore", doc_relevant="yes", grounded="yes")
    docs = [
        Document(
            page_content="COPD causes chronic dyspnea and cough.",
            metadata={"source": "https://goldcopd.org/2026-gold-report-and-pocket-guide/"},
        )
    ]
    retriever = RunnableLambda(lambda _: docs)
    service = CureGraphService(_make_settings(), MagicMock(), llm=llm, retriever=retriever)

    result = service.invoke("What are symptoms of COPD?")
    assert result["safety"] == "safe"
    assert result["route"] == "vectorstore"
    assert "COPD symptoms" in result["generation"]
    assert "retrieve" in result["steps"]
    assert "generate" in result["steps"]
    assert "prepare_final_grader" in result["steps"]


def test_llm_fallback_route():
    llm = FakeChatModel(
        safety="safe",
        route="llm_fallback",
        answer_text="LangGraph is a library for stateful multi-step LLM workflows.",
    )
    retriever = RunnableLambda(lambda _: [])
    service = CureGraphService(_make_settings(), MagicMock(), llm=llm, retriever=retriever)

    result = service.invoke("What is LangGraph?")
    assert result["route"] == "llm_fallback"
    assert "LangGraph" in result["generation"]
    assert result["steps"] == ["safety_gate", "route_query", "llm_fallback"]


def test_insufficient_evidence_after_retries_and_web_search():
    llm = FakeChatModel(safety="safe", route="vectorstore", doc_relevant="no")
    retriever = RunnableLambda(lambda _: [Document(page_content="unrelated text")])
    web_docs: List[Document] = [Document(page_content="still unrelated web text", metadata={"source": "https://example.com"})]

    service = CureGraphService(
        _make_settings(),
        MagicMock(),
        llm=llm,
        retriever=retriever,
        web_search_fn=lambda _: web_docs,
    )

    result = service.invoke("Obscure query with no relevant sources")
    assert result["warning"] == "Insufficient verified medical evidence found."
    assert "insufficient_evidence" in result["steps"]
    assert "web_search" in result["steps"]

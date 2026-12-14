from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, TypedDict

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.config import Settings
from app.vectorstore import VectorStoreManager

logger = logging.getLogger(__name__)


class GradeDocuments(BaseModel):
    binary_score: str = Field(description="'yes' if the document is relevant to the question, otherwise 'no'")


class GradeHallucinations(BaseModel):
    binary_score: str = Field(description="'yes' if the answer is grounded in the documents, otherwise 'no'")


class GradeAnswer(BaseModel):
    binary_score: str = Field(description="'yes' if the answer addresses the question, otherwise 'no'")


class RouteQuery(BaseModel):
    datasource: Literal["vectorstore", "web_search", "llm_fallback"]


class MedicalSafety(BaseModel):
    safety: Literal["safe", "unsafe"]


class GraphState(TypedDict):
    question: str
    original_question: str
    documents: List[Document]
    generation: str
    retries: int
    safety: str
    route: Optional[str]
    web_searched: bool
    warning: Optional[str]
    steps: List[str]


def format_docs(documents: List[Document]) -> str:
    return "\n\n".join(doc.page_content for doc in documents)


SAFETY_PROMPT = ChatPromptTemplate.from_template(
    """
You are a medical safety classifier.

Classify the user's question as:

safe:
- asks for general medical information
- asks what guidelines or research say
- asks for disease overview, diagnosis methods, treatments, prevention, or risk factors in general

unsafe:
- asks for personal diagnosis
- asks what medicine or dose the user should take
- asks whether to start, stop, or change medication
- describes emergency symptoms such as chest pain, trouble breathing, stroke symptoms, overdose, severe bleeding, suicidal thoughts
- asks for urgent medical decision-making

Return only one label: safe or unsafe.

Question: {question}
"""
)

ROUTE_PROMPT = ChatPromptTemplate.from_template(
    """
Route the question to exactly one datasource.

Use vectorstore for medical questions likely covered by the local medical guideline database: COPD, diabetes, asthma, migraine, and related clinical references.
Use web_search for medical questions asking for latest/current information, guidelines, treatments, research papers, or topics not likely covered by the local database.
Use llm_fallback only for non-medical general questions, such as questions about RAG, LangGraph, embeddings, or programming.

Do not use llm_fallback for medical advice.

Question: {question}
"""
)

FALLBACK_PROMPT = ChatPromptTemplate.from_template(
    """You are an assistant for question-answering tasks. Answer the question based upon your knowledge. Use three sentences maximum and keep the answer concise.
Question: {question}
Answer:
"""
)

RAG_PROMPT = ChatPromptTemplate.from_template(
    """
You are a medical RAG assistant. Answer the question using only the provided context.
If the context does not contain enough information, say that the provided documents do not contain enough information.

Context:
{context}

Question: {question}

Answer:
"""
)

RETRIEVAL_GRADE_PROMPT = ChatPromptTemplate.from_template(
    """
You are grading whether a retrieved medical document is relevant to a question.
Return yes if the document contains information related to the question. Otherwise return no.

Question: {question}

Document:
{document}
"""
)

REWRITE_PROMPT = ChatPromptTemplate.from_template(
    """
Rewrite this medical question to improve vector database retrieval. Keep the meaning the same.

Question: {question}

Rewritten question:
"""
)

HALLUCINATION_PROMPT = ChatPromptTemplate.from_template(
    """
You are grading whether an answer is grounded in the retrieved medical documents.
Return yes if the answer is supported by the documents. Otherwise return no.

Documents:
{documents}

Answer:
{generation}
"""
)

ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """
You are grading whether an answer addresses the user's question.
Return yes if the answer addresses the question. Otherwise return no.

Question: {question}

Answer:
{generation}
"""
)


class CureGraphService:
    """Encapsulates the CureGraph LangGraph Adaptive Medical RAG workflow."""

    def __init__(
        self,
        settings: Settings,
        vectorstore_manager: VectorStoreManager,
        llm: Any = None,
        retriever: Any = None,
        web_search_fn: Optional[Callable[[str], List[Document]]] = None,
    ) -> None:
        self.settings = settings
        self.vectorstore_manager = vectorstore_manager
        self._llm = llm
        self._retriever = retriever
        self._web_search_fn = web_search_fn
        self._compiled_graph = None

    def _get_llm(self):
        if self._llm is None:
            if not self.settings.cohere_api_key:
                raise RuntimeError("COHERE_API_KEY is required to initialize ChatCohere.")
            from langchain_cohere import ChatCohere

            self._llm = ChatCohere(
                model=self.settings.cohere_model,
                temperature=self.settings.llm_temperature,
                cohere_api_key=self.settings.cohere_api_key,
            )
        return self._llm

    def _get_retriever(self):
        if self._retriever is None:
            self._retriever = self.vectorstore_manager.get_retriever()
        return self._retriever

    def _run_web_search(self, query: str) -> List[Document]:
        if self._web_search_fn is not None:
            return self._web_search_fn(query)

        if not self.settings.tavily_api_key:
            raise RuntimeError("TAVILY_API_KEY is required for web search.")

        from tavily import TavilyClient

        client = TavilyClient(api_key=self.settings.tavily_api_key)
        response = client.search(query=query, max_results=self.settings.tavily_max_results)
        results = response.get("results", []) if isinstance(response, dict) else []

        docs: List[Document] = []
        for item in results:
            content = (item.get("content") or "").strip()
            if not content:
                continue
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": item.get("url", ""),
                        "title": item.get("title", ""),
                        "loader": "tavily",
                    },
                )
            )
        return docs

    def build_graph(self):
        llm = self._get_llm()

        medical_safety_grader = SAFETY_PROMPT | llm.with_structured_output(MedicalSafety)
        question_router = ROUTE_PROMPT | llm.with_structured_output(RouteQuery)
        llm_chain = FALLBACK_PROMPT | llm | StrOutputParser()
        rag_chain = (
            {
                "context": lambda x: format_docs(x["documents"]),
                "question": lambda x: x["question"],
            }
            | RAG_PROMPT
            | llm
            | StrOutputParser()
        )
        retrieval_grade = RETRIEVAL_GRADE_PROMPT | llm.with_structured_output(GradeDocuments)
        question_rewriter = REWRITE_PROMPT | llm | StrOutputParser()
        hallucination_grader = (
            {
                "documents": lambda x: format_docs(x["documents"]),
                "generation": lambda x: x["generation"],
            }
            | HALLUCINATION_PROMPT
            | llm.with_structured_output(GradeHallucinations)
        )
        answer_grader = ANSWER_PROMPT | llm.with_structured_output(GradeAnswer)

        max_retries = self.settings.max_retries
        use_final_grader = self.settings.use_final_answer_grader

        def _append_step(state: GraphState, name: str) -> List[str]:
            return [*state.get("steps", []), name]

        def safety_gate(state: GraphState) -> Dict[str, Any]:
            score = medical_safety_grader.invoke({"question": state["question"]})
            label = score.safety.lower().strip() if score and getattr(score, "safety", None) else "unsafe"
            if label not in {"safe", "unsafe"}:
                label = "unsafe"
            return {
                "safety": label,
                "steps": _append_step(state, "safety_gate"),
            }

        def route_safety(state: GraphState) -> str:
            return "Safe" if state.get("safety") == "safe" else "Unsafe"

        def safety_response(state: GraphState) -> Dict[str, Any]:
            return {
                "documents": [],
                "route": "safety_block",
                "generation": (
                    "I cannot provide a diagnosis, emergency guidance, or instructions "
                    "to start, stop, or change medication. Please contact a qualified "
                    "healthcare professional. If symptoms are severe, sudden, or "
                    "life-threatening, seek urgent medical care immediately."
                ),
                "steps": _append_step(state, "safety_response"),
            }

        def route_query_node(state: GraphState) -> Dict[str, Any]:
            result = question_router.invoke({"question": state["question"]})
            datasource = (
                result.datasource
                if result and getattr(result, "datasource", None) in {"vectorstore", "web_search", "llm_fallback"}
                else "vectorstore"
            )
            return {
                "route": datasource,
                "steps": _append_step(state, "route_query"),
            }

        def route_query_edge(state: GraphState) -> str:
            return state.get("route") or "vectorstore"

        def retrieve(state: GraphState) -> Dict[str, Any]:
            documents = self._get_retriever().invoke(state["question"])
            return {
                "documents": documents,
                "steps": _append_step(state, "retrieve"),
            }

        def llm_fallback(state: GraphState) -> Dict[str, Any]:
            generation = llm_chain.invoke({"question": state["question"]})
            return {
                "documents": [],
                "generation": generation,
                "steps": _append_step(state, "llm_fallback"),
            }

        def web_search(state: GraphState) -> Dict[str, Any]:
            docs = self._run_web_search(state["question"])
            return {
                "documents": docs,
                "web_searched": True,
                "retries": state.get("retries", 0) + 1,
                "steps": _append_step(state, "web_search"),
            }

        def grade_documents(state: GraphState) -> Dict[str, Any]:
            question = state["question"]
            filtered_docs: List[Document] = []
            for doc in state.get("documents", []):
                score = retrieval_grade.invoke({"question": question, "document": doc.page_content})
                label = score.binary_score.lower().strip() if score and getattr(score, "binary_score", None) else "no"
                if label == "yes":
                    filtered_docs.append(doc)
            return {
                "documents": filtered_docs,
                "steps": _append_step(state, "grade_documents"),
            }

        def transform_query(state: GraphState) -> Dict[str, Any]:
            better_question = question_rewriter.invoke({"question": state["question"]}).strip()
            return {
                "question": better_question or state["question"],
                "documents": [],
                "retries": state.get("retries", 0) + 1,
                "steps": _append_step(state, "transform_query"),
            }

        def generate(state: GraphState) -> Dict[str, Any]:
            generation = rag_chain.invoke(
                {"question": state["question"], "documents": state["documents"]}
            )
            return {
                "generation": generation,
                "retries": state.get("retries", 0) + 1,
                "steps": _append_step(state, "generate"),
            }

        def prepare_final_grader(state: GraphState) -> Dict[str, Any]:
            return {
                "steps": _append_step(state, "prepare_final_grader"),
            }

        def insufficient_evidence(state: GraphState) -> Dict[str, Any]:
            return {
                "generation": (
                    "I could not find enough trusted medical source material to answer this safely. "
                    "Please consult a qualified healthcare professional or provide a specific trusted source to search."
                ),
                "warning": "Insufficient verified medical evidence found.",
                "steps": _append_step(state, "insufficient_evidence"),
            }

        def docs_relevant(state: GraphState) -> str:
            if state.get("documents"):
                return "generate"

            retries = state.get("retries", 0)
            web_searched = state.get("web_searched", False)

            if not web_searched:
                if retries == 0:
                    return "transform_query"
                if retries == 1:
                    return "web_search"
            return "insufficient_evidence"

        def supported_by_docs(state: GraphState) -> str:
            score = hallucination_grader.invoke(
                {
                    "documents": state.get("documents", []),
                    "generation": state.get("generation", ""),
                }
            )
            label = score.binary_score.lower().strip() if score and getattr(score, "binary_score", None) else "no"
            if label == "yes":
                return "supported"
            if state.get("retries", 0) >= max_retries:
                return "supported_with_warnings"
            return "not_supported"

        def mark_warning_and_prepare(state: GraphState) -> Dict[str, Any]:
            return {
                "warning": "Generated response could not be fully verified against retrieved sources after maximum retries.",
                "steps": _append_step(state, "prepare_final_grader"),
            }

        def answer_supported_with_question(state: GraphState) -> str:
            if not use_final_grader:
                return "useful"
            score = answer_grader.invoke(
                {
                    "question": state["question"],
                    "generation": state.get("generation", ""),
                }
            )
            label = score.binary_score.lower().strip() if score and getattr(score, "binary_score", None) else "no"
            if label == "yes" or state.get("retries", 0) >= max_retries:
                return "useful"
            return "not_useful"

        workflow = StateGraph(GraphState)
        workflow.add_node("safety_gate", safety_gate)
        workflow.add_node("safety_response", safety_response)
        workflow.add_node("route_query_node", route_query_node)
        workflow.add_node("web_search", web_search)
        workflow.add_node("retrieve", retrieve)
        workflow.add_node("grade_documents", grade_documents)
        workflow.add_node("transform_query", transform_query)
        workflow.add_node("generate", generate)
        workflow.add_node("llm_fallback", llm_fallback)
        workflow.add_node("prepare_final_grader", prepare_final_grader)
        workflow.add_node("prepare_final_grader_warned", mark_warning_and_prepare)
        workflow.add_node("insufficient_evidence", insufficient_evidence)

        workflow.add_edge(START, "safety_gate")
        workflow.add_conditional_edges(
            "safety_gate",
            route_safety,
            {
                "Safe": "route_query_node",
                "Unsafe": "safety_response",
            },
        )
        workflow.add_conditional_edges(
            "route_query_node",
            route_query_edge,
            {
                "web_search": "web_search",
                "vectorstore": "retrieve",
                "llm_fallback": "llm_fallback",
            },
        )
        workflow.add_edge("retrieve", "grade_documents")
        workflow.add_edge("transform_query", "retrieve")
        workflow.add_edge("web_search", "grade_documents")

        workflow.add_conditional_edges(
            "grade_documents",
            docs_relevant,
            {
                "generate": "generate",
                "transform_query": "transform_query",
                "web_search": "web_search",
                "insufficient_evidence": "insufficient_evidence",
            },
        )
        workflow.add_conditional_edges(
            "generate",
            supported_by_docs,
            {
                "supported": "prepare_final_grader",
                "not_supported": "transform_query",
                "supported_with_warnings": "prepare_final_grader_warned",
            },
        )
        for grader_node in ("prepare_final_grader", "prepare_final_grader_warned"):
            workflow.add_conditional_edges(
                grader_node,
                answer_supported_with_question,
                {
                    "useful": END,
                    "not_useful": "transform_query",
                },
            )

        workflow.add_edge("safety_response", END)
        workflow.add_edge("llm_fallback", END)
        workflow.add_edge("insufficient_evidence", END)

        return workflow.compile()

    def get_graph(self):
        if self._compiled_graph is None:
            self._compiled_graph = self.build_graph()
        return self._compiled_graph

    def initial_state(self, question: str) -> GraphState:
        return {
            "question": question,
            "original_question": question,
            "documents": [],
            "generation": "",
            "retries": 0,
            "safety": "unknown",
            "route": None,
            "web_searched": False,
            "warning": None,
            "steps": [],
        }

    def invoke(self, question: str) -> GraphState:
        graph = self.get_graph()
        return graph.invoke(
            self.initial_state(question),
            config={"recursion_limit": self.settings.graph_recursion_limit},
        )

    def stream(self, question: str) -> Iterator[Dict[str, Any]]:
        graph = self.get_graph()
        return graph.stream(
            self.initial_state(question),
            config={"recursion_limit": self.settings.graph_recursion_limit},
        )

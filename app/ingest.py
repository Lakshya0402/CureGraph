from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

from bs4 import BeautifulSoup
import httpx
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import Settings
from app.vectorstore import VectorStoreManager, upload_chroma_to_s3

logger = logging.getLogger(__name__)


def _load_with_docling(url: str) -> List[Document]:
    try:
        from docling.document_converter import DocumentConverter
    except ImportError:
        return []

    converter = DocumentConverter()
    result = converter.convert(url)
    markdown = result.document.export_to_markdown()
    if markdown and markdown.strip():
        return [
            Document(
                page_content=markdown,
                metadata={"source": url, "loader": "docling", "content_type": "markdown"},
            )
        ]
    return []


def _load_with_http(url: str, user_agent: str) -> List[Document]:
    headers = {
        "User-Agent": user_agent,
        "Accept": "text/html,application/xhtml+xml,text/plain,*/*",
    }
    with httpx.Client(timeout=20.0, follow_redirects=True, headers=headers) as client:
        response = client.get(url)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")
        raw_text = response.text

    if "html" in content_type.lower():
        soup = BeautifulSoup(raw_text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        title = soup.title.string.strip() if soup.title and soup.title.string else None
        cleaned = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    else:
        title = None
        cleaned = raw_text.strip()

    if not cleaned:
        return []

    metadata: Dict[str, Any] = {"source": url, "loader": "httpx_bs4", "content_type": content_type}
    if title:
        metadata["title"] = title
    return [Document(page_content=cleaned, metadata=metadata)]


def load_url_documents(url: str, user_agent: str) -> List[Document]:
    """Load a URL using Docling if available, falling back to HTTP + BeautifulSoup."""
    try:
        docs = _load_with_docling(url)
        if docs:
            return docs
    except Exception as exc:
        logger.warning("Docling conversion failed for %s: %s; falling back to HTTP loader.", url, exc)

    return _load_with_http(url, user_agent=user_agent)


def ingest_content(
    settings: Settings,
    vectorstore_manager: VectorStoreManager,
    urls: List[str] | None = None,
    texts: List[str] | None = None,
    source_label: str = "manual_ingest",
    sync_to_s3: bool = True,
) -> Dict[str, Any]:
    """Ingest URLs and/or raw texts into ChromaDB."""
    docs: List[Document] = []
    failed_urls: List[Dict[str, str]] = []

    for url in urls or []:
        try:
            loaded = load_url_documents(url, user_agent=settings.user_agent)
            if not loaded:
                failed_urls.append({"url": url, "error": "No extractable text content"})
            else:
                docs.extend(loaded)
        except Exception as exc:
            logger.exception("Failed loading URL %s", url)
            failed_urls.append({"url": url, "error": str(exc)})

    for idx, text in enumerate(texts or []):
        stripped = text.strip()
        if stripped:
            docs.append(
                Document(
                    page_content=stripped,
                    metadata={"source": source_label, "chunk_origin": f"text_{idx}", "loader": "raw_text"},
                )
            )

    if not docs:
        return {
            "status": "no_documents_loaded",
            "documents_loaded": 0,
            "chunks_added": 0,
            "failed_urls": failed_urls,
            "s3_synced": False,
        }

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size=512, chunk_overlap=30)
    chunks = splitter.split_documents(docs)

    vectorstore = vectorstore_manager.get_vectorstore()
    vectorstore.add_documents(chunks)

    s3_synced = False
    if sync_to_s3 and settings.s3_chroma_bucket and not settings.chroma_host:
        s3_synced = upload_chroma_to_s3(settings)

    return {
        "status": "ok",
        "documents_loaded": len(docs),
        "chunks_added": len(chunks),
        "failed_urls": failed_urls,
        "s3_synced": s3_synced,
    }

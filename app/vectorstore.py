from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from app.config import Settings

logger = logging.getLogger(__name__)


def _chroma_has_data(persist_dir: Path) -> bool:
    sqlite_file = persist_dir / "chroma.sqlite3"
    return sqlite_file.exists() and sqlite_file.stat().st_size > 0


def sync_chroma_from_s3(settings: Settings, force: bool = False) -> bool:
    """Download Chroma persistence files from S3 when S3_CHROMA_BUCKET is configured."""
    if not settings.s3_chroma_bucket:
        return False

    target_dir = settings.chroma_path
    if not force and _chroma_has_data(target_dir):
        logger.info("Local Chroma database already exists at %s; skipping S3 download.", target_dir)
        return False

    try:
        import boto3
    except ImportError:
        logger.warning("boto3 is not installed; cannot sync Chroma database from S3.")
        return False

    target_dir.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3", region_name=settings.aws_region)
    prefix = settings.s3_chroma_prefix.strip("/")
    paginator = s3.get_paginator("list_objects_v2")

    downloaded = 0
    for page in paginator.paginate(Bucket=settings.s3_chroma_bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            rel = key[len(prefix):].lstrip("/") if prefix else key
            if not rel:
                continue
            dest = target_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(settings.s3_chroma_bucket, key, str(dest))
            downloaded += 1

    logger.info(
        "Synced %d Chroma objects from s3://%s/%s to %s",
        downloaded,
        settings.s3_chroma_bucket,
        prefix,
        target_dir,
    )
    return downloaded > 0


def upload_chroma_to_s3(settings: Settings) -> bool:
    """Upload local Chroma persistence directory to S3."""
    if not settings.s3_chroma_bucket:
        return False

    source_dir = settings.chroma_path
    if not source_dir.exists():
        logger.warning("Chroma directory %s does not exist; nothing to upload.", source_dir)
        return False

    try:
        import boto3
    except ImportError:
        logger.warning("boto3 is not installed; cannot upload Chroma database to S3.")
        return False

    s3 = boto3.client("s3", region_name=settings.aws_region)
    prefix = settings.s3_chroma_prefix.strip("/")
    uploaded = 0

    for path in source_dir.rglob("*"):
        if path.is_file():
            rel = path.relative_to(source_dir).as_posix()
            key = f"{prefix}/{rel}" if prefix else rel
            s3.upload_file(str(path), settings.s3_chroma_bucket, key)
            uploaded += 1

    logger.info(
        "Uploaded %d Chroma files from %s to s3://%s/%s",
        uploaded,
        source_dir,
        settings.s3_chroma_bucket,
        prefix,
    )
    return uploaded > 0


class VectorStoreManager:
    """Manages Cohere embeddings and ChromaDB connection."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._embeddings = None
        self._vectorstore = None

    def get_embeddings(self):
        if self._embeddings is None:
            if not self.settings.cohere_api_key:
                raise RuntimeError("COHERE_API_KEY is required to initialize CohereEmbeddings.")
            from langchain_cohere import CohereEmbeddings

            self._embeddings = CohereEmbeddings(
                model=self.settings.cohere_embedding_model,
                cohere_api_key=self.settings.cohere_api_key,
            )
        return self._embeddings

    def get_vectorstore(self):
        if self._vectorstore is None:
            from langchain_chroma import Chroma

            embeddings = self.get_embeddings()
            if self.settings.chroma_host:
                import chromadb

                client = chromadb.HttpClient(
                    host=self.settings.chroma_host,
                    port=self.settings.chroma_port,
                    ssl=self.settings.chroma_ssl,
                )
                self._vectorstore = Chroma(
                    client=client,
                    collection_name=self.settings.chroma_collection_name,
                    embedding_function=embeddings,
                )
                logger.info(
                    "Connected to remote Chroma at %s:%s (collection=%s)",
                    self.settings.chroma_host,
                    self.settings.chroma_port,
                    self.settings.chroma_collection_name,
                )
            else:
                persist_dir = self.settings.chroma_path
                persist_dir.mkdir(parents=True, exist_ok=True)
                self._vectorstore = Chroma(
                    persist_directory=str(persist_dir),
                    embedding_function=embeddings,
                    collection_name=self.settings.chroma_collection_name,
                )
                logger.info(
                    "Initialized local Chroma at %s (collection=%s)",
                    persist_dir,
                    self.settings.chroma_collection_name,
                )
        return self._vectorstore

    def get_retriever(self, k: Optional[int] = None):
        search_k = k or self.settings.retriever_k
        return self.get_vectorstore().as_retriever(search_kwargs={"k": search_k})

    def get_document_count(self) -> int:
        vs = self.get_vectorstore()
        return int(vs._collection.count())

    @property
    def storage_mode(self) -> str:
        if self.settings.chroma_host:
            return "remote_http"
        if self.settings.s3_chroma_bucket:
            return "local_with_s3_sync"
        return "local_persistent"

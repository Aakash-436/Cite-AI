"""ChromaDB vector store manager for PDF knowledge base and 55-doc curated corpus."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from src.config import (
    CORPUS_55_PATH,
    CORPUS_COLLECTION_NAME,
    DEFAULT_CHROMA_DIR,
    DEFAULT_TOP_K,
    PDF_COLLECTION_NAME,
)
from src.embeddings import get_embeddings


@dataclass(frozen=True)
class SearchMatch:
    """One retrieved document chunk along with its normalized similarity score."""

    document: Document
    similarity_score: float


@dataclass(frozen=True)
class CollectionStats:
    """Summary metadata for a ChromaDB collection."""

    collection_name: str
    chunk_count: int
    sources: tuple[str, ...]


class ChromaVectorStoreManager:
    """Manages persistent ChromaDB collections using LangChain's `Chroma` wrapper."""

    def __init__(
        self,
        *,
        persist_directory: Path | str = DEFAULT_CHROMA_DIR,
        embedding_provider: str = "local",
        api_key: str | None = None,
        embeddings: Embeddings | None = None,
    ) -> None:
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        if embeddings is not None:
            self.embeddings = embeddings
            self.embedding_label = embeddings.__class__.__name__
        else:
            self.embeddings, self.embedding_label = get_embeddings(
                provider=embedding_provider,
                api_key=api_key,
            )

    def _open_collection(self, collection_name: str) -> Chroma:
        return Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.persist_directory),
            collection_metadata={"hnsw:space": "cosine"},
        )

    def add_documents(
        self,
        collection_name: str,
        documents: list[Document],
        *,
        ids: list[str] | None = None,
    ) -> int:
        """Upsert `documents` into `collection_name` and return the count indexed."""
        if not documents:
            return 0
        store = self._open_collection(collection_name)
        doc_ids = ids or [
            str(doc.metadata.get("chunk_id") or doc.metadata.get("id") or f"doc_{i}")
            for i, doc in enumerate(documents)
        ]
        # Delete any matching IDs first so re-uploading the same PDF stays idempotent.
        existing = store.get(ids=doc_ids)
        if existing and existing.get("ids"):
            store.delete(ids=existing["ids"])
        store.add_documents(documents=documents, ids=doc_ids)
        return len(documents)

    def clear_collection(self, collection_name: str) -> None:
        """Delete and recreate a Chroma collection cleanly."""
        store = self._open_collection(collection_name)
        store.delete_collection()

    def get_stats(self, collection_name: str) -> CollectionStats:
        """Return chunk count and unique source names stored in `collection_name`."""
        store = self._open_collection(collection_name)
        raw = store.get(include=["metadatas"])
        metadatas: list[dict[str, Any]] = raw.get("metadatas") or []
        sources = sorted(
            {
                str(meta.get("source") or meta.get("category") or "unknown")
                for meta in metadatas
                if isinstance(meta, dict)
            }
        )
        return CollectionStats(
            collection_name=collection_name,
            chunk_count=len(raw.get("ids") or []),
            sources=tuple(sources),
        )

    def similarity_search(
        self,
        collection_name: str,
        query: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        where_filter: dict[str, Any] | None = None,
    ) -> list[SearchMatch]:
        """Run semantic similarity search and return matches sorted by descending score."""
        cleaned = query.strip()
        if not cleaned:
            return []
        stats = self.get_stats(collection_name)
        if stats.chunk_count == 0:
            return []

        store = self._open_collection(collection_name)
        k = min(top_k, stats.chunk_count)
        kwargs: dict[str, Any] = {"k": k}
        if where_filter:
            kwargs["filter"] = where_filter
        raw_hits = store.similarity_search_with_score(cleaned, **kwargs)
        matches = [
            SearchMatch(
                document=doc,
                similarity_score=round(max(0.0, min(1.0, 1.0 - float(distance))), 4),
            )
            for doc, distance in raw_hits
        ]
        matches.sort(key=lambda item: item.similarity_score, reverse=True)
        return matches

    def index_curated_corpus(
        self,
        corpus_path: Path = CORPUS_55_PATH,
        collection_name: str = CORPUS_COLLECTION_NAME,
    ) -> int:
        """Load the 55+ curated JSON documents and upsert them into ChromaDB."""
        records = json.loads(corpus_path.read_text(encoding="utf-8"))
        documents = [
            Document(
                page_content=f"{item['title']}\n\n{item['content']}",
                metadata={
                    "id": item["id"],
                    "title": item["title"],
                    "category": item["category"],
                    "source": item["source"],
                    "page": 1,
                },
            )
            for item in records
        ]
        ids = [str(item["id"]) for item in records]
        return self.add_documents(collection_name, documents, ids=ids)

    @staticmethod
    def release_sqlite_locks() -> None:
        """Clear Chroma shared system cache (helpful before deleting temp dirs on Windows)."""
        from chromadb.api.client import SharedSystemClient

        SharedSystemClient.clear_system_cache()


def default_pdf_collection() -> str:
    """Return the default collection name used for uploaded PDFs."""
    return PDF_COLLECTION_NAME

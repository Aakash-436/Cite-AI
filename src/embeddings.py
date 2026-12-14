"""Embedding provider factory: fast local ONNX MiniLM default + optional Gemini embeddings."""

import hashlib
import math
import re
from typing import Iterable

from langchain_core.embeddings import Embeddings

from src.config import GEMINI_API_VERSION, GEMINI_EMBEDDING_MODEL, resolve_api_key


class LocalHashFallbackEmbeddings(Embeddings):
    """Deterministic 384-dim offline fallback embeddings using token + char-trigram hashing."""

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        normalized = text.lower().strip()
        words = re.findall(r"[a-z0-9_]+", normalized)
        features = list(words)
        # Include character trigrams so partial/inflected words retain similarity.
        for word in words:
            if len(word) >= 3:
                features.extend(word[i : i + 3] for i in range(len(word) - 2))

        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


class LocalOnnxEmbeddings(Embeddings):
    """LangChain wrapper around ChromaDB's local `ONNXMiniLM_L6_V2` with offline fallback."""

    def __init__(self) -> None:
        self._ef = None
        self._fallback = LocalHashFallbackEmbeddings(dimensions=384)
        self.backend_name = "Local ONNX (all-MiniLM-L6-v2)"

        try:
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

            ef = DefaultEmbeddingFunction()
            # Probe once to ensure cached ONNX model loads without network failure.
            ef(["probe"])
            self._ef = ef
        except Exception:  # noqa: BLE001 - Fall back seamlessly when offline without cached ONNX.
            self._ef = None
            self.backend_name = "Local Deterministic Hash (Offline Fallback)"

    def _batch_embed(self, texts: Iterable[str]) -> list[list[float]]:
        items = [t if t.strip() else " " for t in texts]
        if self._ef is None:
            return self._fallback.embed_documents(items)
        raw = self._ef(items)
        return [[float(x) for x in vec] for vec in raw]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._batch_embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._batch_embed([text])[0]


def get_embeddings(
    provider: str = "local",
    api_key: str | None = None,
) -> tuple[Embeddings, str]:
    """Return `(embeddings_instance, display_label)` for `'local'` or `'gemini'`."""
    normalized = provider.strip().lower()
    if normalized == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        resolved_key = resolve_api_key(api_key)
        emb = GoogleGenerativeAIEmbeddings(
            model=GEMINI_EMBEDDING_MODEL,
            google_api_key=resolved_key,
            api_version=GEMINI_API_VERSION,
        )
        return emb, f"Google Gemini ({GEMINI_EMBEDDING_MODEL})"

    local_emb = LocalOnnxEmbeddings()
    return local_emb, local_emb.backend_name

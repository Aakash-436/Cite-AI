"""Central configuration, model options, paths, and API key helpers for CiteAI."""

from dataclasses import dataclass
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SAMPLE_PDF_DIR = DATA_DIR / "sample_pdfs"
CORPUS_55_PATH = DATA_DIR / "knowledge_corpus_55.json"
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "chroma_db"

PDF_COLLECTION_NAME = "citeai_pdf_knowledge_base"
CORPUS_COLLECTION_NAME = "citeai_corpus_55_docs"

DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"
RECOMMENDED_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3-flash-preview",
    "gemini-3.8-flash",
    "gemini-3-pro-preview",
)
GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
GEMINI_API_VERSION = "v1beta"

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_TOP_K = 4


class ConfigError(RuntimeError):
    """Raised when required runtime configuration (such as an API key) is missing."""


@dataclass(frozen=True)
class RuntimeSettings:
    """Resolved runtime configuration passed across RAG, memory, and agent layers."""

    api_key: str
    model: str = DEFAULT_GEMINI_MODEL
    temperature: float = 0.2
    embedding_provider: str = "local"
    top_k: int = DEFAULT_TOP_K


def resolve_api_key(explicit_key: str | None = None) -> str:
    """Return a Gemini API key from the explicit UI input or `GEMINI_API_KEY` env var."""
    key = (explicit_key or "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise ConfigError(
            "Missing Gemini API key. Add GEMINI_API_KEY to `.env` or paste it in the sidebar."
        )
    return key


def build_gemini_chat_model(
    *,
    api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    temperature: float = 0.2,
    max_output_tokens: int = 1500,
):
    """Create a configured `ChatGoogleGenerativeAI` instance using `v1beta` for preview support."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    resolved_key = resolve_api_key(api_key)
    chosen_model = model.strip() or DEFAULT_GEMINI_MODEL
    return ChatGoogleGenerativeAI(
        model=chosen_model,
        google_api_key=resolved_key,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        api_version=GEMINI_API_VERSION,
    )

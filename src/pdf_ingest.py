"""Multi-PDF ingestion, metadata-preserving chunking, and sample PDF generation."""

from dataclasses import dataclass
import hashlib
from io import BytesIO
from pathlib import Path
import re
from typing import BinaryIO

from fpdf import FPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, SAMPLE_PDF_DIR


@dataclass(frozen=True)
class SamplePdfSpec:
    """Definition of an auto-generated multi-page sample PDF."""

    filename: str
    title: str
    pages: tuple[tuple[str, str], ...]


SAMPLE_PDF_SPECS: tuple[SamplePdfSpec, ...] = (
    SamplePdfSpec(
        filename="ai_engineering_guide.pdf",
        title="Applied AI Engineering Field Guide",
        pages=(
            (
                "1. Large Language Model Sampling & Context Controls",
                "Large Language Models predict the next token from a probability distribution over subword vocabularies. "
                "Temperature scales logits before softmax: values between 0.0 and 0.3 produce deterministic, factual answers "
                "recommended for grounded RAG, code explanation, and policy Q&A. Values between 0.7 and 1.2 increase lexical "
                "diversity for brainstorming and creative drafts.\n\n"
                "Modern subword tokenizers include Byte Pair Encoding (BPE), WordPiece, and SentencePiece. A practical rule of "
                "thumb for English prose is roughly 4 characters per token or 750 words per 1,000 tokens. Exceeding the context "
                "window drops earlier context or causes request failures.",
            ),
            (
                "2. Prompt Engineering & Evaluation Checklist",
                "Production AI systems separate system instructions from dynamic user inputs. System instructions specify the "
                "assistant role, strict citation format, refusal rules when evidence is absent, and output schema.\n\n"
                "Before shipping a GenAI feature, engineers track three core metrics: retrieval recall (did the search find the "
                "right source passage?), faithfulness (is every claim backed by the retrieved passage?), and latency p95 "
                "(end-to-end response time in seconds).",
            ),
        ),
    ),
    SamplePdfSpec(
        filename="rag_architecture_playbook.pdf",
        title="CiteAI RAG Architecture Playbook",
        pages=(
            (
                "1. Chunking, Metadata & Vector Indexing",
                "Retrieval-Augmented Generation (RAG) reduces hallucinations by grounding LLM responses in indexed external "
                "documents. CiteAI splits uploaded PDFs with RecursiveCharacterTextSplitter using a default chunk size of "
                "800 characters and 120 characters of overlap so sentences remain intact across boundaries.\n\n"
                "Every chunk preserves metadata including `source` (the original PDF filename), `page` (1-indexed page number), "
                "and `chunk_id` (deterministic SHA-256 prefix). ChromaDB indexes these chunks using HNSW approximate nearest "
                "neighbor graphs for fast top-k semantic lookup.",
            ),
            (
                "2. Grounded Citations, Memory & Agent Tools",
                "During question answering, the RAG pipeline formats top-k retrieved chunks as numbered references [1], [2], ... "
                "and instructs Gemini to cite them inline. If the retrieved snippets do not contain the answer, the strict "
                "grounding rule requires the assistant to abstain rather than fabricate facts.\n\n"
                "Multi-turn conversations support three memory strategies: Buffer Memory (full history), Window Memory "
                "(last k turns), and Summary Memory (compressed running summary). Tool-calling agents extend RAG with "
                "an AST-safe calculator and live DuckDuckGo web search.",
            ),
        ),
    ),
    SamplePdfSpec(
        filename="nexis_company_policy.pdf",
        title="Nexis Solutions Engineering & Intern Policy",
        pages=(
            (
                "1. Work Schedule, Stipends & Time Off",
                "Nexis Solutions interns and engineers follow flexible core collaboration hours from 10:00 AM to 4:00 PM local "
                "time, Monday through Friday. Full-time employees receive 15 paid time-off (PTO) days per year, while "
                "internship cohorts include 3 excused academic exam days.\n\n"
                "Every engineering intern receives an annual AI & cloud learning stipend of $500 USD for approved API credits, "
                "technical books, or certifications. Reimbursements require receipts submitted within 14 calendar days.",
            ),
            (
                "2. Security, API Keys & Code Review Standards",
                "Secrets such as GEMINI_API_KEY must never be committed to GitHub or pasted into public screenshots. All local "
                "projects must store credentials in `.env` listed inside `.gitignore`, alongside a placeholder `.env.example`.\n\n"
                "Pull requests require at least one peer review with a target review SLA of 24 business hours, passing `pytest` "
                "unit tests, and zero raw `eval()` calls on untrusted user inputs.",
            ),
        ),
    ),
)


def _normalize_text(text: str) -> str:
    """Collapse erratic PDF line breaks/whitespace while keeping paragraph breaks readable."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _render_sample_pdf(spec: SamplePdfSpec, target_path: Path) -> Path:
    """Write a clean multi-page PDF to `target_path` using fpdf2."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    for page_idx, (heading, body) in enumerate(spec.pages, start=1):
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 15)
        pdf.cell(0, 10, spec.title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "I", 9)
        pdf.cell(0, 6, f"Document: {spec.filename} | Page {page_idx}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(3)

        pdf.set_font("Helvetica", "B", 12)
        pdf.multi_cell(0, 7, heading)
        pdf.ln(2)

        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, body)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(target_path))
    return target_path


def ensure_sample_pdfs(output_dir: Path = SAMPLE_PDF_DIR) -> list[Path]:
    """Ensure the 3 built-in sample PDFs exist in `output_dir` and return their paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for spec in SAMPLE_PDF_SPECS:
        path = output_dir / spec.filename
        if not path.exists() or path.stat().st_size == 0:
            _render_sample_pdf(spec, path)
        paths.append(path)
    return paths


def extract_pdf_pages(source_bytes: bytes, filename: str) -> list[Document]:
    """Extract per-page `Document` objects from PDF bytes with `source` and `page` metadata."""
    reader = PdfReader(BytesIO(source_bytes))
    page_docs: list[Document] = []
    for idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        normalized = _normalize_text(raw_text)
        if not normalized:
            continue
        page_docs.append(
            Document(
                page_content=normalized,
                metadata={"source": filename, "page": idx},
            )
        )
    return page_docs


def chunk_documents(
    docs: list[Document],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Split page documents into overlapping chunks while preserving `source` and `page` metadata."""
    if not docs:
        return []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    for idx, chunk in enumerate(chunks):
        src = str(chunk.metadata.get("source", "unknown.pdf"))
        page = int(chunk.metadata.get("page", 1))
        raw_id = f"{src}:{page}:{idx}:{chunk.page_content[:80]}"
        chunk.metadata["chunk_index"] = idx
        chunk.metadata["chunk_id"] = hashlib.sha256(raw_id.encode("utf-8")).hexdigest()[:16]
    return chunks


def ingest_pdf_files(
    files: list[tuple[str, bytes]] | list[Path],
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[list[Document], list[str]]:
    """Load multiple PDFs (Paths or `(filename, bytes)` tuples) into metadata-rich chunks.

    Returns `(chunks, skipped_filenames)` where `skipped_filenames` lists PDFs with no extractable text.
    """
    all_pages: list[Document] = []
    skipped: list[str] = []

    for item in files:
        if isinstance(item, Path):
            filename = item.name
            raw_bytes = item.read_bytes()
        else:
            filename, raw_bytes = item

        pages = extract_pdf_pages(raw_bytes, filename)
        if not pages:
            skipped.append(filename)
        else:
            all_pages.extend(pages)

    return chunk_documents(all_pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap), skipped


def read_uploaded_file_pairs(uploaded_files: list[BinaryIO]) -> list[tuple[str, bytes]]:
    """Convert Streamlit UploadedFile objects into `(filename, bytes)` pairs."""
    pairs: list[tuple[str, bytes]] = []
    for file_obj in uploaded_files:
        name = getattr(file_obj, "name", "uploaded.pdf")
        data = file_obj.getvalue() if hasattr(file_obj, "getvalue") else file_obj.read()
        pairs.append((name, data))
    return pairs

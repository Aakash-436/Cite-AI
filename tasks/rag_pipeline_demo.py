"""Week 2 Task 2: Standalone LangChain RAG Pipeline Demo with Source Citations."""

import argparse
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import PDF_COLLECTION_NAME  # noqa: E402
from src.pdf_ingest import ensure_sample_pdfs, ingest_pdf_files  # noqa: E402
from src.rag_pipeline import GroundedRagPipeline, format_retrieved_context  # noqa: E402
from src.vector_store import ChromaVectorStoreManager  # noqa: E402


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Grounded LangChain RAG Pipeline Demo")
    parser.add_argument(
        "--question",
        default="What is the annual AI learning stipend and what chunk size does CiteAI use?",
        help="Question to ask against the indexed sample PDFs",
    )
    args = parser.parse_args()

    manager = ChromaVectorStoreManager()
    sample_paths = ensure_sample_pdfs()
    chunks, _ = ingest_pdf_files(sample_paths)
    manager.add_documents(PDF_COLLECTION_NAME, chunks)

    print(f"Indexed {len(chunks)} chunks from {len(sample_paths)} sample PDFs.\n")
    matches = manager.similarity_search(PDF_COLLECTION_NAME, args.question, top_k=4)
    formatted_context, citations = format_retrieved_context(matches)

    print("=== Retrieved Sources ===")
    for cite in citations:
        print(f"{cite.label} (similarity={cite.similarity_score:.4f})")
    print()

    if not os.getenv("GEMINI_API_KEY", "").strip():
        print("GEMINI_API_KEY not set — showing formatted RAG context preview:\n")
        print(formatted_context)
        return

    pipeline = GroundedRagPipeline(manager, collection_name=PDF_COLLECTION_NAME)
    response = pipeline.ask(args.question, top_k=4)
    print("=== Grounded Gemini Answer ===")
    print(response.answer)


if __name__ == "__main__":
    main()

"""Week 2 Task 1: Index 55 curated documents into ChromaDB and run semantic search."""

import argparse
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import CORPUS_55_PATH, CORPUS_COLLECTION_NAME  # noqa: E402
from src.vector_store import ChromaVectorStoreManager  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Index 55+ docs into ChromaDB and run search.")
    parser.add_argument("--query", default="How does HNSW speed up vector search?", help="Search query")
    parser.add_argument("--top-k", type=int, default=4, help="Number of results to return")
    args = parser.parse_args()

    manager = ChromaVectorStoreManager()
    indexed_count = manager.index_curated_corpus(CORPUS_55_PATH, CORPUS_COLLECTION_NAME)
    stats = manager.get_stats(CORPUS_COLLECTION_NAME)

    print(f"Embedding backend : {manager.embedding_label}")
    print(f"Indexed documents : {indexed_count}")
    print(f"Collection count  : {stats.chunk_count}")
    print(f"Source files      : {', '.join(stats.sources)}\n")

    print(f"Query: {args.query!r} (top_k={args.top_k})\n")
    for idx, match in enumerate(
        manager.similarity_search(CORPUS_COLLECTION_NAME, args.query, top_k=args.top_k),
        start=1,
    ):
        meta = match.document.metadata
        print(
            f"[{idx}] Score={match.similarity_score:.4f} | "
            f"Category={meta.get('category')} | Source={meta.get('source')}"
        )
        print(f"    {match.document.page_content}\n")


if __name__ == "__main__":
    main()

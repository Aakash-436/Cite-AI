"""Week 2 Task 4: Standalone LangChain Agent Demo with 3 Custom Tools."""

import argparse
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.agent_tools import CiteAIAgentRunner, build_agent_tools  # noqa: E402
from src.config import PDF_COLLECTION_NAME  # noqa: E402
from src.pdf_ingest import ensure_sample_pdfs, ingest_pdf_files  # noqa: E402
from src.vector_store import ChromaVectorStoreManager  # noqa: E402


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="LangChain 3-Tool Agent Demo")
    parser.add_argument(
        "--question",
        default=(
            "Search the knowledge base for the Nexis annual learning stipend, "
            "and use the calculator to find how much remains after spending $185.50."
        ),
        help="Prompt for the multi-tool agent",
    )
    args = parser.parse_args()

    manager = ChromaVectorStoreManager()
    chunks, _ = ingest_pdf_files(ensure_sample_pdfs())
    manager.add_documents(PDF_COLLECTION_NAME, chunks)

    if not os.getenv("GEMINI_API_KEY", "").strip():
        print("GEMINI_API_KEY not set — demonstrating all 3 tools directly offline:\n")
        tools = {t.name: t for t in build_agent_tools(manager)}
        print("[1] search_knowledge_base:")
        print(tools["search_knowledge_base"].invoke({"query": "annual learning stipend"}) + "\n")
        print("[2] calculator:")
        print("500 - 185.50 =", tools["calculator"].invoke({"expression": "500 - 185.50"}) + "\n")
        print("[3] web_search:")
        print(tools["web_search"].invoke({"query": "ChromaDB vector database"})[:400])
        return

    runner = CiteAIAgentRunner(manager)
    result = runner.run(args.question)
    print("=== Agent Final Answer ===")
    print(result.answer + "\n")
    print("=== Tool Execution Trace ===")
    for step in result.trace:
        print(f"Step {step.step_index}: {step.tool_name}({step.tool_input})")
        print(f"  Output: {step.tool_output[:300]}\n")


if __name__ == "__main__":
    main()

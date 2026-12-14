"""Week 2 Task 3: Compare Buffer, Window, and Summary Conversational Memory."""

import os
from pathlib import Path
import sys

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import build_gemini_chat_model  # noqa: E402
from src.memory_manager import ConversationMemoryManager  # noqa: E402

SAMPLE_TURNS: tuple[tuple[str, str], ...] = (
    ("Hi, I'm Aakash working on Week 2 of my GenAI internship.", "Welcome Aakash! Happy to help with Week 2."),
    ("What vector database are we using?", "We are using ChromaDB with persistent storage."),
    ("How many documents are in Task 1?", "Task 1 indexes 55 curated GenAI documents."),
    ("What chunk overlap do our PDFs use?", "CiteAI uses 800-char chunks with 120-char overlap."),
    ("What is the learning stipend in company policy?", "Nexis Solutions provides a $500 annual stipend."),
)


def main() -> None:
    load_dotenv()
    llm = build_gemini_chat_model() if os.getenv("GEMINI_API_KEY", "").strip() else None

    for mode in ("buffer", "window", "summary"):
        manager = ConversationMemoryManager(
            mode=mode,  # type: ignore[arg-type]
            window_k=2,
            recent_turns_for_summary=1,
            summarizer_llm=llm,
        )
        for user_msg, ai_msg in SAMPLE_TURNS:
            manager.add_turn(user_msg, ai_msg)

        info = manager.inspect()
        print(f"=== {info.mode_label} ===")
        print(
            f"Total turns={info.total_turns} | "
            f"Retained messages={len(info.retained_messages)} | "
            f"Est. tokens={info.estimated_tokens}"
        )
        if info.running_summary:
            print(f"Summary:\n{info.running_summary}")
        for msg in info.retained_messages:
            print(f"  [{msg.type}] {msg.content}")
        print()


if __name__ == "__main__":
    main()

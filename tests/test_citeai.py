"""Unit tests for CiteAI PDF ingestion, ChromaDB, RAG, memory, AST calculator, and agent tools."""

from pathlib import Path
import tempfile

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, ToolMessage
import pytest

from src.agent_tools import (
    SafeMathError,
    build_agent_tools,
    extract_tool_trace,
    safe_calculate,
)
from src.config import CORPUS_55_PATH, CORPUS_COLLECTION_NAME, PDF_COLLECTION_NAME, ConfigError, resolve_api_key
from src.embeddings import LocalHashFallbackEmbeddings
from src.memory_manager import ConversationMemoryManager
from src.pdf_ingest import ensure_sample_pdfs, ingest_pdf_files
from src.rag_pipeline import NO_DOCS_MESSAGE, NOT_COVERED_MESSAGE, GroundedRagPipeline
from src.vector_store import ChromaVectorStoreManager


def test_sample_pdfs_ingest_preserves_source_and_page(tmp_path: Path) -> None:
    paths = ensure_sample_pdfs(tmp_path / "sample_pdfs")
    assert len(paths) == 3

    chunks, skipped = ingest_pdf_files(paths, chunk_size=500, chunk_overlap=80)
    assert skipped == []
    assert len(chunks) >= 6
    for chunk in chunks:
        assert chunk.metadata["source"].endswith(".pdf")
        assert isinstance(chunk.metadata["page"], int)
        assert chunk.metadata["page"] >= 1


def test_chroma_55_corpus_and_pdf_search() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        try:
            manager = ChromaVectorStoreManager(
                persist_directory=tmp_dir,
                embeddings=LocalHashFallbackEmbeddings(),
            )
            count = manager.index_curated_corpus(CORPUS_55_PATH, CORPUS_COLLECTION_NAME)
            assert count == 55

            stats = manager.get_stats(CORPUS_COLLECTION_NAME)
            assert stats.chunk_count == 55

            matches = manager.similarity_search(
                CORPUS_COLLECTION_NAME,
                "HNSW graph indexing ChromaDB",
                top_k=3,
            )
            assert len(matches) == 3
            assert matches[0].similarity_score >= matches[-1].similarity_score
        finally:
            ChromaVectorStoreManager.release_sqlite_locks()


def test_grounded_rag_pipeline_citations_and_abstention() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        try:
            manager = ChromaVectorStoreManager(
                persist_directory=tmp_dir,
                embeddings=LocalHashFallbackEmbeddings(),
            )
            fake_llm = GenericFakeChatModel(
                messages=iter(
                    [AIMessage(content="The annual AI learning stipend is $500 USD [1].")]
                )
            )
            pipeline = GroundedRagPipeline(
                manager,
                collection_name=PDF_COLLECTION_NAME,
                chat_model=fake_llm,
            )

            empty_res = pipeline.ask("What is the learning stipend?")
            assert empty_res.answer == NO_DOCS_MESSAGE
            assert empty_res.citations == ()

            chunks, _ = ingest_pdf_files(ensure_sample_pdfs(Path(tmp_dir) / "pdfs"))
            manager.add_documents(PDF_COLLECTION_NAME, chunks)

            cited_res = pipeline.ask("What is the Nexis annual learning stipend?")
            assert "[1]" in cited_res.answer
            assert len(cited_res.citations) > 0
            assert cited_res.citations[0].source.endswith(".pdf")

            out_of_scope = pipeline.ask("qqqqzzzz unrelated xyzzy token", min_similarity=0.99)
            assert out_of_scope.answer == NOT_COVERED_MESSAGE
        finally:
            ChromaVectorStoreManager.release_sqlite_locks()


def test_memory_strategies_buffer_window_summary() -> None:
    turns = [
        ("Q1 about ChromaDB", "A1 ChromaDB stores vectors."),
        ("Q2 about chunking", "A2 Chunk size is 800."),
        ("Q3 about stipend", "A3 Stipend is $500."),
        ("Q4 about AST", "A4 Use ast.parse safely."),
    ]

    buf = ConversationMemoryManager(mode="buffer")
    win = ConversationMemoryManager(mode="window", window_k=2)
    fake_summarizer = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(content="- Summarized Q1/Q2"),
                AIMessage(content="- Summarized Q1/Q2/Q3"),
            ]
        )
    )
    summ = ConversationMemoryManager(
        mode="summary",
        recent_turns_for_summary=1,
        summarizer_llm=fake_summarizer,
    )

    for q, a in turns:
        buf.add_turn(q, a)
        win.add_turn(q, a)
        summ.add_turn(q, a)

    assert len(buf.get_context_messages()) == 8
    assert len(win.get_context_messages()) == 4
    assert win.get_context_messages()[0].content == "Q3 about stipend"

    summ_msgs = summ.get_context_messages()
    assert summ_msgs[0].type == "system"
    assert "Summarized" in str(summ_msgs[0].content)
    assert summ_msgs[-1].content == "A4 Use ast.parse safely."


def test_safe_ast_calculator_and_rejection() -> None:
    assert safe_calculate("(500 - 185.5) * 2") == "629"
    assert safe_calculate("sqrt(144) + 2**3") == "20"

    with pytest.raises(SafeMathError):
        safe_calculate("10 / 0")
    with pytest.raises(SafeMathError):
        safe_calculate("__import__('os').system('dir')")
    with pytest.raises(SafeMathError):
        safe_calculate("eval('1+1')")


def test_agent_tools_and_trace_extraction() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        try:
            manager = ChromaVectorStoreManager(
                persist_directory=tmp_dir,
                embeddings=LocalHashFallbackEmbeddings(),
            )
            chunks, _ = ingest_pdf_files(ensure_sample_pdfs(Path(tmp_dir) / "pdfs"))
            manager.add_documents(PDF_COLLECTION_NAME, chunks)

            tools = {
                t.name: t
                for t in build_agent_tools(
                    manager,
                    web_search_fn=lambda q: f"Mock web snippet for {q}",
                )
            }
            assert set(tools.keys()) == {"search_knowledge_base", "calculator", "web_search"}
            assert "500" in tools["search_knowledge_base"].invoke({"query": "annual learning stipend"})
            assert tools["calculator"].invoke({"expression": "500 - 185"}) == "315"
            assert "Mock web snippet" in tools["web_search"].invoke({"query": "LangChain"})

            messages = [
                AIMessage(
                    content="",
                    tool_calls=[{"id": "c1", "name": "calculator", "args": {"expression": "500-185"}}],
                ),
                ToolMessage(content="315", tool_call_id="c1", name="calculator"),
                AIMessage(content="The remaining stipend is $315."),
            ]
            answer, trace = extract_tool_trace(messages)
            assert answer == "The remaining stipend is $315."
            assert len(trace) == 1
            assert trace[0].tool_name == "calculator"
            assert trace[0].tool_output == "315"
        finally:
            ChromaVectorStoreManager.release_sqlite_locks()


def test_resolve_api_key_requires_non_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ConfigError):
        resolve_api_key("")
    assert resolve_api_key("test-key-123") == "test-key-123"

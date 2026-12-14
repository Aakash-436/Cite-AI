"""CiteAI — Grounded PDF Knowledge Base & RAG Studio (Frosted Glassmorphism UI)."""

import json
import os
from typing import Any

from dotenv import load_dotenv
import streamlit as st

from src.agent_tools import CiteAIAgentRunner
from src.config import (
    CORPUS_55_PATH,
    CORPUS_COLLECTION_NAME,
    DEFAULT_GEMINI_MODEL,
    PDF_COLLECTION_NAME,
    RECOMMENDED_GEMINI_MODELS,
    ConfigError,
    build_gemini_chat_model,
)
from src.memory_manager import MEMORY_MODE_LABELS, ConversationMemoryManager, MemoryMode
from src.pdf_ingest import ensure_sample_pdfs, ingest_pdf_files, read_uploaded_file_pairs
from src.rag_pipeline import GroundedRagPipeline
from src.vector_store import ChromaVectorStoreManager

load_dotenv()

st.set_page_config(
    page_title="CiteAI — Grounded PDF Knowledge Base & RAG Studio",
    page_icon="📚",
    layout="wide",
)

GLASS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', system-ui, -apple-system, sans-serif;
}

/* Ambient dark mesh gradient backdrop matching Week 1 WriteAI */
.stApp {
    background:
        radial-gradient(circle at 12% 16%, rgba(56, 189, 248, 0.18), transparent 36%),
        radial-gradient(circle at 86% 12%, rgba(139, 92, 246, 0.22), transparent 40%),
        radial-gradient(circle at 74% 84%, rgba(20, 184, 166, 0.14), transparent 38%),
        linear-gradient(135deg, #070b16 0%, #0d1326 52%, #0a1020 100%);
    color: #e8eefc;
}

header[data-testid="stHeader"] {
    background: rgba(7, 11, 22, 0.35);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
}

section[data-testid="stSidebar"] {
    background: rgba(15, 23, 42, 0.56);
    backdrop-filter: blur(22px) saturate(140%);
    -webkit-backdrop-filter: blur(22px) saturate(140%);
    border-right: 1px solid rgba(255, 255, 255, 0.12);
}

.glass-hero {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.085), rgba(255, 255, 255, 0.03));
    backdrop-filter: blur(22px) saturate(150%);
    -webkit-backdrop-filter: blur(22px) saturate(150%);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 20px;
    padding: 1.35rem 1.7rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.18);
}

.glass-badge {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #93c5fd;
    background: rgba(59, 130, 246, 0.16);
    border: 1px solid rgba(147, 197, 253, 0.35);
    padding: 0.25rem 0.72rem;
    border-radius: 999px;
    margin-bottom: 0.6rem;
}

.glass-hero h1 {
    margin: 0;
    font-size: 1.9rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #ffffff 0%, #bae6fd 55%, #c4b5fd 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.glass-hero p {
    margin: 0.42rem 0 0 0;
    color: rgba(226, 232, 240, 0.78);
    font-size: 0.93rem;
}

.glass-card {
    background: rgba(255, 255, 255, 0.055);
    backdrop-filter: blur(18px) saturate(140%);
    -webkit-backdrop-filter: blur(18px) saturate(140%);
    border: 1px solid rgba(255, 255, 255, 0.13);
    border-radius: 16px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.9rem;
    box-shadow: 0 8px 30px rgba(0, 0, 0, 0.26), inset 0 1px 0 rgba(255, 255, 255, 0.12);
}

div[data-testid="stForm"],
div[data-testid="stExpander"],
div[data-testid="stMetric"],
div[data-testid="stChatMessage"] {
    background: rgba(255, 255, 255, 0.052);
    backdrop-filter: blur(18px) saturate(140%);
    -webkit-backdrop-filter: blur(18px) saturate(140%);
    border: 1px solid rgba(255, 255, 255, 0.13) !important;
    border-radius: 16px !important;
    box-shadow: 0 8px 26px rgba(0, 0, 0, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.11);
}

div[data-testid="stMetric"] {
    padding: 0.85rem 1rem;
}

div[data-testid="stChatMessage"] {
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.7rem;
}

div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] > div,
div[data-baseweb="select"] > div {
    background: rgba(15, 23, 42, 0.60) !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    border-radius: 12px !important;
    color: #f1f5f9 !important;
}

div[data-baseweb="input"] > div:focus-within,
div[data-baseweb="textarea"] > div:focus-within,
div[data-baseweb="select"] > div:focus-within {
    border-color: rgba(96, 165, 250, 0.75) !important;
    box-shadow: 0 0 0 2px rgba(59, 130, 246, 0.22) !important;
}

button[kind="primary"],
div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(135deg, rgba(59, 130, 246, 0.86), rgba(139, 92, 246, 0.86)) !important;
    border: 1px solid rgba(255, 255, 255, 0.28) !important;
    border-radius: 12px !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    box-shadow: 0 6px 20px rgba(59, 130, 246, 0.30), inset 0 1px 0 rgba(255, 255, 255, 0.24);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

button[kind="primary"]:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 10px 26px rgba(99, 102, 241, 0.42);
}

button[kind="secondary"] {
    background: rgba(255, 255, 255, 0.07) !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
}

button[kind="secondary"]:hover {
    background: rgba(255, 255, 255, 0.13) !important;
    border-color: rgba(147, 197, 253, 0.45) !important;
}

button[data-baseweb="tab"] {
    background: rgba(255, 255, 255, 0.04) !important;
    border-radius: 12px 12px 0 0 !important;
    padding: 0.55rem 1.05rem !important;
    color: rgba(226, 232, 240, 0.78) !important;
}

button[data-baseweb="tab"][aria-selected="true"] {
    background: rgba(255, 255, 255, 0.10) !important;
    color: #ffffff !important;
    border-bottom: 2px solid #60a5fa !important;
}
</style>
"""


def _init_session_state() -> None:
    if "pdf_chat_history" not in st.session_state:
        st.session_state["pdf_chat_history"] = []
    if "memory_manager" not in st.session_state:
        st.session_state["memory_manager"] = ConversationMemoryManager(mode="buffer", window_k=3)
    if "agent_history" not in st.session_state:
        st.session_state["agent_history"] = []
    if "vector_manager_cache" not in st.session_state:
        st.session_state["vector_manager_cache"] = {}


def _get_vector_manager(embedding_provider: str, api_key: str) -> ChromaVectorStoreManager:
    """Cache ChromaVectorStoreManager per embedding provider so UI reruns stay fast."""
    cache: dict[str, ChromaVectorStoreManager] = st.session_state["vector_manager_cache"]
    cache_key = f"{embedding_provider}:{hash(api_key) if embedding_provider == 'gemini' else 'local'}"
    if cache_key not in cache:
        cache[cache_key] = ChromaVectorStoreManager(
            embedding_provider=embedding_provider,
            api_key=api_key,
        )
    return cache[cache_key]


def _render_sidebar() -> dict[str, Any]:
    with st.sidebar:
        st.markdown("### ⚙️ LLM & Embeddings")
        env_key_present = bool(os.getenv("GEMINI_API_KEY", "").strip())
        api_key = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="Loaded from .env" if env_key_present else "Paste your Gemini API key",
            help="Stored only for this browser session. Or set GEMINI_API_KEY in `.env`.",
        )

        model_choice = st.selectbox(
            "Gemini Model",
            options=(*RECOMMENDED_GEMINI_MODELS, "Custom..."),
            index=0,
        )
        model = (
            st.text_input("Custom Model ID", value=DEFAULT_GEMINI_MODEL)
            if model_choice == "Custom..."
            else model_choice
        )

        embedding_choice = st.selectbox(
            "Embedding Provider",
            options=("local", "gemini"),
            format_func=lambda p: (
                "Local ONNX MiniLM (Fast, No Quota)" if p == "local" else "Gemini Embeddings API"
            ),
            index=0,
        )

        temperature = st.slider("Temperature", min_value=0.0, max_value=1.2, value=0.2, step=0.1)
        top_k = st.slider("Top-K Retrieved Chunks", min_value=2, max_value=8, value=4, step=1)

        st.divider()
        st.markdown("### 🧠 Chat Memory Strategy")
        memory_mode: MemoryMode = st.selectbox(
            "Memory Mode",
            options=("buffer", "window", "summary"),
            format_func=lambda m: MEMORY_MODE_LABELS[m],
            index=0,
        )
        window_k = 3
        if memory_mode == "window":
            window_k = st.slider("Window Size (k turns)", min_value=1, max_value=8, value=3, step=1)

        st.divider()
        st.markdown("### 📄 PDF Knowledge Base")
        uploaded_files = st.file_uploader(
            "Upload PDF documents",
            type=["pdf"],
            accept_multiple_files=True,
        )

        col_a, col_b = st.columns(2)
        load_samples_clicked = col_a.button("Load Sample PDFs", use_container_width=True)
        index_uploaded_clicked = col_b.button(
            "Index Uploads",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files,
        )
        clear_pdfs_clicked = st.button("Clear PDF Index", use_container_width=True)

    return {
        "api_key": api_key,
        "model": model,
        "embedding_provider": embedding_choice,
        "temperature": temperature,
        "top_k": top_k,
        "memory_mode": memory_mode,
        "window_k": window_k,
        "uploaded_files": uploaded_files or [],
        "load_samples_clicked": load_samples_clicked,
        "index_uploaded_clicked": index_uploaded_clicked,
        "clear_pdfs_clicked": clear_pdfs_clicked,
    }


def _handle_pdf_actions(settings: dict[str, Any], vector_manager: ChromaVectorStoreManager) -> None:
    if settings["load_samples_clicked"]:
        sample_paths = ensure_sample_pdfs()
        chunks, skipped = ingest_pdf_files(sample_paths)
        count = vector_manager.add_documents(PDF_COLLECTION_NAME, chunks)
        st.sidebar.success(f"Loaded 3 sample PDFs ({count} chunks indexed).")
        if skipped:
            st.sidebar.warning(f"Skipped empty PDFs: {', '.join(skipped)}")

    if settings["index_uploaded_clicked"] and settings["uploaded_files"]:
        pairs = read_uploaded_file_pairs(settings["uploaded_files"])
        chunks, skipped = ingest_pdf_files(pairs)
        count = vector_manager.add_documents(PDF_COLLECTION_NAME, chunks)
        st.sidebar.success(f"Indexed {count} chunks from {len(pairs) - len(skipped)} PDF(s).")
        if skipped:
            st.sidebar.warning(f"No extractable text in: {', '.join(skipped)}")

    if settings["clear_pdfs_clicked"]:
        vector_manager.clear_collection(PDF_COLLECTION_NAME)
        st.session_state["pdf_chat_history"] = []
        st.session_state["memory_manager"].clear()
        st.sidebar.info("Cleared PDF ChromaDB collection & chat history.")


def _render_pdf_chat_tab(settings: dict[str, Any], vector_manager: ChromaVectorStoreManager) -> None:
    pdf_stats = vector_manager.get_stats(PDF_COLLECTION_NAME)
    memory: ConversationMemoryManager = st.session_state["memory_manager"]

    summarizer_llm = None
    if settings["memory_mode"] == "summary":
        try:
            summarizer_llm = build_gemini_chat_model(
                api_key=settings["api_key"],
                model=settings["model"],
                temperature=0.1,
                max_output_tokens=300,
            )
        except ConfigError:
            summarizer_llm = None

    memory.configure(
        mode=settings["memory_mode"],
        window_k=settings["window_k"],
        summarizer_llm=summarizer_llm,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Indexed PDFs", len(pdf_stats.sources))
    c2.metric("Stored Chunks", pdf_stats.chunk_count)
    c3.metric("Memory Mode", settings["memory_mode"].title())
    c4.metric("Embeddings", "ONNX MiniLM" if settings["embedding_provider"] == "local" else "Gemini")

    if pdf_stats.sources:
        st.caption("Active Sources: " + " • ".join(f"`{src}`" for src in pdf_stats.sources))
    else:
        st.info("No PDFs indexed yet. Click **Load Sample PDFs** in the sidebar to start immediately!")

    col_reset, _ = st.columns([1, 4])
    if col_reset.button("Reset Chat & Memory", key="reset_pdf_chat"):
        st.session_state["pdf_chat_history"] = []
        memory.clear()
        st.rerun()

    for entry in st.session_state["pdf_chat_history"]:
        with st.chat_message(entry["role"]):
            st.markdown(entry["content"])
            citations = entry.get("citations") or []
            if citations:
                with st.expander(f"📎 Retrieved Sources & Snippets ({len(citations)})"):
                    for cite in citations:
                        st.markdown(f"**{cite['label']}** — Similarity `{cite['score']:.2f}`")
                        st.code(cite["snippet"], language="text")

    prompt = st.chat_input("Ask a question grounded in your indexed PDFs...")
    if prompt:
        st.session_state["pdf_chat_history"].append({"role": "user", "content": prompt, "citations": []})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            try:
                pipeline = GroundedRagPipeline(
                    vector_manager,
                    collection_name=PDF_COLLECTION_NAME,
                    api_key=settings["api_key"],
                    model_name=settings["model"],
                    temperature=settings["temperature"],
                )
                with st.spinner("Retrieving chunks and synthesizing cited answer..."):
                    rag_res = pipeline.ask(
                        prompt,
                        top_k=settings["top_k"],
                        chat_history=memory.get_context_messages(),
                    )
                st.markdown(rag_res.answer)
                cite_dicts = [
                    {
                        "label": c.label,
                        "score": c.similarity_score,
                        "snippet": c.snippet,
                    }
                    for c in rag_res.citations
                ]
                if cite_dicts:
                    with st.expander(f"📎 Retrieved Sources & Snippets ({len(cite_dicts)})"):
                        for cite in cite_dicts:
                            st.markdown(f"**{cite['label']}** — Similarity `{cite['score']:.2f}`")
                            st.code(cite["snippet"], language="text")

                memory.add_turn(prompt, rag_res.answer)
                st.session_state["pdf_chat_history"].append(
                    {"role": "assistant", "content": rag_res.answer, "citations": cite_dicts}
                )
            except (ConfigError, ValueError, Exception) as err:  # noqa: BLE001
                st.error(f"Could not answer question: {err}")


def _render_vector_db_tab(vector_manager: ChromaVectorStoreManager) -> None:
    st.markdown(
        '<div class="glass-card"><strong>Task 1 — ChromaDB Vector Store (55 Curated Documents)</strong><br>'
        "Index the 55-document GenAI &amp; Python corpus from <code>data/knowledge_corpus_55.json</code> "
        "into ChromaDB and inspect semantic similarity scores.</div>",
        unsafe_allow_html=True,
    )

    corpus_items = json.loads(CORPUS_55_PATH.read_text(encoding="utf-8"))
    categories = sorted({item["category"] for item in corpus_items})
    stats = vector_manager.get_stats(CORPUS_COLLECTION_NAME)

    c1, c2, c3 = st.columns(3)
    c1.metric("Dataset Size", f"{len(corpus_items)} docs")
    c2.metric("Indexed in ChromaDB", f"{stats.chunk_count} docs")
    c3.metric("Categories", len(categories))

    b1, b2 = st.columns(2)
    if b1.button("📥 Index All 55 Documents into ChromaDB", type="primary", use_container_width=True):
        with st.spinner("Embedding & upserting 55 documents into ChromaDB..."):
            count = vector_manager.index_curated_corpus(CORPUS_55_PATH, CORPUS_COLLECTION_NAME)
        st.success(f"Indexed {count} documents into `{CORPUS_COLLECTION_NAME}`!")
        st.rerun()

    if b2.button("🗑️ Clear 55-Doc Collection", use_container_width=True):
        vector_manager.clear_collection(CORPUS_COLLECTION_NAME)
        st.info("Cleared 55-document ChromaDB collection.")
        st.rerun()

    q_col, cat_col, k_col = st.columns([3, 1.4, 1])
    query = q_col.text_input(
        "Semantic Search Query",
        value="How does HNSW graph indexing work in ChromaDB?",
        key="corpus_query",
    )
    selected_cat = cat_col.selectbox("Category Filter", options=("All", *categories))
    top_k = k_col.number_input("Top K", min_value=1, max_value=10, value=4)

    if st.button("🔎 Run Semantic Search", key="btn_corpus_search"):
        if stats.chunk_count == 0:
            st.warning("Click **Index All 55 Documents into ChromaDB** first.")
        else:
            where = None if selected_cat == "All" else {"category": selected_cat}
            matches = vector_manager.similarity_search(
                CORPUS_COLLECTION_NAME,
                query,
                top_k=int(top_k),
                where_filter=where,
            )
            if not matches:
                st.info("No matching documents found for this query/filter.")
            for idx, m in enumerate(matches, start=1):
                meta = m.document.metadata
                st.markdown(
                    f'<div class="glass-card"><strong>[{idx}] {meta.get("title")}</strong> '
                    f'• Category: <code>{meta.get("category")}</code> '
                    f'• Source: <code>{meta.get("source")}</code> '
                    f'• Similarity: <strong>{m.similarity_score:.4f}</strong><br><br>'
                    f"{m.document.page_content}</div>",
                    unsafe_allow_html=True,
                )


def _render_memory_lab_tab(settings: dict[str, Any]) -> None:
    st.markdown(
        '<div class="glass-card"><strong>Task 3 — Conversational Memory Lab (Buffer vs Window vs Summary)</strong><br>'
        "Inspect the exact messages and token budget your active PDF Chat memory sends to Gemini, "
        "or load sample turns to compare all three strategies side-by-side.</div>",
        unsafe_allow_html=True,
    )

    memory: ConversationMemoryManager = st.session_state["memory_manager"]

    col1, col2 = st.columns(2)
    if col1.button("🧪 Populate 5 Sample Conversation Turns", use_container_width=True):
        memory.clear()
        sample_turns = [
            ("What does CiteAI use for vector storage?", "CiteAI uses ChromaDB with persistent storage."),
            ("What chunk size and overlap are configured?", "Default chunk size is 800 characters with 120-character overlap."),
            ("How does CiteAI prevent hallucinations?", "It enforces strict grounding and inline [n] source citations."),
            ("What is the Nexis annual learning stipend?", "Nexis provides a $500 USD annual learning stipend."),
            ("Why use AST instead of eval()?", "AST whitelisting prevents arbitrary code execution in the calculator tool."),
        ]
        for u, a in sample_turns:
            memory.add_turn(u, a)
        st.rerun()

    if col2.button("🧹 Clear Memory Lab Turns", use_container_width=True):
        memory.clear()
        st.rerun()

    insp = memory.inspect()
    m1, m2, m3 = st.columns(3)
    m1.metric("Active Strategy", insp.mode_label.split(" (")[0])
    m2.metric("Total Turns Recorded", insp.total_turns)
    m3.metric("Prompt Context Est. Tokens", insp.estimated_tokens)

    if insp.running_summary:
        st.markdown("**Running Summary (Summary Memory)**")
        st.code(insp.running_summary, language="text")

    st.markdown("**Exact Context Messages Passed to Gemini (`chat_history`)**")
    if not insp.retained_messages:
        st.info("Memory is currently empty. Ask questions in **PDF Chat** or click **Populate 5 Sample Conversation Turns**.")
    else:
        for idx, msg in enumerate(insp.retained_messages, start=1):
            st.markdown(f"**{idx}. `{msg.type.upper()}`**")
            st.code(str(msg.content), language="text")

    if memory.turns:
        st.divider()
        st.markdown("**Side-by-Side Token Comparison on Current Turns**")
        comp_cols = st.columns(3)
        for col, mode_name in zip(comp_cols, ("buffer", "window", "summary")):
            temp_mgr = ConversationMemoryManager(
                mode=mode_name,  # type: ignore[arg-type]
                window_k=settings["window_k"],
                recent_turns_for_summary=1,
            )
            for t in memory.turns:
                temp_mgr.add_turn(t.user_message, t.assistant_message)
            snapshot = temp_mgr.inspect()
            col.metric(
                MEMORY_MODE_LABELS[mode_name].split(" (")[0],
                f"{snapshot.estimated_tokens} est. tokens",
                delta=f"{len(snapshot.retained_messages)} msgs",
            )


def _render_agent_tab(settings: dict[str, Any], vector_manager: ChromaVectorStoreManager) -> None:
    st.markdown(
        '<div class="glass-card"><strong>Task 4 — Multi-Tool LangChain Agent</strong><br>'
        "Equipped with 3 custom tools: <code>search_knowledge_base</code> (ChromaDB), "
        "<code>calculator</code> (AST-safe math), and <code>web_search</code> (DuckDuckGo).</div>",
        unsafe_allow_html=True,
    )

    examples = (
        "Check the Nexis company policy PDF for the annual learning stipend, and calculate how much remains after spending $185.50.",
        "What is the chunk size and overlap in the RAG playbook, and what is 800 * 120?",
        "Search the web for the latest LangChain release highlights and summarize them.",
    )
    selected_example = st.selectbox("Quick Example Prompts", options=("(Write your own)", *examples))
    default_prompt = "" if selected_example == "(Write your own)" else selected_example

    agent_prompt = st.text_area(
        "Ask the Multi-Tool Agent",
        value=default_prompt,
        placeholder="Ask a multi-step question that combines PDFs, math, or live web search...",
        height=100,
    )

    if st.button("🚀 Run LangChain Agent", type="primary", use_container_width=True):
        try:
            runner = CiteAIAgentRunner(
                vector_manager,
                api_key=settings["api_key"],
                model_name=settings["model"],
                temperature=min(0.3, float(settings["temperature"])),
            )
            with st.spinner("Agent reasoning & executing tools..."):
                res = runner.run(agent_prompt)
            st.session_state["agent_history"].insert(0, res)
            st.session_state["agent_history"] = st.session_state["agent_history"][:5]
        except (ConfigError, ValueError, Exception) as err:  # noqa: BLE001
            st.error(f"Agent execution failed: {err}")

    for idx, run in enumerate(st.session_state["agent_history"], start=1):
        st.markdown(f"#### Run {idx}: {run.question}")
        st.markdown('<div class="glass-card">' + run.answer + "</div>", unsafe_allow_html=True)
        with st.expander(f"🛠️ Tool Execution Trace ({len(run.trace)} tool call(s))", expanded=(idx == 1)):
            if not run.trace:
                st.caption("No external tools were invoked for this answer.")
            for step in run.trace:
                st.markdown(f"**Step {step.step_index}: `{step.tool_name}`**")
                st.code(f"Input: {step.tool_input}", language="text")
                st.code(step.tool_output, language="text")


def main() -> None:
    """Run the CiteAI Streamlit studio."""
    st.markdown(GLASS_CSS, unsafe_allow_html=True)
    _init_session_state()
    settings = _render_sidebar()

    try:
        vector_manager = _get_vector_manager(settings["embedding_provider"], settings["api_key"])
    except ConfigError as err:
        st.error(str(err))
        st.info("Switched fallback tip: select **Local ONNX MiniLM** in the sidebar to index without an API key.")
        return

    _handle_pdf_actions(settings, vector_manager)

    st.markdown(
        """
        <div class="glass-hero">
            <span class="glass-badge">Week 2 Project • LangChain + ChromaDB + Gemini</span>
            <h1>CiteAI — Grounded PDF Knowledge Base &amp; RAG Studio</h1>
            <p>Multi-PDF Grounded Citations • 55+ Doc Vector DB • Buffer/Window/Summary Memory • 3-Tool LangChain Agent</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_chat, tab_db, tab_memory, tab_agent = st.tabs(
        ["📄 PDF Chat", "🗄️ 55+ Docs Vector DB", "🧠 Memory Lab", "🤖 AI Agent"]
    )
    with tab_chat:
        _render_pdf_chat_tab(settings, vector_manager)
    with tab_db:
        _render_vector_db_tab(vector_manager)
    with tab_memory:
        _render_memory_lab_tab(settings)
    with tab_agent:
        _render_agent_tab(settings, vector_manager)


if __name__ == "__main__":
    main()

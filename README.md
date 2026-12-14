# CiteAI — Grounded PDF Knowledge Base & RAG Studio (Week 2)

A grounded multi-PDF Retrieval-Augmented Generation (RAG) studio with a dark **Frosted Glassmorphism UI**, built with **Python**, **Streamlit**, **LangChain**, **ChromaDB**, and **Google Gemini API** for the **Skill Nexis Generative AI & LLMs Internship (Week 2)**.

---

## Architecture Overview

```text
+-------------------------------------------------------------------------+
|                    Streamlit Frosted Glassmorphism UI                   |
|  [PDF Chat]   [55+ Docs Vector DB]   [Memory Lab]   [3-Tool AI Agent]   |
+--------+-----------------+------------------+---------------+-----------+
         |                 |                  |               |
         v                 v                  v               v
  +--------------+  +--------------+  +---------------+  +----------------+
  | PDF Ingest   |  | 55-Doc JSON  |  | Memory Mgr    |  | LangChain      |
  | (pypdf +     |  | Corpus       |  | Buffer /      |  | create_agent   |
  |  splitter)   |  | Loader       |  | Window /      |  |  1. RAG Search |
  +------+-------+  +------+-------+  | Summary       |  |  2. AST Calc   |
         |                 |          +-------+-------+  |  3. DuckDuckGo |
         +--------+--------+                  |          +-------+--------+
                  v                           |                  |
     +-------------------------+              |                  |
     |   ChromaDB Vector DB    | <------------+------------------+
     | (Local ONNX MiniLM /    |
     |  Optional Gemini Emb)   |
     +------------+------------+
                  |
                  v
     +-------------------------+
     | Grounded Gemini LLM     | -> Inline [1] filename.pdf — Page 2 citations
     | (v1beta preview-safe)   | -> Strict abstention when unsupported
     +-------------------------+
```

---

## Features & Week 2 Coverage

1. **Mini Project — AI-Powered PDF Knowledge Base (`PDF Chat` tab):**
   - Multi-PDF upload + 1-click **Load Sample PDFs** (`data/sample_pdfs/`).
   - Splits PDFs into overlapping chunks preserving `source` (filename) and `page` metadata.
   - Persists embeddings in **ChromaDB** using fast local ONNX MiniLM embeddings by default (or optional Gemini `gemini-embedding-001`).
   - Strictly grounded answers with inline `[1] filename.pdf — Page N` citations, expandable **Retrieved Sources & Snippets** cards, and explicit abstention when answers are absent.
2. **Task 1 — Vector Database with 55 Curated Documents (`55+ Docs Vector DB` tab + `tasks/vector_db_50_docs.py`):**
   - Indexes 55 curated docs (`data/knowledge_corpus_55.json`) covering LLMs, Transformers, RAG, LangChain, Vector DBs, Python, and AI Safety, with category filtering and similarity scores.
3. **Task 2 — Reusable LangChain RAG Pipeline (`src/rag_pipeline.py` + `tasks/rag_pipeline_demo.py`):**
   - Clean retrieval, numbered context formatting, `MessagesPlaceholder` chat history, and Gemini synthesis.
4. **Task 3 — Conversational Memory Strategies (`src/memory_manager.py` + `Memory Lab` tab + `tasks/memory_comparison.py`):**
   - Switch live between **Buffer**, **Window (`k` turns)**, and **Summary** memory (with Gemini summarization and an offline extractive fallback).
5. **Task 4 — Multi-Tool LangChain Agent (`src/agent_tools.py` + `AI Agent` tab + `tasks/langchain_agent_demo.py`):**
   - 3 custom `@tool`s: `search_knowledge_base`, `calculator` (AST-safe evaluator — never raw `eval()`), and `web_search` (DuckDuckGo via `ddgs`), complete with an expandable **Tool Execution Trace**.

---

## Project Structure

```text
citeai-rag-studio/
├── app.py                        # Frosted Glassmorphism Streamlit UI (4 tabs)
├── src/
│   ├── __init__.py
│   ├── config.py                 # Settings, Gemini model config (v1beta), API key resolution
│   ├── embeddings.py             # Local ONNX MiniLM + offline hash fallback + Gemini embeddings
│   ├── pdf_ingest.py             # Multi-PDF extraction, chunking, and 3-PDF generator
│   ├── vector_store.py           # Persistent ChromaDB manager (PDF & 55-doc collections)
│   ├── rag_pipeline.py           # Grounded LangChain RAG chain with citations
│   ├── memory_manager.py         # Buffer, Window, and Summary memory strategies
│   └── agent_tools.py            # LangChain agent + 3 custom tools + execution trace
├── tasks/
│   ├── __init__.py
│   ├── vector_db_50_docs.py      # Task 1 standalone CLI script
│   ├── rag_pipeline_demo.py      # Task 2 standalone CLI script
│   ├── memory_comparison.py      # Task 3 standalone CLI script
│   └── langchain_agent_demo.py   # Task 4 standalone CLI script
├── data/
│   ├── knowledge_corpus_55.json  # 55-document GenAI knowledge corpus
│   └── sample_pdfs/              # 3 auto-generated sample PDFs
├── tests/
│   └── test_citeai.py            # Unit tests (real temp ChromaDB, mocked LLMs, AST math)
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup & Run Locally

1. **Create & activate virtual environment**
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```
3. **Configure your Gemini API key**
   - Copy `.env.example` to `.env` and set `GEMINI_API_KEY=...` (or paste your key in the sidebar).
4. **Launch CiteAI**
   ```powershell
   streamlit run app.py
   ```

## Run Standalone Task Scripts & Tests
```powershell
pytest -v
python tasks/vector_db_50_docs.py
python tasks/rag_pipeline_demo.py
python tasks/memory_comparison.py
python tasks/langchain_agent_demo.py
```

---

## Interview Walkthrough Talking Points
- **Why Local Embeddings by Default?** Indexing 55+ documents and multi-page PDFs with local ONNX `all-MiniLM-L6-v2` avoids API rate limits and works offline, while keeping Gemini embeddings selectable as an option.
- **How Grounding Prevents Hallucinations:** Every chunk carries `source` and `page` metadata; the RAG prompt enforces inline `[n]` citations, filters low-similarity queries, and explicitly abstains if evidence isn't retrieved.
- **Memory Tradeoffs:** Buffer preserves exact history at `O(turns)` token growth; Window caps tokens cleanly at `2k` messages; Summary compresses older history via an LLM call while keeping recent turns verbatim.
- **Agent Safety:** `calculator` uses Python `ast.parse` with strict node/operator whitelisting instead of `eval()`, preventing arbitrary code execution.

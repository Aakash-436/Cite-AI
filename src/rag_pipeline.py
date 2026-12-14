"""Grounded LangChain RAG pipeline with inline numbered citations and strict abstention."""

from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from src.config import DEFAULT_GEMINI_MODEL, DEFAULT_TOP_K, PDF_COLLECTION_NAME, build_gemini_chat_model
from src.vector_store import ChromaVectorStoreManager, SearchMatch

NO_DOCS_MESSAGE = (
    "No PDF documents are indexed yet. Upload PDFs or click **Load Sample PDFs** in the sidebar first."
)
NOT_COVERED_MESSAGE = (
    "I could not find enough supporting information in the indexed knowledge base to answer that reliably."
)

STRICT_RAG_SYSTEM_PROMPT = """You are CiteAI, a strictly grounded document question-answering assistant.

Follow these mandatory rules:
1. Answer ONLY using facts explicitly stated in the numbered `<context>` passages below.
2. Cite every factual statement inline using the exact bracketed number(s) from the context, such as `[1]` or `[1][2]`.
3. Never use outside knowledge or guess missing details.
4. If the retrieved passages do not contain the answer, respond ONLY with:
   "I could not find this information in the uploaded knowledge base."
5. Keep answers clear, concise, and well-structured.

<context>
{context}
</context>"""


@dataclass(frozen=True)
class SourceCitation:
    """Structured citation card returned alongside an answer."""

    index: int
    source: str
    page: int
    similarity_score: float
    snippet: str

    @property
    def label(self) -> str:
        return f"[{self.index}] {self.source} — Page {self.page}"


@dataclass(frozen=True)
class RagResponse:
    """Complete output of a RAG query including grounded answer and source snippets."""

    question: str
    answer: str
    citations: tuple[SourceCitation, ...]
    formatted_context: str


def format_retrieved_context(matches: list[SearchMatch]) -> tuple[str, tuple[SourceCitation, ...]]:
    """Format ChromaDB matches into numbered context blocks and `SourceCitation` objects."""
    context_blocks: list[str] = []
    citations: list[SourceCitation] = []

    for idx, match in enumerate(matches, start=1):
        meta = match.document.metadata or {}
        source = str(meta.get("source") or meta.get("title") or "unknown")
        page = int(meta.get("page") or 1)
        snippet = match.document.page_content.strip()

        context_blocks.append(f"[{idx}] Source: {source} — Page {page}\n{snippet}")
        citations.append(
            SourceCitation(
                index=idx,
                source=source,
                page=page,
                similarity_score=match.similarity_score,
                snippet=snippet,
            )
        )

    return "\n\n---\n\n".join(context_blocks), tuple(citations)


def _extract_text_content(message: Any) -> str:
    """Normalize LangChain AIMessage `.content` (string or list of content parts) to text."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [
            part.get("text", "") if isinstance(part, dict) else str(part)
            for part in content
        ]
        return "".join(parts).strip()
    return str(content).strip()


class GroundedRagPipeline:
    """Retrieves relevant chunks from ChromaDB and generates cited answers with Gemini."""

    def __init__(
        self,
        vector_manager: ChromaVectorStoreManager,
        *,
        collection_name: str = PDF_COLLECTION_NAME,
        chat_model: BaseChatModel | None = None,
        api_key: str | None = None,
        model_name: str = DEFAULT_GEMINI_MODEL,
        temperature: float = 0.2,
    ) -> None:
        self.vector_manager = vector_manager
        self.collection_name = collection_name
        self._chat_model = chat_model
        self._api_key = api_key
        self._model_name = model_name
        self._temperature = temperature
        self._prompt = ChatPromptTemplate.from_messages(
            [
                ("system", STRICT_RAG_SYSTEM_PROMPT),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{question}"),
            ]
        )

    def _get_llm(self) -> BaseChatModel:
        if self._chat_model is not None:
            return self._chat_model
        return build_gemini_chat_model(
            api_key=self._api_key,
            model=self._model_name,
            temperature=self._temperature,
        )

    def ask(
        self,
        question: str,
        *,
        top_k: int = DEFAULT_TOP_K,
        chat_history: list[BaseMessage] | None = None,
        min_similarity: float = 0.12,
    ) -> RagResponse:
        """Retrieve top-k chunks and synthesize a strictly grounded, cited answer."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Please enter a question.")

        stats = self.vector_manager.get_stats(self.collection_name)
        if stats.chunk_count == 0:
            return RagResponse(
                question=cleaned_question,
                answer=NO_DOCS_MESSAGE,
                citations=(),
                formatted_context="",
            )

        matches = self.vector_manager.similarity_search(
            self.collection_name,
            cleaned_question,
            top_k=top_k,
        )
        if not matches or matches[0].similarity_score < min_similarity:
            return RagResponse(
                question=cleaned_question,
                answer=NOT_COVERED_MESSAGE,
                citations=(),
                formatted_context="",
            )

        formatted_context, citations = format_retrieved_context(matches)
        chain = self._prompt | self._get_llm()
        ai_message = chain.invoke(
            {
                "context": formatted_context,
                "chat_history": chat_history or [],
                "question": cleaned_question,
            }
        )
        answer_text = _extract_text_content(ai_message) or NOT_COVERED_MESSAGE

        return RagResponse(
            question=cleaned_question,
            answer=answer_text,
            citations=citations,
            formatted_context=formatted_context,
        )

"""LangChain tool-calling agent with 3 custom tools: RAG search, AST calculator, and DuckDuckGo."""

import ast
from dataclasses import dataclass
import math
import operator
from typing import Any, Callable

from langchain.agents import create_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool

from src.config import (
    CORPUS_COLLECTION_NAME,
    DEFAULT_GEMINI_MODEL,
    PDF_COLLECTION_NAME,
    build_gemini_chat_model,
)
from src.vector_store import ChromaVectorStoreManager

_ALLOWED_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_ALLOWED_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_ALLOWED_MATH_FUNCS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
}

_ALLOWED_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


class SafeMathError(ValueError):
    """Raised when an expression contains unsupported or unsafe syntax."""


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)

    if isinstance(node, ast.Name):
        if node.id in _ALLOWED_CONSTANTS:
            return _ALLOWED_CONSTANTS[node.id]
        raise SafeMathError(f"Unknown identifier: {node.id}")

    if isinstance(node, ast.BinOp):
        op_fn = _ALLOWED_BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise SafeMathError(f"Unsupported operator: {type(node.op).__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise SafeMathError("Exponent magnitude exceeds safe limit (1000).")
        return float(op_fn(left, right))

    if isinstance(node, ast.UnaryOp):
        unary_fn = _ALLOWED_UNARY_OPS.get(type(node.op))
        if unary_fn is None:
            raise SafeMathError(f"Unsupported unary operator: {type(node.op).__name__}")
        return float(unary_fn(_eval_ast_node(node.operand)))

    if isinstance(node, ast.Call):
        if node.keywords or not isinstance(node.func, ast.Name):
            raise SafeMathError("Only simple whitelisted math function calls are allowed.")
        fn = _ALLOWED_MATH_FUNCS.get(node.func.id)
        if fn is None:
            raise SafeMathError(f"Unsupported function: {node.func.id}")
        args = [_eval_ast_node(arg) for arg in node.args]
        return float(fn(*args))

    raise SafeMathError(f"Disallowed expression syntax: {type(node).__name__}")


def safe_calculate(expression: str) -> str:
    """Safely evaluate a numeric expression using Python's `ast` (never raw `eval()`)."""
    cleaned = expression.strip()
    if not cleaned:
        raise SafeMathError("Expression cannot be empty.")
    try:
        tree = ast.parse(cleaned, mode="eval")
        value = _eval_ast_node(tree)
    except SafeMathError:
        raise
    except ZeroDivisionError as exc:
        raise SafeMathError("Division by zero is not allowed.") from exc
    except Exception as exc:  # noqa: BLE001
        raise SafeMathError(f"Invalid math expression: {exc}") from exc

    if value.is_integer():
        return str(int(value))
    return f"{value:.6g}"


def run_duckduckgo_search(query: str, max_results: int = 4) -> str:
    """Execute a live DuckDuckGo web search with graceful offline/error handling."""
    cleaned = query.strip()
    if not cleaned:
        return "Web search skipped: query was empty."
    try:
        from ddgs import DDGS

        results = list(DDGS().text(cleaned, max_results=max_results))
    except Exception as exc:  # noqa: BLE001 - Return readable tool message rather than crashing agent.
        return f"Web search failed gracefully ({exc})."

    if not results:
        return f"No web search results found for: {cleaned}"

    lines: list[str] = []
    for idx, item in enumerate(results, start=1):
        title = item.get("title", "Untitled")
        href = item.get("href", "")
        body = item.get("body", "")
        lines.append(f"[{idx}] {title}\nURL: {href}\nSnippet: {body}")
    return "\n\n".join(lines)


@dataclass(frozen=True)
class ToolTraceStep:
    """One captured tool invocation from the LangChain agent loop."""

    step_index: int
    tool_name: str
    tool_input: Any
    tool_output: str


@dataclass(frozen=True)
class AgentRunResult:
    """Final agent answer paired with its ordered tool execution trace."""

    question: str
    answer: str
    trace: tuple[ToolTraceStep, ...]


def build_agent_tools(
    vector_manager: ChromaVectorStoreManager,
    *,
    web_search_fn: Callable[[str], str] = run_duckduckgo_search,
) -> list[Any]:
    """Create the 3 LangChain `@tool` functions bound to `vector_manager`."""

    @tool
    def search_knowledge_base(query: str) -> str:
        """Search the indexed PDF knowledge base (and 55-doc corpus fallback) for grounded facts."""
        pdf_stats = vector_manager.get_stats(PDF_COLLECTION_NAME)
        target_collection = (
            PDF_COLLECTION_NAME if pdf_stats.chunk_count > 0 else CORPUS_COLLECTION_NAME
        )
        matches = vector_manager.similarity_search(target_collection, query, top_k=4)
        if not matches:
            return (
                "No relevant documents found in the vector store. "
                "Index PDFs or the 55-doc corpus first."
            )
        formatted = []
        for idx, match in enumerate(matches, start=1):
            meta = match.document.metadata or {}
            src = meta.get("source") or meta.get("title") or "unknown"
            page = meta.get("page") or 1
            formatted.append(
                f"[{idx}] {src} — Page {page} (score {match.similarity_score:.2f})\n"
                f"{match.document.page_content}"
            )
        return "\n\n".join(formatted)

    @tool
    def calculator(expression: str) -> str:
        """Evaluate arithmetic and math expressions safely (e.g., '(500 - 185) * 1.05', 'sqrt(144)')."""
        try:
            return safe_calculate(expression)
        except SafeMathError as err:
            return f"Calculator error: {err}"

    @tool
    def web_search(query: str) -> str:
        """Search the live web using DuckDuckGo for current events or facts outside the PDFs."""
        return web_search_fn(query)

    return [search_knowledge_base, calculator, web_search]


AGENT_SYSTEM_PROMPT = (
    "You are CiteAI Agent, a helpful assistant with access to three tools:\n"
    "1. `search_knowledge_base`: Always check this first for PDFs, company policy, or AI/RAG topics.\n"
    "2. `calculator`: Always use this for any arithmetic, percentages, or numeric calculations.\n"
    "3. `web_search`: Use this when up-to-date public web information is needed outside the PDFs.\n\n"
    "Be transparent, cite sources returned by tools, and never invent tool outputs."
)


def extract_tool_trace(messages: list[Any]) -> tuple[str, tuple[ToolTraceStep, ...]]:
    """Extract `(final_answer, tool_trace)` from a LangGraph/LangChain agent message list."""
    pending_calls: dict[str, tuple[str, Any]] = {}
    traces: list[ToolTraceStep] = []
    final_answer = ""

    for msg in messages:
        if isinstance(msg, AIMessage):
            for call in msg.tool_calls or []:
                call_id = str(call.get("id") or f"call_{len(pending_calls)}")
                pending_calls[call_id] = (str(call.get("name", "unknown")), call.get("args", {}))

            content = msg.content
            if isinstance(content, list):
                content = "".join(
                    p.get("text", "") if isinstance(p, dict) else str(p) for p in content
                )
            if isinstance(content, str) and content.strip() and not msg.tool_calls:
                final_answer = content.strip()

        elif isinstance(msg, ToolMessage):
            call_id = str(getattr(msg, "tool_call_id", ""))
            tool_name, tool_input = pending_calls.get(
                call_id,
                (str(getattr(msg, "name", "tool")), {}),
            )
            traces.append(
                ToolTraceStep(
                    step_index=len(traces) + 1,
                    tool_name=tool_name,
                    tool_input=tool_input,
                    tool_output=str(msg.content),
                )
            )

    return final_answer, tuple(traces)


class CiteAIAgentRunner:
    """Runs the 3-tool LangChain agent and returns both answer and execution trace."""

    def __init__(
        self,
        vector_manager: ChromaVectorStoreManager,
        *,
        chat_model: BaseChatModel | None = None,
        api_key: str | None = None,
        model_name: str = DEFAULT_GEMINI_MODEL,
        temperature: float = 0.1,
        web_search_fn: Callable[[str], str] = run_duckduckgo_search,
    ) -> None:
        self.vector_manager = vector_manager
        self._chat_model = chat_model
        self._api_key = api_key
        self._model_name = model_name
        self._temperature = temperature
        self.tools = build_agent_tools(vector_manager, web_search_fn=web_search_fn)

    def _get_llm(self) -> BaseChatModel:
        if self._chat_model is not None:
            return self._chat_model
        return build_gemini_chat_model(
            api_key=self._api_key,
            model=self._model_name,
            temperature=self._temperature,
        )

    def run(self, question: str) -> AgentRunResult:
        """Invoke the LangChain agent and capture every tool call and output."""
        cleaned = question.strip()
        if not cleaned:
            raise ValueError("Please enter a prompt for the agent.")

        agent = create_agent(
            model=self._get_llm(),
            tools=self.tools,
            system_prompt=AGENT_SYSTEM_PROMPT,
        )
        result = agent.invoke({"messages": [{"role": "user", "content": cleaned}]})
        messages = result.get("messages", [])
        final_answer, trace = extract_tool_trace(messages)
        return AgentRunResult(
            question=cleaned,
            answer=final_answer or "Agent completed without a text response.",
            trace=trace,
        )

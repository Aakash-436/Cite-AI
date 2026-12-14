"""Conversational memory implementations: Buffer, Window, and Summary."""

from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

MemoryMode = Literal["buffer", "window", "summary"]

MEMORY_MODE_LABELS: dict[MemoryMode, str] = {
    "buffer": "Buffer Memory (Full History)",
    "window": "Window Memory (Last k Turns)",
    "summary": "Summary Memory (Compressed History)",
}


@dataclass(frozen=True)
class ConversationTurn:
    """One user-assistant exchange stored by the memory manager."""

    user_message: str
    assistant_message: str


@dataclass(frozen=True)
class MemoryInspection:
    """Snapshot of the active memory strategy and exact context passed to the LLM."""

    mode: MemoryMode
    mode_label: str
    total_turns: int
    retained_messages: tuple[BaseMessage, ...]
    running_summary: str
    estimated_tokens: int


def _estimate_tokens(messages: list[BaseMessage]) -> int:
    """Approximate token count (~4 characters per token) for transparent memory comparison."""
    total_chars = sum(len(str(msg.content)) for msg in messages)
    return max(1, total_chars // 4) if total_chars else 0


def _offline_extractive_summary(existing_summary: str, evicted_turns: list[ConversationTurn]) -> str:
    """Deterministic fallback summarizer when no Gemini API key/LLM is configured."""
    bullets: list[str] = []
    if existing_summary.strip():
        bullets.append(existing_summary.strip())
    for turn in evicted_turns:
        user_snippet = " ".join(turn.user_message.split())[:110]
        ai_snippet = " ".join(turn.assistant_message.split())[:130]
        bullets.append(f"- User asked: {user_snippet} | Assistant noted: {ai_snippet}")
    # Keep summary concise if many turns accumulate offline.
    return "\n".join(bullets[-6:])


class ConversationMemoryManager:
    """Unified manager supporting Buffer, Window, and Summary memory strategies."""

    def __init__(
        self,
        *,
        mode: MemoryMode = "buffer",
        window_k: int = 3,
        recent_turns_for_summary: int = 1,
        summarizer_llm: BaseChatModel | None = None,
    ) -> None:
        self.mode: MemoryMode = mode
        self.window_k: int = max(1, window_k)
        self.recent_turns_for_summary: int = max(1, recent_turns_for_summary)
        self.summarizer_llm = summarizer_llm
        self.turns: list[ConversationTurn] = []
        self.running_summary: str = ""
        self._summarized_up_to: int = 0

    def configure(
        self,
        *,
        mode: MemoryMode | None = None,
        window_k: int | None = None,
        summarizer_llm: BaseChatModel | None = None,
    ) -> None:
        """Update memory settings on the fly without wiping existing conversation turns."""
        if mode is not None:
            self.mode = mode
        if window_k is not None:
            self.window_k = max(1, window_k)
        if summarizer_llm is not None:
            self.summarizer_llm = summarizer_llm

    def clear(self) -> None:
        """Reset all stored turns and summaries."""
        self.turns.clear()
        self.running_summary = ""
        self._summarized_up_to = 0

    def add_turn(self, user_message: str, assistant_message: str) -> None:
        """Record a new conversation exchange and refresh summary state if needed."""
        self.turns.append(
            ConversationTurn(
                user_message=user_message.strip(),
                assistant_message=assistant_message.strip(),
            )
        )
        if self.mode == "summary":
            self._compress_if_needed()

    def _summarize_with_llm(self, evicted_turns: list[ConversationTurn]) -> str:
        """Compress evicted turns using Gemini when available, falling back cleanly offline."""
        if self.summarizer_llm is None:
            return _offline_extractive_summary(self.running_summary, evicted_turns)

        turns_text = "\n".join(
            f"User: {t.user_message}\nAssistant: {t.assistant_message}" for t in evicted_turns
        )
        prompt = (
            "Progressively summarize the conversation lines below, preserving key entities, "
            "user goals, numbers, and factual conclusions in 3-5 concise bullet points.\n\n"
            f"Current summary:\n{self.running_summary or '(none)'}\n\n"
            f"New exchanges to merge:\n{turns_text}\n\n"
            "Updated concise summary:"
        )
        try:
            response: Any = self.summarizer_llm.invoke(prompt)
            text = getattr(response, "content", response)
            if isinstance(text, list):
                text = "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in text)
            cleaned = str(text).strip()
            return cleaned or _offline_extractive_summary(self.running_summary, evicted_turns)
        except Exception:  # noqa: BLE001 - Never lose chat state if summarization fails.
            return _offline_extractive_summary(self.running_summary, evicted_turns)

    def _compress_if_needed(self) -> None:
        cutoff = len(self.turns) - self.recent_turns_for_summary
        if cutoff > self._summarized_up_to:
            evicted = self.turns[self._summarized_up_to : cutoff]
            self.running_summary = self._summarize_with_llm(evicted)
            self._summarized_up_to = cutoff

    def get_context_messages(self) -> list[BaseMessage]:
        """Build the exact list of LangChain messages sent to the chat model."""
        if self.mode == "buffer":
            selected_turns = self.turns
            messages: list[BaseMessage] = []
        elif self.mode == "window":
            selected_turns = self.turns[-self.window_k :]
            messages = []
        else:
            # Ensure summary is up to date even if user switched from buffer -> summary mid-chat.
            self._compress_if_needed()
            selected_turns = self.turns[-self.recent_turns_for_summary :] if self.turns else []
            messages = []
            if self.running_summary:
                messages.append(
                    SystemMessage(
                        content=f"Summary of earlier conversation:\n{self.running_summary}"
                    )
                )

        for turn in selected_turns:
            messages.append(HumanMessage(content=turn.user_message))
            messages.append(AIMessage(content=turn.assistant_message))
        return messages

    def inspect(self) -> MemoryInspection:
        """Return diagnostic metrics and retained messages for the active memory mode."""
        msgs = self.get_context_messages()
        return MemoryInspection(
            mode=self.mode,
            mode_label=MEMORY_MODE_LABELS[self.mode],
            total_turns=len(self.turns),
            retained_messages=tuple(msgs),
            running_summary=self.running_summary,
            estimated_tokens=_estimate_tokens(msgs),
        )

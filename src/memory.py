"""
memory.py
─────────────────────────────────────────────────────────────────
Per-session conversation memory with:
  • Sliding window of recent turns     (verbatim, for context)
  • Automatic summarisation of old turns (LLM-powered)
  • Token budget enforcement            (prevents context overflow)
  • Serialisable to/from dict           (for Flask session storage)

Design
──────
  _turns   : deque of ConversationTurn  ← recent verbatim history
  _summary : str                        ← compressed older turns

When len(_turns) > SUMMARIZE_AFTER_TURNS:
  → summarise the oldest (len - MAX_HISTORY_TURNS) turns with the LLM
  → discard them, keeping only the new summary + recent window

Token budgeting
───────────────
  A rough character-based estimator (4 chars ≈ 1 token) gates how
  many recent turns are injected into the LLM prompt.  This prevents
  the history block from crowding out the retrieved context.

Public API
──────────
  memory = ChatMemory()
  memory.add_turn(question, answer, detected_lang, english_query)
  section = memory.get_history_prompt_section(llm)   # str for prompt
  memory.to_dict()                                   # → dict (session)
  memory.from_dict(d)                                # restore from session
  memory.clear()
─────────────────────────────────────────────────────────────────
"""

import logging
from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

from config import (
    MAX_HISTORY_TOKENS,
    MAX_HISTORY_TURNS,
    SUMMARIZE_AFTER_TURNS,
)
from src.prompts import SUMMARIZE_HISTORY_PROMPT

logger = logging.getLogger(__name__)

_CHARS_PER_TOKEN = 4   # rough estimate; works for Tamil + English mix


def _estimate_tokens(text: str) -> int:
    """Rough token count: 1 token ≈ 4 characters."""
    return max(1, len(text) // _CHARS_PER_TOKEN)


# ─────────────────────────────────────────────────────────────────
# Data model for a single conversation turn
# ─────────────────────────────────────────────────────────────────

@dataclass
class ConversationTurn:
    question     : str
    answer       : str                       # plain text (HTML-stripped)
    detected_lang: str  = "en"
    english_query: str  = ""
    timestamp    : str  = field(
        default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ConversationTurn":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ─────────────────────────────────────────────────────────────────
# Main memory class
# ─────────────────────────────────────────────────────────────────

class ChatMemory:
    """
    Manages per-session conversation history.

    Parameters
    ----------
    max_turns : Hard cap on verbatim turns kept (default: MAX_HISTORY_TURNS)
    """

    def __init__(self, max_turns: int = MAX_HISTORY_TURNS) -> None:
        self._turns   : deque = deque(maxlen=max_turns * 2)  # generous buffer
        self._summary : str   = ""
        self._max_turns = max_turns

    # ── Public interface ─────────────────────────────────────────

    def add_turn(
        self,
        question     : str,
        answer       : str,
        detected_lang: str = "en",
        english_query: str = "",
    ) -> None:
        """Append a completed Q/A turn to memory."""
        turn = ConversationTurn(
            question=question,
            answer=answer,
            detected_lang=detected_lang,
            english_query=english_query,
        )
        self._turns.append(turn)
        logger.info(
            "[Memory] Turn added (#%d). Lang=%s  Q='%s'",
            len(self._turns), detected_lang, question[:50],
        )

    def get_history_prompt_section(self, llm=None) -> str:
        """
        Return the history block to inject into the LLM prompt.

        If there are more turns than SUMMARIZE_AFTER_TURNS and an LLM
        is provided, older turns are compressed first.

        The returned string is empty if no history exists.
        """
        if not self._turns and not self._summary:
            return ""

        # Summarise old turns if needed
        if llm and len(self._turns) > SUMMARIZE_AFTER_TURNS:
            self._summarise_old_turns(llm)

        parts: List[str] = []

        # 1. Prepend existing summary
        if self._summary:
            parts.append(
                "**முந்தைய உரையாடல் சுருக்கம் (Earlier Conversation Summary):**\n"
                f"{self._summary}"
            )

        # 2. Recent verbatim turns (token-budgeted)
        recent = self._get_recent_turns_within_budget()
        if recent:
            parts.append("**சமீபத்திய உரையாடல் (Recent Conversation):**")
            for turn in recent:
                parts.append(f"பயனர்: {turn.question}")
                # Trim very long answers to save tokens
                ans = turn.answer if len(turn.answer) <= 400 else turn.answer[:400] + " …"
                parts.append(f"சைபர் மித்ரா: {ans}")

        if not parts:
            return ""

        header  = "\n════════════════════════════════════════\n"
        header += "உரையாடல் வரலாறு (Conversation History):\n"
        header += "════════════════════════════════════════"
        section = "\n".join(parts)
        return f"{header}\n{section}\n"

    def get_serialisable_history(self) -> List[dict]:
        """Return all turns as a list of dicts for Flask session storage."""
        return [t.to_dict() for t in self._turns]

    def clear(self) -> None:
        """Wipe all memory (called on /clear_conversation)."""
        self._turns.clear()
        self._summary = ""
        logger.info("[Memory] Memory cleared.")

    def to_dict(self) -> dict:
        """Serialise the full memory state to a plain dict (for session)."""
        return {
            "turns"  : [t.to_dict() for t in self._turns],
            "summary": self._summary,
        }

    def from_dict(self, data: dict) -> None:
        """Restore memory state from a plain dict (loaded from session)."""
        self._turns   = deque(
            [ConversationTurn.from_dict(d) for d in data.get("turns", [])],
            maxlen=self._max_turns * 2,
        )
        self._summary = data.get("summary", "")
        logger.info("[Memory] Restored %d turn(s) from session.", len(self._turns))

    def __len__(self) -> int:
        return len(self._turns)

    # ── Private helpers ──────────────────────────────────────────

    def _get_recent_turns_within_budget(self) -> List[ConversationTurn]:
        """
        Walk backwards through recent turns and include them while the
        cumulative token estimate stays within MAX_HISTORY_TOKENS.
        Returns a chronologically ordered list.
        """
        all_recent = list(self._turns)[-self._max_turns:]
        selected   : List[ConversationTurn] = []
        used_tokens = 0

        for turn in reversed(all_recent):
            t = _estimate_tokens(turn.question + turn.answer)
            if used_tokens + t > MAX_HISTORY_TOKENS:
                logger.debug(
                    "[Memory] Token budget (%d) reached after %d turn(s).",
                    MAX_HISTORY_TOKENS, len(selected),
                )
                break
            selected.insert(0, turn)
            used_tokens += t

        logger.debug(
            "[Memory] %d recent turn(s) selected (~%d tokens).",
            len(selected), used_tokens,
        )
        return selected

    def _summarise_old_turns(self, llm) -> None:
        """
        Summarise turns older than the recent window using the LLM and
        discard them, keeping only the summary + the recent window.
        Runs silently on failure (old turns kept as-is).
        """
        all_turns  = list(self._turns)
        cutoff     = max(0, len(all_turns) - self._max_turns)
        old_turns  = all_turns[:cutoff]

        if not old_turns:
            return

        logger.info("[Memory] Summarising %d old turn(s) …", len(old_turns))

        history_text = "\n".join(
            f"User: {t.question}\nBot: {t.answer}" for t in old_turns
        )

        try:
            prompt_str  = SUMMARIZE_HISTORY_PROMPT.format(history=history_text)
            response    = llm.invoke(prompt_str)
            new_summary = (
                response.content.strip()
                if hasattr(response, "content")
                else str(response).strip()
            )

            # Append to any previous summary
            self._summary = (
                f"{self._summary}\n{new_summary}" if self._summary else new_summary
            )

            # Discard the now-summarised turns
            self._turns = deque(all_turns[cutoff:], maxlen=self._max_turns * 2)
            logger.info(
                "[Memory] Summarisation complete; %d turn(s) discarded.", cutoff
            )

        except Exception as exc:
            logger.error(
                "[Memory] Summarisation failed (%s) – keeping old turns.", exc
            )

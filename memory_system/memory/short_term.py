"""
Short-Term Memory — in-process sliding-window conversation history.

Features
--------
* Token-aware trimming (configurable budget).
* Stores messages with role, timestamp, and arbitrary metadata.
* Supports multi-session via session_id.
* Thread-safe reads (single-writer assumption per session).
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from datetime import datetime
from typing import Deque, Dict, List, Optional

from memory_system.config.models import ChatMessage, MessageRole
from memory_system.config.observability import estimate_tokens, get_logger
from memory_system.config.settings import get_settings

logger = get_logger(__name__)


class ShortTermMemory:
    """
    Per-session circular buffer of chat messages with token-aware trimming.

    Usage::

        stm = ShortTermMemory()
        stm.add_message(session_id, ChatMessage(role="user", content="Hello"))
        history = stm.get_history(session_id, last_n=10)
    """

    def __init__(self) -> None:
        cfg = get_settings().short_term_memory
        self._max_turns = cfg.max_turns
        self._max_tokens = cfg.max_tokens
        self._tokens_per_char = cfg.tokens_per_char

        # session_id → deque of ChatMessage
        self._sessions: Dict[str, Deque[ChatMessage]] = defaultdict(
            lambda: deque(maxlen=self._max_turns * 2)  # *2 for user+assistant pairs
        )
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add_message(
        self,
        session_id: str,
        role: MessageRole,
        content: str,
        metadata: Optional[Dict] = None,
    ) -> ChatMessage:
        """Add a message to the session history."""
        token_estimate = estimate_tokens(content)
        msg = ChatMessage(
            role=role,
            content=content,
            timestamp=datetime.utcnow(),
            token_estimate=token_estimate,
            metadata=metadata or {},
        )
        with self._lock:
            self._sessions[session_id].append(msg)
            self._trim_to_budget(session_id)
        logger.debug(
            f"[STM] Added '{role}' message to session '{session_id}' "
            f"(~{token_estimate} tokens)"
        )
        return msg

    def add_chat_message(self, session_id: str, message: ChatMessage) -> None:
        """Add an already-constructed ChatMessage object."""
        if message.token_estimate == 0:
            message.token_estimate = estimate_tokens(message.content)
        with self._lock:
            self._sessions[session_id].append(message)
            self._trim_to_budget(session_id)

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_history(
        self,
        session_id: str,
        last_n: Optional[int] = None,
    ) -> List[ChatMessage]:
        """Return messages for a session (newest last)."""
        with self._lock:
            msgs = list(self._sessions.get(session_id, []))
        if last_n is not None:
            msgs = msgs[-last_n:]
        return msgs

    def get_recent_turns(self, session_id: str, n_turns: int = 5) -> List[ChatMessage]:
        """Return last n_turns × 2 messages (user + assistant pairs)."""
        return self.get_history(session_id, last_n=n_turns * 2)

    def get_token_count(self, session_id: str) -> int:
        """Current token usage for a session."""
        return sum(m.token_estimate for m in self._sessions.get(session_id, []))

    def get_all_sessions(self) -> List[str]:
        return list(self._sessions.keys())

    def get_all_messages(self, session_id: str) -> List[ChatMessage]:
        """Return all messages for a session. Used by ConsolidationEngine."""
        return self.get_history(session_id)

    def session_turn_count(self, session_id: str) -> int:
        return len(self._sessions.get(session_id, []))

    # ------------------------------------------------------------------
    # Housekeeping
    # ------------------------------------------------------------------

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
        logger.info(f"[STM] Cleared session '{session_id}'")

    def clear_all(self) -> None:
        with self._lock:
            self._sessions.clear()
        logger.info("[STM] Cleared all sessions")

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _trim_to_budget(self, session_id: str) -> None:
        """Pop oldest messages until within token budget (called under lock)."""
        buf = self._sessions[session_id]
        while buf:
            total = sum(m.token_estimate for m in buf)
            if total <= self._max_tokens:
                break
            buf.popleft()
            logger.debug(f"[STM] Trimmed oldest message from session '{session_id}'")

    def stats(self, session_id: str) -> Dict:
        msgs = self.get_history(session_id)
        return {
            "session_id": session_id,
            "turn_count": len(msgs),
            "token_count": sum(m.token_estimate for m in msgs),
            "oldest_timestamp": msgs[0].timestamp.isoformat() if msgs else None,
            "newest_timestamp": msgs[-1].timestamp.isoformat() if msgs else None,
        }

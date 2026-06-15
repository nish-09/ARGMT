"""
Unit tests for Short-Term Memory.
"""
from __future__ import annotations

import time
import pytest

from memory_system.config.models import ChatMessage, MessageRole
from memory_system.memory.short_term import ShortTermMemory


class TestShortTermMemory:
    def setup_method(self):
        self.stm = ShortTermMemory()

    def test_add_and_retrieve(self):
        self.stm.add_message("s1", MessageRole.USER, "Hello there")
        history = self.stm.get_history("s1")
        assert len(history) == 1
        assert history[0].content == "Hello there"
        assert history[0].role == MessageRole.USER

    def test_multiple_messages_ordered(self):
        self.stm.add_message("s2", MessageRole.USER, "First")
        self.stm.add_message("s2", MessageRole.ASSISTANT, "Second")
        self.stm.add_message("s2", MessageRole.USER, "Third")
        history = self.stm.get_history("s2")
        assert history[0].content == "First"
        assert history[-1].content == "Third"

    def test_last_n_filter(self):
        for i in range(10):
            self.stm.add_message("s3", MessageRole.USER, f"msg {i}")
        history = self.stm.get_history("s3", last_n=3)
        assert len(history) == 3
        assert history[-1].content == "msg 9"

    def test_empty_session_returns_empty(self):
        history = self.stm.get_history("nonexistent")
        assert history == []

    def test_clear_session(self):
        self.stm.add_message("s4", MessageRole.USER, "to be cleared")
        self.stm.clear_session("s4")
        assert self.stm.get_history("s4") == []

    def test_token_estimate_populated(self):
        self.stm.add_message("s5", MessageRole.USER, "Hello world")
        history = self.stm.get_history("s5")
        assert history[0].token_estimate > 0

    def test_session_isolation(self):
        self.stm.add_message("session_a", MessageRole.USER, "Session A message")
        self.stm.add_message("session_b", MessageRole.USER, "Session B message")
        a = self.stm.get_history("session_a")
        b = self.stm.get_history("session_b")
        assert len(a) == 1
        assert len(b) == 1
        assert a[0].content != b[0].content

    def test_stats(self):
        self.stm.add_message("s_stats", MessageRole.USER, "Test message for stats")
        stats = self.stm.stats("s_stats")
        assert stats["turn_count"] == 1
        assert stats["token_count"] > 0
        assert stats["newest_timestamp"] is not None

    def test_get_recent_turns(self):
        for i in range(6):
            role = MessageRole.USER if i % 2 == 0 else MessageRole.ASSISTANT
            self.stm.add_message("s_turns", role, f"message {i}")
        turns = self.stm.get_recent_turns("s_turns", n_turns=2)
        assert len(turns) <= 4  # 2 pairs max

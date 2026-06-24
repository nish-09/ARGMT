"""
Tests for the Feedback Analyzer and Memory Updater.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from memory_system.config.models import (
    FeedbackSignal,
    FeedbackSignalType,
    MemorySource,
    RetrievedChunk,
)
from memory_system.feedback.analyzer import FeedbackAnalyzer, MemoryUpdater


@pytest.fixture
def retrieved_chunks():
    return [
        RetrievedChunk(
            id="ltm_1",
            content="Memory 1",
            score=0.9,
            memory_source=MemorySource.LONG_TERM,
        ),
        RetrievedChunk(
            id="stm_1",
            content="Memory 2",
            score=0.9,
            memory_source=MemorySource.SHORT_TERM,
        ),
        RetrievedChunk(
            id="ext_1",
            content="Memory 3",
            score=0.9,
            memory_source=MemorySource.EXTERNAL_DOC,
        ),
    ]


# ---------------------------------------------------------------------------
# FeedbackAnalyzer Tests
# ---------------------------------------------------------------------------

class TestFeedbackAnalyzer:

    @pytest.fixture
    def analyzer(self):
        return FeedbackAnalyzer()

    def test_detects_implicit_correction(self, analyzer, retrieved_chunks):
        query = "Actually, that's incorrect. It was Python, not Java."
        signals = analyzer.analyze(query, "Answer", retrieved_chunks, "session_1")
        
        # Should only generate signals for LTM and EXTERNAL_DOC
        assert len(signals) == 2
        assert all(s.signal_type == FeedbackSignalType.IMPLICIT_CORRECT for s in signals)
        assert {s.memory_id for s in signals} == {"ltm_1", "ext_1"}
        assert all(s.confidence > 0.5 for s in signals)

    def test_detects_implicit_confirmation(self, analyzer, retrieved_chunks):
        query = "Yes, exactly right. Thanks!"
        signals = analyzer.analyze(query, "Answer", retrieved_chunks, "session_1")
        
        assert len(signals) == 2
        assert all(s.signal_type == FeedbackSignalType.IMPLICIT_CONFIRM for s in signals)

    def test_ignores_unrelated_queries(self, analyzer, retrieved_chunks):
        query = "What is the capital of France?"
        signals = analyzer.analyze(query, "Answer", retrieved_chunks, "session_1")
        
        assert len(signals) == 0

    def test_empty_retrieved_chunks(self, analyzer):
        query = "Actually you're wrong."
        signals = analyzer.analyze(query, "Answer", [], "session_1")
        
        assert len(signals) == 0


# ---------------------------------------------------------------------------
# MemoryUpdater Tests
# ---------------------------------------------------------------------------

class TestMemoryUpdater:

    @pytest.fixture
    def mock_ltm(self):
        ltm = MagicMock()
        collection = MagicMock()
        def mock_get(ids, include):
            if ids and ids[0] == "doc_1":
                return {"ids": [["doc_1"]], "metadatas": [{"importance_score": "0.5"}]}
            if ids and ids[0] == "missing":
                return {"ids": [], "metadatas": []}
            return {"ids": [], "metadatas": []}
        collection.get.side_effect = mock_get
        ltm._collection = collection
        return ltm

    @pytest.fixture
    def updater(self, mock_ltm):
        u = MemoryUpdater(ltm=mock_ltm)
        u._argmt_cfg.alpha = 0.1
        u._argmt_cfg.min_importance_score = 0.05
        u._argmt_cfg.max_importance_score = 1.0
        return u

    def test_apply_confirm_increases_importance(self, updater, mock_ltm):
        signal = FeedbackSignal(
            session_id="s1",
            memory_id="doc_1",
            signal_type=FeedbackSignalType.CONFIRM,
            confidence=1.0,
        )
        new_score = updater.apply(signal)
        
        # 0.5 + (0.1 * 1.0) = 0.6
        assert abs(new_score - 0.6) < 0.01
        mock_ltm._collection.update.assert_called_once()
        meta = mock_ltm._collection.update.call_args[1]["metadatas"][0]
        assert abs(float(meta["importance_score"]) - 0.6) < 0.01

    def test_apply_correct_decreases_importance(self, updater, mock_ltm):
        signal = FeedbackSignal(
            session_id="s1",
            memory_id="doc_1",
            signal_type=FeedbackSignalType.CORRECT,
            confidence=1.0,
        )
        new_score = updater.apply(signal)
        
        # 0.5 - (0.1 * 0.5 * 1.0) = 0.45
        assert abs(new_score - 0.45) < 0.01

    def test_apply_ignore_does_nothing(self, updater, mock_ltm):
        signal = FeedbackSignal(
            session_id="s1",
            memory_id="doc_1",
            signal_type=FeedbackSignalType.IGNORE,
        )
        new_score = updater.apply(signal)
        
        assert new_score is None
        mock_ltm._collection.update.assert_not_called()

    def test_apply_clamps_to_max(self, updater, mock_ltm):
        mock_ltm._collection.get.side_effect = lambda ids, include: {"ids": [["doc_1"]], "metadatas": [{"importance_score": "0.95"}]} if ids[0] == "doc_1" else {"ids": [], "metadatas": []}
        
        # Override settings for the test
        updater._argmt_cfg.max_importance_score = 1.0
        updater._argmt_cfg.alpha = 0.1
        
        signal = FeedbackSignal(
            session_id="s1",
            memory_id="doc_1",
            signal_type=FeedbackSignalType.CONFIRM,
            confidence=1.0,
        )
        new_score = updater.apply(signal)
        
        # 0.95 + 0.10 = 1.05 -> clamped to 1.0
        assert new_score == 1.0

    def test_apply_clamps_to_min(self, updater, mock_ltm):
        mock_ltm._collection.get.side_effect = lambda ids, include: {"ids": [["doc_1"]], "metadatas": [{"importance_score": "0.08"}]} if ids[0] == "doc_1" else {"ids": [], "metadatas": []}
        
        # Override settings for the test
        updater._argmt_cfg.min_importance_score = 0.05
        updater._argmt_cfg.alpha = 0.1
        
        signal = FeedbackSignal(
            session_id="s1",
            memory_id="doc_1",
            signal_type=FeedbackSignalType.CORRECT,
            confidence=1.0,
        )
        new_score = updater.apply(signal)
        
        # 0.08 - (0.1 * 0.5 * 1.0) = 0.03 -> clamped to 0.05
        assert new_score == 0.05

    def test_apply_batch(self, updater, mock_ltm):
        signals = [
            FeedbackSignal(session_id="s1", memory_id="doc_1", signal_type=FeedbackSignalType.CONFIRM),
            FeedbackSignal(session_id="s1", memory_id="missing", signal_type=FeedbackSignalType.CONFIRM),
        ]
        
        results = updater.apply_batch(signals)
        assert len(results) == 1
        assert "doc_1" in results
        assert "missing" not in results

"""
Tests for the Memory Consolidation Engine.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch

import pytest

from memory_system.config.models import ChatMessage, MemoryDocument, MemoryType, MessageRole
from memory_system.consolidation.engine import ConsolidationEngine


# ---------------------------------------------------------------------------
# Setup / Mocks
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_stm():
    stm = MagicMock()
    stm.get_all_messages.return_value = []
    stm.session_turn_count.return_value = 0
    return stm


@pytest.fixture
def mock_ltm():
    ltm = MagicMock()
    ltm.count.return_value = 10
    
    # Mock ChromaDB internal collection for raw metadata access
    collection = MagicMock()
    collection.get.return_value = {"ids": [], "metadatas": [], "embeddings": []}
    ltm._collection = collection
    return ltm


@pytest.fixture
def mock_embed_fn():
    # Dummy embed function that just returns a fixed vector based on input text length
    return lambda texts: [[float(len(t)), 0.0, 0.0] for t in texts]


@pytest.fixture
def engine(mock_stm, mock_ltm, mock_embed_fn):
    return ConsolidationEngine(
        stm=mock_stm,
        ltm=mock_ltm,
        embed_fn=mock_embed_fn,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestConsolidationEngine:

    def test_maybe_consolidate_skips_if_interval_not_reached(self, engine):
        # Default interval is 10
        engine._cfg.consolidation_turn_interval = 10
        
        result = engine.maybe_consolidate("session_1", current_turn_count=5)
        assert result is None
        
        # Turn count crosses threshold
        result = engine.maybe_consolidate("session_1", current_turn_count=10)
        assert result is not None
        assert result.total_ltm_before == 10

    @patch("memory_system.consolidation.engine.ConsolidationEngine._promote_stm", return_value=2)
    @patch("memory_system.consolidation.engine.ConsolidationEngine._expire_ltm", return_value=1)
    @patch("memory_system.consolidation.engine.ConsolidationEngine._dedup_ltm", return_value=0)
    def test_run_executes_all_stages(self, mock_dedup, mock_expire, mock_promote, engine):
        result = engine.run("session_2")
        
        mock_promote.assert_called_once_with("session_2")
        mock_expire.assert_called_once()
        mock_dedup.assert_called_once()
        
        assert result.promoted_count == 2
        assert result.expired_count == 1
        assert result.merged_count == 0

    def test_boost_retrieved_updates_importance(self, engine, mock_ltm):
        # Setup LTM mock to return a document
        mock_ltm._collection.get.return_value = {
            "ids": [["doc_1"]],
            "metadatas": [{"importance_score": "0.5", "access_frequency": "2"}]
        }
        
        engine.boost_retrieved(["doc_1"])
        
        # Verify update was called with boosted values
        update_call = mock_ltm._collection.update.call_args
        assert update_call is not None
        
        args, kwargs = update_call
        assert kwargs["ids"] == ["doc_1"]
        
        meta = kwargs["metadatas"][0]
        assert float(meta["importance_score"]) > 0.5
        assert meta["access_frequency"] == "3"
        assert "last_accessed" in meta

    def test_promote_stm_promotes_high_frequency(self, engine, mock_stm, mock_ltm):
        # Setup STM mock
        msg1 = ChatMessage(role=MessageRole.USER, content="Hello", metadata={"access_frequency": "5", "importance_score": "0.5"})
        msg2 = ChatMessage(role=MessageRole.USER, content="Ignore me", metadata={"access_frequency": "1", "importance_score": "0.5"})
        mock_stm.get_all_messages.return_value = [msg1, msg2]
        
        engine._cfg.promotion_access_threshold = 3
        
        promoted = engine._promote_stm("session_3")
        assert promoted == 1
        mock_ltm.store.assert_called_once()
        
        # Verify stored doc is CONVERSATION
        doc = mock_ltm.store.call_args[0][0]
        assert doc.memory_type == MemoryType.CONVERSATION
        assert doc.importance_score >= 0.6  # Promoted docs get at least 0.6

    def test_expire_ltm_removes_stale_low_importance(self, engine, mock_ltm):
        # Setup LTM mock
        stale_date = (datetime.now(tz=timezone.utc) - timedelta(days=60)).isoformat()
        recent_date = (datetime.now(tz=timezone.utc) - timedelta(days=5)).isoformat()
        
        mock_ltm._collection.get.return_value = {
            "ids": ["doc_1", "doc_2", "doc_3"],
            "metadatas": [
                {"importance_score": "0.05", "last_accessed": stale_date},   # Should expire
                {"importance_score": "0.05", "last_accessed": recent_date},  # Recent, keep
                {"importance_score": "0.80", "last_accessed": stale_date},   # High importance, keep
            ]
        }
        
        engine._cfg.expiry_days_threshold = 30
        engine._cfg.expiry_importance_threshold = 0.1
        
        expired = engine._expire_ltm()
        assert expired == 1
        mock_ltm.delete.assert_called_once_with("doc_1")

    def test_dedup_ltm_merges_near_duplicates(self, engine, mock_ltm):
        # Setup LTM mock with identical embeddings for doc1 and doc2
        mock_ltm._collection.get.return_value = {
            "ids": ["doc_1", "doc_2", "doc_3"],
            "embeddings": [
                [1.0, 0.0, 0.0],  # doc_1
                [1.0, 0.0, 0.0],  # doc_2 (duplicate)
                [0.0, 1.0, 0.0],  # doc_3 (different)
            ],
            "metadatas": [
                {"importance_score": "0.8"},  # keep
                {"importance_score": "0.4"},  # delete
                {"importance_score": "0.5"},  # keep
            ]
        }
        
        engine._cfg.dedup_similarity_threshold = 0.9
        
        merged = engine._dedup_ltm()
        assert merged == 1
        mock_ltm.delete.assert_called_once_with("doc_2")

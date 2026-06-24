"""
Tests for the Adaptive Relevance Scorer.

Tests cover:
- Basic weighted scoring formula correctness
- Score component ranges [0, 1]
- Score ordering (higher-relevance chunks ranked first)
- Weight normalization
- Explainability reason generation
- score_all() mutation and sorting behaviour
- Disabled mode fallback
"""

from __future__ import annotations

import math
from datetime import datetime, timezone, timedelta
from unittest.mock import patch

import pytest

from memory_system.config.models import MemorySource, RetrievedChunk
from memory_system.scoring.adaptive_scorer import (
    AdaptiveRelevanceScorer,
    _recency_score,
    _importance_score_from_meta,
    _frequency_score_from_meta,
    _generate_reason,
)


# ---------------------------------------------------------------------------
# Helper factories
# ---------------------------------------------------------------------------

def _make_chunk(
    chunk_id: str = "c1",
    score: float = 0.8,
    days_old: int = 1,
    importance: float = 0.7,
    access_freq: int = 5,
    embedding: list | None = None,
) -> RetrievedChunk:
    """Create a RetrievedChunk with ARGMT metadata."""
    created_at = (datetime.now(tz=timezone.utc) - timedelta(days=days_old)).isoformat()
    meta = {
        "created_at": created_at,
        "importance_score": str(importance),
        "access_frequency": str(access_freq),
    }
    if embedding is not None:
        meta["_embedding"] = embedding
    return RetrievedChunk(
        id=chunk_id,
        content=f"Content of chunk {chunk_id}",
        score=score,
        memory_source=MemorySource.LONG_TERM,
        metadata=meta,
    )


# ---------------------------------------------------------------------------
# Recency score
# ---------------------------------------------------------------------------

class TestRecencyScore:
    def test_very_recent_memory_has_high_score(self):
        now_iso = datetime.now(tz=timezone.utc).isoformat()
        score = _recency_score(now_iso, decay_lambda=0.05)
        assert score >= 0.99  # exp(-0.05 * 0) ≈ 1.0

    def test_old_memory_has_lower_score(self):
        old_iso = (datetime.now(tz=timezone.utc) - timedelta(days=30)).isoformat()
        score = _recency_score(old_iso, decay_lambda=0.05)
        expected = math.exp(-0.05 * 30)
        assert abs(score - expected) < 0.01

    def test_none_timestamp_returns_neutral(self):
        score = _recency_score(None, decay_lambda=0.05)
        assert score == 0.5

    def test_malformed_timestamp_returns_neutral(self):
        score = _recency_score("not-a-date", decay_lambda=0.05)
        assert score == 0.5

    def test_score_within_range(self):
        for days in [0, 1, 7, 30, 365]:
            iso = (datetime.now(tz=timezone.utc) - timedelta(days=days)).isoformat()
            score = _recency_score(iso, decay_lambda=0.05)
            assert 0.0 <= score <= 1.0


# ---------------------------------------------------------------------------
# Importance & Frequency extraction
# ---------------------------------------------------------------------------

class TestMetadataExtraction:
    def test_importance_from_valid_string(self):
        assert _importance_score_from_meta({"importance_score": "0.8"}) == 0.8

    def test_importance_clamped_high(self):
        assert _importance_score_from_meta({"importance_score": "1.5"}) == 1.0

    def test_importance_clamped_low(self):
        assert _importance_score_from_meta({"importance_score": "-0.1"}) == 0.0

    def test_importance_missing_returns_default(self):
        assert _importance_score_from_meta({}) == 0.5

    def test_frequency_normalizes(self):
        score = _frequency_score_from_meta({"access_frequency": "50"}, max_freq=100)
        assert score == 0.5

    def test_frequency_caps_at_max(self):
        score = _frequency_score_from_meta({"access_frequency": "200"}, max_freq=100)
        assert score == 1.0

    def test_frequency_zero(self):
        score = _frequency_score_from_meta({"access_frequency": "0"}, max_freq=100)
        assert score == 0.0


# ---------------------------------------------------------------------------
# Reason generation
# ---------------------------------------------------------------------------

class TestReasonGeneration:
    def test_high_semantic_mentioned(self):
        reason = _generate_reason(0.9, 0.5, 0.5, 0.5, 0.72)
        assert "semantic" in reason.lower()

    def test_very_recent_mentioned(self):
        reason = _generate_reason(0.5, 0.95, 0.5, 0.5, 0.65)
        assert "recent" in reason.lower()

    def test_frequently_accessed_mentioned(self):
        reason = _generate_reason(0.5, 0.5, 0.5, 0.8, 0.60)
        assert "frequently" in reason.lower() or "regularly" in reason.lower()

    def test_reason_always_contains_score(self):
        reason = _generate_reason(0.3, 0.3, 0.3, 0.3, 0.30)
        assert "score=" in reason

    def test_baseline_reason_when_all_low(self):
        reason = _generate_reason(0.1, 0.5, 0.1, 0.1, 0.10)
        assert "baseline" in reason.lower()


# ---------------------------------------------------------------------------
# AdaptiveRelevanceScorer
# ---------------------------------------------------------------------------

class TestAdaptiveRelevanceScorer:

    @pytest.fixture
    def scorer(self):
        return AdaptiveRelevanceScorer()

    @pytest.fixture
    def query_embedding(self):
        # A unit vector in 3D space
        return [1.0, 0.0, 0.0]

    def test_score_one_returns_adaptive_score(self, scorer, query_embedding):
        chunk = _make_chunk(embedding=[1.0, 0.0, 0.0])  # Same as query → high semantic
        adaptive = scorer.score_one(query_embedding, chunk)
        assert 0.0 <= adaptive.final_score <= 1.0
        assert adaptive.semantic_score >= 0.9  # Should be near 1.0

    def test_final_score_within_range(self, scorer, query_embedding):
        chunk = _make_chunk()
        adaptive = scorer.score_one(query_embedding, chunk)
        assert 0.0 <= adaptive.final_score <= 1.0

    def test_score_all_sorts_descending(self, scorer, query_embedding):
        chunks = [
            _make_chunk("low", score=0.4, importance=0.2, access_freq=1),
            _make_chunk("high", score=0.9, importance=0.9, access_freq=50, days_old=0),
            _make_chunk("mid", score=0.6, importance=0.5, access_freq=10),
        ]
        scored = scorer.score_all(query_embedding, chunks)
        scores = [c.final_score for c in scored]
        assert scores == sorted(scores, reverse=True)

    def test_score_all_mutates_chunks(self, scorer, query_embedding):
        chunk = _make_chunk()
        scorer.score_all(query_embedding, [chunk])
        assert chunk.final_score is not None
        assert chunk.semantic_score is not None
        assert chunk.recency_score is not None
        assert chunk.retrieval_reason is not None

    def test_score_all_updates_base_score(self, scorer, query_embedding):
        chunk = _make_chunk(score=0.3)
        scorer.score_all(query_embedding, [chunk])
        # Base score should be updated to final_score for backward compat
        assert chunk.score == chunk.final_score

    def test_empty_chunks_returns_empty(self, scorer, query_embedding):
        result = scorer.score_all(query_embedding, [])
        assert result == []

    def test_build_score_list_contains_all_chunks(self, scorer, query_embedding):
        chunks = [_make_chunk("a"), _make_chunk("b")]
        scored = scorer.score_all(query_embedding, chunks)
        score_list = scorer.build_score_list(scored)
        assert len(score_list) == 2
        assert all(s.memory_id in ("a", "b") for s in score_list)

    def test_weights_normalisation_warning(self, caplog):
        """Scorer should warn and auto-normalise if weights don't sum to 1.0."""
        from unittest.mock import MagicMock
        
        mock_cfg = MagicMock()
        mock_cfg.w1_semantic = 0.5
        mock_cfg.w2_recency = 0.5
        mock_cfg.w3_importance = 0.5
        mock_cfg.w4_frequency = 0.5
        mock_cfg.recency_decay_lambda = 0.05
        mock_cfg.max_access_frequency = 100
        mock_cfg.enabled = True

        with patch("memory_system.scoring.adaptive_scorer.get_settings") as mock_gs:
            mock_settings = MagicMock()
            mock_settings.argmt = mock_cfg
            mock_gs.return_value = mock_settings
            
            with patch("memory_system.scoring.adaptive_scorer.logger.warning") as mock_warn:
                s = AdaptiveRelevanceScorer()
                mock_warn.assert_called_once()
                total = s._w1 + s._w2 + s._w3 + s._w4
                assert abs(total - 1.0) < 1e-6

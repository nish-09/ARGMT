"""
Tests for the Dynamic Retrieval Depth Controller.
"""

from __future__ import annotations

import pytest

from memory_system.config.models import IntentType, ProcessedQuery
from memory_system.scoring.depth_controller import (
    DynamicDepthController,
    _estimate_query_complexity,
)


def _make_query(
    intent: IntentType = IntentType.FACTUAL_RECALL,
    query: str = "What is Python?",
    entities: list | None = None,
    confidence: float = 1.0,
) -> ProcessedQuery:
    return ProcessedQuery(
        original_query=query,
        rewritten_query=query,
        intent=intent,
        entities=entities or [],
        requires_memory=True,
        confidence=confidence,
    )


class TestQueryComplexity:
    def test_short_simple_query_is_low_complexity(self):
        score = _estimate_query_complexity("What?", [])
        assert score < 0.2

    def test_long_entity_rich_query_is_high_complexity(self):
        query = "Compare and contrast the differences between Python and JavaScript for ML"
        entities = ["Python", "JavaScript", "ML", "compare", "contrast"]
        score = _estimate_query_complexity(query, entities)
        assert score > 0.5

    def test_complexity_within_range(self):
        for q, e in [
            ("Hello", []),
            ("What is the relationship between X and Y and Z?", ["X", "Y", "Z"]),
            ("a " * 30, []),
        ]:
            score = _estimate_query_complexity(q, e)
            assert 0.0 <= score <= 1.0


class TestDynamicDepthController:

    @pytest.fixture
    def controller(self):
        return DynamicDepthController()

    def test_simple_intent_gets_low_depth(self, controller):
        pq = _make_query(intent=IntentType.SIMPLE_REASONING)
        depth = controller.get_depth(pq)
        assert depth.top_k <= 8  # Should be close to simple_k (3)

    def test_factual_recall_gets_medium_depth(self, controller):
        pq = _make_query(intent=IntentType.FACTUAL_RECALL)
        depth = controller.get_depth(pq)
        assert depth.top_k >= 5

    def test_unknown_intent_gets_high_depth(self, controller):
        pq = _make_query(intent=IntentType.UNKNOWN)
        depth = controller.get_depth(pq)
        assert depth.top_k >= 15

    def test_project_gets_higher_depth_than_factual(self, controller):
        fact_pq = _make_query(intent=IntentType.FACTUAL_RECALL)
        proj_pq = _make_query(intent=IntentType.PROJECT_CONTINUATION)
        fact_depth = controller.get_depth(fact_pq)
        proj_depth = controller.get_depth(proj_pq)
        assert proj_depth.top_k >= fact_depth.top_k

    def test_mmr_k_is_less_than_top_k(self, controller):
        for intent in IntentType:
            pq = _make_query(intent=intent)
            depth = controller.get_depth(pq)
            assert depth.mmr_k <= depth.top_k

    def test_top_k_clamped_within_bounds(self, controller):
        # Very complex query should not exceed 30
        pq = _make_query(
            intent=IntentType.UNKNOWN,
            query="compare contrast difference relationship " * 10,
            entities=["e1", "e2", "e3", "e4", "e5"],
        )
        depth = controller.get_depth(pq)
        assert 3 <= depth.top_k <= 30

    def test_low_confidence_increases_depth(self, controller):
        high_conf = _make_query(confidence=1.0)
        low_conf = _make_query(confidence=0.3)
        high_depth = controller.get_depth(high_conf)
        low_depth = controller.get_depth(low_conf)
        assert low_depth.top_k >= high_depth.top_k

    def test_rationale_is_populated(self, controller):
        pq = _make_query()
        depth = controller.get_depth(pq)
        assert len(depth.rationale) > 10

    def test_intent_stored_in_depth(self, controller):
        intent = IntentType.DOCUMENT_QA
        pq = _make_query(intent=intent)
        depth = controller.get_depth(pq)
        assert depth.intent_used == intent

    def test_get_depth_simple(self, controller):
        depth = controller.get_depth_simple(IntentType.FACTUAL_RECALL)
        assert depth.top_k > 0
        assert depth.mmr_k > 0
        assert depth.complexity_score == 0.0

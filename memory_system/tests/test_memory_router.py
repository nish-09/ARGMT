"""
Unit tests for the Memory Router.
"""
from __future__ import annotations

import pytest

from memory_system.config.models import IntentType, MemorySource, ProcessedQuery
from memory_system.memory_router.router import MemoryRouter


def make_query(
    intent: IntentType,
    requires_memory: bool = True,
    coreferences=None,
    entities=None,
) -> ProcessedQuery:
    return ProcessedQuery(
        original_query="test query",
        rewritten_query="test query rewritten",
        intent=intent,
        entities=entities or [],
        requires_memory=requires_memory,
        conversation_references=coreferences or [],
    )


class TestMemoryRouter:
    def setup_method(self):
        self.router = MemoryRouter()

    def test_factual_routes_to_ltm(self):
        decision = self.router.route(make_query(IntentType.FACTUAL_RECALL))
        assert decision.use_long_term is True
        assert decision.use_short_term is False
        assert MemorySource.LONG_TERM in decision.sources

    def test_conversation_routes_to_stm(self):
        decision = self.router.route(make_query(IntentType.CONVERSATION_CONTINUATION))
        assert decision.use_short_term is True
        assert MemorySource.SHORT_TERM in decision.sources

    def test_project_routes_to_both(self):
        decision = self.router.route(make_query(IntentType.PROJECT_CONTINUATION))
        assert decision.use_short_term is True
        assert decision.use_long_term is True

    def test_document_qa_routes_to_external(self):
        decision = self.router.route(make_query(IntentType.DOCUMENT_QA))
        assert decision.use_external_docs is True
        assert decision.use_long_term is True

    def test_simple_reasoning_skips_retrieval(self):
        decision = self.router.route(
            make_query(IntentType.SIMPLE_REASONING, requires_memory=False)
        )
        assert decision.skip_retrieval is True

    def test_coreference_forces_stm(self):
        decision = self.router.route(
            make_query(IntentType.FACTUAL_RECALL, coreferences=["he", "it"])
        )
        # Even factual_recall should include STM when coreferences exist
        assert decision.use_short_term is True

    def test_no_memory_required_skips(self):
        decision = self.router.route(
            make_query(IntentType.FACTUAL_RECALL, requires_memory=False)
        )
        assert decision.skip_retrieval is True


class TestAdaptiveLogisticRouter:
    def test_save_load_and_threshold_routing(self, tmp_path):
        import numpy as np
        from memory_system.memory_router.learned_router import (
            AdaptiveLogisticRouter,
            STRUCTURAL_FEATURE_NAMES,
        )

        dim = len(STRUCTURAL_FEATURE_NAMES)
        weights = np.zeros(dim, dtype=np.float32)
        weights[3] = 3.0  # has_wh_word
        router_model = AdaptiveLogisticRouter(
            weights=weights,
            bias=-1.0,
            scaler_mean=np.zeros(dim, dtype=np.float32),
            scaler_scale=np.ones(dim, dtype=np.float32),
            threshold=0.5,
            use_embeddings=False,
            metadata={"label_model": "test"},
        )
        cfg_path = tmp_path / "router.json"
        router_model.save(cfg_path)

        router = MemoryRouter(mode="adaptive", config_path=cfg_path)
        wh_q = ProcessedQuery(
            original_query="Who founded Apple?",
            rewritten_query="Who founded Apple?",
            intent=IntentType.FACTUAL_RECALL,
            entities=["Apple"],
            requires_memory=True,
        )
        no_wh_q = ProcessedQuery(
            original_query="ok thanks",
            rewritten_query="ok thanks",
            intent=IntentType.SIMPLE_REASONING,
            entities=[],
            requires_memory=False,
        )
        d_ret = router.route(wh_q)
        d_skip = router.route(no_wh_q)
        assert d_ret.skip_retrieval is False
        assert d_ret.p_retrieve > 0.5
        assert d_skip.skip_retrieval is True
        assert d_skip.p_retrieve <= 0.5

    def test_always_and_never_modes(self):
        q = make_query(IntentType.FACTUAL_RECALL)
        assert MemoryRouter(mode="always").route(q).skip_retrieval is False
        assert MemoryRouter(mode="never").route(q).skip_retrieval is True

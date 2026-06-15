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

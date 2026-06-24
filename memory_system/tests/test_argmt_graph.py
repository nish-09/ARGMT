"""
Tests for the ARGMT LangGraph pipeline.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

try:
    from langgraph.graph import StateGraph
    _LANGGRAPH_AVAILABLE = True
except ImportError:
    _LANGGRAPH_AVAILABLE = False

from memory_system.config.models import ChatResponse, ProcessedQuery, IntentType, RetrievalResult, LLMResponse
from memory_system.graph.argmt_graph import ARGMTPipeline, build_argmt_graph, _Components


@pytest.fixture
def mock_components():
    c = MagicMock()
    
    # Mock processor
    c.processor = MagicMock()
    c.processor.process.return_value = ProcessedQuery(
        original_query="test",
        rewritten_query="test",
        intent=IntentType.FACTUAL_RECALL,
        requires_memory=True,
    )
    
    # Mock router
    c.router = MagicMock()
    c.router.route.return_value = MagicMock(skip_retrieval=False, use_long_term=True)
    
    # Mock depth controller
    c.depth_controller = MagicMock()
    c.depth_controller.get_depth.return_value = MagicMock(top_k=5, mmr_k=3, rationale="test")
    
    # Mock retriever
    c.retriever = MagicMock()
    from memory_system.config.models import RetrievedChunk, MemorySource
    dummy_chunk = RetrievedChunk(id="test_id", content="test", score=0.9, memory_source=MemorySource.SHORT_TERM)
    c.retriever.retrieve.return_value = RetrievalResult(query="test", chunks=[dummy_chunk], total_candidates=1, sources_used=[MemorySource.SHORT_TERM])
    
    # Mock scorer
    c.scorer = MagicMock()
    c.scorer.score_all.return_value = []
    c.scorer.build_score_list.return_value = []
    
    # Mock reranker
    c.reranker = MagicMock()
    c.reranker.rerank.return_value = []
    
    # Mock embed
    c.embed = MagicMock()
    c.embed.embed_query.return_value = [0.0] * 384
    
    # Mock stm
    c.stm = MagicMock()
    c.stm.get_history.return_value = []
    c.stm.session_turn_count.return_value = 1
    
    # Mock context builder
    c.context_builder = MagicMock()
    c.context_builder.build.return_value = "context"
    
    # Mock llm
    c.llm = MagicMock()
    c.llm.generate_from_context.return_value = LLMResponse(answer="Graph Answer", model_used="test")
    
    # Mock feedback
    c.feedback_analyzer = MagicMock()
    c.feedback_analyzer.analyze.return_value = []
    
    # Mock consolidation
    c.consolidation = MagicMock()
    c.consolidation.maybe_consolidate.return_value = None
    
    return c


@pytest.mark.skipif(not _LANGGRAPH_AVAILABLE, reason="langgraph not installed")
class TestARGMTPipelineGraph:

    def test_build_argmt_graph(self, mock_components):
        graph, c = build_argmt_graph(mock_components)
        assert graph is not None
        assert c is mock_components

    def test_graph_invocation_flow(self, mock_components):
        graph, _ = build_argmt_graph(mock_components)
        
        state = graph.invoke({
            "session_id": "session_1",
            "user_query": "Hello",
            "timing": {},
            "errors": [],
        })
        
        assert state["final_answer"] == "Graph Answer"
        assert "processed_query" in state
        assert "routing_decision" in state
        assert "retrieval_result" in state
        
        # Verify node execution
        mock_components.processor.process.assert_called_once()
        mock_components.retriever.retrieve.assert_called_once()
        mock_components.scorer.score_all.assert_called_once()
        mock_components.llm.generate_from_context.assert_called_once()
        mock_components.feedback_analyzer.analyze.assert_called_once()

    def test_graph_skip_retrieval_flow(self, mock_components):
        # Configure router to skip retrieval
        mock_components.router.route.return_value = MagicMock(skip_retrieval=True)
        
        graph, _ = build_argmt_graph(mock_components)
        
        state = graph.invoke({
            "session_id": "session_1",
            "user_query": "1+1",
            "timing": {},
            "errors": [],
        })
        
        # Retriever shouldn't be called
        mock_components.retriever.retrieve.assert_not_called()
        mock_components.scorer.score_all.assert_not_called()
        
        # But answer should still be generated
        assert state["final_answer"] == "Graph Answer"


class TestARGMTPipelineImperative:
    """Tests the imperative fallback when langgraph is not used."""
    
    def test_imperative_fallback(self, mock_components):
        # Force imperative mode
        with patch("memory_system.graph.argmt_graph._LANGGRAPH_AVAILABLE", False):
            pipeline = ARGMTPipeline(components=mock_components)
            assert not pipeline._use_graph
            
            response = pipeline.chat("session_1", "Hello imperative")
            
            assert isinstance(response, ChatResponse)
            assert response.answer == "Graph Answer"
            assert response.consolidation_triggered is False
            
            mock_components.processor.process.assert_called_once()
            mock_components.retriever.retrieve.assert_called_once()
            mock_components.llm.generate_from_context.assert_called_once()

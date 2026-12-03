"""Tests for per-stage latency profiler, embedding reuse, and no double-scoring."""

from unittest.mock import MagicMock

from memory_system.config.models import (
    LLMResponse,
    MemorySource,
    RetrievalResult,
    RetrievedChunk,
    StageLatencyBreakdown,
)
from memory_system.context.builder import ContextBuilder
from memory_system.graph.argmt_graph import _Components, build_argmt_graph


def test_context_builder_reuses_cached_embeddings():
    embed_fn = MagicMock(side_effect=AssertionError("Should not re-embed when _embedding is present"))
    builder = ContextBuilder(embed_fn=embed_fn)
    chunks = [
        RetrievedChunk(
            id="c1",
            content="Chunk one text",
            score=0.9,
            memory_source=MemorySource.LONG_TERM,
            metadata={"_embedding": [1.0, 0.0, 0.0]},
        ),
        RetrievedChunk(
            id="c2",
            content="Chunk two text",
            score=0.8,
            memory_source=MemorySource.LONG_TERM,
            metadata={"_embedding": [0.0, 1.0, 0.0]},
        ),
    ]
    rr = RetrievalResult(query="q", chunks=chunks, sources_used=[MemorySource.LONG_TERM])
    built = builder.build(rr, chat_history=[], system_prompt="sys")
    assert built.deduped_count == 0
    assert "Chunk one text" in built.context_text
    assert "Chunk two text" in built.context_text
    embed_fn.assert_not_called()


def test_graph_avoids_double_scoring_and_populates_timings():
    c = _Components.__new__(_Components)
    from memory_system.memory_router.router import MemoryRouter
    from memory_system.query_processor.processor import QueryProcessor
    from memory_system.scoring.adaptive_scorer import AdaptiveRelevanceScorer
    from memory_system.scoring.depth_controller import DynamicDepthController
    from memory_system.retrieval.reranker import MMRReranker
    from memory_system.retrieval.retriever import Retriever
    from memory_system.memory.short_term import ShortTermMemory
    from memory_system.feedback.analyzer import FeedbackAnalyzer, MemoryUpdater

    c.embed = MagicMock()
    c.embed.embed_query.return_value = [1.0, 0.0, 0.0]
    c.embed.side_effect = lambda texts: [[1.0, 0.0, 0.0] for _ in texts]
    c.stm = ShortTermMemory()
    c.ltm = MagicMock()
    c.ltm.search.return_value = [
        RetrievedChunk(
            id="d1",
            content="Paris is the capital of France.",
            score=0.85,
            memory_source=MemorySource.LONG_TERM,
            metadata={"_embedding": [1.0, 0.0, 0.0], "importance_score": "0.5", "access_frequency": "0"},
        )
    ]
    c.reranker = MMRReranker(embed_fn=c.embed)
    c.retriever = Retriever(c.stm, c.ltm, c.reranker)
    c.router = MemoryRouter()
    c.processor = QueryProcessor()
    c.context_builder = ContextBuilder(embed_fn=c.embed)
    c.llm = MagicMock()
    c.llm.generate_from_context.return_value = LLMResponse(answer="Paris", model_used="mock")
    c.scorer = AdaptiveRelevanceScorer()
    c.depth_controller = DynamicDepthController()
    c.consolidation = MagicMock()
    c.consolidation.maybe_consolidate.return_value = None
    c.feedback_analyzer = FeedbackAnalyzer()
    c.memory_updater = MemoryUpdater(ltm=c.ltm)

    # Spy on scorer.score_all to ensure it runs exactly once
    orig_score_all = c.scorer.score_all
    call_count = {"n": 0}

    def counted_score_all(q_emb, chs):
        call_count["n"] += 1
        return orig_score_all(q_emb, chs)

    c.scorer.score_all = counted_score_all

    from memory_system.graph.argmt_graph import ARGMTPipeline
    pipe = ARGMTPipeline(components=c)
    resp = pipe.chat("s1", "What is the capital of France?")

    assert call_count["n"] == 1
    assert isinstance(resp.stage_latencies, StageLatencyBreakdown)
    assert resp.stage_latencies.total_ms >= 0.0
    assert resp.stage_latencies.query_understanding_ms >= 0.0
    # _embedding must be stripped before returning response
    for ch in resp.retrieval_result.chunks:
        assert "_embedding" not in ch.metadata

"""
ARGMT LangGraph Pipeline — Full StateGraph Definition.

This module defines the ARGMT pipeline as a LangGraph ``StateGraph``, where
each processing stage is a pure-function node that reads from and writes to
the shared ``ARGMTState``.

The ``ARGMTPipeline`` class wraps the compiled graph and provides the same
public API as ``MemoryPipeline`` (``chat()``, ``llm_stream()``), making it a
drop-in replacement.

Graph Topology
--------------
    [START]
        │
        ▼
    query_processor
        │
        ▼
    memory_router
        │
        ├─── skip_retrieval? ──► context_builder (no memory)
        │
        ▼
    retriever (raw LTM/STM fetch)
        │
        ▼
    adaptive_scorer + depth_controller
        │
        ▼
    mmr_reranker
        │
        ▼
    context_builder
        │
        ▼
    llm_generator
        │
        ▼
    store_exchange (STM write)
        │
        ▼
    feedback_analyzer
        │
        ▼
    consolidation_engine
        │
        ▼
    [END]

Usage::

    from memory_system.graph import build_argmt_graph, ARGMTPipeline

    # Low-level: raw LangGraph invocation
    graph = build_argmt_graph()
    state = graph.invoke({"session_id": "abc", "user_query": "What is ARGMT?"})
    print(state["final_answer"])

    # High-level: drop-in for MemoryPipeline
    pipeline = ARGMTPipeline.build()
    response = pipeline.chat(session_id="abc", message="What is ARGMT?")
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from memory_system.config.models import (
    ChatResponse,
    LLMResponse,
    MemoryDocument,
    MemorySource,
    MemoryType,
    MessageRole,
    ProcessedQuery,
    RetrievalResult,
    RetrievedChunk,
    StageLatencyBreakdown,
)
from memory_system.config.observability import get_logger, sync_perf_counter
from memory_system.config.settings import get_settings
from memory_system.consolidation.engine import ConsolidationEngine
from memory_system.context.builder import ContextBuilder
from memory_system.feedback.analyzer import FeedbackAnalyzer, MemoryUpdater
from memory_system.graph.state import ARGMTState
from memory_system.llm.local_llm import BaseLLM, LLMFactory
from memory_system.memory.long_term import LongTermMemory
from memory_system.memory.short_term import ShortTermMemory
from memory_system.memory_router.router import MemoryRouter
from memory_system.query_processor.processor import QueryProcessor
from memory_system.retrieval.embeddings import EmbeddingModel, get_embedding_model
from memory_system.retrieval.reranker import MMRReranker
from memory_system.retrieval.retriever import Retriever
from memory_system.scoring.adaptive_scorer import AdaptiveRelevanceScorer
from memory_system.scoring.depth_controller import DynamicDepthController

logger = get_logger(__name__)

try:
    from langgraph.graph import StateGraph, END, START
    _LANGGRAPH_AVAILABLE = True
except ImportError:
    _LANGGRAPH_AVAILABLE = False
    logger.warning(
        "[Graph] langgraph not installed. ARGMTPipeline will use imperative fallback. "
        "Install with: pip install langgraph"
    )


# ---------------------------------------------------------------------------
# Component Registry (injected once at build time)
# ---------------------------------------------------------------------------

class _Components:
    """Holds all ARGMT component instances for injection into graph nodes."""

    def __init__(self) -> None:
        self._settings = get_settings()
        self.embed = get_embedding_model()
        self.stm = ShortTermMemory()
        self.ltm = LongTermMemory(embedding_fn=self.embed)
        self.reranker = MMRReranker(embed_fn=self.embed)
        self.retriever = Retriever(self.stm, self.ltm, self.reranker)
        router_cfg = self._settings.router
        self.router = MemoryRouter(
            mode=router_cfg.mode,
            config_path=router_cfg.config_path,
            threshold=router_cfg.threshold,
            embed_fn=self.embed.embed_query,
        )
        self.processor = QueryProcessor()
        self.context_builder = ContextBuilder(embed_fn=self.embed)
        self.llm = LLMFactory.create()
        self.scorer = AdaptiveRelevanceScorer()
        self.depth_controller = DynamicDepthController()
        self.consolidation = ConsolidationEngine(
            stm=self.stm,
            ltm=self.ltm,
            embed_fn=self.embed,
        )
        self.feedback_analyzer = FeedbackAnalyzer()
        self.memory_updater = MemoryUpdater(ltm=self.ltm)

    @classmethod
    def build(cls) -> "_Components":
        return cls()


# ---------------------------------------------------------------------------
# Node Functions (each: ARGMTState → ARGMTState)
# ---------------------------------------------------------------------------

def _make_nodes(c: _Components):
    """
    Factory that closes over the component registry and returns node functions.

    Each node function has signature: (ARGMTState) → Dict[str, Any]
    (LangGraph merges returned dict into state.)
    """

    def node_query_processor(state: ARGMTState) -> Dict[str, Any]:
        t0 = sync_perf_counter()
        processed = c.processor.process(state["user_query"])
        return {
            "processed_query": processed,
            "timing": {**state.get("timing", {}), "query_processor": _ms(t0)},
        }

    def node_memory_router(state: ARGMTState) -> Dict[str, Any]:
        t0 = sync_perf_counter()
        routing = c.router.route(state["processed_query"])
        return {
            "routing_decision": routing,
            "timing": {**state.get("timing", {}), "memory_router": _ms(t0)},
        }

    def _should_skip_retrieval(state: ARGMTState) -> str:
        """Conditional edge: skip retrieval if routing says so."""
        routing = state.get("routing_decision")
        if routing and getattr(routing, "skip_retrieval", False):
            return "context_builder"
        return "retriever"

    def node_retriever(state: ARGMTState) -> Dict[str, Any]:
        t0 = sync_perf_counter()
        processed: ProcessedQuery = state["processed_query"]
        routing = state["routing_decision"]
        session_id = state["session_id"]

        # 1. Get dynamic depth & compute query embedding once
        depth = c.depth_controller.get_depth(processed)
        query_emb = c.embed.embed_query(processed.rewritten_query)

        # 2. Fetch raw candidates only (scoring & MMR run in dedicated downstream nodes)
        retrieval_result: RetrievalResult = c.retriever.retrieve(
            processed_query=processed,
            routing=routing,
            session_id=session_id,
            apply_scoring=False,
            apply_mmr=False,
            strip_embeddings=False,
            query_emb=query_emb,
        )

        # Override top_k in retrieval result with dynamic depth
        retrieval_result.retrieval_depth = depth

        return {
            "candidate_chunks": retrieval_result.chunks,
            "query_embedding": query_emb,
            "sources_used": [s.value for s in retrieval_result.sources_used],
            "total_candidates": retrieval_result.total_candidates,
            "retrieval_depth": depth,
            "retrieval_result": retrieval_result,
            "timing": {**state.get("timing", {}), "retriever": _ms(t0)},
        }

    def node_adaptive_scorer(state: ARGMTState) -> Dict[str, Any]:
        t0 = sync_perf_counter()
        processed: ProcessedQuery = state["processed_query"]
        candidates: List[RetrievedChunk] = state.get("candidate_chunks", [])

        if not candidates:
            return {
                "scored_chunks": [],
                "adaptive_scores": [],
                "timing": {**state.get("timing", {}), "adaptive_scorer": _ms(t0)},
            }

        query_emb = state.get("query_embedding") or c.embed.embed_query(processed.rewritten_query)

        # Score all candidates once
        scored = c.scorer.score_all(query_emb, candidates)
        adaptive_scores = c.scorer.build_score_list(scored)

        # Boost retrieved LTM chunks in consolidation engine
        ltm_ids = [
            ch.id for ch in scored
            if ch.memory_source == MemorySource.LONG_TERM
        ]
        if ltm_ids:
            c.consolidation.boost_retrieved(ltm_ids)

        return {
            "scored_chunks": scored,
            "adaptive_scores": adaptive_scores,
            "timing": {**state.get("timing", {}), "adaptive_scorer": _ms(t0)},
        }

    def node_mmr_reranker(state: ARGMTState) -> Dict[str, Any]:
        t0 = sync_perf_counter()
        processed: ProcessedQuery = state["processed_query"]
        scored: List[RetrievedChunk] = state.get("scored_chunks", [])
        depth = state.get("retrieval_depth")
        mmr_k = depth.mmr_k if depth else get_settings().retrieval.mmr_k

        if not scored:
            return {
                "reranked_chunks": [],
                "timing": {**state.get("timing", {}), "mmr_reranker": _ms(t0)},
            }

        query_emb = state.get("query_embedding") or c.embed.embed_query(processed.rewritten_query)
        reranked = c.reranker.rerank(
            query=processed.rewritten_query,
            candidates=scored,
            k=mmr_k,
            query_emb=query_emb,
        )

        # Keep _embedding for ContextBuilder._deduplicate; stripped in node_context_builder
        return {
            "reranked_chunks": reranked,
            "timing": {**state.get("timing", {}), "mmr_reranker": _ms(t0)},
        }

    def node_context_builder(state: ARGMTState) -> Dict[str, Any]:
        t0 = sync_perf_counter()
        session_id = state["session_id"]
        reranked = state.get("reranked_chunks", [])
        settings = get_settings()

        # Build a temporary RetrievalResult for context builder
        partial_result = state.get("retrieval_result") or RetrievalResult(
            query=state.get("processed_query", {}).rewritten_query
            if state.get("processed_query") else state["user_query"],
            chunks=reranked,
            sources_used=[MemorySource.NONE],
        )
        partial_result.chunks = reranked

        history = c.stm.get_history(session_id)
        built_context = c.context_builder.build(
            retrieval_result=partial_result,
            chat_history=history,
            system_prompt=settings.llm.system_prompt,
        )

        # Strip internal _embedding metadata after deduplication
        for chunk in reranked:
            if chunk.metadata:
                chunk.metadata.pop("_embedding", None)

        return {
            "chat_history": history,
            "built_context": built_context,
            "timing": {**state.get("timing", {}), "context_builder": _ms(t0)},
        }

    def node_llm_generator(state: ARGMTState) -> Dict[str, Any]:
        t0 = sync_perf_counter()
        context = state["built_context"]
        user_query = state["user_query"]

        llm_response: LLMResponse = c.llm.generate_from_context(
            context=context,
            user_query=user_query,
        )

        return {
            "llm_response": llm_response,
            "final_answer": llm_response.answer,
            "timing": {**state.get("timing", {}), "llm_generator": _ms(t0)},
        }

    def node_store_exchange(state: ARGMTState) -> Dict[str, Any]:
        """Write user message + assistant answer to STM."""
        session_id = state["session_id"]
        user_query = state["user_query"]
        answer = state.get("final_answer", "")

        c.stm.add_message(session_id, MessageRole.USER, user_query)
        c.stm.add_message(session_id, MessageRole.ASSISTANT, answer)
        return {}

    def node_feedback_analyzer(state: ARGMTState) -> Dict[str, Any]:
        t0 = sync_perf_counter()
        session_id = state["session_id"]
        user_query = state["user_query"]
        answer = state.get("final_answer", "")
        reranked = state.get("reranked_chunks", [])

        signals = c.feedback_analyzer.analyze(
            user_query=user_query,
            answer=answer,
            retrieved_chunks=reranked,
            session_id=session_id,
        )

        if signals:
            c.memory_updater.apply_batch(signals)

        return {
            "feedback_signals": signals,
            "timing": {**state.get("timing", {}), "feedback_analyzer": _ms(t0)},
        }

    def node_consolidation_engine(state: ARGMTState) -> Dict[str, Any]:
        t0 = sync_perf_counter()
        session_id = state["session_id"]
        turn_count = c.stm.session_turn_count(session_id)

        result = c.consolidation.maybe_consolidate(
            session_id=session_id,
            current_turn_count=turn_count,
        )

        return {
            "consolidation_result": result,
            "timing": {**state.get("timing", {}), "consolidation": _ms(t0)},
        }

    return {
        "query_processor": node_query_processor,
        "memory_router": node_memory_router,
        "_should_skip_retrieval": _should_skip_retrieval,
        "retriever": node_retriever,
        "adaptive_scorer": node_adaptive_scorer,
        "mmr_reranker": node_mmr_reranker,
        "context_builder": node_context_builder,
        "llm_generator": node_llm_generator,
        "store_exchange": node_store_exchange,
        "feedback_analyzer": node_feedback_analyzer,
        "consolidation_engine": node_consolidation_engine,
    }


def _ms(t0: float) -> float:
    return round((sync_perf_counter() - t0) * 1000, 2)


# ---------------------------------------------------------------------------
# Graph Builder
# ---------------------------------------------------------------------------

def build_argmt_graph(components: Optional[_Components] = None):
    """
    Build and compile the ARGMT LangGraph StateGraph.

    Args:
        components: Optional pre-built component registry. Creates one if None.

    Returns:
        Compiled LangGraph graph (supports .invoke() and .stream()).

    Raises:
        ImportError: If langgraph is not installed.
    """
    if not _LANGGRAPH_AVAILABLE:
        raise ImportError(
            "langgraph is required for ARGMTPipeline. "
            "Install with: pip install langgraph"
        )

    c = components or _Components.build()
    nodes = _make_nodes(c)

    builder = StateGraph(ARGMTState)

    # Add all nodes
    for name, fn in nodes.items():
        if not name.startswith("_"):  # Skip internal helpers
            builder.add_node(name, fn)

    # Define edges (linear pipeline with one conditional branch)
    builder.add_edge(START, "query_processor")
    builder.add_edge("query_processor", "memory_router")

    # Conditional: skip retrieval for simple queries
    builder.add_conditional_edges(
        "memory_router",
        nodes["_should_skip_retrieval"],
        {
            "retriever": "retriever",
            "context_builder": "context_builder",
        },
    )

    builder.add_edge("retriever", "adaptive_scorer")
    builder.add_edge("adaptive_scorer", "mmr_reranker")
    builder.add_edge("mmr_reranker", "context_builder")
    builder.add_edge("context_builder", "llm_generator")
    builder.add_edge("llm_generator", "store_exchange")
    builder.add_edge("store_exchange", "feedback_analyzer")
    builder.add_edge("feedback_analyzer", "consolidation_engine")
    builder.add_edge("consolidation_engine", END)

    compiled = builder.compile()
    logger.info("[Graph] ARGMT LangGraph compiled successfully")
    return compiled, c


# ---------------------------------------------------------------------------
# ARGMTPipeline — High-Level Wrapper (drop-in for MemoryPipeline)
# ---------------------------------------------------------------------------

class ARGMTPipeline:
    """
    High-level ARGMT pipeline with the same public API as ``MemoryPipeline``.

    Backed by the LangGraph ``StateGraph`` when available, falls back to
    the imperative ``MemoryPipeline`` otherwise.

    Usage::

        pipeline = ARGMTPipeline.build()
        response = pipeline.chat(session_id="abc", message="Tell me about ARGMT")
        print(response.answer)
        print(response.retrieval_result.adaptive_scores)
    """

    def __init__(self, components: Optional[_Components] = None) -> None:
        self._c = components or _Components.build()

        if _LANGGRAPH_AVAILABLE:
            self._graph, _ = build_argmt_graph(self._c)
            self._use_graph = True
        else:
            self._use_graph = False
            logger.warning("[ARGMTPipeline] LangGraph unavailable — using imperative mode")

        logger.info(
            f"[ARGMTPipeline] Ready | "
            f"mode={'langgraph' if self._use_graph else 'imperative'}"
        )

    @classmethod
    def build(cls) -> "ARGMTPipeline":
        return cls()

    def chat(self, session_id: str, message: str) -> ChatResponse:
        """
        Process a user message through the full ARGMT pipeline.

        Returns:
            ChatResponse with adaptive_scores and retrieval explainability.
        """
        pipeline_start = time.perf_counter()

        if self._use_graph:
            state = self._graph.invoke({
                "session_id": session_id,
                "user_query": message,
                "timing": {},
                "errors": [],
            })
        else:
            state = self._run_imperative(session_id, message)

        total_ms = round((time.perf_counter() - pipeline_start) * 1000, 2)

        # Build retrieval result with ARGMT annotations
        retrieval_result: RetrievalResult = state.get("retrieval_result") or RetrievalResult(
            query=message,
            chunks=state.get("reranked_chunks", []),
            sources_used=[MemorySource.NONE],
        )
        retrieval_result.chunks = state.get("reranked_chunks", retrieval_result.chunks)
        retrieval_result.adaptive_scores = state.get("adaptive_scores")
        retrieval_result.retrieval_depth = state.get("retrieval_depth")

        llm_response: LLMResponse = state.get("llm_response") or LLMResponse(
            answer=state.get("final_answer", ""),
            model_used="unknown",
        )

        consolidation_triggered = state.get("consolidation_result") is not None

        timing = state.get("timing", {}) or {}
        stage_latencies = StageLatencyBreakdown(
            query_understanding_ms=timing.get("query_processor", 0.0),
            routing_ms=timing.get("memory_router", 0.0),
            retrieval_ms=timing.get("retriever", 0.0),
            scoring_rerank_ms=round(
                timing.get("adaptive_scorer", 0.0) + timing.get("mmr_reranker", 0.0), 2
            ),
            context_build_ms=timing.get("context_builder", 0.0),
            attention_bias_ms=0.0,
            generation_ms=timing.get("llm_generator", 0.0),
            feedback_ms=timing.get("feedback_analyzer", 0.0),
            consolidation_ms=timing.get("consolidation", 0.0),
            total_ms=total_ms,
        )

        logger.info(
            f"[ARGMTPipeline] chat done | session='{session_id}' "
            f"total={total_ms}ms | "
            f"graph={'yes' if self._use_graph else 'no'}"
        )

        return ChatResponse(
            session_id=session_id,
            answer=state.get("final_answer", llm_response.answer),
            processed_query=state["processed_query"],
            retrieval_result=retrieval_result,
            llm_response=llm_response,
            total_latency_ms=total_ms,
            stage_latencies=stage_latencies,
            consolidation_triggered=consolidation_triggered,
        )

    def llm_stream(self, session_id: str, message: str):
        """
        Stream tokens through the pipeline (uses imperative path — streaming
        requires direct LLM access, not graph invocation).
        """
        c = self._c
        processed = c.processor.process(message)
        routing = c.router.route(processed)

        depth = c.depth_controller.get_depth(processed)
        retrieval = c.retriever.retrieve(processed, routing, session_id)
        query_emb = c.embed.embed_query(processed.rewritten_query)
        scored = c.scorer.score_all(query_emb, retrieval.chunks)
        reranked = c.reranker.rerank(
            query=processed.rewritten_query,
            candidates=scored,
            k=depth.mmr_k,
            query_emb=query_emb,
        )

        for chunk in reranked:
            chunk.metadata.pop("_embedding", None)

        history = c.stm.get_history(session_id)
        context = c.context_builder.build(
            retrieval_result=RetrievalResult(
                query=processed.rewritten_query, chunks=reranked, sources_used=[]
            ),
            chat_history=history,
            system_prompt=get_settings().llm.system_prompt,
        )

        accumulated = ""
        for token in c.llm.generate_stream_from_context(context=context, user_query=message):
            accumulated += token
            yield token

        c.stm.add_message(session_id, MessageRole.USER, message)
        c.stm.add_message(session_id, MessageRole.ASSISTANT, accumulated)

    def _run_imperative(self, session_id: str, message: str) -> ARGMTState:
        """Imperative fallback when LangGraph is not installed."""
        c = self._c
        state: ARGMTState = {
            "session_id": session_id,
            "user_query": message,
            "timing": {},
            "errors": [],
        }

        processed = c.processor.process(message)
        state["processed_query"] = processed

        routing = c.router.route(processed)
        state["routing_decision"] = routing

        depth = c.depth_controller.get_depth(processed)
        state["retrieval_depth"] = depth

        retrieval = c.retriever.retrieve(processed, routing, session_id)
        retrieval.retrieval_depth = depth
        state["candidate_chunks"] = retrieval.chunks
        state["retrieval_result"] = retrieval
        state["total_candidates"] = retrieval.total_candidates

        query_emb = c.embed.embed_query(processed.rewritten_query)
        scored = c.scorer.score_all(query_emb, retrieval.chunks)
        state["scored_chunks"] = scored
        state["adaptive_scores"] = c.scorer.build_score_list(scored)

        ltm_ids = [ch.id for ch in scored if ch.memory_source == MemorySource.LONG_TERM]
        if ltm_ids:
            c.consolidation.boost_retrieved(ltm_ids)

        reranked = c.reranker.rerank(
            query=processed.rewritten_query,
            candidates=scored,
            k=depth.mmr_k,
            query_emb=query_emb,
        )
        for ch in reranked:
            ch.metadata.pop("_embedding", None)
        state["reranked_chunks"] = reranked

        history = c.stm.get_history(session_id)
        state["chat_history"] = history

        partial_result = RetrievalResult(
            query=processed.rewritten_query, chunks=reranked, sources_used=[]
        )
        built_context = c.context_builder.build(
            retrieval_result=partial_result,
            chat_history=history,
            system_prompt=get_settings().llm.system_prompt,
        )
        state["built_context"] = built_context

        llm_response = c.llm.generate_from_context(context=built_context, user_query=message)
        state["llm_response"] = llm_response
        state["final_answer"] = llm_response.answer

        c.stm.add_message(session_id, MessageRole.USER, message)
        c.stm.add_message(session_id, MessageRole.ASSISTANT, llm_response.answer)

        signals = c.feedback_analyzer.analyze(
            user_query=message,
            answer=llm_response.answer,
            retrieved_chunks=reranked,
            session_id=session_id,
        )
        if signals:
            c.memory_updater.apply_batch(signals)
        state["feedback_signals"] = signals

        turn_count = c.stm.session_turn_count(session_id)
        result = c.consolidation.maybe_consolidate(session_id, turn_count)
        state["consolidation_result"] = result

        return state

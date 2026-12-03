"""
ARGMTState — LangGraph shared state schema for the ARGMT pipeline.

Each LangGraph node receives and returns an ARGMTState dict.
All fields are Optional at the start and get populated as the graph executes.

Pipeline flow:
    query_processor
        → memory_router
        → retriever
        → adaptive_scorer
        → depth_controller (used in retriever, applied retroactively)
        → mmr_reranker
        → context_builder
        → llm_generator
        → feedback_analyzer
        → consolidation_engine
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TYPE_CHECKING
from typing_extensions import TypedDict

if TYPE_CHECKING:
    from memory_system.config.models import (
        AdaptiveScore,
        BuiltContext,
        ChatMessage,
        ConsolidationResult,
        FeedbackSignal,
        LLMResponse,
        ProcessedQuery,
        RetrievalDepth,
        RetrievedChunk,
        RetrievalResult,
    )
    from memory_system.memory_router.router import RoutingDecision


class ARGMTState(TypedDict, total=False):
    """
    Full shared state for the ARGMT LangGraph pipeline.

    All fields are optional (total=False) — nodes populate them progressively.

    Pipeline stages populate these fields in order:
        1. query_processor   → processed_query
        2. memory_router     → routing_decision
        3. retriever         → candidate_chunks, sources_used
        4. adaptive_scorer   → scored_chunks, adaptive_scores, retrieval_depth
        5. mmr_reranker      → reranked_chunks
        6. context_builder   → built_context, chat_history
        7. llm_generator     → llm_response
        8. feedback_analyzer → feedback_signals
        9. consolidation     → consolidation_result
    """

    # Input
    session_id: str
    user_query: str

    # Stage 1: Query Processor
    processed_query: Any  # ProcessedQuery
    query_embedding: List[float]

    # Stage 2: Memory Router
    routing_decision: Any  # RoutingDecision

    # Stage 3: Retriever (raw candidates)
    candidate_chunks: List[Any]  # List[RetrievedChunk]
    sources_used: List[str]
    total_candidates: int

    # Stage 4: Adaptive Scorer + Depth Controller
    retrieval_depth: Any  # RetrievalDepth
    scored_chunks: List[Any]  # List[RetrievedChunk] with score breakdowns
    adaptive_scores: List[Any]  # List[AdaptiveScore]

    # Stage 5: MMR Re-ranker
    reranked_chunks: List[Any]  # List[RetrievedChunk] final set

    # Stage 6: Context Builder
    chat_history: List[Any]  # List[ChatMessage]
    built_context: Any  # BuiltContext

    # Stage 7: LLM Generator
    llm_response: Any  # LLMResponse
    final_answer: str

    # Stage 8: Feedback Analyzer
    feedback_signals: List[Any]  # List[FeedbackSignal]

    # Stage 9: Consolidation
    consolidation_result: Optional[Any]  # ConsolidationResult | None

    # Cross-cutting: timing and diagnostics
    timing: Dict[str, float]  # stage_name → latency_ms
    errors: List[str]  # non-fatal errors accumulated during execution
    retrieval_result: Any  # Full RetrievalResult for API serialization

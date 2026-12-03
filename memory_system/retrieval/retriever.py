"""
Retriever — orchestrates the full ARGMT retrieval pipeline:

  1. Compute dynamic retrieval depth (DynamicDepthController).
  2. Fetch from short-term memory (if routed).
  3. Fetch from long-term memory / ChromaDB (if routed), using dynamic top_k.
  4. Apply similarity score threshold.
  5. Run Adaptive Relevance Scorer (ARGMT core novelty).
  6. Boost retrieved LTM chunks via ConsolidationEngine.
  7. MMR re-ranking with depth-aware mmr_k.
  8. Return RetrievalResult with full ARGMT diagnostics and score breakdowns.
"""

from __future__ import annotations

import time
from typing import List, Optional

from memory_system.config.models import (
    AdaptiveScore,
    ChatMessage,
    MemorySource,
    MemoryType,
    ProcessedQuery,
    RetrievedChunk,
    RetrievalResult,
)
from memory_system.config.observability import RetrievalEvent, get_logger, track_latency
from memory_system.config.settings import get_settings
from memory_system.memory.long_term import LongTermMemory
from memory_system.memory.short_term import ShortTermMemory
from memory_system.memory_router.router import RoutingDecision
from memory_system.retrieval.embeddings import get_embedding_model
from memory_system.retrieval.reranker import MMRReranker
from memory_system.scoring.adaptive_scorer import AdaptiveRelevanceScorer
from memory_system.scoring.depth_controller import DynamicDepthController

logger = get_logger(__name__)


class Retriever:
    """
    ARGMT Unified retrieval orchestrator.

    Extends the base retriever with:
    - Dynamic retrieval depth (DynamicDepthController)
    - Adaptive Relevance Scoring (AdaptiveRelevanceScorer)
    - ConsolidationEngine retrieval boost (injected optionally)

    Usage::

        retriever = Retriever(stm, ltm, reranker)
        result = retriever.retrieve(processed_query, routing_decision, session_id)
    """

    def __init__(
        self,
        short_term_memory: ShortTermMemory,
        long_term_memory: LongTermMemory,
        reranker: MMRReranker,
        consolidation_engine=None,
    ) -> None:
        self._stm = short_term_memory
        self._ltm = long_term_memory
        self._reranker = reranker
        self._consolidation = consolidation_engine  # Optional: injected by ARGMTPipeline
        self._cfg = get_settings().retrieval
        self._scorer = AdaptiveRelevanceScorer()
        self._depth_controller = DynamicDepthController()

    def retrieve(
        self,
        processed_query: ProcessedQuery,
        routing: RoutingDecision,
        session_id: str,
        memory_type_filter: Optional[MemoryType] = None,
        apply_scoring: bool = True,
        apply_mmr: bool = True,
        strip_embeddings: bool = True,
        query_emb: Optional[List[float]] = None,
    ) -> RetrievalResult:
        """
        Execute the ARGMT retrieval pipeline and return structured results.
        """
        start = time.perf_counter()

        if routing.skip_retrieval:
            return RetrievalResult(
                query=processed_query.original_query,
                chunks=[],
                sources_used=[MemorySource.NONE],
                latency_ms=0.0,
                diagnostics={"reason": routing.reasoning},
                stage_latencies={"fetch_ms": 0.0, "scoring_ms": 0.0, "mmr_ms": 0.0},
            )

        query = processed_query.rewritten_query

        # ------------------------------------------------------------------
        # 0. Dynamic Retrieval Depth
        # ------------------------------------------------------------------
        depth = self._depth_controller.get_depth(processed_query)
        logger.debug(f"[Retriever] {depth.rationale}")

        # Pre-compute query embedding once (shared across all stages)
        t_fetch0 = time.perf_counter()
        if query_emb is None:
            ltm_embed = getattr(self._ltm, "_embed", None)
            if ltm_embed is not None and hasattr(ltm_embed, "embed_query"):
                query_emb = ltm_embed.embed_query(query)
            else:
                embed_model = get_embedding_model()
                query_emb = embed_model.embed_query(query)

        all_chunks: List[RetrievedChunk] = []
        sources_used: List[MemorySource] = []

        # ------------------------------------------------------------------
        # 1. Short-term memory
        # ------------------------------------------------------------------
        if routing.use_short_term:
            stm_chunks = self._retrieve_from_stm(session_id, query)
            all_chunks.extend(stm_chunks)
            if stm_chunks:
                sources_used.append(MemorySource.SHORT_TERM)

        # ------------------------------------------------------------------
        # 2. Long-term memory (ChromaDB) — with dynamic top_k
        # ------------------------------------------------------------------
        if routing.use_long_term:
            ltm_chunks = self._retrieve_from_ltm(
                query,
                top_k=depth.top_k,           # ARGMT: dynamic depth
                memory_type=memory_type_filter,
                threshold=self._cfg.similarity_threshold,
                query_emb=query_emb,
            )
            all_chunks.extend(ltm_chunks)
            if ltm_chunks:
                sources_used.append(MemorySource.LONG_TERM)

        total_candidates = len(all_chunks)

        # ------------------------------------------------------------------
        # 3. Threshold filtering (LTM chunks already filtered; apply globally)
        # ------------------------------------------------------------------
        all_chunks = [
            c for c in all_chunks
            if c.memory_source == MemorySource.SHORT_TERM
            or c.score >= self._cfg.similarity_threshold
        ]
        after_threshold = len(all_chunks)
        fetch_ms = (time.perf_counter() - t_fetch0) * 1000

        # ------------------------------------------------------------------
        # 4. ARGMT: Adaptive Relevance Scoring
        # ------------------------------------------------------------------
        t_score0 = time.perf_counter()
        if apply_scoring:
            scored_chunks = self._scorer.score_all(query_emb, all_chunks)
            adaptive_scores: List[AdaptiveScore] = self._scorer.build_score_list(scored_chunks)
        else:
            scored_chunks = all_chunks
            adaptive_scores = []
        scoring_ms = (time.perf_counter() - t_score0) * 1000

        # ------------------------------------------------------------------
        # 5. Boost retrieved LTM chunks (if consolidation engine is available)
        # ------------------------------------------------------------------
        if apply_scoring and self._consolidation is not None:
            ltm_ids = [
                ch.id for ch in scored_chunks
                if ch.memory_source == MemorySource.LONG_TERM
            ]
            if ltm_ids:
                self._consolidation.boost_retrieved(ltm_ids)

        # ------------------------------------------------------------------
        # 6. MMR re-ranking — using depth-aware mmr_k
        # ------------------------------------------------------------------
        t_mmr0 = time.perf_counter()
        if apply_mmr:
            reranked = self._reranker.rerank(
                query,
                scored_chunks,
                k=depth.mmr_k,            # ARGMT: dynamic mmr_k
                query_emb=query_emb,
            )
        else:
            reranked = scored_chunks
        mmr_ms = (time.perf_counter() - t_mmr0) * 1000
        after_mmr = len(reranked)

        # Optionally strip internal _embedding metadata to prevent serialization issues
        if strip_embeddings:
            for chunk in reranked:
                chunk.metadata.pop("_embedding", None)

        latency_ms = (time.perf_counter() - start) * 1000

        # Observability
        event = RetrievalEvent(
            query=query,
            sources=[s.value for s in sources_used],
            candidates=total_candidates,
            returned=after_mmr,
            latency_ms=latency_ms,
            scores=[c.final_score or c.score for c in reranked],
        )
        event.log(logger)

        return RetrievalResult(
            query=query,
            chunks=reranked,
            sources_used=sources_used or [MemorySource.NONE],
            latency_ms=round(latency_ms, 2),
            total_candidates=total_candidates,
            after_threshold=after_threshold,
            after_mmr=after_mmr,
            retrieval_depth=depth,
            adaptive_scores=adaptive_scores,
            stage_latencies={
                "fetch_ms": round(fetch_ms, 2),
                "scoring_ms": round(scoring_ms, 2),
                "mmr_ms": round(mmr_ms, 2),
            },
            diagnostics={
                "routing": routing.reasoning,
                "threshold": self._cfg.similarity_threshold,
                "mmr_lambda": self._cfg.mmr_lambda,
                "top_k_fetched": depth.top_k,
                "mmr_k": depth.mmr_k,
                "depth_rationale": depth.rationale,
                "query_complexity": depth.complexity_score,
                "adaptive_scoring_enabled": self._scorer._enabled,
            },
        )

    # ------------------------------------------------------------------
    # Internal fetch helpers
    # ------------------------------------------------------------------

    def _retrieve_from_stm(
        self, session_id: str, query: str, last_n: int = 6
    ) -> List[RetrievedChunk]:
        """Convert recent chat history to RetrievedChunks (always high-score)."""
        messages: List[ChatMessage] = self._stm.get_recent_turns(session_id, n_turns=last_n // 2)
        chunks: List[RetrievedChunk] = []
        for msg in messages:
            chunks.append(
                RetrievedChunk(
                    id=msg.id,
                    content=f"[{msg.role.value.upper()}]: {msg.content}",
                    score=0.95,  # High priority for recent context
                    memory_source=MemorySource.SHORT_TERM,
                    metadata={
                        "role": msg.role.value,
                        "timestamp": msg.timestamp.isoformat(),
                        "created_at": msg.timestamp.isoformat(),
                        "importance_score": "0.8",   # STM messages are inherently important
                        "access_frequency": "1",
                        **msg.metadata,
                    },
                )
            )
        return chunks

    def _retrieve_from_ltm(
        self,
        query: str,
        top_k: int,
        memory_type: Optional[MemoryType],
        threshold: float,
        query_emb: Optional[List[float]] = None,
    ) -> List[RetrievedChunk]:
        """Retrieve from ChromaDB with optional type filter and dynamic top_k."""
        try:
            return self._ltm.search(
                query=query,
                top_k=top_k,
                memory_type=memory_type,
                similarity_threshold=threshold,
                query_emb=query_emb,
            )
        except Exception as exc:
            logger.error(f"[Retriever] LTM search failed: {exc}")
            return []

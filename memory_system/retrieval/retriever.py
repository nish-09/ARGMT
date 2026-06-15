"""
Retriever — orchestrates the full retrieval pipeline:
  1. Fetch from short-term memory (if routed)
  2. Fetch from long-term memory / ChromaDB (if routed)
  3. Apply similarity score threshold
  4. MMR re-ranking for diversity
  5. Return RetrievalResult with diagnostics
"""

from __future__ import annotations

import time
from typing import List, Optional

from memory_system.config.models import (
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
from memory_system.retrieval.reranker import MMRReranker

logger = get_logger(__name__)


class Retriever:
    """
    Unified retrieval orchestrator.

    Usage::

        retriever = Retriever(stm, ltm, reranker)
        result = retriever.retrieve(processed_query, routing_decision, session_id)
    """

    def __init__(
        self,
        short_term_memory: ShortTermMemory,
        long_term_memory: LongTermMemory,
        reranker: MMRReranker,
    ) -> None:
        self._stm = short_term_memory
        self._ltm = long_term_memory
        self._reranker = reranker
        self._cfg = get_settings().retrieval

    def retrieve(
        self,
        processed_query: ProcessedQuery,
        routing: RoutingDecision,
        session_id: str,
        memory_type_filter: Optional[MemoryType] = None,
    ) -> RetrievalResult:
        """
        Execute the full retrieval pipeline and return structured results.
        """
        start = time.perf_counter()

        if routing.skip_retrieval:
            return RetrievalResult(
                query=processed_query.original_query,
                chunks=[],
                sources_used=[MemorySource.NONE],
                latency_ms=0.0,
                diagnostics={"reason": routing.reasoning},
            )

        query = processed_query.rewritten_query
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
        # 2. Long-term memory (ChromaDB)
        # ------------------------------------------------------------------
        if routing.use_long_term:
            ltm_chunks = self._retrieve_from_ltm(
                query,
                top_k=self._cfg.top_k,
                memory_type=memory_type_filter,
                threshold=self._cfg.similarity_threshold,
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

        # ------------------------------------------------------------------
        # 4. MMR re-ranking
        # ------------------------------------------------------------------
        reranked = self._reranker.rerank(query, all_chunks, k=self._cfg.mmr_k)
        after_mmr = len(reranked)

        latency_ms = (time.perf_counter() - start) * 1000

        # Observability
        event = RetrievalEvent(
            query=query,
            sources=[s.value for s in sources_used],
            candidates=total_candidates,
            returned=after_mmr,
            latency_ms=latency_ms,
            scores=[c.score for c in reranked],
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
            diagnostics={
                "routing": routing.reasoning,
                "threshold": self._cfg.similarity_threshold,
                "mmr_lambda": self._cfg.mmr_lambda,
                "top_k_fetched": self._cfg.top_k,
                "mmr_k": self._cfg.mmr_k,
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
    ) -> List[RetrievedChunk]:
        """Retrieve from ChromaDB with optional type filter."""
        try:
            return self._ltm.search(
                query=query,
                top_k=top_k,
                memory_type=memory_type,
                similarity_threshold=threshold,
            )
        except Exception as exc:
            logger.error(f"[Retriever] LTM search failed: {exc}")
            return []

"""
ARGMTPipeline — the top-level orchestrator that wires all ARGMT components together.

This module upgrades the original MemoryPipeline with full ARGMT capabilities:
- Adaptive Relevance Scoring (via upgraded Retriever)
- Dynamic Retrieval Depth Control
- Memory Consolidation Engine
- Feedback-Based Memory Learning

The original MemoryPipeline interface is fully preserved for backward compatibility.
ARGMT features are activated transparently when ``ARGMTConfig.enabled=True``.

Usage::

    # Standard usage (same as before)
    pipeline = MemoryPipeline.build()
    response = pipeline.chat(session_id="abc", message="What is ARGMT?")

    # ARGMT-specific fields now available
    print(response.retrieval_result.adaptive_scores)
    print(response.retrieval_result.retrieval_depth)
    print(response.consolidation_triggered)
"""

from __future__ import annotations

import time
from typing import List, Optional

from memory_system.config.models import (
    ChatResponse,
    LLMResponse,
    MemoryDocument,
    MemorySource,
    MemoryType,
    MessageRole,
    ProcessedQuery,
    RetrievalResult,
    StageLatencyBreakdown,
)
from memory_system.config.observability import estimate_tokens, get_logger, sync_perf_counter
from memory_system.config.settings import get_settings
from memory_system.consolidation.engine import ConsolidationEngine
from memory_system.context.builder import ContextBuilder
from memory_system.feedback.analyzer import FeedbackAnalyzer, MemoryUpdater
from memory_system.llm.local_llm import BaseLLM, LLMFactory
from memory_system.memory.long_term import LongTermMemory
from memory_system.memory.short_term import ShortTermMemory
from memory_system.memory_router.router import MemoryRouter
from memory_system.query_processor.processor import QueryProcessor
from memory_system.retrieval.embeddings import EmbeddingModel, get_embedding_model
from memory_system.retrieval.reranker import MMRReranker
from memory_system.retrieval.retriever import Retriever

logger = get_logger(__name__)


class MemoryPipeline:
    """
    ARGMT-upgraded orchestrator for the full memory-augmented generation pipeline.

    Backward-compatible with the original MemoryPipeline interface.
    ARGMT extensions are transparently integrated:
    - Retriever now includes Adaptive Scoring + Dynamic Depth.
    - ConsolidationEngine runs after every N turns.
    - FeedbackAnalyzer detects implicit feedback and updates memory importance.

    Construction::

        pipeline = MemoryPipeline.build()     # Use config defaults
        pipeline = MemoryPipeline(            # Explicit DI
            embed_model=my_embed,
            llm=my_llm,
        )

    Usage::

        response = pipeline.chat(session_id="abc", message="What is RAG?")
        print(response.retrieval_result.adaptive_scores)  # ARGMT: score breakdowns
    """

    def __init__(
        self,
        embed_model: Optional[EmbeddingModel] = None,
        llm: Optional[BaseLLM] = None,
        short_term_memory: Optional[ShortTermMemory] = None,
        long_term_memory: Optional[LongTermMemory] = None,
    ) -> None:
        self._settings = get_settings()

        # Core components
        self._embed = embed_model or get_embedding_model()
        self._stm = short_term_memory or ShortTermMemory()
        self._ltm = long_term_memory or LongTermMemory(embedding_fn=self._embed)
        self._reranker = MMRReranker(embed_fn=self._embed)

        # ARGMT: ConsolidationEngine (injected into Retriever for boost hooks)
        self._consolidation = ConsolidationEngine(
            stm=self._stm,
            ltm=self._ltm,
            embed_fn=self._embed,
        )

        # Retriever now includes AdaptiveScorer + DepthController + consolidation hook
        self._retriever = Retriever(
            self._stm,
            self._ltm,
            self._reranker,
            consolidation_engine=self._consolidation,
        )

        router_cfg = self._settings.router
        self._router = MemoryRouter(
            mode=router_cfg.mode,
            config_path=router_cfg.config_path,
            threshold=router_cfg.threshold,
            embed_fn=self._embed.embed_query,
        )
        self._processor = QueryProcessor()
        self._context_builder = ContextBuilder(embed_fn=self._embed)
        self._llm = llm or LLMFactory.create()

        # ARGMT: Feedback loop
        self._feedback_analyzer = FeedbackAnalyzer()
        self._memory_updater = MemoryUpdater(ltm=self._ltm)

        logger.info("[Pipeline] ARGMT MemoryPipeline initialised successfully")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chat(self, session_id: str, message: str) -> ChatResponse:
        """
        Process a user message through the full ARGMT pipeline and return a response.

        ARGMT extensions:
        - ``response.retrieval_result.adaptive_scores`` — score breakdowns
        - ``response.retrieval_result.retrieval_depth`` — dynamic depth decision
        - ``response.consolidation_triggered`` — whether consolidation ran
        - ``response.stage_latencies`` — per-stage latency breakdown in ms
        """
        pipeline_start = sync_perf_counter()

        # 1. Process query
        t0 = sync_perf_counter()
        processed: ProcessedQuery = self._processor.process(message)
        query_understanding_ms = (sync_perf_counter() - t0) * 1000

        # 2. Route to memory sources
        t0 = sync_perf_counter()
        routing = self._router.route(processed)
        routing_ms = (sync_perf_counter() - t0) * 1000

        # 3. Retrieve with ARGMT scoring + dynamic depth (retain _embedding for ContextBuilder)
        retrieval: RetrievalResult = self._retriever.retrieve(
            processed_query=processed,
            routing=routing,
            session_id=session_id,
            strip_embeddings=False,
        )

        # 4. Build context (reuses _embedding in _deduplicate, then strip)
        t0 = sync_perf_counter()
        history = self._stm.get_history(session_id)
        context = self._context_builder.build(
            retrieval_result=retrieval,
            chat_history=history,
            system_prompt=self._settings.llm.system_prompt,
        )
        for chunk in retrieval.chunks:
            if chunk.metadata:
                chunk.metadata.pop("_embedding", None)
        context_build_ms = (sync_perf_counter() - t0) * 1000

        # 5. Generate response
        t0 = sync_perf_counter()
        llm_response: LLMResponse = self._llm.generate_from_context(
            context=context,
            user_query=message,
        )
        generation_ms = (sync_perf_counter() - t0) * 1000

        # 6. Store exchange in short-term memory
        self._stm.add_message(session_id, MessageRole.USER, message)
        self._stm.add_message(session_id, MessageRole.ASSISTANT, llm_response.answer)

        # 7. ARGMT: Implicit feedback detection + importance update
        t0 = sync_perf_counter()
        signals = self._feedback_analyzer.analyze(
            user_query=message,
            answer=llm_response.answer,
            retrieved_chunks=retrieval.chunks,
            session_id=session_id,
        )
        if signals:
            self._memory_updater.apply_batch(signals)
        feedback_ms = (sync_perf_counter() - t0) * 1000

        # 8. ARGMT: Consolidation (runs only if interval reached)
        t0 = sync_perf_counter()
        turn_count = self._stm.session_turn_count(session_id)
        consolidation_result = self._consolidation.maybe_consolidate(
            session_id=session_id,
            current_turn_count=turn_count,
        )
        consolidation_triggered = consolidation_result is not None
        consolidation_ms = (sync_perf_counter() - t0) * 1000

        total_latency_ms = (sync_perf_counter() - pipeline_start) * 1000

        ret_stages = retrieval.stage_latencies or {}
        fetch_ms = ret_stages.get("fetch_ms", retrieval.latency_ms)
        scoring_rerank_ms = ret_stages.get("scoring_ms", 0.0) + ret_stages.get("mmr_ms", 0.0)
        stage_latencies = StageLatencyBreakdown(
            query_understanding_ms=round(query_understanding_ms, 2),
            routing_ms=round(routing_ms, 2),
            retrieval_ms=round(fetch_ms, 2),
            scoring_rerank_ms=round(scoring_rerank_ms, 2),
            context_build_ms=round(context_build_ms, 2),
            attention_bias_ms=0.0,
            generation_ms=round(generation_ms, 2),
            feedback_ms=round(feedback_ms, 2),
            consolidation_ms=round(consolidation_ms, 2),
            total_ms=round(total_latency_ms, 2),
        )

        logger.info(
            f"[Pipeline] chat done | session='{session_id}' "
            f"total={total_latency_ms:.0f}ms retrieval={retrieval.latency_ms}ms "
            f"llm={llm_response.latency_ms}ms "
            f"consolidation={'yes' if consolidation_triggered else 'no'}"
        )

        return ChatResponse(
            session_id=session_id,
            answer=llm_response.answer,
            processed_query=processed,
            retrieval_result=retrieval,
            llm_response=llm_response,
            total_latency_ms=round(total_latency_ms, 2),
            stage_latencies=stage_latencies,
            consolidation_triggered=consolidation_triggered,
        )

    def llm_stream(self, session_id: str, message: str):
        """
        Process a user message through the pipeline, yielding tokens.
        Stores to short-term memory upon completion. Runs feedback loop after.
        """
        processed: ProcessedQuery = self._processor.process(message)
        routing = self._router.route(processed)

        retrieval: RetrievalResult = self._retriever.retrieve(
            processed_query=processed,
            routing=routing,
            session_id=session_id,
        )

        history = self._stm.get_history(session_id)
        context = self._context_builder.build(
            retrieval_result=retrieval,
            chat_history=history,
            system_prompt=self._settings.llm.system_prompt,
        )

        accumulated_answer = ""
        for token in self._llm.generate_stream_from_context(
            context=context,
            user_query=message,
        ):
            accumulated_answer += token
            yield token

        self._stm.add_message(session_id, MessageRole.USER, message)
        self._stm.add_message(session_id, MessageRole.ASSISTANT, accumulated_answer)

        # Feedback + consolidation after stream
        signals = self._feedback_analyzer.analyze(
            user_query=message,
            answer=accumulated_answer,
            retrieved_chunks=retrieval.chunks,
            session_id=session_id,
        )
        if signals:
            self._memory_updater.apply_batch(signals)

        turn_count = self._stm.session_turn_count(session_id)
        self._consolidation.maybe_consolidate(session_id, turn_count)

    def store_memory(
        self,
        content: str,
        memory_type: MemoryType = MemoryType.GENERAL,
        source: str = "user",
        metadata: Optional[dict] = None,
        importance_score: float = 0.5,
    ) -> str:
        """Store a document directly into long-term memory with ARGMT metadata."""
        from datetime import datetime, timezone

        now_iso = datetime.now(tz=timezone.utc).isoformat()
        augmented_meta = {
            "importance_score": str(importance_score),
            "access_frequency": "0",
            "last_accessed": now_iso,
            **(metadata or {}),
        }
        doc = MemoryDocument(
            content=content,
            memory_type=memory_type,
            source=source,
            metadata=augmented_meta,
            importance_score=importance_score,
        )
        doc_id = self._ltm.store(doc)
        logger.info(f"[Pipeline] Stored memory doc_id='{doc_id}' type='{memory_type.value}'")
        return doc_id

    def store_document(
        self,
        text: str,
        source: str = "upload",
        metadata: Optional[dict] = None,
        memory_type: MemoryType = MemoryType.DOCUMENT_CHUNK,
    ) -> List[str]:
        """
        Chunk a document and store all chunks in long-term memory.
        Returns list of stored document IDs.
        """
        from datetime import datetime, timezone
        from memory_system.retrieval.chunker import get_chunker

        chunker = get_chunker()
        chunks = chunker.chunk(text, metadata=metadata or {"source": source})
        now_iso = datetime.now(tz=timezone.utc).isoformat()
        docs = [
            MemoryDocument(
                content=chunk.content,
                memory_type=memory_type,
                source=source,
                metadata={
                    "chunk_index": chunk.chunk_index,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
                    "importance_score": "0.5",
                    "access_frequency": "0",
                    "last_accessed": now_iso,
                    **(metadata or {}),
                },
            )
            for chunk in chunks
        ]
        ids = self._ltm.store_batch(docs)
        logger.info(
            f"[Pipeline] Stored {len(ids)} chunks from document source='{source}'"
        )
        return ids

    def search_memory(
        self,
        query: str,
        top_k: int = 5,
        memory_type: Optional[MemoryType] = None,
        similarity_threshold: float = 0.3,
    ):
        """Direct similarity search against long-term memory."""
        return self._ltm.search(
            query=query,
            top_k=top_k,
            memory_type=memory_type,
            similarity_threshold=similarity_threshold,
        )

    def memory_stats(self) -> dict:
        """Return aggregate memory statistics (including ARGMT metrics)."""
        base_stats = {
            "total_documents": self._ltm.count(),
            "by_memory_type": self._ltm.stats_by_type(),
            "collection_name": self._ltm.collection_name(),
            "embedding_model": self._embed.model_name,
            "active_sessions": len(self._stm.get_all_sessions()),
        }

        # ARGMT stats
        argmt_stats = self._ltm.argmt_stats()
        base_stats.update({"argmt": argmt_stats})
        return base_stats

    def force_consolidation(self, session_id: str = ""):
        """Manually trigger a full consolidation run."""
        return self._consolidation.run(session_id=session_id)

    def apply_feedback(self, memory_id: str, signal_type: str, session_id: str = "", correction_text: Optional[str] = None) -> Optional[float]:
        """Apply explicit feedback to update a memory's importance score."""
        from memory_system.config.models import FeedbackSignal, FeedbackSignalType
        signal = FeedbackSignal(
            session_id=session_id,
            memory_id=memory_id,
            signal_type=FeedbackSignalType(signal_type),
            correction_text=correction_text,
        )
        return self._memory_updater.apply(signal)

    def explain_memory(self, memory_id: str, query: str = "") -> dict:
        """Retrieve score explanation for a specific memory document."""
        chunk = self._ltm.get_by_id(memory_id)
        if not chunk:
            return {"error": f"Memory id='{memory_id}' not found"}

        result = {
            "memory_id": memory_id,
            "content": chunk.content,
            "metadata": chunk.metadata,
        }

        if query:
            embed_model = get_embedding_model()
            query_emb = embed_model.embed_query(query)
            from memory_system.scoring.adaptive_scorer import AdaptiveRelevanceScorer
            scorer = AdaptiveRelevanceScorer()
            adaptive = scorer.score_one(query_emb, chunk)
            result["adaptive_score"] = adaptive.model_dump()

        return result

    @classmethod
    def build(cls) -> "MemoryPipeline":
        """Convenience factory using all config defaults."""
        return cls()

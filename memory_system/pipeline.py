"""
MemoryPipeline — the top-level orchestrator that wires all components together.

This is the main entry point for the memory system.  DI is used throughout:
components are constructed once and injected where needed.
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
)
from memory_system.config.observability import estimate_tokens, get_logger
from memory_system.config.settings import get_settings
from memory_system.context.builder import ContextBuilder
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
    Orchestrates the full memory-augmented generation pipeline.

    Construction::

        pipeline = MemoryPipeline.build()     # Use config defaults
        pipeline = MemoryPipeline(            # Explicit DI
            embed_model=my_embed,
            llm=my_llm,
        )

    Usage::

        response = pipeline.chat(session_id="abc", message="What is RAG?")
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
        self._retriever = Retriever(self._stm, self._ltm, self._reranker)
        self._router = MemoryRouter()
        self._processor = QueryProcessor()
        self._context_builder = ContextBuilder(embed_fn=self._embed)
        self._llm = llm or LLMFactory.create()

        logger.info("[Pipeline] MemoryPipeline initialised successfully")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chat(self, session_id: str, message: str) -> ChatResponse:
        """
        Process a user message through the full pipeline and return a response.
        """
        pipeline_start = time.perf_counter()

        # 1. Process query
        processed: ProcessedQuery = self._processor.process(message)

        # 2. Route to memory sources
        routing = self._router.route(processed)

        # 3. Retrieve relevant context
        retrieval: RetrievalResult = self._retriever.retrieve(
            processed_query=processed,
            routing=routing,
            session_id=session_id,
        )

        # 4. Build context
        history = self._stm.get_history(session_id)
        context = self._context_builder.build(
            retrieval_result=retrieval,
            chat_history=history,
            system_prompt=self._settings.llm.system_prompt,
        )

        # 5. Generate response
        llm_response: LLMResponse = self._llm.generate_from_context(
            context=context,
            user_query=message,
        )

        # 6. Store exchange in short-term memory
        self._stm.add_message(session_id, MessageRole.USER, message)
        self._stm.add_message(session_id, MessageRole.ASSISTANT, llm_response.answer)

        total_latency_ms = (time.perf_counter() - pipeline_start) * 1000

        logger.info(
            f"[Pipeline] chat done | session='{session_id}' "
            f"total={total_latency_ms:.0f}ms retrieval={retrieval.latency_ms}ms "
            f"llm={llm_response.latency_ms}ms"
        )

        return ChatResponse(
            session_id=session_id,
            answer=llm_response.answer,
            processed_query=processed,
            retrieval_result=retrieval,
            llm_response=llm_response,
            total_latency_ms=round(total_latency_ms, 2),
        )

    def store_memory(
        self,
        content: str,
        memory_type: MemoryType = MemoryType.GENERAL,
        source: str = "user",
        metadata: Optional[dict] = None,
    ) -> str:
        """Store a document directly into long-term memory."""
        doc = MemoryDocument(
            content=content,
            memory_type=memory_type,
            source=source,
            metadata=metadata or {},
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
        from memory_system.retrieval.chunker import get_chunker

        chunker = get_chunker()
        chunks = chunker.chunk(text, metadata=metadata or {"source": source})
        docs = [
            MemoryDocument(
                content=chunk.content,
                memory_type=memory_type,
                source=source,
                metadata={
                    "chunk_index": chunk.chunk_index,
                    "start_char": chunk.start_char,
                    "end_char": chunk.end_char,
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
        """Return aggregate memory statistics."""
        return {
            "total_documents": self._ltm.count(),
            "by_memory_type": self._ltm.stats_by_type(),
            "collection_name": self._ltm.collection_name(),
            "embedding_model": self._embed.model_name,
            "active_sessions": len(self._stm.get_all_sessions()),
        }

    @classmethod
    def build(cls) -> "MemoryPipeline":
        """Convenience factory using all config defaults."""
        return cls()

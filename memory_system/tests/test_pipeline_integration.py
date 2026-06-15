"""
Integration test — full pipeline with mocked LLM and real ChromaDB (temp dir).
"""
from __future__ import annotations

import os
import tempfile
import pytest
from unittest.mock import MagicMock, patch

from memory_system.config.models import (
    LLMResponse,
    MemoryType,
    MessageRole,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def temp_chroma_dir():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        yield d


@pytest.fixture(scope="module")
def embed_model():
    """Real embedding model (MiniLM, small + fast)."""
    from memory_system.retrieval.embeddings import EmbeddingModel
    return EmbeddingModel(model_name="all-MiniLM-L6-v2", device="cpu")


@pytest.fixture(scope="module")
def pipeline(temp_chroma_dir, embed_model):
    """Pipeline with mocked LLM + real ChromaDB in temp dir."""
    # Patch settings to use temp dir
    with patch("memory_system.config.settings._settings", None):
        os.environ["CHROMA_PERSIST_DIRECTORY"] = temp_chroma_dir
        os.environ["LLM_BACKEND"] = "ollama"  # Will be mocked anyway

        from memory_system.memory.short_term import ShortTermMemory
        from memory_system.memory.long_term import LongTermMemory
        from memory_system.pipeline import MemoryPipeline

        stm = ShortTermMemory()
        ltm = LongTermMemory(embedding_fn=embed_model)

        mock_llm = MagicMock()
        mock_llm.generate_from_context.return_value = LLMResponse(
            answer="This is a mocked answer.",
            model_used="mock-model",
            prompt_tokens=100,
            completion_tokens=20,
            latency_ms=5.0,
        )

        p = MemoryPipeline(
            embed_model=embed_model,
            llm=mock_llm,
            short_term_memory=stm,
            long_term_memory=ltm,
        )
        yield p


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPipelineIntegration:
    def test_chat_returns_response(self, pipeline):
        resp = pipeline.chat(session_id="test-001", message="Hello, what is Python?")
        assert resp.answer != ""
        assert resp.session_id == "test-001"
        assert resp.total_latency_ms > 0

    def test_chat_populates_stm(self, pipeline):
        pipeline.chat(session_id="test-stm", message="Remember that I like tea.")
        history = pipeline._stm.get_history("test-stm")
        assert len(history) >= 2  # user + assistant

    def test_store_and_search_memory(self, pipeline):
        doc_id = pipeline.store_memory(
            content="Alice is the project lead for Project Phoenix.",
            memory_type=MemoryType.USER_FACT,
            source="test",
        )
        assert doc_id != ""

        results = pipeline.search_memory("Who leads Project Phoenix?", top_k=3)
        contents = [r.content for r in results]
        assert any("Alice" in c or "Phoenix" in c for c in contents)

    def test_store_document_chunked(self, pipeline):
        long_doc = " ".join(["The quick brown fox jumps over the lazy dog."] * 30)
        ids = pipeline.store_document(long_doc, source="test_doc")
        assert len(ids) > 0

    def test_memory_stats(self, pipeline):
        stats = pipeline.memory_stats()
        assert "total_documents" in stats
        assert "by_memory_type" in stats
        assert stats["total_documents"] >= 0

    def test_processed_query_in_response(self, pipeline):
        resp = pipeline.chat(session_id="test-pq", message="What is machine learning?")
        assert resp.processed_query.original_query == "What is machine learning?"
        assert resp.processed_query.intent is not None

    def test_retrieval_result_in_response(self, pipeline):
        resp = pipeline.chat(session_id="test-rr", message="Tell me a fact")
        assert resp.retrieval_result is not None
        assert resp.retrieval_result.latency_ms >= 0

    def test_multi_turn_conversation(self, pipeline):
        sid = "test-multi"
        pipeline.chat(session_id=sid, message="My name is Bob.")
        resp2 = pipeline.chat(session_id=sid, message="What is my name?")
        # STM should have 4 messages (2 pairs)
        history = pipeline._stm.get_history(sid)
        assert len(history) >= 4

"""
Unit tests for MMR reranker.
"""
from __future__ import annotations

import pytest
import numpy as np

from memory_system.config.models import MemorySource, RetrievedChunk
from memory_system.retrieval.reranker import cosine_similarity, mmr_rerank


def make_chunk(id: str, content: str, score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        id=id,
        content=content,
        score=score,
        memory_source=MemorySource.LONG_TERM,
    )


class TestCosineSimularity:
    def test_identical_vectors(self):
        v = [1.0, 0.0, 0.0]
        assert cosine_similarity(v, v) == pytest.approx(1.0, abs=1e-5)

    def test_orthogonal_vectors(self):
        a = [1.0, 0.0]
        b = [0.0, 1.0]
        assert cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-5)

    def test_opposite_vectors(self):
        a = [1.0, 0.0]
        b = [-1.0, 0.0]
        assert cosine_similarity(a, b) == pytest.approx(-1.0, abs=1e-5)

    def test_zero_vector(self):
        a = [0.0, 0.0]
        b = [1.0, 0.0]
        assert cosine_similarity(a, b) == 0.0


class TestMMRRerank:
    def _make_embeddings(self, n: int, dim: int = 4) -> list:
        """Generate n random unit vectors."""
        rng = np.random.default_rng(42)
        embs = rng.random((n, dim)).astype(np.float32)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        return (embs / norms).tolist()

    def test_returns_k_results(self):
        candidates = [make_chunk(f"c{i}", f"content {i}") for i in range(10)]
        embs = self._make_embeddings(10)
        query_emb = self._make_embeddings(1)[0]
        result = mmr_rerank(query_emb, candidates, embs, k=5)
        assert len(result) == 5

    def test_returns_all_when_k_exceeds_candidates(self):
        candidates = [make_chunk(f"c{i}", f"content {i}") for i in range(3)]
        embs = self._make_embeddings(3)
        query_emb = self._make_embeddings(1)[0]
        result = mmr_rerank(query_emb, candidates, embs, k=10)
        assert len(result) == 3

    def test_empty_candidates(self):
        query_emb = [1.0, 0.0]
        result = mmr_rerank(query_emb, [], [], k=5)
        assert result == []

    def test_no_duplicate_ids(self):
        candidates = [make_chunk(f"c{i}", f"content {i}") for i in range(8)]
        embs = self._make_embeddings(8)
        query_emb = self._make_embeddings(1)[0]
        result = mmr_rerank(query_emb, candidates, embs, k=5)
        ids = [c.id for c in result]
        assert len(ids) == len(set(ids))

    def test_lambda_1_pure_relevance(self):
        """With lambda=1, MMR becomes greedy relevance selection."""
        candidates = [make_chunk(f"c{i}", f"content {i}") for i in range(5)]
        # Make first candidate clearly most similar to query
        query_emb = [1.0, 0.0, 0.0, 0.0]
        embs = [
            [1.0, 0.0, 0.0, 0.0],  # most similar
            [0.5, 0.5, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        result = mmr_rerank(query_emb, candidates, embs, k=1, lambda_=1.0)
        assert result[0].id == "c0"

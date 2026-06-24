"""
MMR Re-Ranker — Maximal Marginal Relevance for diversity-aware re-ranking.

MMR balances relevance and diversity:
    MMR(d) = λ · sim(d, query) - (1 - λ) · max_{s∈S} sim(d, s)

where S is the set of already-selected documents.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from memory_system.config.models import RetrievedChunk
from memory_system.config.observability import get_logger
from memory_system.config.settings import get_settings

logger = get_logger(__name__)


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Cosine similarity between two vectors."""
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    norm_a = np.linalg.norm(va)
    norm_b = np.linalg.norm(vb)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


def mmr_rerank(
    query_embedding: List[float],
    candidates: List[RetrievedChunk],
    candidate_embeddings: List[List[float]],
    k: int,
    lambda_: float = 0.5,
) -> List[RetrievedChunk]:
    """
    Apply MMR to select k diverse, relevant documents.

    Args:
        query_embedding: Embedding of the query.
        candidates: List of candidate RetrievedChunks (pre-filtered).
        candidate_embeddings: Corresponding embeddings (same order as candidates).
        k: Number of documents to select.
        lambda_: Trade-off (1.0 = pure relevance, 0.0 = pure diversity).

    Returns:
        List of k selected RetrievedChunks ordered by selection rank.
    """
    if not candidates:
        return []

    k = min(k, len(candidates))
    selected_indices: List[int] = []
    remaining_indices = list(range(len(candidates)))

    # Relevance scores (query ↔ candidate)
    rel_scores = [
        cosine_similarity(query_embedding, emb) for emb in candidate_embeddings
    ]

    for _ in range(k):
        best_idx: Optional[int] = None
        best_score = -float("inf")

        for i in remaining_indices:
            relevance = rel_scores[i]

            if selected_indices:
                # Max similarity to already-selected set
                redundancy = max(
                    cosine_similarity(candidate_embeddings[i], candidate_embeddings[j])
                    for j in selected_indices
                )
            else:
                redundancy = 0.0

            mmr_score = lambda_ * relevance - (1 - lambda_) * redundancy

            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = i

        if best_idx is None:
            break

        selected_indices.append(best_idx)
        remaining_indices.remove(best_idx)

    return [candidates[i] for i in selected_indices]


class MMRReranker:
    """
    Stateful MMR re-ranker that fetches embeddings for re-ranking.

    Usage::

        reranker = MMRReranker(embed_fn=embed_model.embed)
        reranked = reranker.rerank(query, candidates, k=5)
    """

    def __init__(self, embed_fn) -> None:
        self._embed = embed_fn
        cfg = get_settings().retrieval
        self._default_k = cfg.mmr_k
        self._default_lambda = cfg.mmr_lambda

    def rerank(
        self,
        query: str,
        candidates: List[RetrievedChunk],
        k: Optional[int] = None,
        lambda_: Optional[float] = None,
        query_emb: Optional[List[float]] = None,
    ) -> List[RetrievedChunk]:
        """Re-rank candidates using MMR."""
        if not candidates:
            return []

        k = k or self._default_k
        lambda_ = lambda_ if lambda_ is not None else self._default_lambda

        logger.debug(
            f"[MMR] Reranking {len(candidates)} candidates → top {k} | λ={lambda_}"
        )

        if query_emb is None:
            query_emb = self._embed([query])[0]

        candidate_embs = []
        texts_to_embed = []
        indices_to_embed = []

        for i, c in enumerate(candidates):
            if "_embedding" in c.metadata:
                candidate_embs.append(c.metadata["_embedding"])
            else:
                candidate_embs.append(None)
                texts_to_embed.append(c.content)
                indices_to_embed.append(i)

        if texts_to_embed:
            new_embs = self._embed(texts_to_embed)
            for i, emb in zip(indices_to_embed, new_embs):
                candidate_embs[i] = emb

        reranked = mmr_rerank(query_emb, candidates, candidate_embs, k, lambda_)

        logger.debug(f"[MMR] Selected {len(reranked)} docs after MMR")
        return reranked

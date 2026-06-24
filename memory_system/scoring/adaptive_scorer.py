"""
Adaptive Relevance Scorer — Core ARGMT Novelty.

This module implements the Adaptive Relevance Scoring Engine, which replaces
raw cosine similarity with a multi-dimensional, explainable relevance score.

Scoring Formula
---------------
    FinalScore = w1·SemanticSimilarity
               + w2·RecencyScore
               + w3·ImportanceScore
               + w4·AccessFrequency

Where:
    SemanticSimilarity : Cosine similarity between query and chunk embeddings.
    RecencyScore       : Exponential time-decay: exp(-λ · days_since_creation).
    ImportanceScore    : Stored importance weight, updated by the feedback loop.
    AccessFrequency    : Normalized retrieval count (access_freq / max_freq).

Each scored chunk also receives a human-readable ``reason`` string explaining
why it was retrieved, enabling fully explainable retrieval.

Usage::

    scorer = AdaptiveRelevanceScorer()
    scored_chunks = scorer.score_all(query_embedding, chunks)
    # chunks now have final_score, semantic_score, recency_score, etc.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import List, Optional, Tuple

from memory_system.config.models import (
    AdaptiveScore,
    RetrievedChunk,
)
from memory_system.config.observability import get_logger
from memory_system.config.settings import get_settings

logger = get_logger(__name__)


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Compute cosine similarity between two vectors. Returns 0 on zero-norm."""
    import numpy as np

    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


def _recency_score(created_at_iso: Optional[str], decay_lambda: float) -> float:
    """
    Compute time-decay recency score.

    Score = exp(-λ · days_since_creation)

    Args:
        created_at_iso : ISO-8601 timestamp string from metadata. If None/missing,
                         returns 0.5 (neutral).
        decay_lambda   : Decay rate. Higher = faster decay.

    Returns:
        float in [0, 1].
    """
    if not created_at_iso:
        return 0.5  # Unknown creation time → neutral

    try:
        # Handle both timezone-aware and naive timestamps
        created_at = datetime.fromisoformat(created_at_iso.replace("Z", "+00:00"))
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        now = datetime.now(tz=timezone.utc)
        days_elapsed = max(0.0, (now - created_at).total_seconds() / 86400.0)
        return float(math.exp(-decay_lambda * days_elapsed))
    except (ValueError, TypeError):
        return 0.5  # Malformed timestamp → neutral


def _importance_score_from_meta(metadata: dict) -> float:
    """
    Extract importance_score from ChromaDB metadata.

    ChromaDB stores all metadata as strings. We parse float safely.
    """
    raw = metadata.get("importance_score", "0.5")
    try:
        score = float(raw)
        return max(0.0, min(1.0, score))
    except (ValueError, TypeError):
        return 0.5


def _frequency_score_from_meta(metadata: dict, max_freq: int) -> float:
    """
    Extract and normalize access_frequency from metadata.

    Normalized = min(access_freq, max_freq) / max_freq → [0, 1]
    """
    raw = metadata.get("access_frequency", "0")
    try:
        freq = int(float(raw))
        return min(freq, max_freq) / max(max_freq, 1)
    except (ValueError, TypeError):
        return 0.0


def _generate_reason(
    semantic: float,
    recency: float,
    importance: float,
    frequency: float,
    final: float,
) -> str:
    """
    Generate a human-readable explanation for why a memory was retrieved.

    Identifies the dominant scoring components and produces a concise reason.
    """
    parts: List[str] = []

    # Semantic component
    if semantic >= 0.8:
        parts.append("very high semantic similarity")
    elif semantic >= 0.6:
        parts.append("high semantic similarity")
    elif semantic >= 0.4:
        parts.append("moderate semantic similarity")

    # Recency component
    if recency >= 0.9:
        parts.append("very recent")
    elif recency >= 0.7:
        parts.append("relatively recent")
    elif recency < 0.3:
        parts.append("older memory")

    # Importance component
    if importance >= 0.8:
        parts.append("high importance")
    elif importance >= 0.6:
        parts.append("moderate importance")

    # Frequency component
    if frequency >= 0.7:
        parts.append("frequently accessed")
    elif frequency >= 0.4:
        parts.append("regularly accessed")

    if not parts:
        parts.append("baseline relevance match")

    return f"Retrieved due to: {', '.join(parts)} (score={final:.3f})"


class AdaptiveRelevanceScorer:
    """
    Computes multi-dimensional adaptive relevance scores for candidate memories.

    Each memory receives a weighted composite score and a per-component breakdown
    enabling fully explainable retrieval.

    Configuration is loaded from ``ARGMTConfig`` (settings.argmt.*).

    Usage::

        scorer = AdaptiveRelevanceScorer()

        # Score all candidates in one pass
        scored_chunks = scorer.score_all(query_embedding, candidates)

        # Or score a single chunk
        adaptive_score = scorer.score_one(query_embedding, chunk)
    """

    def __init__(self) -> None:
        cfg = get_settings().argmt
        self._w1 = cfg.w1_semantic
        self._w2 = cfg.w2_recency
        self._w3 = cfg.w3_importance
        self._w4 = cfg.w4_frequency
        self._lambda = cfg.recency_decay_lambda
        self._max_freq = cfg.max_access_frequency
        self._enabled = cfg.enabled

        # Normalise weights to sum to 1.0
        total = self._w1 + self._w2 + self._w3 + self._w4
        if total > 0 and abs(total - 1.0) > 1e-6:
            logger.warning(
                f"[Scorer] Weights sum to {total:.4f} (≠1.0). Auto-normalising."
            )
            self._w1 /= total
            self._w2 /= total
            self._w3 /= total
            self._w4 /= total

        logger.info(
            f"[Scorer] AdaptiveRelevanceScorer ready | "
            f"w1={self._w1:.2f} w2={self._w2:.2f} w3={self._w3:.2f} w4={self._w4:.2f} "
            f"λ={self._lambda}"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def score_all(
        self,
        query_embedding: List[float],
        chunks: List[RetrievedChunk],
    ) -> List[RetrievedChunk]:
        """
        Score all candidate chunks and attach score breakdowns in-place.

        The chunks are returned sorted by ``final_score`` descending.

        Args:
            query_embedding : Pre-computed query embedding vector.
            chunks          : Candidate pool from retriever.

        Returns:
            The same chunks list, mutated with adaptive score fields, sorted
            by ``final_score`` descending.
        """
        if not self._enabled:
            logger.debug("[Scorer] Adaptive scoring disabled — returning raw scores.")
            for chunk in chunks:
                chunk.final_score = chunk.score
                chunk.semantic_score = chunk.score
                chunk.recency_score = 0.5
                chunk.importance_score = 0.5
                chunk.frequency_score = 0.0
                chunk.retrieval_reason = "Adaptive scoring disabled — raw cosine similarity"
            return chunks

        scored: List[Tuple[float, RetrievedChunk]] = []

        for chunk in chunks:
            adaptive = self._compute_score(query_embedding, chunk)

            # Attach breakdown to chunk (mutate in-place)
            chunk.semantic_score = adaptive.semantic_score
            chunk.recency_score = adaptive.recency_score
            chunk.importance_score = adaptive.importance_score
            chunk.frequency_score = adaptive.frequency_score
            chunk.final_score = adaptive.final_score
            chunk.retrieval_reason = adaptive.reason

            # Also update the base .score for backward compatibility
            chunk.score = round(adaptive.final_score, 4)

            scored.append((adaptive.final_score, chunk))

        # Sort by final_score descending
        scored.sort(key=lambda x: x[0], reverse=True)
        result = [c for _, c in scored]

        top_str = f"top={result[0].final_score:.4f}" if result else "top=n/a"
        logger.debug(
            f"[Scorer] Scored {len(result)} chunks | {top_str}"
        )
        return result

    def score_one(
        self,
        query_embedding: List[float],
        chunk: RetrievedChunk,
    ) -> AdaptiveScore:
        """
        Score a single chunk and return the full AdaptiveScore breakdown.

        Does NOT mutate the chunk.
        """
        return self._compute_score(query_embedding, chunk)

    def build_score_list(self, chunks: List[RetrievedChunk]) -> List[AdaptiveScore]:
        """
        Build a list of AdaptiveScore objects from already-scored chunks.

        Useful for attaching to RetrievalResult.adaptive_scores after score_all().
        """
        scores: List[AdaptiveScore] = []
        for chunk in chunks:
            if chunk.final_score is not None:
                scores.append(
                    AdaptiveScore(
                        memory_id=chunk.id,
                        final_score=chunk.final_score,
                        semantic_score=chunk.semantic_score or 0.0,
                        recency_score=chunk.recency_score or 0.0,
                        importance_score=chunk.importance_score or 0.0,
                        frequency_score=chunk.frequency_score or 0.0,
                        reason=chunk.retrieval_reason or "",
                    )
                )
        return scores

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _compute_score(
        self,
        query_embedding: List[float],
        chunk: RetrievedChunk,
    ) -> AdaptiveScore:
        """Compute the full adaptive score breakdown for a single chunk."""
        meta = chunk.metadata or {}

        # 1. Semantic Similarity
        chunk_emb: Optional[List[float]] = meta.get("_embedding")
        if chunk_emb is not None:
            semantic = _cosine_similarity(query_embedding, chunk_emb)
            # Clamp to [0, 1] (cosine can be slightly negative for dissimilar vectors)
            semantic = max(0.0, min(1.0, semantic))
        else:
            # Fall back to the base score already computed by ChromaDB
            semantic = float(chunk.score)

        # 2. Recency Score
        created_at_iso = meta.get("created_at")
        recency = _recency_score(created_at_iso, self._lambda)

        # 3. Importance Score
        importance = _importance_score_from_meta(meta)

        # 4. Access Frequency (normalised)
        frequency = _frequency_score_from_meta(meta, self._max_freq)

        # 5. Weighted composite
        final = (
            self._w1 * semantic
            + self._w2 * recency
            + self._w3 * importance
            + self._w4 * frequency
        )
        final = round(max(0.0, min(1.0, final)), 4)

        reason = _generate_reason(semantic, recency, importance, frequency, final)

        return AdaptiveScore(
            memory_id=chunk.id,
            final_score=final,
            semantic_score=round(semantic, 4),
            recency_score=round(recency, 4),
            importance_score=round(importance, 4),
            frequency_score=round(frequency, 4),
            reason=reason,
        )

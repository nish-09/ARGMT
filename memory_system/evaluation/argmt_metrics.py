"""
ARGMT Evaluation Metrics.

Implements retrieval quality and memory learning evaluation metrics for
research validation of the ARGMT system.

Metrics
-------
Retrieval Quality:
    mean_reciprocal_rank (MRR)        : How high the first relevant result ranks.
    ndcg_at_k (NDCG@K)               : Normalised Discounted Cumulative Gain.
    precision_at_k (Precision@K)      : Fraction of top-K that are relevant.
    recall_at_k (Recall@K)            : Fraction of relevant docs in top-K.
    hit_rate_at_k (Hit@K)             : Binary: was any relevant doc in top-K?

ARGMT-specific:
    score_correlation                 : Pearson/Spearman correlation between
                                        adaptive scores and user feedback.
    consolidation_efficiency          : Ratio of promoted vs total STM entries.
    importance_stability              : Variance of importance scores over time.
    adaptive_vs_baseline_comparison   : Side-by-side MRR/NDCG for adaptive
                                        scoring vs raw cosine similarity.

Usage::

    from memory_system.evaluation.argmt_metrics import ARGMTEvaluator

    evaluator = ARGMTEvaluator()

    # Compute retrieval quality
    results = evaluator.evaluate_retrieval(
        retrieved_ids=[["doc1", "doc2", "doc3"]],
        relevant_ids=[["doc2", "doc5"]],
        k=3,
    )
    print(results)
    # {
    #     "mrr": 0.5,
    #     "ndcg@3": 0.63,
    #     "precision@3": 0.33,
    #     "recall@3": 0.5,
    #     "hit@3": 1.0,
    # }
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from memory_system.config.observability import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Core Retrieval Metrics
# ---------------------------------------------------------------------------


def mean_reciprocal_rank(
    retrieved_ids: List[List[str]],
    relevant_ids: List[List[str]],
) -> float:
    """
    Compute Mean Reciprocal Rank (MRR).

    MRR = (1/|Q|) Σ 1/rank_i
    where rank_i is the position of the first relevant document for query i.

    Args:
        retrieved_ids : List of retrieved doc ID lists (one per query).
        relevant_ids  : List of relevant doc ID sets (one per query).

    Returns:
        MRR score in [0, 1].
    """
    if not retrieved_ids:
        return 0.0

    reciprocal_ranks = []
    for retrieved, relevant_set in zip(retrieved_ids, relevant_ids):
        relevant = set(relevant_set)
        rr = 0.0
        for rank, doc_id in enumerate(retrieved, start=1):
            if doc_id in relevant:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    return round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4) if reciprocal_ranks else 0.0


def dcg_at_k(
    retrieved_ids: List[str],
    relevant_ids: List[str],
    k: int,
    relevance_scores: Optional[Dict[str, float]] = None,
) -> float:
    """
    Compute Discounted Cumulative Gain at K (DCG@K).

    DCG@K = Σ_{i=1}^{K} rel_i / log2(i+1)

    Args:
        retrieved_ids   : Ordered list of retrieved doc IDs.
        relevant_ids    : List of relevant doc IDs.
        k               : Cutoff rank.
        relevance_scores: Optional graded relevance scores {doc_id: score}.
                          If None, binary relevance (1/0) is used.

    Returns:
        DCG@K score.
    """
    relevant_set = set(relevant_ids)
    dcg = 0.0
    for i, doc_id in enumerate(retrieved_ids[:k], start=1):
        if relevance_scores is not None:
            rel = relevance_scores.get(doc_id, 0.0)
        else:
            rel = 1.0 if doc_id in relevant_set else 0.0
        dcg += rel / math.log2(i + 1)
    return dcg


def ndcg_at_k(
    retrieved_ids: List[str],
    relevant_ids: List[str],
    k: int,
    relevance_scores: Optional[Dict[str, float]] = None,
) -> float:
    """
    Compute Normalised Discounted Cumulative Gain at K (NDCG@K).

    NDCG@K = DCG@K / IDCG@K
    where IDCG@K is the ideal (best possible) DCG@K.

    Args:
        retrieved_ids   : Ordered list of retrieved doc IDs.
        relevant_ids    : List of relevant doc IDs.
        k               : Cutoff rank.
        relevance_scores: Optional graded relevance scores.

    Returns:
        NDCG@K in [0, 1].
    """
    actual_dcg = dcg_at_k(retrieved_ids, relevant_ids, k, relevance_scores)

    # Ideal ranking: sort relevant docs by relevance score
    if relevance_scores is not None:
        ideal_ranking = sorted(
            [d for d in relevant_ids if d in relevance_scores],
            key=lambda d: relevance_scores.get(d, 0.0),
            reverse=True,
        )
    else:
        ideal_ranking = list(relevant_ids)[:k]

    ideal_dcg = dcg_at_k(ideal_ranking, relevant_ids, k, relevance_scores)

    if ideal_dcg == 0.0:
        return 0.0
    return round(min(1.0, actual_dcg / ideal_dcg), 4)


def precision_at_k(
    retrieved_ids: List[str],
    relevant_ids: List[str],
    k: int,
) -> float:
    """
    Compute Precision@K: fraction of top-K retrieved docs that are relevant.

    P@K = |{relevant} ∩ {top-K retrieved}| / K
    """
    relevant_set = set(relevant_ids)
    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id in relevant_set)
    return round(hits / len(top_k), 4)


def recall_at_k(
    retrieved_ids: List[str],
    relevant_ids: List[str],
    k: int,
) -> float:
    """
    Compute Recall@K: fraction of relevant docs that appear in top-K retrieved.

    R@K = |{relevant} ∩ {top-K retrieved}| / |relevant|
    """
    if not relevant_ids:
        return 0.0
    relevant_set = set(relevant_ids)
    top_k = retrieved_ids[:k]
    hits = sum(1 for doc_id in top_k if doc_id in relevant_set)
    return round(hits / len(relevant_set), 4)


def retrieval_f1_at_k(
    retrieved_ids: List[str],
    relevant_ids: List[str],
    k: int,
) -> float:
    """
    Compute Retrieval F1@K = 2 * P@K * R@K / (P@K + R@K) for a single query.
    """
    p = precision_at_k(retrieved_ids, relevant_ids, k)
    r = recall_at_k(retrieved_ids, relevant_ids, k)
    if p + r == 0.0:
        return 0.0
    return round((2.0 * p * r) / (p + r), 4)


def hit_rate_at_k(
    retrieved_ids: List[str],
    relevant_ids: List[str],
    k: int,
) -> float:
    """
    Compute Hit Rate@K (HR@K): 1.0 if any relevant doc is in top-K, else 0.0.
    """
    relevant_set = set(relevant_ids)
    return 1.0 if any(doc_id in relevant_set for doc_id in retrieved_ids[:k]) else 0.0


# ---------------------------------------------------------------------------
# ARGMT-Specific Metrics
# ---------------------------------------------------------------------------


def score_correlation(
    adaptive_scores: List[float],
    feedback_signals: List[float],  # e.g., 1.0=confirm, -0.5=correct, 0=ignore
    method: str = "pearson",
) -> float:
    """
    Compute correlation between adaptive relevance scores and user feedback signals.

    Measures how well the adaptive scoring predicts user satisfaction.
    A high correlation indicates the scoring weights are well-calibrated.

    Args:
        adaptive_scores  : List of final_score values from AdaptiveRelevanceScorer.
        feedback_signals : Corresponding feedback values (+1=confirm, -1=correct, 0=ignore).
        method           : 'pearson' or 'spearman'.

    Returns:
        Correlation coefficient in [-1, 1]. Returns 0.0 on insufficient data.
    """
    if len(adaptive_scores) < 3 or len(feedback_signals) < 3:
        return 0.0

    if len(adaptive_scores) != len(feedback_signals):
        logger.warning("[Metrics] score_correlation: lists must be same length")
        return 0.0

    try:
        if method == "pearson":
            return _pearson(adaptive_scores, feedback_signals)
        elif method == "spearman":
            return _spearman(adaptive_scores, feedback_signals)
        else:
            raise ValueError(f"Unknown method: {method}")
    except Exception as exc:
        logger.error(f"[Metrics] score_correlation error: {exc}")
        return 0.0


def consolidation_efficiency(
    promoted_count: int,
    expired_count: int,
    merged_count: int,
    total_stm_entries: int,
) -> Dict[str, float]:
    """
    Compute consolidation efficiency metrics.

    Args:
        promoted_count   : STM entries promoted to LTM.
        expired_count    : LTM entries deleted as stale.
        merged_count     : Near-duplicate pairs merged.
        total_stm_entries: Total STM entries considered for promotion.

    Returns:
        Dict with promotion_rate, expiry_rate, merge_impact.
    """
    promotion_rate = promoted_count / max(total_stm_entries, 1)
    total_changes = promoted_count + expired_count + merged_count

    return {
        "promotion_rate": round(promotion_rate, 4),
        "promoted": promoted_count,
        "expired": expired_count,
        "merged": merged_count,
        "total_changes": total_changes,
    }


def importance_drift(
    initial_scores: List[float],
    final_scores: List[float],
) -> Dict[str, float]:
    """
    Measure how much importance scores have changed over time.

    Args:
        initial_scores: importance_score values at time T0.
        final_scores  : importance_score values at time T1.

    Returns:
        mean_drift, std_drift, positive_drift_count, negative_drift_count.
    """
    if len(initial_scores) != len(final_scores) or not initial_scores:
        return {"mean_drift": 0.0, "std_drift": 0.0, "positive": 0, "negative": 0}

    drifts = [f - i for f, i in zip(final_scores, initial_scores)]
    mean_d = sum(drifts) / len(drifts)
    std_d = math.sqrt(sum((d - mean_d) ** 2 for d in drifts) / len(drifts))

    return {
        "mean_drift": round(mean_d, 4),
        "std_drift": round(std_d, 4),
        "positive": sum(1 for d in drifts if d > 0),
        "negative": sum(1 for d in drifts if d < 0),
        "unchanged": sum(1 for d in drifts if d == 0),
    }


# ---------------------------------------------------------------------------
# ARGMTEvaluator — Convenience Class
# ---------------------------------------------------------------------------


class ARGMTEvaluator:
    """
    Unified evaluator for ARGMT retrieval quality and memory learning.

    Usage::

        evaluator = ARGMTEvaluator()

        # Batch evaluation across multiple queries
        metrics = evaluator.evaluate_retrieval(
            retrieved_ids=[["d1", "d2", "d3"], ["d4", "d1"]],
            relevant_ids=[["d2"], ["d1", "d4"]],
            k=3,
        )
    """

    def evaluate_retrieval(
        self,
        retrieved_ids: List[List[str]],
        relevant_ids: List[List[str]],
        k: int = 5,
        relevance_scores: Optional[List[Dict[str, float]]] = None,
    ) -> Dict[str, float]:
        """
        Compute all retrieval quality metrics for a batch of queries.

        Args:
            retrieved_ids   : List of retrieved ID lists (one per query).
            relevant_ids    : List of relevant ID lists (one per query).
            k               : Evaluation cutoff rank.
            relevance_scores: Optional per-query graded relevance dicts.

        Returns:
            Dict with mrr, ndcg@k, precision@k, recall@k, hit@k (all averaged).
        """
        if not retrieved_ids or not relevant_ids:
            return self._empty_metrics(k)

        mrr = mean_reciprocal_rank(retrieved_ids, relevant_ids)

        ndcgs, precisions, recalls, f1s, hits = [], [], [], [], []

        for i, (retrieved, relevant) in enumerate(zip(retrieved_ids, relevant_ids)):
            rel_scores = relevance_scores[i] if relevance_scores else None
            ndcgs.append(ndcg_at_k(retrieved, relevant, k, rel_scores))
            p = precision_at_k(retrieved, relevant, k)
            r = recall_at_k(retrieved, relevant, k)
            precisions.append(p)
            recalls.append(r)
            f1s.append(round((2.0 * p * r) / (p + r), 4) if (p + r) > 0 else 0.0)
            hits.append(hit_rate_at_k(retrieved, relevant, k))

        n = len(ndcgs)
        return {
            "mrr": mrr,
            f"ndcg@{k}": round(sum(ndcgs) / n, 4),
            f"precision@{k}": round(sum(precisions) / n, 4),
            f"recall@{k}": round(sum(recalls) / n, 4),
            f"f1@{k}": round(sum(f1s) / n, 4),
            f"hit@{k}": round(sum(hits) / n, 4),
            "num_queries": n,
        }

    def compare_adaptive_vs_baseline(
        self,
        adaptive_retrieved: List[List[str]],
        baseline_retrieved: List[List[str]],
        relevant_ids: List[List[str]],
        k: int = 5,
    ) -> Dict[str, Dict[str, float]]:
        """
        Side-by-side comparison of Adaptive Scoring vs raw cosine similarity.

        Args:
            adaptive_retrieved : Retrieved IDs using ARGMT adaptive scorer.
            baseline_retrieved : Retrieved IDs using raw cosine similarity.
            relevant_ids       : Ground-truth relevant doc IDs.
            k                  : Evaluation cutoff.

        Returns:
            Dict with 'adaptive' and 'baseline' metric dicts, plus 'delta'.
        """
        adaptive_metrics = self.evaluate_retrieval(adaptive_retrieved, relevant_ids, k)
        baseline_metrics = self.evaluate_retrieval(baseline_retrieved, relevant_ids, k)

        delta = {
            key: round(adaptive_metrics.get(key, 0) - baseline_metrics.get(key, 0), 4)
            for key in adaptive_metrics
            if isinstance(adaptive_metrics[key], float)
        }

        return {
            "adaptive": adaptive_metrics,
            "baseline": baseline_metrics,
            "delta": delta,
        }

    def _empty_metrics(self, k: int) -> Dict[str, float]:
        return {
            "mrr": 0.0,
            f"ndcg@{k}": 0.0,
            f"precision@{k}": 0.0,
            f"recall@{k}": 0.0,
            f"f1@{k}": 0.0,
            f"hit@{k}": 0.0,
            "num_queries": 0,
        }


# ---------------------------------------------------------------------------
# Internal: Statistical helpers
# ---------------------------------------------------------------------------


def _pearson(x: List[float], y: List[float]) -> float:
    """Compute Pearson correlation coefficient."""
    n = len(x)
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    cov = sum((xi - mean_x) * (yi - mean_y) for xi, yi in zip(x, y))
    std_x = math.sqrt(sum((xi - mean_x) ** 2 for xi in x))
    std_y = math.sqrt(sum((yi - mean_y) ** 2 for yi in y))
    if std_x == 0 or std_y == 0:
        return 0.0
    return round(cov / (std_x * std_y), 4)


def _rank(lst: List[float]) -> List[float]:
    """Compute ranks (1-indexed) for a list of values."""
    sorted_vals = sorted(enumerate(lst), key=lambda x: x[1])
    ranks = [0.0] * len(lst)
    for rank, (idx, _) in enumerate(sorted_vals, start=1):
        ranks[idx] = float(rank)
    return ranks


def _spearman(x: List[float], y: List[float]) -> float:
    """Compute Spearman rank correlation coefficient."""
    rx = _rank(x)
    ry = _rank(y)
    return _pearson(rx, ry)

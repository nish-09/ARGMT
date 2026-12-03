"""
QA Answer, Retrieval, and Faithfulness Metrics.

Strictly separates:
1. Answer-level metrics (official HotpotQA normalization, EM, Token F1/P/R).
2. Retrieval-level metrics (Precision@k, Recall@k, Retrieval F1@k, Sup-Fact EM)
   over unique document/title IDs.
3. Faithfulness / Hallucination metrics (documented lexical + entity/number
   grounding against retrieved context).
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)

_STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "if", "while", "of", "at", "by",
    "for", "with", "about", "against", "between", "into", "through", "during",
    "before", "after", "above", "below", "to", "from", "up", "down", "in",
    "out", "on", "off", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such", "no", "nor",
    "not", "only", "own", "same", "so", "than", "too", "very", "s", "t",
    "can", "will", "just", "don", "should", "now", "is", "are", "was",
    "were", "be", "been", "being", "have", "has", "had", "do", "does",
    "did", "would", "could", "it", "its", "they", "them", "their", "this",
    "that", "these", "those", "he", "she", "him", "her", "his", "as",
}

_ABSTENTION_PATTERNS = (
    "i don't know",
    "i do not know",
    "cannot determine",
    "not enough information",
    "not mentioned in the context",
    "no information provided",
    "insufficient context",
)


# ---------------------------------------------------------------------------
# 1. Official HotpotQA Answer Normalization & Metrics
# ---------------------------------------------------------------------------


def normalize_answer(s: str) -> str:
    """Official HotpotQA text normalization: lower, strip punct/articles/ws."""

    def remove_articles(text: str) -> str:
        return _ARTICLES_RE.sub(" ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text: str) -> str:
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def exact_match_score(prediction: str, ground_truth: str) -> float:
    """Return 1.0 if normalized prediction matches ground truth, else 0.0."""
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))


def answer_token_metrics(
    prediction: str, ground_truth: str
) -> Tuple[float, float, float]:
    """
    Compute official HotpotQA token-level (f1, precision, recall).

    Matches official HotpotQA behavior for special tokens ``yes``, ``no``,
    and ``noanswer``: if either normalized string is one of these and they
    do not match, return ``(0.0, 0.0, 0.0)``.
    """
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    zero_metric = (0.0, 0.0, 0.0)
    special = {"yes", "no", "noanswer"}
    if (
        normalized_prediction in special or normalized_ground_truth in special
    ) and normalized_prediction != normalized_ground_truth:
        return zero_metric

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return zero_metric

    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    f1 = (2.0 * precision * recall) / (precision + recall)
    return f1, precision, recall


def f1_score(prediction: str, ground_truth: str) -> float:
    """Return token-level F1 score (official HotpotQA)."""
    return answer_token_metrics(prediction, ground_truth)[0]


def best_answer_over_ground_truths(
    prediction: str, ground_truths: Sequence[str]
) -> Dict[str, float]:
    """Take max EM and max token F1/P/R over a list of valid gold answers."""
    if not ground_truths:
        return {"em": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}

    best_em = 0.0
    best_f1 = -1.0
    best_p = 0.0
    best_r = 0.0
    for gt in ground_truths:
        em = exact_match_score(prediction, gt)
        f1, p, r = answer_token_metrics(prediction, gt)
        if em > best_em:
            best_em = em
        if f1 > best_f1:
            best_f1, best_p, best_r = f1, p, r
    return {
        "em": best_em,
        "f1": max(0.0, best_f1),
        "precision": best_p,
        "recall": best_r,
    }


# ---------------------------------------------------------------------------
# 2. Retrieval-Level Metrics (Supporting Facts / Document IDs)
# ---------------------------------------------------------------------------


def deduplicate_preserve_order(ids: Iterable[str]) -> List[str]:
    """Deduplicate retrieved document/title IDs while preserving rank order."""
    seen: Set[str] = set()
    out: List[str] = []
    for item in ids:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def retrieval_metrics_single(
    retrieved_ids: Sequence[str],
    gold_ids: Sequence[str],
    k: Optional[int] = None,
) -> Dict[str, float]:
    """
    Compute per-query retrieval Precision@k, Recall@k, Retrieval F1@k, and Sup-EM.

    Note: ``retrieved_ids`` are deduplicated in rank order before slicing ``[:k]``
    so multiple chunks from the same supporting document do not inflate Precision@k.
    """
    unique_ret = deduplicate_preserve_order(retrieved_ids)
    if k is not None:
        unique_ret = unique_ret[:k]

    gold_set = set(gold_ids)
    if not gold_set:
        return {
            "retrieval_precision": 0.0,
            "retrieval_recall": 0.0,
            "retrieval_f1": 0.0,
            "support_em": 0.0,
            "hit": 0.0,
        }

    ret_set = set(unique_ret)
    hits = len(ret_set & gold_set)
    precision = hits / len(unique_ret) if unique_ret else 0.0
    recall = hits / len(gold_set)
    f1 = (
        (2.0 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    support_em = 1.0 if gold_set.issubset(ret_set) else 0.0
    hit = 1.0 if hits > 0 else 0.0

    return {
        "retrieval_precision": precision,
        "retrieval_recall": recall,
        "retrieval_f1": f1,
        "support_em": support_em,
        "hit": hit,
    }


# ---------------------------------------------------------------------------
# 3. Faithfulness / Hallucination Proxy (Documented Lexical + Entity Grounding)
# ---------------------------------------------------------------------------


def _extract_content_tokens(text: str) -> List[str]:
    norm = normalize_answer(text)
    return [t for t in norm.split() if t and t not in _STOPWORDS]


def _extract_entities_and_numbers(text: str) -> Set[str]:
    """Extract capitalized multi-word spans and numeric strings as proxy claims."""
    spans = re.findall(r"\b[A-Z][a-zA-Z0-9-]*(?:\s+[A-Z][a-zA-Z0-9-]*)*\b", text)
    nums = re.findall(r"\b\d+(?:[.,]\d+)?\b", text)
    out: Set[str] = set()
    for s in spans:
        norm = normalize_answer(s)
        if norm and norm not in _STOPWORDS:
            out.add(norm)
    for n in nums:
        out.add(n)
    return out


def is_abstention(answer: str) -> bool:
    low = answer.lower().strip()
    if not low:
        return True
    return any(pat in low for pat in _ABSTENTION_PATTERNS)


def compute_faithfulness(
    answer: str,
    context_text: str,
    question: str = "",
    hallucination_threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Compute lexical & entity grounding faithfulness of an answer vs retrieved context.

    Returns:
        token_grounding   : fraction of answer content tokens present in context+question.
        entity_grounding  : fraction of answer entities/numbers present in context+question.
        faithfulness_score: 0.5*token_grounding + 0.5*entity_grounding (or token_grounding
                            when no entities/numbers appear in the answer).
        hallucinated      : 1.0 if not abstaining and faithfulness_score < threshold else 0.0.
        abstained         : 1.0 if answer abstains or is empty, else 0.0.
    """
    abstained = 1.0 if is_abstention(answer) else 0.0
    if abstained:
        return {
            "token_grounding": 1.0,
            "entity_grounding": 1.0,
            "faithfulness_score": 1.0,
            "hallucinated": 0.0,
            "abstained": 1.0,
        }

    reference = f"{context_text}\n{question}"
    ref_norm = normalize_answer(reference)
    ref_tokens = set(_extract_content_tokens(reference))

    ans_tokens = _extract_content_tokens(answer)
    if not ans_tokens:
        # Very short yes/no or single-article answers
        ans_norm = normalize_answer(answer)
        tok_g = 1.0 if (ans_norm in {"yes", "no"} or ans_norm in ref_norm) else 0.0
    else:
        tok_g = sum(1 for t in ans_tokens if t in ref_tokens) / len(ans_tokens)

    ans_entities = _extract_entities_and_numbers(answer)
    if ans_entities:
        ent_g = sum(1 for e in ans_entities if e in ref_norm) / len(ans_entities)
        faithfulness = 0.5 * tok_g + 0.5 * ent_g
    else:
        ent_g = tok_g
        faithfulness = tok_g

    hallucinated = 1.0 if faithfulness < hallucination_threshold else 0.0
    return {
        "token_grounding": round(tok_g, 4),
        "entity_grounding": round(ent_g, 4),
        "faithfulness_score": round(faithfulness, 4),
        "hallucinated": hallucinated,
        "abstained": 0.0,
    }


def aggregate_qa_records(records: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Aggregate per-example metric dicts by computing exact arithmetic means."""
    if not records:
        return {}
    keys = [k for k, v in records[0].items() if isinstance(v, (int, float))]
    agg: Dict[str, float] = {"n": float(len(records))}
    for k in keys:
        vals = [float(r[k]) for r in records if k in r]
        if vals:
            agg[k] = round(sum(vals) / len(vals), 4)
    return agg

"""
Dynamic Retrieval Depth Controller — ARGMT Module.

Replaces the static ``top_k`` configuration with intent-aware, complexity-scaled
retrieval depth. The controller predicts the optimal number of candidates to fetch
based on:

    1. **Intent type** — factual queries need fewer results than research queries.
    2. **Query complexity** — longer, more complex queries warrant deeper retrieval.
    3. **Memory need confidence** — high confidence in memory need = deeper search.

Depth Table (defaults, all overridable via environment variables)
-----------------------------------------------------------------
    simple_reasoning / creative      →  Top 3
    conversation_continuation        →  Top 5
    factual_recall                   →  Top 8
    project_continuation / doc_qa    →  Top 12
    unknown / clarification          →  Top 20

The final ``mmr_k`` is derived as: ``ceil(top_k × mmr_fraction)``.

Usage::

    controller = DynamicDepthController()
    depth = controller.get_depth(processed_query)
    print(depth.top_k, depth.mmr_k, depth.rationale)
"""

from __future__ import annotations

import math
from typing import Dict

from memory_system.config.models import IntentType, ProcessedQuery, RetrievalDepth
from memory_system.config.observability import get_logger
from memory_system.config.settings import get_settings

logger = get_logger(__name__)


# Intent → base top-k mapping key names in RetrievalDepthConfig
_INTENT_TO_CONFIG_KEY: Dict[IntentType, str] = {
    IntentType.SIMPLE_REASONING: "simple_k",
    IntentType.CREATIVE: "simple_k",
    IntentType.CONVERSATION_CONTINUATION: "conversation_k",
    IntentType.FACTUAL_RECALL: "factual_k",
    IntentType.PROJECT_CONTINUATION: "project_k",
    IntentType.DOCUMENT_QA: "project_k",
    IntentType.CLARIFICATION: "research_k",
    IntentType.UNKNOWN: "research_k",
}


def _estimate_query_complexity(query: str, entities: list) -> float:
    """
    Estimate query complexity as a float in [0, 1].

    Heuristics:
    - Word count:  >20 words → high complexity.
    - Entity count: many entities → more context needed.
    - Conjunctions / special words → compound query.
    """
    words = query.split()
    word_count = len(words)
    entity_count = len(entities)

    # Word count score (0→0.0, 5→0.1, 10→0.3, 20→0.6, 30→1.0)
    word_score = min(1.0, word_count / 30.0)

    # Entity density score
    entity_score = min(1.0, entity_count / 5.0)

    # Compound query markers
    compound_markers = {"and", "or", "but", "also", "additionally", "furthermore",
                        "compare", "contrast", "difference", "relationship", "how", "why"}
    compound_count = sum(1 for w in words if w.lower() in compound_markers)
    compound_score = min(1.0, compound_count / 3.0)

    # Weighted combination
    complexity = 0.5 * word_score + 0.3 * entity_score + 0.2 * compound_score
    return round(min(1.0, complexity), 3)


class DynamicDepthController:
    """
    Predicts the optimal retrieval depth (top_k + mmr_k) for a given query.

    Reads defaults from ``RetrievalDepthConfig`` (settings.retrieval_depth.*).

    Usage::

        controller = DynamicDepthController()
        depth = controller.get_depth(processed_query)
        # Use depth.top_k for LTM search and depth.mmr_k for MMR reranking
    """

    def __init__(self) -> None:
        self._cfg = get_settings().retrieval_depth
        logger.info("[DepthController] DynamicDepthController initialised")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_depth(self, processed_query: ProcessedQuery) -> RetrievalDepth:
        """
        Determine optimal retrieval depth for the given processed query.

        Args:
            processed_query: Output of the Query Processor.

        Returns:
            RetrievalDepth with top_k, mmr_k, rationale, and complexity_score.
        """
        intent = processed_query.intent
        confidence = processed_query.confidence
        entities = processed_query.entities
        query = processed_query.rewritten_query

        # 1. Get base top-k from intent mapping
        config_key = _INTENT_TO_CONFIG_KEY.get(intent, "research_k")
        base_k: int = getattr(self._cfg, config_key)

        # 2. Estimate query complexity
        complexity = _estimate_query_complexity(query, entities)

        # 3. Complexity boost (adds up to complexity_boost extra candidates)
        complexity_addition = round(complexity * self._cfg.complexity_boost)

        # 4. Confidence scaling: low confidence → retrieve more to be safe
        confidence_multiplier = 1.0 + max(0.0, (1.0 - confidence) * 0.5)

        # 5. Final top_k
        raw_top_k = (base_k + complexity_addition) * confidence_multiplier
        top_k = max(3, min(30, round(raw_top_k)))  # Hard clamp [3, 30]

        # 6. MMR final-k
        mmr_k = max(1, math.ceil(top_k * self._cfg.mmr_fraction))

        # 7. Human-readable rationale
        rationale = (
            f"Intent='{intent.value}' base_k={base_k} "
            f"complexity={complexity:.2f}(+{complexity_addition}) "
            f"confidence={confidence:.2f}(×{confidence_multiplier:.2f}) "
            f"→ top_k={top_k} mmr_k={mmr_k}"
        )

        logger.debug(f"[DepthController] {rationale}")

        return RetrievalDepth(
            top_k=top_k,
            mmr_k=mmr_k,
            rationale=rationale,
            intent_used=intent,
            complexity_score=complexity,
        )

    def get_depth_simple(self, intent: IntentType) -> RetrievalDepth:
        """
        Get depth for a simple intent without query analysis.
        Useful for testing or direct use without a ProcessedQuery.
        """
        config_key = _INTENT_TO_CONFIG_KEY.get(intent, "research_k")
        base_k: int = getattr(self._cfg, config_key)
        mmr_k = max(1, math.ceil(base_k * self._cfg.mmr_fraction))

        return RetrievalDepth(
            top_k=base_k,
            mmr_k=mmr_k,
            rationale=f"Simple lookup: intent='{intent.value}' → top_k={base_k}",
            intent_used=intent,
            complexity_score=0.0,
        )

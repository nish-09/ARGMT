"""
Memory Router — dynamically selects memory sources based on processed query.

Routing Rules
-------------
| Intent                  | Short-Term | ChromaDB | External Docs |
|-------------------------|-----------|----------|---------------|
| factual_recall          |           |    ✓     |               |
| conversation_continuation|    ✓     |          |               |
| project_continuation    |    ✓      |    ✓     |               |
| document_qa             |           |    ✓     |      ✓        |
| simple_reasoning        |   (skip)  |  (skip)  |    (skip)     |
| creative / unknown      |    ✓      |    ✓     |               |
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set

from memory_system.config.models import IntentType, MemorySource, ProcessedQuery
from memory_system.config.observability import get_logger

logger = get_logger(__name__)

_DEFAULT_ROUTER_CONFIG = Path("configs/router_default.json")


@dataclass
class RoutingDecision:
    """Result of the memory router."""

    use_short_term: bool = False
    use_long_term: bool = False
    use_external_docs: bool = False
    sources: List[MemorySource] = field(default_factory=list)
    skip_retrieval: bool = False
    reasoning: str = ""
    p_retrieve: float = 1.0
    mode: str = "rule"

    @classmethod
    def skip(
        cls,
        reason: str = "Simple reasoning detected",
        p_retrieve: float = 0.0,
        mode: str = "rule",
    ) -> "RoutingDecision":
        return cls(
            skip_retrieval=True,
            sources=[MemorySource.NONE],
            reasoning=reason,
            p_retrieve=p_retrieve,
            mode=mode,
        )


_ROUTING_TABLE: dict = {
    IntentType.FACTUAL_RECALL: {
        "short_term": False,
        "long_term": True,
        "external": False,
    },
    IntentType.CONVERSATION_CONTINUATION: {
        "short_term": True,
        "long_term": False,
        "external": False,
    },
    IntentType.PROJECT_CONTINUATION: {
        "short_term": True,
        "long_term": True,
        "external": False,
    },
    IntentType.DOCUMENT_QA: {
        "short_term": False,
        "long_term": True,
        "external": True,
    },
    IntentType.SIMPLE_REASONING: {
        "short_term": False,
        "long_term": False,
        "external": False,
    },
    IntentType.CREATIVE: {
        "short_term": True,
        "long_term": True,
        "external": False,
    },
    IntentType.CLARIFICATION: {
        "short_term": True,
        "long_term": False,
        "external": False,
    },
    IntentType.UNKNOWN: {
        "short_term": True,
        "long_term": True,
        "external": False,
    },
}


class MemoryRouter:
    """
    Routes a processed query to the appropriate memory sources.

    Modes:
    - ``rule``     : deterministic intent lookup table (legacy/ablation baseline).
    - ``adaptive`` : learned logistic classifier predicting P(retrieve | query)
                     with configurable threshold ``tau_skip``.
    - ``always``   : always retrieve from LTM (baseline).
    - ``never``    : never retrieve (parametric-only baseline).
    """

    def __init__(
        self,
        mode: str = "rule",
        config_path: Optional[str | Path] = None,
        threshold: Optional[float] = None,
        embed_fn=None,
    ) -> None:
        self.mode = mode
        self._threshold = threshold
        self._embed_fn = embed_fn
        self._learned = None

        if mode == "adaptive":
            cfg_file = Path(config_path) if config_path else _DEFAULT_ROUTER_CONFIG
            if cfg_file.exists():
                from memory_system.memory_router.learned_router import AdaptiveLogisticRouter

                self._learned = AdaptiveLogisticRouter.load(cfg_file)
                if self._threshold is not None:
                    self._learned.threshold = float(self._threshold)
                logger.info(
                    f"[router] Loaded adaptive router from '{cfg_file}' "
                    f"(threshold={self._learned.threshold:.2f})"
                )
            else:
                logger.warning(
                    f"[router] Adaptive config '{cfg_file}' not found; falling back to rule mode"
                )
                self.mode = "rule"

    def route(
        self,
        processed_query: ProcessedQuery,
        query_embedding: Optional[List[float]] = None,
    ) -> RoutingDecision:
        if self.mode == "never":
            return RoutingDecision.skip(
                "Router mode='never' (parametric baseline)", p_retrieve=0.0, mode="never"
            )

        if self.mode == "always":
            use_stm = bool(processed_query.conversation_references)
            sources = [MemorySource.LONG_TERM]
            if use_stm:
                sources.insert(0, MemorySource.SHORT_TERM)
            return RoutingDecision(
                use_short_term=use_stm,
                use_long_term=True,
                use_external_docs=False,
                sources=sources,
                skip_retrieval=False,
                reasoning="Router mode='always' -> LTM=True",
                p_retrieve=1.0,
                mode="always",
            )

        if self.mode == "adaptive" and self._learned is not None:
            q_emb = query_embedding
            if q_emb is None and self._learned.use_embeddings and self._embed_fn is not None:
                q_emb = self._embed_fn(processed_query.original_query)
            should_ret, p_ret = self._learned.should_retrieve(
                processed_query, query_embedding=q_emb, threshold=self._threshold
            )
            processed_query.confidence = round(p_ret, 4)
            if not should_ret:
                tau = self._threshold if self._threshold is not None else self._learned.threshold
                decision = RoutingDecision.skip(
                    f"Adaptive router skipped: p_retrieve={p_ret:.3f} < tau={tau:.2f}",
                    p_retrieve=p_ret,
                    mode="adaptive",
                )
                logger.info(f"[router] skip_retrieval | {decision.reasoning}")
                return decision

            use_stm = bool(processed_query.conversation_references) or (
                processed_query.intent
                in {IntentType.CONVERSATION_CONTINUATION, IntentType.PROJECT_CONTINUATION}
            )
            sources = [MemorySource.LONG_TERM]
            if use_stm:
                sources.insert(0, MemorySource.SHORT_TERM)
            tau = self._threshold if self._threshold is not None else self._learned.threshold
            decision = RoutingDecision(
                use_short_term=use_stm,
                use_long_term=True,
                use_external_docs=processed_query.intent == IntentType.DOCUMENT_QA,
                sources=sources,
                skip_retrieval=False,
                reasoning=(
                    f"Adaptive router retrieve: p_retrieve={p_ret:.3f} >= tau={tau:.2f} "
                    f"(STM={use_stm}, LTM=True)"
                ),
                p_retrieve=p_ret,
                mode="adaptive",
            )
            logger.info(f"[router] {decision.reasoning}")
            return decision

        intent = processed_query.intent

        # Short-circuit if no memory needed
        if not processed_query.requires_memory:
            decision = RoutingDecision.skip(
                f"No memory required for intent='{intent.value}'",
                p_retrieve=0.0,
                mode="rule",
            )
            logger.info(f"[router] skip_retrieval | {decision.reasoning}")
            return decision

        row = _ROUTING_TABLE.get(intent, _ROUTING_TABLE[IntentType.UNKNOWN])

        use_short_term = row["short_term"]
        use_long_term = row["long_term"]
        use_external = row["external"]

        # Also use short-term if there are coreferences — need conversation context
        if processed_query.conversation_references:
            use_short_term = True

        sources: List[MemorySource] = []
        if use_short_term:
            sources.append(MemorySource.SHORT_TERM)
        if use_long_term:
            sources.append(MemorySource.LONG_TERM)
        if use_external:
            sources.append(MemorySource.EXTERNAL_DOC)

        if not sources:
            return RoutingDecision.skip("No applicable memory sources for intent", p_retrieve=0.0, mode="rule")

        decision = RoutingDecision(
            use_short_term=use_short_term,
            use_long_term=use_long_term,
            use_external_docs=use_external,
            sources=sources,
            skip_retrieval=False,
            reasoning=(
                f"Intent '{intent.value}' → "
                f"STM={use_short_term}, LTM={use_long_term}, ExtDoc={use_external}"
            ),
            p_retrieve=1.0,
            mode="rule",
        )

        logger.info(f"[router] {decision.reasoning}")
        return decision

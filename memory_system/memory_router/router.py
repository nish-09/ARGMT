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
from typing import List, Set

from memory_system.config.models import IntentType, MemorySource, ProcessedQuery
from memory_system.config.observability import get_logger

logger = get_logger(__name__)


@dataclass
class RoutingDecision:
    """Result of the memory router."""

    use_short_term: bool = False
    use_long_term: bool = False
    use_external_docs: bool = False
    sources: List[MemorySource] = field(default_factory=list)
    skip_retrieval: bool = False
    reasoning: str = ""

    @classmethod
    def skip(cls, reason: str = "Simple reasoning detected") -> "RoutingDecision":
        return cls(skip_retrieval=True, sources=[MemorySource.NONE], reasoning=reason)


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

    Usage::

        router = MemoryRouter()
        decision = router.route(processed_query)
    """

    def route(self, processed_query: ProcessedQuery) -> RoutingDecision:
        intent = processed_query.intent

        # Short-circuit if no memory needed
        if not processed_query.requires_memory:
            decision = RoutingDecision.skip(
                f"No memory required for intent='{intent.value}'"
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
            return RoutingDecision.skip("No applicable memory sources for intent")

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
        )

        logger.info(f"[router] {decision.reasoning}")
        return decision

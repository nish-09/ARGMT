"""
ARGMT Consolidation Package.

Implements human-like memory consolidation:
    Short-Term Memory → Consolidation Engine → Long-Term Memory

Consolidation rules:
    * Frequently accessed STM entries are promoted to LTM.
    * Low-value, stale LTM entries are expired and deleted.
    * Near-duplicate LTM memories are merged.
    * Retrieval events boost importance_score and access_frequency.
"""

from memory_system.consolidation.engine import ConsolidationEngine

__all__ = ["ConsolidationEngine"]

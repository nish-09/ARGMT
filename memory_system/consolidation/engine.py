"""
Memory Consolidation Engine — ARGMT Module.

Implements human-like memory consolidation: the process of moving important
short-term experiences into stable long-term memory, and pruning stale or
redundant long-term entries.

Consolidation Rules
-------------------
1. **Promotion** (STM → LTM):
   STM conversation entries that have been accessed ``promotion_access_threshold``
   times OR have ``importance_score >= promotion_importance_threshold`` are
   promoted to LTM as ``MemoryType.CONVERSATION_SUMMARY``.

2. **Expiry** (LTM deletion):
   LTM entries with ``importance_score < expiry_importance_threshold`` AND
   ``last_accessed > expiry_days_threshold days ago`` are soft-deleted.

3. **Deduplication / Merge** (LTM → LTM):
   Pairs of LTM documents with embedding cosine similarity > ``dedup_similarity_threshold``
   are detected and the lower-importance entry is deleted (or merged into the
   higher-importance entry with a combined content prefix).

4. **Retrieval Boost**:
   Every successful retrieval of an LTM document triggers a small
   ``importance_score`` boost and increments ``access_frequency``.
   This is called externally by the Retriever (not on a schedule).

Scheduling
----------
The engine runs when explicitly called via ``maybe_consolidate(turn_count)``
which checks if the consolidation interval has elapsed, or via the API endpoint
``POST /api/memory/consolidate`` for forced runs.

Usage::

    engine = ConsolidationEngine(stm=stm, ltm=ltm)

    # Called after every response — runs only if interval reached
    result = engine.maybe_consolidate(session_id="abc", turn_count=10)

    # Called after every retrieval — boosts importance for retrieved chunks
    engine.boost_retrieved(chunk_ids=["id1", "id2"])

    # Force a full consolidation run
    result = engine.run(session_id="abc")
"""

from __future__ import annotations

import time
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np

from memory_system.config.models import (
    ConsolidationResult,
    MemoryDocument,
    MemorySource,
    MemoryType,
    RetrievedChunk,
)
from memory_system.config.observability import get_logger
from memory_system.config.settings import get_settings
from memory_system.memory.long_term import LongTermMemory
from memory_system.memory.short_term import ShortTermMemory

logger = get_logger(__name__)


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Cosine similarity between two embedding vectors."""
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


class ConsolidationEngine:
    """
    Orchestrates all memory consolidation operations.

    Injected dependencies:
        stm : ShortTermMemory — source for promotion candidates.
        ltm : LongTermMemory  — target for promotions; source for expiry/dedup.
    """

    def __init__(
        self,
        stm: ShortTermMemory,
        ltm: LongTermMemory,
        embed_fn=None,
    ) -> None:
        self._stm = stm
        self._ltm = ltm
        self._embed = embed_fn  # Optional: required for deduplication
        self._cfg = get_settings().consolidation
        self._argmt_cfg = get_settings().argmt
        self._turn_counter: Dict[str, int] = {}  # session_id → turn count at last run
        self._total_runs: int = 0
        self._last_run: Optional[datetime] = None

        logger.info("[Consolidation] ConsolidationEngine initialised")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def maybe_consolidate(
        self, session_id: str, current_turn_count: int
    ) -> Optional[ConsolidationResult]:
        """
        Run consolidation if the configured turn interval has elapsed.

        Args:
            session_id        : Current session identifier.
            current_turn_count: Total turns in the current session.

        Returns:
            ConsolidationResult if consolidation ran, None if skipped.
        """
        if not self._cfg.enabled:
            return None

        last_run_turn = self._turn_counter.get(session_id, 0)
        turns_since_last = current_turn_count - last_run_turn

        if turns_since_last < self._cfg.consolidation_turn_interval:
            logger.debug(
                f"[Consolidation] Skipping — only {turns_since_last} turns since "
                f"last run (interval={self._cfg.consolidation_turn_interval})"
            )
            return None

        self._turn_counter[session_id] = current_turn_count
        return self.run(session_id=session_id)

    def run(self, session_id: str = "") -> ConsolidationResult:
        """
        Execute a full consolidation cycle.

        Steps (in order):
        1. Promote high-access STM entries to LTM.
        2. Expire stale low-importance LTM entries.
        3. Detect and merge near-duplicate LTM entries.

        Returns:
            ConsolidationResult with counts and timing.
        """
        start = time.perf_counter()
        logger.info(f"[Consolidation] Starting consolidation run | session='{session_id}'")

        total_before = self._ltm.count()

        promoted = self._promote_stm(session_id)
        expired = self._expire_ltm()
        merged = self._dedup_ltm()

        total_after = self._ltm.count()
        latency_ms = (time.perf_counter() - start) * 1000

        self._total_runs += 1
        self._last_run = datetime.now(tz=timezone.utc)

        result = ConsolidationResult(
            promoted_count=promoted,
            expired_count=expired,
            merged_count=merged,
            total_ltm_before=total_before,
            total_ltm_after=total_after,
            latency_ms=round(latency_ms, 2),
            details={
                "session_id": session_id,
                "total_runs": self._total_runs,
            },
        )

        logger.info(
            f"[Consolidation] Run complete | "
            f"promoted={promoted} expired={expired} merged={merged} "
            f"ltm: {total_before}→{total_after} | {latency_ms:.0f}ms"
        )
        return result

    def boost_retrieved(self, chunk_ids: List[str]) -> None:
        """
        Boost importance_score and access_frequency for recently retrieved chunks.

        Called by the Retriever after every successful LTM retrieval. This
        implements the "frequently accessed memories gain importance" rule.

        Args:
            chunk_ids: List of ChromaDB document IDs that were retrieved.
        """
        if not chunk_ids or not self._cfg.enabled:
            return

        boost = self._cfg.retrieval_importance_boost
        now_iso = datetime.now(tz=timezone.utc).isoformat()

        for doc_id in chunk_ids:
            try:
                # Fetch current metadata
                result = self._ltm._collection.get(
                    ids=[doc_id], include=["metadatas"]
                )
                if not result["ids"]:
                    continue

                meta = dict(result["metadatas"][0])

                # Update importance_score
                current_importance = float(meta.get("importance_score", "0.5"))
                new_importance = min(
                    self._argmt_cfg.max_importance_score,
                    current_importance + boost,
                )
                meta["importance_score"] = str(round(new_importance, 4))

                # Update access_frequency
                current_freq = int(float(meta.get("access_frequency", "0")))
                meta["access_frequency"] = str(current_freq + 1)

                # Update last_accessed
                meta["last_accessed"] = now_iso

                # Write back to ChromaDB
                self._ltm._collection.update(
                    ids=[doc_id],
                    metadatas=[meta],
                )

                logger.debug(
                    f"[Consolidation] Boosted id='{doc_id}' "
                    f"importance: {current_importance:.3f}→{new_importance:.3f} "
                    f"freq: {current_freq}→{current_freq + 1}"
                )

            except Exception as exc:
                logger.warning(f"[Consolidation] Boost failed for id='{doc_id}': {exc}")

    def get_stats(self) -> Dict:
        """Return engine statistics."""
        return {
            "total_runs": self._total_runs,
            "last_run": self._last_run.isoformat() if self._last_run else None,
            "enabled": self._cfg.enabled,
        }

    # ------------------------------------------------------------------
    # Internal: Promotion (STM → LTM)
    # ------------------------------------------------------------------

    def _promote_stm(self, session_id: str) -> int:
        """
        Promote high-value STM messages to LTM as CONVERSATION_SUMMARY entries.

        STM messages with ``access_frequency`` metadata >= threshold OR
        those flagged as high importance in their metadata are promoted.

        Returns: count of promoted entries.
        """
        promoted = 0
        try:
            messages = self._stm.get_all_messages(session_id)
            if not messages:
                return 0

            for msg in messages:
                meta = msg.metadata or {}
                access_freq = int(meta.get("access_frequency", "0"))
                importance = float(meta.get("importance_score", "0.5"))

                should_promote = (
                    access_freq >= self._cfg.promotion_access_threshold
                    or importance >= self._cfg.promotion_importance_threshold
                )

                if should_promote:
                    doc = MemoryDocument(
                        content=f"[{msg.role.value.upper()}]: {msg.content}",
                        memory_type=MemoryType.CONVERSATION,
                        source=f"stm_promotion:{session_id}",
                        created_at=msg.timestamp,
                        metadata={
                            "session_id": session_id,
                            "original_role": msg.role.value,
                            "promoted_at": datetime.now(tz=timezone.utc).isoformat(),
                            "access_frequency": str(access_freq),
                        },
                        importance_score=max(importance, 0.6),  # Promoted → at least 0.6
                        access_frequency=access_freq,
                    )
                    self._ltm.store(doc)
                    promoted += 1
                    logger.debug(
                        f"[Consolidation] Promoted STM msg id='{msg.id}' "
                        f"(freq={access_freq}, importance={importance:.2f})"
                    )

        except Exception as exc:
            logger.error(f"[Consolidation] STM promotion failed: {exc}")

        return promoted

    # ------------------------------------------------------------------
    # Internal: Expiry (LTM deletion)
    # ------------------------------------------------------------------

    def _expire_ltm(self) -> int:
        """
        Delete stale, low-importance LTM entries.

        An entry is expired if:
            importance_score < expiry_importance_threshold
            AND last_accessed > expiry_days_threshold days ago

        Returns: count of expired entries.
        """
        expired = 0
        expiry_cutoff = datetime.now(tz=timezone.utc) - timedelta(
            days=self._cfg.expiry_days_threshold
        )

        try:
            result = self._ltm._collection.get(
                include=["metadatas"]
            )
            if not result["ids"]:
                return 0

            for doc_id, meta in zip(result["ids"], result["metadatas"]):
                meta = meta or {}

                # Check importance threshold
                importance = float(meta.get("importance_score", "0.5"))
                if importance >= self._cfg.expiry_importance_threshold:
                    continue

                # Check last_accessed staleness
                last_accessed_str = meta.get("last_accessed") or meta.get("created_at")
                if not last_accessed_str:
                    continue

                try:
                    last_accessed = datetime.fromisoformat(
                        last_accessed_str.replace("Z", "+00:00")
                    )
                    if last_accessed.tzinfo is None:
                        last_accessed = last_accessed.replace(tzinfo=timezone.utc)
                except (ValueError, TypeError):
                    continue

                if last_accessed > expiry_cutoff:
                    continue  # Recently accessed — keep

                # Expire the entry
                self._ltm.delete(doc_id)
                expired += 1
                logger.debug(
                    f"[Consolidation] Expired id='{doc_id}' "
                    f"importance={importance:.2f} last_accessed={last_accessed_str}"
                )

        except Exception as exc:
            logger.error(f"[Consolidation] LTM expiry failed: {exc}")

        return expired

    # ------------------------------------------------------------------
    # Internal: Deduplication / Merge (LTM → LTM)
    # ------------------------------------------------------------------

    def _dedup_ltm(self) -> int:
        """
        Detect near-duplicate LTM entries and delete the lower-importance copy.

        Uses embedding cosine similarity. Pairs with similarity > threshold
        are considered duplicates. The entry with lower ``importance_score``
        is deleted.

        Returns: count of merged (deleted duplicate) entries.
        """
        if self._embed is None:
            logger.debug("[Consolidation] No embed_fn provided — skipping dedup.")
            return 0

        merged = 0
        try:
            result = self._ltm._collection.get(
                include=["embeddings", "metadatas"]
            )
            if not result["ids"] or len(result["ids"]) < 2:
                return 0

            ids = result["ids"]
            embeddings = result["embeddings"]
            metadatas = result["metadatas"]

            if embeddings is None:
                return 0

            deleted_ids = set()

            for i in range(len(ids)):
                if ids[i] in deleted_ids:
                    continue
                if embeddings[i] is None:
                    continue

                for j in range(i + 1, len(ids)):
                    if ids[j] in deleted_ids:
                        continue
                    if embeddings[j] is None:
                        continue

                    sim = _cosine_similarity(embeddings[i], embeddings[j])
                    if sim < self._cfg.dedup_similarity_threshold:
                        continue

                    # They are near-duplicates → delete the lower-importance one
                    imp_i = float((metadatas[i] or {}).get("importance_score", "0.5"))
                    imp_j = float((metadatas[j] or {}).get("importance_score", "0.5"))

                    to_delete = ids[j] if imp_i >= imp_j else ids[i]
                    self._ltm.delete(to_delete)
                    deleted_ids.add(to_delete)
                    merged += 1
                    logger.debug(
                        f"[Consolidation] Merged near-duplicate | "
                        f"kept={ids[i] if to_delete == ids[j] else ids[j]} "
                        f"deleted={to_delete} sim={sim:.3f}"
                    )
                    break  # Move on after first merge for this entry

        except Exception as exc:
            logger.error(f"[Consolidation] Dedup failed: {exc}")

        return merged

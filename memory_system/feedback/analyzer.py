"""
Feedback Analyzer & Memory Updater — ARGMT Module.

Implements feedback-based memory learning. After every response, this module:
1. Analyses the conversation to detect implicit feedback signals.
2. Updates memory ``importance_score`` in ChromaDB based on those signals.

This closes the learning loop, making ARGMT's memory evolve over time.

Feedback Signal Types
---------------------
CONFIRM  (implicit) : User continues naturally, indicating the response was correct.
CORRECT  (implicit) : User phrases like "actually...", "that's wrong...", "not quite..."
                      indicate the retrieved memory was inaccurate.
IGNORE   (implicit) : Query follows up on a completely different topic — retrieved
                      memory was not relevant.

Explicit feedback (via API POST /api/feedback) also flows through MemoryUpdater.

Importance Score Update Formula
--------------------------------
    On CONFIRM:         importance_score += alpha * confidence
    On CORRECT:         importance_score -= alpha * 0.5 * confidence
    On IGNORE:          no change (silent)
    On retrieval:       importance_score += retrieval_boost (handled by consolidation engine)

All scores are clamped to [min_importance, max_importance] from ARGMTConfig.

Usage::

    analyzer = FeedbackAnalyzer()
    updater = MemoryUpdater(ltm=ltm)

    # After a response — implicit signal detection
    signals = analyzer.analyze(
        user_query="Actually that's not right, it was 2022 not 2021",
        answer="The project started in 2021",
        retrieved_chunks=chunks,
    )
    for signal in signals:
        updater.apply(signal)

    # Explicit feedback (from API)
    from memory_system.config.models import FeedbackSignal, FeedbackSignalType
    signal = FeedbackSignal(
        session_id="abc",
        memory_id="doc123",
        signal_type=FeedbackSignalType.CONFIRM,
    )
    updater.apply(signal)
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import List, Optional

from memory_system.config.models import (
    FeedbackSignal,
    FeedbackSignalType,
    RetrievedChunk,
)
from memory_system.config.observability import get_logger
from memory_system.config.settings import get_settings
from memory_system.memory.long_term import LongTermMemory

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Implicit Signal Detection Patterns
# ---------------------------------------------------------------------------

_CORRECTION_PATTERNS = [
    re.compile(r"\bactually\b", re.IGNORECASE),
    re.compile(r"\bthat'?s\s+(?:not|wrong|incorrect|inaccurate|false)\b", re.IGNORECASE),
    re.compile(r"\bno[,.]?\s+(?:it|that|the)\b", re.IGNORECASE),
    re.compile(r"\byou'?re\s+(?:wrong|incorrect|mistaken)\b", re.IGNORECASE),
    re.compile(r"\bnot\s+(?:right|correct|accurate)\b", re.IGNORECASE),
    re.compile(r"\bI\s+(?:meant|said|asked)\b", re.IGNORECASE),
    re.compile(r"\bcorrect(?:ion)?:?\s+", re.IGNORECASE),
    re.compile(r"\bwrong[,.]?\s", re.IGNORECASE),
]

_CONFIRMATION_PATTERNS = [
    re.compile(r"\byes[,.]?\s+(?:exactly|right|correct|that'?s)\b", re.IGNORECASE),
    re.compile(r"\bthat'?s\s+(?:right|correct|it|perfect|exactly)\b", re.IGNORECASE),
    re.compile(r"\bexactly\s+(?:right|correct|what\s+I\s+(?:meant|wanted))\b", re.IGNORECASE),
    re.compile(r"\bperfect[,.]?\s", re.IGNORECASE),
    re.compile(r"\bthanks?[,.]?\s+(?:that|this)\s+(?:helped|is)\b", re.IGNORECASE),
    re.compile(r"\bgreat\s+(?:answer|response|explanation)\b", re.IGNORECASE),
]


def _detect_signal_type(user_query: str) -> Optional[FeedbackSignalType]:
    """
    Detect implicit feedback signal type from user's follow-up query.

    Returns:
        FeedbackSignalType if a pattern matched, None otherwise.
    """
    for pattern in _CORRECTION_PATTERNS:
        if pattern.search(user_query):
            return FeedbackSignalType.IMPLICIT_CORRECT

    for pattern in _CONFIRMATION_PATTERNS:
        if pattern.search(user_query):
            return FeedbackSignalType.IMPLICIT_CONFIRM

    return None  # No clear signal


def _signal_confidence(user_query: str, signal_type: FeedbackSignalType) -> float:
    """
    Estimate confidence in the detected implicit signal.

    Heuristic: more pattern matches → higher confidence.
    """
    patterns = (
        _CORRECTION_PATTERNS
        if signal_type == FeedbackSignalType.IMPLICIT_CORRECT
        else _CONFIRMATION_PATTERNS
    )
    matches = sum(1 for p in patterns if p.search(user_query))
    return min(1.0, 0.5 + matches * 0.2)


class FeedbackAnalyzer:
    """
    Detects implicit feedback signals from follow-up user queries.

    Implicit signals are inferred from linguistic patterns in the next user
    message after a response. They are less reliable than explicit signals
    (hence lower confidence values) but require no user action.

    Usage::

        analyzer = FeedbackAnalyzer()
        signals = analyzer.analyze(
            user_query="Actually it was Python not JavaScript",
            answer="The team uses JavaScript primarily",
            retrieved_chunks=chunks,
        )
    """

    def __init__(self) -> None:
        logger.info("[Feedback] FeedbackAnalyzer initialised")

    def analyze(
        self,
        user_query: str,
        answer: str,
        retrieved_chunks: List[RetrievedChunk],
        session_id: str = "",
    ) -> List[FeedbackSignal]:
        """
        Analyse a user follow-up query and produce feedback signals.

        For each retrieved LTM chunk (not STM), a signal is generated if
        a pattern is detected. STM chunks (conversation history) are skipped
        as they are inherently transient.

        Args:
            user_query      : The new user message (potential feedback).
            answer          : The previous LLM answer (context, not used for detection).
            retrieved_chunks: Chunks used to generate the previous answer.
            session_id      : Session identifier for logging.

        Returns:
            List of FeedbackSignal objects. May be empty if no pattern matched.
        """
        from memory_system.config.models import MemorySource

        signal_type = _detect_signal_type(user_query)
        if signal_type is None:
            logger.debug(
                f"[Feedback] No implicit signal detected in query='{user_query[:60]}...'"
            )
            return []

        confidence = _signal_confidence(user_query, signal_type)

        signals: List[FeedbackSignal] = []
        for chunk in retrieved_chunks:
            # Only apply feedback to LTM chunks (external docs + user facts)
            if chunk.memory_source not in (
                MemorySource.LONG_TERM,
                MemorySource.EXTERNAL_DOC,
            ):
                continue

            signal = FeedbackSignal(
                session_id=session_id,
                memory_id=chunk.id,
                signal_type=signal_type,
                confidence=confidence,
            )
            signals.append(signal)
            logger.debug(
                f"[Feedback] Signal detected: {signal_type.value} "
                f"memory_id='{chunk.id}' confidence={confidence:.2f}"
            )

        if signals:
            logger.info(
                f"[Feedback] {len(signals)} implicit signal(s) detected | "
                f"type={signal_type.value} | session='{session_id}'"
            )

        return signals


class MemoryUpdater:
    """
    Applies FeedbackSignal objects to update ``importance_score`` in ChromaDB.

    Importance Update Formula:
        CONFIRM:  importance += alpha * confidence
        CORRECT:  importance -= alpha * 0.5 * confidence
        IGNORE:   no change

    Scores are clamped to [min_importance_score, max_importance_score].

    Usage::

        updater = MemoryUpdater(ltm=ltm)
        updater.apply(signal)
        new_score = updater.get_importance(memory_id)
    """

    def __init__(self, ltm: LongTermMemory) -> None:
        self._ltm = ltm
        self._argmt_cfg = get_settings().argmt
        logger.info("[Feedback] MemoryUpdater initialised")

    def apply(self, signal: FeedbackSignal) -> Optional[float]:
        """
        Apply a feedback signal to update the importance_score of a memory.

        Args:
            signal: The feedback signal to apply.

        Returns:
            The new importance_score after update, or None if the memory
            was not found or the signal has no importance impact.
        """
        if signal.signal_type == FeedbackSignalType.IGNORE:
            return None  # Ignore signals do not change importance

        try:
            result = self._ltm._collection.get(
                ids=[signal.memory_id], include=["metadatas"]
            )
            if not result["ids"]:
                logger.warning(
                    f"[Feedback] Memory id='{signal.memory_id}' not found in LTM"
                )
                return None

            meta = dict(result["metadatas"][0])
            current = float(meta.get("importance_score", "0.5"))

            alpha = self._argmt_cfg.alpha
            confidence = signal.confidence

            if signal.signal_type in (
                FeedbackSignalType.CONFIRM,
                FeedbackSignalType.IMPLICIT_CONFIRM,
            ):
                delta = alpha * confidence
            elif signal.signal_type in (
                FeedbackSignalType.CORRECT,
                FeedbackSignalType.IMPLICIT_CORRECT,
            ):
                delta = -alpha * 0.5 * confidence
            else:
                delta = 0.0

            new_importance = current + delta
            new_importance = max(
                self._argmt_cfg.min_importance_score,
                min(self._argmt_cfg.max_importance_score, new_importance),
            )
            new_importance = round(new_importance, 4)

            meta["importance_score"] = str(new_importance)
            self._ltm._collection.update(
                ids=[signal.memory_id],
                metadatas=[meta],
            )

            logger.info(
                f"[Feedback] Updated importance | id='{signal.memory_id}' "
                f"{current:.3f} → {new_importance:.3f} | "
                f"signal={signal.signal_type.value} Δ={delta:+.4f}"
            )
            return new_importance

        except Exception as exc:
            logger.error(
                f"[Feedback] Failed to apply signal for id='{signal.memory_id}': {exc}"
            )
            return None

    def apply_batch(self, signals: List[FeedbackSignal]) -> Dict[str, float]:
        """
        Apply multiple feedback signals and return a mapping of memory_id → new_score.
        """
        results: Dict[str, float] = {}
        for signal in signals:
            new_score = self.apply(signal)
            if new_score is not None:
                results[signal.memory_id] = new_score
        return results

    def get_importance(self, memory_id: str) -> Optional[float]:
        """
        Retrieve the current importance_score for a memory from ChromaDB.

        Args:
            memory_id: ChromaDB document ID.

        Returns:
            Current importance_score, or None if not found.
        """
        try:
            result = self._ltm._collection.get(
                ids=[memory_id], include=["metadatas"]
            )
            if not result["ids"]:
                return None
            meta = result["metadatas"][0] or {}
            return float(meta.get("importance_score", "0.5"))
        except Exception as exc:
            logger.error(f"[Feedback] get_importance failed for id='{memory_id}': {exc}")
            return None


# Type alias for Dict in MemoryUpdater.apply_batch
from typing import Dict  # noqa: E402 (avoid circular at module level)

"""
Query Processor — preprocessing layer before retrieval.

Pipeline:
  1. IntentClassifier   – classify user intent
  2. EntityExtractor    – named entity recognition (rule + keyword based)
  3. CoreferenceDetector – detect pronoun / reference tokens
  4. MemoryNeedDetector – decide if retrieval is required
  5. QueryRewriter      – rewrite query for retrieval optimisation
"""

from __future__ import annotations

import re
from typing import List, Tuple

from memory_system.config.models import IntentType, ProcessedQuery
from memory_system.config.observability import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Keyword banks
# ---------------------------------------------------------------------------

_FACTUAL_KEYWORDS = {
    "what", "who", "where", "when", "which", "define",
    "explain", "tell me about", "describe", "how does", "what is",
    "what are", "history of", "details about",
}

_CONTINUATION_KEYWORDS = {
    "continue", "go on", "next", "also", "additionally",
    "furthermore", "what about", "and then", "after that",
    "based on what", "following up",
}

_PROJECT_KEYWORDS = {
    "project", "task", "feature", "sprint", "milestone",
    "deadline", "goal", "roadmap", "backlog", "issue", "ticket",
}

_DOCUMENT_KEYWORDS = {
    "document", "file", "pdf", "paper", "article",
    "report", "text", "content", "uploaded", "read",
}

_MATH_KEYWORDS = {
    "calculate", "compute", "solve", "math", "equation",
    "formula", "sum", "average", "percent", "+", "-", "*", "/",
    "how many", "total",
}

_COREFERENCE_TOKENS = {
    # Pronouns
    "he", "she", "it", "they", "them", "his", "her", "their",
    "him", "we", "our", "us",
    # Demonstratives
    "this", "that", "these", "those",
    # Temporal
    "yesterday", "last week", "earlier", "previously", "before",
    "last time", "back then", "recently", "just now",
    # Project references
    "that project", "the project", "the task", "the feature",
    "the report", "the document", "the file",
}

_SKIP_RETRIEVAL_PATTERNS = [
    r"^\d[\d\s\+\-\*/\(\)\.]+\=?$",           # pure math expression
    r"^(hi|hello|hey|thanks|thank you|ok|okay|bye|goodbye)[!?.]?$",  # greeting
    r"^(yes|no|sure|maybe|perhaps|absolutely)[!?.]?$",                # simple ack
]


# ---------------------------------------------------------------------------
# 1. Intent Classifier
# ---------------------------------------------------------------------------

class IntentClassifier:
    """Rule-based intent classification."""

    def _has_keyword(self, text: str, keywords: set) -> bool:
        for kw in keywords:
            # For symbols like +, -, *, /, just check if it's in the text surrounded by spaces or digits
            if not kw.isalpha() and not " " in kw:
                if kw in text:
                    return True
            else:
                if re.search(rf"\b{re.escape(kw)}\b", text):
                    return True
        return False

    def classify(self, query: str) -> IntentType:
        lower = query.lower()

        if any(re.search(p, lower) for p in _SKIP_RETRIEVAL_PATTERNS):
            return IntentType.SIMPLE_REASONING

        if self._has_keyword(lower, _MATH_KEYWORDS):
            return IntentType.SIMPLE_REASONING

        if self._has_keyword(lower, _DOCUMENT_KEYWORDS):
            return IntentType.DOCUMENT_QA

        if self._has_keyword(lower, _PROJECT_KEYWORDS):
            return IntentType.PROJECT_CONTINUATION

        if self._has_keyword(lower, _CONTINUATION_KEYWORDS):
            return IntentType.CONVERSATION_CONTINUATION

        if self._has_keyword(lower, _FACTUAL_KEYWORDS):
            return IntentType.FACTUAL_RECALL

        # Fallback
        return IntentType.UNKNOWN


# ---------------------------------------------------------------------------
# 2. Entity Extractor (lightweight NER without spaCy dependency)
# ---------------------------------------------------------------------------

class EntityExtractor:
    """
    Simple regex + capitalisation-based entity extraction.
    Upgrade to spaCy / transformers NER for production.
    """

    _PROPER_NOUN_RE = re.compile(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)*\b")
    _DATE_RE = re.compile(
        r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
        r"dec(?:ember)?)\b|\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
        re.IGNORECASE,
    )
    _VERSION_RE = re.compile(r"\bv\d+(\.\d+)*\b", re.IGNORECASE)

    _STOP_WORDS = {
        "I", "A", "The", "An", "This", "That", "These", "Those",
        "My", "Your", "Our", "Their", "He", "She", "It", "We",
        "What", "When", "Where", "Who", "How", "Why",
    }

    def extract(self, query: str) -> List[str]:
        entities: List[str] = []

        # Proper nouns
        for match in self._PROPER_NOUN_RE.finditer(query):
            token = match.group()
            if token not in self._STOP_WORDS:
                entities.append(token)

        # Dates
        entities += self._DATE_RE.findall(query)

        # Version numbers
        entities += [m.group() for m in self._VERSION_RE.finditer(query)]

        # Deduplicate while preserving order
        seen: set = set()
        result = []
        for e in entities:
            if e not in seen:
                seen.add(e)
                result.append(e)
        return result


# ---------------------------------------------------------------------------
# 3. Coreference / Conversation-Reference Detector
# ---------------------------------------------------------------------------

class CoreferenceDetector:
    """Detect vague references that require prior context to resolve."""

    _REFERENCE_RE = re.compile(
        r"\b(" + "|".join(re.escape(t) for t in _COREFERENCE_TOKENS) + r")\b",
        re.IGNORECASE,
    )

    def detect(self, query: str) -> List[str]:
        matches = self._REFERENCE_RE.findall(query)
        return list(set(m.lower() for m in matches))


# ---------------------------------------------------------------------------
# 4. Memory Need Detector
# ---------------------------------------------------------------------------

class MemoryNeedDetector:
    """Determine whether the query requires memory retrieval."""

    def requires_memory(
        self,
        intent: IntentType,
        coreferences: List[str],
        entities: List[str],
    ) -> bool:
        if intent == IntentType.SIMPLE_REASONING:
            return False
        if intent in {
            IntentType.FACTUAL_RECALL,
            IntentType.PROJECT_CONTINUATION,
            IntentType.DOCUMENT_QA,
        }:
            return True
        if intent == IntentType.CONVERSATION_CONTINUATION:
            return True
        if coreferences:
            return True
        if entities:
            return True
        return False


# ---------------------------------------------------------------------------
# 5. Query Rewriter
# ---------------------------------------------------------------------------

class QueryRewriter:
    """Rewrite ambiguous queries into retrieval-optimised forms."""

    _FILLER_RE = re.compile(
        r"\b(um|uh|like|you know|basically|actually|literally|honestly|"
        r"kind of|sort of|i mean|right|okay|so)\b",
        re.IGNORECASE,
    )

    def rewrite(
        self,
        query: str,
        intent: IntentType,
        entities: List[str],
        coreferences: List[str],
    ) -> str:
        # Strip filler words
        cleaned = self._FILLER_RE.sub("", query)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

        # For conversation continuations, make it self-contained
        if intent == IntentType.CONVERSATION_CONTINUATION and coreferences:
            if entities:
                entity_str = ", ".join(entities)
                cleaned = f"Context about {entity_str}: {cleaned}"
            else:
                cleaned = f"Previous conversation context: {cleaned}"

        # For factual recall, expand into a direct question form
        if intent == IntentType.FACTUAL_RECALL and not cleaned.endswith("?"):
            cleaned = cleaned + "?"

        # For project continuation, prepend project context hint
        if intent == IntentType.PROJECT_CONTINUATION:
            cleaned = f"Project details and history: {cleaned}"

        # For document QA
        if intent == IntentType.DOCUMENT_QA:
            cleaned = f"From documents: {cleaned}"

        return cleaned.strip()


# ---------------------------------------------------------------------------
# Query Processor (orchestrator)
# ---------------------------------------------------------------------------

class QueryProcessor:
    """
    Orchestrates all preprocessing sub-components.

    Usage::

        processor = QueryProcessor()
        result = processor.process("What did we say about the Alpha project?")
    """

    def __init__(self) -> None:
        self._intent_classifier = IntentClassifier()
        self._entity_extractor = EntityExtractor()
        self._coreference_detector = CoreferenceDetector()
        self._memory_need_detector = MemoryNeedDetector()
        self._query_rewriter = QueryRewriter()

    def process(self, query: str) -> ProcessedQuery:
        logger.debug(f"Processing query: '{query[:80]}'")

        intent = self._intent_classifier.classify(query)
        entities = self._entity_extractor.extract(query)
        coreferences = self._coreference_detector.detect(query)
        requires_memory = self._memory_need_detector.requires_memory(
            intent, coreferences, entities
        )
        rewritten = self._query_rewriter.rewrite(
            query, intent, entities, coreferences
        )

        result = ProcessedQuery(
            original_query=query,
            rewritten_query=rewritten,
            intent=intent,
            entities=entities,
            requires_memory=requires_memory,
            conversation_references=coreferences,
        )

        logger.info(
            f"Query processed | intent={intent.value} "
            f"entities={entities} requires_memory={requires_memory}"
        )
        return result

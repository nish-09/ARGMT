"""
Unit tests for the Query Processor.
"""
from __future__ import annotations

import pytest

from memory_system.config.models import IntentType
from memory_system.query_processor.processor import (
    CoreferenceDetector,
    EntityExtractor,
    IntentClassifier,
    MemoryNeedDetector,
    QueryProcessor,
    QueryRewriter,
)


class TestIntentClassifier:
    def setup_method(self):
        self.clf = IntentClassifier()

    def test_factual_recall(self):
        assert self.clf.classify("What is RAG?") == IntentType.FACTUAL_RECALL

    def test_simple_math(self):
        assert self.clf.classify("calculate 2 + 2") == IntentType.SIMPLE_REASONING

    def test_greeting_is_simple(self):
        assert self.clf.classify("hello") == IntentType.SIMPLE_REASONING

    def test_document_qa(self):
        assert self.clf.classify("Summarise the uploaded document") == IntentType.DOCUMENT_QA

    def test_project_continuation(self):
        assert self.clf.classify("Update me on the project status") == IntentType.PROJECT_CONTINUATION

    def test_conversation_continuation(self):
        assert self.clf.classify("continue from where we left off") == IntentType.CONVERSATION_CONTINUATION


class TestEntityExtractor:
    def setup_method(self):
        self.ex = EntityExtractor()

    def test_proper_nouns(self):
        entities = self.ex.extract("Alice and Bob are working on Project Alpha.")
        assert "Alice" in entities
        assert "Bob" in entities

    def test_version_number(self):
        entities = self.ex.extract("Upgrade to v2.3.1 today")
        assert any("v2" in e for e in entities)

    def test_no_false_positives_on_stopwords(self):
        entities = self.ex.extract("What is the best approach?")
        assert "What" not in entities

    def test_deduplication(self):
        entities = self.ex.extract("Alice met Alice at the meeting.")
        assert entities.count("Alice") == 1


class TestCoreferenceDetector:
    def setup_method(self):
        self.det = CoreferenceDetector()

    def test_pronoun_detected(self):
        refs = self.det.detect("What did he say about it?")
        assert "he" in refs
        assert "it" in refs

    def test_temporal_reference(self):
        refs = self.det.detect("What did we do yesterday?")
        assert "yesterday" in refs

    def test_no_false_positive(self):
        refs = self.det.detect("Python is a programming language.")
        assert refs == []


class TestMemoryNeedDetector:
    def setup_method(self):
        self.det = MemoryNeedDetector()

    def test_simple_reasoning_no_memory(self):
        assert not self.det.requires_memory(IntentType.SIMPLE_REASONING, [], [])

    def test_factual_recall_needs_memory(self):
        assert self.det.requires_memory(IntentType.FACTUAL_RECALL, [], [])

    def test_coreference_forces_memory(self):
        assert self.det.requires_memory(IntentType.UNKNOWN, ["he"], [])


class TestQueryRewriter:
    def setup_method(self):
        self.rw = QueryRewriter()

    def test_strips_filler_words(self):
        result = self.rw.rewrite("um like what is Python", IntentType.FACTUAL_RECALL, [], [])
        assert "um" not in result
        assert "like" not in result

    def test_factual_ends_with_question_mark(self):
        result = self.rw.rewrite("What is Python", IntentType.FACTUAL_RECALL, [], [])
        assert result.endswith("?")

    def test_project_context_prefix(self):
        result = self.rw.rewrite("status update", IntentType.PROJECT_CONTINUATION, [], [])
        assert "Project" in result


class TestQueryProcessor:
    def setup_method(self):
        self.proc = QueryProcessor()

    def test_full_pipeline(self):
        result = self.proc.process("What did he say about the Alpha project yesterday?")
        assert result.original_query != ""
        assert result.rewritten_query != ""
        assert result.requires_memory is True
        assert "he" in result.conversation_references or "yesterday" in result.conversation_references

    def test_simple_query_no_memory(self):
        result = self.proc.process("hello")
        assert result.requires_memory is False
        assert result.intent == IntentType.SIMPLE_REASONING

    def test_structured_output(self):
        result = self.proc.process("Tell me about Alice's project")
        assert hasattr(result, "original_query")
        assert hasattr(result, "rewritten_query")
        assert hasattr(result, "intent")
        assert hasattr(result, "entities")
        assert hasattr(result, "requires_memory")
        assert isinstance(result.entities, list)

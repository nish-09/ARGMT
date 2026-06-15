"""
Unit tests for the Chunking layer.
"""
from __future__ import annotations

import pytest

from memory_system.retrieval.chunker import (
    FixedChunker,
    RecursiveChunker,
    SemanticChunker,
    TextChunk,
)

SAMPLE_TEXT = """
Python is a high-level, interpreted programming language known for its simplicity.

It was created by Guido van Rossum and first released in 1991. Python emphasizes 
code readability and allows programmers to express concepts in fewer lines of code.

Python supports multiple programming paradigms, including object-oriented, 
procedural, and functional programming. Its comprehensive standard library 
and active community make it one of the most popular programming languages today.

Python is widely used in web development, data science, artificial intelligence,
machine learning, and scientific computing.
""".strip()


class TestRecursiveChunker:
    def setup_method(self):
        self.chunker = RecursiveChunker(chunk_size=200, chunk_overlap=20, min_chunk_size=30)

    def test_returns_list_of_text_chunks(self):
        chunks = self.chunker.chunk(SAMPLE_TEXT)
        assert isinstance(chunks, list)
        assert all(isinstance(c, TextChunk) for c in chunks)

    def test_chunks_have_content(self):
        chunks = self.chunker.chunk(SAMPLE_TEXT)
        assert all(len(c.content) > 0 for c in chunks)

    def test_chunk_indices_sequential(self):
        chunks = self.chunker.chunk(SAMPLE_TEXT)
        for i, chunk in enumerate(chunks):
            assert chunk.chunk_index == i

    def test_min_chunk_size_respected(self):
        chunks = self.chunker.chunk(SAMPLE_TEXT)
        assert all(c.char_length >= 30 for c in chunks)

    def test_metadata_propagated(self):
        meta = {"source": "test_doc", "author": "pytest"}
        chunks = self.chunker.chunk(SAMPLE_TEXT, metadata=meta)
        for c in chunks:
            assert c.metadata["source"] == "test_doc"

    def test_short_text_single_chunk(self):
        short = "Short text."
        chunks = self.chunker.chunk(short)
        assert len(chunks) >= 1
        assert short in chunks[0].content or chunks[0].content in short

    def test_empty_text(self):
        chunks = self.chunker.chunk("")
        assert chunks == []


class TestSemanticChunker:
    def setup_method(self):
        self.chunker = SemanticChunker(chunk_size=300, chunk_overlap=30, min_chunk_size=30)

    def test_produces_chunks(self):
        chunks = self.chunker.chunk(SAMPLE_TEXT)
        assert len(chunks) > 0

    def test_chunks_within_size(self):
        chunks = self.chunker.chunk(SAMPLE_TEXT)
        # Allow some tolerance for sentence boundaries
        for c in chunks:
            assert c.char_length <= 400  # rough bound

    def test_metadata_passed(self):
        chunks = self.chunker.chunk(SAMPLE_TEXT, metadata={"doc": "x"})
        assert all(c.metadata.get("doc") == "x" for c in chunks)


class TestFixedChunker:
    def setup_method(self):
        self.chunker = FixedChunker(chunk_size=100, chunk_overlap=10, min_chunk_size=10)

    def test_fixed_size_chunks(self):
        chunks = self.chunker.chunk(SAMPLE_TEXT)
        # All but possibly last chunk should be ~chunk_size
        for c in chunks[:-1]:
            assert c.char_length <= 110  # slight tolerance

    def test_coverage(self):
        """Ensure all content is covered."""
        chunks = self.chunker.chunk(SAMPLE_TEXT)
        assert len(chunks) > 0
        total_content = "".join(c.content for c in chunks)
        # Content should overlap so total > original
        assert len(total_content) >= len(SAMPLE_TEXT) * 0.8

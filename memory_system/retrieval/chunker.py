"""
Chunking Layer — split text into retrieval-friendly chunks.

Strategies
----------
* RecursiveChunker  — split on hierarchy of separators (default)
* SemanticChunker   — split on sentence boundaries + similarity breakpoints
* FixedChunker      — split on fixed character windows
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional

from memory_system.config.observability import get_logger
from memory_system.config.settings import ChunkingStrategy, get_settings

logger = get_logger(__name__)


@dataclass
class TextChunk:
    """A single chunk of text with positional metadata."""

    content: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: dict = field(default_factory=dict)

    @property
    def char_length(self) -> int:
        return len(self.content)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------

class BaseChunker(ABC):
    def __init__(self, chunk_size: int, chunk_overlap: int, min_chunk_size: int) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    @abstractmethod
    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[TextChunk]:
        ...

    def _filter_small(self, chunks: List[TextChunk]) -> List[TextChunk]:
        filtered = [c for c in chunks if c.char_length >= self.min_chunk_size]
        return filtered if filtered else chunks


# ---------------------------------------------------------------------------
# Recursive Chunker
# ---------------------------------------------------------------------------

class RecursiveChunker(BaseChunker):
    """
    Hierarchically split using a list of separators.
    Mirrors LangChain's RecursiveCharacterTextSplitter logic.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        min_chunk_size: int = 50,
        separators: Optional[List[str]] = None,
    ) -> None:
        super().__init__(chunk_size, chunk_overlap, min_chunk_size)
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[TextChunk]:
        raw_chunks = self._split_recursive(text, self.separators)
        result: List[TextChunk] = []
        cursor = 0
        for idx, chunk_text in enumerate(raw_chunks):
            start = text.find(chunk_text, cursor)
            if start == -1:
                start = cursor
            end = start + len(chunk_text)
            cursor = max(cursor, end - self.chunk_overlap)
            result.append(
                TextChunk(
                    content=chunk_text.strip(),
                    chunk_index=idx,
                    start_char=start,
                    end_char=end,
                    metadata=dict(metadata or {}),
                )
            )
        return self._filter_small(result)

    def _split_recursive(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text using the first separator that works."""
        if not separators:
            return self._split_by_chars(text)

        sep = separators[0]
        remaining_seps = separators[1:]

        if sep == "":
            return self._split_by_chars(text)

        splits = text.split(sep) if sep else list(text)

        result: List[str] = []
        current = ""

        for part in splits:
            candidate = current + (sep if current else "") + part
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    result.append(current)
                if len(part) > self.chunk_size and remaining_seps:
                    # Recurse on the large part
                    result.extend(self._split_recursive(part, remaining_seps))
                    current = ""
                else:
                    current = part

        if current:
            result.append(current)

        return result

    def _split_by_chars(self, text: str) -> List[str]:
        """Last-resort: fixed-size character windows."""
        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            chunks.append(text[start:end])
            start = end - self.chunk_overlap
            if start >= len(text) - self.chunk_overlap:
                break
        return chunks


# ---------------------------------------------------------------------------
# Semantic Chunker
# ---------------------------------------------------------------------------

class SemanticChunker(BaseChunker):
    """
    Split on sentence boundaries using embedding cosine similarity.
    Calculates similarity gaps and splits at semantic shifts.
    """

    _SENT_RE = re.compile(r"(?<=[.!?])\s+")

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        min_chunk_size: int = 50,
    ) -> None:
        super().__init__(chunk_size, chunk_overlap, min_chunk_size)

    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[TextChunk]:
        if not text.strip():
            return []

        # Split on sentence boundaries
        sentences = [s.strip() for s in self._SENT_RE.split(text) if s.strip()]
        if len(sentences) <= 1:
            return [
                TextChunk(
                    content=text.strip(),
                    chunk_index=0,
                    start_char=0,
                    end_char=len(text),
                    metadata=dict(metadata or {}),
                )
            ]

        try:
            import numpy as np
            from memory_system.retrieval.embeddings import get_embedding_model

            embed_model = get_embedding_model()
            sentence_embeddings = embed_model.embed(sentences)

            # Calculate cosine similarities between adjacent sentence embeddings
            similarities = []
            for i in range(len(sentences) - 1):
                a = np.array(sentence_embeddings[i], dtype=np.float32)
                b = np.array(sentence_embeddings[i + 1], dtype=np.float32)
                norm_a = np.linalg.norm(a)
                norm_b = np.linalg.norm(b)
                if norm_a == 0 or norm_b == 0:
                    sim = 0.0
                else:
                    sim = float(np.dot(a, b) / (norm_a * norm_b))
                similarities.append(sim)

            # Calculate similarity drops (gaps)
            gaps = [1.0 - sim for sim in similarities]

            # Identify threshold (mean gap + 1.2 * std deviation)
            if gaps:
                mean_gap = np.mean(gaps)
                std_gap = np.std(gaps)
                threshold = mean_gap + 1.2 * std_gap
            else:
                threshold = 1.0

            chunks = []
            current_sentences = []
            current_len = 0

            for i, sentence in enumerate(sentences):
                current_sentences.append(sentence)
                current_len += len(sentence)

                # Check if we should split
                should_split = False
                if i < len(gaps):
                    if gaps[i] > threshold:
                        should_split = True

                # Limit max chunk size
                if current_len >= self.chunk_size:
                    should_split = True

                if should_split and current_sentences:
                    content = " ".join(current_sentences)
                    if len(content) >= self.min_chunk_size or i == len(sentences) - 1:
                        chunks.append(content)
                        current_sentences = []
                        current_len = 0

            if current_sentences:
                chunks.append(" ".join(current_sentences))

            result: List[TextChunk] = []
            cursor = 0
            for idx, chunk_text in enumerate(chunks):
                start = text.find(chunk_text, cursor)
                if start == -1:
                    start = cursor
                end = start + len(chunk_text)
                cursor = max(cursor, end - self.chunk_overlap)
                result.append(
                    TextChunk(
                        content=chunk_text.strip(),
                        chunk_index=idx,
                        start_char=start,
                        end_char=end,
                        metadata=dict(metadata or {}),
                    )
                )
            return self._filter_small(result)

        except Exception as exc:
            logger.warning(
                f"[SemanticChunker] Embedding-based split failed, falling back to rule-based: {exc}"
            )
            return self._chunk_fallback(text, sentences, metadata)

    def _chunk_fallback(
        self, text: str, sentences: List[str], metadata: Optional[dict] = None
    ) -> List[TextChunk]:
        result: List[TextChunk] = []
        idx = 0
        current = ""
        cursor = 0

        for sent in sentences:
            candidate = (current + " " + sent).strip() if current else sent
            if len(candidate) <= self.chunk_size:
                current = candidate
            else:
                if current:
                    start = text.find(current, cursor)
                    if start == -1:
                        start = cursor
                    end = start + len(current)
                    result.append(
                        TextChunk(
                            content=current,
                            chunk_index=idx,
                            start_char=start,
                            end_char=end,
                            metadata=dict(metadata or {}),
                        )
                    )
                    idx += 1
                    cursor = max(0, end - self.chunk_overlap)
                current = sent

        if current:
            start = text.find(current, cursor)
            result.append(
                TextChunk(
                    content=current,
                    chunk_index=idx,
                    start_char=start if start != -1 else cursor,
                    end_char=(start if start != -1 else cursor) + len(current),
                    metadata=dict(metadata or {}),
                )
            )

        return self._filter_small(result)


# ---------------------------------------------------------------------------
# Fixed-size Chunker
# ---------------------------------------------------------------------------

class FixedChunker(BaseChunker):
    """Simple character-level fixed-size chunker."""

    def chunk(self, text: str, metadata: Optional[dict] = None) -> List[TextChunk]:
        result: List[TextChunk] = []
        start = 0
        idx = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            content = text[start:end].strip()
            if content:
                result.append(
                    TextChunk(
                        content=content,
                        chunk_index=idx,
                        start_char=start,
                        end_char=end,
                        metadata=dict(metadata or {}),
                    )
                )
                idx += 1
            start = end - self.chunk_overlap
            if start >= len(text) - self.chunk_overlap:
                break
        return self._filter_small(result)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

class ChunkerFactory:
    """Create the appropriate chunker from config."""

    @staticmethod
    def create(override_strategy: Optional[ChunkingStrategy] = None) -> BaseChunker:
        cfg = get_settings().chunking
        strategy = override_strategy or cfg.strategy

        kwargs = {
            "chunk_size": cfg.chunk_size,
            "chunk_overlap": cfg.chunk_overlap,
            "min_chunk_size": cfg.min_chunk_size,
        }

        if strategy == ChunkingStrategy.RECURSIVE:
            return RecursiveChunker(**kwargs, separators=cfg.separators)
        elif strategy == ChunkingStrategy.SEMANTIC:
            return SemanticChunker(**kwargs)
        elif strategy == ChunkingStrategy.FIXED:
            return FixedChunker(**kwargs)
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy}")


# Convenience singleton
_default_chunker: Optional[BaseChunker] = None


def get_chunker() -> BaseChunker:
    global _default_chunker
    if _default_chunker is None:
        _default_chunker = ChunkerFactory.create()
    return _default_chunker

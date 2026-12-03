"""
Context Builder — assembles the final prompt context for the LLM.

Responsibilities
----------------
1. Merge retrieved memory chunks + short-term history + external doc snippets.
2. Deduplicate overlapping chunks (cosine similarity threshold).
3. Rank context by relevance score.
4. Trim to respect maximum token budget.
5. Format into a clean context string with optional source citations.
"""

from __future__ import annotations

import hashlib
from typing import List, Optional, Tuple

import numpy as np

from memory_system.config.models import (
    BuiltContext,
    ChatMessage,
    MemorySource,
    MessageRole,
    RetrievalResult,
    RetrievedChunk,
)
from memory_system.config.observability import estimate_tokens, get_logger
from memory_system.config.settings import get_settings

logger = get_logger(__name__)


def _cosine_sim(a: List[float], b: List[float]) -> float:
    va, vb = np.array(a, dtype=np.float32), np.array(b, dtype=np.float32)
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def _simple_hash(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:8]


class ContextBuilder:
    """
    Builds the final LLM context from retrieval results and conversation history.

    Usage::

        builder = ContextBuilder(embed_fn=embed.embed)
        ctx = builder.build(
            retrieval_result=result,
            chat_history=history,
            system_prompt="You are a helpful assistant.",
        )
    """

    def __init__(self, embed_fn) -> None:
        self._embed = embed_fn
        cfg = get_settings().context_builder
        self._max_tokens = cfg.max_context_tokens
        self._dedup_threshold = cfg.dedup_threshold
        self._cite_sources = cfg.include_source_citations

    def build(
        self,
        retrieval_result: RetrievalResult,
        chat_history: List[ChatMessage],
        system_prompt: str,
        extra_context: Optional[str] = None,
    ) -> BuiltContext:
        """
        Assemble context for the LLM.

        Returns a BuiltContext with the formatted context string and metadata.
        """
        # ------------------------------------------------------------------
        # 1. Collect all candidate chunks
        # ------------------------------------------------------------------
        chunks = list(retrieval_result.chunks)

        # ------------------------------------------------------------------
        # 2. Deduplicate
        # ------------------------------------------------------------------
        chunks, deduped_count = self._deduplicate(chunks)

        # ------------------------------------------------------------------
        # 3. Sort by relevance score (descending)
        # ------------------------------------------------------------------
        chunks.sort(key=lambda c: c.score, reverse=True)

        # ------------------------------------------------------------------
        # 4. Build context text within token budget
        # ------------------------------------------------------------------
        context_parts: List[str] = []
        budget = self._max_tokens
        sources_included: List[MemorySource] = []
        tokens_used = 0

        if extra_context:
            ec_tokens = estimate_tokens(extra_context)
            if ec_tokens <= budget:
                context_parts.append(f"### External Context\n{extra_context}")
                budget -= ec_tokens
                tokens_used += ec_tokens

        for chunk in chunks:
            chunk_text = self._format_chunk(chunk)
            chunk_tokens = estimate_tokens(chunk_text)
            if tokens_used + chunk_tokens > budget:
                logger.debug(
                    f"[ContextBuilder] Token budget reached at chunk '{chunk.id}'"
                )
                break
            context_parts.append(chunk_text)
            tokens_used += chunk_tokens
            if chunk.memory_source not in sources_included:
                sources_included.append(chunk.memory_source)

        context_text = "\n\n".join(context_parts) if context_parts else ""

        # ------------------------------------------------------------------
        # 5. Format recent chat messages (kept separate from retrieval context)
        # ------------------------------------------------------------------
        recent_messages = self._filter_chat_history(chat_history, budget - tokens_used)

        logger.info(
            f"[ContextBuilder] Built context | chunks={len(context_parts)} "
            f"deduped={deduped_count} tokens≈{tokens_used} "
            f"sources={[s.value for s in sources_included]}"
        )

        return BuiltContext(
            system_prompt=system_prompt,
            context_text=context_text,
            messages=recent_messages,
            token_budget_used=tokens_used,
            deduped_count=deduped_count,
            sources=sources_included,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _deduplicate(
        self, chunks: List[RetrievedChunk]
    ) -> Tuple[List[RetrievedChunk], int]:
        """Remove near-duplicate chunks using cosine similarity (reuses cached embeddings)."""
        if len(chunks) <= 1:
            return chunks, 0

        embs: List[Optional[List[float]]] = [
            c.metadata.get("_embedding") if c.metadata else None for c in chunks
        ]
        missing_indices = [i for i, e in enumerate(embs) if e is None]
        if missing_indices:
            try:
                computed = self._embed([chunks[i].content for i in missing_indices])
                for idx, emb in zip(missing_indices, computed):
                    embs[idx] = emb
            except Exception:
                return chunks, 0

        kept: List[RetrievedChunk] = []
        kept_embs: List[List[float]] = []
        removed = 0

        for chunk, emb in zip(chunks, embs):
            if emb is None:
                kept.append(chunk)
                continue
            is_duplicate = False
            for kept_emb in kept_embs:
                if _cosine_sim(emb, kept_emb) >= self._dedup_threshold:
                    is_duplicate = True
                    removed += 1
                    break
            if not is_duplicate:
                kept.append(chunk)
                kept_embs.append(emb)

        return kept, removed

    def _format_chunk(self, chunk: RetrievedChunk) -> str:
        """Format a chunk for inclusion in context."""
        lines = []

        if self._cite_sources:
            source_label = chunk.memory_source.value.replace("_", " ").title()
            score_str = f"{chunk.score:.2f}"
            lines.append(f"[Source: {source_label} | Score: {score_str}]")

        lines.append(chunk.content)
        return "\n".join(lines)

    def _filter_chat_history(
        self, history: List[ChatMessage], token_budget: int
    ) -> List[ChatMessage]:
        """Return recent history messages that fit within the token budget."""
        result: List[ChatMessage] = []
        used = 0
        for msg in reversed(history):
            tokens = estimate_tokens(msg.content)
            if used + tokens > token_budget:
                break
            result.insert(0, msg)
            used += tokens
        return result

    def format_prompt(self, context: BuiltContext, user_query: str) -> str:
        """
        Format the final prompt string for models that take plain text
        (e.g., llama.cpp, HuggingFace text-generation).
        """
        parts = [f"<|system|>\n{context.system_prompt}"]

        if context.context_text:
            parts.append(f"\n<|context|>\n{context.context_text}")

        for msg in context.messages:
            tag = "<|user|>" if msg.role == MessageRole.USER else "<|assistant|>"
            parts.append(f"\n{tag}\n{msg.content}")

        parts.append(f"\n<|user|>\n{user_query}")
        parts.append("\n<|assistant|>")

        return "\n".join(parts)

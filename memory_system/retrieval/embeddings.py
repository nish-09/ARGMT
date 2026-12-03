"""
Embedding Layer — SentenceTransformers-based embeddings.

Supports
--------
* all-MiniLM-L6-v2 (default)
* BGE models (bge-small/base/large-en-v1.5)
* E5 models (e5-small/base/large-v2)

Features
--------
* Singleton pattern (load model once).
* Batched encoding.
* Optional L2 normalisation.
* BGE/E5 prefix injection.
"""

from __future__ import annotations

import time
from functools import lru_cache
from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from memory_system.config.observability import get_logger
from memory_system.config.settings import EmbeddingModelName, get_settings

logger = get_logger(__name__)

# Prefix required by certain model families
_QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-large-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "intfloat/e5-small-v2": "query: ",
    "intfloat/e5-base-v2": "query: ",
    "intfloat/e5-large-v2": "query: ",
}

_PASSAGE_PREFIXES = {
    "intfloat/e5-small-v2": "passage: ",
    "intfloat/e5-base-v2": "passage: ",
    "intfloat/e5-large-v2": "passage: ",
}


class EmbeddingModel:
    """
    Wrapper around SentenceTransformer with query/passage prefix support.

    Usage::

        model = EmbeddingModel()
        query_emb = model.embed_query("What is RAG?")
        doc_embs  = model.embed(["document text one", "document text two"])
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        normalize: Optional[bool] = None,
        cache_dir: Optional[str] = None,
    ) -> None:
        cfg = get_settings().embedding
        self._model_name = model_name or cfg.model_name.value
        raw_device = device or cfg.device
        if raw_device == "auto":
            import torch

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = raw_device
        self._normalize = normalize if normalize is not None else cfg.normalize_embeddings
        self._batch_size = cfg.batch_size
        self._cache_dir = cache_dir or cfg.cache_dir

        self._query_prefix = _QUERY_PREFIXES.get(self._model_name, "")
        self._passage_prefix = _PASSAGE_PREFIXES.get(self._model_name, "")

        logger.info(f"[Embedding] Loading model '{self._model_name}' on device='{self._device}'")
        t0 = time.perf_counter()

        self._model = SentenceTransformer(
            self._model_name,
            device=self._device,
            cache_folder=self._cache_dir,
        )

        elapsed = (time.perf_counter() - t0) * 1000
        logger.info(
            f"[Embedding] Model loaded in {elapsed:.0f}ms | "
            f"dim={self.dimension}"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, texts: List[str], is_query: bool = False) -> List[List[float]]:
        """
        Embed a list of texts (passages by default).

        Returns a list of float lists (one per text).
        """
        if not texts:
            return []

        prefix = self._query_prefix if is_query else self._passage_prefix
        prefixed = [prefix + t for t in texts] if prefix else texts

        embeddings: np.ndarray = self._model.encode(
            prefixed,
            batch_size=self._batch_size,
            normalize_embeddings=self._normalize,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query string (applies query prefix if applicable)."""
        return self._embed_query_cached(query)

    @lru_cache(maxsize=256)
    def _embed_query_cached(self, query: str) -> List[float]:
        return self.embed([query], is_query=True)[0]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed a list of document/passage texts."""
        return self.embed(texts, is_query=False)

    def __call__(self, texts: List[str]) -> List[List[float]]:
        """Callable interface for easy injection into LongTermMemory."""
        return self.embed(texts)

    @property
    def dimension(self) -> int:
        if hasattr(self._model, "get_embedding_dimension"):
            return self._model.get_embedding_dimension()
        return self._model.get_sentence_embedding_dimension()

    @property
    def model_name(self) -> str:
        return self._model_name


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_embedding_model: Optional[EmbeddingModel] = None


def get_embedding_model() -> EmbeddingModel:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = EmbeddingModel()
    return _embedding_model

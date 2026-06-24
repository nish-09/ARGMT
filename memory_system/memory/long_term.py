"""
Long-Term Memory — ChromaDB-backed persistent vector store.

Supports
--------
* Storing user facts, project info, conversation summaries, document chunks.
* Metadata filtering (by memory_type, source, date range).
* Top-K similarity search with score thresholding.
* Bulk ingestion.
* Collection statistics.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import chromadb
from chromadb.config import Settings as ChromaSettings

from memory_system.config.models import MemoryDocument, MemoryType, RetrievedChunk, MemorySource
from memory_system.config.observability import get_logger
from memory_system.config.settings import get_settings

logger = get_logger(__name__)


def _stable_id(content: str, metadata: Dict) -> str:
    """Generate a deterministic ID for deduplication."""
    payload = content + json.dumps(metadata, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:24]


class LongTermMemory:
    """
    ChromaDB-backed long-term memory store.

    Embedding is injected externally (by the EmbeddingModel) so this class
    stays independent of the embedding implementation.

    Usage::

        ltm = LongTermMemory(embedding_fn=embed_model.embed)
        ltm.store(MemoryDocument(content="Alice likes Python", memory_type=MemoryType.USER_FACT))
        results = ltm.search("What does Alice like?", top_k=5)
    """

    def __init__(self, embedding_fn) -> None:
        self._embed = embedding_fn
        cfg = get_settings().chromadb

        if cfg.use_persistent_client:
            self._client = chromadb.PersistentClient(
                path=cfg.persist_directory,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        else:
            self._client = chromadb.HttpClient(host=cfg.host, port=cfg.port)

        # Use cosine distance (stored embeddings must be normalised if using cosine)
        self._collection = self._client.get_or_create_collection(
            name=cfg.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        logger.info(
            f"[LTM] Connected to ChromaDB collection='{cfg.collection_name}' "
            f"| documents={self._collection.count()}"
        )

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def store(self, doc: MemoryDocument) -> str:
        """Store a single MemoryDocument. Returns the document ID."""
        doc_id = doc.id if doc.id else _stable_id(doc.content, doc.metadata)

        meta = {
            "memory_type": doc.memory_type.value,
            "source": doc.source,
            "created_at": doc.created_at.isoformat(),
            **{k: str(v) for k, v in doc.metadata.items()},
        }

        embedding = self._embed([doc.content])[0]

        self._collection.upsert(
            ids=[doc_id],
            documents=[doc.content],
            embeddings=[embedding],
            metadatas=[meta],
        )
        logger.debug(f"[LTM] Stored document id='{doc_id}' type='{doc.memory_type.value}'")
        return doc_id

    def store_batch(self, docs: List[MemoryDocument]) -> List[str]:
        """Batch upsert for efficiency."""
        if not docs:
            return []

        ids, documents, embeddings, metadatas = [], [], [], []

        contents = [d.content for d in docs]
        embs = self._embed(contents)

        for doc, emb in zip(docs, embs):
            doc_id = doc.id if doc.id else _stable_id(doc.content, doc.metadata)
            ids.append(doc_id)
            documents.append(doc.content)
            embeddings.append(emb)
            metadatas.append(
                {
                    "memory_type": doc.memory_type.value,
                    "source": doc.source,
                    "created_at": doc.created_at.isoformat(),
                    **{k: str(v) for k, v in doc.metadata.items()},
                }
            )

        self._collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        logger.info(f"[LTM] Stored batch of {len(docs)} documents")
        return ids

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 10,
        memory_type: Optional[MemoryType] = None,
        where: Optional[Dict[str, Any]] = None,
        similarity_threshold: float = 0.0,
        query_emb: Optional[List[float]] = None,
    ) -> List[RetrievedChunk]:
        """
        Top-K cosine similarity search.

        Args:
            query: Natural language query.
            top_k: Number of candidates to fetch.
            memory_type: Filter by memory type.
            where: Raw ChromaDB where filter (overrides memory_type).
            similarity_threshold: Minimum score to include (0–1).
            query_emb: Optional pre-computed query embedding.
        """
        if query_emb is None:
            query_emb = self._embed([query])[0]

        chroma_where = where
        if chroma_where is None and memory_type is not None:
            chroma_where = {"memory_type": memory_type.value}

        kwargs: Dict[str, Any] = {
            "query_embeddings": [query_emb],
            "n_results": min(top_k, max(1, self._collection.count())),
            "include": ["documents", "metadatas", "distances", "embeddings"],
        }
        if chroma_where:
            kwargs["where"] = chroma_where

        results = self._collection.query(**kwargs)

        chunks: List[RetrievedChunk] = []
        if not results["ids"] or not results["ids"][0]:
            return chunks

        for doc_id, content, meta, distance, emb in zip(
            results["ids"][0],
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
            results["embeddings"][0],
        ):
            # ChromaDB returns cosine distance (0=identical, 2=opposite)
            # Convert to similarity score [0, 1]
            score = float(max(0.0, 1.0 - distance / 2.0))
            if score < similarity_threshold:
                continue

            mt = None
            if "memory_type" in meta:
                try:
                    mt = MemoryType(meta["memory_type"])
                except ValueError:
                    pass

            chunk_meta = dict(meta)
            chunk_meta["_embedding"] = emb

            chunks.append(
                RetrievedChunk(
                    id=doc_id,
                    content=content,
                    score=round(score, 4),
                    memory_source=MemorySource.LONG_TERM,
                    memory_type=mt,
                    metadata=chunk_meta,
                )
            )

        return sorted(chunks, key=lambda c: c.score, reverse=True)

    def get_by_id(self, doc_id: str) -> Optional[RetrievedChunk]:
        """Retrieve a specific document by ID."""
        result = self._collection.get(
            ids=[doc_id], include=["documents", "metadatas"]
        )
        if not result["ids"]:
            return None
        content = result["documents"][0]
        meta = result["metadatas"][0]
        return RetrievedChunk(
            id=doc_id,
            content=content,
            score=1.0,
            memory_source=MemorySource.LONG_TERM,
            metadata=dict(meta),
        )

    def delete(self, doc_id: str) -> None:
        self._collection.delete(ids=[doc_id])
        logger.info(f"[LTM] Deleted document id='{doc_id}'")

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def count(self) -> int:
        return self._collection.count()

    def stats_by_type(self) -> Dict[str, int]:
        """Return count of documents per memory_type."""
        counts: Dict[str, int] = {mt.value: 0 for mt in MemoryType}
        try:
            result = self._collection.get(include=["metadatas"])
            for meta in result.get("metadatas", []):
                if meta:
                    mt_val = meta.get("memory_type", "unknown")
                    if mt_val in counts:
                        counts[mt_val] += 1
        except Exception as e:
            logger.warning(f"[LTM] Failed to fetch stats: {e}")
        return counts

    def argmt_stats(self) -> Dict[str, Any]:
        """
        Return ARGMT-specific aggregate statistics from ChromaDB metadata.

        Returns:
            avg_importance_score   : Mean importance_score across all documents.
            avg_access_frequency   : Mean access_frequency across all documents.
            high_importance_count  : Documents with importance_score >= 0.7.
            low_importance_count   : Documents with importance_score < 0.3.
        """
        stats: Dict[str, Any] = {
            "avg_importance_score": 0.0,
            "avg_access_frequency": 0.0,
            "high_importance_count": 0,
            "low_importance_count": 0,
        }
        try:
            result = self._collection.get(include=["metadatas"])
            metadatas = result.get("metadatas") or []
            if not metadatas:
                return stats

            importances = []
            frequencies = []

            for meta in metadatas:
                if not meta:
                    continue
                try:
                    imp = float(meta.get("importance_score", "0.5"))
                    importances.append(imp)
                    if imp >= 0.7:
                        stats["high_importance_count"] += 1
                    elif imp < 0.3:
                        stats["low_importance_count"] += 1
                except (ValueError, TypeError):
                    pass
                try:
                    freq = int(float(meta.get("access_frequency", "0")))
                    frequencies.append(freq)
                except (ValueError, TypeError):
                    pass

            if importances:
                stats["avg_importance_score"] = round(
                    sum(importances) / len(importances), 4
                )
            if frequencies:
                stats["avg_access_frequency"] = round(
                    sum(frequencies) / len(frequencies), 2
                )

        except Exception as e:
            logger.warning(f"[LTM] Failed to fetch ARGMT stats: {e}")

        return stats

    def collection_name(self) -> str:
        return self._collection.name

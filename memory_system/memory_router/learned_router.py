"""
Adaptive Learned Router — explicit feature-based retrieve-vs-skip classifier.

Extracts an interpretable structural feature vector combined with the normalized
query embedding and applies a calibrated L2-regularized logistic classifier
loaded from JSON (no pickle dependency).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from memory_system.config.models import ProcessedQuery

_WH_RE = re.compile(r"\b(who|what|when|where|which|whose|whom|why|how)\b", re.IGNORECASE)
_MULTIHOP_CUE_RE = re.compile(
    r"\b(both|same|different|difference|compare|between|and|or|either|neither|nationality|located|born|directed|founded)\b",
    re.IGNORECASE,
)
_NUM_RE = re.compile(r"\b\d+\b")
_QUOTE_RE = re.compile(r'["\']')

STRUCTURAL_FEATURE_NAMES: List[str] = [
    "word_count_norm",
    "char_len_norm",
    "entity_count_norm",
    "has_wh_word",
    "has_multihop_cue",
    "has_number",
    "has_quote",
    "has_coref",
    "question_mark",
]


def extract_structural_features(processed_query: ProcessedQuery) -> np.ndarray:
    """Extract 9 deterministic scalar features from a ProcessedQuery."""
    q = processed_query.original_query.strip()
    words = q.split()
    feats = [
        min(1.0, len(words) / 30.0),
        min(1.0, len(q) / 200.0),
        min(1.0, len(processed_query.entities) / 5.0),
        1.0 if _WH_RE.search(q) else 0.0,
        1.0 if _MULTIHOP_CUE_RE.search(q) else 0.0,
        1.0 if _NUM_RE.search(q) else 0.0,
        1.0 if _QUOTE_RE.search(q) else 0.0,
        1.0 if processed_query.conversation_references else 0.0,
        1.0 if q.endswith("?") else 0.0,
    ]
    return np.asarray(feats, dtype=np.float32)


def build_feature_vector(
    processed_query: ProcessedQuery,
    query_embedding: Optional[List[float]] = None,
) -> np.ndarray:
    """Concatenate normalized query embedding (if provided) and structural features."""
    struct = extract_structural_features(processed_query)
    if query_embedding is None:
        return struct
    emb = np.asarray(query_embedding, dtype=np.float32)
    norm = float(np.linalg.norm(emb))
    if norm > 0:
        emb = emb / norm
    return np.concatenate([emb, struct], axis=0)


class AdaptiveLogisticRouter:
    """
    Portable, JSON-serialized logistic classifier for retrieve-vs-skip routing.

    Decision rule:
        p(retrieve | q) = sigmoid(w^T * ((x - mean) / scale) + b)
        retrieve iff p(retrieve | q) >= threshold
    """

    def __init__(
        self,
        weights: np.ndarray,
        bias: float,
        scaler_mean: np.ndarray,
        scaler_scale: np.ndarray,
        threshold: float = 0.5,
        use_embeddings: bool = True,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.weights = np.asarray(weights, dtype=np.float32)
        self.bias = float(bias)
        self.scaler_mean = np.asarray(scaler_mean, dtype=np.float32)
        self.scaler_scale = np.asarray(scaler_scale, dtype=np.float32)
        self.threshold = float(threshold)
        self.use_embeddings = bool(use_embeddings)
        self.metadata = metadata or {}

    def predict_proba(
        self,
        processed_query: ProcessedQuery,
        query_embedding: Optional[List[float]] = None,
    ) -> float:
        """Return P(retrieve | query) in [0, 1]."""
        emb = query_embedding if self.use_embeddings else None
        x = build_feature_vector(processed_query, emb)
        if x.shape[0] != self.weights.shape[0]:
            raise ValueError(
                f"Router feature dim mismatch: expected {self.weights.shape[0]}, got {x.shape[0]}"
            )
        safe_scale = np.where(self.scaler_scale == 0.0, 1.0, self.scaler_scale)
        x_std = (x - self.scaler_mean) / safe_scale
        logit = float(np.dot(self.weights, x_std) + self.bias)
        # Numerically stable sigmoid
        if logit >= 0:
            z = math.exp(-logit)
            return 1.0 / (1.0 + z)
        z = math.exp(logit)
        return z / (1.0 + z)

    def should_retrieve(
        self,
        processed_query: ProcessedQuery,
        query_embedding: Optional[List[float]] = None,
        threshold: Optional[float] = None,
    ) -> Tuple[bool, float]:
        """Return (retrieve_bool, p_retrieve)."""
        p = self.predict_proba(processed_query, query_embedding)
        tau = self.threshold if threshold is None else float(threshold)
        return (p >= tau), p

    def save(self, path: str | Path) -> None:
        payload = {
            "version": 1,
            "threshold": self.threshold,
            "use_embeddings": self.use_embeddings,
            "feature_dim": int(self.weights.shape[0]),
            "structural_features": STRUCTURAL_FEATURE_NAMES,
            "bias": self.bias,
            "weights": [round(float(w), 6) for w in self.weights],
            "scaler_mean": [round(float(m), 6) for m in self.scaler_mean],
            "scaler_scale": [round(float(s), 6) for s in self.scaler_scale],
            "metadata": self.metadata,
        }
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "AdaptiveLogisticRouter":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            weights=np.asarray(data["weights"], dtype=np.float32),
            bias=float(data["bias"]),
            scaler_mean=np.asarray(data["scaler_mean"], dtype=np.float32),
            scaler_scale=np.asarray(data["scaler_scale"], dtype=np.float32),
            threshold=float(data.get("threshold", 0.5)),
            use_embeddings=bool(data.get("use_embeddings", True)),
            metadata=data.get("metadata", {}),
        )

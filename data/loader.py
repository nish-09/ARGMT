"""
Dataset Loaders with deterministic seeded splitting and ground-truth supporting facts.

All splits are strictly reproducible given ``seed``.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional

from datasets import load_dataset


def _normalize_hotpot_context(context: Any) -> List[Dict[str, Any]]:
    """Convert HotpotQA HF context (dict of title/sentences or list of pairs) to dicts."""
    passages: List[Dict[str, Any]] = []
    if isinstance(context, dict) and "title" in context and "sentences" in context:
        for title, sents in zip(context["title"], context["sentences"]):
            text = f"{title}: {' '.join(sents)}".strip()
            passages.append({"title": title, "sentences": list(sents), "text": text})
    elif isinstance(context, list):
        for row in context:
            title = row[0]
            sents = row[1]
            text = f"{title}: {' '.join(sents)}".strip()
            passages.append({"title": title, "sentences": list(sents), "text": text})
    return passages


def _extract_hotpot_supporting_titles(sf: Any) -> List[str]:
    if isinstance(sf, dict) and "title" in sf:
        seen = set()
        titles = []
        for t in sf["title"]:
            if t not in seen:
                seen.add(t)
                titles.append(t)
        return titles
    if isinstance(sf, list):
        seen = set()
        titles = []
        for pair in sf:
            t = pair[0]
            if t not in seen:
                seen.add(t)
                titles.append(t)
        return titles
    return []


def load_hotpotqa(
    split: str = "validation",
    limit: Optional[int] = 500,
    config_name: str = "distractor",
    seed: int = 42,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    """
    Load HotpotQA examples with titles, supporting_facts, type, level, and deterministic shuffle.

    To guarantee disjoint dev and test subsets from ``validation``:
      dev  = load_hotpotqa("validation", limit=150, offset=0, seed=42)
      test = load_hotpotqa("validation", limit=400, offset=150, seed=42)
    """
    ds = load_dataset("hotpotqa/hotpot_qa", config_name)[split]
    indices = list(range(len(ds)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    end = len(indices) if limit is None else min(len(indices), offset + limit)
    selected = indices[offset:end]

    data: List[Dict[str, Any]] = []
    for idx in selected:
        item = ds[idx]
        sf_titles = _extract_hotpot_supporting_titles(item.get("supporting_facts", {}))
        sf_set = set(sf_titles)
        passages = _normalize_hotpot_context(item.get("context", {}))
        for p in passages:
            p["is_supporting"] = p["title"] in sf_set

        data.append(
            {
                "id": item.get("id", str(idx)),
                "question": item["question"],
                "answer": item["answer"],
                "type": item.get("type", "unknown"),
                "level": item.get("level", "unknown"),
                "supporting_titles": sf_titles,
                "supporting_facts": item.get("supporting_facts", {}),
                "passages": [p["text"] for p in passages],  # backward compat
                "passage_dicts": passages,
            }
        )
    return data

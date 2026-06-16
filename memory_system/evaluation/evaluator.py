#!/usr/bin/env python3
"""
RAG Retrieval Evaluator — Benchmarks retrieval quality across different configurations.

Calculates:
- Hit Rate @ 1
- Hit Rate @ 3
- Mean Reciprocal Rank (MRR)

Compares:
1. Recursive Chunker with MMR
2. Semantic Chunker with MMR
3. Recursive Chunker without MMR (Pure Relevance)
"""

import os
import sys
import numpy as np

# Force evaluation database settings
os.environ["CHROMA_COLLECTION_NAME"] = "eval_store"
os.environ["CHROMA_PERSIST_DIRECTORY"] = "./data/eval_chromadb"

from memory_system.config.settings import get_settings, ChunkingStrategy
from memory_system.config.models import MemoryType, IntentType, ProcessedQuery, MemorySource
from memory_system.pipeline import MemoryPipeline
from memory_system.memory_router.router import RoutingDecision

# ---------------------------------------------------------------------------
# Test Data
# ---------------------------------------------------------------------------

TEST_DOCUMENT = """
Project Onboarding Brief and Status Report.

Alice Johnson is the lead architect for Project Phoenix. Project Phoenix is a distributed ML training platform targeting Q3 2025. It is designed to run training jobs across thousands of nodes efficiently.

Project Alpha is a secure payment processing gateway led by Charlie Brown. It implements state-of-the-art PCI-DSS compliance protocols and supports instant settlements.

Project Delta focuses on visual object detection for autonomous warehouse robots. The robots use real-time cameras and LiDAR sensors to navigate without human supervision.

Bob Smith is a senior developer who prefers Python, Go, and Rust for backend coding. He maintains the microservices that power our core retrieval engines.
"""

EVAL_DATA = [
    {
        "query": "Who is the lead architect for Project Phoenix?",
        "expected_substring": "Alice Johnson"
    },
    {
        "query": "What is the training platform targeting Q3 2025?",
        "expected_substring": "distributed ML training platform"
    },
    {
        "query": "Who leads the secure payment processing gateway Project Alpha?",
        "expected_substring": "Charlie Brown"
    },
    {
        "query": "Which project handles visual object detection for warehouse robots?",
        "expected_substring": "Project Delta"
    },
    {
        "query": "What backend languages does Bob Smith prefer?",
        "expected_substring": "Python, Go, and Rust"
    }
]

# ---------------------------------------------------------------------------
# Evaluation Core
# ---------------------------------------------------------------------------

def run_evaluation(strategy: ChunkingStrategy, use_mmr: bool) -> dict:
    # 1. Update settings
    settings = get_settings()
    settings.chunking.strategy = strategy
    settings.retrieval.mmr_lambda = 0.5 if use_mmr else 1.0  # lambda=1.0 is pure relevance
    settings.retrieval.top_k = 5
    settings.retrieval.mmr_k = 3
    settings.retrieval.similarity_threshold = 0.1  # Low threshold for evaluation purposes

    # Ensure directories exist
    settings.ensure_dirs()

    # 2. Build pipeline
    pipeline = MemoryPipeline.build()

    # Reset collection for clean evaluation
    try:
        pipeline._ltm._client.delete_collection("eval_store")
        pipeline._ltm._collection = pipeline._ltm._client.get_or_create_collection(
            name="eval_store",
            metadata={"hnsw:space": "cosine"},
        )
    except Exception:
        pass

    # 3. Store document
    pipeline.store_document(
        text=TEST_DOCUMENT.strip(),
        source="eval_doc.txt",
    )

    # Allow time for index sync (Chroma persistent client is immediate but good practice)
    time_sleep = 0.5
    import time
    time.sleep(time_sleep)

    hits_at_1 = 0
    hits_at_3 = 0
    reciprocal_ranks = []

    # 4. Evaluate queries
    for item in EVAL_DATA:
        query = item["query"]
        expected = item["expected_substring"].lower()

        # Build processed query & routing decision manually to force long-term retrieval
        processed = ProcessedQuery(
            original_query=query,
            rewritten_query=query,
            intent=IntentType.FACTUAL_RECALL,
            requires_memory=True,
        )
        routing = RoutingDecision(
            use_short_term=False,
            use_long_term=True,
            use_external_docs=False,
            sources=[MemorySource.LONG_TERM],
        )

        # Retrieve
        result = pipeline._retriever.retrieve(
            processed_query=processed,
            routing=routing,
            session_id="eval-sess",
        )

        chunks = result.chunks
        
        # Calculate ranks
        found_rank = None
        for rank, chunk in enumerate(chunks, 1):
            if expected in chunk.content.lower():
                found_rank = rank
                break

        if found_rank is not None:
            if found_rank == 1:
                hits_at_1 += 1
            if found_rank <= 3:
                hits_at_3 += 1
            reciprocal_ranks.append(1.0 / found_rank)
        else:
            reciprocal_ranks.append(0.0)

    num_queries = len(EVAL_DATA)
    return {
        "hit_rate_at_1": hits_at_1 / num_queries,
        "hit_rate_at_3": hits_at_3 / num_queries,
        "mrr": np.mean(reciprocal_ranks)
    }

# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def main():
    print("============================================================")
    print("        LocalMemoryAI — Retrieval Evaluation Runner")
    print("============================================================\n")

    print("Running Run 1: Recursive Chunker + MMR (Default)...")
    res_default = run_evaluation(ChunkingStrategy.RECURSIVE, use_mmr=True)

    print("Running Run 2: Semantic Chunker + MMR...")
    res_semantic = run_evaluation(ChunkingStrategy.SEMANTIC, use_mmr=True)

    print("Running Run 3: Recursive Chunker without MMR (Pure Relevance)...")
    res_pure = run_evaluation(ChunkingStrategy.RECURSIVE, use_mmr=False)

    print("\n======================= RESULTS TABLE =======================\n")
    print("| Configuration | Hit Rate @ 1 | Hit Rate @ 3 | MRR |")
    print("| :--- | :---: | :---: | :---: |")
    print(f"| Recursive + MMR (Default) | {res_default['hit_rate_at_1']:.2%} | {res_default['hit_rate_at_3']:.2%} | {res_default['mrr']:.3f} |")
    print(f"| Semantic + MMR | {res_semantic['hit_rate_at_1']:.2%} | {res_semantic['hit_rate_at_3']:.2%} | {res_semantic['mrr']:.3f} |")
    print(f"| Recursive (No MMR) | {res_pure['hit_rate_at_1']:.2%} | {res_pure['hit_rate_at_3']:.2%} | {res_pure['mrr']:.3f} |")
    print("\n============================================================\n")
    print("Copy this table into your presentation slides!")

if __name__ == "__main__":
    main()

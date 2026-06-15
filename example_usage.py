#!/usr/bin/env python3
"""
example_usage.py — Demonstrates the full LocalMemoryAI pipeline.

Run with Ollama (default):
    python example_usage.py

Run with HuggingFace TinyLlama:
    LLM_BACKEND=huggingface python example_usage.py
"""

from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------------------
# Quick-start: set sensible defaults without a .env file
# ---------------------------------------------------------------------------
os.environ.setdefault("CHROMA_PERSIST_DIRECTORY", "./data/example_chromadb")
os.environ.setdefault("EMBED_MODEL_NAME", "all-MiniLM-L6-v2")
os.environ.setdefault("EMBED_DEVICE", "cpu")
os.environ.setdefault("LLM_BACKEND", "ollama")
os.environ.setdefault("LLM_OLLAMA_MODEL", "llama3.2")
os.environ.setdefault("OBS_LOG_LEVEL", "INFO")

from memory_system.config.models import MemoryType
from memory_system.pipeline import MemoryPipeline


def print_separator(label: str = "") -> None:
    print("\n" + "=" * 60)
    if label:
        print(f"  {label}")
        print("=" * 60)


def main() -> None:
    print_separator("Initialising MemoryPipeline")
    pipeline = MemoryPipeline.build()
    print("✓ Pipeline ready\n")

    session_id = "demo-session-001"

    # -----------------------------------------------------------------------
    # 1. Store some long-term memories
    # -----------------------------------------------------------------------
    print_separator("1. Storing Long-Term Memories")

    pipeline.store_memory(
        content="Alice Johnson is the lead architect for Project Phoenix.",
        memory_type=MemoryType.USER_FACT,
        source="onboarding",
    )
    pipeline.store_memory(
        content="Project Phoenix is a distributed ML training platform targeting Q3 2025.",
        memory_type=MemoryType.PROJECT_INFO,
        source="project_brief",
    )
    pipeline.store_memory(
        content=(
            "Previous session summary: User asked about RAG architectures, "
            "specifically ChromaDB integration and MMR re-ranking strategies."
        ),
        memory_type=MemoryType.CONVERSATION_SUMMARY,
        source="summariser",
    )
    print("✓ Stored 3 long-term memories")

    # -----------------------------------------------------------------------
    # 2. Store a document (chunked automatically)
    # -----------------------------------------------------------------------
    print_separator("2. Storing External Document (chunked)")

    technical_doc = """
    Retrieval-Augmented Generation (RAG) is a technique that enhances Large Language Models
    by providing them with relevant external information at inference time.

    The RAG pipeline typically consists of:
    1. An offline indexing phase where documents are chunked and embedded into a vector store.
    2. An online retrieval phase where a user query is embedded, and the top-K most similar
       chunks are retrieved using approximate nearest-neighbour search.
    3. A generation phase where the LLM is provided with the retrieved chunks as context
       alongside the original query.

    Key advantages of RAG over pure parametric LLMs include:
    - Up-to-date knowledge without retraining
    - Factual grounding and reduced hallucination
    - Source attribution and transparency
    - Cost-effective compared to fine-tuning

    ChromaDB is a popular open-source vector database that supports local persistence,
    cosine similarity search, and metadata filtering — making it ideal for RAG systems.
    """

    chunk_ids = pipeline.store_document(
        text=technical_doc.strip(),
        source="rag_technical_doc.txt",
    )
    print(f"✓ Stored document in {len(chunk_ids)} chunks")

    # -----------------------------------------------------------------------
    # 3. Multi-turn conversation
    # -----------------------------------------------------------------------
    print_separator("3. Multi-Turn Conversation")

    conversations = [
        "What is RAG and how does it work?",
        "Who is the lead on Project Phoenix?",
        "What were we discussing about ChromaDB in our last session?",
        "Can you explain MMR reranking?",
        "What is 15 * 7?",  # Simple math — should skip retrieval
    ]

    for msg in conversations:
        print(f"\n[USER]: {msg}")
        response = pipeline.chat(session_id=session_id, message=msg)

        print(f"[ASSISTANT]: {response.answer}")
        print(
            f"  → Intent: {response.processed_query.intent.value} | "
            f"  Entities: {response.processed_query.entities} | "
            f"  Chunks retrieved: {len(response.retrieval_result.chunks)} | "
            f"  Total latency: {response.total_latency_ms:.0f}ms"
        )

    # -----------------------------------------------------------------------
    # 4. Direct memory search
    # -----------------------------------------------------------------------
    print_separator("4. Direct Memory Search")

    results = pipeline.search_memory(
        query="Who is working on the ML platform?",
        top_k=3,
        similarity_threshold=0.2,
    )
    print(f"Found {len(results)} results:")
    for r in results:
        print(f"  [{r.score:.3f}] {r.content[:80]}...")

    # -----------------------------------------------------------------------
    # 5. Memory statistics
    # -----------------------------------------------------------------------
    print_separator("5. Memory Statistics")

    stats = pipeline.memory_stats()
    print(f"Total documents : {stats['total_documents']}")
    print(f"By type         : {stats['by_memory_type']}")
    print(f"Collection      : {stats['collection_name']}")
    print(f"Embedding model : {stats['embedding_model']}")
    print(f"Active sessions : {stats['active_sessions']}")

    print_separator("Done!")
    print("The full pipeline ran successfully. 🎉")


if __name__ == "__main__":
    main()

# LocalMemoryAI — Architecture & Design Reference

## System Architecture

```mermaid
flowchart TD
    U([User Query]) --> QP

    subgraph QP[Query Processor]
        IC[Intent Classifier]
        EE[Entity Extractor]
        CD[Coreference Detector]
        MND[Memory Need Detector]
        QR[Query Rewriter]
        IC --> MND
        EE --> MND
        CD --> MND
        MND --> QR
    end

    QP -->|ProcessedQuery| MR

    subgraph MR[Memory Router]
        RT{Routing Table}
        RT -->|factual_recall| LTM_R["Route to LTM"]
        RT -->|conversation| STM_R["Route to STM"]
        RT -->|project| BOTH_R["Route to STM + LTM"]
        RT -->|document_qa| EXT_R["Route to LTM + ExtDoc"]
        RT -->|simple_math| SKIP[Skip Retrieval]
    end

    MR -->|RoutingDecision| RET

    subgraph RET[Retrieval Pipeline]
        STM[("Short-Term Memory (chat history)")]
        LTM[("Long-Term Memory (ChromaDB)")]
        EXT[("External Docs (chunked)")]
        STM --> CAND
        LTM --> CAND
        EXT --> CAND
        CAND[Candidate Pool] --> TH[Threshold Filter]
        TH --> MMR[MMR Re-ranking]
    end

    RET -->|RetrievalResult| CB

    subgraph CB[Context Builder]
        MERGE[Merge Sources]
        DEDUP[Deduplicate]
        RANK[Rank by Score]
        TRIM[Token Budget Trim]
        MERGE --> DEDUP --> RANK --> TRIM
    end

    CB -->|BuiltContext| LLM

    subgraph LLM[Local LLM]
        OL["Ollama (llama3.2 / mistral)"]
        HF["HuggingFace (TinyLlama / LLaMA)"]
        LC["llama-cpp-python (GGUF models)"]
    end

    LLM -->|LLMResponse| ANS([Final Answer])

    style U fill:#4f46e5,color:#fff
    style ANS fill:#059669,color:#fff
    style SKIP fill:#dc2626,color:#fff
```

---

## Component Interaction Diagram

```mermaid
sequenceDiagram
    actor User
    participant API as FastAPI Server
    participant Pipeline as MemoryPipeline
    participant QP as QueryProcessor
    participant Router as MemoryRouter
    participant Ret as Retriever
    participant STM as ShortTermMemory
    participant LTM as LongTermMemory
    participant MMR as MMRReranker
    participant CTX as ContextBuilder
    participant LLM as LocalLLM

    User->>API: POST /chat
    API->>Pipeline: chat(session_id, message)
    Pipeline->>QP: process(message)
    QP-->>Pipeline: ProcessedQuery
    Pipeline->>Router: route(processed_query)
    Router-->>Pipeline: RoutingDecision

    alt requires_memory
        Pipeline->>Ret: retrieve(query, routing, session_id)
        Ret->>STM: get_recent_turns(session_id)
        STM-->>Ret: List[ChatMessage]
        Ret->>LTM: search(query, top_k=10)
        LTM-->>Ret: List[RetrievedChunk]
        Ret->>MMR: rerank(query, candidates, k=5)
        MMR-->>Ret: diverse chunks
        Ret-->>Pipeline: RetrievalResult
    else skip retrieval
        Pipeline-->>Pipeline: Empty RetrievalResult
    end

    Pipeline->>CTX: build(retrieval, history, system_prompt)
    CTX-->>Pipeline: BuiltContext
    Pipeline->>LLM: generate_from_context(context, query)
    LLM-->>Pipeline: LLMResponse
    Pipeline->>STM: add_message(USER + ASSISTANT)
    Pipeline-->>API: ChatResponse
    API-->>User: JSON response
```

---

## Routing Table

| Intent | Short-Term | Long-Term | External Docs | Reason |
|--------|-----------|-----------|---------------|--------|
| `factual_recall` | No | Yes | No | Knowledge in vector store |
| `conversation_continuation` | Yes | No | No | Need recent context |
| `project_continuation` | Yes | Yes | No | Both history and facts |
| `document_qa` | No | Yes | Yes | Doc chunks in LTM |
| `simple_reasoning` | No | No | No | No retrieval needed |
| `creative` | Yes | Yes | No | May need context |
| `unknown` | Yes | Yes | No | Fallback: retrieve all |
| **+ coreferences** | **always Yes** | — | — | Pronouns need context |

---

## Data Flow Models

### ProcessedQuery
```json
{
  "original_query": "What did he say about the Alpha project?",
  "rewritten_query": "Project details and history: Previous conversation context: What did he say about the Alpha project?",
  "intent": "project_continuation",
  "entities": ["Alpha"],
  "requires_memory": true,
  "conversation_references": ["he"],
  "confidence": 1.0
}
```

### RetrievalResult
```json
{
  "query": "...",
  "chunks": [
    {
      "id": "abc123",
      "content": "[Source: Long Term | Score: 0.87] Alice leads Project Alpha...",
      "score": 0.87,
      "memory_source": "long_term",
      "memory_type": "project_info"
    }
  ],
  "sources_used": ["short_term", "long_term"],
  "latency_ms": 38.4,
  "total_candidates": 10,
  "after_threshold": 7,
  "after_mmr": 5,
  "diagnostics": {
    "threshold": 0.3,
    "mmr_lambda": 0.5,
    "routing": "Intent project_continuation -> STM=True, LTM=True"
  }
}
```

---

## MMR Algorithm

**Maximal Marginal Relevance** selects documents balancing relevance and diversity:

```
Score(d) = lambda * sim(d, query) - (1 - lambda) * max_{s in Selected} sim(d, s)
```

| Lambda | Behaviour |
|--------|-----------|
| `1.0` | Pure relevance (greedy top-K) |
| `0.5` | Balanced (default) |
| `0.0` | Pure diversity |

---

## Embedding Model Comparison

| Model | Size | Speed | Quality | Best For |
|-------|------|-------|---------|----------|
| `all-MiniLM-L6-v2` | 80MB | Fast | Good | Default, fast prototyping |
| `BAAI/bge-small-en-v1.5` | 130MB | Medium | Very Good | Balanced use |
| `BAAI/bge-base-en-v1.5` | 440MB | Slow | Excellent | Best retrieval accuracy |
| `intfloat/e5-base-v2` | 440MB | Slow | Excellent | Multilingual + accuracy |

---

## Token Budget Allocation

```
Total LLM Context: ~4096 tokens
├── System Prompt:     ~100 tokens (fixed)
├── Context Budget:   3000 tokens (configurable via CTX_MAX_CONTEXT_TOKENS)
│   ├── Retrieved chunks (ranked by score, deduped above 0.85 similarity)
│   └── External document snippets
└── Short-Term History: remainder (recent turns, oldest trimmed first)
```

---

## File Map

| File | Role |
|------|------|
| [pipeline.py](file:///c:/Users/nishi/OneDrive/Desktop/ARGMT/memory_system/pipeline.py) | Top-level orchestrator, DI wiring |
| [processor.py](file:///c:/Users/nishi/OneDrive/Desktop/ARGMT/memory_system/query_processor/processor.py) | Query preprocessing (5 sub-components) |
| [router.py](file:///c:/Users/nishi/OneDrive/Desktop/ARGMT/memory_system/memory_router/router.py) | Intent-based routing table |
| [short_term.py](file:///c:/Users/nishi/OneDrive/Desktop/ARGMT/memory_system/memory/short_term.py) | Sliding-window chat history |
| [long_term.py](file:///c:/Users/nishi/OneDrive/Desktop/ARGMT/memory_system/memory/long_term.py) | ChromaDB wrapper |
| [chunker.py](file:///c:/Users/nishi/OneDrive/Desktop/ARGMT/memory_system/retrieval/chunker.py) | Recursive / Semantic / Fixed chunkers |
| [embeddings.py](file:///c:/Users/nishi/OneDrive/Desktop/ARGMT/memory_system/retrieval/embeddings.py) | SentenceTransformers + BGE/E5 prefixes |
| [reranker.py](file:///c:/Users/nishi/OneDrive/Desktop/ARGMT/memory_system/retrieval/reranker.py) | MMR with NumPy |
| [retriever.py](file:///c:/Users/nishi/OneDrive/Desktop/ARGMT/memory_system/retrieval/retriever.py) | Unified retrieval orchestrator |
| [builder.py](file:///c:/Users/nishi/OneDrive/Desktop/ARGMT/memory_system/context/builder.py) | Dedup, rank, token-trim, format prompt |
| [local_llm.py](file:///c:/Users/nishi/OneDrive/Desktop/ARGMT/memory_system/llm/local_llm.py) | Ollama / HF / llama-cpp backends |
| [server.py](file:///c:/Users/nishi/OneDrive/Desktop/ARGMT/memory_system/api/server.py) | FastAPI REST API |
| [settings.py](file:///c:/Users/nishi/OneDrive/Desktop/ARGMT/memory_system/config/settings.py) | Pydantic Settings (env-driven) |
| [models.py](file:///c:/Users/nishi/OneDrive/Desktop/ARGMT/memory_system/config/models.py) | All shared Pydantic schemas |
| [observability.py](file:///c:/Users/nishi/OneDrive/Desktop/ARGMT/memory_system/config/observability.py) | Logging, latency, token tracking |

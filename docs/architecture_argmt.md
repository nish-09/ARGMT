# Adaptive Relevance-Guided Memory Transformer (ARGMT)

## 1. System Overview

ARGMT is an advanced, memory-augmented RAG system designed for context-aware, multi-turn interactions. It extends standard RAG by introducing **Adaptive Relevance Scoring**, **Dynamic Retrieval Depth**, and a **Consolidation Engine** to mimic human memory decay, consolidation, and reinforcement.

## 2. Core Components

### 2.1 Query Processor
Parses the incoming user query to extract:
- Intent (e.g., Factual Recall, Project Context, Conversation Continuation)
- Entities (Proper nouns, topics)
- Coreferences (Resolving "it", "they" based on context)
- Needs Memory (Boolean flag indicating if retrieval is necessary)

### 2.2 Memory Router
Decides which memory stores to query based on the intent:
- **Short-Term Memory (STM):** Recent conversation history.
- **Long-Term Memory (LTM):** Persistent knowledge, documents, and past project context.
- Can skip retrieval entirely for simple queries (e.g., "Hello", "1+1").

### 2.3 Dynamic Depth Controller
Adjusts the number of candidate chunks retrieved (`top_k`) and the final number of chunks injected into the prompt (`mmr_k`). Depth is determined by query complexity, intent type, and entity count.

### 2.4 Retriever
Fetches raw candidates from STM and LTM using semantic similarity and BM25 (hybrid retrieval). 

### 2.5 Adaptive Relevance Scorer
Scores each retrieved candidate using a weighted combination of:
1. **Semantic Similarity:** Vector distance between query and chunk.
2. **Recency:** Time elapsed since the memory was created or last accessed.
3. **Importance:** Inherent value of the memory (updated via feedback).
4. **Frequency:** How often the memory has been accessed.

### 2.6 MMR Re-ranker
Applies Maximum Marginal Relevance (MMR) to the adaptively scored candidates to ensure diversity in the final context window, minimizing redundant information.

### 2.7 Context Builder & LLM
Assembles the final prompt containing the system instructions, conversation history, and the retrieved, re-ranked context chunks. Passes the prompt to a local LLM (e.g., via Ollama).

### 2.8 Feedback Analyzer & Memory Updater
Analyzes the LLM's response against the user query and retrieved chunks to generate implicit feedback signals (Confirm, Correct, Ignore). The `MemoryUpdater` adjusts the `importance_score` of LTM chunks based on these signals.

### 2.9 Consolidation Engine
Runs periodically (e.g., every 5 turns) to:
- Promote high-frequency/high-importance STM memories to LTM.
- Deduplicate similar memories in LTM.
- Expire (remove) stale, low-importance memories from LTM.

## 3. Data Flow (Sequence)

```mermaid
sequenceDiagram
    actor User
    participant Graph as LangGraph Pipeline
    participant QP as Query Processor
    participant MR as Memory Router
    participant DC as Depth Controller
    participant RET as Retriever
    participant AS as Adaptive Scorer
    participant RER as MMR Re-ranker
    participant LLM as Local LLM
    participant LTM as Long-Term Memory
    
    User->>Graph: Send Query
    Graph->>QP: process(query)
    QP-->>Graph: ProcessedQuery
    
    Graph->>MR: route(ProcessedQuery)
    MR-->>Graph: RoutingDecision
    
    alt skip_retrieval == False
        Graph->>DC: get_depth(ProcessedQuery)
        DC-->>Graph: RetrievalDepth(top_k, mmr_k)
        
        Graph->>RET: retrieve(ProcessedQuery, RoutingDecision)
        RET->>LTM: fetch(top_k)
        LTM-->>RET: raw_candidates
        RET-->>Graph: RetrievalResult
        
        Graph->>AS: score_all(raw_candidates)
        AS-->>Graph: scored_candidates
        
        Graph->>RER: rerank(scored_candidates, mmr_k)
        RER-->>Graph: context_chunks
    end
    
    Graph->>LLM: generate(context_chunks, ProcessedQuery)
    LLM-->>Graph: LLMResponse
    
    Graph->>Graph: Feedback & Consolidation (Async)
    Graph-->>User: Final Answer
```

## 4. Class Structure

```mermaid
classDiagram
    class MemoryPipeline {
        <<interface>>
        +chat(session_id, message) ChatResponse
    }
    
    class ARGMTPipeline {
        +chat(session_id, message) ChatResponse
        +llm_stream(session_id, message)
    }
    MemoryPipeline <|-- ARGMTPipeline
    
    class AdaptiveRelevanceScorer {
        -w_semantic: float
        -w_recency: float
        -w_importance: float
        -w_frequency: float
        +score_all(query_emb, candidates) List~RetrievedChunk~
    }
    
    class DynamicDepthController {
        +get_depth(query) RetrievalDepth
    }
    
    class ConsolidationEngine {
        +maybe_consolidate(session, turn_count)
        +run()
    }
    
    class FeedbackAnalyzer {
        +analyze(query, answer, chunks) List~FeedbackSignal~
    }
    
    class MemoryUpdater {
        +apply_batch(signals)
    }
    
    ARGMTPipeline *-- AdaptiveRelevanceScorer
    ARGMTPipeline *-- DynamicDepthController
    ARGMTPipeline *-- ConsolidationEngine
    ARGMTPipeline *-- FeedbackAnalyzer
    ARGMTPipeline *-- MemoryUpdater
```

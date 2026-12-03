# LocalMemoryAI 🧠

**Production-ready local-first memory architecture for AI assistants.**

Supports TinyLlama, LLaMA, Ollama, and HuggingFace models with a full retrieval-augmented generation (RAG) pipeline, ChromaDB vector storage, and a FastAPI REST interface. Now includes a **premium SaaS-styled React & Tailwind CSS Frontend**!

---

## Quick Start (Installation Guide)

### 1. Python Backend Setup

Install the Python dependencies and configure your `.env`:
```bash
pip install -r requirements.txt
cp .env.example .env
# Edit .env to set your LLM backend, model names, etc.
```

> **GPU / CUDA Note:** Plain `pip install -r requirements.txt` installs the CPU build of PyTorch by default. To enable CUDA acceleration on NVIDIA GPUs (tested on RTX 3060 with CUDA 12.6), install the CUDA build first:
> ```bash
> pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu126
> ```

### 2. Start Ollama (recommended)

If using Ollama as your LLM backend:
```bash
# Install Ollama from https://ollama.com
ollama pull llama3.2
ollama serve
```

### 3. Frontend Setup

Install Node dependencies and build the static frontend:
```bash
cd frontend
npm install
npm run build
cd ..
```

### 4. Start the Unified Server

Run the FastAPI backend, which will serve both the REST API (under `/api`) and the React frontend on the root path:
```bash
uvicorn memory_system.api.server:app --host 0.0.0.0 --port 8080
```
Open your browser and navigate to **http://localhost:8080** to view the LocalMemoryAI dashboard!

---

## System Architecture

![System Architecture](sys_arch.png)

---

## Component Interaction Diagram

![Component Interaction](interact.png)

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
| `frontend/` | React / Tailwind CSS SPA application |
| `pipeline.py` | Top-level orchestrator, DI wiring |
| `processor.py` | Query preprocessing (5 sub-components) |
| `router.py` | Intent-based routing table |
| `short_term.py` | Sliding-window chat history |
| `long_term.py` | ChromaDB wrapper |
| `chunker.py` | Recursive / Semantic / Fixed chunkers |
| `embeddings.py` | SentenceTransformers + BGE/E5 prefixes |
| `reranker.py` | MMR with NumPy |
| `retriever.py` | Unified retrieval orchestrator |
| `builder.py` | Dedup, rank, token-trim, format prompt |
| `local_llm.py` | Ollama / HF / llama-cpp backends |
| `server.py` | FastAPI REST API + Frontend Static serving |
| `settings.py` | Pydantic Settings (env-driven) |
| `models.py` | All shared Pydantic schemas |
| `observability.py` | Logging, latency, token tracking |

---

## Switching LLM Backends

### Ollama
```bash
LLM_BACKEND=ollama
LLM_OLLAMA_MODEL=llama3.2  # or mistral, gemma, etc.
```

### HuggingFace (TinyLlama)
```bash
LLM_BACKEND=huggingface
LLM_HF_MODEL_NAME=TinyLlama/TinyLlama-1.1B-Chat-v1.0
LLM_HF_DEVICE_MAP=auto
```

### llama-cpp-python (GGUF)
```bash
pip install llama-cpp-python
# Then in code:
from memory_system.llm.local_llm import LlamaCppLLM, LLMConfig
llm = LlamaCppLLM(cfg, model_path="./models/llama-3.2-3b.gguf")
```

---

## Observability

All pipeline operations are logged with structured fields:

```
2024-01-15T10:30:00 | INFO     | retrieval | query='...' sources=['long_term'] candidates=10 returned=5 latency=42.3ms
2024-01-15T10:30:00 | INFO     | pipeline  | chat done | session='abc' total=850ms retrieval=42ms llm=790ms
```

Response objects include full diagnostics:

```json
{
  "retrieval_result": {
    "total_candidates": 10,
    "after_threshold": 7,
    "after_mmr": 5,
    "latency_ms": 42.3,
    "diagnostics": {
      "threshold": 0.3,
      "mmr_lambda": 0.5,
      "routing": "Intent 'factual_recall' → STM=False, LTM=True, ExtDoc=False"
    }
  }
}
```

---

## License

MIT

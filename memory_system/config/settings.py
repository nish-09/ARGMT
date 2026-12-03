"""
Global configuration for the Memory System.
Uses Pydantic Settings for environment-variable-driven configuration.

ARGMT Extensions
----------------
* ARGMTConfig          — adaptive scoring weights and learning rate
* ConsolidationConfig  — consolidation engine thresholds and scheduling
* RetrievalDepthConfig — dynamic top-k per intent type
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class EmbeddingModelName(str, Enum):
    MINILM = "all-MiniLM-L6-v2"
    BGE_SMALL = "BAAI/bge-small-en-v1.5"
    BGE_BASE = "BAAI/bge-base-en-v1.5"
    BGE_LARGE = "BAAI/bge-large-en-v1.5"
    E5_SMALL = "intfloat/e5-small-v2"
    E5_BASE = "intfloat/e5-base-v2"
    E5_LARGE = "intfloat/e5-large-v2"


class LLMBackend(str, Enum):
    OLLAMA = "ollama"
    HUGGINGFACE = "huggingface"
    LLAMA_CPP = "llama_cpp"


class ChunkingStrategy(str, Enum):
    RECURSIVE = "recursive"
    SEMANTIC = "semantic"
    FIXED = "fixed"


# ---------------------------------------------------------------------------
# Sub-configs (existing)
# ---------------------------------------------------------------------------

class ChromaDBConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CHROMA_", extra="ignore")

    host: str = Field(default="localhost", description="ChromaDB host")
    port: int = Field(default=8000, description="ChromaDB port")
    persist_directory: str = Field(
        default="./data/chromadb", description="Local persistence path"
    )
    collection_name: str = Field(
        default="memory_store", description="Default collection"
    )
    use_persistent_client: bool = Field(
        default=True, description="Use local persistent client vs HTTP"
    )


class EmbeddingConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="EMBED_", extra="ignore")

    model_name: EmbeddingModelName = Field(
        default=EmbeddingModelName.MINILM,
        description="Sentence-transformer model to use",
    )
    device: str = Field(default="cpu", description="Torch device: cpu | cuda | mps")
    batch_size: int = Field(default=32, description="Embedding batch size")
    cache_dir: Optional[str] = Field(
        default="./data/model_cache", description="HuggingFace cache dir"
    )
    normalize_embeddings: bool = Field(
        default=True, description="L2-normalize embeddings before storing"
    )


class RetrievalConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RETRIEVAL_", extra="ignore")

    top_k: int = Field(default=10, description="Number of candidates to fetch")
    mmr_k: int = Field(default=5, description="Final docs after MMR re-ranking")
    mmr_lambda: float = Field(
        default=0.5, description="MMR lambda (0=diversity, 1=relevance)"
    )
    similarity_threshold: float = Field(
        default=0.3, description="Minimum cosine similarity to keep a result"
    )
    include_diagnostics: bool = Field(
        default=True, description="Attach retrieval diagnostics to results"
    )


class ChunkingConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CHUNK_", extra="ignore")

    strategy: ChunkingStrategy = Field(
        default=ChunkingStrategy.RECURSIVE, description="Chunking strategy"
    )
    chunk_size: int = Field(default=512, description="Target chunk size in tokens")
    chunk_overlap: int = Field(default=64, description="Overlap between chunks")
    separators: List[str] = Field(
        default=["\n\n", "\n", ". ", " ", ""],
        description="Recursive split separators",
    )
    min_chunk_size: int = Field(
        default=50, description="Minimum chunk size (chars) to keep"
    )


class ShortTermMemoryConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="STM_", extra="ignore")

    max_turns: int = Field(default=20, description="Max conversation turns to retain")
    max_tokens: int = Field(
        default=4096, description="Token budget for short-term context"
    )
    tokens_per_char: float = Field(
        default=0.25, description="Approximate chars-per-token ratio"
    )


class LLMConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LLM_", extra="ignore")

    backend: LLMBackend = Field(
        default=LLMBackend.OLLAMA, description="LLM backend to use"
    )
    # Ollama
    ollama_base_url: str = Field(
        default="http://localhost:11434", description="Ollama API base URL"
    )
    ollama_model: str = Field(default="llama3.2", description="Ollama model name")
    # HuggingFace
    hf_model_name: str = Field(
        default="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        description="HuggingFace model ID",
    )
    hf_device_map: str = Field(default="auto", description="Device map for HF model")
    hf_load_in_4bit: bool = Field(default=False, description="Enable 4-bit quantization")
    # Generation
    max_new_tokens: int = Field(default=512, description="Max tokens to generate")
    temperature: float = Field(default=0.7, description="Sampling temperature")
    top_p: float = Field(default=0.9, description="Top-p sampling")
    system_prompt: str = Field(
        default=(
            "You are a helpful AI assistant with access to memory about past "
            "conversations and documents. Use the provided context to answer "
            "accurately. If you don't know something, say so."
        ),
        description="Default system prompt",
    )


class ContextBuilderConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CTX_", extra="ignore")

    max_context_tokens: int = Field(
        default=3000, description="Max tokens allocated to context"
    )
    dedup_threshold: float = Field(
        default=0.85, description="Cosine similarity above which chunks are deduped"
    )
    include_source_citations: bool = Field(
        default=True, description="Append [source] tags to chunks"
    )


class ObservabilityConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="OBS_", extra="ignore")

    log_level: str = Field(default="INFO", description="Python logging level")
    log_file: Optional[str] = Field(
        default="./logs/memory_system.log", description="Log file path"
    )
    enable_latency_tracking: bool = Field(default=True)
    enable_token_tracking: bool = Field(default=True)
    enable_retrieval_logging: bool = Field(default=True)


# ---------------------------------------------------------------------------
# ARGMT: New Sub-configs
# ---------------------------------------------------------------------------


class ARGMTConfig(BaseSettings):
    """
    Configuration for the Adaptive Relevance Scoring Engine.

    Scoring formula:
        FinalScore = w1·SemanticSim + w2·RecencyScore + w3·ImportanceScore + w4·FrequencyScore

    Weights must sum to 1.0. They are normalised at runtime if they don't.
    """

    model_config = SettingsConfigDict(env_prefix="ARGMT_", extra="ignore")

    # Scoring weights
    w1_semantic: float = Field(
        default=0.40,
        ge=0.0,
        le=1.0,
        description="Weight for semantic similarity component",
    )
    w2_recency: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Weight for recency score component",
    )
    w3_importance: float = Field(
        default=0.25,
        ge=0.0,
        le=1.0,
        description="Weight for importance score component",
    )
    w4_frequency: float = Field(
        default=0.10,
        ge=0.0,
        le=1.0,
        description="Weight for access frequency component",
    )

    # Recency decay
    recency_decay_lambda: float = Field(
        default=0.05,
        gt=0.0,
        description="Exponential decay rate λ for recency: exp(-λ·days). Larger = faster decay.",
    )

    # Feedback learning rate
    alpha: float = Field(
        default=0.1,
        gt=0.0,
        le=1.0,
        description="Learning rate for importance_score updates: importance += alpha * signal",
    )

    # Frequency normalization cap
    max_access_frequency: int = Field(
        default=100,
        gt=0,
        description="Cap for access_frequency normalization (freq/max_freq → [0,1])",
    )

    # Minimum importance score (never decay below this)
    min_importance_score: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="Floor for importance_score after negative feedback",
    )

    # Maximum importance score
    max_importance_score: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Ceiling for importance_score after positive feedback",
    )

    # Whether to enable adaptive scoring (can be toggled off for A/B testing)
    enabled: bool = Field(
        default=True,
        description="If False, falls back to raw cosine similarity ranking",
    )


class RouterConfig(BaseSettings):
    """Configuration for the MemoryRouter."""

    model_config = SettingsConfigDict(env_prefix="ROUTER_", extra="ignore")

    mode: str = Field(
        default="rule",
        description="Routing mode: rule | adaptive | always | never",
    )
    config_path: str = Field(
        default="configs/router_default.json",
        description="Path to trained AdaptiveLogisticRouter JSON weights",
    )
    threshold: Optional[float] = Field(
        default=None,
        description="Optional override for p_retrieve threshold tau_skip",
    )


class RetrievalDepthConfig(BaseSettings):
    """
    Dynamic top-k retrieval depth settings per intent type.

    Depth also scales with query complexity. The final top_k is:
        base_k + round(complexity_score * complexity_boost)
    """

    model_config = SettingsConfigDict(env_prefix="DEPTH_", extra="ignore")

    # Base top-k per intent type (environment variables use DEPTH_ prefix + intent name)
    simple_k: int = Field(default=3, description="Top-K for simple_reasoning/creative")
    factual_k: int = Field(default=8, description="Top-K for factual_recall")
    conversation_k: int = Field(default=5, description="Top-K for conversation_continuation")
    project_k: int = Field(default=12, description="Top-K for project_continuation/document_qa")
    research_k: int = Field(default=20, description="Top-K for unknown/research queries")

    # MMR final-k fractions (mmr_k = ceil(top_k * mmr_fraction))
    mmr_fraction: float = Field(
        default=0.6,
        gt=0.0,
        le=1.0,
        description="Fraction of top_k to keep after MMR",
    )

    # Complexity scaling
    complexity_boost: int = Field(
        default=5,
        ge=0,
        description="Extra candidates added at max complexity (complexity_score=1.0)",
    )


class ConsolidationConfig(BaseSettings):
    """
    Configuration for the Memory Consolidation Engine.

    Controls promotion, expiry, deduplication, and scheduling.
    """

    model_config = SettingsConfigDict(env_prefix="CONSOLIDATION_", extra="ignore")

    # Promotion: STM → LTM
    promotion_access_threshold: int = Field(
        default=3,
        gt=0,
        description="Min access_frequency for STM→LTM promotion",
    )
    promotion_importance_threshold: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="Min importance_score for forced LTM promotion",
    )

    # Expiry: LTM deletion
    expiry_importance_threshold: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description="LTM entries below this importance are candidates for expiry",
    )
    expiry_days_threshold: int = Field(
        default=30,
        gt=0,
        description="Days since last_accessed before low-importance entry expires",
    )

    # Deduplication: merge similar memories
    dedup_similarity_threshold: float = Field(
        default=0.92,
        ge=0.0,
        le=1.0,
        description="Cosine similarity above which two LTM entries are merged",
    )

    # Scheduling: how often to consolidate
    consolidation_turn_interval: int = Field(
        default=10,
        gt=0,
        description="Trigger consolidation every N conversation turns",
    )

    # Importance boost on retrieval
    retrieval_importance_boost: float = Field(
        default=0.02,
        ge=0.0,
        le=1.0,
        description="importance_score bump applied on each successful retrieval",
    )

    # Whether consolidation is enabled
    enabled: bool = Field(default=True, description="Enable/disable consolidation engine")


# ---------------------------------------------------------------------------
# Root Settings
# ---------------------------------------------------------------------------

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = Field(default="ARGMT", description="Application name")
    app_version: str = Field(default="2.0.0")
    debug: bool = Field(default=False)
    data_dir: Path = Field(default=Path("./data"))

    # Sub-configs (nested via env or direct instantiation)
    chromadb: ChromaDBConfig = Field(default_factory=ChromaDBConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    short_term_memory: ShortTermMemoryConfig = Field(
        default_factory=ShortTermMemoryConfig
    )
    llm: LLMConfig = Field(default_factory=LLMConfig)
    context_builder: ContextBuilderConfig = Field(default_factory=ContextBuilderConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)

    # ARGMT sub-configs
    argmt: ARGMTConfig = Field(default_factory=ARGMTConfig)
    retrieval_depth: RetrievalDepthConfig = Field(default_factory=RetrievalDepthConfig)
    consolidation: ConsolidationConfig = Field(default_factory=ConsolidationConfig)
    router: RouterConfig = Field(default_factory=RouterConfig)

    def ensure_dirs(self) -> None:
        """Create required data directories."""
        dirs = [
            self.data_dir,
            Path(self.chromadb.persist_directory),
            Path(self.llm.__dict__.get("hf_model_name", "")).parent
            if self.llm.backend == LLMBackend.HUGGINGFACE
            else Path("."),
            Path("./logs"),
        ]
        for d in dirs:
            if str(d) not in (".", ""):
                d.mkdir(parents=True, exist_ok=True)


# Singleton
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings

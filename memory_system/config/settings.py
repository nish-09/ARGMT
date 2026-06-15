"""
Global configuration for the Memory System.
Uses Pydantic Settings for environment-variable-driven configuration.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import List, Optional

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
# Sub-configs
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
    app_name: str = Field(default="LocalMemoryAI", description="Application name")
    app_version: str = Field(default="1.0.0")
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

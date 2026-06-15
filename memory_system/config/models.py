"""
Shared Pydantic models / schemas used across the memory system.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Union
from uuid import uuid4

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class IntentType(str, Enum):
    FACTUAL_RECALL = "factual_recall"
    CONVERSATION_CONTINUATION = "conversation_continuation"
    PROJECT_CONTINUATION = "project_continuation"
    DOCUMENT_QA = "document_qa"
    SIMPLE_REASONING = "simple_reasoning"
    CREATIVE = "creative"
    CLARIFICATION = "clarification"
    UNKNOWN = "unknown"


class MemoryType(str, Enum):
    USER_FACT = "user_fact"
    PROJECT_INFO = "project_info"
    CONVERSATION_SUMMARY = "conversation_summary"
    DOCUMENT_CHUNK = "document_chunk"
    GENERAL = "general"


class MemorySource(str, Enum):
    SHORT_TERM = "short_term"
    LONG_TERM = "long_term"
    EXTERNAL_DOC = "external_doc"
    NONE = "none"


# ---------------------------------------------------------------------------
# Query Processor Models
# ---------------------------------------------------------------------------


class ProcessedQuery(BaseModel):
    """Output of the Query Processor pipeline."""

    original_query: str = Field(description="Raw user input")
    rewritten_query: str = Field(description="Retrieval-optimised query")
    intent: IntentType = Field(description="Detected intent")
    entities: List[str] = Field(default_factory=list, description="Named entities")
    requires_memory: bool = Field(description="Whether retrieval is needed")
    conversation_references: List[str] = Field(
        default_factory=list,
        description="Coreference tokens like 'he', 'that project'",
    )
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Memory Models
# ---------------------------------------------------------------------------


class ChatMessage(BaseModel):
    """A single turn in the conversation."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    role: MessageRole
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    token_estimate: int = Field(default=0)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class MemoryDocument(BaseModel):
    """A document/chunk stored in long-term memory."""

    id: str = Field(default_factory=lambda: str(uuid4()))
    content: str
    memory_type: MemoryType = MemoryType.GENERAL
    source: str = Field(default="user", description="Origin of the document")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[List[float]] = Field(default=None, exclude=True)


# ---------------------------------------------------------------------------
# Retrieval Models
# ---------------------------------------------------------------------------


class RetrievedChunk(BaseModel):
    """A single retrieved memory chunk with score."""

    id: str
    content: str
    score: float = Field(ge=0.0, le=1.0)
    memory_source: MemorySource
    memory_type: Optional[MemoryType] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """Full retrieval output including diagnostics."""

    query: str
    chunks: List[RetrievedChunk] = Field(default_factory=list)
    sources_used: List[MemorySource] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0)
    total_candidates: int = Field(default=0)
    after_threshold: int = Field(default=0)
    after_mmr: int = Field(default=0)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Context Builder Models
# ---------------------------------------------------------------------------


class BuiltContext(BaseModel):
    """Structured context ready for LLM injection."""

    system_prompt: str
    context_text: str
    messages: List[ChatMessage] = Field(default_factory=list)
    token_budget_used: int = Field(default=0)
    deduped_count: int = Field(default=0)
    sources: List[MemorySource] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# LLM Models
# ---------------------------------------------------------------------------


class LLMResponse(BaseModel):
    """Response from the local LLM."""

    answer: str
    model_used: str
    prompt_tokens: int = Field(default=0)
    completion_tokens: int = Field(default=0)
    latency_ms: float = Field(default=0.0)
    metadata: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# API Models
# ---------------------------------------------------------------------------


class ChatRequest(BaseModel):
    session_id: str = Field(default_factory=lambda: str(uuid4()))
    message: str
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    processed_query: ProcessedQuery
    retrieval_result: RetrievalResult
    llm_response: LLMResponse
    total_latency_ms: float


class MemoryStoreRequest(BaseModel):
    content: str
    memory_type: MemoryType = MemoryType.GENERAL
    source: str = "api"
    metadata: Dict[str, Any] = Field(default_factory=dict)


class MemoryStoreResponse(BaseModel):
    success: bool
    document_id: str
    message: str = ""


class MemorySearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=50)
    memory_type: Optional[MemoryType] = None
    similarity_threshold: float = Field(default=0.3, ge=0.0, le=1.0)


class MemorySearchResponse(BaseModel):
    query: str
    results: List[RetrievedChunk]
    total_found: int


class MemoryStatsResponse(BaseModel):
    total_documents: int
    by_memory_type: Dict[str, int]
    short_term_turns: int
    collection_name: str
    embedding_model: str

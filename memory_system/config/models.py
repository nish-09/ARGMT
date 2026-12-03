"""
Shared Pydantic models / schemas used across the memory system.

ARGMT Extensions
----------------
* MemoryDocument   — extended with ARGMT metadata fields
* RetrievedChunk   — extended with per-component score breakdown
* AdaptiveScore    — explainable score breakdown from the Adaptive Relevance Scorer
* FeedbackSignal   — user/implicit feedback for memory importance updates
* ConsolidationResult — output of a consolidation engine run
* RetrievalDepth   — dynamic top-k decision with rationale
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
    # ARGMT: explicit conversation memory type
    CONVERSATION = "conversation"


class MemorySource(str, Enum):
    SHORT_TERM = "short_term"
    LONG_TERM = "long_term"
    EXTERNAL_DOC = "external_doc"
    NONE = "none"


class FeedbackSignalType(str, Enum):
    """Types of feedback signals for memory importance updates."""
    CONFIRM = "confirm"         # User confirms the retrieved info was correct
    CORRECT = "correct"         # User corrects retrieved info (negative signal)
    IGNORE = "ignore"           # Retrieved info was not used / irrelevant
    IMPLICIT_CONFIRM = "implicit_confirm"   # Detected from follow-up phrasing
    IMPLICIT_CORRECT = "implicit_correct"   # Detected from correction phrasing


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
    """
    A document/chunk stored in long-term memory.

    ARGMT Extensions
    ----------------
    importance_score  : Dynamically updated score reflecting memory value (0.0–1.0).
    access_frequency  : Number of times this memory has been retrieved.
    last_accessed     : Timestamp of the most recent retrieval.
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    content: str
    memory_type: MemoryType = MemoryType.GENERAL
    source: str = Field(default="user", description="Origin of the document")
    created_at: datetime = Field(default_factory=datetime.utcnow)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[List[float]] = Field(default=None, exclude=True)

    # ARGMT metadata fields
    importance_score: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="ARGMT: Dynamic importance score updated by feedback loop",
    )
    access_frequency: int = Field(
        default=0,
        ge=0,
        description="ARGMT: Number of times this memory has been retrieved",
    )
    last_accessed: Optional[datetime] = Field(
        default=None,
        description="ARGMT: Timestamp of most recent retrieval",
    )


# ---------------------------------------------------------------------------
# ARGMT: Adaptive Score Breakdown
# ---------------------------------------------------------------------------


class AdaptiveScore(BaseModel):
    """
    Explainable score breakdown from the Adaptive Relevance Scorer.

    FinalScore = w1·SemanticSim + w2·RecencyScore + w3·ImportanceScore + w4·FrequencyScore
    """

    memory_id: str
    final_score: float = Field(ge=0.0, le=1.0, description="Weighted composite score")
    semantic_score: float = Field(ge=0.0, le=1.0, description="Embedding cosine similarity")
    recency_score: float = Field(ge=0.0, le=1.0, description="Time-decay based recency")
    importance_score: float = Field(ge=0.0, le=1.0, description="Stored importance weight")
    frequency_score: float = Field(ge=0.0, le=1.0, description="Normalized access frequency")
    reason: str = Field(default="", description="Human-readable retrieval explanation")


# ---------------------------------------------------------------------------
# ARGMT: Retrieval Depth
# ---------------------------------------------------------------------------


class RetrievalDepth(BaseModel):
    """Dynamic top-k retrieval depth decision."""

    top_k: int = Field(description="Number of candidates to fetch")
    mmr_k: int = Field(description="Number of docs to keep after MMR")
    rationale: str = Field(description="Reasoning for chosen depth")
    intent_used: IntentType
    complexity_score: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Query complexity estimate (0=simple, 1=complex)",
    )


# ---------------------------------------------------------------------------
# Retrieval Models
# ---------------------------------------------------------------------------


class RetrievedChunk(BaseModel):
    """
    A single retrieved memory chunk with score.

    ARGMT Extensions
    ----------------
    semantic_score    : Raw embedding cosine similarity.
    recency_score     : Time-decay recency component.
    importance_score  : Stored importance weight.
    frequency_score   : Normalized access frequency.
    final_score       : Composite adaptive score (replaces raw `score` for ranking).
    retrieval_reason  : Human-readable explanation of why this chunk was retrieved.
    """

    id: str
    content: str
    score: float = Field(ge=0.0, le=1.0, description="Base similarity score (backward compat)")
    memory_source: MemorySource
    memory_type: Optional[MemoryType] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

    # ARGMT score breakdown (optional — populated after AdaptiveScorer runs)
    semantic_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    recency_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    importance_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    frequency_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    final_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    retrieval_reason: Optional[str] = Field(default=None)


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
    stage_latencies: Dict[str, float] = Field(default_factory=dict)

    # ARGMT additions
    retrieval_depth: Optional[RetrievalDepth] = Field(
        default=None, description="ARGMT: Dynamic depth decision used"
    )
    adaptive_scores: Optional[List[AdaptiveScore]] = Field(
        default=None, description="ARGMT: Full score breakdowns for all returned chunks"
    )


class StageLatencyBreakdown(BaseModel):
    """Per-stage wall-clock latency breakdown in milliseconds."""

    query_understanding_ms: float = 0.0
    routing_ms: float = 0.0
    retrieval_ms: float = 0.0
    scoring_rerank_ms: float = 0.0
    context_build_ms: float = 0.0
    attention_bias_ms: float = 0.0
    generation_ms: float = 0.0
    feedback_ms: float = 0.0
    consolidation_ms: float = 0.0
    total_ms: float = 0.0


# ---------------------------------------------------------------------------
# ARGMT: Feedback Signal
# ---------------------------------------------------------------------------


class FeedbackSignal(BaseModel):
    """
    A feedback signal linking a user response to a retrieved memory.

    Used by FeedbackAnalyzer to update memory importance_score in ChromaDB.
    """

    session_id: str = Field(description="Conversation session ID")
    memory_id: str = Field(description="ID of the retrieved memory chunk")
    signal_type: FeedbackSignalType = Field(description="Type of feedback signal")
    correction_text: Optional[str] = Field(
        default=None,
        description="User's correction (for CORRECT signal type)",
    )
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence in the detected signal (lower for implicit)",
    )
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ---------------------------------------------------------------------------
# ARGMT: Consolidation Result
# ---------------------------------------------------------------------------


class ConsolidationResult(BaseModel):
    """Outcome of a memory consolidation engine run."""

    run_id: str = Field(default_factory=lambda: str(uuid4()))
    triggered_at: datetime = Field(default_factory=datetime.utcnow)
    promoted_count: int = Field(default=0, description="STM entries promoted to LTM")
    expired_count: int = Field(default=0, description="LTM entries expired/deleted")
    merged_count: int = Field(default=0, description="Duplicate pairs merged")
    boosted_count: int = Field(default=0, description="Memories with boosted importance")
    total_ltm_before: int = Field(default=0)
    total_ltm_after: int = Field(default=0)
    latency_ms: float = Field(default=0.0)
    details: Dict[str, Any] = Field(default_factory=dict)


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
    stage_latencies: Optional[StageLatencyBreakdown] = None
    # ARGMT addition
    consolidation_triggered: bool = Field(
        default=False,
        description="Whether consolidation ran after this response",
    )


class MemoryStoreRequest(BaseModel):
    content: str
    memory_type: MemoryType = MemoryType.GENERAL
    source: str = "api"
    metadata: Dict[str, Any] = Field(default_factory=dict)
    # ARGMT: allow setting initial importance
    importance_score: float = Field(default=0.5, ge=0.0, le=1.0)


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


# ---------------------------------------------------------------------------
# ARGMT: API-specific models
# ---------------------------------------------------------------------------


class FeedbackRequest(BaseModel):
    """API request for explicit feedback submission."""

    session_id: str
    memory_id: str
    signal_type: FeedbackSignalType
    correction_text: Optional[str] = None


class FeedbackResponse(BaseModel):
    """API response after processing feedback."""

    success: bool
    memory_id: str
    new_importance_score: float
    message: str = ""


class ConsolidationResponse(BaseModel):
    """API response after a consolidation run."""

    success: bool
    result: Optional[ConsolidationResult] = None
    message: str = ""


class MemoryExplainResponse(BaseModel):
    """Full score explanation for a single memory."""

    memory_id: str
    content: str
    adaptive_score: Optional[AdaptiveScore] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
    message: str = ""


class ArgmtStatsResponse(BaseModel):
    """ARGMT-specific statistics."""

    total_documents: int
    avg_importance_score: float
    avg_access_frequency: float
    consolidation_runs: int
    last_consolidation: Optional[datetime] = None
    high_importance_count: int = Field(
        description="Memories with importance_score >= 0.7"
    )
    low_importance_count: int = Field(
        description="Memories with importance_score < 0.3"
    )

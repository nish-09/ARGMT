"""
FastAPI server — ARGMT REST API.

Endpoints
---------
Core Pipeline:
    POST /api/chat              — full ARGMT pipeline chat
    POST /api/chat/stream       — streaming chat

Memory:
    POST /api/memory/store      — store a document with ARGMT metadata
    POST /api/memory/search     — semantic search
    GET  /api/memory/stats      — collection statistics
    POST /api/memory/consolidate — trigger manual consolidation run

ARGMT:
    POST /api/feedback          — explicit feedback submission
    GET  /api/memory/explain/{memory_id} — score breakdown for a memory
    GET  /api/argmt/stats       — ARGMT-specific statistics

System:
    GET  /api/health            — health check
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import os

from memory_system.config.models import (
    ArgmtStatsResponse,
    ChatRequest,
    ChatResponse,
    ConsolidationResponse,
    FeedbackRequest,
    FeedbackResponse,
    MemoryExplainResponse,
    MemorySearchRequest,
    MemorySearchResponse,
    MemoryStatsResponse,
    MemoryStoreRequest,
    MemoryStoreResponse,
)
from memory_system.config.observability import get_logger
from memory_system.config.settings import get_settings
from memory_system.pipeline import MemoryPipeline

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Application lifecycle
# ---------------------------------------------------------------------------

_pipeline: MemoryPipeline | None = None
_consolidation_run_count: int = 0


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    global _pipeline
    logger.info("[API] Initialising ARGMT Pipeline...")
    t0 = time.perf_counter()
    _pipeline = MemoryPipeline.build()
    elapsed = (time.perf_counter() - t0) * 1000
    logger.info(f"[API] ARGMT Pipeline ready in {elapsed:.0f}ms")
    get_settings().ensure_dirs()
    yield
    logger.info("[API] Shutting down...")


def get_pipeline() -> MemoryPipeline:
    if _pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Pipeline not initialised",
        )
    return _pipeline


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    cfg = get_settings()

    app = FastAPI(
        title="ARGMT — Adaptive Relevance-Guided Memory Transformer",
        version=cfg.app_version,
        description=(
            "Research-grade local-first memory-augmented AI assistant. "
            "Features: Adaptive Relevance Scoring, Dynamic Retrieval Depth, "
            "Memory Consolidation, Feedback-Based Memory Learning, "
            "and Explainable Retrieval."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # Middleware: request timing
    # ------------------------------------------------------------------
    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------
    @app.get("/api/health", tags=["System"])
    async def health():
        return {
            "status": "ok",
            "app": "ARGMT",
            "version": cfg.app_version,
            "features": [
                "adaptive_relevance_scoring",
                "dynamic_retrieval_depth",
                "memory_consolidation",
                "feedback_learning",
                "explainable_retrieval",
            ],
        }

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------
    @app.post(
        "/api/chat",
        response_model=ChatResponse,
        tags=["Chat"],
        summary="Send a message through the ARGMT pipeline",
    )
    async def chat(request: ChatRequest):
        pipeline = get_pipeline()
        try:
            response = await run_in_threadpool(
                pipeline.chat,
                session_id=request.session_id,
                message=request.message,
            )
            return response
        except Exception as exc:
            logger.error(f"[API /chat] Error: {exc}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

    @app.post(
        "/api/chat/stream",
        tags=["Chat"],
        summary="Stream a message through the ARGMT pipeline",
    )
    async def chat_stream(request: ChatRequest):
        pipeline = get_pipeline()

        async def generate():
            try:
                for token in pipeline.llm_stream(request.session_id, request.message):
                    yield f"data: {token}\n\n"
            except Exception as exc:
                logger.error(f"[API /chat/stream] Error: {exc}", exc_info=True)
                yield f"data: [Error: {exc}]\n\n"

        return StreamingResponse(generate(), media_type="text/event-stream")

    # ------------------------------------------------------------------
    # Memory store
    # ------------------------------------------------------------------
    @app.post(
        "/api/memory/store",
        response_model=MemoryStoreResponse,
        tags=["Memory"],
        summary="Store a document in long-term memory with ARGMT metadata",
    )
    async def memory_store(request: MemoryStoreRequest):
        pipeline = get_pipeline()
        try:
            doc_id = pipeline.store_memory(
                content=request.content,
                memory_type=request.memory_type,
                source=request.source,
                metadata=request.metadata,
                importance_score=request.importance_score,
            )
            return MemoryStoreResponse(
                success=True,
                document_id=doc_id,
                message=f"Stored successfully with id={doc_id}",
            )
        except Exception as exc:
            logger.error(f"[API /memory/store] Error: {exc}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

    # ------------------------------------------------------------------
    # Memory search
    # ------------------------------------------------------------------
    @app.post(
        "/api/memory/search",
        response_model=MemorySearchResponse,
        tags=["Memory"],
        summary="Semantic search over long-term memory",
    )
    async def memory_search(request: MemorySearchRequest):
        pipeline = get_pipeline()
        try:
            results = pipeline.search_memory(
                query=request.query,
                top_k=request.top_k,
                memory_type=request.memory_type,
                similarity_threshold=request.similarity_threshold,
            )
            return MemorySearchResponse(
                query=request.query,
                results=results,
                total_found=len(results),
            )
        except Exception as exc:
            logger.error(f"[API /memory/search] Error: {exc}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

    # ------------------------------------------------------------------
    # Memory stats
    # ------------------------------------------------------------------
    @app.get(
        "/api/memory/stats",
        response_model=MemoryStatsResponse,
        tags=["Memory"],
        summary="Get memory store statistics",
    )
    async def memory_stats():
        pipeline = get_pipeline()
        try:
            stats = pipeline.memory_stats()
            return MemoryStatsResponse(
                total_documents=stats["total_documents"],
                by_memory_type=stats["by_memory_type"],
                short_term_turns=stats.get("active_sessions", 0),
                collection_name=stats["collection_name"],
                embedding_model=stats["embedding_model"],
            )
        except Exception as exc:
            logger.error(f"[API /memory/stats] Error: {exc}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

    # ------------------------------------------------------------------
    # ARGMT: Explicit Feedback
    # ------------------------------------------------------------------
    @app.post(
        "/api/feedback",
        response_model=FeedbackResponse,
        tags=["ARGMT"],
        summary="Submit explicit feedback to update memory importance score",
    )
    async def submit_feedback(request: FeedbackRequest):
        """
        Submit explicit user feedback for a retrieved memory.

        This updates the memory's ``importance_score`` in ChromaDB:
        - CONFIRM  → importance increases by alpha
        - CORRECT  → importance decreases by alpha * 0.5
        - IGNORE   → no change
        """
        pipeline = get_pipeline()
        try:
            new_score = await run_in_threadpool(
                pipeline.apply_feedback,
                memory_id=request.memory_id,
                signal_type=request.signal_type.value,
                session_id=request.session_id,
                correction_text=request.correction_text,
            )
            return FeedbackResponse(
                success=True,
                memory_id=request.memory_id,
                new_importance_score=new_score or 0.5,
                message=f"Feedback applied: {request.signal_type.value}",
            )
        except Exception as exc:
            logger.error(f"[API /feedback] Error: {exc}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

    # ------------------------------------------------------------------
    # ARGMT: Consolidation
    # ------------------------------------------------------------------
    @app.post(
        "/api/memory/consolidate",
        response_model=ConsolidationResponse,
        tags=["ARGMT"],
        summary="Trigger a manual memory consolidation run",
    )
    async def trigger_consolidation(session_id: str = ""):
        """
        Force a full consolidation cycle:
        1. Promote high-access STM entries to LTM.
        2. Expire stale low-importance LTM entries.
        3. Merge near-duplicate LTM entries.
        """
        global _consolidation_run_count
        pipeline = get_pipeline()
        try:
            result = await run_in_threadpool(
                pipeline.force_consolidation,
                session_id=session_id,
            )
            _consolidation_run_count += 1
            return ConsolidationResponse(
                success=True,
                result=result,
                message=(
                    f"Consolidation complete: "
                    f"promoted={result.promoted_count} "
                    f"expired={result.expired_count} "
                    f"merged={result.merged_count}"
                ),
            )
        except Exception as exc:
            logger.error(f"[API /consolidate] Error: {exc}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

    # ------------------------------------------------------------------
    # ARGMT: Explain Memory
    # ------------------------------------------------------------------
    @app.get(
        "/api/memory/explain/{memory_id}",
        response_model=MemoryExplainResponse,
        tags=["ARGMT"],
        summary="Get full score breakdown for a specific memory",
    )
    async def explain_memory(memory_id: str, query: Optional[str] = None):
        """
        Returns the complete ARGMT score breakdown for a stored memory.

        Optionally provide ``query`` to compute semantic_score against a specific query.
        Without ``query``, only metadata-based scores are shown.
        """
        pipeline = get_pipeline()
        try:
            result = await run_in_threadpool(
                pipeline.explain_memory,
                memory_id=memory_id,
                query=query or "",
            )
            if "error" in result:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=result["error"],
                )

            from memory_system.config.models import AdaptiveScore
            adaptive_score = None
            if "adaptive_score" in result:
                adaptive_score = AdaptiveScore(**result["adaptive_score"])

            return MemoryExplainResponse(
                memory_id=memory_id,
                content=result.get("content", ""),
                adaptive_score=adaptive_score,
                metadata=result.get("metadata", {}),
            )
        except HTTPException:
            raise
        except Exception as exc:
            logger.error(f"[API /explain] Error: {exc}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

    # ------------------------------------------------------------------
    # ARGMT: Stats
    # ------------------------------------------------------------------
    @app.get(
        "/api/argmt/stats",
        response_model=ArgmtStatsResponse,
        tags=["ARGMT"],
        summary="Get ARGMT-specific statistics",
    )
    async def argmt_stats():
        """
        Returns ARGMT-specific aggregate statistics:
        - Average importance_score and access_frequency across all LTM entries
        - Count of high/low importance memories
        - Consolidation run count and last run timestamp
        """
        global _consolidation_run_count
        pipeline = get_pipeline()
        try:
            stats = await run_in_threadpool(pipeline.memory_stats)
            argmt = stats.get("argmt", {})
            consolidation_stats = pipeline._consolidation.get_stats()

            return ArgmtStatsResponse(
                total_documents=stats["total_documents"],
                avg_importance_score=argmt.get("avg_importance_score", 0.0),
                avg_access_frequency=argmt.get("avg_access_frequency", 0.0),
                consolidation_runs=consolidation_stats.get("total_runs", 0),
                last_consolidation=consolidation_stats.get("last_run"),
                high_importance_count=argmt.get("high_importance_count", 0),
                low_importance_count=argmt.get("low_importance_count", 0),
            )
        except Exception as exc:
            logger.error(f"[API /argmt/stats] Error: {exc}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=str(exc),
            )

    # ------------------------------------------------------------------
    # Serve Frontend SPA
    # ------------------------------------------------------------------
    frontend_dist = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
        "frontend", "dist"
    )

    if os.path.exists(frontend_dist):
        app.mount(
            "/assets",
            StaticFiles(directory=os.path.join(frontend_dist, "assets")),
            name="assets",
        )

        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str):
            file_path = os.path.join(frontend_dist, full_path)
            if os.path.isfile(file_path):
                return FileResponse(file_path)
            return FileResponse(os.path.join(frontend_dist, "index.html"))
    else:
        logger.warning(
            f"[API] Frontend dist directory not found at {frontend_dist}. "
            "Run 'npm run build' in the frontend directory."
        )

    return app


app = create_app()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "memory_system.api.server:app",
        host="0.0.0.0",
        port=8080,
        reload=False,
        log_level="info",
    )

"""
FastAPI server — production-ready REST API for the memory system.

Endpoints
---------
POST /chat              — full pipeline chat
POST /memory/store      — store a document
POST /memory/search     — semantic search
GET  /memory/stats      — collection statistics
GET  /health            — health check
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import os

from memory_system.config.models import (
    ChatRequest,
    ChatResponse,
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


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    global _pipeline
    logger.info("[API] Initialising MemoryPipeline...")
    t0 = time.perf_counter()
    _pipeline = MemoryPipeline.build()
    elapsed = (time.perf_counter() - t0) * 1000
    logger.info(f"[API] Pipeline ready in {elapsed:.0f}ms")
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
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "Local-first memory-augmented AI assistant API. "
            "Supports TinyLlama, LLaMA, Ollama and HuggingFace models."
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
            "app": cfg.app_name,
            "version": cfg.app_version,
        }

    # ------------------------------------------------------------------
    # Chat
    # ------------------------------------------------------------------
    @app.post(
        "/api/chat",
        response_model=ChatResponse,
        tags=["Chat"],
        summary="Send a message through the memory-augmented pipeline",
    )
    async def chat(request: ChatRequest):
        pipeline = get_pipeline()
        try:
            response = pipeline.chat(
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

    # ------------------------------------------------------------------
    # Memory store
    # ------------------------------------------------------------------
    @app.post(
        "/api/memory/store",
        response_model=MemoryStoreResponse,
        tags=["Memory"],
        summary="Store a document in long-term memory",
    )
    async def memory_store(request: MemoryStoreRequest):
        pipeline = get_pipeline()
        try:
            doc_id = pipeline.store_memory(
                content=request.content,
                memory_type=request.memory_type,
                source=request.source,
                metadata=request.metadata,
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
            stm_sessions = stats.get("active_sessions", 0)
            # Rough short-term turn count from first session
            return MemoryStatsResponse(
                total_documents=stats["total_documents"],
                by_memory_type=stats["by_memory_type"],
                short_term_turns=stm_sessions,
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
    # Serve Frontend SPA
    # ------------------------------------------------------------------
    frontend_dist = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "frontend", "dist")
    
    if os.path.exists(frontend_dist):
        # Mount static assets
        app.mount("/assets", StaticFiles(directory=os.path.join(frontend_dist, "assets")), name="assets")
        
        # Catch-all route to serve index.html for React Router
        @app.get("/{full_path:path}", include_in_schema=False)
        async def serve_spa(full_path: str):
            # If the file exists in dist, serve it directly (e.g. favicon.ico, vite.svg)
            file_path = os.path.join(frontend_dist, full_path)
            if os.path.isfile(file_path):
                return FileResponse(file_path)
            # Otherwise, return index.html for client-side routing
            return FileResponse(os.path.join(frontend_dist, "index.html"))
    else:
        logger.warning(f"[API] Frontend dist directory not found at {frontend_dist}. Please run 'npm run build' in the frontend directory.")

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

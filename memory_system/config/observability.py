"""
Observability utilities: structured logging, latency tracking, token estimation.
"""

from __future__ import annotations

import functools
import logging
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Generator, Optional

from memory_system.config.settings import ObservabilityConfig, get_settings


# ---------------------------------------------------------------------------
# Logger factory
# ---------------------------------------------------------------------------

_loggers: Dict[str, logging.Logger] = {}


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger, creating it once per name."""
    if name in _loggers:
        return _loggers[name]

    cfg: ObservabilityConfig = get_settings().observability
    level = getattr(logging, cfg.log_level.upper(), logging.INFO)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler (optional)
    if cfg.log_file:
        log_path = Path(cfg.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    _loggers[name] = logger
    return logger


# ---------------------------------------------------------------------------
# Latency tracking
# ---------------------------------------------------------------------------


def sync_perf_counter() -> float:
    """Return perf_counter() after CUDA sync when GPU is active, for accurate stage timing."""
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass
    return time.perf_counter()


@contextmanager
def track_latency(label: str, logger: Optional[logging.Logger] = None) -> Generator[Dict[str, float], None, None]:
    """
    Context manager that measures wall-clock latency.

    Usage::

        with track_latency("retrieval", logger) as lat:
            ...
        print(lat["ms"])
    """
    result: Dict[str, float] = {"ms": 0.0}
    start = time.perf_counter()
    try:
        yield result
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000
        result["ms"] = round(elapsed_ms, 2)
        if logger:
            logger.debug(f"[latency] {label}: {elapsed_ms:.2f}ms")


def latency_decorator(label: Optional[str] = None) -> Callable:
    """Decorator that injects latency_ms into the return dict/object."""

    def decorator(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            name = label or fn.__qualname__
            start = time.perf_counter()
            result = fn(*args, **kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000
            # Try to inject latency if result is a dict or has latency_ms attr
            if isinstance(result, dict):
                result["latency_ms"] = round(elapsed_ms, 2)
            elif hasattr(result, "latency_ms"):
                try:
                    object.__setattr__(result, "latency_ms", round(elapsed_ms, 2))
                except Exception:
                    pass
            return result

        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# Token estimation
# ---------------------------------------------------------------------------

_CHARS_PER_TOKEN = 4.0  # rough GPT-style estimate


def estimate_tokens(text: str) -> int:
    """Rough estimate: 1 token ≈ 4 characters."""
    return max(1, int(len(text) / _CHARS_PER_TOKEN))


def estimate_tokens_for_messages(messages: list) -> int:
    """Estimate total tokens across a list of ChatMessage objects."""
    total = 0
    for msg in messages:
        content = getattr(msg, "content", str(msg))
        total += estimate_tokens(content)
    return total


# ---------------------------------------------------------------------------
# Retrieval event logging
# ---------------------------------------------------------------------------


class RetrievalEvent:
    """Structured log event for a retrieval call."""

    def __init__(
        self,
        query: str,
        sources: list,
        candidates: int,
        returned: int,
        latency_ms: float,
        scores: list,
    ) -> None:
        self.query = query
        self.sources = sources
        self.candidates = candidates
        self.returned = returned
        self.latency_ms = latency_ms
        self.scores = scores

    def log(self, logger: logging.Logger) -> None:
        cfg = get_settings().observability
        if not cfg.enable_retrieval_logging:
            return
        logger.info(
            f"[retrieval] query='{self.query[:60]}...' "
            f"sources={self.sources} candidates={self.candidates} "
            f"returned={self.returned} latency={self.latency_ms:.1f}ms "
            f"scores={[round(s, 3) for s in self.scores[:5]]}"
        )

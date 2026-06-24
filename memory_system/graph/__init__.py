"""
ARGMT LangGraph Orchestration Package.

Provides a LangGraph StateGraph that mirrors the full ARGMT pipeline as a
directed acyclic graph of composable nodes.

Usage::

    from memory_system.graph import build_argmt_graph

    graph = build_argmt_graph()
    result = graph.invoke({"session_id": "abc", "user_query": "What is ARGMT?"})
"""

from memory_system.graph.argmt_graph import build_argmt_graph, ARGMTPipeline

__all__ = ["build_argmt_graph", "ARGMTPipeline"]

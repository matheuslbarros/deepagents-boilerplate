"""Entry point for `langgraph dev` / LangSmith Studio (see langgraph.json).

The server supplies its own checkpointer and store, so none are passed here.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph.state import CompiledStateGraph

from app.agents.main import build_main_agent
from app.config import configure_tracing, get_settings


def make_graph() -> CompiledStateGraph[Any, Any, Any, Any]:
    settings = get_settings()
    configure_tracing(settings)
    return build_main_agent(settings)

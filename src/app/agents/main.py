"""The main agent: plans with todos, uses skills, remembers, delegates."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from deepagents import CompiledSubAgent, create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend
from deepagents.middleware.filesystem import FilesystemPermission
from langchain_core.language_models import BaseChatModel
from langchain_quickjs import CodeInterpreterMiddleware
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore

from app.backends import MEMORY_FILE, MEMORY_ROUTE, disk_route, memory_route
from app.config import Settings, get_settings
from app.models import get_model
from app.prompts import load_prompt

NAME = "main"


def main_backend(settings: Settings) -> CompositeBackend:
    """State by default (scratch for this thread), plus disk and memory routes."""
    return CompositeBackend(
        default=StateBackend(),
        routes={
            "/workspace/": disk_route(settings.workspace_dir),
            "/skills/": disk_route(settings.skills_dir),
            MEMORY_ROUTE: memory_route(NAME),
        },
    )


MAIN_PERMISSIONS = [
    # Skills are curated by people; the agent reads them but can't rewrite them.
    FilesystemPermission(operations=["write"], paths=["/skills/**"], mode="deny"),
]


def build_main_agent(
    settings: Settings | None = None,
    *,
    model: BaseChatModel | None = None,
    subagents: Sequence[CompiledSubAgent] | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    store: BaseStore | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    settings = settings or get_settings()
    if subagents is None:
        from app.agents.registry import build_subagents

        subagents = build_subagents(settings)

    return create_deep_agent(
        model=model or get_model(settings.main_preset, settings),
        system_prompt=load_prompt(NAME),
        backend=main_backend(settings),
        skills=["/skills/"],
        memory=[MEMORY_FILE],
        permissions=MAIN_PERMISSIONS,
        subagents=list(subagents),
        # JS REPL for calculations and checks. `subagents=False` keeps every
        # delegation on the normal `task` tool path, where approvals apply.
        middleware=[CodeInterpreterMiddleware(subagents=False)],
        checkpointer=checkpointer,
        store=store,
        name=NAME,
    )

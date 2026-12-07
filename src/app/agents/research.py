"""Research subagent: web search with Tavily, results written to disk."""

from __future__ import annotations

from deepagents import CompiledSubAgent, create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend
from deepagents.middleware.filesystem import FilesystemPermission
from langchain_core.language_models import BaseChatModel
from langgraph.store.base import BaseStore

from app.backends import MEMORY_FILE, MEMORY_ROUTE, disk_route, memory_route
from app.config import Settings
from app.models import get_model
from app.prompts import load_prompt
from app.tools.search import build_search_tool

NAME = "research"
DESCRIPTION = (
    "Researches a question on the web and saves cited findings to "
    "/workspace/research/. Give it the question, what the answer must cover, "
    "and a file name for the results."
)

RESEARCH_PERMISSIONS = [
    # First match wins: results and its own memory are writable, nothing else.
    FilesystemPermission(operations=["write"], paths=["/results/**"], mode="allow"),
    FilesystemPermission(operations=["write"], paths=["/memories/**"], mode="allow"),
    FilesystemPermission(operations=["write"], paths=["/**"], mode="deny"),
]


def research_backend(settings: Settings) -> CompositeBackend:
    return CompositeBackend(
        default=StateBackend(),
        routes={
            "/results/": disk_route(settings.workspace_dir / "research"),
            MEMORY_ROUTE: memory_route(NAME),
        },
    )


def build_research_agent(
    settings: Settings,
    *,
    model: BaseChatModel | None = None,
    store: BaseStore | None = None,
) -> CompiledSubAgent:
    """Build the research subagent.

    Leave `store` unset when it runs under the main agent: it then uses the
    parent's store. Pass one only to run it on its own.
    """
    runnable = create_deep_agent(
        model=model or get_model(settings.research_preset, settings),
        tools=[build_search_tool(settings)],
        system_prompt=load_prompt(NAME),
        backend=research_backend(settings),
        memory=[MEMORY_FILE],
        permissions=RESEARCH_PERMISSIONS,
        store=store,
        name=NAME,
    )
    return CompiledSubAgent(name=NAME, description=DESCRIPTION, runnable=runnable)

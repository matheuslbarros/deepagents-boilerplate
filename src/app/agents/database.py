"""Database subagent: CRUD over SQLite, with human approval on delete."""

from __future__ import annotations

from deepagents import CompiledSubAgent, create_deep_agent
from deepagents.backends import CompositeBackend, StateBackend
from langchain.agents.middleware import InterruptOnConfig
from langchain_core.language_models import BaseChatModel
from langgraph.store.base import BaseStore

from app.backends import MEMORY_FILE, MEMORY_ROUTE, memory_route
from app.config import Settings
from app.models import get_model
from app.prompts import load_prompt
from app.tools.database import Database, build_database_tools

NAME = "database"
DESCRIPTION = (
    "Creates, reads, updates and deletes contacts and tasks in the SQLite "
    "database. Deletes need a person's approval."
)

# Compiled subagents don't inherit the parent's `interrupt_on`, so the
# approval lives here, inside the subagent.
INTERRUPT_ON: dict[str, bool | InterruptOnConfig] = {
    "delete_record": InterruptOnConfig(
        allowed_decisions=["approve", "reject"],
        description="The database agent wants to delete this row.",
    ),
}


def build_database_agent(
    settings: Settings,
    *,
    model: BaseChatModel | None = None,
    store: BaseStore | None = None,
) -> CompiledSubAgent:
    runnable = create_deep_agent(
        model=model or get_model(settings.database_preset, settings),
        tools=build_database_tools(Database(settings.database_path)),
        system_prompt=load_prompt(NAME),
        backend=CompositeBackend(default=StateBackend(), routes={MEMORY_ROUTE: memory_route(NAME)}),
        memory=[MEMORY_FILE],
        interrupt_on=INTERRUPT_ON,
        store=store,
        name=NAME,
    )
    return CompiledSubAgent(name=NAME, description=DESCRIPTION, runnable=runnable)

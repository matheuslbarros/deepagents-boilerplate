"""Every subagent the main agent can delegate to.

To add one: write a factory in `app/agents/<name>.py` that returns a
`CompiledSubAgent`, then add it to `SUBAGENT_FACTORIES`.
"""

from __future__ import annotations

from typing import Protocol

from deepagents import CompiledSubAgent
from langchain_core.language_models import BaseChatModel
from langgraph.store.base import BaseStore

from app.agents.database import build_database_agent
from app.agents.research import build_research_agent
from app.agents.shell import build_shell_agent
from app.config import Settings


class SubagentFactory(Protocol):
    def __call__(
        self,
        settings: Settings,
        *,
        model: BaseChatModel | None = None,
        store: BaseStore | None = None,
    ) -> CompiledSubAgent: ...


SUBAGENT_FACTORIES: dict[str, SubagentFactory] = {
    "research": build_research_agent,
    "database": build_database_agent,
    "shell": build_shell_agent,
}

AGENT_NAMES: tuple[str, ...] = ("main", *SUBAGENT_FACTORIES)
"""Every agent with its own memory namespace."""


def build_subagents(settings: Settings) -> list[CompiledSubAgent]:
    return [factory(settings) for factory in SUBAGENT_FACTORIES.values()]

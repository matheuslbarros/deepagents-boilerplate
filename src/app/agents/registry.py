"""Every subagent the main agent can delegate to.

To add one: write a factory in `app/agents/<name>.py` that returns a
`CompiledSubAgent`, then add it to `SUBAGENT_FACTORIES`.
"""

from __future__ import annotations

from collections.abc import Callable

from deepagents import CompiledSubAgent

from app.agents.database import build_database_agent
from app.agents.research import build_research_agent
from app.config import Settings

SubagentFactory = Callable[[Settings], CompiledSubAgent]

SUBAGENT_FACTORIES: dict[str, SubagentFactory] = {
    "research": build_research_agent,
    "database": build_database_agent,
}

AGENT_NAMES: tuple[str, ...] = ("main", *SUBAGENT_FACTORIES)
"""Every agent with its own memory namespace."""


def build_subagents(settings: Settings) -> list[CompiledSubAgent]:
    return [factory(settings) for factory in SUBAGENT_FACTORIES.values()]

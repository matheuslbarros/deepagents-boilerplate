"""Every subagent sees only its own /memories/, whatever the others stored."""

from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.store.memory import InMemoryStore

from app.agents.registry import AGENT_NAMES, SUBAGENT_FACTORIES
from app.backends import memory_namespace
from app.config import Settings
from tests.fakes import call, say, script


@pytest.mark.parametrize("agent", list(SUBAGENT_FACTORIES))
async def test_subagent_reads_only_its_own_memory(settings: Settings, agent: str) -> None:
    store = InMemoryStore()
    for name in AGENT_NAMES:
        store.put(memory_namespace(name), "/AGENTS.md", {"content": f"memory of {name}"})

    subagent = SUBAGENT_FACTORIES[agent](
        settings,
        model=script(call("read_file", {"file_path": "/memories/AGENTS.md"}), say("ok")),
        store=store,
    )
    result = await subagent["runnable"].ainvoke({"messages": [HumanMessage("read memory")]})
    text = next(m for m in result["messages"] if isinstance(m, ToolMessage)).text

    assert f"memory of {agent}" in text
    assert all(f"memory of {other}" not in text for other in AGENT_NAMES if other != agent)

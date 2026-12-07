from __future__ import annotations

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.store.memory import InMemoryStore

from app.agents.main import build_main_agent
from app.config import Settings
from tests.fakes import call, say, script


async def test_main_agent_can_run_javascript(settings: Settings) -> None:
    model = script(
        call("eval", {"code": "[120.5, 99.9, 310].reduce((a, b) => a + b, 0)"}),
        say("530.4"),
    )
    agent = build_main_agent(settings, model=model, subagents=[], store=InMemoryStore())
    result = await agent.ainvoke({"messages": [HumanMessage("add these up")]})
    output = next(m for m in result["messages"] if isinstance(m, ToolMessage)).text
    assert "530.4" in output

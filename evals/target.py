"""Run the main agent on one eval question in a throwaway workspace."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, Interrupt

from app.agents.main import build_main_agent
from app.agents.registry import build_subagents
from app.config import Settings, get_settings

REPO_ROOT = Path(__file__).resolve().parents[1]
REJECTION = "Rejected automatically: evals never approve risky steps."


async def run_agent(
    question: str,
    settings: Settings | None = None,
    *,
    build: Callable[[Settings], Any] | None = None,
) -> dict[str, Any]:
    """Answer one question and report what the agent did.

    Every approval request is rejected, so evals can check that risky steps
    ask first without ever running them.
    """
    base = settings or get_settings()
    with tempfile.TemporaryDirectory() as tmp:
        run_settings = base.model_copy(
            update={
                "workspace_dir": Path(tmp) / "workspace",
                "database_path": Path(tmp) / "app.db",
                "skills_dir": REPO_ROOT / "skills",
            }
        )
        agent = (build or _default_build)(run_settings)
        config: RunnableConfig = {"configurable": {"thread_id": "eval"}, "recursion_limit": 100}
        approvals: list[str] = []
        payload: Any = {"messages": [HumanMessage(question)]}
        while True:
            result = await agent.ainvoke(payload, config)
            interrupts: list[Interrupt] = result.get("__interrupt__", [])
            if not interrupts:
                break
            payload = Command(resume=_reject_all(interrupts, approvals))

    tools: list[str] = []
    subagents: list[str] = []
    for message in result["messages"]:
        if isinstance(message, AIMessage):
            for tool_call in message.tool_calls:
                tools.append(tool_call["name"])
                if tool_call["name"] == "task":
                    subagents.append(str(tool_call["args"].get("subagent_type")))
    answer = result["messages"][-1].text if result["messages"] else ""
    return {"answer": answer, "tools": tools, "subagents": subagents, "approvals": approvals}


def _default_build(settings: Settings) -> Any:
    return build_main_agent(
        settings,
        subagents=build_subagents(settings),
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )


def _reject_all(interrupts: list[Interrupt], approvals: list[str]) -> dict[str, Any]:
    answers: dict[str, Any] = {}
    for item in interrupts:
        actions = item.value.get("action_requests", [])
        approvals.extend(action["name"] for action in actions)
        answers[item.id] = {
            "decisions": [{"type": "reject", "message": REJECTION} for _ in actions]
        }
    return answers

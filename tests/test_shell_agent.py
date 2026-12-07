from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from app.agents.main import build_main_agent
from app.agents.shell import build_shell_agent, shell_backend
from app.config import Settings
from tests.fakes import call, say, script


def test_shell_does_not_see_secrets(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    result = shell_backend(settings).default.execute("env")  # type: ignore[attr-defined]
    assert "sk-secret" not in result.output


def test_commands_start_in_the_shell_folder(settings: Settings) -> None:
    result = shell_backend(settings).default.execute("pwd")  # type: ignore[attr-defined]
    assert result.output.strip() == str((settings.workspace_dir / "shell").resolve())


async def _run(settings: Settings, decision: dict[str, Any]) -> None:
    shell = build_shell_agent(
        settings,
        model=script(call("execute", {"command": "echo hi > out.txt"}), say("ran it")),
    )
    main = build_main_agent(
        settings,
        model=script(
            call("task", {"subagent_type": "shell", "description": "write out.txt"}),
            say("done"),
        ),
        subagents=[shell],
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )
    config: RunnableConfig = {"configurable": {"thread_id": "shell"}}
    state = await main.ainvoke({"messages": [HumanMessage("make a file")]}, config)
    pending = state["__interrupt__"]
    assert pending[0].value["action_requests"][0]["args"]["command"] == "echo hi > out.txt"
    await main.ainvoke(Command(resume={pending[0].id: {"decisions": [decision]}}), config)


async def test_approved_command_runs(settings: Settings) -> None:
    await _run(settings, {"type": "approve"})
    assert (settings.workspace_dir / "shell" / "out.txt").read_text().strip() == "hi"


async def test_rejected_command_does_not_run(settings: Settings) -> None:
    await _run(settings, {"type": "reject", "message": "no"})
    assert not (settings.workspace_dir / "shell" / "out.txt").exists()

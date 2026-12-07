from __future__ import annotations

from collections.abc import Iterator

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app import cli
from app.agents.database import build_database_agent
from app.agents.main import build_main_agent
from app.config import Settings
from app.tools.database import Database
from tests.fakes import call, say, script


def answers(monkeypatch: pytest.MonkeyPatch, *replies: str) -> None:
    it: Iterator[str] = iter(replies)
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(it))


async def test_run_turn_asks_before_deleting(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db = Database(settings.database_path)
    db.init()
    db.create("contacts", {"name": "Ana"})
    database = build_database_agent(
        settings, model=script(call("delete_record", {"table": "contacts", "id": 1}), say("gone"))
    )
    agent = build_main_agent(
        settings,
        model=script(
            call("task", {"subagent_type": "database", "description": "delete 1"}),
            say("Deleted Ana."),
        ),
        subagents=[database],
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )
    answers(monkeypatch, "approve")
    config: RunnableConfig = {"configurable": {"thread_id": "cli"}}

    await cli.run_turn(agent, "delete Ana", config)

    out = capsys.readouterr().out
    assert "Approval needed: delete_record" in out
    assert "Deleted Ana." in out
    assert db.read("contacts") == []


def test_info_prints_models(settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    cli.info(settings)
    out = capsys.readouterr().out
    assert "anthropic:claude-sonnet-5-5" in out
    assert "anthropic:claude-haiku-5-5" in out

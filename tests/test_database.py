from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from app.agents.database import build_database_agent
from app.agents.main import build_main_agent
from app.config import Settings
from app.tools.database import Database, DatabaseError, build_database_tools
from tests.fakes import call, say, script


@pytest.fixture
def db(tmp_path: Path) -> Database:
    database = Database(tmp_path / "app.db")
    database.init()
    return database


def test_crud_round_trip(db: Database) -> None:
    row = db.create("contacts", {"name": "Ana", "email": "ana@example.com"})
    assert row["id"] == 1
    assert db.read("contacts", {"name": "Ana"})[0]["email"] == "ana@example.com"
    assert db.update("contacts", 1, {"company": "Acme"})["company"] == "Acme"
    assert db.delete("contacts", 1)["name"] == "Ana"
    assert db.read("contacts") == []


@pytest.mark.parametrize(
    ("table", "data"),
    [
        ("users; DROP TABLE contacts", {"name": "x"}),
        ("contacts", {"name": "x", "role) VALUES ('a'); --": "y"}),
    ],
)
def test_identifiers_outside_the_schema_are_refused(
    db: Database, table: str, data: dict[str, Any]
) -> None:
    with pytest.raises(DatabaseError):
        db.create(table, data)
    assert db.read("contacts") == []


def test_values_are_bound_not_interpolated(db: Database) -> None:
    db.create("contacts", {"name": "Robert'); DROP TABLE contacts; --"})
    assert db.read("contacts")[0]["name"].startswith("Robert'")


def test_tools_return_errors_instead_of_raising(db: Database) -> None:
    tools = {t.name: t for t in build_database_tools(db)}
    result = tools["update_record"].invoke({"table": "tasks", "id": 99, "data": {"status": "x"}})
    assert result.startswith("Error:")


def _delete_flow(settings: Settings) -> tuple[Any, RunnableConfig]:
    database = build_database_agent(
        settings,
        model=script(
            call("delete_record", {"table": "contacts", "id": 1}),
            say("finished"),
        ),
    )
    main = build_main_agent(
        settings,
        model=script(
            call("task", {"subagent_type": "database", "description": "delete contact 1"}),
            say("all done"),
        ),
        subagents=[database],
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )
    return main, {"configurable": {"thread_id": "delete"}}


async def _interrupts(main: Any, payload: Any, config: RunnableConfig) -> list[Any]:
    found: list[Any] = []
    async for chunk in main.astream(payload, config, stream_mode="updates"):
        found.extend(chunk.get("__interrupt__", ()))
    return found


async def test_delete_pauses_for_approval_and_runs_when_approved(settings: Settings) -> None:
    db = Database(settings.database_path)
    db.init()
    db.create("contacts", {"name": "Ana"})
    main, config = _delete_flow(settings)

    pending = await _interrupts(main, {"messages": [HumanMessage("delete Ana")]}, config)
    assert len(pending) == 1
    assert pending[0].value["action_requests"][0]["name"] == "delete_record"
    assert db.read("contacts"), "nothing is deleted before approval"

    resume = Command(resume={pending[0].id: {"decisions": [{"type": "approve"}]}})
    assert await _interrupts(main, resume, config) == []
    assert db.read("contacts") == []


async def test_rejected_delete_keeps_the_row(settings: Settings) -> None:
    db = Database(settings.database_path)
    db.init()
    db.create("contacts", {"name": "Ana"})
    main, config = _delete_flow(settings)

    pending = await _interrupts(main, {"messages": [HumanMessage("delete Ana")]}, config)
    decision = {"type": "reject", "message": "keep her"}
    await _interrupts(main, Command(resume={pending[0].id: {"decisions": [decision]}}), config)

    assert db.read("contacts")[0]["name"] == "Ana"
    state = await main.aget_state(config)
    assert not state.interrupts
    assert any(isinstance(m, ToolMessage) for m in state.values["messages"])

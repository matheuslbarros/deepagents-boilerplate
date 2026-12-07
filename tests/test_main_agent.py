from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.agents.main import build_main_agent
from app.backends import memory_namespace
from app.config import Settings
from tests.fakes import call, say, script


def tool_messages(result: dict[str, Any]) -> list[ToolMessage]:
    return [m for m in result["messages"] if isinstance(m, ToolMessage)]


async def test_writes_to_workspace_land_on_disk(settings: Settings) -> None:
    model = script(
        call("write_file", {"file_path": "/workspace/notes.md", "content": "hello"}),
        say("saved"),
    )
    agent = build_main_agent(settings, model=model, subagents=[], store=InMemoryStore())
    await agent.ainvoke({"messages": [HumanMessage("save a note")]})
    assert (settings.workspace_dir / "notes.md").read_text() == "hello"


async def test_skills_are_read_only(settings: Settings) -> None:
    model = script(
        call("write_file", {"file_path": "/skills/evil/SKILL.md", "content": "x"}),
        say("done"),
    )
    agent = build_main_agent(settings, model=model, subagents=[], store=InMemoryStore())
    result = await agent.ainvoke({"messages": [HumanMessage("edit a skill")]})
    assert not (settings.skills_dir / "evil").exists()
    assert "denied" in tool_messages(result)[0].text.lower()


async def test_memory_goes_to_the_main_namespace(settings: Settings) -> None:
    store = InMemoryStore()
    model = script(
        call("write_file", {"file_path": "/memories/AGENTS.md", "content": "- likes tea"}),
        say("noted"),
    )
    agent = build_main_agent(settings, model=model, subagents=[], store=store)
    await agent.ainvoke({"messages": [HumanMessage("I like tea")]})
    item = store.get(memory_namespace("main"), "/AGENTS.md")
    assert item is not None
    assert not list(settings.workspace_dir.rglob("AGENTS.md"))


async def test_memory_is_loaded_into_the_prompt(settings: Settings) -> None:
    store = InMemoryStore()
    seed = script(
        call("write_file", {"file_path": "/memories/AGENTS.md", "content": "- name is Ana"}),
        say("ok"),
    )
    await build_main_agent(settings, model=seed, subagents=[], store=store).ainvoke(
        {"messages": [HumanMessage("remember")]}
    )

    reader = script(say("hi Ana"))
    agent = build_main_agent(
        settings, model=reader, subagents=[], store=store, checkpointer=InMemorySaver()
    )
    await agent.ainvoke({"messages": [HumanMessage("hello")]}, {"configurable": {"thread_id": "t"}})
    state = await agent.aget_state({"configurable": {"thread_id": "t"}})
    assert "name is Ana" in str(state.values.get("memory_contents"))


async def test_repo_skills_are_discovered(settings: Settings) -> None:
    repo_skills = Path(__file__).resolve().parents[1] / "skills"
    settings = settings.model_copy(update={"skills_dir": repo_skills})
    agent = build_main_agent(
        settings,
        model=script(say("hi")),
        subagents=[],
        checkpointer=InMemorySaver(),
        store=InMemoryStore(),
    )
    config: RunnableConfig = {"configurable": {"thread_id": "s"}}
    await agent.ainvoke({"messages": [HumanMessage("hi")]}, config)
    state = await agent.aget_state(config)
    names = {skill["name"] for skill in state.values["skills_metadata"]}
    assert {"research-brief", "data-check"} <= names

from __future__ import annotations

from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from app.agents.main import build_main_agent
from app.backends import memory_namespace
from app.config import Settings
from app.storage import open_persistence, seed_memories
from tests.fakes import say, script


async def test_seeding_and_sqlite_persistence(settings: Settings, tmp_path: Path) -> None:
    seeds = tmp_path / "seed"
    seeds.mkdir()
    (seeds / "main.md").write_text("- prefers short answers")

    async with open_persistence(settings) as p:
        assert await seed_memories(p.store, ["main", "shell"], seeds) == ["main"]
        assert await seed_memories(p.store, ["main"], seeds) == [], "never overwrites"

        agent = build_main_agent(
            settings,
            model=script(say("hello")),
            subagents=[],
            checkpointer=p.checkpointer,
            store=p.store,
        )
        config: RunnableConfig = {"configurable": {"thread_id": "t1"}}
        await agent.ainvoke({"messages": [HumanMessage("hi")]}, config)

    async with open_persistence(settings) as p:
        item = await p.store.aget(memory_namespace("main"), "/AGENTS.md")
        assert item is not None
        assert "short answers" in str(item.value)
        saved = await p.checkpointer.aget_tuple(config)
        assert saved is not None

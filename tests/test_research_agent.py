from __future__ import annotations

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.store.memory import InMemoryStore
from pydantic import SecretStr

from app.agents.main import build_main_agent
from app.agents.research import build_research_agent
from app.backends import memory_namespace
from app.config import Settings
from app.tools.search import build_search_tool
from tests.fakes import call, say, script


def test_search_tool_without_key_explains_setup(settings: Settings) -> None:
    result = build_search_tool(settings).invoke({"query": "x"})
    assert "TAVILY_API_KEY" in result


def test_search_tool_with_key_is_tavily(settings: Settings) -> None:
    from langchain_tavily import TavilySearch

    keyed = settings.model_copy(update={"tavily_api_key": SecretStr("tvly-test")})
    tool = build_search_tool(keyed)
    assert isinstance(tool, TavilySearch)
    assert tool.name == "tavily_search"


async def test_results_are_written_to_the_research_folder(settings: Settings) -> None:
    research = build_research_agent(
        settings,
        model=script(
            call("write_file", {"file_path": "/results/tea.md", "content": "# Tea"}),
            say("saved /results/tea.md"),
        ),
        store=InMemoryStore(),
    )
    await research["runnable"].ainvoke({"messages": [HumanMessage("research tea")]})
    assert (settings.workspace_dir / "research" / "tea.md").read_text() == "# Tea"


async def test_writes_outside_results_are_denied(settings: Settings) -> None:
    research = build_research_agent(
        settings,
        model=script(
            call("write_file", {"file_path": "/scratch.md", "content": "x"}),
            say("could not"),
        ),
        store=InMemoryStore(),
    )
    result = await research["runnable"].ainvoke({"messages": [HumanMessage("go")]})
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert "denied" in tool_msg.text.lower()


async def test_research_memory_is_isolated_from_main(settings: Settings) -> None:
    """Research writes its memory, main reads /memories/ and sees only its own."""
    store = InMemoryStore()
    store.put(memory_namespace("main"), "/AGENTS.md", {"content": "main only", "encoding": "utf-8"})

    research = build_research_agent(
        settings,
        model=script(
            call("read_file", {"file_path": "/memories/AGENTS.md"}, "read_main"),
            call("write_file", {"file_path": "/memories/AGENTS.md", "content": "research only"}),
            say("research done"),
        ),
    )
    main = build_main_agent(
        settings,
        model=script(
            call("task", {"subagent_type": "research", "description": "look it up"}),
            call("read_file", {"file_path": "/memories/AGENTS.md"}, "main_read"),
            say("done"),
        ),
        subagents=[research],
        store=store,
    )
    result = await main.ainvoke({"messages": [HumanMessage("research and recall")]})
    tools = {m.tool_call_id: m.text for m in result["messages"] if isinstance(m, ToolMessage)}

    assert "research only" not in tools["main_read"]
    assert "main only" in tools["main_read"]
    research_item = store.get(memory_namespace("research"), "/AGENTS.md")
    assert research_item is not None
    assert "research only" in str(research_item.value)


async def test_research_cannot_read_main_memory(settings: Settings) -> None:
    store = InMemoryStore()
    store.put(memory_namespace("main"), "/AGENTS.md", {"content": "main only", "encoding": "utf-8"})
    research = build_research_agent(
        settings,
        model=script(call("read_file", {"file_path": "/memories/AGENTS.md"}), say("ok")),
        store=store,
    )
    result = await research["runnable"].ainvoke({"messages": [HumanMessage("peek")]})
    tool_msg = next(m for m in result["messages"] if isinstance(m, ToolMessage))
    assert "main only" not in tool_msg.text

"""Web search through Tavily."""

from __future__ import annotations

from langchain_core.tools import BaseTool, tool
from langchain_tavily import TavilySearch

from app.config import Settings

SEARCH_TOOL_NAME = "tavily_search"


def build_search_tool(settings: Settings) -> BaseTool:
    """Tavily search, or a stand-in that explains how to enable it.

    The stand-in keeps the agent buildable (for tests and Studio) when
    TAVILY_API_KEY isn't set.
    """
    if settings.tavily_api_key is None:

        @tool(SEARCH_TOOL_NAME)
        def search_unavailable(query: str) -> str:
            """Search the web. (Not configured.)"""
            return "Web search isn't configured. Set TAVILY_API_KEY in .env to enable it."

        return search_unavailable

    return TavilySearch(
        name=SEARCH_TOOL_NAME,
        max_results=settings.tavily_max_results,
        tavily_api_key=settings.tavily_api_key.get_secret_value(),
    )

"""A scripted chat model so agents can be tested without API calls."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool


class ScriptedModel(GenericFakeChatModel):
    """Replays a fixed list of AI messages, one per model call."""

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        **kwargs: Any,
    ) -> Runnable[Any, AIMessage]:
        return self


def script(*steps: AIMessage) -> ScriptedModel:
    return ScriptedModel(messages=iter(steps))


def call(name: str, args: dict[str, Any], call_id: str | None = None) -> AIMessage:
    """An AI message that calls one tool."""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": args, "id": call_id or f"call_{name}", "type": "tool_call"}
        ],
    )


def say(text: str) -> AIMessage:
    return AIMessage(content=text)

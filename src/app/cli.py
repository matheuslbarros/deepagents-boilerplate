"""Command-line chat with the main agent.

uv run app chat --thread demo     # talk to the agent, approve risky steps
uv run app info                   # show provider, models and paths
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, Interrupt

from app.agents.main import build_main_agent
from app.agents.registry import AGENT_NAMES
from app.config import PRESET_FIELDS, Settings, configure_tracing, get_settings
from app.models import ModelConfigError, resolve
from app.storage import open_persistence, seed_memories

MAX_ARG_CHARS = 300


def _short(value: Any, limit: int = MAX_ARG_CHARS) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _print_update(update: Any) -> None:
    if not isinstance(update, dict):
        return
    for message in update.get("messages", []) or []:  # type: ignore[union-attr]
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                print(f"  → {call['name']}({_short(call['args'])})")
            if message.text and not message.tool_calls:
                print(f"\nassistant: {message.text}\n")
        elif isinstance(message, ToolMessage) and message.status == "error":
            print(f"  ✗ {message.name}: {_short(message.text)}")


def _ask_decision(action: dict[str, Any], allowed: list[str]) -> dict[str, Any]:
    print(f"\n  Approval needed: {action['name']}")
    print(f"  args: {json.dumps(action.get('args', {}), indent=2, default=str)}")
    if description := action.get("description"):
        print(f"  {description}")
    options = "/".join(a for a in ("approve", "reject") if a in allowed)
    while True:
        answer = input(f"  [{options}] > ").strip().lower()
        if answer in {"a", "approve", "y", "yes"} and "approve" in allowed:
            return {"type": "approve"}
        if answer in {"r", "reject", "n", "no"} and "reject" in allowed:
            reason = input("  reason (optional) > ").strip()
            decision: dict[str, Any] = {"type": "reject"}
            if reason:
                decision["message"] = reason
            return decision


def _resume_for(interrupts: list[Interrupt]) -> Command[Any]:
    """Collect a human decision for every pending action."""
    answers: dict[str, Any] = {}
    for item in interrupts:
        request = item.value
        configs = {c["action_name"]: c for c in request.get("review_configs", [])}
        decisions = [
            _ask_decision(
                action,
                configs.get(action["name"], {}).get("allowed_decisions", ["approve", "reject"]),
            )
            for action in request.get("action_requests", [])
        ]
        answers[item.id] = {"decisions": decisions}
    return Command(resume=answers)


async def run_turn(
    agent: CompiledStateGraph[Any, Any, Any, Any],
    text: str,
    config: RunnableConfig,
) -> None:
    payload: Any = {"messages": [HumanMessage(text)]}
    while True:
        interrupts: list[Interrupt] = []
        async for chunk in agent.astream(payload, config, stream_mode="updates"):
            for node, update in chunk.items():
                if node == "__interrupt__":
                    interrupts.extend(update)
                else:
                    _print_update(update)
        if not interrupts:
            return
        payload = _resume_for(interrupts)


async def chat(settings: Settings, thread: str) -> None:
    async with open_persistence(settings) as persistence:
        seeded = await seed_memories(persistence.store, AGENT_NAMES)
        if seeded:
            print(f"Seeded memory for: {', '.join(seeded)}")
        agent = build_main_agent(
            settings, checkpointer=persistence.checkpointer, store=persistence.store
        )
        config: RunnableConfig = {"configurable": {"thread_id": thread}, "recursion_limit": 200}
        print(f"Thread '{thread}'. Type /exit to quit.\n")
        while True:
            try:
                text = input("you: ").strip()
            except EOFError:
                return
            if not text:
                continue
            if text in {"/exit", "/quit"}:
                return
            await run_turn(agent, text, config)


def info(settings: Settings) -> None:
    print(f"provider: {settings.model_provider}")
    for agent, field in PRESET_FIELDS.items():
        preset = getattr(settings, field)
        try:
            model = resolve(preset, settings).id
        except ModelConfigError as error:
            model = f"error: {error}"
        print(f"  {agent:<9} {preset:<9} {model}")
    print(f"tracing:   {'on' if settings.tracing_enabled else 'off'}")
    print(f"tavily:    {'set' if settings.tavily_api_key else 'not set'}")
    print(f"workspace: {settings.workspace_dir}")
    print(f"database:  {settings.database_path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="app", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    chat_cmd = commands.add_parser("chat", help="chat with the main agent")
    chat_cmd.add_argument("--thread", default="default", help="conversation to resume")
    commands.add_parser("info", help="show the resolved configuration")
    args = parser.parse_args(argv)

    settings = get_settings()
    if args.command == "info":
        info(settings)
        return 0
    configure_tracing(settings)
    try:
        asyncio.run(chat(settings, args.thread))
    except ModelConfigError as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

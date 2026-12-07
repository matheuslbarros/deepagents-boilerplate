"""Persistence for the CLI: conversation checkpoints and the memory store.

Under `langgraph dev` the server provides its own checkpointer and store, so
nothing here runs there.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Iterable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

from deepagents.backends import StoreBackend
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.base import BaseStore
from langgraph.store.sqlite.aio import AsyncSqliteStore

from app.backends import memory_namespace
from app.config import Settings

SEED_DIR = Path("memories/seed")


@dataclass
class Persistence:
    checkpointer: AsyncSqliteSaver
    store: AsyncSqliteStore


@asynccontextmanager
async def open_persistence(settings: Settings) -> AsyncGenerator[Persistence]:
    """Open the SQLite checkpointer and store for one CLI session."""
    settings.state_db_path.parent.mkdir(parents=True, exist_ok=True)
    path = str(settings.state_db_path)
    async with (
        AsyncSqliteSaver.from_conn_string(path) as checkpointer,
        AsyncSqliteStore.from_conn_string(path) as store,
    ):
        await checkpointer.setup()
        await store.setup()
        yield Persistence(checkpointer=checkpointer, store=store)


async def seed_memories(
    store: BaseStore, agents: Iterable[str], seed_dir: Path = SEED_DIR
) -> list[str]:
    """Copy `memories/seed/<agent>.md` into an agent's empty memory.

    Existing memories are never overwritten. Returns the agents seeded.
    """
    seeded: list[str] = []
    for agent in agents:
        seed = seed_dir / f"{agent}.md"
        namespace = memory_namespace(agent)
        if not seed.exists() or await store.aget(namespace, "/AGENTS.md") is not None:
            continue
        backend = StoreBackend(namespace=lambda _rt, ns=namespace: ns, store=store)
        await backend.awrite("/AGENTS.md", seed.read_text(encoding="utf-8"))
        seeded.append(agent)
    return seeded

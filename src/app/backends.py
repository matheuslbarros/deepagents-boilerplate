"""Backend building blocks shared by every agent.

Each agent gets its own `CompositeBackend`. The pieces that matter:

- `/memories/` is a `StoreBackend` with a namespace per agent, so an agent's
  `AGENTS.md` is invisible to every other agent. It lives in the LangGraph
  store (SQLite for the CLI, the server's store under `langgraph dev`), not on
  disk, so no shell or disk route can reach it either.
- Disk routes are `FilesystemBackend`s in virtual mode, rooted under the
  workspace directory, so an agent's paths can't climb out with `..`.
"""

from __future__ import annotations

from pathlib import Path

from deepagents.backends import FilesystemBackend, StoreBackend

MEMORY_ROUTE = "/memories/"
MEMORY_FILE = "/memories/AGENTS.md"
"""Path every agent uses for its long-term memory."""


def memory_namespace(agent: str) -> tuple[str, str]:
    return ("memories", agent)


def memory_route(agent: str) -> StoreBackend:
    """Store-backed route holding only this agent's memories."""
    namespace = memory_namespace(agent)
    return StoreBackend(namespace=lambda _runtime: namespace)


def disk_route(root: Path) -> FilesystemBackend:
    """A directory on disk exposed to the agent as a virtual root."""
    root.mkdir(parents=True, exist_ok=True)
    return FilesystemBackend(root_dir=root.resolve(), virtual_mode=True)

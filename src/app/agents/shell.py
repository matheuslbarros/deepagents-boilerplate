"""Shell subagent: runs commands on this machine, each one approved first.

`LocalShellBackend` is not a sandbox. Commands start in workspace/shell/ but
can reach anything the user running the app can. That's why every `execute`
call needs approval, and why the shell gets a minimal environment (no API
keys). For untrusted use, swap in a sandbox backend.
"""

from __future__ import annotations

import os

from deepagents import CompiledSubAgent, create_deep_agent
from deepagents.backends import CompositeBackend, LocalShellBackend
from langchain.agents.middleware import InterruptOnConfig
from langchain_core.language_models import BaseChatModel
from langgraph.store.base import BaseStore

from app.backends import MEMORY_FILE, MEMORY_ROUTE, memory_route
from app.config import Settings
from app.models import get_model
from app.prompts import load_prompt

NAME = "shell"
DESCRIPTION = (
    "Runs shell commands on this machine, starting in /workspace/shell/. "
    "Every command needs a person's approval."
)

INTERRUPT_ON: dict[str, bool | InterruptOnConfig] = {
    "execute": InterruptOnConfig(
        allowed_decisions=["approve", "reject"],
        description="The shell agent wants to run this command on your machine.",
    ),
}


def shell_env(settings: Settings) -> dict[str, str]:
    """A minimal environment: enough to find programs, nothing secret."""
    return {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str((settings.workspace_dir / "shell").resolve()),
        "LANG": "C.UTF-8",
    }


def shell_backend(settings: Settings) -> CompositeBackend:
    root = settings.workspace_dir / "shell"
    root.mkdir(parents=True, exist_ok=True)
    return CompositeBackend(
        # The shell only executes against the default backend, so routed
        # memory is out of reach of commands.
        default=LocalShellBackend(
            root_dir=root.resolve(),
            virtual_mode=True,
            timeout=settings.shell_timeout_seconds,
            env=shell_env(settings),
            inherit_env=False,
        ),
        routes={MEMORY_ROUTE: memory_route(NAME)},
    )


def build_shell_agent(
    settings: Settings,
    *,
    model: BaseChatModel | None = None,
    store: BaseStore | None = None,
) -> CompiledSubAgent:
    runnable = create_deep_agent(
        model=model or get_model(settings.shell_preset, settings),
        system_prompt=load_prompt(NAME),
        backend=shell_backend(settings),
        memory=[MEMORY_FILE],
        interrupt_on=INTERRUPT_ON,
        store=store,
        name=NAME,
    )
    return CompiledSubAgent(name=NAME, description=DESCRIPTION, runnable=runnable)

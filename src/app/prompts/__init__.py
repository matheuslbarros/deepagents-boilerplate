"""System prompts, kept as Markdown so they're easy to read and edit."""

from __future__ import annotations

from importlib.resources import files


def load_prompt(name: str) -> str:
    return files(__package__).joinpath(f"{name}.md").read_text(encoding="utf-8")

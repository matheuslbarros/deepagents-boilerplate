from __future__ import annotations

import os

import pytest

from app.config import Settings, configure_tracing


def test_defaults() -> None:
    s = Settings(_env_file=None)  # pyright: ignore[reportCallIssue]
    assert s.model_provider == "anthropic"
    assert (s.main_preset, s.database_preset) == ("balanced", "fast")


def test_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODEL_PROVIDER", "openrouter")
    monkeypatch.setenv("SHELL_PRESET", "deep")
    s = Settings(_env_file=None)  # pyright: ignore[reportCallIssue]
    assert s.model_provider == "openrouter"
    assert s.shell_preset == "deep"


def test_tracing_needs_flag_and_key(monkeypatch: pytest.MonkeyPatch) -> None:
    # setenv first so monkeypatch restores whatever configure_tracing writes.
    for var in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT"):
        monkeypatch.setenv(var, "placeholder")
        monkeypatch.delenv(var)
    off = Settings(_env_file=None, langsmith_tracing=True)  # pyright: ignore[reportCallIssue]
    assert configure_tracing(off) is False
    assert os.environ["LANGSMITH_TRACING"] == "false"

    on = Settings(_env_file=None, langsmith_tracing=True, langsmith_api_key="k")  # pyright: ignore[reportCallIssue, reportArgumentType]
    assert configure_tracing(on) is True
    assert os.environ["LANGSMITH_PROJECT"] == "deep-agents-boilerplate"

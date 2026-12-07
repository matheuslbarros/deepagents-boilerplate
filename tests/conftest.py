from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from app.config import Settings, get_settings

_ENV_VARS = [
    "MODEL_PROVIDER",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "MODEL_FAST",
    "MODEL_BALANCED",
    "MODEL_DEEP",
    "TAVILY_API_KEY",
    "LANGSMITH_TRACING",
    "LANGSMITH_API_KEY",
]


@pytest.fixture(autouse=True)
def _isolated_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep a developer's real `.env` and shell keys out of unit tests."""
    for var in _ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,  # pyright: ignore[reportCallIssue]
        anthropic_api_key="test-key",  # pyright: ignore[reportArgumentType]
        workspace_dir=tmp_path / "workspace",
        skills_dir=tmp_path / "skills",
        database_path=tmp_path / "data" / "app.db",
        state_db_path=tmp_path / "data" / "state.db",
    )

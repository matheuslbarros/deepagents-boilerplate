"""Settings loaded from environment variables (and a local `.env` file).

Every knob the boilerplate exposes lives here, so the rest of the code never
reads `os.environ` directly. See `.env.example` for the full list.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["anthropic", "openai", "openrouter"]
Preset = Literal["fast", "balanced", "deep"]

PRESET_FIELDS: dict[str, str] = {
    "main": "main_preset",
    "research": "research_preset",
    "database": "database_preset",
    "shell": "shell_preset",
}
"""Agent name to the setting that picks its preset."""


class Settings(BaseSettings):
    """Typed view of the environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Models -----------------------------------------------------------
    model_provider: Provider = "anthropic"
    """Which provider the presets resolve to."""

    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None

    model_fast: str | None = None
    """Override the `fast` preset. A bare name uses MODEL_PROVIDER;
    `provider:name` picks another provider for this preset only."""
    model_balanced: str | None = None
    model_deep: str | None = None

    main_preset: Preset = "balanced"
    research_preset: Preset = "balanced"
    database_preset: Preset = "fast"
    shell_preset: Preset = "fast"

    # --- Tools ------------------------------------------------------------
    tavily_api_key: SecretStr | None = None
    tavily_max_results: int = 5
    shell_timeout_seconds: int = 60

    # --- Tracing ----------------------------------------------------------
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "deep-agents-boilerplate"

    # --- Paths ------------------------------------------------------------
    workspace_dir: Path = Path("workspace")
    """Root for everything agents write to disk."""
    skills_dir: Path = Path("skills")
    database_path: Path = Path("data/app.db")
    """SQLite file the database agent works on."""
    state_db_path: Path = Path("data/state.db")
    """SQLite file for CLI conversation checkpoints and agent memories."""

    def api_key_for(self, provider: Provider) -> SecretStr | None:
        return {
            "anthropic": self.anthropic_api_key,
            "openai": self.openai_api_key,
            "openrouter": self.openrouter_api_key,
        }[provider]

    def preset_override(self, preset: Preset) -> str | None:
        return {
            "fast": self.model_fast,
            "balanced": self.model_balanced,
            "deep": self.model_deep,
        }[preset]

    @property
    def tracing_enabled(self) -> bool:
        return self.langsmith_tracing and self.langsmith_api_key is not None


def configure_tracing(settings: Settings) -> bool:
    """Export LangSmith variables so LangChain picks them up.

    pydantic-settings reads `.env` without exporting it, and LangChain reads
    tracing config from `os.environ`, so we bridge the two here. Tracing is
    only switched on when both LANGSMITH_TRACING and LANGSMITH_API_KEY are set.
    """
    if not settings.tracing_enabled or settings.langsmith_api_key is None:
        os.environ["LANGSMITH_TRACING"] = "false"
        return False
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
    return True


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Process-wide settings. Call `get_settings.cache_clear()` in tests."""
    return Settings()

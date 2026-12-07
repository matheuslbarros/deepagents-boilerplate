"""Real API calls. Skipped by default; run with `uv run pytest -m live`."""

from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage

from app.config import Settings
from app.models import get_model

pytestmark = pytest.mark.live


@pytest.mark.parametrize("preset", ["fast", "balanced", "deep"])
def test_preset_answers(preset: str) -> None:
    settings = Settings()  # reads your real .env
    if settings.api_key_for(settings.model_provider) is None:
        pytest.skip(f"no key for {settings.model_provider}")
    reply = get_model(preset, settings).invoke([HumanMessage("Reply with the word ok.")])  # type: ignore[arg-type]
    assert "ok" in reply.text.lower()

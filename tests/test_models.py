from __future__ import annotations

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_openrouter import ChatOpenRouter

from app.config import Settings
from app.models import PRESETS, ModelConfigError, get_model, resolve


def make(**kwargs: object) -> Settings:
    return Settings(_env_file=None, **kwargs)  # pyright: ignore[reportCallIssue, reportArgumentType]


@pytest.mark.parametrize("provider", ["anthropic", "openai", "openrouter"])
def test_every_provider_has_three_presets(provider: str) -> None:
    assert set(PRESETS[provider]) == {"fast", "balanced", "deep"}  # type: ignore[index]


def test_presets_follow_the_provider() -> None:
    s = make(model_provider="openai")
    assert resolve("fast", s).id == "openai:gpt-6-luna"
    assert resolve("deep", s).id == "openai:gpt-6.2-astra"


def test_bare_override_keeps_the_provider() -> None:
    s = make(model_provider="openrouter", model_fast="google/gemini-4-flash")
    assert resolve("fast", s).id == "openrouter:google/gemini-4-flash"


def test_qualified_override_switches_provider_for_one_preset() -> None:
    s = make(model_provider="anthropic", model_deep="openai:gpt-6.2-astra")
    assert resolve("deep", s).id == "openai:gpt-6.2-astra"
    assert resolve("balanced", s).id == "anthropic:claude-sonnet-5-5"


def test_unknown_provider_in_override_is_rejected() -> None:
    with pytest.raises(ModelConfigError):
        resolve("fast", make(model_fast="mistral:large"))


def test_missing_key_gives_a_clear_error() -> None:
    with pytest.raises(ModelConfigError, match="OPENAI_API_KEY"):
        get_model("fast", make(model_provider="openai"))


def test_builds_the_right_chat_model_class() -> None:
    assert isinstance(get_model("fast", make(anthropic_api_key="k")), ChatAnthropic)
    assert isinstance(
        get_model("fast", make(model_provider="openai", openai_api_key="k")), ChatOpenAI
    )
    assert isinstance(
        get_model("fast", make(model_provider="openrouter", openrouter_api_key="k")),
        ChatOpenRouter,
    )

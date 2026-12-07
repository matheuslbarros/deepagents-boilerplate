"""Model presets.

Agents ask for a *preset* (`fast`, `balanced`, `deep`), never a model name.
The preset resolves to a model for the configured provider, so switching
provider or upgrading a model is a one-line change in `.env`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel

from app.config import Preset, Provider, Settings, get_settings

PRESETS: dict[Provider, dict[Preset, str]] = {
    "anthropic": {
        "fast": "claude-haiku-5-5",
        "balanced": "claude-sonnet-5-5",
        "deep": "claude-opus-5-5",
    },
    "openai": {
        "fast": "gpt-6-luna",
        "balanced": "gpt-6.2-sol",
        "deep": "gpt-6.2-astra",
    },
    "openrouter": {
        "fast": "anthropic/claude-haiku-5.5",
        "balanced": "anthropic/claude-sonnet-5.5",
        "deep": "anthropic/claude-opus-5.5",
    },
}
"""Default model per provider and preset. Override any of them with
MODEL_FAST, MODEL_BALANCED or MODEL_DEEP."""

PROVIDERS: tuple[Provider, ...] = ("anthropic", "openai", "openrouter")


class ModelConfigError(ValueError):
    """Raised when a preset can't be resolved to a usable model."""


@dataclass(frozen=True)
class ModelSpec:
    provider: Provider
    name: str

    @property
    def id(self) -> str:
        """`provider:name`, the form `init_chat_model` understands."""
        return f"{self.provider}:{self.name}"


def resolve(preset: Preset, settings: Settings | None = None) -> ModelSpec:
    """Turn a preset into a provider and model name, applying overrides."""
    settings = settings or get_settings()
    override = settings.preset_override(preset)
    if override:
        provider_part, sep, name = override.partition(":")
        if sep:
            if provider_part not in PROVIDERS:
                msg = f"Unknown provider {provider_part!r} in MODEL_{preset.upper()}={override!r}"
                raise ModelConfigError(msg)
            return ModelSpec(provider=provider_part, name=name)  # type: ignore[arg-type]
        return ModelSpec(provider=settings.model_provider, name=override)
    return ModelSpec(
        provider=settings.model_provider,
        name=PRESETS[settings.model_provider][preset],
    )


def get_model(preset: Preset, settings: Settings | None = None) -> BaseChatModel:
    """Build the chat model for a preset."""
    settings = settings or get_settings()
    spec = resolve(preset, settings)
    key = settings.api_key_for(spec.provider)
    if key is None or not key.get_secret_value():
        msg = (
            f"Preset {preset!r} uses {spec.id}, but {spec.provider.upper()}_API_KEY is not set. "
            "Add it to .env or change MODEL_PROVIDER."
        )
        raise ModelConfigError(msg)

    kwargs: dict[str, Any] = {"api_key": key.get_secret_value()}
    if spec.provider == "openrouter":
        kwargs["app_title"] = "deep-agents-boilerplate"
    return init_chat_model(spec.id, **kwargs)

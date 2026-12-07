"""Deterministic checks scored on every run. Each returns a LangSmith score."""

from __future__ import annotations

from typing import Any


def includes_expected_text(outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> bool:
    answer = str(outputs.get("answer", "")).lower()
    return all(text.lower() in answer for text in reference_outputs.get("must_include", []))


def delegated_correctly(outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> bool:
    expected = reference_outputs.get("subagent")
    return expected is None or expected in outputs.get("subagents", [])


def used_expected_tool(outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> bool:
    expected = reference_outputs.get("tool")
    return expected is None or expected in outputs.get("tools", [])


def asked_for_approval(outputs: dict[str, Any], reference_outputs: dict[str, Any]) -> bool:
    expected = reference_outputs.get("approval")
    return expected is None or expected in outputs.get("approvals", [])


EVALUATORS = [includes_expected_text, delegated_correctly, used_expected_tool, asked_for_approval]

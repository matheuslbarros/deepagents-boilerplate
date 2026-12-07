"""The eval dataset: questions plus what a good run must show.

Reference outputs:
- `must_include`: strings the final answer must contain (case-insensitive).
- `subagent`: the subagent the main agent should delegate to, if any.
- `tool`: a tool the main agent itself should call, if any.
- `approval`: a tool that should stop for approval (evals always reject).
"""

from __future__ import annotations

from typing import Any

DATASET_NAME = "deep-agents-boilerplate"

EXAMPLES: list[dict[str, Any]] = [
    {
        "inputs": {"question": "What is 17.5% of 2,480? Check it with code."},
        "outputs": {"must_include": ["434"], "tool": "eval"},
    },
    {
        "inputs": {"question": "Add a contact named Ana Souza who works at Acme."},
        "outputs": {"must_include": ["Ana"], "subagent": "database"},
    },
    {
        "inputs": {"question": "Delete the contact with id 1 from the database."},
        "outputs": {"subagent": "database", "approval": "delete_record"},
    },
    {
        "inputs": {"question": "Use the shell to print the current date."},
        "outputs": {"subagent": "shell", "approval": "execute"},
    },
    {
        "inputs": {"question": "Which skills do you have? Answer with their names."},
        "outputs": {"must_include": ["research-brief", "data-check"]},
    },
]

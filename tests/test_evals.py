from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from app.agents.database import build_database_agent
from app.agents.main import build_main_agent
from app.config import Settings
from evals.dataset import EXAMPLES
from evals.evaluators import (
    EVALUATORS,
    asked_for_approval,
    delegated_correctly,
    includes_expected_text,
)
from evals.target import run_agent
from tests.fakes import call, say, script


def test_every_example_is_scorable() -> None:
    empty: dict[str, Any] = {"answer": "", "tools": [], "subagents": [], "approvals": []}
    for example in EXAMPLES:
        for evaluator in EVALUATORS:
            assert isinstance(evaluator(empty, example["outputs"]), bool)


def test_evaluators() -> None:
    out = {"answer": "Added Ana", "tools": ["task"], "subagents": ["database"], "approvals": []}
    assert includes_expected_text(out, {"must_include": ["ana"]})
    assert delegated_correctly(out, {"subagent": "database"})
    assert not asked_for_approval(out, {"approval": "delete_record"})


async def test_target_rejects_every_approval(settings: Settings) -> None:
    def build(run_settings: Settings) -> Any:
        database = build_database_agent(
            run_settings,
            model=script(call("delete_record", {"table": "contacts", "id": 1}), say("rejected")),
        )
        return build_main_agent(
            run_settings,
            model=script(
                call("task", {"subagent_type": "database", "description": "delete 1"}),
                say("The delete was not approved."),
            ),
            subagents=[database],
            checkpointer=InMemorySaver(),
            store=InMemoryStore(),
        )

    outputs = await run_agent("delete contact 1", settings, build=build)
    assert outputs["approvals"] == ["delete_record"]
    assert outputs["subagents"] == ["database"]
    assert asked_for_approval(outputs, {"approval": "delete_record"})

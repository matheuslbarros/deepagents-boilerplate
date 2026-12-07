"""Run the evals.

    uv run python -m evals.run            # LangSmith experiment (needs LANGSMITH_API_KEY)
    uv run python -m evals.run --local    # print scores here, no LangSmith

Both call the real models configured in .env.
"""

from __future__ import annotations

import argparse
import asyncio
from typing import Any

from app.config import configure_tracing, get_settings
from app.models import resolve
from evals.dataset import DATASET_NAME, EXAMPLES
from evals.evaluators import EVALUATORS
from evals.target import run_agent


async def target(inputs: dict[str, Any]) -> dict[str, Any]:
    return await run_agent(inputs["question"])


async def run_local() -> int:
    failures = 0
    for example in EXAMPLES:
        outputs = await target(example["inputs"])
        scores = {e.__name__: e(outputs, example["outputs"]) for e in EVALUATORS}
        failed = [name for name, ok in scores.items() if not ok]
        failures += bool(failed)
        status = "FAIL " + ", ".join(failed) if failed else "pass"
        print(f"[{status}] {example['inputs']['question']}")
    print(f"\n{len(EXAMPLES) - failures}/{len(EXAMPLES)} examples passed")
    return 1 if failures else 0


async def run_langsmith() -> int:
    from langsmith import Client, aevaluate

    client = Client()
    if not client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.create_dataset(DATASET_NAME, description="Deep agents boilerplate evals")
        client.create_examples(dataset_id=dataset.id, examples=EXAMPLES)

    settings = get_settings()
    model = resolve(settings.main_preset, settings).id
    await aevaluate(
        target,
        data=DATASET_NAME,
        # LangSmith accepts (outputs, reference_outputs) evaluators; its types lag.
        evaluators=EVALUATORS,  # pyright: ignore[reportArgumentType]
        experiment_prefix=model.replace(":", "-").replace("/", "-"),
        metadata={"provider": settings.model_provider, "main_model": model},
        max_concurrency=2,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", action="store_true", help="score here without LangSmith")
    args = parser.parse_args()

    settings = get_settings()
    if args.local:
        return asyncio.run(run_local())
    if not configure_tracing(settings):
        parser.error("Set LANGSMITH_TRACING=true and LANGSMITH_API_KEY, or use --local.")
    return asyncio.run(run_langsmith())


if __name__ == "__main__":
    raise SystemExit(main())

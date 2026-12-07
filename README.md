# Deep Agents Boilerplate

A starting point for building agents with [LangChain Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview) in Python. It's small enough to read in an afternoon and shaped so new agents, tools and skills slot in without touching the rest.

You get a main agent that plans, remembers and delegates to three subagents:

| Agent | What it does | Preset | Guardrails |
| --- | --- | --- | --- |
| **main** | Plans with todos, follows skills, keeps notes in the workspace, runs JavaScript with `eval`, delegates with `task` | balanced | Can't edit skills |
| **research** | Searches the web with Tavily and saves cited findings | balanced | Can write only to `/results/` and its own memory |
| **database** | Creates, reads, updates and deletes rows in SQLite | fast | Allowlisted tables and columns, bound parameters, **every delete needs approval** |
| **shell** | Runs commands on your machine | fast | **Every command needs approval**, no API keys in its environment |

Every agent has its own long-term memory (`/memories/AGENTS.md`) that no other agent can read.

## Quick start

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env      # then set MODEL_PROVIDER and that provider's key
uv run app info           # check which models each agent will use
uv run app chat --thread demo
```

Try: "Add a contact named Ana from Acme, then delete her." The CLI shows each tool call and stops to ask before the delete.

## Choosing models

Pick a provider with `MODEL_PROVIDER` and set its key. Agents ask for a preset, never a model name:

| Provider | `fast` | `balanced` | `deep` |
| --- | --- | --- | --- |
| `anthropic` | claude-haiku-5-5 | claude-sonnet-5-5 | claude-opus-5-5 |
| `openai` | gpt-6-luna | gpt-6.2-sol | gpt-6.2-astra |
| `openrouter` | anthropic/claude-haiku-5.5 | anthropic/claude-sonnet-5.5 | anthropic/claude-opus-5.5 |

- `MAIN_PRESET`, `RESEARCH_PRESET`, `DATABASE_PRESET`, `SHELL_PRESET` choose the preset per agent.
- `MODEL_FAST`, `MODEL_BALANCED`, `MODEL_DEEP` override a preset. A bare name keeps the provider (`MODEL_FAST=google/gemini-4-flash` on OpenRouter); `provider:name` mixes providers (`MODEL_DEEP=openai:gpt-6.2-astra`).
- The defaults live in `src/app/models.py`.

## Talking to it in LangSmith Studio

```bash
uv run langgraph dev
```

The terminal prints a Studio link. The graph is `main` (see `langgraph.json`). Studio shows approval requests as interrupts you can approve or reject. Under `langgraph dev` the server keeps threads and memories in its own store, separate from the CLI's `data/state.db`.

## Tracing and evals

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` to send traces to LangSmith (project `LANGSMITH_PROJECT`). Tracing stays off unless both are set.

```bash
uv run python -m evals.run           # LangSmith experiment
uv run python -m evals.run --local   # scores printed here, no LangSmith
```

The evals in `evals/` run the main agent on a small dataset in a throwaway workspace and score whether it answered correctly, delegated to the right subagent, used the right tool and asked for approval where it should. Every approval is rejected during evals, so nothing is ever deleted or executed.

## How it fits together

```
src/app/
  config.py          settings from env vars (.env)
  models.py          presets per provider -> chat model
  backends.py        memory and disk routes shared by all agents
  storage.py         SQLite checkpointer and store for the CLI, memory seeding
  prompts/*.md       one system prompt per agent
  tools/search.py    Tavily search
  tools/database.py  allowlisted SQLite CRUD
  agents/main.py     the main agent
  agents/research.py, database.py, shell.py   one factory per subagent
  agents/registry.py the list of subagents
  graph.py           entry point for langgraph dev / Studio
  cli.py             `app chat` and `app info`
skills/              SKILL.md files the main agent can follow
memories/seed/       starting memory for each agent (copied once by the CLI)
evals/               LangSmith dataset, target and evaluators
tests/               unit tests with a scripted fake model (no API calls)
```

### Files each agent can see

Each agent has its own `CompositeBackend`, so paths mean different things to different agents:

| Path | main | research | database | shell |
| --- | --- | --- | --- | --- |
| `/memories/` | store, namespace `main` | store, namespace `research` | store, namespace `database` | store, namespace `shell` |
| `/workspace/` | `workspace/` on disk | | | |
| `/skills/` | `skills/` on disk (read-only) | | | |
| `/results/` | | `workspace/research/` | | |
| everything else | scratch in thread state | scratch (writes denied) | scratch in thread state | `workspace/shell/` on disk |

Memories live in the LangGraph store under a namespace per agent, not on disk, which is why no agent, and no shell command, can read another agent's memory. The main agent can read everything the subagents save in `workspace/`.

### Approvals

The database and shell agents are compiled subagents. Compiled subagents don't inherit the main agent's `interrupt_on`, so each one sets its own (`INTERRUPT_ON` in `agents/database.py` and `agents/shell.py`). The pause still surfaces at the main agent, where the CLI or Studio asks you to approve or reject.

## Extending it

- **A tool:** add it under `src/app/tools/` and pass it to an agent's `tools=`.
- **A skill:** add `skills/<name>/SKILL.md` with `name` and `description` frontmatter. The main agent picks it up on the next run.
- **A subagent:** copy `agents/research.py`, give it its own backend with `memory_route("<name>")`, add a prompt in `prompts/`, and register the factory in `agents/registry.py`. The memory isolation test covers it automatically.
- **Your own data:** edit `SCHEMA` in `tools/database.py`.

## Development

```bash
uv run pytest              # fast unit tests, no API calls
uv run pytest -m live      # a real call per preset, using your .env
uv run ruff check . && uv run ruff format --check . && uv run pyright
```

## Safety notes

- `LocalShellBackend` is not a sandbox. Commands start in `workspace/shell/` but can reach anything your user can. Keep the approval on, or swap in a sandbox backend for anything untrusted.
- The `eval` tool runs JavaScript in QuickJS with no file or network access.
- Text from web pages and tool results is data. The prompts say so, but approvals and permissions are what actually enforce the limits.

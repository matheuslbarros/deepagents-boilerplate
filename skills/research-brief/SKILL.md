---
name: research-brief
description: How to scope a research question, hand it to the research subagent and turn its findings into a short brief saved in the workspace.
---

# Research brief

Use this when the user wants something looked up, compared or summarised from the web.

1. Restate the question in one sentence and list what a good answer must cover. Ask the user only if the scope is genuinely unclear.
2. Delegate to the `research` subagent with `task`. Include the question, what to cover, and a file name for the results, like `/results/<topic>.md`.
3. Read the result from `/workspace/research/<topic>.md`.
4. Reply with the answer first, then up to five supporting points, each with its source link.
5. Tell the user where the full notes are saved.

Keep briefs under 300 words unless the user asks for more.

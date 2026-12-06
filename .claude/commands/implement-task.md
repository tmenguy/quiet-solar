---
description: TDD implementation of the story under custom_components/quiet_solar/, pass the impacted quality gate (--impacted), open PR, run the review loop on it.
---

> **Preferred entry**: open a fresh terminal in the worktree and run
> `claude --agent qs-implement-task` (interactive session — you can
> drive the implementation mid-flight and answer the review loop's
> questions).
>
> **This slash command is the degraded fallback** — kept for Claude
> Desktop and any chat without a CLI launcher. It spawns a one-shot
> non-interactive `Agent`-tool sub-process; the persona runs to
> completion and returns a final summary, and you cannot interject. This
> is the broken-by-design UX that QS-175 mitigates — we keep the slash
> command **only as a fallback**, not as the primary flow.

Use the **qs-implement-task** subagent to handle this. The subagent
discovers task context from the branch name.

Expected outcome:
- TDD-implemented code under `custom_components/quiet_solar/` and tests.
- `python scripts/qs/quality_gate.py --impacted` passes (changed lines
  100% covered; the whole-suite gate — pytest 100% cov + ruff + mypy +
  translations — runs authoritatively in CI on every PR).
- For change sets touching any `tests/qs`-pinned non-Python file
  (agent files, commands, workflow docs, `.claude/settings.json`) —
  even when Python files changed too —
  `python scripts/qs/quality_gate.py --quick tests/qs` also passes
  before commit (testmon cannot see non-Python files, so `--impacted`
  alone is blind there).
- A story that turns out to hold several releases may be split before
  the PR opens, only on your yes (never a bug): the story is narrowed to
  slice 1 and `split_task.py` files the later slices as linked issues.
- Auto-committed, pushed, PR opened.
- The adversarial review loop run on that PR in the same session
  (reviewer sub-agents, finding verifier, fixes, re-review — recorded in
  the review ledger and summarised in one PR comment, after offering to
  file the follow-ups worth it as linked issues). In this one-shot
  fallback the loop cannot ask its questions: it stops at the first one —
  possibly the follow-up offer, after the push.
- Next-phase command printed: launcher form (`claude --agent
  qs-finish-task`) plus slash-command fallback (`/finish-task`).

User request:
$ARGUMENTS

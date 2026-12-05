# Quiet Solar — OpenCode pipeline

This file is the OpenCode entry point. OpenCode does NOT read
`CLAUDE.md`; project rules and code-style rules are canonical under
`docs/workflow/` (shared across harnesses), while OpenCode-specific
launcher + HTTP-API session spawn live under
`scripts/qs/launchers/opencode.py` and `scripts/qs/spawn_session.py`.

## Project overview

Quiet Solar is a Home Assistant custom component that optimizes solar
energy self-consumption through a constraint-based solver.

## Required reading (load with the Read tool on startup)

- `docs/workflow/project-rules.md` — commands, architecture
  constraints, workflow routing
- `docs/workflow/project-context.md` — 42-rule code style set
- `docs/workflow/overview.md` — static-agent pipeline overview

## Commands

Activate `source venv/bin/activate` for all Python commands.
`scripts/qs/quality_gate.py` is the **single test entry point** — it
owns the cache, `pytest-xdist` parallelization, `COVERAGE_CORE=sysmon`,
and scope detection. Raw `pytest` bypasses all four; use it only for
ad-hoc single-node debugging (positional must contain `::`).

```bash
python scripts/qs/quality_gate.py --impacted  # MANDATORY pre-commit gate (QS-276): testmon-selected tests + changed-line 100% cov + the CI-mirrored cheap checks (ruff lint, ruff format, mypy, translations when relevant), self-healing
python scripts/qs/quality_gate.py --quick tests/qs  # REQUIRED supplement when the change set touches tests/qs-pinned non-Python files: agent files, commands, workflow docs, .claude/settings.json (testmon cannot see non-Python files)
python scripts/qs/quality_gate.py --quick tests/test_solver.py  # fast TDD inner loop on an explicit path
python scripts/qs/quality_gate.py          # full gate (cov + ruff + mypy + translations) — EXPLICIT user request only; CI owns it
python scripts/qs/quality_gate.py --full   # force the full suite regardless of scope detection (a bare run scope-skips on dev-only / ui-only trees)
python scripts/qs/quality_gate.py --cache  # skip repeated FULL-gate runs if git state matches last pass
python scripts/qs/quality_gate.py --fix    # auto-fix ruff format / lint
python scripts/qs/quality_gate.py --json   # JSON output for scripts
python scripts/qs/quality_gate.py --seed-testmon  # refresh the testmon baseline (non-gate; used by finish-task)
python scripts/qs/quality_gate.py --seed-testmon-status  # read-only: report the detached --seed-testmon run's completion (0 = ok, 4 = running, 1 = rerun, 3 = no status)
```

## Architecture constraints

- **Two-layer boundary**: `home_model/` NEVER imports `homeassistant.*`. `ha_model/` bridges both.
- **Solver step size**: `SOLVER_STEP_S = 900` in `const.py` — don't touch.
- **All config keys in `const.py`** — never hardcode strings.
- **Async rules**: no blocking calls in async code, use `hass.async_add_executor_job()`.
- **Logging**: lazy `%s`, no f-strings in log calls, no periods at end.
- **Translations**: NEVER edit `translations/en.json` — edit `strings.json`, run `bash scripts/generate-translations.sh`.

## Pipeline — eight phase agents

Each phase runs as an OpenCode session with the corresponding static
agent activated (via the agent picker in the OpenCode UI):

| Phase                | Static agent              | Where         |
| -------------------- | ------------------------- | ------------- |
| Setup task           | `qs-setup-task`           | main checkout |
| Create plan          | `qs-create-plan`          | worktree      |
| Diagnose task        | `qs-diagnose-task`        | worktree      |
| Decompose epic       | `qs-decompose-epic`       | worktree      |
| Implement (product)  | `qs-implement-task`       | worktree      |
| Implement (dev-env)  | `qs-implement-setup-task` | worktree      |
| Finish task          | `qs-finish-task`          | worktree      |
| Release              | `qs-release`              | main checkout |

What to do next: `python scripts/qs/what_next.py --text` (the
`/what-next` list).

There is no review phase (QS-455): each implement agent runs the
adversarial review loop on its own PR in the same session, then hands
off to `finish-task`.

Static agents live in `.opencode/agents/`. They discover task context
at runtime via `python scripts/qs/context.py` (no per-task rendering).

Phase handoffs additionally emit a
`python scripts/qs/spawn_session.py --agent <name> --directory <wd>`
one-liner the user may paste into a fresh terminal to spawn an in-band
session bound to the next phase. See `docs/workflow/overview.md` and
`docs/workflow/harness.md` for the launcher dispatch model.

## No slash commands

OpenCode commands accept a single static `agent:` and cannot
dynamically dispatch — the UI agent picker is the canonical activation
surface, so `.opencode/commands/` is intentionally absent.

## Quality gate

`python scripts/qs/quality_gate.py --impacted` is the mandatory
pre-commit gate — testmon-selected tests + changed-line 100% coverage +
the CI-mirrored cheap checks (ruff lint, ruff format, mypy,
translations when relevant). For change sets touching `tests/qs`-pinned
non-Python files — agent files, commands, workflow docs,
`.claude/settings.json` — `--quick tests/qs` is a required supplement
even when Python files changed too; testmon cannot see non-Python
files. `--quick PATH` is the fast TDD inner loop; the bare full gate
runs authoritatively in CI (local runs only on explicit user request) —
see the Commands section above for the full grammar.

## Legacy

The previous per-task-rendering OpenCode pipeline lives under
`legacy/`. Frozen historical code — do not modify or import. Will be
deleted after the static-agent pipeline is proven in production.

## Commit discipline

See `docs/workflow/project-rules.md` § "Workflow routing" (specifically
its "Commit authorization" paragraph). Agents are authorized to commit
and push as part of their defined workflow steps (e.g.,
`qs-implement-task` auto-commits + opens a PR after the quality gate
passes). Outside of agent-driven phases, always ask the user before
committing.

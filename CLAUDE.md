# CLAUDE.md

Quiet Solar's development pipeline. Read
[docs/workflow/project-rules.md](docs/workflow/project-rules.md) and
[docs/workflow/project-context.md](docs/workflow/project-context.md)
before doing substantive work; project-rules.md lists the docs to read on
demand.

**No auto-memory.** Do not use or write Claude Code auto-memory for this
project: `CLAUDE.md` and `docs/` are the only durable context.

## Commands

Each phase is its own interactive session. Preferred: open the launcher
the previous phase printed, or run `claude --agent qs-<phase>` in a fresh
terminal. The slash form runs the phase as a one-shot sub-agent, which
cannot take your answers mid-way; in the desktop app, open a new session
on the pinned worktree instead (see
[docs/workflow/harness.md](docs/workflow/harness.md)).

| Phase                | Preferred                                | Fallback                | Where         |
| -------------------- | ---------------------------------------- | ----------------------- | ------------- |
| Setup task           | `claude --agent qs-setup-task`           | `/setup-task`           | main checkout |
| Create plan          | `claude --agent qs-create-plan`          | `/create-plan`          | worktree      |
| Diagnose task        | `claude --agent qs-diagnose-task`        | `/diagnose-task`        | worktree      |
| Implement (product)  | `claude --agent qs-implement-task`       | `/implement-task`       | worktree      |
| Implement (factory)  | `claude --agent qs-implement-setup-task` | `/implement-setup-task` | worktree      |
| Finish task          | `claude --agent qs-finish-task`          | `/finish-task`          | worktree      |
| Release              | `claude --agent qs-release`              | `/release`              | main checkout |
| What next            | `/what-next`                             | `python scripts/qs/what_next.py --text` | any checkout |

`bug-product` tasks go setup → diagnose → implement → finish; every other
lane goes setup → create-plan → implement → finish. The implement agent
reviews its own PR in the same session (there is no review phase);
reopening it on a branch with a PR resumes the review loop. Pipeline
shape: [docs/workflow/overview.md](docs/workflow/overview.md).

Agents are rendered from `scripts/qs/agent_templates/` into the
gitignored `.claude/agents/`: edit the template, never the rendered file.
On a fresh clone run `python scripts/qs/render_agents.py` once. Models
are set in `scripts/qs/models.py` only.

## Quality gate

- `python scripts/qs/quality_gate.py --quick <test paths>` while iterating.
- `python scripts/qs/quality_gate.py --impacted` before every commit: the
  affected tests, 100% coverage of the changed lines, and the checks the
  change set needs.
- `python scripts/qs/quality_gate.py` (everything CI runs) only when the
  user asks; CI runs it on every PR.

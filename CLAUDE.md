# CLAUDE.md

Quiet Solar's development pipeline. Read
[docs/workflow/project-rules.md](docs/workflow/project-rules.md) and
[docs/workflow/project-context.md](docs/workflow/project-context.md)
before doing substantive work; project-rules.md lists the docs to read on
demand.

**No auto-memory.** Do not use or write Claude Code auto-memory for this
project: `CLAUDE.md` and `docs/` are the only durable context.

## Commands

A task runs in two sessions the pipeline starts, driven by buttons. Type
`/setup-task …` in a session on the main checkout: setup proposes the
lane and a short name in one question and, on yes, starts the plan
session in the background (in the desktop app's sidebar and on the
phone, already working). The plan ends on its finalize, which starts
the implem session; the implementation ends on "Finish the task?", and
the finish runs inside the implement session as a sub-agent. By hand, run
`claude --agent qs-<phase>` in the right directory. The other slash
forms run the phase as a one-shot sub-agent, which cannot take your
answers mid-way (see [docs/workflow/harness.md](docs/workflow/harness.md)).

| Phase                | Started by                                   | By hand                                  | Where         |
| -------------------- | -------------------------------------------- | ---------------------------------------- | ------------- |
| Setup task           | `/setup-task` (runs in the session)          | `claude --agent qs-setup-task`           | main checkout |
| Create plan          | setup's question                             | `claude --agent qs-create-plan`          | worktree      |
| Diagnose task        | setup's question                             | `claude --agent qs-diagnose-task`        | worktree      |
| Implement (product)  | the plan's finalize                          | `claude --agent qs-implement-task`       | worktree      |
| Implement (factory)  | the plan's finalize                          | `claude --agent qs-implement-setup-task` | worktree      |
| Finish task          | "Finish the task?" (a sub-agent)             | `/finish-task`                           | worktree      |
| Release              | `/release` (runs in the session)             | `claude --agent qs-release`              | main checkout |
| What next            | `/what-next`                                 | `python scripts/qs/what_next.py --text`  | any checkout  |

`bug-product` tasks go setup → diagnose → implement → finish; every other
lane goes setup → create-plan → implement → finish. The implement agent
reviews its own PR in the same session (there is no review phase) and
runs the finish there; reopening it on a branch with a PR resumes the
review loop. Pipeline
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

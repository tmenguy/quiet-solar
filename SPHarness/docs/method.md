# The development method

This page opens the method by which a task goes from its issue to its
merged pull request, through the phases of the pipeline. Read
[SPHarness/docs/rules.md](rules.md) (the method's rules), then the
project's [docs/project/rules.md](../../docs/project/rules.md) and
[docs/project/context.md](../../docs/project/context.md), before doing
substantive work; the method's rules list the docs to read on demand.

**No auto-memory.** Do not use or write Claude Code auto-memory for this
project: `AGENTS.md`, `docs/` and `SPHarness/docs/` are the only durable
context.

## Commands

A task runs in two sessions the pipeline starts, driven by buttons. Type
`/sph-setup-task …` in a session on the main checkout: setup proposes the
lane and a short name in one question and, on yes, starts the plan
session in the background (in the desktop app's sidebar and on the
phone, already working). The plan ends on its finalize, which starts
the implem session; the implementation ends on "Finish the task?", and
the finish runs inside the implement session as a sub-agent. By hand, run
`claude --agent sph-<phase>` in the right directory. The other slash
forms run the phase as a one-shot sub-agent, which cannot take your
answers mid-way (see [SPHarness/docs/harness.md](harness.md)).

| Phase               | Started by                              | By hand                                        | Where         |
| ------------------- | --------------------------------------- | ---------------------------------------------- | ------------- |
| Setup task          | `/sph-setup-task` (runs in the session) | `claude --agent sph-setup-task`                | main checkout |
| Create plan         | setup's question                        | `claude --agent sph-create-plan`               | worktree      |
| Diagnose task       | setup's question                        | `claude --agent sph-diagnose-task`             | worktree      |
| Implement (product) | the plan's finalize                     | `claude --agent sph-implement-task`            | worktree      |
| Implement (factory) | the plan's finalize                     | `claude --agent sph-implement-setup-task`      | worktree      |
| Finish task         | "Finish the task?" (a sub-agent)        | `/sph-finish-task`                             | worktree      |
| Release             | `/sph-release` (runs in the session)    | `claude --agent sph-release`                   | main checkout |
| What next           | `/sph-what-next`                        | `python SPHarness/scripts/what_next.py --text` | any checkout  |

`bug-product` tasks go setup → diagnose → implement → finish; every other
lane goes setup → create-plan → implement → finish. The implement agent
reviews its own PR in the same session (there is no review phase) and
runs the finish there; reopening it on a branch with a PR resumes the
review loop. Pipeline
shape: [SPHarness/docs/overview.md](overview.md).

Agents are rendered from `SPHarness/scripts/agent_templates/` into the
gitignored `.claude/agents/`: edit the template, never the rendered file.
On a fresh clone, build the harness's environment, then render the agents
once: [SPHarness/docs/install.md](install.md), "A new machine". Models
are set in `SPHarness/scripts/models.py` only.

## Quality gate

The gate's three runs are in [SPHarness/docs/rules.md](rules.md) "The
quality gate".

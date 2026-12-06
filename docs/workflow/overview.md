# Workflow overview — static-agent pipeline

This document describes the development pipeline for Quiet Solar. It works
identically across Claude Code, OpenCode, and Codex;
harness-specific machinery (session spawning, launcher emission) is
isolated in `scripts/qs/launchers/`.

## The five phases

```text
  setup-task → create-plan → implement-task → finish-task → release
                                                             (independent)
```

The sketch above is the default path. The diagram below is the full
picture: the lane variants, the review loop that runs inside the
implement phase, and, marked ✋, where the maintainer decides in each
phase. The dashed arrow is a separate decision.

```mermaid
flowchart TB
    setup["setup-task · main checkout<br/>issue · lane · branch · worktree<br/>stops on an open or abandoned blocker<br/>✋ lane question (if undeclared)"]

    subgraph STD["feature × product/factory · bug × factory"]
        plan["create-plan<br/>story file · adversarial plan review<br/>✋ intake · decisions · alignment check"]
    end

    subgraph BUG["bug × product"]
        diag["diagnose-task<br/>root cause · red-test spec<br/>✋ evidence · decisions · alignment check"]
    end

    subgraph EPIC["epic × factory · no implement, no PR"]
        dec["decompose-epic<br/>epic doc · children filed · landed on main<br/>✋ decomposition · alignment check"]
    end

    impl["implement-task / implement-setup-task<br/>TDD · --impacted gate · PR · review loop<br/>✋ review decisions · round cap · follow-up offer"]
    fin["finish-task<br/>CI checks · merge (if a PR is open) · worktree cleanup<br/>what this merge unblocked<br/>✋ merge authorization"]
    rel["release · main checkout<br/>✋ confirm the dry run"]

    setup --> plan
    setup --> diag
    setup --> dec
    plan -->|"story committed"| impl
    diag -->|"diagnosis committed"| impl
    impl -->|"review loop"| impl
    impl -->|"review loop done"| fin
    diag -->|"superseded / no defect"| fin
    dec -->|"epic doc landed"| fin
    fin -.->|"separate decision"| rel

    classDef phase fill:#EDF2FF,stroke:#3B5BDB,color:#212529
    class setup,plan,diag,dec,impl,fin,rel phase
    style STD fill:#F8F9FA,stroke:#868E96,color:#212529
    style BUG fill:#F8F9FA,stroke:#868E96,color:#212529
    style EPIC fill:#F8F9FA,stroke:#868E96,color:#212529
```

There is no separate review phase (QS-455): the implement phase reviews
its own PR in the same session — reviewer sub-agents, a finding
verifier, the fixes, another round — and hands off to `finish-task` once
the loop is done. See [adversarial-review.md](adversarial-review.md)
"The code-review loop".

The **bug × product** lane (QS-335) diverges into a diagnose-first flow:
`create-plan` is replaced by `diagnose-task` for that lane only
(`setup → diagnose → fix (implement + review loop) → finish`), and its
review loop runs a bug roster. See
[lanes/bug-product.md](lanes/bug-product.md).

The **epic × factory** lane (QS-340) has no implement phase and no PR:
`setup → decompose → finish`. `decompose-epic` drafts and reviews the
rationale document `docs/epics/QS-<N>.md`, files the children whose turn
has come, lands the document on `main` by direct commit and syncs the
epic issue; `finish-task` discards the short-lived docs-only worktree.
See [lanes/epic-factory.md](lanes/epic-factory.md).

| Phase            | Where it runs        | What it produces                            |
| ---------------- | -------------------- | ------------------------------------------- |
| `setup-task`     | main checkout        | issue, branch `QS_<N>`, worktree            |
| `create-plan`    | worktree             | story file at `docs/stories/QS-<N>.story.md` via an interactive discuss/review/finalize loop, committed at finalize |
| `diagnose-task`  | worktree             | bug × product lane only — replaces `create-plan`: diagnosis story (root cause, red-test spec) via an interactive diagnose/review/finalize loop |
| `decompose-epic` | worktree             | epic × factory lane only — replaces `create-plan` and `implement-task`: epic document on `main` (direct commit), children filed just in time, epic issue synced |
| `implement-task` | worktree             | TDD code, green quality gate, PR opened — then the review loop on that PR (parallel reviewers, finding verifier, fixes, re-review), recorded in the review ledger |
| `finish-task`    | worktree             | PR merged, worktree removed                 |
| `release`        | main checkout        | tag, manifest bump, GitHub Release          |

Two phases (`setup-task`, `release`) are entered from the main checkout;
the rest run in the worktree. `/what-next` (QS-470) runs from any
checkout: it only reads.

## Templated agents — rendered per worktree

There is exactly **one Jinja template per agent**, checked in to
`scripts/qs/agent_templates/` (`qs-<name>.md.j2`). `scripts/qs/render_agents.py`
renders them into the two harness directories `.claude/agents/` and
`.opencode/agents/` — **gitignored outputs**, one faithful merge per agent
(QS-357). The template is the tracked source of truth; never edit a rendered
file. Custom delimiters (`[[ ]]` for variables, `[% %]` for blocks) keep the
prose's literal `{{...}}` placeholders inert.

The lane-aware orchestrators are rendered with their **task facts and lane
protocol inlined** into the system prompt, so a session starts oriented;
only volatile facts (PR number, story existence) stay a
runtime `python scripts/qs/context.py` lookup. Rendering happens
automatically at worktree birth (`setup_task.py`), at every phase handoff
(`next_step.py`), and post-merge on `main` (`qs-finish-task`); a fresh clone
runs `python scripts/qs/render_agents.py` once.

This restores the per-task rendering the retired OpenCode pipeline (now under
`legacy/`) used, without its suffixed per-task filenames or hand cleanup.

## Adversarial review (parallel sub-agents)

Two phases fan out into parallel sub-agents that each look at the same
input through a different lens:

- **create-plan** is an on-demand, repeatable review inside its mode
  loop. **Round 1** spawns the 5 global plan reviewers —
  `qs-plan-critic`, `qs-plan-concrete-planner`, `qs-plan-dev-proxy`,
  `qs-plan-scope-guardian`, `qs-plan-premise-checker`. **Round 2+**
  spawns those five **plus `qs-plan-delta-auditor`**, a diff-aware
  reviewer fed an in-context diff of the plan's edits + the prior
  round's accepted findings (from round 2 on, without those kept as
  notes). Every round also spawns `qs-plan-slice-auditor` (QS-472),
  which checks whether the task should be split and whether each slice
  of a split ships alone. The planner triages the findings itself;
  only decisions come back to the user.
- **implement-task** reviews its own PR in a loop. A full round spawns
  `qs-review-blind-hunter`, `qs-review-edge-case-hunter` and
  `qs-review-acceptance-auditor` (plus `qs-review-coderabbit` when
  CodeRabbit is due); a delta round spawns the two hunters — then one
  `qs-review-finding-verifier` post-pass grades their consolidated
  findings, recorded in the per-PR review ledger. Which reviewers run,
  and what happens next, is computed by `scripts/qs/review_ledger.py`.

All of a round's reviewers must be spawned in **one message with
parallel sub-agent invocations** — serial spawning defeats the design
(later reviewers see earlier findings and conform to them). The
code-review finding verifier is the one sequential step: it runs once,
after the fan-out, because it judges the reviewers' output. See
[adversarial-review.md](adversarial-review.md) for the full pattern.

## Orchestrators are interactive sessions; sub-agents are parallel fan-out

The pipeline runs two fundamentally different kinds of agent, and the
launcher distinction matters.

**Phase orchestrators** (`qs-setup-task`, `qs-create-plan`,
`qs-decompose-epic`, `qs-diagnose-task`, `qs-implement-task`,
`qs-implement-setup-task`, `qs-finish-task`, `qs-release`;
`qs-diagnose-task` runs only in the bug × product lane,
`qs-decompose-epic` only in the epic × factory lane) are meant to run as
**interactive
`claude --agent qs-<phase>` sessions**. Claude Code launches a fresh
session whose system prompt IS the agent body, and the user converses
with the persona mid-flight — answering the intake questions and the
alignment check in `qs-create-plan`, deciding the `Discuss` findings and
the round cap of the review loop in `qs-implement-task`, and so on. One
phase = one session (the system prompt
is immutable mid-session). The launcher (`scripts/qs/launchers/`) emits
a `claude --agent qs-<phase>` invocation in the new_context for exactly
this reason.

**Sub-agents** are the plan reviewers spawned by `qs-create-plan` (the
5 global ones and the slice auditor; one more in round 2+, the
delta-auditor), the code reviewers spawned by
the implement agents' review loop, and the finding verifier that follows
them. They never ask the user anything. They **stay as
`Agent`-tool fan-out** — non-interactive, parallel, returning a final
findings report. That's the right shape for them: they're independent
parallel workers, which is exactly what the `Agent` tool is good at.
Making them interactive would defeat the design (later reviewers would
see earlier findings and conform).

**Slash commands stay as a degraded fallback.** Running `/create-plan`
(or any `/qs-*` slash) from the default Claude Code session spawns the
phase orchestrator via the `Agent` tool — non-interactive, one-shot,
returning a final summary with no way for the user to interject. The
persona body executes, but the per-phase "answer mid-flight" UX is
gone. This is broken-by-design UX kept **only as a fallback path** for
environments without the CLI launcher (notably Claude Desktop). The
slash command files under `.claude/commands/` are reworded — not
deleted — to flag this distinction. Exception (QS-434): `/release` runs
the `qs-release` protocol inline in the main session. `/what-next` also
runs inline: it is a read-only list of the issues worth starting, with
no agent (QS-470).

### Claude Desktop limitation

Claude Desktop has no equivalent to `claude --agent`: no URL scheme, no
CLI argument pass-through, and no UI gesture that pre-loads an agent
persona *by itself*. Read with the **cold-start** qualifier, all three
remain true — there is still no way to cold-start a GUI session on a
directory programmatically.

Both qualifiers are load-bearing:

- `/desktop` *can* move an already-running CLI session to the GUI on the
  same directory and branch, persona included — see
  [harness.md](harness.md) → "Hybrid: `/desktop`". What has no
  programmatic entry point is creating a GUI session from nothing.
- **New session** on a directory whose `.claude/settings.local.json`
  carries an `agent` key *does* boot the persona. That is a UI gesture
  which pre-loads one — but only because a settings file was written
  first, which is why the claim is "no gesture by itself" rather than
  "no gesture".

**What does not follow is that GUI users are stuck with the
slash-command fallback.** A fourth mechanism exists, and it is the one
the pipeline uses: the `agent` and `effortLevel` keys in
`.claude/settings.local.json`. The launcher writes them into the worktree
at every handoff, so a GUI session
the user opens there boots as the phase orchestrator with no `--agent`
flag involved. The gesture (**New session** → select directory → name
it), the traps, and the `/desktop` hybrid are documented in
[harness.md](harness.md) → "GUI launch surface (Claude Code Desktop)".

The existing `pycharm_context` (clipboard / AppleScript)
helpers in `scripts/qs/launchers/claude.py` remain the suggested
bridge for IDE-embedded terminals: setup-task emits a `pycharm_context`
shell command that copies
the launcher invocation to the clipboard and opens PyCharm on the
worktree — users then paste into PyCharm's embedded terminal to get
the interactive path. This is honest about the remaining limitation, not
an attempt to automate the GUI with brittle clipboard tricks.

## Phase routing

`create-plan` chooses between two implement-phase variants by the task's **declared target** — the
`target:*` label that `python scripts/qs/context.py` returns as
`target` (QS-321 — never inferred from the files a task touches). An
empty target (no or ambiguous label) STOPs the orchestrator, which asks
the user to label the issue; a failed `context.py` / `gh` lookup STOPs
first with its own message. The two variants:

- **`implement-setup-task`** — `target:factory` (the dev pipeline
  itself: `scripts/`, `.claude/`, `.opencode/`, `legacy/`, `docs/`,
  `.github/`, top-level config). Narrower edit scope; the quality gate
  runs the dev-only fast path.
- **`implement-task`** — `target:product` (production code under
  `custom_components/quiet_solar/`). Full quality gate
  (pytest 100% + ruff + mypy + translations).

**Lanes (QS-332).** Every task is born in exactly one of 6 lanes —
{bug, feature, epic} × {product, factory} — declared at setup as GitHub
labels (`kind:*`, `target:*`, `scale:*`) and exposed by
`python scripts/qs/context.py` as the `lane` field. Each lane has a
protocol file `docs/workflow/lanes/<lane>.md`; orchestrator agents read
their lane file early in the session (falling back to
[phase-protocols.md](phase-protocols.md) when the lane is undeclared —
pre-existing worktrees only). The lane files start as byte-identical
copies of `phase-protocols.md` (enforced by
`tests/qs/docs/test_lanes.py`) and diverge one PR per lane (#335–#340);
`bug-product.md` and `epic-factory.md` have diverged, the rest are still
copies. An **epic** (`scale:epic`, no kind) is an umbrella, not a task:
in the epic × factory lane it runs `setup → decompose → finish` in a
short-lived docs-only worktree, never opens a PR, and its issue stays
open for its lifetime; the children are filed just in time, each as its
own task lane declaring the parent with a `### Parent epic` section, and
a child worktree's `context.py` exposes the parent's document as
`parent_epic_doc`. The document reaches `main` only through
`python scripts/qs/epic_doc.py land` (see project-rules.md → "Epic
documents").
The quality gate enforces the declaration (missing declaration fails)
and surfaces cross-target diffs as a loud warning — purpose, not path,
is the classifier, so a crossing never fails the gate.

## Harness abstraction

Everything harness-specific lives in `scripts/qs/launchers/*.py` and is
selected by `scripts/qs/harness.py::detect()`. The agent bodies share
an aligned core protocol across harnesses; the frontmatter (`tools:`
for Claude Code, `permission:` for OpenCode)
and the declared harness-specific sections differ — see
[harness.md](harness.md).

See [harness.md](harness.md) for how to add a new harness.
See [project-rules.md](project-rules.md) § "Harness sync" for the cross-harness body-parity rule.
Code intelligence is opt-in per harness: Claude agents carry a native pyright `LSP` tool — see [harness.md](harness.md) § "Code intelligence (LSP)" and [../agents/lsp-evaluation.md](../agents/lsp-evaluation.md).

## Required reading

- [project-rules.md](project-rules.md) — architecture constraints, commands, workflow routing
- [project-context.md](project-context.md) — 42-rule code style set
- [phase-protocols.md](phase-protocols.md) — what each phase does, in detail
- [adversarial-review.md](adversarial-review.md) — the plan reviewers and the code-review loop
- [harness.md](harness.md) — adding a new harness

## Quality gate

`python scripts/qs/quality_gate.py` — pytest 100% coverage + ruff + mypy
+ translations. Smart scope detection skips the full suite when only
dev-infrastructure files changed (**dev-only fast path**), or only
UI assets under `custom_components/quiet_solar/ui/` changed (**ui-only
fast path** — runs only `tests/test_dashboard_rendering.py`).

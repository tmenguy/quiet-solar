# Quiet Solar — Project Rules

## Process authority

All workflow rules, phase protocols, and code-style rules live under
`docs/workflow/`. Harness-specific config (`.claude/`,
`.opencode/`) references these docs; it never duplicates them.

## Project overview

Quiet Solar is a Home Assistant custom component that optimizes solar
energy self-consumption through a constraint-based solver.

## Commands

Activate `source venv/bin/activate` for all Python commands.
`scripts/qs/quality_gate.py` is the **single test entry point** —
it owns the cache, `pytest-xdist` parallelization,
`COVERAGE_CORE=sysmon`, and scope detection. Raw `pytest` bypasses
all four; use it only for ad-hoc single-node debugging.

```bash
# Impacted-tests inner loop (QS-276) — the implement-phase pre-commit
# gate. The implement phase ALWAYS runs it before commit/PR and never
# substitutes the full gate locally. Runs only the testmon-selected
# tests under --cov=<package>, then diff-cover --fail-under=100 on the
# CHANGED lines. Guarantees the lines YOU changed are 100% covered in
# ~seconds. QS-371: it also runs the CI-mirrored cheap checks (ruff
# lint, ruff format, mypy, translations when relevant) on change sets
# that can move them — trigger rules in the `check_impacted` docstring;
# a failure never short-circuits the rest of the run. QS-404: + the
# stale-SVG check on changed `docs/` Markdown (`[diagrams]` lines).
# QS-278: coverage ACCUMULATES across runs (--cov-append), so
# a no-op re-run (testmon selects 0 tests) or a single-file edit (small
# subset) still has every changed-vs-origin line covered — no spurious
# FAIL, and the run stays fast. The accumulated data is reset only on a
# fresh select-all baseline (missing/rebuilt .testmondata).
# QS-283: --impacted is self-healing. It reaps orphaned .coverage.*
# shards and stale .testmondata WAL/SHM sidecars on entry, and on a
# changed-line miss from an INCREMENTAL run it automatically rebuilds
# the baseline and re-checks once — recovering from a drifted baseline
# left by a killed run with NO manual file deletion ever required.
# QS-290: a change set with NO .py file at all EXITS EARLY — no pytest,
# no diff-cover, no `git fetch` — a handful of local git calls instead
# of 10-24 s of work.
# testmon fingerprints AST blocks in .py files only, so such a run could
# never select a test, and diff-cover has no Python lines to score: the
# verdict was ALREADY vacuous, the exit only stops paying for it. The
# change set is computed against the MERGE-BASE (committed + staged +
# unstaged + untracked), a superset of diff-cover's three-dot range, and
# any git failure fails CLOSED (no exit). See "non-Python change sets"
# below for what to run instead.
# QS-290: the `origin/main` fetch is TTL-cached (10 min) on FETCH_HEAD,
# so a TDD burst stops re-fetching. A stale base is OLDER, so the
# changed-line set is a superset — a TTL hit can only turn a PASS into a
# FAIL, never a FAIL into a PASS. The skip is deliberately conservative:
# it requires FETCH_HEAD to be non-empty (a FAILED fetch truncates it to
# 0 bytes while still bumping the mtime), to actually record a `main`
# fetch (a `gh pr checkout` or another-branch fetch rewrites it without
# advancing origin/main), and to carry a non-future mtime (clock skew).
# Any of those being off just means "fetch as usual". CI always bypasses
# the TTL entirely.
python scripts/qs/quality_gate.py --impacted

# Full quality gate (pytest 100% cov + ruff + mypy + translations).
# Authoritative full-suite gate — enforced in CI on every PR; the only
# local run is an EXPLICIT user request. Detecting coverage lost in
# UNCHANGED code is CI's exclusive job (--impacted cannot see it); never
# reach for the full gate locally as an inner-loop diagnostic.
python scripts/qs/quality_gate.py

# Caching for repeated FULL-gate runs — skips gates when git state
# matches a previous pass on a clean tree.
python scripts/qs/quality_gate.py --cache

# Auto-fix formatting and lint.
python scripts/qs/quality_gate.py --fix

# JSON output for scripts.
python scripts/qs/quality_gate.py --json

# Fast iteration on one or more EXPLICIT test paths (files or dirs).
# Uses sysmon, skips coverage / ruff / mypy / translations.
# QS-290: xdist is used only ABOVE a small-run threshold (50 collected
# tests). At or below it the run is single-process — xdist's per-worker
# collection re-imports the HA-heavy conftest and costs more than the
# parallelism saves (43 tests: serial 11.5 s vs xdist 16.8 s). The
# decision is announced on stderr. `QS_QG_PYTEST_WORKERS=auto` forces
# xdist back; an explicit value of that var always wins over the
# threshold, in both directions. Large targets (e.g. `tests/qs`, 680+
# tests) keep `-n auto` unchanged.
# The canonical TDD red/green/refactor command while you iterate on a
# known test target; --impacted is the pre-commit gate that finds the
# impacted tests for you.
python scripts/qs/quality_gate.py --quick tests/test_solver.py
python scripts/qs/quality_gate.py --quick tests/ha_tests
python scripts/qs/quality_gate.py --quick tests/test_solver.py tests/test_constraints.py

# Refresh the testmon baseline (no coverage, no verdict). Sanctioned
# non-gate subcommand — used by finish-task after a merge. QS-283: a
# true from-scratch rebuild — purges .testmondata (+WAL/SHM) and clears
# the accumulated coverage data first, so a reseed against an advanced
# baseline fully re-fingerprints (never a "0 changed" dead end).
python scripts/qs/quality_gate.py --seed-testmon

# QS-286: companion read-only query — report the detached --seed-testmon
# run's completion status (no pytest/coverage/testmon import). Exit codes:
# 0 = ok/safe to close, 4 = still running, 1 = rerun, 3 = no readable status.
python scripts/qs/quality_gate.py --seed-testmon-status

# QS-299: companion read-only FOLLOWER — stream the detached --seed-testmon
# run's progress inline (a `N/M tests (pct%)` line per poll) until it reaches
# a terminal state; used by finish-task after a merge. Requires --seed-token.
# Exit codes: 0 = ok/safe to close, 5 = superseded by a fresher refresh,
# 1 = rerun, 4 = still running after 45m, 3 = no readable status.
python scripts/qs/quality_gate.py --seed-testmon-follow --seed-token "$TOKEN"

# Ad-hoc single-node pytest — debugging only.
source venv/bin/activate && pytest tests/test_solver.py::test_function_name -v
```

**Local-vs-CI coverage invariant (QS-276).** Local commits run
`--impacted` (the lines you changed are 100% covered); the **full-suite
100% coverage of `custom_components/quiet_solar/`** requirement is
enforced in **CI on every PR** and is
what actually guarantees full coverage. The implement phase ALWAYS
runs `--impacted` before commit/PR and never substitutes the full gate
locally (the only local full-gate run is an explicit user request). For
change sets touching any `tests/qs`-pinned non-Python file (agent
files, commands, workflow docs, `.claude/settings.json`) — even when
Python files changed too — also run
`python scripts/qs/quality_gate.py --quick tests/qs` before commit
(testmon cannot see non-Python files). The
three iteration commands relate as: `--impacted` is the mandatory
pre-commit gate (testmon-selected tests + changed-line 100% coverage +
the CI-mirrored cheap checks (ruff lint, ruff format, mypy,
translations when relevant) + the stale-SVG check on changed `docs/`
Markdown, self-heals a drifted baseline); `--quick` is for hammering
an explicit test path you already know; `--cache` accelerates repeated
*full*-gate runs. `--impacted` is mutually exclusive with
`--quick`/`--cache`/`--no-cache`/`--full`/`--fix`.

**Non-Python change sets — `--quick` is the ONLY real check (QS-290).**
When a change set contains no `.py` file at all, `--impacted` exits
early and checks **nothing**: testmon fingerprints AST blocks in `.py`
files only, so it could never select a test, and diff-cover has no
Python lines to score. Its green is honest but empty — it was equally
empty before the early exit, which merely stopped paying 10–24 s for it.
So a `--quick` run is not a supplement there, it is **the**
verification, and it stays mandatory. Which target depends on what
changed — matching the hint the gate itself prints:

| Non-Python change | Run |
| --- | --- |
| agent files, commands, workflow docs, `.claude/settings.json` | `python scripts/qs/quality_gate.py --quick tests/qs` |
| `ui/*.j2` templates, `ui/resources/**` JS/CSS | `python scripts/qs/quality_gate.py --quick tests/test_dashboard_rendering.py` |

(A failed git probe does **not** take the early exit — it fails closed
and the full pipeline runs.)

Exception (QS-371): a change set touching a lint/type-config or
translations-source path still runs the CI-mirrored cheap checks — see
the `check_impacted` docstring.

Exception (QS-404): a changed `docs/**/*.md` still runs the stale-SVG
diagram check — a stale SVG fails `--impacted` as it fails CI's
`test_every_svg_in_docs_is_up_to_date`; fix it with
`python scripts/qs/mermaid_svg.py render <doc>`.

*Cold baselines do not take the exit.* The exit requires a **warm**
`.testmondata`, because "testmon could never select a test" is only true
while it has a baseline: against a cold or purged one testmon
select-alls, and those over-selected tests can fail. Skipping them would
turn a real failure into a PASS, so a cold baseline falls through to the
full run instead. On a warm baseline the deferred re-sync is a pure cost
shift: the next `.py` run selects more tests than usual, once. One gap
remains (#341): after a package install/upgrade/removal or a Python
micro bump, testmon resets its environment fingerprint and would
select-all, but the baseline still looks warm — so a non-`.py` run can
be optimistic there until the next `.py` change set.

**Raw-`pytest` grammar rule.** Allowed: `pytest <path>::<nodeid> [-v]`
— the positional argument MUST contain `::`. Forbidden as a habitual
command: any `pytest` invocation whose positional argument lacks
`::`, e.g., `pytest tests/`, `pytest tests/ha_tests`,
`pytest tests/test_foo.py`. Use `--quick` on the enclosing file or
directory instead.

**Carve-out — `--seed-testmon` (QS-276).** The one sanctioned
whole-suite-ish `pytest --testmon` invocation is routed through
`quality_gate.py --seed-testmon`, never run as a raw `pytest`. It keeps
`quality_gate.py` the single pytest owner: it only refreshes
`.testmondata` (no coverage, no pass/fail verdict) and is invoked
detached/best-effort by `finish-task` to rebuild the main baseline
after a merge. A bare `pytest --testmon` remains forbidden. QS-286: its
companion `--seed-testmon-status` is the sanctioned **read-only** query
subcommand (no pytest/coverage/testmon import) — it reads the
`.testmondata.seed-status` marker the detached run writes and reports
whether it is safe to close the terminal. QS-299: a second companion,
`--seed-testmon-follow --seed-token <T>`, is the sanctioned **read-only**
streaming follower (also no pytest/coverage/testmon import) — it tails the
same marker plus the `.testmondata.seed.log` and prints one progress line
per poll until a terminal verdict, so finish-task can surface completion
inline in the same session; its exit code (0 ok / 5 superseded / 4 still
running / 1 rerun / 3 unreadable) is a **completion signal, not a gate**.
The detached seed accepts `--detached` (own process group) and
`--seed-token <T>` (per-run identity); a newer seed automatically preempts
an earlier still-running one (last-wins), and a stale baseline is always
safe (new worktrees just over-select tests).

**Carve-out — CI test workflows (QS-292).**
`.github/workflows/pr-quality.yml` and
`.github/workflows/release.yml` invoke `pytest` and `coverage`
directly, by design. The raw-`pytest` grammar rule and the
"`quality_gate.py` is the single test entry point" rule govern
*interactive and agent* commands, not CI. Where the PR suite is
sharded, the job providing the required status check on `main` ends in
a single authoritative fail-under-100 coverage verdict over the whole
of `custom_components/quiet_solar/` — spelled
`pytest --cov-fail-under=100` or `coverage report --fail-under=100`.

**UI-only fast path.** When only `custom_components/quiet_solar/ui/*.j2`
templates and `custom_components/quiet_solar/ui/resources/**` assets
change (optionally mixed with dev-only paths), the gate runs only
`tests/test_dashboard_rendering.py` plus any changed test files —
skipping ruff, mypy, translations, and full coverage. Use `--full` to
force the full suite.

## Architecture constraints

- **Two-layer boundary**: `home_model/` NEVER imports `homeassistant.*`. `ha_model/` bridges both.
- **Solver step size**: `SOLVER_STEP_S = 900` in `const.py` — don't touch.
- **All config keys in `const.py`** — never hardcode strings.
- **Async rules**: no blocking calls in async code, use `hass.async_add_executor_job()`.
- **Logging**: lazy `%s`, no f-strings in log calls, no periods at end.
- **Translations**: NEVER edit `translations/en.json` — edit `strings.json`, run `bash scripts/generate-translations.sh`.

### Doc maintenance

The agent-facing documentation hierarchy lives under
[../agents/](../agents/) — short, addressable files anchored to source
via `covers:` frontmatter. The drift checker
`scripts/qs/check_doc_drift.py` validates that every `covers:` path
exists and flags docs whose source was modified without a
co-modification. The five orchestrator agents
([qs-create-plan](../../scripts/qs/agent_templates/qs-create-plan.md.j2),
[qs-decompose-epic](../../scripts/qs/agent_templates/qs-decompose-epic.md.j2),
[qs-diagnose-task](../../scripts/qs/agent_templates/qs-diagnose-task.md.j2),
[qs-implement-task](../../scripts/qs/agent_templates/qs-implement-task.md.j2),
[qs-implement-setup-task](../../scripts/qs/agent_templates/qs-implement-setup-task.md.j2)) wire the
checker into their phase protocol — the implement agents twice: on the
staged diff before the commit, and on the PR diff in their review loop. Taxonomy: **concept** (one source
file), **principle** (cross-cutting rule), **use-case** (end-to-end
scenario), **persona** (user archetype).

### Agent templates

Agent files are **rendered per worktree** from one Jinja template per
agent under `scripts/qs/agent_templates/` (`qs-<name>.md.j2`), into the
gitignored harness directories `.claude/agents/` and `.opencode/agents/`
(QS-357). The template is the single tracked source of truth — harness
sync is now a rendering concern, not a human discipline, so there is no
`check_doc_drift.py` co-modification rule any more.

**When editing an agent, edit the template, never a rendered output.**
Each template `[% extends "_base.md.j2" %]` and fills `frontmatter_claude`,
`frontmatter_opencode` and `body`; harness-specific passages inside `body`
are wrapped in `[% if harness == "claude" %] … [% else %] … [% endif %]`.
Re-render with `python scripts/qs/render_agents.py` (it also runs
automatically at worktree birth, at every handoff, and post-merge on
`main`).

**The model is a policy concern, never hand-set in a template.** Each
agent's model comes from `scripts/qs/models.py` (QS-358/QS-367: five classes,
one exact-version row per harness) and is rendered into both harness
frontmatters; its thinking effort is rendered into the Claude
frontmatter only. A new template without a policy row fails the render
loudly. See [harness.md](harness.md) → "Model
policy".

**Template hygiene:** the renderer uses custom Jinja delimiters — `[[ ]]`
for variables and `[% %]` for blocks. Never write a literal `[[` or `[%`
inside a template (a Markdown reference link such as `[[x]](…)` must be
avoided); a violation raises `TemplateSyntaxError` → `RenderError` in the
template tests.

Because testmon cannot see non-Python files, a change set touching
`scripts/qs/agent_templates/**` (or any `tests/qs`-pinned non-Python file)
must run `python scripts/qs/quality_gate.py --quick tests/qs` as a
pre-commit supplement to `--impacted`.

## Workflow routing

Each phase runs as an interactive `claude --agent qs-<phase>` session
(preferred — open a fresh terminal) or as a `/<phase>` slash command
(fallback — degraded one-shot UX; the GUI can instead run the phase
agent directly, see [harness.md](harness.md)). Do NOT ask
which phase to use — infer from context.

| You say                                                      | Preferred launcher                       | Fallback           |
| ------------------------------------------------------------ | ---------------------------------------- | ------------------ |
| "Setup task 3.2" / describe feature / "work on issue #42"    | `claude --agent qs-setup-task` on main   | `/setup-task`      |
| "Create plan" (inside worktree)                              | `claude --agent qs-create-plan`          | `/create-plan`     |
| "Diagnose task" (bug × product lane)                         | `claude --agent qs-diagnose-task`        | `/diagnose-task`   |
| "Decompose epic" (epic × factory lane, in the epic worktree) | `claude --agent qs-decompose-epic`       | `/decompose-epic`  |
| "Implement task" (inside worktree)                           | `claude --agent qs-implement-task`       | `/implement-task`  |
| "Review PR #5" / "review again" (inside worktree)            | the implement agent of the task — its Resume path enters the review loop on the open PR | `/implement-task` or `/implement-setup-task` |
| "Merge PR #5" or "finish task"                               | `claude --agent qs-finish-task`          | `/finish-task`     |
| "Create a release"                                           | `claude --agent qs-release` on main      | `/release`         |
| "What next?" / "what can I start"                            | `/what-next` (runs inline)               | `python scripts/qs/what_next.py --text` |
| Bug fix / small fix                                          | `claude --agent qs-setup-task` on main   | `/setup-task`      |

**There is no review phase (QS-455).** The implement agent runs the
adversarial review loop on its own PR, in the same session: reviewer
sub-agents, a finding verifier that grades each finding, the fixes,
another round — every rule computed by `scripts/qs/review_ledger.py`
(`next-round` says what to do). Reopening the implement agent on a
branch that already has a PR resumes that loop. See
[adversarial-review.md](adversarial-review.md) "The code-review loop".

The **bug × product** lane (QS-335) runs a diagnose-first flow:
`create-plan` → `diagnose-task` for that lane only, and the review loop
runs a bug roster. `qs-setup-task` resolves the next phase from the
lane; see [lanes/bug-product.md](lanes/bug-product.md).

The **epic × factory** lane (QS-340) runs `setup → decompose → finish`:
`qs-setup-task` cuts a short-lived docs-only worktree and routes to
`decompose-epic`, which lands the epic document and files the children;
`finish-task` discards the worktree. No PR, no implement phase; see
[lanes/epic-factory.md](lanes/epic-factory.md) and "Epic documents"
below.

See [overview.md](overview.md) section "Orchestrators are interactive
sessions; sub-agents are parallel fan-out" for the rationale.

Each command delegates to a static agent under `.claude/agents/` (or
`.opencode/agents/`) — except `/release`, which runs the `qs-release`
protocol inline (QS-434). `/what-next` also runs inline: it is a
read-only list, with no agent (QS-470). Agents discover task context at runtime from
`git branch --show-current` — there is no per-task agent rendering.

### Lanes & axes (QS-332)

Every task is born in exactly one of **6 lanes** — {bug, feature, epic}
× {product, factory} — declared at setup as GitHub labels: exactly one
`target:*` (`product`/`factory`), plus `scale:task` with exactly one
`kind:*` (`bug`/`feature`) for tasks, or `scale:epic` with **no kind**
for epics. `scale:task` is the implicit CLI default but is always
applied explicitly as a label. The lane protocol files live in
`docs/workflow/lanes/<lane>.md`; `python scripts/qs/context.py` exposes
`labels`, `kind`, `target`, `scale`, `lane`, `parent_epic`,
`parent_epic_doc` (the parent's `docs/epics/QS-<N>.md` when it exists
in the worktree — QS-340), and the native issue links (QS-467, below):
`parent`, `parent_story`, `open_blockers`, `links_state`. The domain
module is `scripts/qs/targets.py` (path classification, declaration
truth table, parent-epic parsing) — one machine-readable definition,
consumed by `fetch_issue.py`, `setup_task.py`, and the quality gate.

The **lane check** runs in `--impacted`, the full gate, and the CI
`--lane-check` job: a **missing declaration fails**; a **cross-target
diff warns loudly but never fails** — purpose, not path, is the
classifier (a product-declared fix that must also enhance a test tool
stays a product task). The warning lists the crossing files and always
prints the split recommendation; splitting is at human discretion.
`create_pr.py` auto-appends `Refs #<epic>` toward a declared parent
epic, machine-injects a `## Lane note` when the diff crosses the
declared target, and refuses a `scale:epic` issue outright (QS-340).

### Issue links (QS-467)

The relations between issues live in GitHub's own links, never in a
convention of the issue's text:

- **sub-issue** = filiation: which task an issue was born from. Every
  issue the pipeline files from a task — a follow-up, a discovery, a bug
  found, the Iceberg check's superseding issue — is a sub-issue of that
  task.
- **blocked by** = order: an issue is blocked by another only when it
  cannot start before that one is closed. The slices of a split are the
  one case where the block is an order chosen on purpose; a free
  discovery stays unblocked, startable at once.
- When a task is split, the original issue is the first slice **and**
  the parent; the other slices are its sub-issues, chained by "blocked
  by". The slices of a chain run one after another, never in parallel.
- A parent closes when its own PR merges, its children still open: a
  closed parent with open children is normal.
- An issue is **blocked** when at least one of its blockers is open —
  read the blockers and their states; never decide from the issue's
  dependency summary field or from the `is:blocked` search, which lag
  after a write.
- `python scripts/qs/issue_links.py` is the only reader and writer of
  these links (`show`, `add`, `sync`, and `remove` for the cleanup of a
  split); `create_issue.py --parent --blocked-by` calls it right after
  creating the issue.
  `python scripts/qs/context.py` reports `parent`, `parent_story`,
  `open_blockers` and `links_state`.
- Every link the pipeline writes is also copied into the issue's body,
  in a `qs-links` block between `<!-- qs-links:start -->` and
  `<!-- qs-links:end -->` that the pipeline keeps up to date; nothing
  outside the two markers is touched — with one exception, the first
  line a split puts on top of the task's body (below). A planning session brings a copy
  out of line (a link changed by hand) back with `issue_links.py sync`.
  When GitHub's links cannot be read, the copy is followed, an issue
  without one being taken as having no link; a broken copy makes the
  links unknown.
- A planning session (`create-plan`, `diagnose-task`) stops before
  scoping and asks when its task has an open blocker, and when its links
  are unknown.
- The body of a follow-up issue a story planner or an implement agent
  files opens with "Follow-up of QS-<N>", then `## Why this exists`,
  `## Scope`, `## Done when`: understood on its own, months later.
- **Implement follow-ups** (QS-471): the implement agents offer their
  follow-ups at the end of the review loop, in one question, and file
  them only on the user's yes — the late should-fix findings, the
  findings left unfixed when the user stopped the loop, and the
  discoveries of the session. Each is a sub-issue of the task; a finding
  is blocked by the task, a discovery only when it builds on the
  unmerged change. `review_ledger.py followups` lists them and
  `review_ledger.py followup` records each outcome in the review ledger.
  In a bug lane, work wider than the fix is a discovery titled
  `Iceberg: …` (QS-472): it is never grouped with another item, and it
  is filed `kind:feature`, with the bug's own target.
- **A discovery** — work found during implementation, outside the
  story's scope, not done now — is one fixed numbered line under
  `## Follow-ups` → `### Found during implementation` in the story
  (`- D-<n> — <title> — <what was found, where>. <Blocked by #<N> |
  Free>.`), committed with the code that revealed it; its number is
  never reused, and one absorbed later into the story's scope is struck,
  never deleted.
- **Split** (QS-472): a task that holds several releases is split into
  slices, each one a release of its own.
  `python scripts/qs/split_task.py` does the GitHub side from the
  story's `Split` section (`--check` parses it, `--handover` previews
  the hand-over; its docstring holds the mechanics).
  - *Criterion*: slice 1 is the smallest perimeter that is
    self-sufficient — functional, or technical — within the task's own
    target; the remainder is peeled the same way. A split is proposed
    only with at least two such perimeters and a signal (too large to
    review as one PR, a part with a risk of its own, later parts planned
    better once the first has landed); a whole that only works together
    is never split. The planner proposes, the user decides.
  - *Bugs*: a bug never splits. Its wider work leaves as one Iceberg
    issue — `kind:feature`, the bug's own target, `scale:task`, a
    sub-issue of the bug — which its own planner may split.
  - *Planning*: `create-plan` checks the size once the plan's shape is
    known and each time the scope grows; `qs-plan-slice-auditor` reviews
    it in every round. On the user's yes the story is narrowed to
    slice 1 and gains its `Split` section; the issues are filed at
    FINALIZE, after the reviews have read the briefs.
  - *A slice's issue* opens with `Slice <k> of QS-<N>`, then
    `## Why this exists`, `## Scope`, `## Done when`, and carries its own
    labels. `k` is an id, not a position: the "blocked by" links give
    the order. A filed brief is frozen, and a brief is not a plan: the
    slice is planned for real only when it starts.
  - *The task's issue* is retitled to slice 1's title, and its body
    gains one first line —
    `> Narrowed to slice 1 — the later slices are its sub-issues (story QS-<N>, section Split).`
    — above the original text, which is kept.
  - *Hand-over*: the open issues the task blocks that are not its
    sub-issues also wait for the chain's last slice; of the task's own
    blocked follow-ups, only the ones the user picks, written in the
    section as `Follow-ups handed over:`. Links are only added.
  - *Implementing*: an implement agent may split only before the PR
    opens, at a green point of the TDD cycle (a local commit of
    everything first); code that ships alone stays in slice 1, the rest
    is removed and named in its brief. Once the PR is open there is no
    split: what is left becomes follow-ups.
  - *No undo*: a split may be dropped freely until the script has run
    for it, and after a run only when the script reports
    `started: false`. Otherwise finish the chain (a re-run is safe) or
    clean up by hand, in this order:
    1. for each issue the split made wait on a slice — the `handed_over`
       list of the runs, and a filed slice that a new slice blocks after
       a second split — run
       `python scripts/qs/issue_links.py remove --issue <Y> --blocked-by <slice>`;
    2. close each filed slice as "not planned";
    3. restore N's title — the original one is in the `Split` section;
    4. delete the marker line from N's body;
    5. remove the `Split` section from the story and restore its scope;
       in an implement session, also restore the paths changed since the
       green-point commit.
- **What to start next** (QS-470): `python scripts/qs/what_next.py` is
  the one reader of the whole graph. `/what-next` prints its table — the
  issues a closed blocker freed, most recently freed first, then the 5
  most recent issues that never had a blocker — and starts nothing.
  `setup-task --auto` sets up its pick, the most recently unblocked
  issue that is not in progress, has no abandoned blocker and declares
  its lane. After a merge, `finish-task` shows what that merge unblocked
  (`what_next.py --unblocked-by N`) and the command to start one.
- **Setup stops on a blocker** (QS-470): `setup_task.py` repairs the
  issue's `qs-links` copy, then — before any branch or worktree — stops
  (exit 3) on an open blocker, or on one closed as "not planned" (only
  "not planned" counts as abandoned: "duplicate" and "completed" count
  as done). The agent prints the blockers and the exact command for each
  way forward and asks nothing; `--despite-blockers` sets the issue up
  anyway. When the links cannot be read, setup goes on with a warning.

When this landed: the story planners and, since #471, the implement
agents file their issues this way; since #472 a split is made by
`split_task.py`. `/what-next`, `setup-task --auto` and the setup stop
came with #470.

### Epic documents

An epic's rationale document `docs/epics/QS-<N>.md` reaches `main` by
**direct commit, landing only the epic's own `docs/epics/QS-<N>.md` with
the SVGs its `@out` hints declare** (`docs/epics/img/QS-<N>-*.svg`,
re-rendered in memory by `land` with `main`'s renderer — QS-404),
through `python scripts/qs/epic_doc.py land` only — **never through
`create_pr.py`**, whose `Fixes #<N>` would close the epic (it refuses
an epic issue for that reason). `land` refuses any other changed path,
an undeclared SVG included (`out-of-scope`), a broken diagram
(`diagram-error`), a stale `docs/agents/` document (`check_doc_drift.py`),
and a doc `main` changed since the worktree's base — only the doc can
conflict, a declared SVG is simply re-rendered; it builds the
commit on `origin/main` through a temporary index and leaves the working
tree untouched until the push is verified. If a `docs/epics/` path ever
becomes `tests/qs`-pinned, `--quick tests/qs` joins the gate.
Amendments to an existing epic document follow the same rule, or ride a
child's own PR when that child changes the design. The epic issue body
is written through `epic_doc.py sync-issue`: additive by default
(rationale link, `- [ ] #N` child lines), or rewritten to match a
redesigned document with `--rewrite-from -` (the new body on stdin; the
link and child lines are still enforced, ticked children stay ticked).
**Precondition**: `main`'s branch protection has
`enforce_admins: false`, so the maintainer's direct push is accepted;
a rejected push surfaces as `status: push-rejected`, and the documented
last resort is a hand-opened PR carrying `Refs #<N>`.

**Commit authorization**: agents are authorized to commit and push as
part of their defined workflow steps (e.g., the implement-task agent
auto-commits and opens a PR after the quality gate passes). Outside of
agent-driven phases, always ask the user before committing.

## Code rules reference

Before implementing code, read [project-context.md](project-context.md)
for the full 42-rule set covering naming, async, logging, error
handling, and testing patterns.

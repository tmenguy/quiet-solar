# The quality gate in detail

Read this when a gate run fails in a way its output does not explain, or
before changing the gate or CI. The rules every phase follows are in
[project-rules.md](project-rules.md) "The quality gate";
`python scripts/qs/quality_gate.py --help` and the module docstring are
the reference.

## Modes

| Command | What it runs | Who runs it |
|---|---|---|
| `--quick <paths>` | the named test files or directories; no coverage, lint or types; parallel only above 50 tests | the agent, in the TDD loop |
| `--impacted` | the tests the change set can affect, 100% coverage of the changed lines, and the side checks below | the agent, before every commit |
| no argument | everything CI checks, on the whole tree, in one process | the user, or an agent on the user's request |
| `--ci <job>` | one CI job: `lint`, `typecheck`, `shard --shard N`, `aggregate`, `doc-drift` | `.github/workflows/pr-quality.yml` |
| `--lane-check` | the task issue's lane labels against the change set | CI |
| `--seed-testmon` | rebuilds `.testmondata` beside the current one and swaps it in on success; no coverage, no verdict | `finish_task.py`, after a merge that brought other changes |
| `--adopt-testmon <path>` | copies a healthy baseline over the checkout's | `finish_task.py`, after a merge that brought nothing else |

The no-argument run and `--ci` are a plain path: fixed commands in a
fixed order, no change-set detection, no cache, no testmon. A shortcut
that goes wrong locally therefore cannot turn CI green.

## `--impacted`

One run does all of this, and no check stops the others, so one run
shows every problem:

1. **Lane check** — the issue must carry one `kind:*` and one `target:*`
   label (else exit 1); files outside the declared target are listed as
   a warning.
2. **Cheap checks**, chosen by the change set: ruff (lint and format)
   and mypy, always together, when a Python file or a notebook of the
   product or of the factory (`LINT_TARGETS`: `scripts/`, `tests/qs/`,
   `tests/test_quality_gate.py`) changed, a Python file at the repo root
   did (it can shadow a script module), or a tool config did; the
   translations check when `strings.json` or a generator input changed.
   Ruff's first-party names are pinned in `pyproject.toml` (`src = []`),
   so a new directory cannot re-sort imports.
3. **Doc drift** — `check_doc_drift.py` on the change set (see
   [project-rules.md](project-rules.md) "Doc maintenance").
4. **Tests testmon cannot select** — testmon only fingerprints `.py`
   files, so these run outright: `tests/qs` when a non-Python factory file
   or a `docs/agents/` doc changed, `tests/qs/test_task_names.py` and
   `tests/qs/test_base_branch_guard.py` (their prefix and base guards
   read every script as text) when only Python scripts under
   `scripts/qs/` changed, `tests/qs/test_project_traces.py` (the
   ratchet below) when only Python files under `scripts/qs/` or
   `tests/qs/` changed, `tests/test_quality_gate.py` when the
   gate's own sources changed, `tests/test_dashboard_rendering.py` when a
   UI asset changed.
5. **Impacted tests** — testmon selects the tests whose code changed, runs
   them under coverage, and `diff-cover` requires 100% of the lines
   changed against `origin/<base>`, the gate's base (below).

**The gate's base** (QS-540) is resolved once per run: `$GITHUB_BASE_REF`
when it is set and not empty (CI, on a PR: the PR's base); else, on a
task branch, the `base:<branch>` label of its issue (read once per
process, shared with the lane check); else the project's setting
`base_branch` ([project-settings.md](project-settings.md)) — on a branch
that is no task's, for an issue with no `base:` label, or, with a
warning line, when the issue's labels cannot be read or hold two or an
invalid `base:` label; else, with a warning line, when the setting
cannot be read, `main`. The change set and the diff-coverage base walk
`origin/<base>`, then `<base>`, then the upstream merge-base;
`--impacted` fetches `origin <base>`, and names the base it uses
(`diff base: origin/<base>`).

Behaviour worth knowing:

- Coverage accumulates across runs, so a re-run that selects no test
  still sees the changed lines covered. It is reset when the testmon
  baseline is rebuilt.
- **Self-healing.** When an incremental run reports an uncovered changed
  line, the gate rebuilds the baseline and re-runs once with every test.
  A miss that survives is real. Never delete `.testmondata` or coverage
  files by hand.
- The `origin/<base>` fetch is skipped for 10 minutes after a successful
  one (a `FETCH_HEAD` record of that branch from `origin`). An older base only adds changed lines, so it can turn a pass into a
  fail, never the reverse.
- With no reachable diff base, the changed-line check warns and is
  skipped.
- Run one `--impacted` at a time per worktree: runs share one
  `coverage.xml`.

Exit codes: 0 pass; 1 a test failed, a changed line is uncovered, or a
side check failed; 3 testmon or diff-cover is not installed
(`pip install -r requirements_test.txt`).

## CI

`.github/workflows/pr-quality.yml` runs on every PR, whatever its base
(QS-540: a task may be based on another branch than `main`, and its PR is
merged on a green run); every step is a `quality_gate.py --ci` job:

- `lint` (ruff lint and format) and `typecheck` (mypy), on the product
  and on every factory Python file — the commands `--impacted` runs;
- four test shards, then `aggregate`: translations freshness, the shards'
  test counts, and combined coverage at 100%. Its job name,
  `Tests (100% Coverage)`, is the required status check on `main`:
  renaming it blocks every PR;
- `Lane Check`: the lane check, then `doc-drift`;
- HACS validation.

Only CI checks whole-repo coverage, so only CI catches coverage lost in
code the PR did not change.

## The ratchet on the project's traces

The pipeline is being separated from the project it was built in.
`scripts/qs/project_traces.py` counts, file by file, the project's
traces in the pipeline's files: the terms of the setting
`project_terms` and the prefix of the task names
([project-settings.md](project-settings.md)), a past-task reference
`<prefix>-<digits>` set apart (counted, not a trace). The pipeline's
files are six parts, found on disk, untracked files included:
`scripts/qs/**/*.py`, `scripts/qs/agent_templates/*.j2`,
`scripts/worktree-setup.sh`, `tests/qs/**/*.py`,
`docs/workflow/**/*.md` (but `project-rules.md` and
`project-context.md`) and `.claude/commands/*.md`; below a part's
directory, a name that starts with `.` is skipped.

The baseline `.qs/traces-baseline.json` maps each traced file to its
count. A file's count may go down, never up, and no other file may hold
a trace:

- **The check** — `python scripts/qs/project_traces.py` (`--json` for
  one object) — exits 1 on a rise or a new traced file, printing every
  traced line of each such file, and when there is no baseline file,
  even with nothing traced (its output then says to run `--lower` to
  create it); 0 otherwise. A count below its baseline passes with a
  note asking for `--lower`. Exit 2 is a stop, `{"error", "detail"}`:
  settings, a baseline or a `--root` that cannot be used, a pipeline
  file or directory that cannot be read, a baseline that cannot be
  written. It reads the
  settings and the baseline from the tree it checks (`--root`, by
  default its own repository). It runs as the test
  `tests/qs/test_project_traces.py::test_the_pipeline_is_within_its_baseline`:
  in CI's shards, inside the required status, and in `--impacted` by
  `tests/qs` or by the trigger of step 4.
- **Lowering** — `python scripts/qs/project_traces.py --lower` rewrites
  the baseline with today's counts (files at 0 drop out). It refuses,
  writing nothing and naming the cause, when a count would rise or a new
  file has a trace:
  **a raise is a hand edit** of the baseline, which the PR shows and
  names with its reason. Renaming or moving a traced file is one: move
  its entry by hand.
- **Starting or resetting a baseline** — with no baseline file the check
  fails, every traced file listed; `--lower` then writes the file from
  today's counts (creating `.qs/`). To reset one (after a change to
  `project_terms`, say), delete it and run `--lower`.

## The testmon baseline

`.testmondata` (gitignored) records which tests cover which code.
`scripts/worktree-setup.sh` copies the main checkout's baseline into each
new worktree. After a merge, `finish_task.py` refreshes the main
checkout's baseline: it copies the worktree's baseline when the merge
left main's tree identical to the branch's, and otherwise starts a
detached `--seed-testmon`. A seed builds the new baseline in a side file
and replaces the old one only on success, so the checkout always has a
baseline. A stale or copied baseline is safe: testmon keys on content,
so it selects more tests, never fewer.

When `--impacted` finds uncovered changed lines on a warm baseline, it
rebuilds the baseline and runs the whole suite once before giving its
verdict. Each such run is recorded as one JSON line in
`qs-gate-journal.jsonl` under the common git directory (date, branch,
duration, verdict of the second pass).

## Raw `pytest`

Allowed only as `pytest <file>::<test> [-v]`, to debug one test. Anything
wider — a file, a directory, `pytest --testmon` — goes through the gate,
which owns parallelism (`pytest-xdist`), the fast coverage tracer
(`COVERAGE_CORE=sysmon`) and the baseline.

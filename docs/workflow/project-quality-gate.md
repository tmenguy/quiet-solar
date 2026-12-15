# Quiet Solar's quality gate

Quiet Solar's gate, `scripts/quality_gate.py`, behind the harness's
contract ([quality-gate.md](quality-gate.md), "The contract"): the
setting `verify` of `.qs/settings.json` names its runs — `quick` is
`--quick`, `commit` is `--impacted` (after the harness's lane check and
doc drift), `full` the no-argument run, `after_merge` `--after-merge` —
and its own CI workflow, `.github/workflows/pr-quality.yml`, calls its
`--ci` jobs. This is a page of the project's: the ratchet skips it
([quality-gate.md](quality-gate.md), "The ratchet on the project's
traces"). The rules are in [project-rules.md](project-rules.md) "The
quality gate"; the gate's `--help` and its module docstring are the
reference.

## Modes

| Command | What it runs | Who runs it |
|---|---|---|
| `--quick <paths>` | the named test files, directories or node ids; no coverage, lint or types; parallel only above 50 tests; a `tests/qs` path runs in the harness's own invocation | `verify.py --quick` |
| `--impacted` | the tests the change set can affect, 100% coverage of the changed lines, and the side checks below | `verify.py --commit`, after the lane check and doc drift |
| no argument | everything CI checks, on the whole tree, in one process, the harness tests last (`verify.py --harness-tests`) | `verify.py --full` |
| `--ci <job>` | one job of `pr-quality.yml`: `lint`, `typecheck`, `shard --shard N`, `aggregate` | `.github/workflows/pr-quality.yml` |
| `--after-merge <worktree>` | in the main checkout after a merge: `--adopt-testmon` on the worktree's baseline when main's tree is the worktree's, else a detached `--seed-testmon`; one line | `verify.py --after-merge` |
| `--seed-testmon` | rebuilds `.testmondata` beside the current one, the product's tests then the harness's, and swaps it in on success; no coverage, no verdict | `--after-merge`, after a merge that brought other changes |
| `--adopt-testmon <path>` | copies a healthy baseline over the checkout's | `--after-merge`, after a merge that brought nothing else |

The no-argument run and `--ci` are a plain path: fixed commands in a
fixed order, no change-set detection, no cache, no testmon. A shortcut
that goes wrong locally therefore cannot turn CI green.

## `--impacted`

One run does all of this, in this order. When a cheap check (step 1)
fails, the run stops there, before any test, and its last line is
`[impacted] FAIL (checks failed: <names>; tests not run)`, exit 1. From
step 2 on, no check stops the others, so the run shows every test
problem. The extra tests of step 2 are not part of that stop: they are
pytest runs, and `tests/test_quality_gate.py` alone takes minutes.

1. **Cheap checks**, chosen by the change set: ruff (lint and format)
   and mypy, always together, when a Python file or a notebook of the
   product or of the factory (`LINT_TARGETS`: `scripts/`, `tests/qs/`,
   `tests/test_quality_gate.py`) changed, a Python file at the repo root
   did (it can shadow a script module), or a tool config did; the
   translations check when `strings.json` or a generator input changed.
   Ruff's first-party names are pinned in `pyproject.toml` (`src = []`),
   so a new directory cannot re-sort imports.
2. **Tests testmon cannot select** — testmon only fingerprints `.py`
   files, so these run outright:
   `tests/qs/test_project_traces_project.py` (the ratchet) when a
   Python file under `scripts/qs/` or `tests/qs/` changed and the harness
   run (step 4) does not take all of `tests/qs`, in a harness invocation;
   `tests/test_quality_gate.py` when the gate's own sources (the gate and
   the harness modules it imports) changed;
   `tests/test_dashboard_rendering.py` when a UI asset changed.
3. **Impacted tests** — testmon selects the product's tests whose code
   changed (`tests/qs` ignored), runs them under coverage, and
   `diff-cover` requires 100% of the lines changed against
   `origin/<base>`, the gate's base ([quality-gate.md](quality-gate.md),
   "The gate's base and the change set").
4. **The harness tests** — after the product tests, whatever they gave
   (an early exit, a failure, a self-heal, no diff base): their own run,
   described in "The harness tests' runs" below. A failure is reported as
   `harness_tests`. Before it, the gate prints what the main checkout's
   last seed said about them.

`--impacted` fetches `origin <base>` first (the fetch and its TTL are the
gate's), and names the base it uses (`diff base: origin/<base>`).

Behaviour worth knowing:

- A failed pytest run — the extra tests, the impacted tests, the harness
  tests, and `--quick` — lists every failing test: each `FAILED` and
  `ERROR` line of pytest's short test summary, whole, under its step's
  tag (`[impacted]`, `[extra-tests]`, `[harness]`) and, when the run has a
  harness side, its side (`[product]`, `[harness]`). The list comes after
  the end of pytest's output and its stderr, which the gate cuts (its
  last 500 characters; their first 5 lines under `--quick`): a run that
  writes no summary, such as a conftest that cannot be imported, says
  why there. Rerun the ones you work on with `--quick <their node ids>`.
  `--seed-testmon` lists the failing harness tests too.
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
side check failed (the harness tests included; a cheap check before any
test); 3 testmon or diff-cover is
not installed (`pip install -r requirements_test.txt`).

## The harness tests' runs

The harness tests' invocation, their markers and their guards are the
harness's ([quality-gate.md](quality-gate.md), "The harness tests"). This
gate runs them:

- **Through `--quick`** — `--quick tests/qs`, a module or a node id
  under it runs in the harness invocation. Raw `pytest` takes one node id
  only, to debug that test, and under `tests/qs` it needs
  `--confcutdir=tests/qs`, or the product conftest loads and
  `test_project_check_guard.py::test_the_product_conftest_is_not_loaded`
  fails. `--ignore` does not apply to a path named on the command line.
  Every failing harness run of the gate prints the hint: rerun the
  failing ones with `--quick <their node ids>`, debug one with
  `pytest <node id> --confcutdir=tests/qs`.
- **In the full run** — the check `harness`: `verify.py --harness-tests`,
  the harness's own run, on the harness's interpreter (`.qs/venv`), with
  the environment variables the gate received — not the suite's `TZ` and
  `COVERAGE_CORE` (QS-582 D5). A failure is listed as `harness` among the
  failed checks. CI runs the same command in the harness's workflow.
- **In `--impacted`** — a separate testmon pass, in the testmon
  environment `harness` of the same `.testmondata` (the product keeps
  `default`), with no coverage. It runs when a factory file, a
  `docs/agents/` doc or `tests/__init__.py` (which every harness run
  imports) changed, or when the change set is unknown. Beyond
  what testmon follows in-process, the change set selects:
  - all of `tests/qs` — one run with `--testmon-noselect`, every test, the
    data refreshed — for a non-Python factory file (a template, a doc,
    `.claude/`, `.github/`, `scripts/worktree-setup.sh`), a `docs/agents/`
    doc, an unknown change set, or a selection that holds at least half of
    the `test_*.py` modules under `tests/qs`;
  - for a changed `scripts/qs` module: the prefix and base guards
    (`test_task_names_project.py`, `test_task_names.py`, `test_base_branch_guard.py`, which read every
    script as text), and the modules of the subprocess closure: the
    module reaches every script that imports it (its package's
    `__init__.py` reaches those that import a module of the package) or
    runs it (a string
    constant, not a docstring or a comment, that names `<script>.py` at a
    word boundary), directly or not, and a `tests/qs` module is selected
    when one of its string constants names one of those scripts — by its
    path under `scripts/qs`, by its basename when it is unique there, or
    by its basename and its directory's name — or imports it by name in
    code a child process runs (`import <module>`, `from <module> import`,
    `from <package> import <name>`). A helper (`_*.py`,
    `conftest.py`) that names one passes the selection to the modules
    that import it, or that its directory holds. A script started by
    `python -m` or by a name built at run time is not seen;
  - for a changed `tests/qs` module: `test_project_check_guard.py` and
    `test_literal_guard.py`, which read the modules as text.

  The selected modules run after the testmon pass, in a plain harness
  run (a module selected by both runs twice). A `.testmondata` with no
  `harness` rows — a baseline older than this run, a purge, a self-heal
  — makes the next harness pass run all of `tests/qs` once (about 3
  minutes in parallel).

`--impacted` selects `tests/qs/test_default_prefix_proof_project.py`
(the proof) when one of the five Python scripts it alters changes (the
subprocess closure), not when a part's test module does: CI's `Harness tests` job
runs it on every PR. The seed runs the harness tests too ("The testmon
baseline" below).

## CI

`.github/workflows/pr-quality.yml` runs on every PR, whatever its base
(QS-540: a task may be based on another branch than `main`); every step
is a job of the gate, `scripts/quality_gate.py --ci <job>`, and no step
names a harness script (QS-582):

- `lint` (ruff lint and format) and `typecheck` (mypy), on the product
  and on every factory Python file — the commands `--impacted` runs;
- four test shards of the product's tests (`tests/qs` ignored), then
  `aggregate`: translations freshness, the shards' test counts against
  the product's collected total, and combined coverage at 100%. Its job
  name, `Tests (100% Coverage)`, is the required status check on `main`,
  the only one: renaming it blocks every PR. It needs the shards only,
  runs whenever the run is not cancelled, and fails when a shard failed;
- HACS validation.

The harness's checks — `Lane Check` and `Harness tests` — run in the
harness's workflow, `harness.yml` ([quality-gate.md](quality-gate.md),
"CI"); they are not required by branch protection and block through the
finish (QS-582 D3).

Only CI checks whole-repo coverage, so only CI catches coverage lost in
code the PR did not change. The release workflow runs
`verify.py --full`.

## The testmon baseline

`.testmondata` (gitignored) records which tests cover which code.
This installation's worktree step (`scripts/worktree-step.sh`, run by
`scripts/worktree-setup.sh`) copies the main checkout's baseline into
each new worktree. After a merge, `finish_task.py` runs
`verify.py --after-merge <worktree>` in the main checkout, and the
gate's `--after-merge` refreshes its baseline: it copies the worktree's
baseline when the merge left main's tree identical to the branch's, and
otherwise starts a detached `--seed-testmon`, its output in
`.testmondata.seed.log`. The finish reports the step's line. A seed builds the new baseline in a side file
and replaces the old one only on success, so the checkout always has a
baseline. A stale or copied baseline is safe: testmon keys on content,
so it selects more tests, never fewer.

The file holds two testmon environments: `default`, the product's
tests, and `harness`, the harness's (`tests/qs`). A baseline needs
`default` rows only: the seed and `--adopt-testmon` accept a file without
`harness` rows, and the next harness pass then runs all of `tests/qs`.
A file without `default` rows is no baseline: the product pass selects
everything and resets the coverage. A seed runs the product's tests into
the side file, then copies it and runs the harness's into the copy; the
two pytest runs happen outside the seed lock, under the marker's token.
It installs the copy when the harness run gave usable data, else the
product file. Its exit codes: 0 replaced; 1 left as it was (a crash or a
collection error of the product run, an unusable file, another seed took
over); 3 testmon is not installed; 4 replaced, but the harness run was
red — failing tests (exit 1), a crash (exit 2 or more, or a kill by a
signal: a negative code) or unusable data — which is not a failure of
the seed: the product's baseline is in. Its
marker (`.testmondata.seed-status`) records `returncode`,
`harness_returncode` and, for unusable data, `harness_problem`, and
`finished` once the harness run and the swap are done.

`--impacted`, in any worktree, reads the main checkout's marker before
its harness run, and its exit code never depends on it: a marker that is
missing or unreadable, a `running` one whose pid is dead, `incomplete`,
`skipped`, and `ok` with no or a zero `harness_returncode` print
nothing; a `running` one whose pid is alive prints that the seed still
runs; an `ok` one with a non-zero `harness_returncode` (a kill by a signal included), or a
`harness_problem`, prints `[harness] FAIL (…)`, with the date the seed
finished (or "at an unknown time") and the command that clears it: a
seed on the main checkout,
`python scripts/quality_gate.py --seed-testmon`. The line stays
until the next seed (`--adopt-testmon` does not rewrite the marker).

When `--impacted` finds uncovered changed lines on a warm baseline, it
rebuilds the baseline and runs the whole suite once before giving its
verdict. Each such run is recorded as one JSON line in
`qs-gate-journal.jsonl` under the common git directory (date, branch,
duration, verdict of the second pass).

## Raw `pytest`

Allowed only as `pytest <file>::<test> [-v]`, one node id, to debug one
test: it shows the whole traceback. A node id under `tests/qs` takes
`--confcutdir=tests/qs`. No exception: anything wider — a file, a
directory, `tests/qs` included, `pytest --testmon` — goes through
`verify.py --quick`, the gate's `--quick`, which names every failing test and owns parallelism
(`pytest-xdist`), the fast coverage tracer (`COVERAGE_CORE=sysmon`) and
the baseline. A bare `pytest` is kept off `tests/qs` from the repository
root only.

# Quiet Solar's quality gate

Quiet Solar's gate, `scripts/quality_gate.py`, behind the harness's
contract ([quality-gate.md](../../SPHarness/docs/quality-gate.md), "The
contract"): the setting `verify` of `.sph/settings.json` names its
runs — `quick` is `--quick`, `commit` is `--impacted` (after the harness's lane check and
doc drift), `full` the no-argument run, `after_merge` `--after-merge` —
and its own CI workflow, `.github/workflows/pr-quality.yml`, calls its
`--ci` jobs. This is a page of the project's: the ratchet skips it
([quality-gate.md](../../SPHarness/docs/quality-gate.md), "The ratchet
on the project's traces"). The rules are in [project-rules.md](project-rules.md) "The
quality gate"; the gate's `--help` and its module docstring are the
reference.

## Modes

| Command | What it runs | Who runs it |
|---|---|---|
| `--quick <paths>` | the named test files, directories or node ids; no coverage, lint or types; parallel only above 50 tests; the `SPHarness/tests` paths go to the harness's run, `verify.py --harness-tests <paths>` | `verify.py --quick` |
| `--impacted` | the tests the change set can affect, 100% coverage of the changed lines, and the side checks below | `verify.py --commit`, after the lane check and doc drift |
| no argument | everything CI checks, on the whole tree, in one process, the harness's tests last (`verify.py --harness-tests`, measured) | `verify.py --full` |
| `--ci <job>` | one job of `pr-quality.yml`: `lint`, `typecheck`, `shard --shard N`, `aggregate` | `.github/workflows/pr-quality.yml` |
| `--after-merge <worktree>` | in the main checkout after a merge: `--adopt-testmon` on the worktree's baseline when main's tree is the worktree's, else a detached `--seed-testmon`; one line | `verify.py --after-merge` |
| `--seed-testmon` | rebuilds `.testmondata` beside the current one, the product's tests, and swaps it in on success; no coverage, no verdict | `--after-merge`, after a merge that brought other changes |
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
   product or of the factory (`LINT_TARGETS`: `scripts/`, `SPHarness/`,
   `tests/test_quality_gate.py`) changed, a Python file at the repo root
   did (it can shadow a script module), or a tool config did; the
   translations check when `strings.json` or a generator input changed.
   Ruff's first-party names are pinned in `pyproject.toml` (`src = []`),
   so a new directory cannot re-sort imports.
2. **Tests testmon cannot select** — testmon only fingerprints `.py`
   files, so these run outright:
   `tests/test_quality_gate.py` when the gate's own sources (the gate and
   the harness modules it imports) or a CI workflow changed;
   `tests/test_dashboard_rendering.py` when a UI asset changed. None is
   a harness test module: those are the harness's run's (step 4).
3. **Impacted tests** — testmon selects the product's tests whose code
   changed (the harness tests ignored), runs them under coverage, and
   `diff-cover` requires 100% of the lines changed against
   `origin/<base>`, the gate's base ([quality-gate.md](../../SPHarness/docs/quality-gate.md),
   "The gate's base and the change set").
4. **The harness tests** — after the product tests, whatever they gave
   (an early exit, a failure, a self-heal, no diff base): the harness's
   change-set run, `verify.py --harness-tests --changed`, its output
   streamed ("The harness tests' runs" below). A failure is reported as
   `harness_tests`. A change to a page of `docs/agents/` runs the three
   modules that read these pages (`CODE_DOC_TESTS` of
   `SPHarness/scripts/harness_select.py`); a change to a factory doc, a
   template, `.claude/` or `.github/` runs the suite whole; one to the
   product's other docs (`docs/product/`) or to a story runs none.

`--impacted` fetches `origin <base>` first (the fetch and its TTL are the
gate's), and names the base it uses (`diff base: origin/<base>`).

Behaviour worth knowing:

- A failed pytest run — the extra tests, the impacted tests, and
  `--quick` — lists every failing test: each `FAILED` and
  `ERROR` line of pytest's short test summary, whole, under its step's
  tag (`[impacted]`, `[extra-tests]`, `[harness]`) and, when the run has a
  harness side, its side (`[product]`, `[harness]`). The list comes after
  the end of pytest's output and its stderr, which the gate cuts (its
  last 500 characters; their first 5 lines under `--quick`): a run that
  writes no summary, such as a conftest that cannot be imported, says
  why there. Rerun the ones you work on with `--quick <their node ids>`.
  The harness's change-set run prints pytest's own output.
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

Every run of the harness's tests is the harness's: `verify.py
--harness-tests`, on its interpreter, `.sph/venv`, with its selection, its
coverage and its floor
([quality-gate.md](../../SPHarness/docs/quality-gate.md), "The harness
tests"). This gate builds no pytest command for them; it
hands them over:

- **Through `--quick`** — a path of `SPHarness/tests` (the directory, a
  module or a node id under it) goes to `verify.py --harness-tests
  <paths>`, the other paths to the product's run. A directory that holds
  more goes to each side it covers: `.` gives the product's tests and the
  harness's, `tests` the product's alone, `SPHarness` the harness's alone.
  The verdict joins the sides, labelled `[product]` and `[harness]`. A
  failing harness side's first line holds the hint: rerun the failing ones
  with `--quick <their node ids>`, debug one with the form of "Raw
  `pytest`" below. `--ignore` does not apply to a path named on the command line.
- **In `--impacted`** — step 4: `verify.py --harness-tests --changed`,
  which selects the tests the change set calls for, with no testmon, and
  says what it runs and why. A failure is listed as `harness_tests`.
- **In the full run** — the check `harness`:
  `verify.py --harness-tests`, the measured run, with the
  environment variables the gate received — not the suite's `TZ` and
  `COVERAGE_CORE` (QS-582 D5). It fails when a
  test fails or when the coverage of the harness's scripts leaves its
  floor's band. A failure is listed as `harness` among the failed checks.
  CI runs the same command in the harness's workflow.

## CI

`.github/workflows/pr-quality.yml` runs on every PR, whatever its base
(QS-540: a task may be based on another branch than `main`); every step
is a job of the gate, `scripts/quality_gate.py --ci <job>`, and no step
names a harness script (QS-582):

- `lint` (ruff lint and format) and `typecheck` (mypy), on the product
  and on every factory Python file — the commands `--impacted` runs;
- four test shards of the product's tests (the harness tests ignored), then
  `aggregate`: translations freshness, the shards' test counts against
  the product's collected total, and combined coverage at 100%. Its job
  name, `Tests (100% Coverage)`, is the required status check on `main`,
  the only one: renaming it blocks every PR. It needs the shards only,
  runs whenever the run is not cancelled, and fails when a shard failed;
- HACS validation.

The harness's checks run in its own workflow:
`SPH Lane Check` and `SPH Harness tests` in `sph-harness.yml`
([quality-gate.md](../../SPHarness/docs/quality-gate.md), "CI"); they are
not required by branch protection and block through the
finish (QS-582 D3).

Only CI checks whole-repo coverage, so only CI catches coverage lost in
code the PR did not change. The release workflow runs
`verify.py --full`.

## The testmon baseline

`.testmondata` (gitignored) records which tests cover which code.
This installation's worktree step (`scripts/worktree-step.sh`, run by
`SPHarness/scripts/worktree-setup.sh`) copies the main checkout's baseline into
each new worktree. After a merge, `finish_task.py` runs
`verify.py --after-merge <worktree>` in the main checkout, and the
gate's `--after-merge` refreshes its baseline: it copies the worktree's
baseline when the merge left main's tree identical to the branch's, and
otherwise starts a detached `--seed-testmon`, its output in
`.testmondata.seed.log`. The finish reports the step's line. A seed builds the new baseline in a side file
and replaces the old one only on success, so the checkout always has a
baseline. A stale or copied baseline is safe: testmon keys on content,
so it selects more tests, never fewer.

The file holds one testmon environment, `default`, the product's tests;
the harness tests have no baseline (their change-set run selects without
testmon). A file seeded before QS-590 may also hold rows of `harness`,
the harness tests' former environment: nothing reads or purges them. A
file without `default` rows is no baseline: the product pass selects
everything and resets the coverage. A seed runs the product's tests into
the side file, outside the seed lock, under the marker's token, then
installs it. Its exit codes: 0 replaced; 1 left as it was (a crash or a
collection error of the product run, an unusable file, another seed took
over); 3 testmon is not installed. Its marker
(`.testmondata.seed-status`) records `returncode` and `finished`, once
the swap is done.

When `--impacted` finds uncovered changed lines on a warm baseline, it
rebuilds the baseline and runs the whole suite once before giving its
verdict. Each such run is recorded as one JSON line in
`qs-gate-journal.jsonl` under the common git directory (date, branch,
duration, verdict of the second pass).

## Raw `pytest`

Allowed only as `pytest <file>::<test> [-v]`, one node id, to debug one
test: it shows the whole traceback. A node id under `SPHarness/tests` runs
on the harness's environment, whose plugins its own `pytest.ini` serves:
`.sph/venv/bin/python -m pytest <node id> --confcutdir=SPHarness/tests`.
No exception: anything wider — a file, a
directory, `SPHarness/tests` included, `pytest --testmon` — goes through
`verify.py --quick`, the gate's `--quick`, which names every failing test and owns parallelism
(`pytest-xdist`), the fast coverage tracer (`COVERAGE_CORE=sysmon`) and
the baseline. A bare `pytest` is kept off the harness tests from the
repository root only.

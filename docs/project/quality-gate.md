# Quiet Solar's quality gate

Quiet Solar's gate, `scripts/quality_gate.py`, is behind the bricks of
`scripts/project/`, which the harness calls
([project-scripts.md](../../SPHarness/docs/project-scripts.md)), and its
own CI workflow, `.github/workflows/pr-quality.yml`, calls its `--ci`
jobs. It imports and starts nothing of the harness's. This is a page of
the project's: the check of the project's traces skips it
([SPHarness/docs/quality-gate.md](../../SPHarness/docs/quality-gate.md), "The
project's traces"). The rules are in [rules.md](rules.md) "The
quality gate"; the gate's `--help` and its module docstring are the
reference.

## Modes

| Command | What it runs | Who runs it |
|---|---|---|
| `--check` | ruff (lint and format), mypy and translations, no test: what the change set calls for, or all of them when it is unknown | `verify.sh check` |
| `--quick <paths>` | the named test files, directories or node ids; no coverage, lint or types; parallel only above 50 tests | `verify.sh test` |
| `--impacted` | the tests the change set can affect, 100% coverage of the changed lines | `verify.sh test-impacted` |
| `--test-all` | the whole suite, at 100% coverage | `verify.sh test-all` |
| `--ci <job>` | one job of `pr-quality.yml`: `lint`, `typecheck`, `shard --shard N`, `aggregate` | `.github/workflows/pr-quality.yml` |
| `--after-merge <worktree>` | in the main checkout after a merge: `--adopt-testmon` on the worktree's baseline when main's tree is the worktree's, else a detached `--seed-testmon`; one line | `after_merge.sh` |
| `--seed-testmon` | rebuilds `.testmondata` beside the current one, the product's tests, and swaps it in on success; no coverage, no verdict | `--after-merge`, after a merge that brought other changes |
| `--adopt-testmon <path>` | copies a healthy baseline over the checkout's | `--after-merge`, after a merge that brought nothing else |

The other two bricks: `release.sh` runs `scripts/release-step.py`, which
writes the version in the integration's manifest; `worktree.sh` links
`venv`, the untracked `config/` items and the other custom components,
and copies the caches.

**The change set** is the harness's: the gate reads `SPH_BASE` and
`SPH_CHANGED_FILES` and takes them out of its environment, so that a test
it runs does not inherit them. Started without them, it compares with
`origin/$GITHUB_BASE_REF`, else `origin/main`, and treats everything as
changed.

`--test-all`, `--ci` and `--check` without a change set are a plain path:
fixed commands in a fixed order, no cache, no testmon. A shortcut that
goes wrong locally therefore cannot turn CI green.

Every run leaves `SPHarness/tests` out (`--ignore=SPHarness/tests`), and
`--quick` refuses a path inside it: the harness runs its own tests. Ruff
and mypy leave all of `SPHarness/` out: it is a submodule, whose code its
own repository checks
([SPHarness/docs/quality-gate.md](../../SPHarness/docs/quality-gate.md), "The
harness's own checks"). They cover the product and the Python files of
the factory that are this project's, with the settings of the root's
`pyproject.toml`, which also excludes `SPHarness` by name: ruff and mypy
know nothing of submodules, and a bare `ruff check .` or `mypy .` would
enter it.

## `--check`

On a known change set:

- ruff (lint and format) and mypy, always together, when a Python file or
  a notebook of the product or of the factory (`LINT_TARGETS`: `scripts/`,
  `tests/test_quality_gate.py`) changed, a Python file at the repo root
  did (it can shadow a script module), or a tool config did. Moving the
  submodule to another commit calls for none of them;
- the translations check when `strings.json` or a generator input changed.

A failing tool's output is then cut to its last 500 characters, with the
command that shows it whole; on an unknown change set, all the checks run
and print everything. Ruff's first-party names are pinned in
`pyproject.toml` (`src = []`), so a new directory cannot re-sort imports.

## `--impacted`

One run does all of this, in this order; neither step stops the other, so
the run shows every test problem:

1. **Tests testmon cannot select** — testmon only fingerprints `.py`
   files, so these run outright:
   `tests/test_quality_gate.py` when a file it tests changed: the gate,
   `scripts/ci_reconcile_shards.py`, the bricks and the file they share,
   `scripts/brick-python.sh`, `scripts/release-step.py`, that test file, a
   file under `.github/` (the workflows, the issue forms), `.gitignore`,
   `pytest.ini`, `pyproject.toml`, `.claude/settings.json`, `AGENTS.md` or
   `CLAUDE.md`;
   `tests/test_dashboard_rendering.py` when a UI asset changed.
2. **Impacted tests** — testmon selects the product's tests whose code
   changed, runs them under coverage, and `diff-cover` requires 100% of
   the lines changed since the base.

Behaviour worth knowing:

- A failed pytest run — the extra tests, the impacted tests, and
  `--quick` — lists every failing test: each `FAILED` and
  `ERROR` line of pytest's short test summary, whole, under its step's
  tag (`[impacted]`, `[extra-tests]`). The list comes after
  the end of pytest's output and its stderr, which the gate cuts (its
  last 500 characters; their first 5 lines under `--quick`): a run that
  writes no summary, such as a conftest that cannot be imported, says
  why there. Rerun the ones you work on with `--quick <their node ids>`.
- Coverage accumulates across runs, so a re-run that selects no test
  still sees the changed lines covered. It is reset when the testmon
  baseline is rebuilt.
- **Self-healing.** When an incremental run reports an uncovered changed
  line, the gate rebuilds the baseline and re-runs once with every test.
  A miss that survives is real. Never delete `.testmondata` or coverage
  files by hand.
- With no base to compare with, the selected tests run all the same; only
  the changed-line check is skipped, with a warning.
- Run one `--impacted` at a time per worktree: runs share one
  `coverage.xml`.

Exit codes, of `--check`, `--quick`, `--impacted` and `--test-all`: 0
pass; 1 a check or a test failed, or a changed line is uncovered,
whatever the tool's own code; 2 a tool is not installed
(`pip install -r requirements_test.txt`) or the call is wrong, such as a
test file that does not exist.

## CI

`.github/workflows/pr-quality.yml` runs on every PR, whatever its base
(QS-540: a task may be based on another branch than `main`); every step
is a job of the gate, `scripts/quality_gate.py --ci <job>`, and no step
names a harness script (QS-582). Its jobs check out without the submodule,
so `SPHarness/` is empty there: the product needs nothing of it:

- `lint` (ruff lint and format) and `typecheck` (mypy), on the product
  and on this project's factory Python files — the commands `--check`
  runs;
- four test shards of the product's tests (the harness tests ignored), then
  `aggregate`: translations freshness, the shards' test counts against
  the product's collected total, and combined coverage at 100%. Its job
  name, `Tests (100% Coverage)`, is the required status check on `main`,
  the only one: renaming it blocks every PR. It needs the shards only,
  runs whenever the run is not cancelled, and fails when a shard failed;
- HACS validation.

**The split.** The shards are split with pytest-split's `least_duration`
algorithm and no durations file. With no durations, it deals the tests out
one by one, in the order of their names, so the slow ones, which sit
together in `tests/ha_tests/`, spread over the four shards. A committed
`.test_durations` would have to be refreshed by hand, for a gain of a few
seconds. Shard 1 also counts the collected tests before it runs, so it
takes a little longer than the others.

**The install.** `lint`, `typecheck` and the shards install the
requirements with `uv`, without any cache: it downloads and unpacks in
parallel, so the first run of a PR is as fast as the next ones. A cache
written by a PR is readable by that PR only, and no run fills one on
`main`. The `uv` pin is the version that the pinned `homeassistant`
requires, and moves with it.

The harness's checks run in its own workflow
([SPHarness/docs/quality-gate.md](../../SPHarness/docs/quality-gate.md), "CI").

Only CI checks whole-repo coverage, so only CI catches coverage lost in
code the PR did not change. The release workflow runs `verify.sh check`,
then `verify.sh test-all`, and nothing of the harness: its checkout has no
submodule either, so that a release does not depend on another repository.

## The testmon baseline

`.testmondata` (gitignored) records which tests cover which code.
`scripts/project/worktree.sh` copies the main checkout's baseline into
each new worktree. After a merge, the finish runs
`scripts/project/after_merge.sh` in the main checkout, and the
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
test: it shows the whole traceback. A harness test has its own form
([SPHarness/docs/quality-gate.md](../../SPHarness/docs/quality-gate.md), "Raw `pytest`").
No exception: anything wider — a file, a
directory, `pytest --testmon` — goes through
`verify.py --quick`, the gate's `--quick`, which names every failing test and owns parallelism
(`pytest-xdist`), the fast coverage tracer (`COVERAGE_CORE=sysmon`) and
the baseline. A bare `pytest` is kept off the harness tests from the
repository root only.

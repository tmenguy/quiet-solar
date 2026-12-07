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
| `--seed-testmon` | rebuilds `.testmondata`; no coverage, no verdict | finish-task, after a merge |

The no-argument run and `--ci` are a plain path: fixed commands in a
fixed order, no change-set detection, no cache, no testmon. A shortcut
that goes wrong locally therefore cannot turn CI green.

## `--impacted`

One run does all of this, and no check stops the others, so one run
shows every problem:

1. **Lane check** — the issue must carry one `kind:*` and one `target:*`
   label (else exit 1); files outside the declared target are listed as
   a warning.
2. **Cheap checks**, chosen by the change set: ruff and mypy when a
   Python file of the package or a tool config changed, ruff alone for a
   Python file under `scripts/qs/`, the translations check when
   `strings.json` or a generator input changed.
3. **Doc drift** — `check_doc_drift.py` on the change set (see
   [project-rules.md](project-rules.md) "Doc maintenance").
4. **Tests testmon cannot select** — testmon only fingerprints `.py`
   files, so these run outright: `tests/qs` when a non-Python factory file
   or a `docs/agents/` doc changed, `tests/test_quality_gate.py` when the
   gate's own sources changed, `tests/test_dashboard_rendering.py` when a
   UI asset changed.
5. **Impacted tests** — testmon selects the tests whose code changed, runs
   them under coverage, and `diff-cover` requires 100% of the lines
   changed against `origin/main`.

Behaviour worth knowing:

- Coverage accumulates across runs, so a re-run that selects no test
  still sees the changed lines covered. It is reset when the testmon
  baseline is rebuilt.
- **Self-healing.** When an incremental run reports an uncovered changed
  line, the gate rebuilds the baseline and re-runs once with every test.
  A miss that survives is real. Never delete `.testmondata` or coverage
  files by hand.
- The `origin/main` fetch is skipped for 10 minutes after a successful
  one. An older base only adds changed lines, so it can turn a pass into a
  fail, never the reverse.
- With no reachable diff base, the changed-line check warns and is
  skipped.
- Run one `--impacted` at a time per worktree: runs share one
  `coverage.xml`.

Exit codes: 0 pass; 1 a test failed, a changed line is uncovered, or a
side check failed; 3 testmon or diff-cover is not installed
(`pip install -r requirements_test.txt`).

## CI

`.github/workflows/pr-quality.yml` runs on every PR to `main`; every step
is a `quality_gate.py --ci` job:

- `lint` (ruff lint and format) and `typecheck` (mypy);
- four test shards, then `aggregate`: translations freshness, the shards'
  test counts, and combined coverage at 100%. Its job name,
  `Tests (100% Coverage)`, is the required status check on `main`:
  renaming it blocks every PR;
- `Lane Check`: the lane check, then `doc-drift`;
- HACS validation.

Only CI checks whole-repo coverage, so only CI catches coverage lost in
code the PR did not change.

## The testmon baseline

`.testmondata` (gitignored) records which tests cover which code.
`scripts/worktree-setup.sh` copies the main checkout's baseline into each
new worktree, and finish-task refreshes the main checkout's baseline after
a merge. A stale baseline is safe: it makes testmon select more tests,
never fewer. `python scripts/qs/quality_gate.py --seed-testmon` rebuilds
it from scratch.

## Raw `pytest`

Allowed only as `pytest <file>::<test> [-v]`, to debug one test. Anything
wider — a file, a directory, `pytest --testmon` — goes through the gate,
which owns parallelism (`pytest-xdist`), the fast coverage tracer
(`COVERAGE_CORE=sysmon`) and the baseline.

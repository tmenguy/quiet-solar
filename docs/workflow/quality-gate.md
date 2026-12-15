# The quality gate in detail

Read this when a gate run fails in a way its output does not explain, or
before changing the gate or CI. The rules every phase follows are in
[rules.md](rules.md) and [project-rules.md](project-rules.md) "The
quality gate"; `python scripts/qs/verify.py --help`, the project's gate's
`--help` and their module docstrings are the reference.

## The contract

The agents, the harness's scripts and CI call one entry point,
`scripts/qs/verify.py`, never the project's gate by name. It runs the
project's commands, named in the setting `verify` of the tracked
`.qs/settings.json` ([project-settings.md](project-settings.md)), read
from the tree it checks:

| `verify.py` | Runs | Who runs it |
|---|---|---|
| `--quick <paths>` | the command `quick`, the paths appended | the agent, in the TDD loop |
| `--commit` | the lane check, then doc drift, then the command `commit`; a failed check ends the run before the command | the agent, before every commit |
| `--full` | the command `full` | the user, or an agent on the user's request; the release workflow |
| `--after-merge <worktree>` | the command `after_merge`, the worktree appended; nothing when the project has none | `finish_task.py`, in the main checkout after a merge |
| `--lane-check`, `--doc-drift` | one harness check alone, on the committed change set | CI's `Lane Check` job |

Where each check lives:

| The harness's (`scripts/qs/`) | The project's (its gate, behind the contract) |
|---|---|
| the lane check (`lane_check.py`) and doc drift (`check_doc_drift.py`), run by `verify.py`; the gate's base, the base ladder and the change set (`change_set.py`); the ratchet and the guards, which are harness tests | lint, types, the suites at 100 % coverage, testmon, diff-cover, the CI shards, the testmon baseline after a merge, and, for now, the local runs of the harness tests (`tests/qs`) |

The dependency goes one way: the project's gate may import the
harness's modules (`change_set.py` gives it its change set and its diff
base, so one function answers "what does this branch change" for every
check), and the harness never imports the project's gate. The helpers
that the harness tests share with the gate live in
`scripts/qs/gate_helpers.py`.

The rest of this page is this installation's gate, `scripts/quality_gate.py`.

## Modes

| Command | What it runs | Who runs it |
|---|---|---|
| `--quick <paths>` | the named test files, directories or node ids; no coverage, lint or types; parallel only above 50 tests; a `tests/qs` path runs in the harness's own invocation | `verify.py --quick` |
| `--impacted` | the tests the change set can affect, 100% coverage of the changed lines, and the side checks below | `verify.py --commit`, after the lane check and doc drift |
| no argument | everything CI checks, on the whole tree, in one process, the harness tests last | `verify.py --full` |
| `--ci <job>` | one CI job: `lint`, `typecheck`, `shard --shard N`, `harness`, `aggregate` | `.github/workflows/pr-quality.yml` |
| `--after-merge <worktree>` | in the main checkout after a merge: `--adopt-testmon` on the worktree's baseline when main's tree is the worktree's, else a detached `--seed-testmon`; one line | `verify.py --after-merge` |
| `--seed-testmon` | rebuilds `.testmondata` beside the current one, the product's tests then the harness's, and swaps it in on success; no coverage, no verdict | `--after-merge`, after a merge that brought other changes |
| `--adopt-testmon <path>` | copies a healthy baseline over the checkout's | `--after-merge`, after a merge that brought nothing else |

The no-argument run and `--ci` are a plain path: fixed commands in a
fixed order, no change-set detection, no cache, no testmon. A shortcut
that goes wrong locally therefore cannot turn CI green.

## The pre-commit run

`verify.py --commit` runs, in this order, and stops at the first that
fails, its last line `[verify] FAIL (<check>; the project's commit run
was not started)`, exit 1:

1. **Lane check** — the issue must carry one `kind:*` and one `target:*`
   label (else exit 1); files outside the declared target are listed as
   a warning.
2. **Doc drift** — `check_doc_drift.py` on the change set, untracked
   files included (see [rules.md](rules.md) "Doc maintenance"); skipped,
   with a `SKIP` line, when the change set cannot be computed.
3. **The project's `commit` command** — here `--impacted`, below.

Both checks take seconds, and so does their fix: running the tests
first would only delay the verdict of a run that has to start over
anyway. The cost: a doc-drift failure hides a lint failure until the
next run.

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
   `tests/qs/test_project_traces_project.py` (the ratchet below) when a
   Python file under `scripts/qs/` or `tests/qs/` changed and the harness
   run (step 4) does not take all of `tests/qs`, in a harness invocation;
   `tests/test_quality_gate.py` when the gate's own sources (the gate and
   the harness modules it imports) changed;
   `tests/test_dashboard_rendering.py` when a UI asset changed.
3. **Impacted tests** — testmon selects the product's tests whose code
   changed (`tests/qs` ignored), runs them under coverage, and
   `diff-cover` requires 100% of the lines changed against
   `origin/<base>`, the gate's base (below).
4. **The harness tests** — after the product tests, whatever they gave
   (an early exit, a failure, a self-heal, no diff base): their own run,
   described in "The harness tests" below. A failure is reported as
   `harness_tests`. Before it, the gate prints what the main checkout's
   last seed said about them.

**The gate's base** (QS-540) is the harness's (`scripts/qs/change_set.py`),
which the lane check, doc drift and the gate share; it is resolved once
per process: `$GITHUB_BASE_REF`
when it is set and not empty (CI, on a PR: the PR's base); else the base
`verify.py --commit` resolved and hands to the project's command
(`HARNESS_GATE_BASE`), so a run reads the issue's labels, and warns
when it cannot, once; else, on a
task branch, the `base:<branch>` label of its issue (read once per
process, shared with the lane check); else the project's setting
`base_branch` ([project-settings.md](project-settings.md)) — on a branch
that is no task's, for an issue with no `base:` label, or, with a
warning line, when the issue's labels cannot be read or hold two or an
invalid `base:` label; else, with a warning line, when the setting
cannot be read, `main`. The change set and the diff-coverage base walk
`origin/<base>`, then `<base>`, then the upstream merge-base;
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

## The harness tests

The harness's tests, `tests/qs`, test the pipeline's code
(`scripts/qs/`, `scripts/worktree-setup.sh`), which leaves for other
projects. They run in their own pytest invocation, which names
`tests/qs` with `--confcutdir=tests/qs` and so never loads the product
conftest (`tests/conftest.py`, which imports the product and its
framework): pytest loads a conftest only from `--confcutdir` down. Every
product invocation of the gate and CI passes `--ignore=tests/qs`, and so
does `pytest.ini`'s `addopts`, so a bare `pytest` or `pytest tests/`
never collects them under the product conftest. A relative `--ignore`
resolves against the working directory: it holds from the repository
root only (`cd tests && pytest` still collects them). The plugins the
project's environment installs (their entry points) still load in the
harness run: `--confcutdir` removes the conftest only.

- **Through `--quick`** — `--quick tests/qs`, a module or a node id
  under it runs in the harness invocation. Raw `pytest` takes one node id
  only, to debug that test, and under `tests/qs` it needs
  `--confcutdir=tests/qs`, or the product conftest loads and
  `test_project_check_guard.py::test_the_product_conftest_is_not_loaded`
  fails. `--ignore` does not apply to a path named on the command line.
  Every failing harness run of the gate prints the hint: rerun the
  failing ones with `--quick <their node ids>`, debug one with
  `pytest <node id> --confcutdir=tests/qs`.
- **In CI** — the job `harness`, named `Harness tests`
  (`--ci harness`), runs all of `tests/qs`, with no path filter and no
  condition. It is not required by name: the required job
  `Tests (100% Coverage)` needs it and fails unless its result is
  exactly `success` (skipped, cancelled and failure all fail).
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

**`project_check`.** A test that reads this installation of the harness
— a file of the real repository outside `scripts/qs/`,
`scripts/worktree-setup.sh` and `tests/qs/` (`.claude/`, `docs/`,
`.github/`, `CLAUDE.md`, `pytest.ini`, the shipped `.qs/settings.json`,
the real checkout's git directory) — carries the marker `project_check`,
as a module-level `pytestmark`. A test that reads the harness's code, or
renders the templates itself, is a harness test and stays unmarked. A
module that mixes both is split: its installation tests live in a
`<module>_project.py` sibling, which may import from its unmarked twin,
never the reverse. The marker selects the tests that read this
installation; they run with the rest of the harness tests.

`tests/qs/_paths.py` is the one module under `tests/qs` that computes
the repository root: `HARNESS_SCRIPTS`, `AGENT_TEMPLATES`,
`WORKTREE_SETUP` and `HARNESS_TESTS` (the harness's code and tests),
`harness_relative()`, and `PROJECT_ROOT` (this installation). The guard
`tests/qs/test_project_check_guard.py` reads every other module with
`ast` and fails on a bare `__file__`; an import of `_paths` in another
form than `from tests.qs._paths import <names>` (a `*` included);
`PROJECT_ROOT` in a
helper or in an unmarked module, or `project_check` set anywhere but as a
module-level `pytestmark`; in an unmarked module, a `_paths` name under a
`cwd=` or after `"-C"`, a `.parent`/`.parents`, a `/ ".."`, a
`dirname()` or a `Path(…).parent` on a `_paths` name, and a read of
`rootpath`, `rootdir`, `invocation_params`, `inipath`, `invocation_dir`,
or the test's own file (`.path` or `.fspath` on `request`, `node` or
`item`); a `_paths` name taken from
another `tests/qs` module; and an unmarked module importing from a marked
one.

**The working directory.** The guard sees paths, not the working
directory: an autouse fixture of `tests/qs/conftest.py` closes that
route. Every test that is not marked `project_check` runs with its
working directory set to a fresh empty directory from
`tmp_path_factory` (not `tmp_path`), in no git repository, restored
after the test; a test marked `project_check` keeps the invocation's.
So a test with no explicit `cwd` (a subprocess, `git` without `-C`)
reads no checkout: a test whose code finds its repository from the
process's working directory moves into a sample first. The fixture has
function scope: module code, collection, and fixtures of session,
package, module or class scope run before it, in the invocation's
working directory, which is the real repository in every gate run.

Its limits:

- A script run as a subprocess may find the repository from its own
  location: that is the harness's own behaviour.
- A longer expression built from a `_paths` name
  (`HARNESS_SCRIPTS.resolve().parent`, `HARNESS_SCRIPTS / "a" / ".."`,
  `(HARNESS_SCRIPTS / "x").parent.parent`), a reassignment
  (`root = HARNESS_SCRIPTS`), `joinpath("..")`, `os.path.join(X, "..")`
  or `Path(X, "..")`, a relative path read through the working
  directory in module code or in a fixture wider than a function (in a
  test it reads the fixture's empty directory), a `"-C"` passed as plain arguments to a wrapper, a root taken
  from a harness module's `__file__` (`Path(task_names.__file__)`) or a
  root a script exports (`verify.REPO_ROOT`).

**The sample project.** What the harness code run in the pytest process
sees by default is a sample project, `tests/qs/_sample.py`: prefix
`SMP`, base `trunk`, product `src/sample/`. The conftest makes the
in-process `task_names.names` answer the sample's names and
`task_base.setting` answer `trunk`, with no file read and no git
command; a test marked `real_task_names` or `real_task_base` reads the
settings of the repository it is given instead. A test whose code needs
a real repository builds one with `make_sample` or the `sample` fixture:
a bare origin on `trunk`, its clone (the main checkout), the sample's
settings tracked, and git isolated from the developer's configuration
in the process environment too. `make_repo` (`tests/qs/_gitrepo.py`),
the repository of the worktree-script tests, builds on it. A harness
script a test runs as a subprocess reads the settings of the repository
it runs in, so it runs in a sample (or a worktree of one), unless its
subject is the settings themselves or it reads no project. Expected names come from `SAMPLE_NAMES`,
so a script that writes the harness's default prefix or `main` where it
should read the settings fails a test (the proof, below, shows it for
the default prefix). The leak checks look for the
sample's prefix and for the default prefix (`task_names.PROJECT_PREFIX`),
through `leaked_prefixes` of `tests/qs/test_task_names.py`.

One script hard-codes this installation's product: the product list
of `targets.py`, which `check_doc_drift.py` reads. The rest of this
installation's own work is its steps, named in its settings
(`scripts/worktree-step.sh`, `scripts/release-step.py`;
[project-settings.md](project-settings.md) "The project's steps"),
outside the harness. A test of a script's logic over that list
requests the `sample_product` fixture (`tests/qs/conftest.py`, not autouse), which
gives the script the sample's product, `src/sample/`, until the test
ends, and does nothing in a test marked `default_prefix_values`. A
test that runs a script as a subprocess, which no patch reaches, reads
the value from the script when it needs a product path. Outside the
marked tests, no module of `tests/qs/` writes a product path or name.

**`default_prefix_values`.** A test, a parametrize case or a module
whose subject is a value the harness hard-codes for this installation,
and that writes it as a literal, carries this marker: the harness's
default prefix, a name that holds it (the session variable's
exemption), or the product value above; and the tests of
this installation's own steps (`tests/qs/test_project_steps_project.py`,
which also carries `project_check`: it runs the real files). It goes on
the function, on the case (`pytest.param(…, marks=…)`) or as a
module-level `pytestmark`. Each product value keeps one marked test
that runs the script's logic on the real value, unpatched. A test that only
reads `task_names.PROJECT_PREFIX`, or a script's value, to compare
with it or to look for its leak, stays unmarked.

**The literal guard.** `tests/qs/test_literal_guard.py` keeps it so:
it reads every `*.py` module under `tests/qs` line by line and fails,
naming each `<path>:<line>`, on a line outside an exempt region that
writes the default prefix (`task_names.PROJECT_PREFIX`, case-sensitive,
where no ASCII letter or digit touches it) or one of the three product
terms of its `_TERMS` (in any ASCII case, as the ratchet matches a
term). A past-task reference `<prefix>-<digits>` that stands alone is
history, and a harness environment variable — the prefix, `_`, an
uppercase letter, then uppercase letters, digits or `_`, as a whole
identifier (`<prefix>_SESSIONS_DIR` and the tests' fakes) — is no task
name: both are taken out of the line first. The exempt regions are
found with `ast`, in a test module (`test_*.py`) only: the whole module
when its module-level `pytestmark` holds `default_prefix_values` or
`project_check`; a function marked `default_prefix_values`, from its
first decorator to its last line; a `pytest.param(…)` whose `marks=`
holds it. A helper (`_*.py`, `conftest.py`, `__init__.py`) serves
marked and unmarked tests alike, so nothing it declares exempts it:
only the past-task references and the variables are allowed there. The
ratchet cannot do this work: it counts the variables as traces and
does not see the markers, so `tests/qs` never reaches 0 there and a
marked test looks like an unmarked one. The guard module itself is
marked `default_prefix_values` and writes each term once.

**The proof.** `tests/qs/test_default_prefix_proof_project.py` shows
that the tests catch the defect they exist for. For each of six parts —
task names, setup, the worktree script, finish, the review ledger,
sessions — it copies the harness (`scripts/qs/`,
`scripts/worktree-setup.sh`, `tests/qs/`, this installation's
`pytest.ini`, an empty `tests/__init__.py`) into a temporary directory,
changes one script of the copy to write `task_names.PROJECT_PREFIX`
where it reads the settings, and runs the part's test modules in a
nested pytest that stops at the first failure (`-x`): at least one test
must fail. That test then runs on an unchanged copy, where it must
pass, so the failure comes from the change. A change whose anchor is no
longer in the script fails the case, naming the anchor. The module is
marked `project_check` (it copies `pytest.ini`), and the nested runs
drop the gate's pytest options and coverage hooks from their
environment. `--impacted` selects it when one of the five Python
scripts changes (the subprocess closure), not when a part's test module
does: CI's `Harness tests` job runs it on every PR.

## CI

`.github/workflows/pr-quality.yml` runs on every PR, whatever its base
(QS-540: a task may be based on another branch than `main`, and its PR is
merged on a green run); every step is a job of the project's gate,
`scripts/quality_gate.py --ci <job>`, but the `Lane Check` job's, which
are the harness's:

- `lint` (ruff lint and format) and `typecheck` (mypy), on the product
  and on every factory Python file — the commands `--impacted` runs;
- four test shards of the product's tests (`tests/qs` ignored), then
  `aggregate`: translations freshness, the shards' test counts against
  the product's collected total, and combined coverage at 100%. Its job
  name, `Tests (100% Coverage)`, is the required status check on `main`:
  renaming it blocks every PR. It also needs the job `Harness tests`
  (`--ci harness`, all of `tests/qs` in their own run) and fails unless
  that one succeeded;
- `Lane Check`: `verify.py --lane-check`, then `verify.py --doc-drift`,
  each with `--branch` (CI's checkout is detached);
- HACS validation.

Only CI checks whole-repo coverage, so only CI catches coverage lost in
code the PR did not change. The release workflow runs
`verify.py --full`.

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
  `tests/qs/test_project_traces_project.py::test_the_pipeline_is_within_its_baseline`:
  in CI's `harness` job, inside the required status, and in `--impacted`
  by the harness run or by the trigger of step 4.
- **Lowering** — `python scripts/qs/project_traces.py --lower` rewrites
  the baseline with today's counts (files at 0 drop out). It refuses,
  writing nothing and naming the cause, when a count would rise or a new
  file has a trace:
  **a raise is a hand edit** of the baseline, its reason in the commit
  message. Renaming or moving a traced file is one: move
  its entry by hand.
- **Starting or resetting a baseline** — with no baseline file the check
  fails, every traced file listed; `--lower` then writes the file from
  today's counts (creating `.qs/`). To reset one (after a change to
  `project_terms`, say), delete it and run `--lower`.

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

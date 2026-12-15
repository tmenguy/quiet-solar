# The quality gate in detail

Read this when a gate run fails in a way its output does not explain, or
before changing the gate or CI. This page describes the contract between
the harness and the project's gate, the harness's environment, and the
harness's own checks: the lane check, doc drift, the harness tests, the
harness's CI workflow and the ratchet. The project's gate — its runs, its own CI workflow — is
described in the project's pages, which
[project-rules.md](project-rules.md) "The quality gate" links. The rules
every phase follows are in [rules.md](rules.md) and
[project-rules.md](project-rules.md) "The quality gate";
`python scripts/qs/verify.py --help`, the project's gate's `--help` and
their module docstrings are the reference.

## The contract

The agents, the harness's scripts and CI call one entry point,
`scripts/qs/verify.py`, never the project's gate by name. It runs the
project's commands, named in the setting `verify` of the tracked
`.qs/settings.json` ([settings.md](settings.md)), read
from the tree it checks, and the harness's own checks:

| `verify.py` | Runs | Who runs it |
|---|---|---|
| `--quick <paths>` | the command `quick`, the paths appended | the agent, in the TDD loop |
| `--commit` | the lane check, then doc drift, then the command `commit`; a failed check ends the run before the command | the agent, before every commit |
| `--full` | the command `full` | the user, or an agent on the user's request; the release workflow |
| `--after-merge <worktree>` | the command `after_merge`, the worktree appended; nothing when the project has none | `finish_task.py`, in the main checkout after a merge |
| `--lane-check`, `--doc-drift` | one harness check alone, on the committed change set | CI's `Lane Check` job |
| `--harness-tests` | the harness's tests, all of `tests/qs`, measured and held to their coverage floor, in their own pytest run, on the harness's environment; the harness's own command, no setting | CI's `Harness tests` job; a project's full run may call it |
| `--harness-tests <paths>` | the named test paths, each inside `tests/qs`, in that run, not measured | a project's quick run, for its `tests/qs` paths |
| `--harness-tests --changed` | the harness tests the change set calls for, in that run, not measured | a project's pre-commit run |

Where each check lives:

| The harness's (`scripts/qs/`) | The project's (its gate, behind the contract) |
|---|---|
| the lane check (`lane_check.py`) and doc drift (`check_doc_drift.py`), run by `verify.py`; every run of the harness tests, their selection (`harness_select.py`) and their coverage (`verify.py --harness-tests`); the gate's base, the base ladder and the change set (`change_set.py`); the ratchet and the guards, which are harness tests | lint, types, the suites at 100 % coverage, testmon, diff-cover, the CI shards, the testmon baseline after a merge; the gate hands its `tests/qs` paths and its change-set run to `verify.py --harness-tests` |

The dependency goes one way: the project's gate may import the
harness's modules (`change_set.py` gives it its change set and its diff
base, so one function answers "what does this branch change" for every
check), and the harness never imports the project's gate. The helpers
that the harness tests share with the gate live in
`scripts/qs/gate_helpers.py`.

## The harness's environment

The harness declares its own dependencies and its own Python (QS-589);
the project's environment is the project's.

- **Its dependencies** — `scripts/qs/requirements.txt`, each pinned:
  `jinja2` and `pyyaml`, which its scripts import; `pytest`,
  `pytest-xdist` and `pytest-cov`, which its tests need (the root
  `pytest.ini` passes `--cov-report`, which pytest refuses without
  `pytest-cov`). Its minimum Python is written once,
  `scripts/qs/.python-version`: the setup reads it, and CI passes it to
  `actions/setup-python`.
- **The rule** — the harness's interpreter of a tree, a worktree or the
  main checkout, is `<tree>/.qs/venv/bin/python`
  (`scripts/qs/harness_env.py`, the one module that builds the path);
  no setting names another. One environment per repository: the main
  checkout's `.qs/venv` is a directory, a worktree's a link to it, which
  `scripts/worktree-setup.sh` makes in every new worktree before the
  project's step ([settings.md](settings.md)). Git ignores `.qs/venv`.
- **The setup** — `python3 scripts/qs/harness_env.py --setup` builds the
  main checkout's `.qs/venv` with the running interpreter when it has
  none (with `--clear` over one whose interpreter is gone: its base
  Python was removed), then installs the requirements of the tree it runs in into it;
  run in a worktree, it then links the worktree's `.qs/venv` to it.
  Rerun, it updates: after a change of the requirements, run it again (it
  does not tell a stale environment from a fresh one). It refuses, exit 1
  and one `error:` line, an interpreter older than `.python-version`, a
  tree whose main checkout git cannot name, a worktree whose `.qs/venv`
  is not that link, and a failed `venv` or `pip`. Run it once per
  machine, and in a worktree made before the environment existed.
- **What runs on it** — the hooks of `.claude/settings.json` (the archive
  guard, [harness.md](harness.md)); the doc-drift checker and the
  harness tests' runs that `verify.py` starts; the finish's render of
  main's agents and its `verify.py --after-merge`, on the main checkout's
  environment. Every other script of `scripts/qs/` uses the standard
  library only and runs on the `python` the agent calls.
- **The re-run** — the scripts that import a package (`check_doc_drift.py`
  needs `yaml`; `render_agents.py`, and `next_step.py`, `release.py` and
  `setup_task.py`, which render in-process, need `jinja2`), started on an
  interpreter that cannot import it, re-run themselves on their tree's
  harness interpreter with the same arguments, before anything else.
- **A missing environment is said**, never skipped in silence: one line,
  the same from every caller,
  `the harness's environment is missing: <path> — run: python3 scripts/qs/harness_env.py --setup`.
  The hooks print it on stderr and exit 1, an error that blocks nothing
  (in a session whose worktree is gone, they say nothing);
  `verify.py --doc-drift` and `--harness-tests` print it and exit 2, and
  the pre-commit run's doc drift fails with it; the finish skips its two
  steps, a `Warning:` line each; `render_agents.py` and
  `check_doc_drift.py` print it and exit 2, `next_step.py` and
  `release.py` put it in their render warning and go on. `setup_task.py`
  builds the environment when its tree has none, after its argument
  checks and before it creates anything, and stops with its JSON error
  when the build fails.
  `verify.py --lane-check` needs no package and runs on any interpreter.

## The pre-commit run

`verify.py --commit` runs, in this order, and stops at the first that
fails, its last line `[verify] FAIL (<check>; the project's commit run
was not started)`, exit 1:

1. **Lane check** — the issue must carry one `kind:*` and one `target:*`
   label (else exit 1); files outside the declared target are listed as
   a warning.
2. **Doc drift** — `check_doc_drift.py` on the change set, untracked
   files included (see [rules.md](rules.md) "Doc maintenance"); skipped,
   with a `SKIP` line, when the change set cannot be computed; failed,
   with the missing-environment message, without the harness's
   environment.
3. **The project's `commit` command.**

Both checks take seconds, and so does their fix: running the tests
first would only delay the verdict of a run that has to start over
anyway. The cost: a doc-drift failure hides a lint failure until the
next run.

## The gate's base and the change set

**The gate's base** (QS-540) is the harness's (`scripts/qs/change_set.py`),
which the lane check, doc drift and the project's gate share; it is
resolved once per process: `$GITHUB_BASE_REF`
when it is set and not empty (CI, on a PR: the PR's base); else the base
`verify.py --commit` resolved and hands to the project's command
(`HARNESS_GATE_BASE`), so a run reads the issue's labels, and warns
when it cannot, once; else, on a
task branch, the `base:<branch>` label of its issue (read once per
process, shared with the lane check); else the project's setting
`base_branch` ([settings.md](settings.md)) — on a branch
that is no task's, for an issue with no `base:` label, or, with a
warning line, when the issue's labels cannot be read or hold two or an
invalid `base:` label; else, with a warning line, when the setting
cannot be read, `main`. The change set, and the diff base a project's
gate takes from it, walk `origin/<base>`, then `<base>`, then the
upstream merge-base.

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
root only (`cd tests && pytest` still collects them). The plugins of the
interpreter's environment (their entry points) still load in the harness
run: `--confcutdir` removes the conftest only. Every harness run is on
the harness's environment, so those are the harness's own plugins.

- **Their runs** — `verify.py --harness-tests` is every run of them, from
  the root of the tree, on the tree's harness interpreter, with the
  environment variables it received: `<python> -m pytest <paths>
  --confcutdir=tests/qs -n auto`. Its exit code is pytest's, and a failed
  run ends on the line that says how to rerun the failing ones
  (`verify.py --quick <their node ids>`) and debug one
  (`pytest <node id> --confcutdir=tests/qs`). It reads no setting: the
  harness owns its tests' runs (QS-582 D4, QS-590). Three selections:
  - no path — all of `tests/qs`, measured ("The measured run" below):
    CI's `Harness tests` job ("CI" below), and a project's full run;
  - `<paths>` — the named test files, directories or node ids, each
    inside `tests/qs` by its resolved location (anything else: usage
    error, exit 2), not measured: a project's quick run hands its
    `tests/qs` paths over;
  - `--changed` — the tests the change set calls for (below), not
    measured: a project's pre-commit run hands it over. Its first line
    says what it runs and why: `[harness] SKIP (…)`, exit 0, on a change
    set the tests do not read; `[harness] running all of tests/qs (…)`;
    or `[harness] running <modules> (…)`.
- **The selection** — `scripts/qs/harness_select.py`, static, with no
  testmon (QS-590 D2): it reads `scripts/qs` and `tests/qs` with `ast`.
  - nothing — a known change set with no factory or `unknown` path, no
    code doc and no `tests/__init__.py`, or whose selection is empty (a
    factory Python file outside `scripts/qs` and `tests/qs` selects no
    module);
  - all of `tests/qs` — an unknown change set; a non-Python factory path
    or a code doc (the tests read them as text); a changed
    `tests/__init__.py`, which every harness run imports; a selection
    that holds at least half of the `test_*.py` modules;
  - else the modules: for a changed `scripts/qs` module, the guards that
    read every script as text and the closure — the scripts the module
    reaches (the ones that import it or run it, directly or not), then
    each test module that names one in a string, imports one in code a
    child process runs, or imports one in its own code (a helper, a
    `conftest.py` or a package `__init__.py` that does passes it on);
    for a changed `tests/qs` module, itself when it is a test module,
    the test modules that import it through the helpers when it is a
    helper, the test modules below its directory when it is a
    `conftest.py` or a package `__init__.py`, and the guards that read
    every test module as text; for any changed `.py` of either, the
    ratchet (below).

  A script loaded by a name built at run time, or by `python -m`, is not
  seen: CI runs every harness test on every PR, and the finish merges
  only on a green run.
- **The measured run** — with no path, the run measures `scripts/qs`,
  child processes included (coverage's `[run] patch = subprocess`), with
  the settings of `scripts/qs/coverage.ini`; its data goes under
  `.qs/coverage/`, which git ignores, apart from a project's own
  coverage data. After a green run, `verify.py` reads the total at four
  decimals, rounds it down to two, and holds it to the floor
  `[harness] floor` of that file, which neither coverage nor pytest-cov
  reads (no `fail_under` is set): below the floor, the run fails,
  `[harness] FAIL (coverage of scripts/qs <figure> % is below the floor <floor> %)`;
  more than 0.5 point above it, the run fails too and names the floor to
  set; in between, one line
  `[harness] coverage of scripts/qs: <figure> % (floor <floor> %)`. A
  red pytest run keeps its code and checks no floor. A floor that cannot
  be read is a usage error, exit 2, before any run.
- **Raising the floor** — when the run names a value, set
  `floor = <value>` in `scripts/qs/coverage.ini`, in the PR that raised
  the figure. The floor is the lower of the figures the local run and
  CI's job print, since both must pass: the 0.5 point band holds the
  difference between platforms. A line covered only on some runs can
  drop the figure below a floor set at the measurement: lower the floor
  by hand, its reason in the commit message. The floor follows the
  figure: 100 % is not a goal of its own (QS-590 D3).
- **One test, to debug it** — raw `pytest` takes one node id only, and
  under `tests/qs` it needs `--confcutdir=tests/qs`, or the product
  conftest loads and
  `test_project_check_guard.py::test_the_product_conftest_is_not_loaded`
  fails. `--ignore` does not apply to a path named on the command line.

## CI

`.github/workflows/harness.yml` is the harness's workflow. It runs on
every PR, whatever its base (QS-540: a task may be based on another
branch than `main`), with no `branches` or path filter and no `if:` on a
job, since a skipped check would read as passing. Every line of its
`run:` steps is the harness's setup (`harness_env.py --setup`) or a call
of `verify.py`: it calls no script of the project's (QS-582 D4) and
installs none of the project's requirements. Both jobs set up the
harness's Python from `scripts/qs/.python-version` and build `.qs/venv`
with the same command as a developer (QS-589).

- `Lane Check`: `verify.py --lane-check`, on the bare interpreter, then
  the setup — after the step that holds the token, so no package has it
  in reach — then `verify.py --doc-drift`, each check with `--branch`
  (CI's checkout is detached); its own job, the one that fetches the
  full history and holds `issues: read`;
- `Harness tests`: the setup, then `verify.py --harness-tests`, the
  measured run: it fails when the figure leaves its floor's band; its
  pip cache is keyed on `scripts/qs/requirements.txt`.

Its checks are not required by branch protection: they block through
the finish, which merges a PR only once every check of the PR passed
(QS-582 D3). A merge by hand on GitHub can merge a PR whose harness
checks fail.

The project's checks are its own workflow's, here
`.github/workflows/pr-quality.yml`, described with the required status
check in [project-quality-gate.md](project-quality-gate.md).

## The ratchet on the project's traces

The pipeline is being separated from the project it was built in.
`scripts/qs/project_traces.py` counts, file by file, the project's
traces in the pipeline's files: the terms of the setting
`project_terms` and the prefix of the task names
([settings.md](settings.md)), a past-task reference
`<prefix>-<digits>` set apart (counted, not a trace). The pipeline's
files are six parts, found on disk, untracked files included:
`scripts/qs/**/*.py`, `scripts/qs/agent_templates/*.j2`,
`scripts/worktree-setup.sh`, `tests/qs/**/*.py`,
`docs/workflow/**/*.md` (but the project's pages: the files directly
in `docs/workflow/` whose name matches `project-*.md`, such as
`project-rules.md` and `project-context.md`; a `project-*.md` in a
subdirectory is read) and `.claude/commands/*.md`; below a part's
directory, a name that starts with `.` is skipped. The project's pages
are found by that convention, never by name: a project may add its own.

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
  in CI's `Harness tests` job, which blocks through the finish, and in
  the harness's change-set run whenever a Python file of `scripts/qs`
  or `tests/qs` changes (a non-Python file of the harness runs all of
  `tests/qs`).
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


## Raw `pytest`

A harness test is debugged with raw `pytest` on one node id,
`pytest <file>::<test> --confcutdir=tests/qs`: it shows the whole
traceback. Anything wider goes through `verify.py` (`--quick`,
`--harness-tests <paths>`, or `--harness-tests` for all of `tests/qs`). The project's rule for its own
tests is in its page.

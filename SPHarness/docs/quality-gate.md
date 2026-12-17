# The quality gate in detail

Read this when a gate run fails in a way its output does not explain, or
before changing the gate or CI. This page describes the contract between
the harness and the project's checks and tests, the harness's environment, and the
harness's own checks: the lane check, doc drift, the harness tests, the
harness's CI workflow and the check of the project's traces. What a
project must hold for the harness is another check, `check_project.py`
([install.md](install.md)). The project's gate — its runs,
its own CI workflow — is described in the project's pages:
`docs/project/rules.md` "The quality gate" and, when the project has one,
`docs/project/quality-gate.md`. The rules every phase follows are in
[rules.md](rules.md) and `docs/project/rules.md` "The quality gate";
`python SPHarness/scripts/verify.py --help`, the project's gate's `--help` and
their module docstrings are the reference.

## The contract

The agents, the harness's scripts and CI call one entry point,
`SPHarness/scripts/verify.py`, never the project's gate by name. It runs the
harness's own checks and the project's bricks, the scripts of
`scripts/project/` in the tree it checks; their interface is
[project-scripts.md](project-scripts.md).

| `verify.py` | Runs | Who runs it |
|---|---|---|
| `--quick <paths>` | `verify.sh test` on the project's paths, then the harness's tests on its own; a side with no path starts nothing | the agent, in the TDD loop |
| `--commit` | the lane check, doc drift, `verify.sh check`, `verify.sh test-impacted`, then the harness's tests the change set calls for | the agent, before every commit |
| `--full` | `verify.sh check`, `verify.sh test-all`, then all the harness's tests, in their two runs | the user, or an agent on the user's request |
| `--after-merge <worktree>` | `after_merge.sh`; its output and nothing else | `finish_task.py`, in the main checkout after a merge |
| `--lane-check`, `--doc-drift` | one harness check alone, on the committed change set | CI's `SPH Lane Check` job |
| `--harness-tests` | all the harness's tests in a copy of `SPHarness/` alone, measured and held to their coverage floor, then the project checks in the tree | CI's `SPH Harness tests` job; a project's release |
| `--harness-checks` | ruff and mypy on `SPHarness/`, then `--harness-tests` ("The harness's own checks", below) | the CI of the harness's own repository; whoever works on the harness |

A path of `--quick` inside `SPHarness/tests` is the harness's. A directory
that holds it goes to the harness, and also to the project unless it is
inside `SPHarness/`: `.` goes to both, `SPHarness` to the harness. Another
spelling of these paths (a link, another letter case) is recognized.

Where each check lives:

| The harness's (`SPHarness/scripts/`) | The project's (behind its bricks) |
|---|---|
| the order of the checks, the stop before the tests and the verdict (`verify.py`); the lane check (`lane_check.py`) and doc drift (`check_doc_drift.py`); every run of the harness tests, their selection (`harness_select.py`) and their coverage; the gate's base, its fetch and the change set (`change_set.py`); the check of the project's traces and the guards, which are harness tests | lint, types, the project's tests and their coverage, its CI workflow, what it does after a merge |

The dependency goes one way: the harness calls the project. No file of the
project imports or starts a file of the harness — but for a release
workflow, which may run the harness's own tests — and no module of the
harness imports one of the project's
(`SPHarness/tests/test_verify_project.py`).

### The verdict

Of `--quick`, `--commit`, `--full` and `--harness-checks`:

- A lane check, doc drift, `check` or check of the harness's code that
  fails, or could not run, stops the run before any test. From the tests
  on, nothing stops the rest.
- The last line, on stderr, is `[verify] PASS` or
  `[verify] FAIL (<what failed>)`: each of `lane check`, `doc drift`,
  `check`, `test`, `test-impacted`, `test-all`, `lint`, `format`, `types`
  and `harness tests` that did not pass, followed by ` could not run` when
  it could not. A run that stopped early adds `; no test was run`.
- When a project's test run failed, the line before says how to rerun:
  `python SPHarness/scripts/verify.py --quick <paths>`.
- The exit code is 0 when all passed, 1 when something failed, 2 when
  something could not run and nothing failed. The harness's tests could
  not run only without the harness's environment or with a floor that
  cannot be read; any other red run is a failure.

## The harness's environment

The harness declares its own dependencies and its own Python;
the project's environment is the project's.

- **Its dependencies** — `SPHarness/scripts/requirements.txt`, each pinned:
  `jinja2` and `pyyaml`, which its scripts import; `pytest`,
  `pytest-xdist` and `pytest-cov`, which its tests need
  (`SPHarness/pytest.ini` passes `--cov-report`, which pytest refuses
  without `pytest-cov`). Its minimum Python is written once,
  `SPHarness/scripts/.python-version`: the setup reads it, and CI passes it to
  `actions/setup-python`. The tools that check the harness's own code, `ruff`
  and `mypy`, are pinned in a file of their own,
  `SPHarness/scripts/requirements-lint.txt`: a project that only uses the
  harness never runs them, and does not download them.
- **The rule** — the harness's interpreter of a tree, a worktree or the
  main checkout, is `<tree>/.sph/venv/bin/python`
  (`SPHarness/scripts/harness_env.py`, the one module that builds the path);
  no setting names another. One environment per repository: the main
  checkout's `.sph/venv` is a directory, a worktree's a link to it, which
  `SPHarness/scripts/worktree-setup.sh` makes in every new worktree before the
  project's brick ([project-scripts.md](project-scripts.md)). Git ignores
  `.sph/venv`.
- **The setup** — `python3 SPHarness/scripts/harness_env.py --setup` builds the
  main checkout's `.sph/venv` with the running interpreter when it has
  none (with `--clear` over one whose interpreter is gone: its base
  Python was removed), then installs the requirements of the tree it runs in into it;
  run in a worktree, it then links the worktree's `.sph/venv` to it.
  Rerun, it updates: after a change of the requirements, run it again (it
  does not tell a stale environment from a fresh one). `--setup --lint`
  also installs the tools of `requirements-lint.txt`; `--setup` alone does
  not, and removes nothing. It refuses, exit 1
  and one `error:` line, an interpreter older than `.python-version`, a
  tree whose main checkout git cannot name, a worktree whose `.sph/venv`
  is not that link, and a failed `venv` or `pip`. The harness alone is no
  such tree: with its own repository in `SPHarness/` and no `.git` in the
  directory around it or above, the environment is that directory's. Run it
  once per machine, and in a worktree made before the environment existed.
- **What runs on it** — the hooks of `.claude/settings.json` (the archive
  guard, [harness.md](harness.md)); the doc-drift checker and the
  harness tests' runs that `verify.py` starts; the finish's and the
  release's render of main's agents, and the finish's `verify.py --after-merge`, on the main checkout's
  environment. A brick never does: it starts in the caller's environment
  without the harness's (`SPHarness/scripts/bricks.py`). Every other script of `SPHarness/scripts/` uses the standard
  library only and runs on the `python` the agent calls.
- **The re-run** — the scripts that import a package (`check_doc_drift.py`
  needs `yaml`; `render_agents.py`, and `next_step.py` and
  `setup_task.py`, which render in-process, need `jinja2`;
  `check_project.py` needs both), started on an
  interpreter that cannot import it, re-run themselves on their tree's
  harness interpreter with the same arguments, before anything else.
- **A missing environment is said**, never skipped in silence: one line,
  the same from every caller,
  `the harness's environment is missing: <path> — run: python3 SPHarness/scripts/harness_env.py --setup`.
  The hooks print it on stderr and exit 1, an error that blocks nothing
  (in a session whose worktree is gone, they say nothing);
  `verify.py --doc-drift`, `--harness-tests` and `--harness-checks` print it
  and exit 2, and
  the pre-commit run's doc drift fails with it; the finish skips its two
  steps, a `Warning:` line each; `render_agents.py` and
  `check_doc_drift.py` print it and exit 2, `next_step.py` and
  `release.py` put it in their render warning and go on;
  `check_project.py` lists the environment among what is missing, skips
  what needs it, and gives the rest of its list. `setup_task.py`
  builds the environment when its tree has none, after its argument
  checks and before it creates anything, and stops with its JSON error
  when the build fails.
  `verify.py --lane-check` needs no package and runs on any interpreter.

## The pre-commit run

`verify.py --commit` fetches the base and computes the change set, once,
untracked files included; then it runs, in this order:

1. **Lane check** — the issue must carry one `kind:*` and one `target:*`
   label (else it fails); files outside the declared target are listed as
   a warning.
2. **Doc drift** — `check_doc_drift.py` on the change set (see
   [rules.md](rules.md) "Doc maintenance"); skipped, with a `SKIP` line,
   when the change set cannot be computed; failed, with the
   missing-environment message, without the harness's environment.
3. **`verify.sh check`**, the project's checks.
4. **`verify.sh test-impacted`**, the project's tests.
5. **The harness's tests** for the change set ("The harness tests" below).

The three first take seconds, and so does their fix: running the tests
first would only delay the verdict of a run that has to start over
anyway. The cost: a doc-drift failure hides a lint failure until the
next run.

## The gate's base and the change set

**The gate's base** is the harness's
(`SPHarness/scripts/change_set.py`), which the lane check, doc drift, the
bricks and the selection of the harness's tests share; it is resolved
once per process: `$GITHUB_BASE_REF` when it is set and not empty (CI, on
a PR: the PR's base); else, on a task branch, the `base:<branch>` label of
its issue (read once per process, shared with the lane check); else the
project's setting `base_branch` ([settings.md](settings.md)) — on a branch
that is no task's, for an issue with no `base:` label, or, with a
warning line, when the issue's labels cannot be read or hold two or an
invalid `base:` label; else, with a warning line, when the setting
cannot be read, or in no repository, `main`.

The change set is taken against the merge-base of `HEAD` and the first of
`origin/<base>`, `<base>` and the upstream's merge-base that shares
history with `HEAD`. The pre-commit run fetches `origin/<base>` first and
names what it uses (`[base] diff base: origin/<base>`):

- a fetch is not made again for 10 minutes after a successful one (a
  `FETCH_HEAD` record of that branch from `origin`), unless no base
  resolves. An older base only adds changes: it can turn a pass into a
  fail, never the reverse;
- a fetch takes 15 seconds at most. One that fails warns, is not
  remembered, and leaves the base as it was;
- with no base that resolves, everything counts as changed: the bricks get
  no change set, doc drift is skipped, all the harness's tests run.

## The harness tests

The harness's tests, the package `SPHarness.tests`, test the pipeline's
code (`SPHarness/scripts/`), the same in every project. They run in
their own pytest invocation, which names `SPHarness/tests` with
`--confcutdir=SPHarness/tests`: pytest loads a conftest only from there
down, so never the project's, which would import the product. It names the
harness's own settings too, `-c SPHarness/pytest.ini` (its markers, and
only options its environment knows), and keeps the root of the tree as
pytest's root directory (`--rootdir=.`), so that no option of the
project's `pytest.ini` applies and a node id reads `SPHarness/tests/…`. A
project leaves them out of its own runs
([project-scripts.md](project-scripts.md)). The plugins of the
interpreter's environment (their entry points) still load in the harness
run: `--confcutdir` removes the conftest only. Every harness run is on
the harness's environment, so those are the harness's own plugins.

- **Their runs** — `verify.py` makes every run of them, from
  the root of the tree or of a copy ("The two runs" below), on the tree's
  harness interpreter, with the environment variables it received:
  `<python> -m pytest <paths>
  -c SPHarness/pytest.ini --rootdir=. --confcutdir=SPHarness/tests
  -n auto`. A failed run ends on the line that says how to rerun the failing ones
  (`verify.py --quick <their node ids>`) and debug one
  (`.sph/venv/bin/python -m pytest <node id>
  --confcutdir=SPHarness/tests`). Three selections:
  - all of `SPHarness/tests`, in two runs (below): `--harness-tests`,
    whose exit code is pytest's, and `--full`;
  - the named paths, not measured: `--quick`;
  - the tests the change set calls for (below), not measured: `--commit`.
    The first line says what runs and why: `[harness] SKIP (…)` on a change
    set the tests do not read; `[harness] running all of SPHarness/tests (…)`;
    or `[harness] running <modules> (…)`.
- **The two runs** of `--harness-tests` and `--full` prove that the
  harness's tests need no project:
  1. all of `SPHarness/tests`, measured ("The measured run" below), in a
     fresh temporary directory that holds a copy of the tree's
     `SPHarness/` and nothing else. The project checks are skipped there.
     The directory is removed when the run passed, its coverage floor
     included. Otherwise it is kept, and the last line says how to rerun a
     failed test there, since it may pass in the tree:
     `[harness] run in a copy of SPHarness/ alone; rerun one there: cd <directory> && <the tree's .sph/venv/bin/python> -m pytest <node id> --confcutdir=SPHarness/tests`;
  2. the project checks alone, `-m project_check`, in the tree, not
     measured.

  The second runs whatever the first gave; the exit code is the first one
  that is not 0.
- **When the harness is a submodule** ([install.md](install.md)), its own
  tests are its repository's business. `--harness-tests` and `--full`
  make the second run alone, with no copy and no floor; `--commit` makes
  it too, for a change set that calls for a harness test, and still runs
  nothing for another. Each says it:
  `[harness] running the project checks only (SPHarness/ is a submodule: its own tests run in its repository)`.
  `--quick` runs the tests it is given. In the project's change set, the
  submodule is one path, `SPHarness`, a factory path that is not Python: it
  calls for the project checks.
- **The selection** — `SPHarness/scripts/harness_select.py`, static: it reads
  `SPHarness/scripts` and `SPHarness/tests` with `ast`.
  - nothing — a known change set with no factory or `unknown` path, no
    code doc and no `SPHarness/__init__.py`, or whose selection is empty (a
    factory Python file outside `SPHarness/scripts` and `SPHarness/tests`, or an
    `unknown` non-Python path, selects no module);
  - all of `SPHarness/tests` — an unknown change set; a non-Python factory path
    (the tests read them as text); a changed
    `SPHarness/__init__.py`, which every harness run imports; a selection
    that holds at least half of the `test_*.py` modules;
  - else the modules: for a changed `SPHarness/scripts` module, the guards that
    read every script as text and the closure — the scripts the module
    reaches (the ones that import it or run it, directly or not), then
    each test module that names one in a string, imports one in code a
    child process runs, or imports one in its own code; for a changed
    `SPHarness/tests` module, itself when it is a test module, and the guards
    that read every test module as text; for any changed `.py` of
    either, the check of the project's traces (below); for a changed code doc, the modules that
    read the code docs, the list `CODE_DOC_TESTS`. Each module so reached passes the
    selection on: a `conftest.py` or a package `__init__.py` to the test
    modules below its directory, any other module — a helper or a test
    module — to the test modules that import it, and on through them. A
    module the change set deletes counts as imported by the modules that
    still import it.

  `SPHarness/tests/test_project_check_guard.py` keeps `CODE_DOC_TESTS` right: it
  fails when the list lacks a `project_check` module that names the
  code-docs root (`CODE_DOCS_ROOT` of `targets.py`) in a string, or a test
  module that imports one, and names it. A module that reads the code docs
  without naming their root is added by hand.

  A script loaded by a name built at run time, or by `python -m`, is not
  seen, nor is a reader of the code docs that nobody listed: CI runs every harness test on every PR, and the finish merges
  only on a green run.
- **The measured run** — it measures `SPHarness/scripts`,
  child processes included (coverage's `[run] patch = subprocess`), with
  the settings of `SPHarness/scripts/coverage.ini`; its data goes under
  `.sph/coverage/` of the copy. After a green run, `verify.py` reads the
  total there at four decimals, rounds it down to two, and holds it to the
  floor `[harness] floor` of the tree's file, which neither coverage nor pytest-cov
  reads (no `fail_under` is set): below the floor, the run fails,
  `[harness] FAIL (coverage of SPHarness/scripts <figure> % is below the floor <floor> %)`;
  more than 0.5 point above it, the run fails too and names the floor to
  set; in between, one line
  `[harness] coverage of SPHarness/scripts: <figure> % (floor <floor> %)`. A
  red pytest run keeps its code and checks no floor. A floor that cannot
  be read is a usage error, exit 2, before any run.
- **Raising the floor** — when the run names a value, set
  `floor = <value>` in `SPHarness/scripts/coverage.ini`, in the PR that raised
  the figure. The floor is the lower of the figures the local run and
  CI's job print, since both must pass: the 0.5 point band holds the
  difference between platforms. A line covered only on some runs can
  drop the figure below a floor set at the measurement: lower the floor
  by hand, its reason in the commit message. The floor follows the
  figure: 100 % is not a goal of its own.
- **One test, to debug it** — raw `pytest` takes one node id only, on the
  harness's interpreter:
  `.sph/venv/bin/python -m pytest <node id> --confcutdir=SPHarness/tests`.
  Without `-c`, pytest finds `SPHarness/pytest.ini` by itself, the closest
  one above the test. On the project's environment the test would fail at
  its setup: that environment's plugins need options of the project's
  `pytest.ini`, which is not read.

**`project_check`.** A test that checks the project the harness is
installed in — a file around `SPHarness/`: `.claude/`, `docs/`,
`.github/`, `AGENTS.md`, `CLAUDE.md`, the tracked `.sph/settings.json` —
carries the marker `project_check`, as a module-level `pytestmark`. It
holds in every project: what is true of one project only is tested by
that project. There are few: what a project can lack is in
`check_project.py`, which says what to do, and one project check,
`test_installation_project.py`, calls it; what `sync_project.py` writes is
tested on its originals, `SPHarness/install/`, which are the harness's own
files. The others look for a word of the project in the harness, an import
of one of its modules, or a broken link. With no project around the harness (no `.sph/settings.json`
at the root of the tree), such a test is skipped, with the reason
`no project here: <root>/.sph/settings.json does not exist`; its module
still collects, so no module code reads the project. A test that reads
only files of `SPHarness/`, its docs and its `pytest.ini` included, is a
harness test and stays unmarked. A module that mixes both is split: its
project checks live in a `<module>_project.py` sibling, which may import
from its unmarked twin, never the reverse.

`SPHarness/tests/_paths.py` is the one module under `SPHarness/tests` that computes
the repository root: `HARNESS_DIR` (`SPHarness/` itself),
`HARNESS_SCRIPTS`, `AGENT_TEMPLATES`, `WORKTREE_SETUP`, `HARNESS_INSTALL`, `HARNESS_TESTS`,
`HARNESS_DOCS` and `HARNESS_PYTEST_INI` (its files),
`harness_relative()`, `no_project()`, and `PROJECT_ROOT` (the project
around it). A test that needs the directory which holds `SPHarness/`
takes the fixture `harness_alone` of the conftest: a copy of `SPHarness/`
alone in a temporary directory. The guard
`SPHarness/tests/test_project_check_guard.py` reads every other module with
`ast` and fails on a bare `__file__`; an import of `_paths` in another
form than `from SPHarness.tests._paths import <names>` (a `*` included);
`PROJECT_ROOT` in a
helper or in an unmarked module, or `project_check` set anywhere but as a
module-level `pytestmark`; in an unmarked module, a `_paths` name under a
`cwd=` or after `"-C"`, a `.parent`/`.parents`, a `/ ".."`, a
`dirname()` or a `Path(…).parent` on a `_paths` name, and a read of
`rootpath`, `rootdir`, `invocation_params`, `inipath`, `invocation_dir`,
or the test's own file (`.path` or `.fspath` on `request`, `node` or
`item`); a `_paths` name taken from
another `SPHarness/tests` module; and an unmarked module importing from a marked
one.

**The working directory.** The guard sees paths, not the working
directory: an autouse fixture of `SPHarness/tests/conftest.py` closes that
route. Every test, a project check included, runs with its working
directory set to a fresh empty directory from `tmp_path_factory` (not
`tmp_path`), in no git repository, restored after the test.
So a test with no explicit `cwd` (a subprocess, `git` without `-C`)
reads no checkout: a test whose code finds its repository from the
process's working directory moves into a sample first. The fixture has
function scope: module code, collection, and fixtures of session,
package, module or class scope run before it, in the invocation's
working directory: the root of the tree in `--quick`, in `--commit` and
in the second run of `--harness-tests` and `--full`, but the copy of
`SPHarness/` alone, in no git repository, in their first run.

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
sees by default is a sample project, `SPHarness/tests/_sample.py`: prefix
`SMP`, base `trunk`, its own paths (`SAMPLE_PATHS`), its product in
`src/sample/`. The conftest makes the
in-process `task_names.names` answer the sample's names,
`task_base.setting` answer `trunk` and `project_settings.paths` answer
the sample's paths for every tree, with no file read and no git
command; a test marked `real_task_names`, `real_task_base` or
`real_paths` reads the settings of the repository it is given instead. A test whose code needs
a real repository builds one with `make_sample` or the `sample` fixture:
a bare origin on `trunk`, its clone (the main checkout), the sample's
settings tracked, and git isolated from the developer's configuration
in the process environment too. `make_repo` (`SPHarness/tests/_gitrepo.py`),
the repository of the worktree-script tests, builds on it. Its bricks,
`SAMPLE_BRICKS`, are plain `sh`. A harness
script a test runs as a subprocess reads the settings of the repository
it runs in, so it runs in a sample (or a worktree of one), unless its
subject is the settings themselves or it reads no project. Expected names come from `SAMPLE_NAMES`,
so a script that writes another prefix or `main` where it should read the
settings fails a test. The leak checks look for the
sample's prefix, through `leaked_prefixes` of
`SPHarness/tests/test_task_names.py`.

**The project's values.** The harness names no path, prefix nor
word of a project, and its tests take those of the sample. A word of the
project in a test module, marked or not, fails the check of the project's
traces (below).

**The chain.** `SPHarness/tests/test_chain.py` runs the scripts one after
the other, with GitHub and `claude` replaced by fakes. It starts from an
empty repository that holds this harness and nothing else: the check says
what is missing, the sync runs, the test writes what the check asks for,
then a task goes from setup to finish.

## The harness's own checks

`python SPHarness/scripts/verify.py --harness-checks` is all that checks the
harness's own code, in its repository as in a project:

1. ruff (lint), ruff (format, which changes nothing) and mypy, on
   `SPHarness/`, the three whatever the first gives. Their settings are the
   harness's, `SPHarness/ruff.toml` and `SPHarness/mypy.ini`. Ruff takes the
   settings closest to a file: a project whose own checks run ruff on
   `SPHarness/` gets these too. Ruff's cache is beside `SPHarness/`, never
   inside;
2. when the three pass, what `--harness-tests` does.

It needs the two tools in the harness's environment. Without one, it runs
nothing and exits 2, with the command that installs them:
`python3 SPHarness/scripts/harness_env.py --setup --lint`. It exits 0 when all
passed, 1 when something failed, 2 when it could not run.

When the harness is a submodule, the project checks are its only tests here:
the last line, after the verdict, says that the harness's own tests were not
run, and gives the command that runs them there,
`python SPHarness/scripts/verify.py --quick SPHarness/tests`.

In the harness's own repository, CI runs it on every pull request and on a
push to its `main` (`SPHarness/.github/workflows/checks.yml`): the checkout
goes in `SPHarness`, then the setup with `--lint`, then this command. A project
never runs that workflow: GitHub reads only the ones at the root of a
repository.

## CI

`.github/workflows/sph-harness.yml` is the harness's workflow in a
project. It runs on every PR, whatever its base (a task may be based on another
branch than `main`), with no `branches` or path filter and no `if:` on a
job, since a skipped check would read as passing. Every line of its
`run:` steps is the harness's setup (`harness_env.py --setup`), a call
of `verify.py` or `check_project.py`: it calls no script of the project's and
installs none of the project's requirements. Both jobs set up the
harness's Python from `SPHarness/scripts/.python-version` and build `.sph/venv`
with the same command as a developer. Both checkouts ask for the
submodules: the harness may be one.

- `SPH Lane Check`: `verify.py --lane-check`, on the bare interpreter, then
  the setup — after the step that holds the token, so no package has it
  in reach — then `verify.py --doc-drift`, each of the two with `--branch`
  (CI's checkout is detached), then `check_project.py`, whatever the steps
  before gave: a forgotten `sync_project.py` fails there
  ([install.md](install.md)). It has no token either, so it skips the
  labels on GitHub; its own job, the one that fetches the
  full history and holds `issues: read`;
- `SPH Harness tests`: the setup, then `verify.py --harness-tests`, the
  two runs: the harness's tests alone, held to their coverage floor, then
  the project checks (the second alone for a submodule); its
  pip cache is keyed on `SPHarness/scripts/requirements.txt`.

Its checks are not required by branch protection: they block through
the finish, which merges a PR only once every check of the PR
passed. A merge by hand on GitHub can merge a PR whose harness
checks fail.

The project's checks are its own workflow's, described with the required
status check in `docs/project/quality-gate.md`, when the project has one.

## The project's traces

The pipeline holds nothing that is true of one project only.
`SPHarness/scripts/project_traces.py` keeps it so: it looks for the
project's traces in the pipeline's files, the terms of the setting
`project_terms` and the prefix of the task names
([settings.md](settings.md)), a task's number `<prefix>-<digits>`
included. Any trace fails: nothing tolerates one. The pipeline's files
are five parts, found on disk, untracked files included:
`SPHarness/**/*.py`, `SPHarness/**/*.j2`, `SPHarness/**/*.sh`,
`SPHarness/**/*.md` and `SPHarness/install/**`, every file of it: the
originals of what the harness writes in a project. Below a part's
directory, a name that starts with `.` is skipped. The
project's pages, `docs/project/`, are outside them.

`python SPHarness/scripts/project_traces.py` (`--json` for one object)
exits 0 when no file holds a trace, 1 when one does, each such file
printed with its count and its lines. Exit 2 is a stop,
`{"error", "detail"}`: settings or a `--root` that cannot be used, a
pipeline file or directory that cannot be read. It reads the settings
from the tree it checks (`--root`, by default its own repository), so a
change that adds a term is checked with its own files.

It runs as the project check
`SPHarness/tests/test_project_traces_project.py`: in CI's
`SPH Harness tests` job, which blocks through the finish, and in the
harness's change-set run whenever a Python file of `SPHarness/scripts`
or `SPHarness/tests` changes (a non-Python file of the harness runs all
of `SPHarness/tests`).

## No past task

No file of the harness cites a task, or a finding, a decision or a
criterion of one ([rules.md](rules.md), "Sources of truth").
`SPHarness/tests/test_no_past_task.py` keeps it so. It knows an id by its
shape, with no setting of a project, so it runs in the harness alone, on
the originals of what it writes in a project too. A failure names each citation,
`<path>:<line>: <what was found>`: say why, in words, instead.

- **In prose** — comments, docstrings, pages, templates — any id is
  refused, an example too: one to five capitals and digits and a number,
  with or without a `-`; `#` and a number; "fix", "PR" or "§" and a
  number, on the next line too. Prose writes the placeholder (`F-<NNN>`, `AC-<n>`,
  `<prefix>-<N>`) or says it in words ("the second finding"). A tool's
  directive (`noqa: …`) is not read.
- **In code** — the other strings, JSON, and the names of functions,
  classes and constants — only what is certainly a citation is: two
  to sixteen capitals and digits, the first a capital, `-` and a number;
  "fix", `#` and a number; in the
  name of a function or a class, `fix` and two digits, or one or two
  letters and a number between underscores; a constant that starts with
  two capitals or more and a number, leading underscores aside. The ids of a test's data (`F-<NNN>`, `C-<n>`,
  `#<N>`) pass.
- **What passes** — the prefixes that the tests invent
  (`INVENTED_PREFIXES`); the ids that an agent shows as examples, by file
  (`EXAMPLES`: an entry that its file no longer holds fails); the words
  that look like an id and are none, `TECHNICAL_WORDS`. A word refused by
  mistake, a norm or a model's name, is added to that set, in one line.

## Raw `pytest`

A harness test is debugged with raw `pytest` on one node id,
`.sph/venv/bin/python -m pytest <file>::<test>
--confcutdir=SPHarness/tests`: it shows the whole traceback. Anything
wider goes through `verify.py` (`--quick`, or
`--harness-tests` for all of `SPHarness/tests`). The project's rule for
its own tests is in its page.

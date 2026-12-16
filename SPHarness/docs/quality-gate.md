# The quality gate in detail

Read this when a gate run fails in a way its output does not explain, or
before changing the gate or CI. This page describes the contract between
the harness and the project's checks and tests, the harness's environment, and the
harness's own checks: the lane check, doc drift, the harness tests, the
harness's CI workflow and the ratchet. The project's gate — its runs,
its own CI workflow — is described in the project's pages:
[docs/project/rules.md](../../docs/project/rules.md) "The quality
gate" and, when the project has one, `docs/project/quality-gate.md`. The rules every phase follows are in [rules.md](rules.md)
and [docs/project/rules.md](../../docs/project/rules.md) "The quality
gate";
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
| `--full` | `verify.sh check`, `verify.sh test-all`, then all the harness's tests, measured | the user, or an agent on the user's request |
| `--after-merge <worktree>` | `after_merge.sh`; its output and nothing else | `finish_task.py`, in the main checkout after a merge |
| `--lane-check`, `--doc-drift` | one harness check alone, on the committed change set | CI's `SPH Lane Check` job |
| `--harness-tests` | all the harness's tests, measured and held to their coverage floor | CI's `SPH Harness tests` job; a project's release |

A path of `--quick` inside `SPHarness/tests` is the harness's. A directory
that holds it goes to the harness, and also to the project unless it is
inside `SPHarness/`: `.` goes to both, `SPHarness` to the harness. Another
spelling of these paths (a link, another letter case) is recognized.

Where each check lives:

| The harness's (`SPHarness/scripts/`) | The project's (behind its bricks) |
|---|---|
| the order of the checks, the stop before the tests and the verdict (`verify.py`); the lane check (`lane_check.py`) and doc drift (`check_doc_drift.py`); every run of the harness tests, their selection (`harness_select.py`) and their coverage; the gate's base, its fetch and the change set (`change_set.py`); the ratchet and the guards, which are harness tests | lint, types, the project's tests and their coverage, its CI workflow, what it does after a merge |

The dependency goes one way: the harness calls the project. No file of the
project imports or starts a file of the harness — but for a release
workflow, which may run the harness's own tests — and no module of the
harness imports one of the project's
(`SPHarness/tests/test_verify_project.py`).

### The verdict

Of `--quick`, `--commit` and `--full`:

- A lane check, doc drift or `check` that fails, or could not run, stops
  the run before any test. From the tests on, nothing stops the rest.
- The last line, on stderr, is `[verify] PASS` or
  `[verify] FAIL (<what failed>)`: each of `lane check`, `doc drift`,
  `check`, `test`, `test-impacted`, `test-all` and `harness tests` that
  did not pass, followed by ` could not run` when it could not. A run that
  stopped early adds `; no test was run`.
- When a project's test run failed, the line before says how to rerun:
  `python SPHarness/scripts/verify.py --quick <paths>`.
- The exit code is 0 when all passed, 1 when something failed, 2 when
  something could not run and nothing failed. The harness's tests could
  not run only without the harness's environment or with a floor that
  cannot be read; any other red run is a failure.

## The harness's environment

The harness declares its own dependencies and its own Python (QS-589);
the project's environment is the project's.

- **Its dependencies** — `SPHarness/scripts/requirements.txt`, each pinned:
  `jinja2` and `pyyaml`, which its scripts import; `pytest`,
  `pytest-xdist` and `pytest-cov`, which its tests need
  (`SPHarness/pytest.ini` passes `--cov-report`, which pytest refuses
  without `pytest-cov`). Its minimum Python is written once,
  `SPHarness/scripts/.python-version`: the setup reads it, and CI passes it to
  `actions/setup-python`.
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
  does not tell a stale environment from a fresh one). It refuses, exit 1
  and one `error:` line, an interpreter older than `.python-version`, a
  tree whose main checkout git cannot name, a worktree whose `.sph/venv`
  is not that link, and a failed `venv` or `pip`. Run it once per
  machine, and in a worktree made before the environment existed.
- **What runs on it** — the hooks of `.claude/settings.json` (the archive
  guard, [harness.md](harness.md)); the doc-drift checker and the
  harness tests' runs that `verify.py` starts; the finish's and the
  release's render of main's agents, and the finish's `verify.py --after-merge`, on the main checkout's
  environment. A brick never does: it starts in the caller's environment
  without the harness's (`SPHarness/scripts/bricks.py`). Every other script of `SPHarness/scripts/` uses the standard
  library only and runs on the `python` the agent calls.
- **The re-run** — the scripts that import a package (`check_doc_drift.py`
  needs `yaml`; `render_agents.py`, and `next_step.py` and
  `setup_task.py`, which render in-process, need `jinja2`), started on an
  interpreter that cannot import it, re-run themselves on their tree's
  harness interpreter with the same arguments, before anything else.
- **A missing environment is said**, never skipped in silence: one line,
  the same from every caller,
  `the harness's environment is missing: <path> — run: python3 SPHarness/scripts/harness_env.py --setup`.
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

**The gate's base** (QS-540) is the harness's
(`SPHarness/scripts/change_set.py`), which the lane check, doc drift, the
bricks and the selection of the harness's tests share; it is resolved
once per process: `$GITHUB_BASE_REF` when it is set and not empty (CI, on
a PR: the PR's base); else, on a task branch, the `base:<branch>` label of
its issue (read once per process, shared with the lane check); else the
project's setting `base_branch` ([settings.md](settings.md)) — on a branch
that is no task's, for an issue with no `base:` label, or, with a
warning line, when the issue's labels cannot be read or hold two or an
invalid `base:` label; else, with a warning line, when the setting
cannot be read, `main`.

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
code (`SPHarness/scripts/`), which leaves for other projects. They run in
their own pytest invocation, which names `SPHarness/tests` with
`--confcutdir=SPHarness/tests`: pytest loads a conftest only from there
down, so never the project's (`tests/conftest.py`, which imports the
product and its framework, is in another tree; one at the repository's
root would be above this one). It names the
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
  the root of the tree, on the tree's harness interpreter, with the
  environment variables it received: `<python> -m pytest <paths>
  -c SPHarness/pytest.ini --rootdir=. --confcutdir=SPHarness/tests
  -n auto`. A failed run ends on the line that says how to rerun the failing ones
  (`verify.py --quick <their node ids>`) and debug one
  (`.sph/venv/bin/python -m pytest <node id>
  --confcutdir=SPHarness/tests`). Three selections:
  - all of `SPHarness/tests`, measured ("The measured run" below):
    `--harness-tests`, whose exit code is pytest's, and `--full`;
  - the named paths, not measured: `--quick`;
  - the tests the change set calls for (below), not measured: `--commit`.
    The first line says what runs and why: `[harness] SKIP (…)` on a change
    set the tests do not read; `[harness] running all of SPHarness/tests (…)`;
    or `[harness] running <modules> (…)`.
- **The selection** — `SPHarness/scripts/harness_select.py`, static, with no
  testmon (QS-590 D2): it reads `SPHarness/scripts` and `SPHarness/tests` with `ast`.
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
    either, the ratchet (below); for a changed code doc, the modules that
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
  `.sph/coverage/`, which git ignores, apart from a project's own
  coverage data. After a green run, `verify.py` reads the total at four
  decimals, rounds it down to two, and holds it to the floor
  `[harness] floor` of that file, which neither coverage nor pytest-cov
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
  figure: 100 % is not a goal of its own (QS-590 D3).
- **One test, to debug it** — raw `pytest` takes one node id only, on the
  harness's interpreter:
  `.sph/venv/bin/python -m pytest <node id> --confcutdir=SPHarness/tests`.
  Without `-c`, pytest finds `SPHarness/pytest.ini` by itself, the closest
  one above the test. On the project's environment the test would fail at
  its setup: that environment's plugins need options of the project's
  `pytest.ini`, which is not read.

**`project_check`.** A test that reads this installation of the harness
— a file of the real repository outside `SPHarness/scripts/` and
`SPHarness/tests/` (`SPHarness/docs/`, `.claude/`, `docs/`, `.github/`,
`CLAUDE.md`, `pytest.ini`, the shipped `.sph/settings.json`, the real
checkout's git directory) — carries the marker `project_check`,
as a module-level `pytestmark`. A test that reads the harness's code, or
renders the templates itself, is a harness test and stays unmarked. A
module that mixes both is split: its installation tests live in a
`<module>_project.py` sibling, which may import from its unmarked twin,
never the reverse. The marker selects the tests that read this
installation; they run with the rest of the harness tests.

`SPHarness/tests/_paths.py` is the one module under `SPHarness/tests` that computes
the repository root: `HARNESS_SCRIPTS`, `AGENT_TEMPLATES`,
`WORKTREE_SETUP` and `HARNESS_TESTS` (the harness's code and tests),
`harness_relative()`, and `PROJECT_ROOT` (this installation). The guard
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
sees by default is a sample project, `SPHarness/tests/_sample.py`: prefix
`SMP`, base `trunk`, product `src/sample/`. The conftest makes the
in-process `task_names.names` answer the sample's names and
`task_base.setting` answer `trunk`, with no file read and no git
command; a test marked `real_task_names` or `real_task_base` reads the
settings of the repository it is given instead. A test whose code needs
a real repository builds one with `make_sample` or the `sample` fixture:
a bare origin on `trunk`, its clone (the main checkout), the sample's
settings tracked, and git isolated from the developer's configuration
in the process environment too. `make_repo` (`SPHarness/tests/_gitrepo.py`),
the repository of the worktree-script tests, builds on it. Its bricks,
`SAMPLE_BRICKS`, are plain `sh`. A harness
script a test runs as a subprocess reads the settings of the repository
it runs in, so it runs in a sample (or a worktree of one), unless its
subject is the settings themselves or it reads no project. Expected names come from `SAMPLE_NAMES`,
so a script that writes the harness's default prefix or `main` where it
should read the settings fails a test (the proof, below, shows it for
the default prefix). The leak checks look for the
sample's prefix and for the default prefix (`task_names.PROJECT_PREFIX`),
through `leaked_prefixes` of `SPHarness/tests/test_task_names.py`.

One script hard-codes this installation's product: the product list
of `targets.py`, which `check_doc_drift.py` reads. The rest of this
installation's own work is behind its bricks
([project-scripts.md](project-scripts.md)), outside the harness. A test of a script's logic over that list
requests the `sample_product` fixture (`SPHarness/tests/conftest.py`, not autouse), which
gives the script the sample's product, `src/sample/`, until the test
ends, and does nothing in a test marked `default_prefix_values`. A
test that runs a script as a subprocess, which no patch reaches, reads
the value from the script when it needs a product path. Outside the
marked tests, no module of `SPHarness/tests/` writes a product path or name.

**`default_prefix_values`.** A test, a parametrize case or a module
whose subject is a value the harness hard-codes for this installation,
and that writes it as a literal, carries this marker: the harness's
default prefix, a name that holds it, or the product value above; and the tests of
this installation's own steps (`SPHarness/tests/test_project_steps_project.py`,
which also carries `project_check`: it runs the real files). It goes on
the function, on the case (`pytest.param(…, marks=…)`) or as a
module-level `pytestmark`. Each product value keeps one marked test
that runs the script's logic on the real value, unpatched. A test that only
reads `task_names.PROJECT_PREFIX`, or a script's value, to compare
with it or to look for its leak, stays unmarked.

**The literal guard.** `SPHarness/tests/test_literal_guard.py` keeps it so:
it reads every `*.py` module under `SPHarness/tests` line by line and fails,
naming each `<path>:<line>`, on a line outside an exempt region that
writes the default prefix (`task_names.PROJECT_PREFIX`, case-sensitive,
where no ASCII letter or digit touches it) or one of the three product
terms of its `_TERMS` (in any ASCII case, as the ratchet matches a
term). A past-task reference `<prefix>-<digits>` that stands alone is
history: it is taken out of the line first. The harness's environment
variables (`SPH_SESSIONS_DIR` and the tests' fakes) hold no default
prefix. The exempt regions are
found with `ast`, in a test module (`test_*.py`) only: the whole module
when its module-level `pytestmark` holds `default_prefix_values` or
`project_check`; a function marked `default_prefix_values`, from its
first decorator to its last line; a `pytest.param(…)` whose `marks=`
holds it. A helper (`_*.py`, `conftest.py`, `__init__.py`) serves
marked and unmarked tests alike, so nothing it declares exempts it:
only the past-task references are allowed there. The ratchet cannot do
this work: it does not see the markers, so `SPHarness/tests` never reaches 0 there and a
marked test looks like an unmarked one. The guard module itself is
marked `default_prefix_values` and writes each term once.

**The proof.** `SPHarness/tests/test_default_prefix_proof_project.py` shows
that the tests catch the defect they exist for. For each of six parts —
task names, setup, the worktree script, finish, the review ledger,
sessions — it copies the harness (its scripts, its tests, its package's
`__init__.py` and its `pytest.ini`) into a temporary directory,
changes one script of the copy to write `task_names.PROJECT_PREFIX`
where it reads the settings, and runs the part's test modules in a
nested pytest that stops at the first failure (`-x`): at least one test
must fail. That test then runs on an unchanged copy, where it must
pass, so the failure comes from the change. A change whose anchor is no
longer in the script fails the case, naming the anchor. The module is
marked `project_check` (it copies `SPHarness/pytest.ini`), and the nested runs
drop the gate's pytest options and coverage hooks from their
environment. CI's `SPH Harness tests` job runs it on every PR.

**The chain.** `SPHarness/tests/test_chain.py` runs the scripts one after
the other, from setup to finish, on a sample project that holds this
harness and no file of this installation's, with GitHub and `claude`
replaced by fakes.

## CI

`.github/workflows/sph-harness.yml` is the harness's workflow. It runs on
every PR, whatever its base (QS-540: a task may be based on another
branch than `main`), with no `branches` or path filter and no `if:` on a
job, since a skipped check would read as passing. Every line of its
`run:` steps is the harness's setup (`harness_env.py --setup`) or a call
of `verify.py`: it calls no script of the project's (QS-582 D4) and
installs none of the project's requirements. Both jobs set up the
harness's Python from `SPHarness/scripts/.python-version` and build `.sph/venv`
with the same command as a developer (QS-589).

- `SPH Lane Check`: `verify.py --lane-check`, on the bare interpreter, then
  the setup — after the step that holds the token, so no package has it
  in reach — then `verify.py --doc-drift`, each check with `--branch`
  (CI's checkout is detached); its own job, the one that fetches the
  full history and holds `issues: read`;
- `SPH Harness tests`: the setup, then `verify.py --harness-tests`, the
  measured run: it fails when the figure leaves its floor's band; its
  pip cache is keyed on `SPHarness/scripts/requirements.txt`.

Its checks are not required by branch protection: they block through
the finish, which merges a PR only once every check of the PR passed
(QS-582 D3). A merge by hand on GitHub can merge a PR whose harness
checks fail.

The project's checks are its own workflow's, here
`.github/workflows/pr-quality.yml`, described with the required status
check in `docs/project/quality-gate.md`, when the project has one.

## The ratchet on the project's traces

The pipeline is being separated from the project it was built in.
`SPHarness/scripts/project_traces.py` counts, file by file, the project's
traces in the pipeline's files: the terms of the setting
`project_terms` and the prefix of the task names
([settings.md](settings.md)), a past-task reference
`<prefix>-<digits>` set apart (counted, not a trace). The pipeline's
files are five parts, found on disk, untracked files included:
`SPHarness/**/*.py`, `SPHarness/**/*.j2`, `SPHarness/**/*.sh`,
`SPHarness/**/*.md` and `.claude/commands/sph-*.md`; below a part's
directory, a name that starts with `.` is skipped. The project's pages,
`docs/project/`, are outside them.

The baseline `.sph/traces-baseline.json` maps each traced file to its
count. A file's count may go down, never up, and no other file may hold
a trace:

- **The check** — `python SPHarness/scripts/project_traces.py` (`--json` for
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
  `SPHarness/tests/test_project_traces_project.py::test_the_pipeline_is_within_its_baseline`:
  in CI's `SPH Harness tests` job, which blocks through the finish, and in
  the harness's change-set run whenever a Python file of `SPHarness/scripts`
  or `SPHarness/tests` changes (a non-Python file of the harness runs all of
  `SPHarness/tests`).
- **Lowering** — `python SPHarness/scripts/project_traces.py --lower` rewrites
  the baseline with today's counts (files at 0 drop out). It refuses,
  writing nothing and naming the cause, when a count would rise or a new
  file has a trace:
  **a raise is a hand edit** of the baseline, its reason in the commit
  message. Renaming or moving a traced file is one: move
  its entry by hand.
- **Starting or resetting a baseline** — with no baseline file the check
  fails, every traced file listed; `--lower` then writes the file from
  today's counts (creating `.sph/`). To reset one (after a change to
  `project_terms`, say), delete it and run `--lower`.


## Raw `pytest`

A harness test is debugged with raw `pytest` on one node id,
`.sph/venv/bin/python -m pytest <file>::<test>
--confcutdir=SPHarness/tests`: it shows the whole traceback. Anything
wider goes through `verify.py` (`--quick`, or
`--harness-tests` for all of `SPHarness/tests`). The project's rule for
its own tests is in its page.

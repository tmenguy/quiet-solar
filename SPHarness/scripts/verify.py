#!/usr/bin/env python3
"""The harness's one entry point to verify a tree: the project's checks and tests, then the harness's own.

The agents, the harness's scripts and CI call this script, never the
project's own gate. The project's part is one brick, ``verify.sh`` of
``scripts/project/`` (``bricks.py``; its interface:
``SPHarness/docs/project-scripts.md``), read from the tree this script checks —
the repository of its own checkout, a worktree or the main checkout — so
that a change of the brick is checked with the brick itself, locally as in
CI. What is common to every project is here: the order of the checks, the
stop before the tests, the harness's own tests and the verdict.

Usage::

    python SPHarness/scripts/verify.py --quick PATH [PATH ...]
    python SPHarness/scripts/verify.py --commit
    python SPHarness/scripts/verify.py --full
    python SPHarness/scripts/verify.py --after-merge WORKTREE
    python SPHarness/scripts/verify.py --lane-check [--branch B]
    python SPHarness/scripts/verify.py --doc-drift [--branch B]
    python SPHarness/scripts/verify.py --harness-tests
    python SPHarness/scripts/verify.py --harness-checks

Modes, exactly one per call:

- ``--quick PATH…`` — the named tests, while iterating on them: ``verify.sh
  test`` on the project's paths, then the harness's tests on its own; a side
  with no path starts nothing. A path inside ``SPHarness/tests`` is the
  harness's; a directory that holds it goes to the harness, and also to the
  project unless it is inside ``SPHarness/``.
- ``--commit`` — the pre-commit run, on the change set with the untracked
  files, computed once after a fetch of the base
  (``change_set.fetched_changes``): the lane check (``lane_check.py``), doc
  drift (``check_doc_drift.py``; skipped, with a ``SKIP`` line, when the
  change set is unknown; failed when the harness's environment is missing),
  ``verify.sh check``, ``verify.sh test-impacted``, then the harness's tests
  the change set calls for (``harness_select``), whose first line says what
  runs and why. The two verbs get the base and the changed paths
  (``bricks.handed``).
- ``--full`` — everything, on the whole tree: ``verify.sh check``,
  ``verify.sh test-all``, then all the harness's tests, in two runs, as
  ``--harness-tests`` makes them.
- ``--after-merge WORKTREE`` — the brick ``after_merge.sh`` with the
  worktree's path, run by the finish in the main checkout after a merge; its
  output and nothing else, and its exit code. No brick: nothing, exit 0.
- ``--lane-check`` and ``--doc-drift`` — one harness check alone, on the
  committed change set, for CI; ``--branch`` names the task branch on CI's
  detached checkout.
- ``--harness-tests`` — all of ``SPHarness/tests``, for CI, in two runs; the
  second runs whatever the first gave, and the exit code is the first one
  that is not 0:

  1. all of them, measured, in a fresh temporary directory that holds a copy
     of the tree's ``SPHarness/`` and nothing else: the harness's tests need
     no project, and the project checks are skipped there. It measures
     ``SPHarness/scripts``, child processes included, with the settings of
     ``SPHarness/scripts/coverage.ini``; when it is green, the total, rounded
     down to two decimals, is held between the floor ``[harness] floor`` of
     that file and 0.5 point above: below, or further above (the floor is
     then raised by hand to the figure the line names), exit 1. The
     directory is removed when the run passed, floor included; else it is
     kept, and the last line says how to rerun a test there;
  2. the project checks alone (``-m project_check``), in the tree, not
     measured.

  A floor that cannot be read, or no harness environment: exit 2, before
  any run. Else its exit code is pytest's.
- ``--harness-checks`` — all that checks the harness's own code, what its
  own CI runs: ruff (lint), ruff (format) and mypy on ``SPHarness/``, with the
  harness's settings (``SPHarness/ruff.toml``, ``SPHarness/mypy.ini``), the
  three whatever the first gives; then, when they all pass,
  ``--harness-tests``. The two tools are in the harness's environment only
  when it was built with ``harness_env.py --setup --lint``: without one of
  them, nothing runs, and the message gives that command. When ``SPHarness/``
  is a submodule, the last line says that the harness's own tests were not
  run, and the command that runs them there.

When ``SPHarness/`` is a submodule (``harness_submodule.py``), its own tests run
in its repository: ``--commit``, ``--full`` and ``--harness-tests`` start the
project checks alone, with no copy and no floor, and say so. ``--quick`` runs
the tests it is given.

The harness's tests run in their own pytest run
(``--confcutdir=SPHarness/tests``: the project's conftest never loads; ``-c
SPHarness/pytest.ini``: the harness's own settings, not the project's), with
``-n auto``, in the environment this script received; a failed run ends on
the line that says how to rerun the failing tests. ``--quick`` and
``--commit`` run them in the tree.

**The verdict** of ``--quick``, ``--commit``, ``--full`` and
``--harness-checks``. A lane check, doc drift, ``check`` or check of the
harness's code that fails, or could not run, stops the run before any test;
from the tests on, nothing stops the rest. The last line, on stderr, is
``[verify] PASS`` or ``[verify] FAIL (<what failed>)``; after a failed
project's test run, the line before says how to rerun. Exit code: 0 all
passed, 1 something failed, 2 something could not run and nothing failed. A
project with no ``verify.sh`` could not run: the message names the file.

The doc-drift checker and the harness tests run on the tree's harness
interpreter, ``<tree>/.sph/venv/bin/python`` (``harness_env.py``): with none,
``--doc-drift`` and ``--harness-tests`` print the missing-environment message
and exit 2. ``--lane-check`` needs no package and runs on the
running interpreter.

Standard library only, with its siblings: CI's lane-check job runs it on a
bare interpreter.
"""

from __future__ import annotations

import argparse
import configparser
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from decimal import ROUND_DOWN, Decimal, InvalidOperation
from pathlib import Path

import bricks  # type: ignore[import-not-found]
import change_set  # type: ignore[import-not-found]
import gate_helpers  # type: ignore[import-not-found]
import harness_env  # type: ignore[import-not-found]
import harness_select  # type: ignore[import-not-found]
import harness_submodule  # type: ignore[import-not-found]
import lane_check  # type: ignore[import-not-found]
import project_settings  # type: ignore[import-not-found]

HARNESS_DIR = Path(__file__).resolve().parent
REPO_ROOT = HARNESS_DIR.parents[1]
CHECKER = HARNESS_DIR / "check_doc_drift.py"


# The harness's tests run without the project's conftest: pytest loads one only from `--confcutdir` down.
HARNESS_TESTS = gate_helpers.HARNESS_TESTS
HARNESS_CONFCUTDIR = gate_helpers.HARNESS_CONFCUTDIR
HARNESS_SETTINGS = gate_helpers.HARNESS_SETTINGS
HARNESS_RERUN = f"[harness] {gate_helpers.HARNESS_RERUN_HINT}"
# The flags of a run of the project checks alone, and what is said when nothing else of the harness is run.
PROJECT_CHECKS = ("-m", "project_check")
CHECKS_ONLY = (
    f"running the project checks only ({harness_submodule.NAME}/ is a submodule: its own tests run in its repository)"
)
# What the measured run measures, its settings and its floor, relative to the checked tree.
HARNESS_CODE = gate_helpers.HARNESS_CODE
COVERAGE_SETTINGS = f"{HARNESS_CODE}/coverage.ini"
# The checks of the harness's code, by name: the arguments of the interpreter, from the directory that holds it.
HARNESS_LINT = {
    "lint": ("-m", "ruff", "check", harness_submodule.NAME),
    "format": ("-m", "ruff", "format", "--check", harness_submodule.NAME),
    "types": ("-m", "mypy", "--config-file", f"{harness_submodule.NAME}/mypy.ini", harness_submodule.NAME),
}
HARNESS_TOOLS = ("ruff", "mypy")
TESTS_NOT_RUN = (
    f"the harness's own tests were not run ({harness_submodule.NAME}/ is a submodule); run them here: "
    f"python SPHarness/scripts/verify.py --quick {HARNESS_TESTS}"
)
# How far above the floor the figure may go before the floor must be raised.
FLOOR_BAND = Decimal("0.5")
_CENTS = Decimal("0.01")
_FLOOR_SHAPE = re.compile(r"\d{1,3}\.\d{2}")

# How to rerun a project's failing tests: through this script, which an agent may run without a prompt.
PROJECT_RERUN = "rerun the failing tests: python SPHarness/scripts/verify.py --quick <paths>"

# How one part of a run ended; the values are the exit codes of a brick and of this script.
PASSED, FAILED, NOT_RUN = 0, 1, 2


class _Stop(Exception):
    """The harness's tests cannot run; the message is the line to print."""


class _Run:
    """The parts of one ``--quick``, ``--commit`` or ``--full`` run, and its verdict."""

    def __init__(self) -> None:
        self.ended: list[tuple[str, int]] = []

    def part(self, name: str, outcome: int) -> bool:
        """Record how the part ``name`` ended; True when it passed."""
        self.ended.append((name, outcome))
        return outcome == PASSED

    def verdict(self, *, stopped: bool = False) -> int:
        """Print the last lines; the exit code. ``stopped``: no test was run."""
        bad = [(name, outcome) for name, outcome in self.ended if outcome != PASSED]
        if not bad:
            change_set.emit("verify", "PASS")
            return PASSED
        if any(name.startswith("test") and outcome == FAILED for name, outcome in bad):
            change_set.emit("verify", PROJECT_RERUN)
        what = ", ".join(name if outcome == FAILED else f"{name} could not run" for name, outcome in bad)
        change_set.emit("verify", f"FAIL ({what}{'; no test was run' if stopped else ''})")
        return FAILED if any(outcome == FAILED for _, outcome in bad) else NOT_RUN


def _project(verb: str, *args: str, variables: Mapping[str, str] | None = None) -> int:
    """Run ``verify.sh <verb> <args>`` of the checked tree: how it ended. Any code but 0 and 2 is a failure."""
    brick = bricks.find(REPO_ROOT, bricks.VERIFY)
    if brick is None:
        where = bricks.path(REPO_ROOT, bricks.VERIFY)
        print(
            f"error: {where} does not exist: the project's checks and tests (SPHarness/docs/project-scripts.md)",
            file=sys.stderr,
        )
        return NOT_RUN
    try:
        code = bricks.run(brick, verb, *args, tree=REPO_ROOT, variables=variables).returncode
    except OSError as exc:
        print(f"error: {brick} could not be started: {exc}", file=sys.stderr)
        return NOT_RUN
    return code if code in (PASSED, NOT_RUN) else FAILED


def _harness(run: Callable[[str], int]) -> int:
    """How ``run``, a run of the harness's tests given its interpreter, ended: not run without the harness's
    environment or with a floor that cannot be read, else passed or failed whatever pytest's code."""
    try:
        return FAILED if run(harness_env.python(REPO_ROOT)) else PASSED
    except (harness_env.Missing, _Stop) as exc:
        print(exc, file=sys.stderr)
        return NOT_RUN


def _doc_drift_cmd(python: str, paths: list[str], branch: str | None) -> list[str]:
    """The doc-drift checker over ``paths``, on the checked tree, run by ``python``, the tree's harness interpreter
    (the checker needs PyYAML); ``branch`` names the task branch whose story may hold ``Doc-OK`` lines (default:
    the current branch)."""
    cmd = [python, str(CHECKER), "--repo-root", str(REPO_ROOT)]
    if branch:
        cmd.extend(["--branch", branch])
    return [*cmd, "--paths", *paths]


def _commit_doc_drift(changes: change_set.Changes | None) -> bool:
    """The pre-commit run's doc drift, on its change set; True when it passes or skips."""
    try:
        python = harness_env.python(REPO_ROOT)
    except harness_env.Missing as exc:
        change_set.emit("doc-drift", str(exc))
        change_set.emit("doc-drift", "FAIL")
        return False
    if changes is None:
        change_set.emit("doc-drift", "SKIP (the change set could not be computed)")
        return True
    result = subprocess.run(
        _doc_drift_cmd(python, changes.paths, None),
        cwd=str(REPO_ROOT),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode == 0:
        change_set.emit("doc-drift", "PASS")
        return True
    for text in (result.stdout, result.stderr):
        for line in text.splitlines():
            change_set.emit("doc-drift", line)
    change_set.emit("doc-drift", "FAIL")
    return False


def commit() -> int:
    """``--commit``: the lane check, doc drift, ``check``, ``test-impacted``, then the harness's tests for the
    change set. One base and one change set for all of them, computed first, after the fetch."""
    changes = change_set.fetched_changes()
    run = _Run()
    with bricks.handed(changes) as variables:
        checked = (
            run.part("lane check", PASSED if lane_check.run(None) == 0 else FAILED)
            and run.part("doc drift", PASSED if _commit_doc_drift(changes) else FAILED)
            and run.part("check", _project("check", variables=variables))
        )
        if not checked:
            return run.verdict(stopped=True)
        run.part("test-impacted", _project("test-impacted", variables=variables))
    selected = _selected(None if changes is None else changes.paths)
    if selected:
        run.part("harness tests", _harness(lambda python: _harness_run(python, selected)))
    return run.verdict()


def full() -> int:
    """``--full``: ``check``, ``test-all``, then all the harness's tests, in their two runs; no change set."""
    run = _Run()
    if not run.part("check", _project("check")):
        return run.verdict(stopped=True)
    run.part("test-all", _project("test-all"))
    run.part("harness tests", _harness(_all_harness_tests))
    return run.verdict()


def quick(paths: list[str]) -> int:
    """``--quick``: the project's paths, then the harness's (:func:`_split`)."""
    project, harness = _split(paths)
    run = _Run()
    if project:
        run.part("test", _project("test", *project))
    if harness:
        run.part("harness tests", _harness(lambda python: _harness_run(python, harness)))
    return run.verdict()


def after_merge(worktree: str) -> int:
    """``--after-merge``: the brick, its output and its exit code as they are; nothing when there is none."""
    brick = bricks.find(REPO_ROOT, bricks.AFTER_MERGE)
    if brick is None:
        return 0
    try:
        return bricks.run(brick, worktree, tree=REPO_ROOT).returncode
    except OSError as exc:
        print(f"error: {brick} could not be started: {exc}", file=sys.stderr)
        return NOT_RUN


def _split(paths: list[str]) -> tuple[list[str], list[str]]:
    """The test paths of ``--quick``, by side: ``(project, harness)``.

    A path inside the harness's tests (a node id by its file, an absolute
    path alike) is the harness's. A directory that holds them goes to the
    harness, as its whole tests directory, and also to the project unless it
    is inside ``SPHarness/``: ``.`` to both, ``SPHarness`` to the harness. Every
    other path is the project's. Each side keeps its order, without repeats.
    """
    tests = REPO_ROOT / HARNESS_TESTS
    project: list[str] = []
    harness: list[str] = []

    def add(side: list[str], path: str) -> None:
        if path not in side:
            side.append(path)

    for raw in paths:
        file_part, sep, node = raw.partition("::")
        absolute = Path(os.path.normpath(REPO_ROOT / file_part))
        canonical = _harness_path_on_disk(absolute)
        # A spelling matched on disk is passed as its canonical path: pytest matches `--ignore` and its conftest
        # cut-off by spelling.
        spelled = raw if canonical is None else f"{canonical}{sep}{node}"
        path = canonical or absolute
        if path.is_relative_to(tests):
            add(harness, spelled)
            continue
        covers = tests.is_relative_to(path)
        if covers:
            add(harness, str(tests) if canonical or Path(file_part).is_absolute() else HARNESS_TESTS)
        if not covers or not path.is_relative_to(tests.parent):
            add(project, spelled)
    return project, harness


def _harness_path_on_disk(absolute: Path) -> Path | None:
    """The canonical path under ``REPO_ROOT`` of another spelling of the harness's tests or of a directory that holds
    them; ``None`` when the spelling already says it, or when ``absolute`` is neither.

    A link, or another letter case on a case-insensitive volume, goes to
    the side of the file it names.
    """
    tests = REPO_ROOT / HARNESS_TESTS
    if absolute.is_relative_to(tests) or tests.is_relative_to(absolute):
        return None
    for directory in tests.parents:
        if directory.is_relative_to(REPO_ROOT) and project_settings.same_file(absolute, directory):
            return directory
    for candidate in (absolute, *absolute.parents):
        if project_settings.same_file(candidate, tests):
            return tests / absolute.relative_to(candidate)
    return None


def doc_drift(branch: str | None) -> int:
    """``--doc-drift``: the checker on the committed change set; it fails when git cannot give the change set."""
    try:
        python = harness_env.python(REPO_ROOT)
    except harness_env.Missing as exc:
        print(exc, file=sys.stderr)
        return 2
    paths = change_set.paths()
    if paths is None:
        print("[doc-drift] FAIL (the change set could not be computed: git failure)", flush=True)
        return 1
    cmd = _doc_drift_cmd(python, paths, branch)
    print(f"[doc-drift] $ {shlex.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False).returncode
    print(f"[doc-drift] {'PASS' if rc == 0 else f'FAIL (exit {rc})'}", flush=True)
    return rc


def _harness_pytest(python: str, directory: Path, paths: list[str], *extra: str) -> int:
    """One pytest run of the harness's tests on ``paths``, from the root ``directory``: pytest's exit code."""
    cmd = [python, "-m", "pytest", *paths, *HARNESS_SETTINGS, HARNESS_CONFCUTDIR, "-n", "auto", *extra]
    print(f"[harness] $ {shlex.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=str(directory), check=False).returncode


def _harness_run(python: str, paths: list[str], *extra: str) -> int:
    """One pytest run of the harness's tests on ``paths``, in the tree; the rerun line on a failure."""
    rc = _harness_pytest(python, REPO_ROOT, paths, *extra)
    if rc:
        print(HARNESS_RERUN, flush=True)
    return rc


def _floor() -> Decimal:
    """The floor ``[harness] floor`` of the checked tree's coverage settings; :class:`_Stop` when it is not usable."""
    path = REPO_ROOT / COVERAGE_SETTINGS
    settings = configparser.ConfigParser()
    try:
        settings.read_string(path.read_text(encoding="utf-8"))
    except (OSError, configparser.Error) as exc:
        raise _Stop(f"error: {path}: the harness's coverage settings cannot be read ({exc})") from None
    raw = settings.get("harness", "floor", fallback=None)
    if raw is None:
        raise _Stop(f"error: {path}: [harness] floor is not set: the coverage of {HARNESS_CODE} the full run holds")
    if not _FLOOR_SHAPE.fullmatch(raw) or Decimal(raw) > 100:
        raise _Stop(f"error: {path}: [harness] floor is not a percentage with two decimals: {raw!r}")
    return Decimal(raw)


def _figure(python: str, directory: Path) -> Decimal | str:
    """The total of the run measured in ``directory``, read at four decimals and rounded down to two; why not, when it
    cannot be read."""
    cmd = [python, "-m", "coverage", "report", f"--rcfile={COVERAGE_SETTINGS}", "--format=total", "--precision=4"]
    result = subprocess.run(
        cmd, cwd=str(directory), capture_output=True, encoding="utf-8", errors="replace", check=False
    )
    text = result.stdout.strip()
    if result.returncode:
        return f"{shlex.join(cmd)} exited {result.returncode}: {result.stderr.strip() or text}"
    try:
        return Decimal(text).quantize(_CENTS, rounding=ROUND_DOWN)
    except InvalidOperation:
        return f"{shlex.join(cmd)} printed {text!r}"


def _all_harness_tests(python: str) -> int:
    """The two runs of all of ``SPHarness/tests``: the harness alone, then the project checks in the tree, whatever the
    first gave. The first exit code that is not 0. Only the second when ``SPHarness/`` is a submodule."""
    if harness_submodule.is_submodule(REPO_ROOT):
        print(f"[harness] {CHECKS_ONLY}", flush=True)
        return _harness_run(python, [HARNESS_TESTS, *PROJECT_CHECKS])
    floor = _floor()
    alone = _alone(python, floor)
    checks = _harness_run(python, [HARNESS_TESTS], *PROJECT_CHECKS)
    return alone or checks


def _alone(python: str, floor: Decimal) -> int:
    """:func:`_measured` in a temporary directory that holds a copy of the tree's ``SPHarness/`` and nothing else. It
    is removed when the run passed; else it is kept, and the last line says how to rerun a test there."""
    directory = Path(tempfile.mkdtemp(prefix="sph-harness-alone-")).resolve()
    harness = (REPO_ROOT / HARNESS_TESTS).parent
    gate_helpers.copy_harness(harness, directory)
    print(f"[harness] in {directory}, a copy of {harness.name}/ alone:", flush=True)
    rc = _measured(python, directory, floor)
    if rc:
        print(f"[harness] {gate_helpers.copy_rerun_hint(str(directory), python)}", flush=True)
    else:
        shutil.rmtree(directory, ignore_errors=True)
    return rc


def _measured(python: str, directory: Path, floor: Decimal) -> int:
    """All of ``SPHarness/tests``, measured, in ``directory``; after a green run, the figure held to ``floor``."""
    measure = (f"--cov={HARNESS_CODE}", f"--cov-config={COVERAGE_SETTINGS}")
    rc = _harness_pytest(python, directory, [HARNESS_TESTS], *measure)
    if rc:
        return rc
    figure = _figure(python, directory)
    if isinstance(figure, str):
        print(f"[harness] FAIL (the coverage total of {HARNESS_CODE} could not be read: {figure})", flush=True)
        return 1
    if figure < floor:
        print(f"[harness] FAIL (coverage of {HARNESS_CODE} {figure} % is below the floor {floor} %)", flush=True)
        return 1
    if figure - floor > FLOOR_BAND:
        print(
            f"[harness] FAIL (coverage of {HARNESS_CODE} {figure} % is more than {FLOOR_BAND} point above the floor "
            f"{floor} %: set floor = {figure} in {COVERAGE_SETTINGS})",
            flush=True,
        )
        return 1
    print(f"[harness] coverage of {HARNESS_CODE}: {figure} % (floor {floor} %)", flush=True)
    return 0


def _selected(paths: list[str] | None) -> list[str]:
    """The harness's tests the change set ``paths`` (``None``: unknown) calls for, as arguments of pytest; it prints
    why."""
    selection = harness_select.select(paths, REPO_ROOT)
    if selection.kind == harness_select.NONE:
        print(f"[harness] SKIP ({selection.reason})", flush=True)
        return []
    if harness_submodule.is_submodule(REPO_ROOT):
        # All of them: the selected modules may hold none, and a run with no test fails.
        print(f"[harness] {CHECKS_ONLY}", flush=True)
        return [HARNESS_TESTS, *PROJECT_CHECKS]
    if selection.kind == harness_select.ALL:
        print(f"[harness] running all of {HARNESS_TESTS} ({selection.reason})", flush=True)
        return [HARNESS_TESTS]
    print(f"[harness] running {' '.join(selection.modules)} ({selection.reason})", flush=True)
    return selection.modules


def harness_tests() -> int:
    """``--harness-tests``: their two runs; pytest's exit code, 1 for the floor, 2 when they cannot run."""
    try:
        return _all_harness_tests(harness_env.python(REPO_ROOT))
    except (harness_env.Missing, _Stop) as exc:
        print(exc, file=sys.stderr)
        return NOT_RUN


def _missing_tools(python: str) -> list[str]:
    """The tools of the harness's checks that ``python``, its interpreter, cannot run."""
    return [
        tool
        for tool in HARNESS_TOOLS
        if subprocess.run([python, "-m", tool, "--version"], capture_output=True, check=False).returncode
    ]


def harness_checks() -> int:
    """``--harness-checks``: lint, format and types of the harness's code, then its tests when they all pass."""
    try:
        python = harness_env.python(REPO_ROOT)
    except harness_env.Missing as exc:
        print(exc, file=sys.stderr)
        return NOT_RUN
    missing = _missing_tools(python)
    if missing:
        print(
            f"error: {' and '.join(missing)} missing from the harness's environment — run: {harness_env.SETUP_LINT}",
            file=sys.stderr,
        )
        return NOT_RUN
    run = _Run()
    for name, args in HARNESS_LINT.items():
        print(f"[harness] $ {shlex.join([python, *args])}", flush=True)
        result = subprocess.run([python, *args], cwd=str(REPO_ROOT), check=False)
        run.part(name, FAILED if result.returncode else PASSED)
    checked = all(outcome == PASSED for _, outcome in run.ended)
    if checked:
        run.part("harness tests", _harness(_all_harness_tests))
    code = run.verdict(stopped=not checked)
    if code != NOT_RUN and harness_submodule.is_submodule(REPO_ROOT):
        change_set.emit("verify", TESTS_NOT_RUN)
    return code


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verify.py",
        description=f"Verify this tree: the project's checks and tests ({bricks.DIRECTORY}/{bricks.VERIFY}), and the "
        "harness's.",
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--quick", nargs="+", metavar="PATH", help="The named test files, directories or node ids.")
    modes.add_argument(
        "--commit",
        action="store_true",
        help="The pre-commit run: the lane check, doc drift, the project's checks, then the tests of the change set.",
    )
    modes.add_argument("--full", action="store_true", help="Every check and every test, on the whole tree.")
    modes.add_argument(
        "--after-merge", metavar="WORKTREE", help="The project's after_merge.sh, in the main checkout after a merge."
    )
    modes.add_argument("--lane-check", action="store_true", help="The lane check alone (CI).")
    modes.add_argument("--doc-drift", action="store_true", help="The doc-drift check on the committed change set (CI).")
    modes.add_argument(
        "--harness-tests",
        action="store_true",
        help="All of SPHarness/tests (CI): in a copy of SPHarness/ alone, measured and held to their floor, then "
        "the project checks in the tree.",
    )
    modes.add_argument(
        "--harness-checks",
        action="store_true",
        help="Ruff and mypy on SPHarness/ with the harness's settings, then --harness-tests when they pass.",
    )
    parser.add_argument(
        "--branch",
        metavar="BRANCH",
        help='The task branch, with --lane-check or --doc-drift on CI\'s detached checkout ("${{ github.head_ref }}").',
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.branch is not None and not (args.lane_check or args.doc_drift):
        parser.error("--branch is only valid with --lane-check or --doc-drift")
    for raw in args.quick or []:
        # An empty path, an absolute one or one with `..` would make a runner test outside the tree.
        if not raw or not (REPO_ROOT / raw).resolve().is_relative_to(REPO_ROOT.resolve()):
            parser.error(f"--quick paths must be inside the tree: {raw!r}")
    if args.lane_check:
        return lane_check.run(args.branch)
    if args.doc_drift:
        return doc_drift(args.branch)
    if args.harness_tests:
        return harness_tests()
    if args.harness_checks:
        return harness_checks()
    if args.commit:
        return commit()
    if args.after_merge is not None:
        return after_merge(args.after_merge)
    if args.full:
        return full()
    return quick(args.quick)


if __name__ == "__main__":
    sys.exit(main())

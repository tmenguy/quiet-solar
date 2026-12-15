#!/usr/bin/env python3
"""The harness's one entry point to verify a tree: the project's commands, behind a contract.

The agents, the harness's scripts and CI call this script, never the
project's own gate. The project names its commands in the setting
``verify`` of its tracked ``.sph/settings.json`` (``project_settings``),
read from the tree this script checks — the repository of its own checkout,
a worktree or the main checkout — so that a change of the commands is
checked with its own commands, locally as in CI.

Usage::

    python SPHarness/scripts/verify.py --quick PATH [PATH ...]
    python SPHarness/scripts/verify.py --commit
    python SPHarness/scripts/verify.py --full
    python SPHarness/scripts/verify.py --after-merge WORKTREE
    python SPHarness/scripts/verify.py --lane-check [--branch B]
    python SPHarness/scripts/verify.py --doc-drift [--branch B]
    python SPHarness/scripts/verify.py --harness-tests [PATH ...]
    python SPHarness/scripts/verify.py --harness-tests --changed

Modes, exactly one per call:

- ``--quick PATH…`` — the command ``quick``, the paths appended: the named
  tests, while iterating on them.
- ``--commit`` — the pre-commit run: the harness's lane check
  (``lane_check.py``), then its doc-drift check (``check_doc_drift.py``) on
  the change set, untracked files included (skipped, with a ``SKIP`` line,
  when the change set cannot be computed; failed, with the missing-environment
  message, when the harness's environment is missing), then the command
  ``commit``. A failed check ends the run before the command, exit 1.
- ``--full`` — the command ``full``: everything the project checks, on the
  whole tree.
- ``--after-merge WORKTREE`` — the command ``after_merge``, the worktree's
  path appended: run by the finish in the main checkout after a merge. No
  ``after_merge``: nothing printed, exit 0.
- ``--lane-check`` and ``--doc-drift`` — one harness check alone, on the
  committed change set, for CI; ``--branch`` names the task branch on CI's
  detached checkout.
- ``--harness-tests`` — the harness's tests in their own pytest run
  (``--confcutdir=SPHarness/tests``: the project's conftest never loads; ``-c
  SPHarness/pytest.ini``: the harness's own settings, not the project's), with
  ``-n auto``: every run of them, the harness's own command, not a setting of
  the project's, run with the environment variables this script received.
  Its exit code is pytest's, and a failed run ends on the line that says how
  to rerun the failing tests. Three selections:

  - no path: all of ``SPHarness/tests``, measured — for CI's ``SPH Harness tests`` job
    and the project's full run. It measures ``SPHarness/scripts``, child processes
    included, with the settings of ``SPHarness/scripts/coverage.ini``; after a green
    run it reads the total, rounded down to two decimals, and holds it
    between the floor ``[harness] floor`` of that file and 0.5 point above:
    below, or further above (the floor is then raised by hand to the figure
    the line names), exit 1. A floor that cannot be read: exit 2, before any
    run;
  - ``PATH…``: the named test files, directories or node ids, each inside
    ``SPHarness/tests``, not measured — the project's quick run hands them over;
  - ``--changed``: the tests the change set calls for (``harness_select``),
    not measured — the project's pre-commit run hands it over. Its first line
    says what it runs and why; a change set the tests do not read runs
    nothing (``SKIP``, exit 0).

The doc-drift checker and the harness tests run on the tree's harness
interpreter, ``<tree>/.sph/venv/bin/python`` (``harness_env.py``): with none,
``--doc-drift`` and ``--harness-tests`` print the missing-environment message
and exit 2 (QS-589 D11). ``--lane-check`` needs no package and runs on the
running interpreter.

A command of the setting ``verify`` gets this script's own directory, absolute,
in the environment variable ``HARNESS_GATE_DIR``: the project's gate uses the
copy of the harness that called it.

A command whose first element is ``python`` runs under the interpreter
running this script; any other runs as given. Commands run from the root
of the tree; their output is streamed and their exit code is this script's
(127 when the executable is missing). Exit 2: a usage error, or a
``verify`` setting that is absent for the mode, is not a list of non-empty
strings, or is set in ``.sph/settings.local.json`` — the message names the
file and the key.

Standard library only, with its siblings: CI's lane-check job runs it on a
bare interpreter.
"""

from __future__ import annotations

import argparse
import configparser
import os
import re
import shlex
import subprocess
import sys
from decimal import ROUND_DOWN, Decimal, InvalidOperation
from pathlib import Path

import change_set  # type: ignore[import-not-found]
import gate_helpers  # type: ignore[import-not-found]
import harness_env  # type: ignore[import-not-found]
import harness_select  # type: ignore[import-not-found]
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
# What the measured run measures, its settings and its floor (QS-590 D7), relative to the checked tree.
HARNESS_CODE = gate_helpers.HARNESS_CODE
COVERAGE_SETTINGS = f"{HARNESS_CODE}/coverage.ini"
# How far above the floor the figure may go before the floor must be raised (QS-590 D4).
FLOOR_BAND = Decimal("0.5")
_CENTS = Decimal("0.01")
_FLOOR_SHAPE = re.compile(r"\d{1,3}\.\d{2}")


# What a command of the setting `verify` learns from the harness that runs it: this directory, absolute.
GATE_DIR_ENV = "HARNESS_GATE_DIR"


class _Stop(Exception):
    """The run cannot start: exit 2, with the message."""


def _command(key: str, *, required: bool = True) -> list[str] | None:
    """The command ``key`` of the setting ``verify`` of the checked tree; ``None`` when absent and not required."""
    try:
        command = project_settings.verify_command(REPO_ROOT, key)
    except project_settings.SettingsError as exc:
        raise _Stop(str(exc)) from None
    if command is None and required:
        tracked = REPO_ROOT / project_settings.SETTINGS_FILES[0]
        raise _Stop(f"{tracked}: verify.{key} is not set: the project's command for this run")
    return command


def _run(command: list[str], *extra: str, **variables: str) -> int:
    """Run ``command``, the project's, with ``extra`` appended from the tree's root, ``python`` as this interpreter;
    its exit code. Its environment is this process's, :data:`GATE_DIR_ENV` and ``variables`` added."""
    argv = [sys.executable, *command[1:]] if command[0] == "python" else list(command)
    env = {**os.environ, GATE_DIR_ENV: str(HARNESS_DIR), **variables}
    try:
        return subprocess.run([*argv, *extra], cwd=str(REPO_ROOT), env=env, check=False).returncode
    except FileNotFoundError as exc:
        print(f"error: {shlex.join(argv)}: {exc}", file=sys.stderr)
        return 127


def _doc_drift_cmd(python: str, paths: list[str], branch: str | None) -> list[str]:
    """The doc-drift checker over ``paths``, on the checked tree, run by ``python``, the tree's harness interpreter
    (the checker needs PyYAML); ``branch`` names the task branch whose story may hold ``Doc-OK`` lines (default:
    the current branch)."""
    cmd = [python, str(CHECKER), "--repo-root", str(REPO_ROOT)]
    if branch:
        cmd.extend(["--branch", branch])
    return [*cmd, "--paths", *paths]


def _commit_doc_drift() -> bool:
    """The pre-commit run's doc drift, on the change set with the untracked files; True when it passes or skips."""
    try:
        python = harness_env.python(REPO_ROOT)
    except harness_env.Missing as exc:
        change_set.emit("doc-drift", str(exc))
        change_set.emit("doc-drift", "FAIL")
        return False
    paths = change_set.paths(untracked=True)
    if paths is None:
        change_set.emit("doc-drift", "SKIP (the change set could not be computed)")
        return True
    result = subprocess.run(
        _doc_drift_cmd(python, paths, None),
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
    """``--commit``: the lane check, doc drift, then the project's ``commit``; a failed check stops the run.

    The command gets the gate's base this process resolved (``change_set.BASE_ENV``): it reads the issue's
    labels, and warns when it cannot, once per run rather than once per process.
    """
    command = _command("commit")
    assert command is not None
    for name, passed in (("lane check", lambda: lane_check.run(None) == 0), ("doc drift", _commit_doc_drift)):
        if not passed():
            change_set.emit("verify", f"FAIL ({name}; the project's commit run was not started)")
            return 1
    return _run(command, **{change_set.BASE_ENV: change_set.gate_base()})


def doc_drift(branch: str | None) -> int:
    """``--doc-drift``: the checker on the committed change set; it fails when git cannot give the change set."""
    try:
        python = harness_env.python(REPO_ROOT)
    except harness_env.Missing as exc:
        print(exc, file=sys.stderr)
        return 2
    paths = change_set.paths(untracked=False)
    if paths is None:
        print("[doc-drift] FAIL (the change set could not be computed: git failure)", flush=True)
        return 1
    cmd = _doc_drift_cmd(python, paths, branch)
    print(f"[doc-drift] $ {shlex.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False).returncode
    print(f"[doc-drift] {'PASS' if rc == 0 else f'FAIL (exit {rc})'}", flush=True)
    return rc


def _harness_run(python: str, paths: list[str], *extra: str) -> int:
    """One pytest run of the harness's tests on ``paths``: pytest's exit code, the rerun line on a failure."""
    cmd = [python, "-m", "pytest", *paths, *HARNESS_SETTINGS, HARNESS_CONFCUTDIR, "-n", "auto", *extra]
    print(f"[harness] $ {shlex.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False).returncode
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
        raise _Stop(f"{path}: the harness's coverage settings cannot be read ({exc})") from None
    raw = settings.get("harness", "floor", fallback=None)
    if raw is None:
        raise _Stop(f"{path}: [harness] floor is not set: the coverage of {HARNESS_CODE} the full run holds")
    if not _FLOOR_SHAPE.fullmatch(raw) or Decimal(raw) > 100:
        raise _Stop(f"{path}: [harness] floor is not a percentage with two decimals: {raw!r}")
    return Decimal(raw)


def _figure(python: str) -> Decimal | str:
    """The measured run's total, read at four decimals and rounded down to two; why not, when it cannot be read."""
    cmd = [python, "-m", "coverage", "report", f"--rcfile={COVERAGE_SETTINGS}", "--format=total", "--precision=4"]
    result = subprocess.run(
        cmd, cwd=str(REPO_ROOT), capture_output=True, encoding="utf-8", errors="replace", check=False
    )
    text = result.stdout.strip()
    if result.returncode:
        return f"{shlex.join(cmd)} exited {result.returncode}: {result.stderr.strip() or text}"
    try:
        return Decimal(text).quantize(_CENTS, rounding=ROUND_DOWN)
    except InvalidOperation:
        return f"{shlex.join(cmd)} printed {text!r}"


def _measured(python: str) -> int:
    """All of ``SPHarness/tests``, measured; after a green run, the figure held to its floor."""
    floor = _floor()
    rc = _harness_run(python, [HARNESS_TESTS], f"--cov={HARNESS_CODE}", f"--cov-config={COVERAGE_SETTINGS}")
    if rc:
        return rc
    figure = _figure(python)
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


def _changed() -> list[str] | None:
    """What the change set's run runs: the paths for pytest, or None when nothing; it prints why."""
    selection = harness_select.select(change_set.paths(untracked=True), REPO_ROOT)
    if selection.kind == harness_select.NONE:
        print(f"[harness] SKIP ({selection.reason})", flush=True)
        return None
    if selection.kind == harness_select.ALL:
        print(f"[harness] running all of {HARNESS_TESTS} ({selection.reason})", flush=True)
        return [HARNESS_TESTS]
    print(f"[harness] running {' '.join(selection.modules)} ({selection.reason})", flush=True)
    return selection.modules


def harness_tests(paths: list[str], changed: bool) -> int:
    """``--harness-tests``: the harness's tests on the tree's harness interpreter — all of them measured, the named
    ``paths``, or the change set's (``changed``); pytest's exit code, the rerun line on a failure."""
    if changed:
        selected = _changed()
        if selected is None:
            return 0
        paths = selected
    try:
        python = harness_env.python(REPO_ROOT)
    except harness_env.Missing as exc:
        print(exc, file=sys.stderr)
        return 2
    return _harness_run(python, paths) if paths else _measured(python)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verify.py", description="Verify this tree with the project's commands (the setting verify)."
    )
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--quick", nargs="+", metavar="PATH", help="The command quick on these test paths.")
    modes.add_argument(
        "--commit", action="store_true", help="The pre-commit run: the lane check, doc drift, then the command commit."
    )
    modes.add_argument("--full", action="store_true", help="The command full: everything, on the whole tree.")
    modes.add_argument(
        "--after-merge", metavar="WORKTREE", help="The command after_merge, in the main checkout after a merge."
    )
    modes.add_argument("--lane-check", action="store_true", help="The lane check alone (CI).")
    modes.add_argument("--doc-drift", action="store_true", help="The doc-drift check on the committed change set (CI).")
    modes.add_argument(
        "--harness-tests",
        nargs="*",
        metavar="PATH",
        help=(
            "The harness's tests in their own run: all of SPHarness/tests, measured (CI, the full run); the named paths "
            "inside SPHarness/tests; or, with --changed, the tests the change set calls for."
        ),
    )
    parser.add_argument(
        "--changed", action="store_true", help="With --harness-tests and no path: the tests the change set calls for."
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
    if args.changed and (args.harness_tests is None or args.harness_tests):
        parser.error("--changed is only valid with --harness-tests and no path")
    if args.quick:
        for raw in args.quick:
            # An empty path, an absolute one or one with `..` would make the project's runner test outside the tree.
            if not raw or not (REPO_ROOT / raw).resolve().is_relative_to(REPO_ROOT.resolve()):
                parser.error(f"--quick paths must be inside the tree: {raw!r}")
    for raw in args.harness_tests or []:
        # Judged by the file a node id names, where it resolves: the harness's run loads no other conftest.
        where = (REPO_ROOT / raw.partition("::")[0]).resolve()
        if not raw or not where.is_relative_to((REPO_ROOT / HARNESS_TESTS).resolve()):
            parser.error(f"--harness-tests paths must be inside {HARNESS_TESTS}: {raw!r}")
    if args.lane_check:
        return lane_check.run(args.branch)
    if args.doc_drift:
        return doc_drift(args.branch)
    try:
        if args.harness_tests is not None:
            return harness_tests(args.harness_tests, args.changed)
        if args.commit:
            return commit()
        if args.after_merge is not None:
            command = _command("after_merge", required=False)
            return 0 if command is None else _run(command, args.after_merge)
        if args.full:
            return _run(_required("full"))
        return _run(_required("quick"), *args.quick)
    except _Stop as stop:
        print(f"error: {stop}", file=sys.stderr)
        return 2


def _required(key: str) -> list[str]:
    command = _command(key)
    assert command is not None
    return command


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""The harness's one entry point to verify a tree: the project's commands, behind a contract.

The agents, the harness's scripts and CI call this script, never the
project's own gate. The project names its commands in the setting
``verify`` of its tracked ``.qs/settings.json`` (``project_settings``),
read from the tree this script checks — the repository of its own checkout,
a worktree or the main checkout — so that a change of the commands is
checked with its own commands, locally as in CI.

Usage::

    python scripts/qs/verify.py --quick PATH [PATH ...]
    python scripts/qs/verify.py --commit
    python scripts/qs/verify.py --full
    python scripts/qs/verify.py --after-merge WORKTREE
    python scripts/qs/verify.py --lane-check [--branch B]
    python scripts/qs/verify.py --doc-drift [--branch B]
    python scripts/qs/verify.py --harness-tests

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
- ``--harness-tests`` — the harness's tests, all of ``tests/qs``, in their own
  pytest run (``--confcutdir=tests/qs``: the project's conftest never loads),
  with ``-n auto``, for CI's ``Harness tests`` job and the project's full run.
  The harness's own command, not a setting of the project's, run with the
  environment variables this script received; its exit code is pytest's, and a
  failure ends on the line that says how to rerun the failing tests.

The doc-drift checker and the harness tests run on the tree's harness
interpreter, ``<tree>/.qs/venv/bin/python`` (``harness_env.py``): with none,
``--doc-drift`` and ``--harness-tests`` print the missing-environment message
and exit 2 (QS-589 D11). ``--lane-check`` needs no package and runs on the
running interpreter.

A command whose first element is ``python`` runs under the interpreter
running this script; any other runs as given. Commands run from the root
of the tree; their output is streamed and their exit code is this script's
(127 when the executable is missing). Exit 2: a usage error, or a
``verify`` setting that is absent for the mode, is not a list of non-empty
strings, or is set in ``.qs/settings.local.json`` — the message names the
file and the key.

Standard library only, with its siblings: CI's lane-check job runs it on a
bare interpreter.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
from pathlib import Path

import change_set  # type: ignore[import-not-found]
import gate_helpers  # type: ignore[import-not-found]
import harness_env  # type: ignore[import-not-found]
import lane_check  # type: ignore[import-not-found]
import project_settings  # type: ignore[import-not-found]

HARNESS_DIR = Path(__file__).resolve().parent
REPO_ROOT = HARNESS_DIR.parents[1]
CHECKER = HARNESS_DIR / "check_doc_drift.py"


# The harness's tests run without the project's conftest: pytest loads one only from `--confcutdir` down.
HARNESS_TESTS = gate_helpers.HARNESS_TESTS
HARNESS_CONFCUTDIR = gate_helpers.HARNESS_CONFCUTDIR
HARNESS_RERUN = (
    "[harness] rerun the failing ones: python scripts/qs/verify.py --quick <their node ids>; "
    f"debug one: pytest <node id> {HARNESS_CONFCUTDIR}"
)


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


def _run(command: list[str], *extra: str, env: dict[str, str] | None = None) -> int:
    """Run ``command`` with ``extra`` appended from the tree's root, ``python`` as this interpreter; its exit code."""
    argv = [sys.executable, *command[1:]] if command[0] == "python" else list(command)
    try:
        return subprocess.run([*argv, *extra], cwd=str(REPO_ROOT), env=env, check=False).returncode
    except FileNotFoundError as exc:
        print(f"error: {shlex.join(argv)}: {exc}", file=sys.stderr)
        return 127


def _doc_drift_cmd(paths: list[str], branch: str | None) -> list[str]:
    """The doc-drift checker over ``paths``, on the checked tree and its harness interpreter (the checker needs
    PyYAML); ``branch`` names the task branch whose story may hold ``Doc-OK`` lines (default: the current branch).
    Raises ``harness_env.Missing`` when the tree has no harness interpreter."""
    cmd = [harness_env.python(REPO_ROOT), str(CHECKER), "--repo-root", str(REPO_ROOT)]
    if branch:
        cmd.extend(["--branch", branch])
    return [*cmd, "--paths", *paths]


def _commit_doc_drift() -> bool:
    """The pre-commit run's doc drift, on the change set with the untracked files; True when it passes or skips."""
    try:
        harness_env.python(REPO_ROOT)
    except harness_env.Missing as exc:
        change_set.emit("doc-drift", str(exc))
        change_set.emit("doc-drift", "FAIL")
        return False
    paths = change_set.paths(untracked=True)
    if paths is None:
        change_set.emit("doc-drift", "SKIP (the change set could not be computed)")
        return True
    result = subprocess.run(
        _doc_drift_cmd(paths, None),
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
    return _run(command, env={**os.environ, change_set.BASE_ENV: change_set.gate_base()})


def doc_drift(branch: str | None) -> int:
    """``--doc-drift``: the checker on the committed change set; it fails when git cannot give the change set."""
    try:
        harness_env.python(REPO_ROOT)
    except harness_env.Missing as exc:
        print(exc, file=sys.stderr)
        return 2
    paths = change_set.paths(untracked=False)
    if paths is None:
        print("[doc-drift] FAIL (the change set could not be computed: git failure)", flush=True)
        return 1
    cmd = _doc_drift_cmd(paths, branch)
    print(f"[doc-drift] $ {shlex.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False).returncode
    print(f"[doc-drift] {'PASS' if rc == 0 else f'FAIL (exit {rc})'}", flush=True)
    return rc


def harness_tests() -> int:
    """``--harness-tests``: all of ``tests/qs`` in their own pytest run, on the tree's harness interpreter; pytest's
    exit code, the rerun line on a failure."""
    try:
        python = harness_env.python(REPO_ROOT)
    except harness_env.Missing as exc:
        print(exc, file=sys.stderr)
        return 2
    cmd = [python, "-m", "pytest", HARNESS_TESTS, HARNESS_CONFCUTDIR, "-n", "auto"]
    print(f"[harness] $ {shlex.join(cmd)}", flush=True)
    rc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False).returncode
    if rc:
        print(HARNESS_RERUN, flush=True)
    return rc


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
        "--harness-tests", action="store_true", help="The harness's tests, all of tests/qs, in their own run (CI)."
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
    if args.quick:
        for raw in args.quick:
            # An empty path, an absolute one or one with `..` would make the project's runner test outside the tree.
            if not raw or not (REPO_ROOT / raw).resolve().is_relative_to(REPO_ROOT.resolve()):
                parser.error(f"--quick paths must be inside the tree: {raw!r}")
    if args.lane_check:
        return lane_check.run(args.branch)
    if args.doc_drift:
        return doc_drift(args.branch)
    if args.harness_tests:
        return harness_tests()
    try:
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

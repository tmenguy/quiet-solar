#!/usr/bin/env python3
"""The project's bricks: the scripts of ``scripts/project/`` the harness calls, and how it starts one.

A project provides what only it knows — its checks and its tests, what a
fresh worktree takes, what follows a merge, how a release writes the
version — as one script each, at a fixed place. What is behind a
brick is the project's: another environment, another language. The whole
interface, for someone who writes the bricks of a project, is
``SPHarness/docs/project-scripts.md``; this module is the one home of the
place, the names and the start:

- :func:`find`: the brick ``name`` of a tree, or ``None`` when it has none.
- :func:`run`: ``bash <brick> <arguments>``, from the root of its tree, in
  :func:`environment`.
- :func:`environment`: the caller's environment without the harness's: a
  brick never runs on the harness's interpreter or packages.
- :func:`handed`: the two variables a brick may get, :data:`BASE` and
  :data:`CHANGED_FILES`, for the time of a ``with`` block.

``SPHarness/scripts/worktree-setup.sh`` starts the worktree brick itself, in the
environment ``setup_task.py`` gives it from here. ``check_project.py``
says which bricks a project has.

Standard library only, with its siblings ``change_set``, ``harness_env``
and ``project_settings``.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path

import change_set  # type: ignore[import-not-found]
import harness_env  # type: ignore[import-not-found]
import project_settings  # type: ignore[import-not-found]

DIRECTORY = "scripts/project"
VERIFY = "verify.sh"
WORKTREE = "worktree.sh"
AFTER_MERGE = "after_merge.sh"
RELEASE = "release.sh"

# The commit to compare with, the merge-base of `HEAD` and the task's base, and the path of the file that lists the
# changed paths. Both are set, or neither: the brick then treats everything as changed.
BASE = "SPH_BASE"
CHANGED_FILES = "SPH_CHANGED_FILES"

_HARNESS = "SPHarness"


def path(tree: str | Path, name: str) -> Path:
    """Where the brick ``name`` of ``tree`` is, whether it exists or not."""
    return Path(tree) / DIRECTORY / name


def find(tree: str | Path, name: str) -> Path | None:
    """The brick ``name`` of ``tree``; ``None`` when the project has none. What is there but is no file (a directory,
    a dangling link) is given: started, it fails and says why."""
    brick = path(tree, name)
    return brick if os.path.lexists(brick) else None


def run(
    brick: Path,
    *args: str,
    tree: str | Path,
    variables: Mapping[str, str] | None = None,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    """``bash <brick> <args>`` from the root of ``tree``, in its :func:`environment` with ``variables`` added.

    Its output is shown as it is, or captured (``capture``; undecodable
    bytes replaced). The exit code is the caller's to read: 0 passed, 1
    failed, 2 could not run, any other failed. Raises ``OSError`` when
    ``bash`` cannot be started.
    """
    sys.stdout.flush()
    return subprocess.run(
        ["bash", str(brick), *args],
        cwd=str(tree),
        env={**environment(tree), **(variables or {})},
        capture_output=capture,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def environment(tree: str | Path) -> dict[str, str]:
    """This process's environment without the harness's, for a brick of ``tree``.

    The ``bin`` of the harness's environment leaves ``PATH``, and
    ``VIRTUAL_ENV`` leaves when it is that environment; the entries of
    ``PYTHONPATH`` inside ``SPHarness/`` or that environment leave, and the
    variable with them when none is left; so do the two variables of
    :func:`handed` that the caller inherited. The harness's environment and
    code are those of ``tree`` and of the checkout this module is in.
    A relative entry counts from ``tree``.
    """
    root = Path(tree)
    trees = (root, harness_env.TREE)
    venvs = [each / harness_env.VENV for each in trees]
    env = {key: value for key, value in os.environ.items() if key not in (BASE, CHANGED_FILES)}

    def keep(variable: str, dropped: list[Path], inside: bool) -> None:
        if variable not in env:
            return
        entries = env[variable].split(os.pathsep)
        kept = [entry for entry in entries if not any(_is(root / entry, where, inside) for where in dropped)]
        if kept:
            env[variable] = os.pathsep.join(kept)
        else:
            del env[variable]

    keep("PATH", [venv / "bin" for venv in venvs], inside=False)
    keep("VIRTUAL_ENV", venvs, inside=False)
    keep("PYTHONPATH", [*(each / _HARNESS for each in trees), *venvs], inside=True)
    return env


def _is(path: Path, where: Path, inside: bool) -> bool:
    """``path`` is the directory ``where``, or (``inside``) is in it; links followed, another spelling recognized."""
    resolved = path.resolve()
    candidates = (resolved, *resolved.parents) if inside else (resolved,)
    # The second form is for a place that is not there: an environment not built.
    return any(project_settings.same_file(each, where) or each == where.resolve() for each in candidates)


@contextlib.contextmanager
def handed(changes: change_set.Changes | None) -> Iterator[dict[str, str]]:
    """The variables that tell a brick what changed, while the block runs; none when the change set is unknown.

    :data:`BASE` is the merge-base. :data:`CHANGED_FILES` is a UTF-8 file of
    one path per line, empty when nothing changed, deleted at the end. A
    path that holds a newline cannot be written so: no variable then, and
    everything counts as changed.
    """
    if changes is None or any("\n" in changed for changed in changes.paths):
        yield {}
        return
    with tempfile.TemporaryDirectory(prefix="sph-changes-") as directory:
        listing = Path(directory) / "changed-files"
        listing.write_bytes("".join(f"{changed}\n" for changed in changes.paths).encode("utf-8"))
        yield {BASE: changes.base, CHANGED_FILES: str(listing)}

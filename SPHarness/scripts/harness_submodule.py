"""What a tree's ``SPHarness/`` is, a plain directory or a git submodule, and what a submodule calls for.

A project may hold the harness as a submodule, its own repository at the same
place. Git then treats it apart: a merge moves the commit that the project
records, not the files; the project's status shows the files changed inside,
and a commit made there until the project records it, but never a stash; and
the removal of a worktree deletes them. The scripts of the pipeline ask this
module.

The index says which case it is: ``SPHarness`` recorded with the mode of a
submodule. It answers even when the directory is empty.

- :func:`is_submodule`, :func:`recorded` and :func:`checked_out`: which case,
  and which commit is recorded, and is there;
- :func:`unpublished`: how many commits only this tree holds, and
  :func:`describe`, the words for them;
- :func:`update`: bring the files to the recorded commit, in the main
  checkout, also over what a plain directory left there;
- :func:`off_record`: what to do when another commit is checked out;
- :func:`fetches_alone`: what to do when a fetch of the project also fetches
  the submodule, and fails with it.

``worktree-setup.sh`` asks git the same question by itself, and removes the
same files: it starts no Python. Standard library only, with its siblings.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from collections.abc import Collection
from pathlib import Path
from typing import NamedTuple

from utils import last_line, run_git  # type: ignore[import-not-found]

NAME = "SPHarness"
COMMAND = f"git submodule update --init {NAME}"
# Git fills no directory that still holds something: COMMAND alone fails there.
REPLACE = f"rm -rf {NAME} && {COMMAND}"
# How many of the files that stop it are named.
_NAMED = 3
# The mode of a submodule, in an index and in a commit.
_MODE = "160000"


class GitError(Exception):
    """Git could not answer: what the tree holds is not known."""


class Update(NamedTuple):
    """What :func:`update` did, for the user; ``done`` is false when the files were left as they were."""

    done: bool
    text: str


def _git(directory: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return run_git(["-C", str(directory), *args], check=False)


def _answer(directory: Path, *args: str) -> str:
    result = _git(directory, *args)
    if result.returncode != 0:
        raise GitError(f"git {args[0]} failed in {directory}: {last_line(result)}")
    return result.stdout


def recorded(tree: Path, commit: str | None = None) -> str | None:
    """The commit that the project ``tree`` records for ``SPHarness``, in its index or in its ``commit``; ``None`` when
    it is a directory there. Raises :class:`GitError`."""
    command = ("ls-files", "-s") if commit is None else ("ls-tree", commit)
    for line in _answer(tree, *command, "--", NAME).splitlines():
        entry, _, path = line.partition("\t")
        if path == NAME and entry.startswith(f"{_MODE} "):
            # The index gives `<mode> <commit> <stage>`, a commit `<mode> commit <commit>`.
            return entry.split()[1 if commit is None else 2]
    return None


def is_submodule(tree: Path) -> bool:
    """Whether the index of ``tree`` records a submodule; false when git cannot say it."""
    try:
        return recorded(tree) is not None
    except GitError, OSError:
        return False


def is_empty(tree: Path) -> bool:
    """Whether the submodule of ``tree`` holds nothing: git, asked there, would answer for the project around it."""
    return not (tree / NAME / ".git").exists()


def _unfilled(tree: Path) -> bool:
    """Whether the submodule of ``tree`` holds its ``.git`` and nothing else: git stopped between its clone and its
    checkout."""
    return os.listdir(tree / NAME) == [".git"]


def checked_out(tree: Path) -> str | None:
    """The commit that is checked out in the submodule of ``tree``; ``None`` when it is empty. Raises
    :class:`GitError`."""
    return None if is_empty(tree) else _answer(tree / NAME, "rev-parse", "HEAD").strip()


def _ever_recorded(tree: Path) -> set[str]:
    """Every commit that the history of the project ``tree`` records for the submodule."""
    changes = _answer(tree, "log", "--full-history", "--raw", "--no-abbrev", "--format=", "--", NAME)
    # `:<old mode> <new mode> <old commit> <new commit> <status>`, then the path.
    entries = [line.partition("\t")[0].split() for line in changes.splitlines() if line.startswith(":")]
    return {entry[3] for entry in entries if entry[1] == _MODE}


def _count(inside: Path, wanted: str | None, known: Collection[str]) -> int:
    """The commits of the submodule ``inside`` that no branch of its origin holds, as far as its local copy knows: its
    ``HEAD``, its branches, its stashes and ``wanted``, less the ones of ``known`` and what precedes them."""
    # The reference of the stashes holds the last one only.
    tips = ["HEAD", "--branches", *_answer(inside, "stash", "list", "--format=%H").split()]
    absent = 0
    if wanted is not None and wanted not in known:
        if _git(inside, "cat-file", "-e", f"{wanted}^{{commit}}").returncode == 0:
            tips.append(wanted)
        else:
            absent = 1
    # `--ignore-missing`: a known commit that is not here precedes none that is.
    less = ["--remotes=origin", *known]
    return absent + int(_answer(inside, "rev-list", "--count", "--ignore-missing", *tips, "--not", *less))


def _checked_count(inside: Path, wanted: str | None, known: Collection[str]) -> int:
    """:func:`_count`, again after a fetch of the origin when it finds a commit: one may have been pushed from
    elsewhere. A fetch that fails keeps the first answer."""
    count = _count(inside, wanted, known)
    if count and _git(inside, "fetch", "--quiet", "origin").returncode == 0:
        count = _count(inside, wanted, known)
    return count


def unpublished(tree: Path, *, head: str, base: str | None) -> int:
    """How many commits of the submodule of ``tree`` are on no branch of its origin; 0 for a directory.

    The ones made inside, stashes included, and the one that the project's commit ``head`` records. The commit that
    the project's commit ``base`` already records, and those before it, never count: a branch of the harness can be
    squashed and deleted after a project took a commit of it.

    The local copy answers; its origin is fetched only when it finds such a commit. Raises :class:`GitError`.
    """
    if recorded(tree) is None:
        return 0
    wanted = recorded(tree, head)
    left = recorded(tree, base) if base is not None else None
    if is_empty(tree):
        # Nothing was made in an empty directory, and it cannot tell where the recorded commit is.
        return int(wanted not in (None, left))
    return _checked_count(tree / NAME, wanted, [left] if left is not None else [])


def describe(tree: Path, count: int) -> str:
    """The commits that :func:`unpublished` counted in ``tree``, in words."""
    if is_empty(tree):
        return f"{NAME}/, which is empty: whether a branch of its origin has the commit to record is not known"
    return f"{count} commit(s) inside {NAME}/ that are on no branch of its origin"


def update(tree: Path) -> Update | None:
    """Bring the submodule of ``tree``, a main checkout, to the commit that its index records.

    ``None`` when there is nothing to do: a directory, or the right commit. It is left as it is when it holds work:
    files not committed, or commits on no branch of its origin. A commit that the project's history recorded is no such
    work, nor is what precedes it: an earlier update that failed may have left it there.

    A merge that replaces a plain directory by the submodule leaves the files that git does not track, and git then
    fills nothing: the caches of Python are removed first, and anything else is left, with all there is.

    A fill that stopped before its checkout is finished: the files that are not there are no work, and git is forced,
    since it writes none when its ``HEAD`` is already at the recorded commit. Never raises.
    """
    where = tree / NAME
    try:
        wanted = recorded(tree)
        there = checked_out(tree) if wanted is not None else None
        unfilled = there is not None and _unfilled(tree)
        if wanted == there and not unfilled:
            return None
        held = _held(tree, unfilled=unfilled) if there is not None else None
    except (GitError, OSError) as exc:
        return Update(False, f"{where} could not be read ({exc}); run: {COMMAND}")
    if held is not None:
        return Update(False, f"{where} was left as it is: it holds {held}, then run: {COMMAND}")
    if there is None and where.is_dir():
        stopped = _empty(where)
        if stopped is not None:
            return Update(False, f"{where} {stopped}: move out what you want to keep, then run in {tree}: {REPLACE}")
    result = _git(tree, "submodule", "update", "--init", *(["--force"] if unfilled else []), NAME)
    if result.returncode != 0:
        why = last_line(result)
        return Update(
            False, f"{where} could not be brought to the commit that the project records ({why}); run: {COMMAND}"
        )
    return Update(True, f"{where} brought to {str(wanted)[:10]}, the commit that the project records.")


def _unreadable(error: OSError) -> None:
    raise error


def _empty(where: Path) -> str | None:
    """Remove what Python alone wrote in ``where``, the ``.pyc`` files of its ``__pycache__`` directories, then every
    directory, all empty by then. ``None`` when nothing is left; else why not, with nothing removed when another file is
    there."""
    caches: list[Path] = []
    directories: list[Path] = []
    others: list[str] = []
    try:
        for root, below, files in os.walk(where, topdown=False, onerror=_unreadable):
            parent = Path(root)
            # A link to a directory is listed with the directories, and is not followed.
            links = [name for name in below if (parent / name).is_symlink()]
            directories += [parent / name for name in below if name not in links]
            for path in (parent / name for name in [*files, *links]):
                if parent.name == "__pycache__" and path.suffix == ".pyc":
                    caches.append(path)
                else:
                    others.append(str(path.relative_to(where)))
        if others:
            others.sort()
            more = f" and {len(others) - _NAMED} more" if len(others) > _NAMED else ""
            return f"was left as it is: it holds {', '.join(others[:_NAMED])}{more}"
        for path in caches:
            path.unlink()
        for directory in directories:
            directory.rmdir()
    except OSError as exc:
        return f"could not be emptied ({exc})"
    return None


def _held(tree: Path, *, unfilled: bool) -> str | None:
    """The work that the submodule of ``tree`` holds, with how to save it; ``None`` when it holds none. ``unfilled``: it
    has no file yet, and git would call them all deleted."""
    inside = tree / NAME
    files = 0 if unfilled else len(_answer(inside, "status", "--porcelain").splitlines())
    commits = _checked_count(inside, None, _ever_recorded(tree))
    parts = [
        *([f"{files} file(s) not committed"] if files else []),
        *([f"{commits} commit(s) that are on no branch of its origin"] if commits else []),
    ]
    save = [
        *(["commit or drop the files"] if files else []),
        *(["push the commits to a branch of its origin"] if commits else []),
    ]
    return f"{' and '.join(parts)}: {' and '.join(save)} first" if parts else None


def off_record(tree: Path) -> str | None:
    """What to do about a submodule that is not at the commit that the index of ``tree`` records; ``None`` when there
    is nothing to do. The index, not the last commit: a task that moves the harness stages it first. Raises
    :class:`GitError`."""
    wanted = recorded(tree)
    there = checked_out(tree) if wanted is not None else None
    if wanted == there:
        return None
    if there is None:
        return f"run: {COMMAND}"
    return f"run: {COMMAND}, or git add {NAME} when this task moves the harness"


def fetches_alone(tree: Path) -> str | None:
    """What to do when a fetch of the project ``tree`` also fetches its submodule, git's default; ``None`` when there is
    nothing to do. Such a fetch fails when the submodule's origin does not answer, though the project's does.

    One line of ``.gitmodules`` settles it for every fetch, of a script or by hand; a fetch that asks for the
    submodules still takes them.
    """
    declared = _git(tree, "config", "-f", ".gitmodules", "--get-regexp", r"^submodule\..*\.path$").stdout.splitlines()
    paths = dict(reversed(line.rsplit(" ", 1)) for line in declared)
    key = f"{paths.get(NAME, f'submodule.{NAME}.path').removesuffix('.path')}.fetchRecurseSubmodules"
    value = _git(tree, "config", "-f", ".gitmodules", "--type=bool", "--get", key)
    if value.stdout.strip() == "false":
        return None
    return f"run: git config -f .gitmodules {shlex.quote(key)} false, then git add .gitmodules"

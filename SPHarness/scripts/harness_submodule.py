"""What a tree's ``SPHarness/`` is, a plain directory or a git submodule, and what a submodule calls for.

A project may hold the harness as a submodule, its own repository at the same
place. Git then treats it apart: a merge moves the commit that the project
records, not the files; the project's status shows the files changed inside,
but neither a commit nor a stash made there; and the removal of a worktree
deletes them. The scripts of the pipeline ask this module.

The index says which case it is: ``SPHarness`` recorded with the mode of a
submodule. It answers even when the directory is empty.

- :func:`is_submodule`, :func:`recorded` and :func:`checked_out`: which case,
  and which commit is recorded, and is there;
- :func:`unpublished`: how many commits only this tree holds, and
  :func:`describe`, the words for them;
- :func:`update`: bring the files to the recorded commit, in the main
  checkout;
- :func:`off_record`: what to do when another commit is checked out.

``worktree-setup.sh`` asks git the same question by itself: it starts no
Python. Standard library only, with its siblings.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import NamedTuple

from utils import last_line, run_git  # type: ignore[import-not-found]

NAME = "SPHarness"
COMMAND = f"git submodule update --init {NAME}"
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


def checked_out(tree: Path) -> str | None:
    """The commit that is checked out in the submodule of ``tree``; ``None`` when it is empty. Raises
    :class:`GitError`."""
    inside = tree / NAME
    # In an empty directory, git would answer for the project around it.
    if not (inside / ".git").exists():
        return None
    return _answer(inside, "rev-parse", "HEAD").strip()


def _there(inside: Path, commit: str | None) -> bool:
    """Whether the submodule ``inside`` holds ``commit``."""
    return commit is not None and _git(inside, "cat-file", "-e", f"{commit}^{{commit}}").returncode == 0


def _count(inside: Path, wanted: str | None, known: str | None) -> int:
    """The commits of the submodule ``inside`` that no branch of its origin holds, as far as its local copy knows: its
    ``HEAD``, its branches, its stashes and ``wanted``, less ``known`` and what precedes it."""
    # The reference of the stashes holds the last one only.
    tips = ["HEAD", "--branches", *_answer(inside, "stash", "list", "--format=%H").split()]
    if _there(inside, wanted):
        tips.append(str(wanted))
    # A commit that is not here precedes none that is.
    less = ["--remotes=origin", *([known] if known is not None and _there(inside, known) else [])]
    count = int(_answer(inside, "rev-list", "--count", *tips, "--not", *less))
    if wanted not in (None, known) and not _there(inside, wanted):
        count += 1
    return count


def _checked_count(inside: Path, wanted: str | None, known: str | None) -> int:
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
    known = recorded(tree, base) if base is not None else None
    if checked_out(tree) is None:
        # Nothing was made in an empty directory, and it cannot tell where the recorded commit is.
        return int(wanted not in (None, known))
    return _checked_count(tree / NAME, wanted, known)


def describe(count: int) -> str:
    """The commits that :func:`unpublished` counted, in words."""
    return f"{count} commit(s) inside {NAME}/ that are on no branch of its origin"


def update(tree: Path, before: str | None) -> Update | None:
    """Bring the submodule of ``tree``, a main checkout, to the commit that its index records.

    ``None`` when there is nothing to do: a directory, or the right commit. It is left as it is when it holds work:
    files not committed, or commits on no branch of its origin, less ``before``, the commit that the project recorded
    before its own files were updated. Never raises.
    """
    where = tree / NAME
    try:
        wanted = recorded(tree)
        there = checked_out(tree) if wanted is not None else None
        if wanted == there:
            return None
        held = _held(where, before) if there is not None else None
    except GitError as exc:
        return Update(False, f"{where} could not be read ({exc}); run: {COMMAND}")
    if held is not None:
        return Update(False, f"{where} was left as it is: it holds {held}, then run: {COMMAND}")
    result = _git(tree, "submodule", "update", "--init", NAME)
    if result.returncode != 0:
        why = last_line(result)
        return Update(
            False, f"{where} could not be brought to the commit that the project records ({why}); run: {COMMAND}"
        )
    return Update(True, f"{where} brought to {str(wanted)[:10]}, the commit that the project records.")


def _held(inside: Path, before: str | None) -> str | None:
    """The work that the submodule ``inside`` holds, with how to save it; ``None`` when it holds none."""
    files = len(_answer(inside, "status", "--porcelain").splitlines())
    commits = _checked_count(inside, None, before)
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

#!/usr/bin/env python3
"""Clean up a git worktree after a task is done.

Un-registers the worktree and deletes its directory — uncommitted and
unpushed work included, which is why ``--force`` must be given: the
caller checks for unsaved work first. The directory is removed only once
it is proven to be a linked worktree of this repo (``remove_worktree``).

Usage::

    python scripts/qs/cleanup_worktree.py --work-dir /path --issue 42 --force

The branch is never touched (finish-task deletes the remote branch on
its own).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path

from utils import get_main_worktree, output_json  # type: ignore[import-not-found]


def remove_worktree(work_dir: Path) -> str | None:
    """Un-register and delete the worktree; return an error string or None.

    M1: the unconditional ``shutil.rmtree`` fallback only runs once ``work_dir``
    is proven to be a **registered linked worktree** of this repo. Ownership is
    proven against the *main worktree's* porcelain registration — never by a
    ``rev-parse`` inside ``work_dir``, which answers for whatever repo contains
    the path. So:

    - if the main worktree can't be determined, nothing is touched (a rmtree
      with no ownership proof is exactly the hazard) (c);
    - the main checkout itself is refused — ``git worktree remove`` fails on it
      and the fallback would otherwise delete it, ``.git`` and all (a);
    - a path with no linked-worktree registration (a subdirectory, an unrelated
      clone, a stray directory) is refused (a/b).

    S4: when git already dropped the registration (``absent``) but left the
    directory behind — a partly-failed ``git worktree remove`` (a
    permission-locked subdirectory, say) — a *second* ownership proof is
    accepted: a ``<work_dir>/.git`` **file** whose ``gitdir:`` line resolves
    (its target may already be pruned) into this repo's ``worktrees/`` admin
    directory. Only then is the leftover ``rmtree``'d, with no
    ``git worktree remove``. A missing ``.git``, a ``.git`` directory (a clone
    or the main checkout) or a gitdir pointing at another repo all keep refusing.

    N1: the main worktree is resolved via ``_main_worktree_or_fallback`` so a cwd
    inside the just-removed worktree does not break resolution.
    """
    try:
        main_wt = _main_worktree_or_fallback().resolve()
    except (RuntimeError, subprocess.CalledProcessError, OSError) as exc:
        # M1 (c): without the main worktree we cannot prove ownership.
        return f"Could not determine main worktree: {exc}"

    if work_dir.resolve() == main_wt:
        # M1 (a): the main checkout is never a linked worktree — refuse.
        return f"refusing to remove {work_dir}: it is the main checkout, not a linked worktree"

    kind, _registered = _registered_branch(main_wt, work_dir)
    if kind == "absent":
        # S4: git may have dropped the registration but failed to delete the dir
        # (M1 regression — before M1 the rmtree fallback cleaned this up). Remove
        # the leftover only when its .git proves it was this repo's worktree.
        if _abandoned_worktree_gitdir(main_wt, work_dir):
            leftover_error: str | None = None
            if work_dir.exists():
                try:
                    shutil.rmtree(work_dir)
                except OSError as exc:
                    leftover_error = f"shutil.rmtree failed: {exc}"
            _prune_worktrees(main_wt)
            return leftover_error
        return (
            "refusing to remove "
            f"{work_dir}: it is not a registered linked worktree (absent) — "
            "nothing was touched"
        )
    if kind == "unreadable":
        # M1 (a/b): the listing itself failed — ownership can't be proven.
        return (
            "refusing to remove "
            f"{work_dir}: it is not a registered linked worktree (unreadable) — "
            "nothing was touched"
        )

    error: str | None = None
    result = subprocess.run(
        ["git", "-C", str(main_wt), "worktree", "remove", str(work_dir), "--force"],
        capture_output=True,
        text=True,
        cwd=str(main_wt),
    )
    if result.returncode != 0:
        error = result.stderr.strip() or f"git worktree remove exited {result.returncode}"

    if work_dir.exists():
        # M1 (b): ownership is proven, so the rmtree fallback is safe here.
        try:
            shutil.rmtree(work_dir)
        except OSError as exc:
            rmtree_err = f"shutil.rmtree failed: {exc}"
            error = f"{error}; {rmtree_err}" if error else rmtree_err

    return error


def _registered_branch(main_wt: Path, work_dir: Path) -> tuple[str, str | None]:
    """Look ``work_dir`` up in ``git worktree list --porcelain`` (S3/S4).

    Returns ``(kind, branch)`` where ``kind`` is:
    ``"branch"`` (checks out ``branch``), ``"detached"``, ``"absent"`` (no
    entry for ``work_dir``) or ``"unreadable"`` (the listing itself failed).
    """
    result = subprocess.run(
        ["git", "-C", str(main_wt), "worktree", "list", "--porcelain"],
        capture_output=True,
        text=True,
        cwd=str(main_wt),
        check=False,
    )
    if result.returncode != 0:
        return "unreadable", None
    # N5: compare resolved paths, not raw strings — the porcelain path and the
    # caller's ``work_dir`` can differ byte-for-byte yet name the same directory
    # (a symlinked component, ``/var`` vs ``/private/var`` on macOS, …).
    target = work_dir.resolve()
    current: Path | None = None
    for line in result.stdout.splitlines():
        if line.startswith("worktree "):
            current = Path(line[len("worktree ") :]).resolve()
        elif current == target and line.startswith("branch "):
            ref = line[len("branch ") :]
            short = ref[len("refs/heads/") :] if ref.startswith("refs/heads/") else ref
            return "branch", short
        elif current == target and line == "detached":
            return "detached", None
    return "absent", None


def _main_worktree_or_fallback() -> Path:
    """The main worktree — resolved from the cwd, else from this script (N2).

    ``get_main_worktree()`` runs ``git worktree list`` in the *process cwd*. In
    the retry path the cwd is often the just-removed worktree, so it dies. Fall
    back to running the same listing anchored at this script's own repo
    (``scripts/qs/`` → repo root two levels up). If both fail, re-raise the
    original error so the caller can report it.

    The fallback only helps when the script runs from **outside** the removed
    worktree (its own repo checkout is intact); a cwd inside a vanished worktree
    is exactly the case it rescues.
    """
    try:
        return get_main_worktree()
    except (RuntimeError, subprocess.CalledProcessError, OSError):
        anchor = Path(__file__).resolve().parents[2]
        result = subprocess.run(
            ["git", "-C", str(anchor), "worktree", "list", "--porcelain"],
            capture_output=True,
            text=True,
            cwd=str(anchor),
            check=False,
        )
        if result.returncode == 0:
            for line in result.stdout.splitlines():
                if line.startswith("worktree "):
                    return Path(line[len("worktree ") :])
        raise


def _git_common_dir(main_wt: Path) -> Path | None:
    """The main worktree's shared git common dir (``<main>/.git``), or ``None``."""
    result = subprocess.run(
        ["git", "-C", str(main_wt), "rev-parse", "--git-common-dir"],
        capture_output=True,
        text=True,
        cwd=str(main_wt),
        check=False,
    )
    if result.returncode != 0 or not result.stdout.strip():
        return None
    common = Path(result.stdout.strip())
    if not common.is_absolute():
        common = main_wt / common
    return Path(os.path.realpath(common))


def _abandoned_worktree_gitdir(main_wt: Path, work_dir: Path) -> bool:
    """S4: whether ``work_dir`` is the leftover directory of a *this-repo* linked
    worktree whose porcelain registration git already dropped.

    Proof: a ``<work_dir>/.git`` **file** whose ``gitdir:`` line resolves (its
    target may already be pruned) to ``<main common dir>/worktrees/<id>``. A
    missing ``.git``, a ``.git`` directory (a clone or the main checkout) or a
    gitdir pointing at another repo all return ``False`` — nothing is removed.
    """
    dotgit = work_dir / ".git"
    if not dotgit.is_file():
        return False
    try:
        text = dotgit.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    prefix = "gitdir:"
    line = next((ln.strip() for ln in text.splitlines() if ln.strip().startswith(prefix)), None)
    if line is None:
        return False
    raw = line[len(prefix) :].strip()
    if not raw:
        return False
    gitdir = Path(raw)
    if not gitdir.is_absolute():
        gitdir = work_dir / gitdir
    common = _git_common_dir(main_wt)
    if common is None:
        return False
    expected = common / "worktrees"
    # realpath resolves the existing prefix even when the leaf is already pruned.
    resolved = Path(os.path.realpath(gitdir))
    if resolved.parent != Path(os.path.realpath(expected)):
        return False
    # S1 (#05): a genuine leftover from a partially-failed ``git worktree remove``
    # has had its admin dir deleted by git already. A worktree relocated with plain
    # ``mv`` (not ``git worktree move``) or copied keeps a *live* admin dir
    # registered under its old path; its new path looks 'absent' yet its gitdir
    # still resolves here. Require the admin dir to be gone so such a live,
    # uncommitted-work-bearing directory is never rmtree'd.
    return not resolved.exists()


def _prune_worktrees(main_wt: Path) -> None:
    subprocess.run(
        ["git", "-C", str(main_wt), "worktree", "prune"],
        capture_output=True,
        text=True,
        cwd=str(main_wt),
        check=False,
    )


def _emit(work_dir: Path, *, status: str, wt_error: str | None, fields: dict, message: str) -> None:
    """One place that writes the cleanup result JSON."""
    output_json({
        "status": status,
        "worktree_path": str(work_dir),
        "worktree_remove_error": wt_error,
        "branch_deleted": fields.get("branch_deleted", False),
        "branch_delete_error": fields.get("branch_delete_error"),
        "branch_absent": fields.get("branch_absent", False),
        "message": message,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean up a git worktree.")
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--issue", type=int, required=True)
    parser.add_argument(
        "--force",
        action="store_true",
        required=True,
        help="Required: the removal discards uncommitted and unpushed work.",
    )
    args = parser.parse_args()

    work_dir = Path(args.work_dir).resolve()

    if not work_dir.exists():
        output_json({
            "status": "error",
            "message": f"Worktree directory does not exist: {work_dir}",
        })
        return

    wt_error = remove_worktree(work_dir)
    if wt_error and work_dir.exists():
        _emit(
            work_dir,
            status="error",
            wt_error=wt_error,
            fields={},
            message=f"Worktree removal failed: {wt_error}",
        )
        return
    if wt_error:
        # N2: remove_worktree flagged an error but the directory is actually
        # gone — prune the stale registration and report success with the
        # error noted, rather than dead-ending on a spurious failure.
        try:
            _prune_worktrees(_main_worktree_or_fallback())
        except (RuntimeError, subprocess.CalledProcessError, OSError):
            pass
    _emit(
        work_dir,
        status="removed",
        wt_error=wt_error,
        fields={},
        message=f"Worktree QS_{args.issue} fully cleaned up.",
    )


if __name__ == "__main__":  # pragma: no cover
    main()

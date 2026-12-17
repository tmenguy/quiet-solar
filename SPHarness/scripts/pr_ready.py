#!/usr/bin/env python3
"""Is this PR ready to merge? The readiness verdict of ``finish-task``.

Usage::

    python SPHarness/scripts/pr_ready.py --pr <N> --work-dir <PATH> [--wait <SECONDS>]

- ``--pr`` (int ≥ 1): the PR number.
- ``--work-dir``: the task's worktree, for the local check.
- ``--wait`` (int ≥ 0, default 0): how long to keep reading while the
  verdict is ``pending``. ``0`` = one reading. Readings start at ``t = 0``,
  then every :data:`POLL_S` seconds; the sleep before a reading is cut so
  that a last reading starts at ``t = --wait``; no reading starts after
  it. Any verdict other than ``pending`` is returned at once.

**A reading** — ``gh pr view <N> --json
state,isDraft,mergeable,mergeStateStatus,headRefOid,headRefName,baseRefName,mergeCommit``,
then the local check, then (only when rules 1–3 below did not decide) ``gh pr checks
<N> --json name,state,bucket,link``. Verdict order:

1. ``state`` ``MERGED`` → ``blocked`` (``merged``); ``CLOSED`` → ``blocked``
   (``closed``);
2. local work (``uncommitted``, ``unpushed``, ``harness-unpushed``) →
   ``blocked``;
3. ``isDraft`` → ``blocked`` (``draft``);
4. any check whose ``bucket`` is not ``pass``, ``skipping`` or ``pending``
   → ``failed``, even while other checks are pending;
5. ``mergeable`` ``CONFLICTING`` or ``mergeStateStatus`` ``DIRTY`` →
   ``blocked`` (``conflict``);
6. no check reported yet, a check in bucket ``pending``, ``mergeable`` not
   ``MERGEABLE``, or ``mergeStateStatus`` not ``CLEAN`` / ``HAS_HOOKS`` →
   ``pending`` (an allow-list: an unknown state never merges);
7. otherwise → ``ready``.

``blockers`` lists every code that applies at the reading (rules 1, 2, 3
and 5 are all evaluated), whatever the ``status``.

**The local check** (every reading, whatever the PR state) compares the
worktree with the PR head, not with ``@{u}``: every ``git status
--porcelain`` line (untracked files included, gitignored ones excepted) is
``uncommitted``; a PR head missing locally is fetched (``git fetch origin
<sha>``); ``git merge-base --is-ancestor HEAD <head>`` exit 1 is
``unpushed``, counted by ``git rev-list --count <head>..HEAD``. A ``HEAD``
behind the PR head is fine.

When ``SPHarness/`` is a submodule, ``harness_unpushed`` is the number of its
commits that are on no branch of its origin: the ones made inside, stashes
included, and the one that the PR head records
(``harness_submodule.unpublished``). The commit that the PR's base already
recorded, where the branch left it, never counts; the base is fetched before
such a commit blocks, since the PR may hold a newer base than the one known
here. The project's status does not show a commit that the project recorded, nor
a stash; the files changed inside, and a commit not recorded, are the line
``M SPHarness`` of ``uncommitted``. An empty ``SPHarness/`` cannot tell where a
commit is: the one that the PR brings counts. It is 0 when ``SPHarness/`` is a
directory.

**Failed reads** — a ``gh`` or ``git`` call that exits non-zero (other than
the documented exits above), or a ``gh pr view`` that prints no JSON
object. ``gh pr checks`` stdout is parsed whatever the exit code (it exits
8 on pending checks); when it is not JSON, an output holding ``no checks
reported`` means zero checks. A failed read is retried at the next poll
while ``--wait`` lasts; with no successful reading at all the verdict is
``error``; after a successful ``pending`` reading, the end of the wait
returns that verdict.

stdout is one JSON object, every key always present: ``status``, ``pr``,
``head_sha``, ``checks`` (``total``, ``passed``, ``skipped``, ``pending``,
``failed``), ``failed`` (``[{"name", "link"}]``), ``pending`` (names),
``blockers``, ``local`` (``uncommitted`` lines, ``unpushed`` and
``harness_unpushed`` counts),
``detail`` (one line). Exit codes: 0 ready · 1 failed · 2 blocked · 3
error (bad arguments, GitHub or git unreadable, an unexpected exception) ·
4 pending.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import harness_submodule  # type: ignore[import-not-found]

from utils import output_json, run_gh, run_git  # type: ignore[import-not-found]

POLL_S = 15
EXIT_CODES = {"ready": 0, "failed": 1, "blocked": 2, "error": 3, "pending": 4}

_VIEW_FIELDS = "state,isDraft,mergeable,mergeStateStatus,headRefOid,headRefName,baseRefName,mergeCommit"
_CHECK_FIELDS = "name,state,bucket,link"
_GREEN_BUCKETS = ("pass", "skipping")
_CLEAN_STATES = ("CLEAN", "HAS_HOOKS")
_NO_CHECKS = "no checks reported"
_MERGE_STATE_WHY = {
    "BLOCKED": "a required check has not reported yet",
    "UNSTABLE": "a non-required check is not passing yet",
    "UNKNOWN": "GitHub is still computing it",
    "BEHIND": "the branch is behind its base",
}


def _now() -> float:
    return time.monotonic()


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


class ReadError(Exception):
    """A ``gh`` or ``git`` call failed: the reading is retried at the next poll."""


class _BadArguments(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Any:  # type: ignore[override]
        raise _BadArguments(message)


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be ≥ 1, got {value}")
    return number


def _non_negative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError(f"must be ≥ 0, got {value}")
    return number


def _result(
    status: str,
    pr: int | None,
    detail: str,
    *,
    head_sha: str | None = None,
    checks: list[dict[str, Any]] | None = None,
    blockers: list[str] | None = None,
    local: dict[str, Any] | None = None,
) -> dict[str, Any]:
    checks = checks or []
    failed = [c for c in checks if c.get("bucket") not in (*_GREEN_BUCKETS, "pending")]
    pending = [str(c.get("name", "")) for c in checks if c.get("bucket") == "pending"]
    return {
        "status": status,
        "pr": pr,
        "head_sha": head_sha,
        "checks": {
            "total": len(checks),
            "passed": sum(1 for c in checks if c.get("bucket") == "pass"),
            "skipped": sum(1 for c in checks if c.get("bucket") == "skipping"),
            "pending": len(pending),
            "failed": len(failed),
        },
        "failed": [{"name": c.get("name"), "link": c.get("link")} for c in failed],
        "pending": pending,
        "blockers": blockers or [],
        "local": local or {"uncommitted": [], "unpushed": 0, "harness_unpushed": 0},
        "detail": detail,
    }


# --------------------------------------------------------------------------- #
# Reads
# --------------------------------------------------------------------------- #


def _first_line(text: str | None) -> str:
    lines = (text or "").strip().splitlines()
    return lines[0] if lines else "no output"


def _read_pr(pr: int, work_dir: str) -> dict[str, Any]:
    result = run_gh(["pr", "view", str(pr), "--json", _VIEW_FIELDS], check=False, cwd=work_dir)
    if result.returncode != 0:
        raise ReadError(f"gh pr view failed: {_first_line(result.stderr)}")
    try:
        data = json.loads(result.stdout)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ReadError("gh pr view printed no JSON") from exc
    if not isinstance(data, dict):
        raise ReadError("gh pr view printed no JSON object")
    if not isinstance(data.get("headRefOid"), str) or not data["headRefOid"]:
        raise ReadError("gh pr view printed no headRefOid")
    return data


def _read_checks(pr: int, work_dir: str) -> list[dict[str, Any]]:
    result = run_gh(["pr", "checks", str(pr), "--json", _CHECK_FIELDS], check=False, cwd=work_dir)
    try:
        data = json.loads(result.stdout)
    except (json.JSONDecodeError, TypeError) as exc:
        if _NO_CHECKS in f"{result.stdout or ''}\n{result.stderr or ''}":
            return []
        raise ReadError(f"gh pr checks failed: {_first_line(result.stderr or result.stdout)}") from exc
    if not isinstance(data, list) or not all(isinstance(c, dict) for c in data):
        raise ReadError("gh pr checks printed no list of checks")
    return data


def _git(work_dir: str, *args: str) -> Any:
    return run_git(["-C", work_dir, *args], check=False)


def harness_unpushed(work_dir: str, head: str, base: str | None, *, branch: str | None = None) -> int:
    """The commits of the submodule ``SPHarness/`` of ``work_dir`` that are on no branch of its origin, less what the
    commit where ``head`` left ``base`` records; 0 for a directory. Raises ``harness_submodule.GitError``.

    ``branch`` names the branch of origin that ``base`` is: it is fetched, and the commits counted again, when some
    count. With no ``base``, or none that shares history, every one counts: a doubt blocks.
    """
    tree = Path(work_dir)
    if harness_submodule.recorded(tree) is None:
        return 0

    def count() -> int:
        fork = _git(work_dir, "merge-base", head, base) if base is not None else None
        left = fork.stdout.strip() if fork is not None and fork.returncode == 0 else None
        return harness_submodule.unpublished(tree, head=head, base=left)

    found = count()
    if found and branch and _git(work_dir, "fetch", "--quiet", "origin", branch).returncode == 0:
        found = count()
    return found


def _pr_harness_unpushed(view: dict[str, Any], work_dir: str) -> int:
    """:func:`harness_unpushed` of the PR. Once merged, its base holds what it brought: the base is then the merge's
    first parent, or unknown."""
    head, branch = view["headRefOid"], view.get("baseRefName")
    if view.get("state") != "MERGED":
        return harness_unpushed(work_dir, head, f"origin/{branch}", branch=branch)
    commit = view.get("mergeCommit")
    merge = commit.get("oid") if isinstance(commit, dict) else None
    return harness_unpushed(work_dir, head, f"{merge}^1" if merge else None)


def _read_local(work_dir: str, view: dict[str, Any]) -> dict[str, Any]:
    head = view["headRefOid"]
    status = _git(work_dir, "status", "--porcelain")
    if status.returncode != 0:
        raise ReadError(f"git status failed: {_first_line(status.stderr)}")
    uncommitted = [line.strip() for line in status.stdout.splitlines() if line.strip()]

    if _git(work_dir, "cat-file", "-e", f"{head}^{{commit}}").returncode != 0:
        _git(work_dir, "fetch", "origin", head)
        if _git(work_dir, "cat-file", "-e", f"{head}^{{commit}}").returncode != 0:
            raise ReadError(f"the PR head {head} is not in the local repository, even after a fetch")

    ancestry = _git(work_dir, "merge-base", "--is-ancestor", "HEAD", head)
    if ancestry.returncode == 0:
        unpushed = 0
    elif ancestry.returncode == 1:
        count = _git(work_dir, "rev-list", "--count", f"{head}..HEAD")
        if count.returncode != 0:
            raise ReadError(f"git rev-list failed: {_first_line(count.stderr)}")
        try:
            unpushed = int(count.stdout.strip())
        except ValueError as exc:
            raise ReadError(f"git rev-list printed no count: {_first_line(count.stdout)}") from exc
    else:
        raise ReadError(f"git merge-base failed: {_first_line(ancestry.stderr)}")
    try:
        inside = _pr_harness_unpushed(view, work_dir)
    except harness_submodule.GitError as exc:
        raise ReadError(str(exc)) from exc
    return {"uncommitted": uncommitted, "unpushed": unpushed, "harness_unpushed": inside}


# --------------------------------------------------------------------------- #
# The verdict
# --------------------------------------------------------------------------- #


def _blockers(view: dict[str, Any], local: dict[str, Any]) -> list[str]:
    codes: list[str] = []
    if view.get("state") == "MERGED":
        codes.append("merged")
    elif view.get("state") == "CLOSED":
        codes.append("closed")
    if view.get("isDraft"):
        codes.append("draft")
    if view.get("mergeable") == "CONFLICTING" or view.get("mergeStateStatus") == "DIRTY":
        codes.append("conflict")
    if local["uncommitted"]:
        codes.append("uncommitted")
    if local["unpushed"]:
        codes.append("unpushed")
    if local["harness_unpushed"]:
        codes.append("harness-unpushed")
    return codes


def _local_detail(local: dict[str, Any], work_dir: str) -> str:
    parts = []
    if local["uncommitted"]:
        parts.append(f"{len(local['uncommitted'])} uncommitted or untracked file(s)")
    if local["unpushed"]:
        parts.append(f"{local['unpushed']} commit(s) not in the PR head")
    if local["harness_unpushed"]:
        parts.append(harness_submodule.describe(Path(work_dir), local["harness_unpushed"]))
    return "the worktree holds local work not in the PR: " + ", ".join(parts)


def _pending_detail(view: dict[str, Any], checks: list[dict[str, Any]]) -> str | None:
    """Rule 6: why the PR is not ready yet, or ``None`` when it is."""
    if not checks:
        return "no check reported yet"
    waiting = [str(c.get("name", "")) for c in checks if c.get("bucket") == "pending"]
    if waiting:
        return f"{len(waiting)} of {len(checks)} check(s) pending: " + ", ".join(waiting)
    mergeable = view.get("mergeable")
    if mergeable != "MERGEABLE":
        return f"mergeable {mergeable}: GitHub has not computed mergeability yet"
    state = view.get("mergeStateStatus")
    if state not in _CLEAN_STATES:
        why = _MERGE_STATE_WHY.get(str(state), "not a state this script merges on")
        return f"mergeStateStatus {state}: {why}"
    return None


def _reading(pr: int, work_dir: str) -> dict[str, Any]:
    """One reading: the verdict of the PR and the worktree right now."""
    view = _read_pr(pr, work_dir)
    head = view["headRefOid"]
    local = _read_local(work_dir, view)
    blockers = _blockers(view, local)

    def verdict(status: str, detail: str, checks: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        return _result(status, pr, detail, head_sha=head, checks=checks, blockers=blockers, local=local)

    if view.get("state") in ("MERGED", "CLOSED"):
        return verdict("blocked", f"the PR is {str(view['state']).lower()}")
    if any(local.values()):
        return verdict("blocked", _local_detail(local, work_dir))
    if view.get("isDraft"):
        return verdict("blocked", "the PR is a draft")

    checks = _read_checks(pr, work_dir)
    failed = [str(c.get("name", "")) for c in checks if c.get("bucket") not in (*_GREEN_BUCKETS, "pending")]
    if failed:
        return verdict("failed", f"{len(failed)} check(s) failed: " + ", ".join(failed), checks)
    if "conflict" in blockers:
        return verdict("blocked", "the PR has a merge conflict with its base", checks)
    why = _pending_detail(view, checks)
    if why is not None:
        return verdict("pending", why, checks)
    return verdict("ready", f"all {len(checks)} check(s) passed or skipped; the PR can be merged", checks)


def evaluate(pr: int, work_dir: str, wait: int) -> dict[str, Any]:
    """Read until the verdict is not ``pending`` or ``wait`` seconds have elapsed."""
    start = _now()
    due = 0.0  # the time the current reading was scheduled at
    last_pending: dict[str, Any] | None = None
    last_error = "no reading"
    while True:
        try:
            verdict = _reading(pr, work_dir)
        except ReadError as exc:
            last_error = str(exc)
        else:
            if verdict["status"] != "pending":
                return verdict
            last_pending = verdict
        elapsed = _now() - start
        if due >= wait or elapsed >= wait:
            break
        due = min(due + POLL_S, float(wait))
        if due > elapsed:
            _sleep(due - elapsed)
    if last_pending is not None:
        return last_pending
    return _result("error", pr, last_error)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _is_work_tree(path: str) -> bool:
    if not Path(path).is_dir():
        return False
    result = _git(path, "rev-parse", "--is-inside-work-tree")
    return result.returncode == 0 and result.stdout.strip() == "true"


def main(argv: Sequence[str] | None = None) -> int:
    parser = _Parser(description="The readiness verdict of a PR, for finish-task.")
    parser.add_argument("--pr", type=_positive, required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--wait", type=_non_negative, default=0)
    try:
        args = parser.parse_args(argv)
    except _BadArguments as exc:
        output_json(_result("error", None, f"bad arguments: {exc}"))
        return EXIT_CODES["error"]
    try:
        if not _is_work_tree(args.work_dir):
            result = _result("error", args.pr, f"bad arguments: --work-dir {args.work_dir} is not a git work tree")
        else:
            result = evaluate(args.pr, args.work_dir, args.wait)
    except Exception as exc:  # noqa: BLE001 — every outcome is a JSON verdict
        result = _result("error", args.pr, f"unexpected error: {exc!r}")
    output_json(result)
    return EXIT_CODES[result["status"]]


if __name__ == "__main__":
    sys.exit(main())

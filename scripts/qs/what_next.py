#!/usr/bin/env python3
"""What to start next: the open issues worth starting, and why (QS-470).

Usage::

    python scripts/qs/what_next.py [--text]
    python scripts/qs/what_next.py --unblocked-by N [--text]

The first form lists every open issue worth starting, in two sections:

- **Unblocked** — the issues that had at least one native blocker link,
  all now closed; most recently unblocked first (the time the last
  blocker closed). A blocker closed as "not planned" puts a ⚠ on the
  entry.
- **Roots** — the issues with no native blocker link, a free follow-up
  of a task included; most recent first, the first :data:`ROOTS_CAP`
  that are not in progress, plus every root in progress.

Issues still waiting on an open (or hidden) blocker are counted under
the table. Epic issues are left out. An issue is "in progress" when a
``QS_<N>`` branch exists on ``origin`` (a worktree setup pushes it at
birth). ``pick`` is the issue ``setup-task --auto`` sets up: the first
Unblocked entry that is not in progress, has no abandoned blocker and
declares its lane — ``null`` when there is none, or when the branches
could not be read.

``--unblocked-by N`` lists only the issues that have ``N`` among their
blockers and no other open blocker; ``N`` counts as closed even when
GitHub still shows it open (``finish-task`` runs it right after the
merge, before GitHub closes the issue).

Output: JSON ``{"unblocked", "roots", "still_blocked", "pick", "table",
"warnings"}`` — or, with ``--text``, the ``table`` alone. Exit codes: 0 =
done; 1 = the issues could not be read (an ``{"error", "detail"}``
object); 2 = bad arguments (an ``{"error", "detail"}`` object). Errors
are JSON whatever the flags.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import issue_links  # type: ignore[import-not-found]
import targets  # type: ignore[import-not-found]

from utils import output_json, run_git  # type: ignore[import-not-found]

ROOTS_CAP = 5
_READ_ERRORS = (issue_links.LinkError, OSError, subprocess.SubprocessError)
_BRANCH_RE = re.compile(r"QS_(\d+)")
_SEPARATOR = " · "


def _now() -> str:
    """The current UTC time, in GitHub's format (so the strings compare)."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def in_progress_branches() -> tuple[set[int] | None, str | None]:
    """The issue numbers with a ``QS_<N>`` branch on ``origin``, or ``(None, warning)``.

    One ``git ls-remote --heads origin "refs/heads/QS_*"`` call; a ref
    whose ``<N>`` is not all digits is skipped. A non-zero exit, or an
    exception of the call, gives ``None`` and the warning to print.
    """
    try:
        result = run_git(["ls-remote", "--heads", "origin", "refs/heads/QS_*"], check=False)
    except _READ_ERRORS as exc:
        reason = str(exc) or repr(exc)
    else:
        if result.returncode == 0:
            numbers: set[int] = set()
            for line in result.stdout.splitlines():
                _sha, tab, ref = line.partition("\t")
                match = _BRANCH_RE.fullmatch(ref.strip().removeprefix("refs/heads/")) if tab else None
                if match:
                    numbers.add(int(match.group(1)))
            return numbers, None
        reason = result.stderr.strip() or f"git ls-remote exited {result.returncode}"
    return None, f"could not read the branches on origin: {reason}; nothing is marked in progress"


def _date(timestamp: str | None) -> str:
    return (timestamp or "")[:10] or "an unknown date"


def _numbers(numbers: Sequence[int]) -> str:
    """``#1``, ``#1 and #2``, ``#1, #2 and #3``."""
    refs = [f"#{n}" for n in numbers]
    return refs[0] if len(refs) == 1 else ", ".join(refs[:-1]) + " and " + refs[-1]


def _entry(
    issue: dict[str, Any],
    axes: dict[str, str],
    blockers: list[dict[str, Any]],
    since: str | None,
    in_progress: bool,
) -> dict[str, Any]:
    """One row of the table; ``since`` is the close time from which a blocker counts in ``unblocked_by``."""
    number = issue["number"]
    if blockers:
        unblocked_at = max(ref["closed_at"] or "" for ref in blockers) or None
        if since is None:
            unblocked_by = [ref["number"] for ref in blockers if (ref["closed_at"] or "") == (unblocked_at or "")]
        else:
            unblocked_by = [ref["number"] for ref in blockers if (ref["closed_at"] or "") >= since]
        abandoned = [ref["number"] for ref in blockers if ref["state_reason"] == "not_planned"]
        parts = [f"unblocked by {_numbers(unblocked_by)} on {_date(unblocked_at)}"]
    else:
        unblocked_at, unblocked_by, abandoned = None, [], []
        prefix = "free follow-up, filed" if issue["parent"] is not None else "filed"
        parts = [f"{prefix} {_date(issue['created_at'])}"]
    parts += [f"⚠ blocker #{n} closed as not planned" for n in abandoned]
    if in_progress:
        parts.append(f"🔧 in progress (branch QS_{number})")
    return {
        "number": number,
        "title": issue["title"],
        "lane": axes["lane"],
        "kind": axes["kind"],
        "target": axes["target"],
        "parent": issue["parent"],
        "created_at": issue["created_at"],
        "unblocked_at": unblocked_at,
        "unblocked_by": unblocked_by,
        "abandoned_blockers": abandoned,
        "in_progress": in_progress,
        "why": _SEPARATOR.join(parts),
    }


def _closed_now(ref: dict[str, Any], now: str) -> dict[str, Any]:
    """A blocker GitHub still shows open, counted as closed (done) at ``now``."""
    return {**ref, "state": "closed", "state_reason": "", "closed_at": now}


def rank(
    issues: Sequence[dict[str, Any]],
    in_progress: set[int] | None,
    unblocked_by: int | None,
    now: str,
) -> dict[str, Any]:
    """The JSON of :func:`main` without ``table``, from :func:`issue_links.read_open_issues`.

    ``in_progress`` is ``None`` when the branches could not be read: then
    nothing is marked and ``pick`` is ``None``. ``warnings`` holds one
    line per issue with a hidden blocker (in ``unblocked_by`` mode, only
    for issues that have ``unblocked_by`` among their blockers).
    """
    marked = in_progress or set()
    unblocked: list[dict[str, Any]] = []
    roots: list[dict[str, Any]] = []
    still_blocked: list[dict[str, Any]] = []
    warnings: list[str] = []
    for issue in issues:
        axes = targets.parse_axes(issue["labels"])
        if axes["scale"] == "epic":
            continue
        blockers = list(issue["blocked_by"])
        since: str | None = None
        if unblocked_by is not None:
            mine = [ref for ref in blockers if ref["number"] == unblocked_by]
            if not mine:
                continue
            if mine[0]["state"] != "closed":
                blockers = [_closed_now(ref, now) if ref["number"] == unblocked_by else ref for ref in blockers]
            since = next(ref["closed_at"] or "" for ref in blockers if ref["number"] == unblocked_by)
        hidden = issue["hidden_blockers"]
        if hidden:
            warnings.append(f"#{issue['number']} has a blocker this token cannot see")
        open_blockers = [ref["number"] for ref in blockers if ref["state"] != "closed"]
        if open_blockers or hidden:
            if unblocked_by is None:
                still_blocked.append(
                    {
                        "number": issue["number"],
                        "title": issue["title"],
                        "open_blockers": open_blockers,
                        "hidden_blockers": hidden,
                    }
                )
            continue
        entry = _entry(issue, axes, blockers, since, issue["number"] in marked)
        (unblocked if blockers else roots).append(entry)
    unblocked.sort(key=lambda e: (e["unblocked_at"] or "", e["number"]), reverse=True)
    roots.sort(key=lambda e: (e["created_at"], e["number"]), reverse=True)
    kept: list[dict[str, Any]] = []
    free = 0
    for entry in roots:
        if entry["in_progress"]:
            kept.append(entry)
        elif free < ROOTS_CAP:
            kept.append(entry)
            free += 1
    pick = None
    if in_progress is not None and unblocked_by is None:
        pick = next(
            (e["number"] for e in unblocked if not e["in_progress"] and not e["abandoned_blockers"] and e["lane"]),
            None,
        )
    return {"unblocked": unblocked, "roots": kept, "still_blocked": still_blocked, "pick": pick, "warnings": warnings}


def _cell(text: str) -> str:
    """A table cell: ``\\`` escaped first, so that ``\\|`` never ends the cell (review F-002)."""
    return text.replace("\\", "\\\\").replace("|", "\\|")


def _row(entry: dict[str, Any]) -> str:
    kind = f"{entry['kind']} · {entry['target']}" if entry["lane"] else "?"
    parent = entry["parent"]
    parent_cell = f"#{parent['number']} {parent['title']}" if parent else "—"
    cells = [f"#{entry['number']}", entry["title"], kind, parent_cell, entry["why"]]
    return "| " + " | ".join(_cell(cell) for cell in cells) + " |"


def _section(heading: str, entries: list[dict[str, Any]]) -> str:
    lines = [f"### {heading}", "| # | Issue | Type | Parent | Why now |", "|---|---|---|---|---|"]
    return "\n".join(lines + [_row(entry) for entry in entries])


def render_table(result: dict[str, Any], unblocked_by: int | None) -> str:
    """The complete text to print: the sections, the count line, the warnings."""
    parts = []
    if result["unblocked"]:
        parts.append(_section("Unblocked", result["unblocked"]))
    if result["roots"]:
        parts.append(_section("Roots", result["roots"]))
    if not parts:
        parts.append("No issue is ready to start." if unblocked_by is None else "This merge unblocked no issue.")
    waiting = len(result["still_blocked"])
    if unblocked_by is None and waiting:
        noun = "1 issue is" if waiting == 1 else f"{waiting} issues are"
        parts.append(f"{noun} still waiting on a blocker.")
    parts += result["warnings"]
    return "\n\n".join(parts)


class _BadArguments(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Any:  # type: ignore[override]
        raise _BadArguments(message)


def main(argv: Sequence[str] | None = None) -> int:
    parser = _Parser(description="The open issues worth starting, and why.")
    parser.add_argument("--unblocked-by", type=issue_links.positive, default=None, metavar="N")
    parser.add_argument("--text", action="store_true", help="print the table alone, as plain text")
    try:
        args = parser.parse_args(argv)
    except _BadArguments as exc:
        output_json({"error": "bad arguments", "detail": str(exc)})
        return 2
    try:
        issues = issue_links.read_open_issues()
    except _READ_ERRORS as exc:
        output_json({"error": "the open issues could not be read", "detail": str(exc) or repr(exc)})
        return 1
    in_progress, warning = in_progress_branches()
    result = rank(issues, in_progress, args.unblocked_by, _now())
    if warning:
        result["warnings"].append(warning)
    table = render_table(result, args.unblocked_by)
    if args.text:
        print(table)
        return 0
    output_json(
        {
            "unblocked": result["unblocked"],
            "roots": result["roots"],
            "still_blocked": result["still_blocked"],
            "pick": result["pick"],
            "table": table,
            "warnings": result["warnings"],
        }
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

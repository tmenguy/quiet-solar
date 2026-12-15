#!/usr/bin/env python3
"""Create a GitHub issue for a story or bug, optionally linked to its task.

Usage:
    python SPHarness/scripts/create_issue.py --title "..." [--body "..."] [--labels bug]
        [--parent P] [--blocked-by M[,M...]]

Output: JSON with issue number and URL.

``--parent`` makes the new issue a sub-issue of ``P`` (its filiation),
``--blocked-by`` records what it must wait for. The links are made by
:mod:`issue_links` in this same command, right after the issue is
created. The output then gains ``"links"`` (see ``issue_links.py add``).

Exit codes (they predate the convention of :mod:`utils`, and the prompts
read them): 0 = done; 1 = nothing was created; 2 = bad arguments, or
project settings that cannot give the prefix (QS-521: the JSON stop
``bad project settings``, its line on stderr) — nothing run; 3 = the
issue was created but a link failed — the JSON
still carries ``issue_number``; retry with
``python SPHarness/scripts/issue_links.py add``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from typing import Any

import issue_links  # type: ignore[import-not-found]
import task_names  # type: ignore[import-not-found]

from utils import output_json, run_gh  # type: ignore[import-not-found]

_LINK_ERRORS = (issue_links.LinkError, OSError, subprocess.SubprocessError)


def _link(issue_number: int, parent: int | None, blocked_by: list[int]) -> list[dict[str, Any]]:
    """Link the new issue; never raises the errors it expects."""
    try:
        return issue_links.add_links(issue_number, parent=parent, blocked_by=blocked_by)
    except _LINK_ERRORS as exc:
        detail = str(exc) or repr(exc)
        requested = [("parent", parent)] if parent is not None else []
        requested += [("blocked_by", m) for m in dict.fromkeys(blocked_by)]
        return [{"type": kind, "target": target, "status": "failed", "detail": detail} for kind, target in requested]


def create_linked(
    title: str, body: str, labels: list[str], parent: int | None, blocked_by: list[int]
) -> dict[str, Any]:
    """Create an issue, then link it; the one way the pipeline files an issue.

    Returns ``{"error", "detail"}`` — with no ``issue_number`` — when
    ``gh issue create`` exits non-zero. Otherwise returns the issue dict
    (``issue_number``, ``url``, ``branch``, ``title``), with ``links``
    when a parent or a blocker was asked for. ``--label`` is emitted only
    for a non-empty ``labels``. An ``OSError`` or ``SubprocessError`` of
    the create call propagates, and so does the ``ValueError`` of an
    issue URL that cannot be parsed; the linking never raises the errors
    it expects.
    """
    cmd = ["issue", "create", "--title", title, "--body", body]
    if labels:
        cmd.extend(["--label", ",".join(labels)])

    result = run_gh(cmd, check=False)
    if result.returncode != 0:
        return {"error": "Failed to create issue", "detail": result.stderr.strip()}

    # Parse issue URL from output
    url = result.stdout.strip()
    # Extract issue number from URL like https://github.com/user/repo/issues/42
    issue_number = int(url.rstrip("/").split("/")[-1])

    out: dict[str, Any] = {
        "issue_number": issue_number,
        "url": url,
        "branch": task_names.names().branch(issue_number),
        "title": title,
    }
    if parent is None and not blocked_by:
        return out

    out["links"] = _link(issue_number, parent, blocked_by)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Create GitHub issue")
    parser.add_argument("--title", required=True, help="Issue title")
    parser.add_argument("--body", default="", help="Issue body text")
    parser.add_argument("--labels", default="", help="Comma-separated labels")
    parser.add_argument("--parent", type=issue_links.positive, default=None, help="Parent issue (sub-issue link)")
    parser.add_argument(
        "--blocked-by",
        type=issue_links.positive_list,
        action="extend",
        default=None,
        help="Comma-separated blocking issues; the flag may be repeated",
    )
    args = parser.parse_args()
    task_names.require_names()  # QS-521: before gh issue create, which would file an issue the names cannot follow

    labels = args.labels.split(",") if args.labels else []
    out = create_linked(args.title, args.body, labels, args.parent, args.blocked_by or [])
    output_json(out)
    if "error" in out:
        sys.exit(1)
    if any(link["status"] == "failed" for link in out.get("links", [])):
        sys.exit(3)


if __name__ == "__main__":
    main()

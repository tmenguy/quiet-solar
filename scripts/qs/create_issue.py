#!/usr/bin/env python3
"""Create a GitHub issue for a story or bug, optionally linked to its task.

Usage:
    python scripts/qs/create_issue.py --title "..." [--body "..."] [--labels bug]
        [--parent P] [--blocked-by M[,M...]]

Output: JSON with issue number and URL.

QS-467: ``--parent`` makes the new issue a sub-issue of ``P`` (its
filiation), ``--blocked-by`` records what it must wait for. The links are
made by :mod:`issue_links` in this same command, right after the issue is
created, and the issue's text copy of its links is written. The output
then gains ``"links"`` and ``"text"`` (see ``issue_links.py add``).

Exit codes: 0 = done; 1 = nothing was created; 2 = bad arguments,
nothing run; 3 = the issue was created but the linking did not fully
succeed — the JSON still carries ``issue_number``; retry with
``python scripts/qs/issue_links.py add``.

Without the two flags, the output and the ``gh`` commands run are those
of before QS-467, byte for byte.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from typing import Any

import issue_links  # type: ignore[import-not-found]

from utils import output_json, run_gh  # type: ignore[import-not-found]

_LINK_ERRORS = (issue_links.LinkError, OSError, subprocess.SubprocessError)


def _link(issue_number: int, parent: int | None, blocked_by: list[int]) -> tuple[list[dict[str, Any]], str]:
    """Link the new issue and write its text copy; never raises the errors it expects."""
    try:
        links = issue_links.add_links(issue_number, parent=parent, blocked_by=blocked_by)
    except _LINK_ERRORS as exc:
        detail = str(exc) or repr(exc)
        requested = [("parent", parent)] if parent is not None else []
        requested += [("blocked_by", m) for m in dict.fromkeys(blocked_by)]
        failed = [{"type": kind, "target": target, "status": "failed", "detail": detail} for kind, target in requested]
        return failed, "failed"
    try:
        text = issue_links.sync_text(issue_number, known=links)
    except _LINK_ERRORS as exc:
        print(f"issue #{issue_number}: the text copy of its links could not be written: {exc}", file=sys.stderr)
        text = "failed"
    return links, text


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

    # Build gh command
    cmd = ["issue", "create", "--title", args.title, "--body", args.body]
    if args.labels:
        cmd.extend(["--label", args.labels])

    result = run_gh(cmd, check=False)
    if result.returncode != 0:
        output_json({"error": "Failed to create issue", "detail": result.stderr.strip()})
        sys.exit(1)

    # Parse issue URL from output
    url = result.stdout.strip()
    # Extract issue number from URL like https://github.com/user/repo/issues/42
    issue_number = int(url.rstrip("/").split("/")[-1])

    out: dict[str, Any] = {
        "issue_number": issue_number,
        "url": url,
        "branch": f"QS_{issue_number}",
        "title": args.title,
    }
    if args.parent is None and not args.blocked_by:
        output_json(out)
        return

    links, text = _link(issue_number, args.parent, args.blocked_by or [])
    out["links"] = links
    out["text"] = text
    output_json(out)
    if text == "failed" or any(link["status"] == "failed" for link in links):
        sys.exit(3)


if __name__ == "__main__":
    main()

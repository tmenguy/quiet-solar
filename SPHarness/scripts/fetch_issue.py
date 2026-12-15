#!/usr/bin/env python3
"""Fetch an existing GitHub issue's details.

Usage:
    python SPHarness/scripts/fetch_issue.py --issue 42

Output: JSON with issue number, title, body, labels, state, the parsed
lane axes (``kind``/``target``/``lane``) and ``declaration_complete``.
The axis parsing and the declaration truth table live in :mod:`targets`.

Exit codes: 0 = done; 2 = bad arguments, the issue could not be read, or
the project settings cannot give the prefix (QS-521, ``bad project
settings``) — an ``{"error", "detail"}`` object.
"""

from __future__ import annotations

import argparse
import sys

import targets
import task_names

from utils import IssueReadError, output_json, read_issue


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch GitHub issue details")
    parser.add_argument("--issue", required=True, type=int, help="GitHub issue number")
    args = parser.parse_args()
    task_names.require_names()

    try:
        data = read_issue(args.issue, "number,title,body,labels,state")
    except IssueReadError as exc:
        output_json({"error": exc.error, "detail": exc.detail})
        sys.exit(2)
    label_names = data["labels"]

    axes = targets.parse_axes(label_names)
    declaration_ok, _missing, _message = targets.validate_declaration(label_names)

    output_json(
        {
            "issue_number": data["number"],
            "title": data["title"],
            "body": data["body"],
            "labels": label_names,
            "state": data["state"],
            "kind": axes["kind"],
            "target": axes["target"],
            "lane": axes["lane"],
            "declaration_complete": declaration_ok,
            "branch": task_names.names().branch(data["number"]),
        }
    )


if __name__ == "__main__":
    main()

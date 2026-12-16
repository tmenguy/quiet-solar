#!/usr/bin/env python3
"""Create a pull request.

Usage:
    python SPHarness/scripts/create_pr.py --title "..." --summary "..." [--issue N]

Output: JSON with PR number and URL.

The body is the ``## Summary`` (the ``--summary`` text), the
``Fixes #<issue>`` line and a ``Story: <story path>`` line when the issue
is known (``--issue``, else the branch), the ``## Lane note`` when there
is one, and the generated-by footer — nothing else: the PR body shows no
evidence (QS-572).

ONE ``gh issue view N --json labels`` call (issued before the PR lookup
and the push) feeds two things:

- **The PR's base** (QS-540): the task's base branch, its issue's
  ``base:<branch>`` label, else the project's setting ``base_branch``;
  ``gh pr create --base <base>``. Without an issue (no ``--issue`` and a
  branch that is not a task's), the setting. When the labels cannot be
  read, or hold two ``base:`` labels or an invalid one, the base is
  unknown: the script stops, nothing pushed — after reporting a PR that
  already exists.
- **Lane note**: the files changed since ``origin/<base>`` are classified
  against the issue's declared ``target:*`` label; when the diff crosses
  targets, a ``## Lane note`` section listing the crossing files verbatim
  is injected into the PR body, recomputed from ``targets.classify``.

Whenever an issue is resolved the body holds ``Fixes #<issue>``, and
never a ``Refs`` line of the script's own; no issue is refused for its
lane labels.

Exit codes: 0 = done; 2 = bad arguments, the push or the PR creation
failed, the task's base is unknown (``the task's base is unknown``,
before the push), or the project settings cannot give the prefix, the
base or the worktree's paths (QS-521, QS-540, QS-620: ``bad project
settings``, before any gh call or the push) — an ``{"error", "detail"}`` object.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import project_settings  # type: ignore[import-not-found]
import targets
import task_base  # type: ignore[import-not-found]
import task_names  # type: ignore[import-not-found]

from utils import (
    IssueReadError,
    find_pr_for_branch,
    get_changed_files,
    get_current_branch,
    get_issue_from_branch,
    get_repo_root,
    output_json,
    read_issue,
    run_gh,
    run_git,
)


def _fetch_issue(issue: int) -> tuple[list[str] | None, str]:
    """The issue's label names and ``""``, or ``None`` and why they cannot be read.

    ``None`` leaves the task's base unknown: the script stops before the
    push (QS-540 D16), once a PR that already exists is reported.
    """
    try:
        return read_issue(issue)["labels"], ""
    except IssueReadError as exc:
        return None, f"{exc.error}: {exc.detail}"


def _lane_note(labels: list[str], changed: list[str], tree: Path) -> str:
    """Return the ``## Lane note`` section for the PR body, or ``""``; ``tree``'s setting ``paths`` classifies."""
    declared = targets.parse_axes(labels)["target"]
    if not declared:
        return ""
    opposite = "product" if declared == "factory" else "factory"
    crossing = [f for f in changed if targets.classify(f, tree) == opposite]
    if not crossing:
        return ""
    file_list = "".join(f"- `{f}`\n" for f in crossing)
    return (
        "\n## Lane note\n"
        f"This task declares `target:{declared}` but the diff touches "
        f"{opposite}-classified files:\n\n"
        f"{file_list}\n"
        f"Verify these serve the declared {declared} purpose "
        "(purpose, not path, is the classifier). If the "
        f"{opposite}-side portion is substantial, consider splitting "
        "the issue.\n"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create pull request")
    parser.add_argument("--title", required=True, help="PR title (under 70 chars)")
    parser.add_argument("--summary", required=True, help="1-3 bullet summary")
    parser.add_argument("--issue", type=int, default=None, help="GitHub issue number")
    return parser


def _body(summary: str, issue: int | None, story: str, lane_section: str) -> str:
    """The PR body: the summary, the issue and story lines, the Lane note, the footer."""
    parts = [f"## Summary\n{summary}\n"]
    if issue:
        parts.append(f"Fixes #{issue}\nStory: {story}\n")
    if lane_section:
        parts.append(lane_section.strip("\n") + "\n")
    parts.append("---\nGenerated with [Claude Code](https://claude.com/claude-code)")
    return "\n".join(parts)


def main() -> None:
    args = build_parser().parse_args()
    names = task_names.require_names()
    setting = task_base.require_setting(project_settings.main_checkout_of(os.getcwd()), names)

    tree = get_repo_root()
    targets.require_paths(tree)

    branch = get_current_branch()
    issue = args.issue or get_issue_from_branch(branch)

    # The one `gh issue view` call: its labels give the task's base and feed
    # the Lane note (the declared target). Fetched before the PR lookup and
    # the push, as it always was.
    issue_labels, unread = _fetch_issue(issue) if issue else (None, "")

    # Check for existing PR to prevent duplicates
    existing = find_pr_for_branch(branch)
    if existing:
        output_json(
            {
                "pr_number": existing["pr_number"],
                "url": existing["url"],
                "branch": branch,
                "issue": issue,
                "already_existed": True,
            }
        )
        return

    # QS-540 D16: a PR opened against the wrong branch is worse than a re-run.
    try:
        base = task_base.of_task(issue_labels, setting, names) if not unread else None
    except task_base.TaskBaseError as exc:
        base, unread = None, f"#{issue}: {exc}"
    if base is None:
        output_json({"error": "the task's base is unknown", "detail": unread})
        sys.exit(2)

    # Push branch
    push_result = run_git(["push", "-u", "origin", branch], check=False)
    if push_result.returncode != 0:
        output_json({"error": "Push failed", "detail": push_result.stderr.strip()})
        sys.exit(2)

    # The Lane note compares the changed files with the issue's declared target.
    lane_section = _lane_note(issue_labels, get_changed_files(base), tree) if issue_labels is not None else ""
    body = _body(args.summary, issue, names.story_path(issue) if issue else "", lane_section)

    cmd = ["pr", "create", "--title", args.title, "--base", base, "--body", body]
    result = run_gh(cmd, check=False)

    if result.returncode != 0:
        output_json({"error": "PR creation failed", "detail": result.stderr.strip()})
        sys.exit(2)

    url = result.stdout.strip()
    pr_number = int(url.rstrip("/").split("/")[-1])

    output_json(
        {
            "pr_number": pr_number,
            "url": url,
            "branch": branch,
            "issue": issue,
        }
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Create a pull request with the standard template.

Usage:
    python scripts/qs/create_pr.py --title "..." --summary "..." [--issue N] [--risk CRITICAL]

Output: JSON with PR number and URL.

One machine-owned addition, fed by ONE ``gh issue view N --json labels``
call (issued before the PR lookup and the push):

- **Lane note**: the changed files are classified against the issue's
  declared ``target:*`` label; when the diff crosses targets, a
  ``## Lane note`` section listing the crossing files verbatim is
  injected into the PR body, recomputed from ``targets.classify``.

Whenever an issue is resolved the body holds ``Fixes #<issue>``, and
never a ``Refs`` line of the script's own; no issue is refused for its
labels. A failing/unparseable issue lookup degrades to the plain body
(no note) rather than blocking the PR.

Exit codes: 0 = done; 2 = bad arguments, the push or the PR creation
failed, or the project settings cannot give the prefix (QS-521, ``bad
project settings``, before any git or gh call) — an ``{"error",
"detail"}`` object.
"""

from __future__ import annotations

import argparse
import sys

import targets
import task_names  # type: ignore[import-not-found]

from utils import (
    IssueReadError,
    detect_risk_level,
    find_pr_for_branch,
    get_changed_files,
    get_current_branch,
    get_issue_from_branch,
    output_json,
    read_issue,
    run_gh,
    run_git,
)


def _fetch_issue(issue: int) -> list[str] | None:
    """The issue's label names, or ``None`` when they cannot be read.

    ``None`` leaves the PR body without a Lane note: a failed lookup
    never blocks the PR.
    """
    try:
        return read_issue(issue)["labels"]
    except IssueReadError:
        return None


def _lane_note(labels: list[str], changed: list[str]) -> str:
    """Return the ``## Lane note`` section for the PR body, or ``""``."""
    declared = targets.parse_axes(labels)["target"]
    if not declared:
        return ""
    opposite = "product" if declared == "factory" else "factory"
    crossing = [f for f in changed if targets.classify(f) == opposite]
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Create pull request")
    parser.add_argument("--title", required=True, help="PR title (under 70 chars)")
    parser.add_argument("--summary", required=True, help="1-3 bullet summary")
    parser.add_argument("--issue", type=int, default=None, help="GitHub issue number")
    parser.add_argument("--risk", default=None, help="Risk level override: CRITICAL, HIGH, MEDIUM, LOW")
    args = parser.parse_args()
    task_names.require_names()

    branch = get_current_branch()
    issue = args.issue or get_issue_from_branch(branch)

    # The one `gh issue view` call: its labels feed the Lane note (the
    # declared target). Fetched before the PR lookup and the push, as it
    # always was; a failure only drops the note.
    issue_labels = _fetch_issue(issue) if issue else None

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

    # Push branch
    push_result = run_git(["push", "-u", "origin", branch], check=False)
    if push_result.returncode != 0:
        output_json({"error": "Push failed", "detail": push_result.stderr.strip()})
        sys.exit(2)

    # Detect risk from changed files
    changed = get_changed_files()
    risks = [args.risk] if args.risk else detect_risk_level(changed)

    # Build risk checkboxes
    risk_lines = []
    for level in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
        checked = "x" if level in risks else " "
        labels = {
            "CRITICAL": "solver, constraints, charger budgeting",
            "HIGH": "load base, constants, orchestration",
            "MEDIUM": "device-specific: car, person, battery, solar",
            "LOW": "platforms, UI, docs",
        }
        risk_lines.append(f"- [{checked}] {level} ({labels[level]})")

    # Build PR body
    fixes_line = f"\nFixes #{issue}\n" if issue else ""
    lane_section = _lane_note(issue_labels, changed) if issue_labels is not None else ""
    body = f"""## Summary
{args.summary}
{fixes_line}
## Testing
- [x] Tests added/updated for new behavior
- [x] 100% coverage verified
- [x] No flaky tests introduced

## Code quality
- [x] Ruff passes (lint + format)
- [x] MyPy passes
- [x] No new `# type: ignore` or `noqa` without justification

## Risk assessment
{chr(10).join(risk_lines)}
{lane_section}
---
Generated with [Claude Code](https://claude.com/claude-code)"""

    cmd = ["pr", "create", "--title", args.title, "--body", body]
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
            "risks": risks,
        }
    )


if __name__ == "__main__":
    main()

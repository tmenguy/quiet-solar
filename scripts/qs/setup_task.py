#!/usr/bin/env python3
"""Create a branch + worktree for a task and emit the launcher.

Usage::

    python scripts/qs/setup_task.py <issue_number> --title "..."
        [--no-worktree] [--next-cmd "/create-plan"]
        [--despite-blockers]

Output: JSON containing worktree path, branch, and the launcher payload
(``new_context`` is the shell command the agent should surface to the
user), plus ``links_warning`` (``""``, or why the issue's links could
not be read — no blocker was checked then).

An unknown ``--next-cmd`` is refused before any ``gh`` or git call.
Before any branch or worktree, the issue's blockers are checked: an open
blocker, or one closed as "not planned", stops the setup for the user's
decision — unless ``--despite-blockers``.

Exit codes (they predate the convention of :mod:`utils`, and the
setup-task prompt reads them): 0 = done; 1 = a failure (a JSON
``error``, an unknown phase included); 3 = stopped for the user's
decision (a JSON ``{"stop": "open_blockers" | "abandoned_blockers",
"issue", "blockers"}``).
"""

from __future__ import annotations

import argparse
import subprocess
import sys

import issue_links  # type: ignore[import-not-found]
import targets  # type: ignore[import-not-found]
from launchers import claude as claude_launcher  # type: ignore[import-not-found]
from launchers.phases import (  # type: ignore[import-not-found]
    UnknownPhaseError,
    phase_name,
    resolve_agent_for_next_cmd,
)

from utils import (  # type: ignore[import-not-found]
    IssueReadError,
    get_main_worktree,
    get_worktree_dir,
    output_json,
    read_issue,
    run_git,
)


def check_declaration(issue: int) -> list[str]:
    """Refuse to proceed unless ``issue`` carries a complete lane declaration.

    Returns the issue's label names so the caller can render the agents
    and pick the launcher's lane without a second ``gh`` call.

    Runs before any branch or worktree work. The validity rule lives in
    :func:`targets.validate_declaration`; the refusal message carries the
    exact ``gh issue edit`` backfill commands.
    """
    try:
        labels = read_issue(issue)["labels"]
    except IssueReadError as exc:
        output_json({"error": exc.error, "detail": exc.detail})
        sys.exit(1)

    ok, missing, message = targets.validate_declaration(labels)
    if not ok:
        output_json({
            "error": f"issue #{issue} has no complete lane declaration — refusing to proceed",
            "missing": missing,
            "detail": message.replace("<N>", str(issue)),
        })
        sys.exit(1)
    return labels


_LINK_ERRORS = (issue_links.LinkError, OSError, subprocess.SubprocessError)


def _stop(kind: str, issue: int, blockers: list[dict]) -> None:
    output_json({
        "stop": kind,
        "issue": issue,
        "blockers": [
            {key: ref[key] for key in ("number", "title", "state", "state_reason", "closed_at")}
            for ref in blockers
        ],
    })
    sys.exit(3)


def check_links(issue: int, despite: bool) -> str:
    """Check the issue's blockers, before any git command; return ``links_warning``.

    When the links cannot be read, the warning says why and setup goes
    on: no blocker was checked. Otherwise the warning is ``""`` and,
    unless ``despite``: an open blocker prints the ``open_blockers`` stop
    object (the open and the abandoned blockers) and exits 3; else a
    blocker closed as ``not_planned`` prints the ``abandoned_blockers``
    stop object and exits 3.
    """
    try:
        links = issue_links.read_links(issue)
    except _LINK_ERRORS as exc:
        return f"the links of #{issue} could not be read ({str(exc) or repr(exc)}); no blocker was checked"
    if not despite:
        blockers = links["blocked_by"]
        abandoned = [ref for ref in blockers if ref["state_reason"] == "not_planned"]
        if any(ref["state"] != "closed" for ref in blockers):
            _stop("open_blockers", issue, [ref for ref in blockers if ref["state"] != "closed" or ref in abandoned])
        if abandoned:
            _stop("abandoned_blockers", issue, abandoned)
    return ""


def _fail_render(exc: Exception, work_dir: str, issue: int, title: str, next_cmd: str) -> None:
    """Emit the JSON render-failure error and exit 1.

    The branch/worktree already exist, so the remedy is to render by hand
    and then rebuild the launcher payload from the existing worktree — the
    ``detail`` names both commands verbatim, with the real next phase.
    """
    phase = phase_name(next_cmd)
    output_json({
        "error": "agent render failed",
        "detail": (
            f"{exc}. Remedy: python scripts/qs/render_agents.py --work-dir "
            f"{work_dir}, then python scripts/qs/next_step.py --next-cmd "
            f"{phase} --work-dir {work_dir} --issue {issue} --title "
            f"{title!r} for the launcher"
        ),
    })
    sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create branch + worktree for a task")
    parser.add_argument("issue_number", type=int, help="GitHub issue number")
    parser.add_argument("--title", default=None, help="Issue/story title for display")
    parser.add_argument("--no-worktree", action="store_true", help="Branch only — no worktree")
    parser.add_argument(
        "--next-cmd",
        default="/create-plan",
        help="Slash command to surface for the next phase.",
    )
    parser.add_argument(
        "--despite-blockers",
        action="store_true",
        help="Set the issue up even when a blocker is open or was closed as not planned.",
    )
    args = parser.parse_args()

    # An unknown phase is refused before any `gh` or git call — it would
    # otherwise cut a worktree for a launcher that cannot be built.
    try:
        resolve_agent_for_next_cmd(args.next_cmd)
    except UnknownPhaseError as exc:
        output_json({
            "error": f"unknown phase '{exc.value}' — refusing to set up",
            "detail": "known phases: " + ", ".join(sorted(exc.known)),
        })
        sys.exit(1)

    issue = args.issue_number
    branch = f"QS_{issue}"

    # An issue must be born in exactly one lane; refuse an
    # undeclared/inconsistent one before touching git. The labels also
    # feed the render and the launcher's lane — no extra `gh` call.
    labels = check_declaration(issue)
    # Stop on an open or abandoned blocker (exit 3) — before any git command.
    links_warning = check_links(issue, args.despite_blockers)

    main_dir = get_main_worktree()

    run_git(["fetch", "origin"], cwd=str(main_dir))

    if args.no_worktree:
        result = run_git(["branch", branch, "origin/main"], cwd=str(main_dir), check=False)
        if result.returncode != 0 and "already exists" not in result.stderr:
            output_json({"error": "Failed to create branch", "detail": result.stderr.strip()})
            sys.exit(1)
        work_dir = str(main_dir)
    else:
        setup_script = main_dir / "scripts" / "worktree-setup.sh"
        result = subprocess.run(
            ["bash", str(setup_script), str(issue)],
            capture_output=True,
            text=True,
            cwd=str(main_dir),
        )
        if result.returncode != 0:
            output_json({
                "error": "Worktree setup failed",
                "detail": result.stderr.strip() or result.stdout.strip(),
            })
            sys.exit(1)
        work_dir = str(get_worktree_dir(issue))

    title = args.title or f"Issue #{issue}"

    # Render the per-worktree agent files before building the
    # launcher payload, for BOTH the worktree and the --no-worktree branch.
    # The branch/worktree already exist here, so a render failure is fatal —
    # a session would otherwise open with no (or stale) agent definitions.
    # ``fetch=False``: title + labels are already in hand (no second `gh`
    # call). The import is function-local so a missing ``jinja2`` surfaces as
    # ``ImportError`` inside this guard rather than at module import.
    try:
        import render_agents  # noqa: PLC0415 — local so a missing jinja2 is caught here

        render_context = render_agents.build_render_context(
            work_dir, issue=issue, title=title, labels=labels, fetch=False,
        )
        render_agents.render_all(work_dir, context=render_context)
    except ImportError as exc:
        _fail_render(exc, work_dir, issue, title, args.next_cmd)
    except render_agents.RenderError as exc:
        _fail_render(exc, work_dir, issue, title, args.next_cmd)

    launcher_payload = claude_launcher.build_payload(
        work_dir,
        issue,
        title,
        next_cmd=args.next_cmd,
        caller="setup_task",
        # The labels' lane feeds the pin's effortLevel.
        lane=targets.parse_axes(labels)["lane"] or None,
    )

    output_json({
        "issue_number": issue,
        "branch": branch,
        "worktree_path": work_dir,
        "no_worktree": args.no_worktree,
        "links_warning": links_warning,
        **launcher_payload,
    })


if __name__ == "__main__":
    main()

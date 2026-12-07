#!/usr/bin/env python3
"""Emit the handoff payload for the next phase.

A phase ends by calling this script to build the launcher payload of the
phase that follows.

Usage::

    python scripts/qs/next_step.py \\
        --next-cmd "/create-plan" \\
        --work-dir /path/to/worktree \\
        --issue 42 \\
        --title "Story 3.2: foo bar" \\
        [--next-prompt "Begin your phase protocol."]

``--next-cmd`` accepts both ``/create-plan`` and ``create-plan``; it is
resolved through ``launchers/phases.py`` (a static dict, so this script
works from any CWD).

Exit shapes:

- **Argparse errors** (exit 2, stderr banner) — a missing required flag,
  an empty ``--work-dir``.
- **Expected user errors** (exit 1, JSON ``{"error": ..., "value": ...}``
  on stdout) — an unknown phase, an empty / whitespace-only
  ``--next-cmd``, a phase agent with no model policy row.
- **Programmer errors** — any other exception propagates as a traceback.
"""

from __future__ import annotations

import argparse
import sys

from launchers import claude as claude_launcher  # type: ignore[import-not-found]
from launchers.phases import UnknownPhaseError  # type: ignore[import-not-found]
from models import ModelPolicyError  # type: ignore[import-not-found]

from utils import output_json  # type: ignore[import-not-found]


def main() -> None:
    parser = argparse.ArgumentParser(description="Emit the handoff payload for the next phase.")
    parser.add_argument(
        "--next-cmd",
        required=True,
        help=(
            "Phase name for the next step, bare ('create-plan') or with a "
            "leading slash ('/create-plan'). See --next-prompt for an initial "
            "prompt that loads into the new session."
        ),
    )
    parser.add_argument("--work-dir", required=True, help="Worktree the new session should open in")
    parser.add_argument("--issue", type=int, required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument(
        "--next-prompt",
        default=None,
        help="Optional preload prompt for the new session.",
    )
    args = parser.parse_args()

    # In main() rather than an argparse ``type=``: this script reports user
    # errors as JSON, and an argparse type error prints a usage banner.
    if not args.next_cmd.strip():
        output_json({
            "error": "empty next-cmd",
            "value": args.next_cmd,
            "detail": "--next-cmd must be a non-empty, non-whitespace string",
        })
        sys.exit(1)

    if not args.work_dir.strip():
        parser.error("--work-dir must be a non-empty path")
    args.work_dir = args.work_dir.strip()

    # Render the worktree's agent files before the handoff payload so the
    # next session opens with fresh definitions. Warn and continue — a render
    # failure must never break a handoff (the payload's
    # `phase_agent_pinned: false` is the second signal). The import is
    # function-local so a missing ``jinja2`` is caught here as ``ImportError``.
    _render_warn = (
        f"warning: agent render failed; run python scripts/qs/render_agents.py "
        f"--work-dir {args.work_dir}"
    )
    # The lane selects the planning orchestrators' model class, hence the
    # pinned effortLevel and ``phase_model``. Bound before the ``try``: when
    # the render raises, the handoff falls back to the no-lane row, and the
    # warning below tells the user to re-render.
    lane: str | None = None
    try:
        import render_agents  # noqa: PLC0415 — local so a missing jinja2 is caught here

        render_context = render_agents.build_render_context(args.work_dir)
        lane = render_context.get("lane")
        render_agents.render_all(args.work_dir, context=render_context)
        # Independent ``if``s (not ``elif``): each render-degradation reason
        # must surface on its own.
        if render_context["facts_state"] == "unbound":
            print(
                "warning: agent render is task-agnostic (branch does not "
                "resolve to a QS_<N> issue); run python scripts/qs/context.py",
                file=sys.stderr,
            )
        if render_context["facts_state"] == "lookup_failed":
            print(
                "warning: agent render proceeded with lookup_failed task facts; "
                "run python scripts/qs/context.py",
                file=sys.stderr,
            )
        if render_context["lane_protocol_state"] == "file_missing":
            print(
                "warning: agent render could not inline the lane protocol "
                "(lane file missing)",
                file=sys.stderr,
            )
    except ImportError as exc:
        print(f"{_render_warn} ({exc})", file=sys.stderr)
    except render_agents.RenderError as exc:
        print(f"{_render_warn} ({exc})", file=sys.stderr)

    # Only ``UnknownPhaseError`` is caught: any other ``ValueError`` must
    # propagate so a different failure is not misreported as "unknown phase".
    try:
        payload = claude_launcher.build_payload(
            args.work_dir,
            args.issue,
            args.title,
            next_cmd=args.next_cmd,
            next_prompt=args.next_prompt,
            caller="next_step",
            lane=lane,
        )
    except UnknownPhaseError as exc:
        output_json({
            "error": "unknown phase",
            "value": exc.value,
            "known": exc.known,
        })
        sys.exit(1)
    except ModelPolicyError as exc:
        output_json({
            "error": "no model policy row",
            "value": exc.stem,
            "detail": str(exc),
        })
        sys.exit(1)
    output_json(payload)
    sys.exit(0)


if __name__ == "__main__":
    main()

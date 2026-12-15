#!/usr/bin/env python3
"""Hand off to the next phase: render the agents, pin the phase, and with ``--launch`` start its session.

A phase ends by calling this script. Without ``--launch`` it renders the
worktree's agents, writes the phase pin and starts nothing; with it, it
then starts the next phase's session in the background and records it
(``launchers/claude.py``, QS-466).

Usage::

    python SPHarness/scripts/next_step.py \\
        --next-cmd "/create-plan" \\
        --work-dir /path/to/worktree \\
        --issue 42 \\
        --title "Story 3.2: foo bar" \\
        [--launch]

Output: JSON with ``agent``, ``phase_agent_pinned``, ``phase_model``,
``launch_error`` (why the launch failed, else ``null``) and ``message``
(the text to show the user as it is). A failed launch is exit 0.

With or without ``--launch``, a hand-off then sweeps the repository of
``--work-dir`` (QS-498): the background sessions whose worktree is gone
are removed, and the lines that say so, and the notices of the sessions
found archived, follow the launch text after a blank line. A listing that
cannot be read is a ``warning:`` on stderr. An error exit sweeps nothing.

``--next-cmd`` accepts both ``/create-plan`` and ``create-plan``; it is
resolved through ``launchers/phases.py`` (a static dict, so this script
works from any CWD).

Exit shapes:

- **Argparse errors** (exit 2, stderr banner) — a missing required flag,
  an empty ``--work-dir``.
- **Project settings that cannot give the prefix** (exit 2, QS-521) —
  ``{"error": "bad project settings", "detail": ...}`` on stdout and its
  line on stderr, or ``"directory not found"`` for a ``--work-dir`` that
  does not exist; nothing rendered, pinned or started. Checked after the
  empty ``--next-cmd``.
- **Expected user errors** (exit 1, JSON ``{"error": ..., "value": ...}``
  on stdout) — an unknown phase, an empty / whitespace-only
  ``--next-cmd``, a phase agent with no model policy row.
- **Programmer errors** — any other exception propagates as a traceback.
"""

from __future__ import annotations

import argparse
import sys

import harness_env  # type: ignore[import-not-found]
import task_names  # type: ignore[import-not-found]
from launchers import claude as claude_launcher  # type: ignore[import-not-found]
from launchers.phases import UnknownPhaseError  # type: ignore[import-not-found]
from models import ModelPolicyError  # type: ignore[import-not-found]

from utils import main_checkout_of, output_json  # type: ignore[import-not-found]


def main() -> None:
    # QS-589 D5: on an interpreter without jinja2, re-run on the harness's; with none, the render warns (below).
    harness_env.reach("jinja2")
    parser = argparse.ArgumentParser(description="Hand off to the next phase; --launch starts its session.")
    parser.add_argument(
        "--next-cmd",
        required=True,
        help=("Phase name for the next step, bare ('create-plan') or with a leading slash ('/create-plan')."),
    )
    parser.add_argument("--work-dir", required=True, help="Worktree the new session should open in")
    parser.add_argument("--issue", type=int, required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument(
        "--launch",
        action="store_true",
        help="Start the next phase's session (the user said yes); without it nothing is started.",
    )
    args = parser.parse_args()

    # In main() rather than an argparse ``type=``: this script reports user
    # errors as JSON, and an argparse type error prints a usage banner.
    if not args.next_cmd.strip():
        output_json(
            {
                "error": "empty next-cmd",
                "value": args.next_cmd,
                "detail": "--next-cmd must be a non-empty, non-whitespace string",
            }
        )
        sys.exit(1)

    if not args.work_dir.strip():
        parser.error("--work-dir must be a non-empty path")
    args.work_dir = args.work_dir.strip()
    names = task_names.require_names(args.work_dir)

    # Render the worktree's agent files before the handoff payload so the
    # next session opens with fresh definitions. Warn and continue — a render
    # failure must never break a handoff (the payload's
    # `phase_agent_pinned: false` is the second signal). The import is
    # function-local so a missing ``jinja2`` is caught here as ``ImportError``.
    _render_warn = (
        f"warning: agent render failed; run python SPHarness/scripts/render_agents.py --work-dir {args.work_dir}"
    )
    # The lane selects the planning orchestrators' model class, hence the
    # pinned effortLevel and ``phase_model``. Bound before the ``try``: when
    # the render raises, the handoff falls back to the no-lane row, and the
    # warning below tells the user to re-render.
    lane: str | None = None
    try:
        import render_agents  # noqa: PLC0415 — local so a missing jinja2 is caught here

        render_context = render_agents.build_render_context(args.work_dir, names=names)
        lane = render_context.get("lane")
        render_agents.render_all(args.work_dir, context=render_context)
        if render_context["facts_state"] == "unbound":
            print(
                "warning: agent render is task-agnostic (branch does not "
                f"resolve to a {names.branch('<N>')} issue); run python SPHarness/scripts/context.py",
                file=sys.stderr,
            )
        elif render_context["facts_state"] == "lookup_failed":
            print(
                "warning: agent render proceeded with lookup_failed task facts; run python SPHarness/scripts/context.py",
                file=sys.stderr,
            )
    except ImportError as exc:
        print(f"{_render_warn} ({harness_env.explain(exc, 'jinja2')})", file=sys.stderr)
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
            lane=lane,
            launch=args.launch,
        )
    except UnknownPhaseError as exc:
        output_json(
            {
                "error": "unknown phase",
                "value": exc.value,
                "known": exc.known,
            }
        )
        sys.exit(1)
    except ModelPolicyError as exc:
        output_json(
            {
                "error": "no model policy row",
                "value": exc.stem,
                "detail": str(exc),
            }
        )
        sys.exit(1)
    swept = claude_launcher.sweep_and_warn(main_checkout_of(args.work_dir))
    if swept:
        payload["message"] = "\n\n".join([payload["message"], "\n".join(swept)])
    output_json(payload)
    sys.exit(0)


if __name__ == "__main__":
    main()

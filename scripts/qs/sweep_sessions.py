#!/usr/bin/env python3
"""Remove the pipeline's ghost sessions: the background sessions whose worktree is gone (QS-498).

Usage::

    python scripts/qs/sweep_sessions.py

No argument: it sweeps the repository of the current directory, whose
main checkout is the parent of its git common dir. A ghost is a
background session named ``<prefix>_<N> <phase word> …`` whose directory is
named ``<prefix>_<N>``, no longer exists, and sits in the default worktrees
directory or in the one the project settings give now
(``docs/workflow/project-settings.md``); the session this command runs in
is never one. Each ghost is removed (``claude rm``) and leaves its
task's record. The notices of the sessions the archive guard found
archived (``session_guard.py``) are printed once. The setup, the
hand-offs and the finish run the same sweep.

Output: JSON with ``listing_error`` (why ``claude agents --json --all``
could not be read, else ``null``) and ``message``, one line per session
removed, not removed, or found archived; ``No ghost session.`` when there
is none.

Exit codes: 0 = swept (a listing that cannot be read included);
1 = not in a git repository (a JSON ``error``); 2 = bad arguments, or
project settings that cannot give the prefix (QS-521: the JSON stop
``bad project settings``, its line on stderr; nothing is swept).
"""

from __future__ import annotations

import argparse
import os
import sys

import task_names  # type: ignore[import-not-found]
from launchers import claude as claude_launcher  # type: ignore[import-not-found]

from utils import main_checkout_of, output_json  # type: ignore[import-not-found]


def main() -> None:
    argparse.ArgumentParser(description="Remove the background sessions whose worktree is gone.").parse_args()
    # The project of the current directory; a current directory that is gone stops here (QS-521 D14).
    task_names.require_names()
    here = os.getcwd()
    main_dir = main_checkout_of(here)
    if main_dir is None:
        output_json({"error": "not in a git repository", "detail": f"{here} is in no git repository"})
        sys.exit(1)
    result = claude_launcher.sweep(main_dir)
    lines = list(result["lines"])
    if result["listing_error"] is not None:
        lines.insert(
            0,
            f"Warning: the running sessions could not be read ({result['listing_error']}): "
            "no ghost session was looked for.",
        )
    output_json({"listing_error": result["listing_error"], "message": "\n".join(lines) or "No ghost session."})


if __name__ == "__main__":
    main()

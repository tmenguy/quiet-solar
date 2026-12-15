#!/usr/bin/env python3
"""The archive guard: a pipeline session that was archived removes itself (QS-498 C4).

Run by the hooks of ``.claude/settings.json`` — ``SessionStart``,
``PreToolUse`` on ``Bash`` and ``Stop`` — in every session of the
repository, with the hook's JSON on stdin. Archiving a session from the
phone or the desktop app ends its Remote Control, but its process keeps
running; the one signal of it is ``CLAUDE_CODE_BRIDGE_SESSION_ID``, set in
a hook while Remote Control is connected and gone after an archive.

It acts only in a session the pipeline started: the name of
``$CLAUDE_PROJECT_DIR`` is ``<prefix>_<N>``, the prefix being the one the
settings of its main checkout give (QS-521), and the record of ``<N>``
(``launchers/sessions.py``) holds this session — its listing ``id`` starts
``CLAUDE_CODE_SESSION_ID``, or (QS-510) it is the name of
``$CLAUDE_JOB_DIR`` and ``CLAUDE_CODE_SESSION_ID`` is the id the guard
recorded at a ``/clear`` of that job (``guard/<id>.cleared``):
``/clear`` keeps the job and changes the session id. A ``claude`` started
from the session's shell inherits the job but not the id, and registered
none: it is not the session (``launchers.claude.is_guarded_session``).
On ``SessionStart`` with ``source: clear``, the session is the one whose
``id`` is the name of ``$CLAUDE_JOB_DIR`` and whose recorded process
(``guard/<id>.pid``) is ``CLAUDE_PID``: a ``/clear`` keeps the process, a
nested ``claude`` has its own (``launchers.claude.is_clearing_session``).
Then:

- every hook of the session records its ``CLAUDE_PID`` in
  ``guard/<id>.pid`` when it changed;
- ``SessionStart`` with ``source: clear`` records the new session id in
  ``guard/<id>.cleared``, which no ``SessionStart`` deletes;
- ``SessionStart`` (but after a compaction) forgets the session's guard
  state and its archive claim: a session that starts or is woken has not
  connected yet;
- the variable set: the state becomes ``connected``;
- the variable gone, the state ``connected``: the session was archived.
  The state becomes ``archived`` and a notice is written for the next
  sweep (``sweep_sessions.py`` and the pipeline scripts print it), once;
- the variable gone, the state ``archived``: ``claude rm <id>`` is started
  detached, a line on stderr says why, and the shell command is blocked
  (exit 2 for ``PreToolUse``; 0 for the other events).

A session that has not connected yet (no state) is left alone. Anything
the guard cannot read or write leaves it at exit 0, except that a state
or a notice that cannot be written does not stop the removal. The project
settings are read only when the name of ``$CLAUDE_PROJECT_DIR`` has the
shape of a task worktree (``task_names.is_task_dir_shape``); settings
that cannot give the prefix, or a directory that no longer exists, leave
the session alone at exit 0, printing nothing: an archived session is then
not removed until the file is fixed.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

import task_names  # type: ignore[import-not-found]

ARCHIVED = (
    "This session was archived (its Remote Control was ended): the pipeline removes it. "
    "Its commits and its worktree stay."
)


def main() -> int:
    # The cheap checks first: this runs before every shell command of every
    # session of the repository, most of which are not the pipeline's.
    session = os.environ.get("CLAUDE_CODE_SESSION_ID", "")
    project = os.environ.get("CLAUDE_PROJECT_DIR", "")
    if not session or not project or not task_names.is_task_dir_shape(Path(project).name):
        return 0
    # QS-521 D5: the project's names, read only in a directory shaped like a task worktree; settings that
    # cannot give them leave the session alone, so that it can still repair the file.
    import project_settings  # type: ignore[import-not-found]  # noqa: PLC0415

    try:
        issue = task_names.names(project).issue_from_dir(Path(project).name)
    except project_settings.SettingsError:
        return 0
    if issue is None:
        return 0
    try:
        event = json.loads(sys.stdin.read())
    except OSError, ValueError:
        return 0
    if not isinstance(event, dict):
        return 0

    # Only for a task's session, past the cheap checks.
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]  # noqa: PLC0415
    from launchers import sessions  # type: ignore[import-not-found]  # noqa: PLC0415

    # Read without the lock: the launcher replaces the file atomically.
    path = sessions.record_path(project, issue)
    record, problem = sessions.read(path)
    if path is None or problem is not None:
        return 0
    directory = path.parent  # the guard's files sit beside the records
    hook = event.get("hook_event_name")
    cleared = hook == "SessionStart" and event.get("source") == "clear"
    matches = claude_launcher.is_clearing_session if cleared else claude_launcher.is_guarded_session
    entry = next((entry for entry in record["sessions"] if matches(entry["id"], directory)), None)
    if entry is None:
        return 0
    sid = entry["id"]
    if hook == "SessionStart":
        if cleared:
            sessions.write_cleared_session(directory, sid, session)
        if event.get("source") != "compact":
            sessions.forget_guard_state(directory, sid, cleared=False)
    process = os.environ.get("CLAUDE_PID", "")
    if process and sessions.read_session_process(directory, sid) != process:
        sessions.write_session_process(directory, sid, process)
    if hook == "SessionStart":
        return 0

    state = sessions.read_guard_state(directory, sid)
    if os.environ.get("CLAUDE_CODE_BRIDGE_SESSION_ID"):
        if state != "connected":
            sessions.write_guard_state(directory, sid, "connected")
        return 0
    if state is None:
        return 0
    if state == "connected" and sessions.claim_archive(directory, sid):
        sessions.append_notice(
            directory,
            {
                "at": datetime.now(UTC).isoformat(timespec="seconds"),
                "issue": issue,
                "id": sid,
                "phase": entry["phase"],
                "title": entry["title"],
                "short_name": record["short_name"],
                "worktree": project,
            },
        )

    claude_launcher.remove_session_detached(sid)
    print(ARCHIVED, file=sys.stderr)
    return 2 if hook == "PreToolUse" else 0


if __name__ == "__main__":
    sys.exit(main())

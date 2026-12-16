"""Launcher for Claude Code: the phase pin, and the next phase's session (QS-466).

A hand-off ends with one question; on the user's yes, ``build_payload``
starts the next phase's session in the background::

    claude --bg --agent sph-<phase> -n "<title>" --remote-control "<title>" \
        "Start the <phase> phase."

with the worktree as ``cwd`` and ``stdin`` closed. The session runs as the
phase's agent, on that agent's model, in the user's own permission mode,
with Remote Control on: it is listed in the desktop app's sidebar and on
the phone, and starts working at once. ``<title>`` is
``<prefix>_<N> <phase word> <short name>``. Every session started is recorded
(``launchers/sessions.py``) so that the finish removes it.

Every ``claude`` call in this module closes ``stdin``, has a timeout and
never raises: a failed launch is a ``launch_error`` and a command the user
can run by hand. The output parsed (``backgrounded · <id>``,
``claude agents --json``, ``No session matching``) is that of Claude Code
2.1.335; it is read here only.

The sweep (QS-498) removes the background sessions the pipeline started
whose worktree is gone, and gives back the notices of the sessions the
archive guard (``session_guard.py``) found archived.

The pin — ``agent`` and ``effortLevel`` in the worktree's
``.claude/settings.local.json`` — is still written at every hand-off, so a
session opened by hand in the desktop app runs as the phase's agent.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import models  # type: ignore[import-not-found]
import project_settings  # type: ignore[import-not-found]
import task_names  # type: ignore[import-not-found]
from launchers import sessions  # type: ignore[import-not-found]
from launchers.phases import (  # type: ignore[import-not-found]
    PHASE_WORD,
    phase_name,
    phase_word,
    resolve_agent_for_next_cmd,
)

# Separate import block on purpose: ``utils`` is a sibling top-level module
# under ``SPHarness/scripts/``, not part of the ``launchers`` package. Not an isort
# ``I001`` violation — verify with ``ruff check --select I001`` before
# "fixing" it. (``models`` and ``project_settings`` are siblings too, but
# isort sorts them into the block above.)
from utils import is_worktree, last_line  # type: ignore[import-not-found]

# Mode for a freshly created pin file. Owner-only because this file can
# carry an ``env`` block with a token, and because a fresh worktree has no
# existing mode to honour. An existing file's mode is copied, not replaced.
_PRIVATE_MODE = 0o600


def check_cli_floor(
    version_text: str,
    floor: tuple[int, int, int] = models.CLAUDE_CLI_FLOOR,
) -> str | None:
    """Warn if the Claude Code CLI ``version_text`` is below ``floor``.

    Parses a ``MAJOR.MINOR.PATCH`` triple out of ``claude --version`` output
    (e.g. ``"2.1.278 (Claude Code)"`` — deliberately below the floor) into a
    tuple and compares it to ``floor`` — default
    :data:`models.CLAUDE_CLI_FLOOR`, the ``deep`` ``claude-opus-5-5``
    requires (QS-367 S4/E8), referenced from there so the floor and the
    model needing it cannot drift. A triple *tagged* as the build version —
    either suffixed ``(Claude Code)`` or prefixed ``Claude Code`` — wins
    over any earlier bare triple, so an ``"Update available: 2.1.290"``
    banner cannot mask the real build version printed as
    ``"2.1.278 (Claude Code)"`` or ``"Claude Code 2.1.278"``
    (QS-367 S2/N8); absent any tag the first bare triple is used. The scan
    tolerates a leading ``v`` and a banner line before the version. Each
    digit group is bounded to nine digits so a pathological run cannot
    overflow ``int`` (QS-367 N1). Returns a one-line warning string when
    strictly below the floor, else ``None``.

    Pure and total: unparseable input (no dotted triple) returns ``None``
    rather than raising — a best-effort guard must never itself break a
    handoff. The warning names the ``deep`` model from
    :data:`models.MODELS` so a future bump cannot leave the message naming
    the wrong build.
    """
    match = re.search(
        r"(?<![\d.])(\d{1,9})\.(\d{1,9})\.(\d{1,9})\s*\(Claude Code\)"
        r"|Claude Code\s+v?(\d{1,9})\.(\d{1,9})\.(\d{1,9})",
        version_text,
    ) or re.search(r"(?<![\d.])(\d{1,9})\.(\d{1,9})\.(\d{1,9})", version_text)
    if match is None:
        return None
    # The tagged alternation yields six groups (the unmatched branch is all
    # ``None``); the bare fallback yields three. Filter to the three that
    # matched, whichever branch won.
    digits = [g for g in match.groups() if g is not None]
    version = (int(digits[0]), int(digits[1]), int(digits[2]))
    if version >= floor:
        return None
    floor_s = ".".join(str(part) for part in floor)
    version_s = ".".join(str(part) for part in version)
    deep_model = models.model_for("deep")
    return (
        f"warning: the `claude` on PATH is Claude Code {version_s}, below "
        f"{floor_s}; the `deep` agents pin `{deep_model}`, which needs ≥ "
        f"{floor_s} (older builds 400 on it). Upgrade the CLI (`claude` will "
        f"fail mid-fan-out until you do)."
    )


def _warn_if_cli_below_floor() -> None:
    """Best-effort: warn on stderr if the local ``claude`` CLI predates the floor.

    Runs ``claude --version`` with a short timeout and hands the output to
    :func:`check_cli_floor`. Any failure — binary missing
    (``FileNotFoundError``), a timeout, a non-UTF-8 shim whose output raises
    ``UnicodeDecodeError`` (a ``ValueError``; guarded belt-and-braces despite
    ``errors="replace"``), or any other ``OSError`` / ``SubprocessError`` —
    is swallowed silently; the guard must never block or alter the payload.
    ``stdin`` is closed (``DEVNULL``) so the child cannot inherit the
    caller's stdin, and both streams are concatenated and scanned (some
    builds print the version to ``stderr``, or a banner to ``stdout`` ahead
    of it, so scanning only the first non-empty stream would miss it —
    QS-367 S2). Only a successfully parsed, below-floor version prints, and
    only to ``sys.stderr`` (``stdout`` carries the JSON payload), matching
    how the render warnings behave.
    """
    try:
        proc = subprocess.run(
            ["claude", "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        # Inside the ``try`` on purpose: ``check_cli_floor`` is pure and total
        # for sane input, but a pathological version string could still make
        # ``int()`` raise — the widened ``except`` keeps even that from
        # breaking the handoff (QS-367 N1).
        warning = check_cli_floor(f"{proc.stdout or ''}\n{proc.stderr or ''}")
    except OSError, ValueError, subprocess.SubprocessError:
        return
    if warning is not None:
        print(warning, file=sys.stderr)


def _is_linked_worktree(work_dir: str) -> bool:
    """Return ``True`` if ``work_dir`` is a **linked git worktree**.

    A linked worktree's ``.git`` is a **file** holding a ``gitdir:``
    pointer; the main checkout's — and any second clone's — is a directory,
    and a throwaway path has none. That one ``stat`` is the actual
    containment check, so it runs first.

    ``utils.is_worktree`` alone is **not** sufficient and must not be used
    as if it were: it is ``resolve() != get_main_worktree().resolve()``,
    i.e. "is not the main checkout". It answers ``True`` for any throwaway
    path, and since ``get_main_worktree()`` takes no ``cwd``, even for this
    repo's main checkout when called from inside a different repo. It is
    kept here as the explicit statement of intent, after the real check.
    """
    if not (Path(work_dir) / ".git").is_file():
        return False
    return is_worktree(work_dir)


def _read_settings(target: Path) -> dict | None:
    """Return ``target``'s settings dict, or ``None`` to leave it alone.

    ``None`` means "do not write anything, skip the pin". The user's bytes
    are never modified by this function or by anything downstream of a
    ``None``: this file holds the user's own ``permissions`` decisions, so
    anything we do not fully understand is left alone.

    Three outcomes:

    * **absent** → ``{}``; there is nothing to preserve, so the caller
      writes a fresh file.
    * **present and a JSON object** → the parsed dict, for a shallow merge.
      Decoded as ``utf-8-sig`` so a leading BOM — which several editors
      write by default, and which is *valid* — parses instead of being
      treated as corruption.
    * **anything else** → ``None`` with a warning naming the file, the
      reason, and the remedy. That covers unreadable (``OSError``:
      ``EACCES``, ``EINTR``, a lock, ``EIO`` on a network mount),
      unparseable (``ValueError``, which subsumes ``json.JSONDecodeError``
      *and* ``UnicodeDecodeError``), and parsed-but-not-an-object
      (``null``, ``[1, 2]``, ``"x"`` — a shallow merge would raise outside
      any guard).

    The skip is **terminal, not transient**: nothing repairs the file, so
    every later handoff re-reads it and refuses again. That is why the
    warnings name the remedy explicitly.
    """
    if not target.exists():
        return {}
    try:
        raw = target.read_bytes()
    except OSError as exc:
        print(
            f"warning: could not read {target} ({exc}); leaving it untouched "
            f"and skipping the phase pin — pass --agent, or fix the file's "
            f"permissions to pin it again",
            file=sys.stderr,
        )
        return None
    try:
        parsed = json.loads(raw.decode("utf-8-sig"))
    except ValueError as exc:
        print(
            f"warning: {target} does not parse as JSON ({exc}); leaving it "
            f"untouched and skipping the phase pin — every later handoff "
            f"will skip too until it is repaired; "
            f"`rm {target}` recreates it at 0600",
            file=sys.stderr,
        )
        return None
    if not isinstance(parsed, dict):
        print(
            f"warning: {target} is not a JSON object "
            f"(got {type(parsed).__name__}); leaving it untouched and "
            f"skipping the phase pin — every later handoff will skip too "
            f"until it is repaired; `rm {target}` recreates it at 0600",
            file=sys.stderr,
        )
        return None
    return parsed


def _render(settings: dict, agent: str, effort: str | None) -> str:
    """Return the on-disk form of ``settings`` with ``agent`` (and effort) pinned.

    The writer owns exactly two keys (QS-358): ``agent``, and
    ``effortLevel`` — set to ``effort``, or removed when ``effort`` is
    ``None`` so a ``fast`` phase never inherits the previous phase's level.
    It never writes ``model``; a ``model`` already in the file is the
    user's and is kept.
    """
    merged = {**settings, "agent": agent}
    if effort is None:
        merged.pop("effortLevel", None)
    else:
        merged["effortLevel"] = effort
    return json.dumps(merged, indent=2) + "\n"


def _late_render(target: Path, agent: str, effort: str | None) -> str | None:
    """Re-render from ``target``'s current bytes, or ``None`` to keep the first.

    Shrinks — it does not close — the read-modify-write race against the
    live Claude Code session that owns this file: the handoff normally runs
    from inside a session on this very worktree, so a permission the user
    approves between our first read and the publish would otherwise be
    dropped. Silent by design: the first read already warned about anything
    wrong, and anything unreadable, unparseable or non-object here simply
    leaves the first render standing. ``utf-8-sig`` for the same reason as
    ``_read_settings``.
    """
    try:
        parsed = json.loads(target.read_bytes().decode("utf-8-sig"))
    except OSError, ValueError:
        return None
    if not isinstance(parsed, dict):
        # A live session replaced the object with a non-object between our
        # two reads. Keep the first render rather than merging onto
        # something a shallow merge would raise on.
        return None
    return _render(parsed, agent, effort)


def _write_phase_agent(work_dir: str, agent: str, effort: str | None) -> bool:
    """Pin ``agent`` into ``<work_dir>/.claude/settings.local.json`` (QS-311).

    QS-358: the pin also carries the phase's ``effortLevel`` (``effort``;
    removed when ``None``). Frontmatter ``effort:`` reaches sub-agents but
    not the main session, so this key is the main session's only path. The
    settings pin fixes the **agent**, not the model: frontmatter decides the
    model on the CLI surface (and for sub-agents), while the Claude GUI's
    model picker decides the main session's and must be set by hand — the
    handoff names it as ``phase_model`` (QS-367 E7). A settings ``model``
    key loses to the GUI picker, so this writer never sets one.

    The Claude Code **GUI** has no ``--agent`` flag, so the only way to
    boot a GUI session as a phase orchestrator is the ``agent`` settings
    key, which Claude Code reads at *session* start. Writing it at every
    handoff keeps the worktree pinned to the phase the pipeline just
    handed off to. CLI sessions are unaffected: ``--agent`` overrides the
    setting. See ``SPHarness/docs/harness.md`` → "GUI launch surface
    (Claude Code Desktop)".

    Guards, in this order (the order is load-bearing):

    1. the phase agent file must exist at
       ``<work_dir>/.claude/agents/<agent>.md`` — a pure filesystem check,
       first so it short-circuits before any subprocess. An unknown agent
       name falls back to the default agent *silently*, and the GUI
       displays no agent name, so a bad pin would be invisible. This skip
       warns on stderr: it is a real anomaly, not a designed no-op.
       (Project-scoped agents only; user-scope ``~/.claude/agents/`` is
       out of scope.)
    2. ``work_dir`` must be a **linked worktree** — see
       ``_is_linked_worktree``. Silent: it is the designed no-op for
       ``--no-worktree`` and the main-checkout phases, which the caller
       reports via ``phase_agent_pinned``.

    ``agent`` is always replaced (``effortLevel`` set or removed); every
    other top-level key is preserved
    (shallow merge). This file is **not** machine-written — Claude Code
    persists the user's per-project ``permissions`` decisions (and
    ``model``, ``env``, …) in it. Two consequences, both deliberate:

    * anything we cannot read, or cannot parse as a JSON object, is **left
      exactly as it is** and the pin is skipped;
    * a **symlink** is **refused**, not followed, at any of the three paths
      this function touches: ``.claude``, the settings file, and the temp
      sibling. Those three are the writes, so refusing them keeps the writes
      inside ``work_dir``. (Stated as the enumeration it is, rather than as
      an invariant: an earlier phrasing claimed containment "by
      construction" while the temp was still missing from the list.)

    Best-effort by contract — a handoff must never break because of this
    write, hence the suppressed temp cleanup. Warnings go to
    ``sys.stderr``; ``stdout`` carries the JSON payload that
    ``next_step.py`` callers parse.

    **No ``fsync``** before the replace, matching the project's gate, which
    writes its seed status the same way — the in-repo atomic-write
    precedent. A crash between the write and the replace can therefore
    publish a short file; re-running the handoff repairs it, and diverging
    from the precedent for that is not worth it.

    Returns:
        ``True`` if the file was written, ``False`` on any skip or failure —
        surfaced to callers as the ``phase_agent_pinned`` payload key. The
        handoff prose must not assert the pin without consulting it.
    """
    claude_dir = Path(work_dir) / ".claude"
    if not (claude_dir / "agents" / f"{agent}.md").is_file():
        print(
            f"warning: no {agent}.md under {claude_dir / 'agents'}; not pinning the phase agent",
            file=sys.stderr,
        )
        return False
    if not _is_linked_worktree(work_dir):
        return False

    target = claude_dir / "settings.local.json"
    tmp = target.with_suffix(f"{target.suffix}.{os.getpid()}.tmp")
    # Refuse a symlink at any of the three paths this function writes to or
    # through; never follow one. Each was found the hard way: a link at
    # ``.claude`` let the write land in the main checkout while reporting
    # success, and a link at the *temp* name — reachable via a leftover temp
    # plus a reused PID — sent the merged settings outside the worktree and
    # then renamed the link onto the pin file, leaving the worktree
    # permanently unpinnable. ``write_text`` follows links, so this check is
    # what keeps the writes inside ``work_dir``.
    for suspect in (claude_dir, target, tmp):
        if suspect.is_symlink():
            print(
                f"warning: {suspect} is a symlink; refusing to pin through "
                f"it, because the write would leave the worktree — pass "
                f"--agent instead",
                file=sys.stderr,
            )
            return False

    settings = _read_settings(target)
    if settings is None:
        return False

    content = _render(settings, agent, effort)
    try:
        # Ordinary high-level file operations only: ``write_text`` writes
        # fully or raises, and ``copymode`` is one call for "keep whatever
        # mode the user chose". Hand-rolled descriptor-level writing was
        # tried here and produced two distinct defects (a discarded
        # partial-write result, and a temp that followed a symlink), so it
        # is deliberately not used.
        tmp.write_text(content, encoding="utf-8")
        late = _late_render(target, agent, effort)
        if late is not None and late != content:
            tmp.write_text(late, encoding="utf-8")
        # Non-fatal on purpose: the content is already written and
        # ``os.replace`` needs only directory permission, so a mode failure
        # (``EPERM`` on a chmod-hostile mount, a settings file owned by
        # another uid, or a ``FileNotFoundError`` if the live session
        # replaced ``target`` between the check and the stat) degrades to
        # "published at the default mode" rather than "not pinned at all",
        # which would be permanent for that worktree.
        #
        # It warns, though: silence here is sticky. One failure publishes at
        # ``0o666 & ~umask``, Claude Code may then persist an ``env`` token
        # into that same file, and every later handoff faithfully copies the
        # widened mode forward — so a transient failure would otherwise
        # leave a secrets-bearing file world-readable for good, with an
        # empty stderr and ``phase_agent_pinned: True``.
        try:
            if target.exists():
                shutil.copymode(target, tmp)  # keep a deliberate chmod
            else:
                tmp.chmod(_PRIVATE_MODE)  # fresh file: owner-only
        except OSError as exc:
            print(
                f"warning: could not set the mode of {target} ({exc}); "
                f"publishing it at the default mode rather than skipping "
                f"the pin — check the mode if the file holds secrets",
                file=sys.stderr,
            )
        os.replace(tmp, target)
    except OSError as exc:
        print(f"warning: could not write {target} ({exc})", file=sys.stderr)
        return False
    finally:
        # ``missing_ok=True`` only covers FileNotFoundError; EACCES on the
        # directory or EIO on a network mount would otherwise propagate out
        # of this ``finally`` and break the handoff.
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
    return True


# --------------------------------------------------------------------------- #
# QS-466 — starting the next phase's session
# --------------------------------------------------------------------------- #

LAUNCH_TIMEOUT_S = 60
CLAUDE_TIMEOUT_S = 30
_BACKGROUNDED = re.compile(r"^backgrounded\s+·\s+(\S+)")
_NO_SESSION = "No session matching"
_BY_HAND = "To start it by hand (such a session is not recorded: archiving it does not stop it):"
_MAY_HAVE_STARTED = "It may have started anyway: look for it with claude agents before starting it by hand."


def session_title(issue: int | str, next_cmd: str, short_name: str) -> str:
    """``<prefix>_<N> <phase word> <short name>`` (QS-466 C2, C3)."""
    return task_names.names().session_name(issue, phase_word(next_cmd), short_name)


def launch_argv(agent: str, title: str, next_cmd: str) -> list[str]:
    """The launch command of QS-466 C1: no model, no permission flag."""
    return [
        "claude",
        "--bg",
        "--agent",
        agent,
        "-n",
        title,
        "--remote-control",
        title,
        f"Start the {phase_name(next_cmd)} phase.",
    ]


def manual_command(work_dir: str, argv: list[str]) -> str:
    """One shell line that starts the same session by hand."""
    return f"cd {shlex.quote(work_dir)} && {shlex.join(argv)}"


def _claude(argv: list[str], timeout: int, cwd: str | None = None) -> subprocess.CompletedProcess[str] | str:
    """Run a ``claude`` command; the completed process, or why it could not run (never raises)."""
    try:
        return subprocess.run(
            argv,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError:
        return "claude was not found"
    except subprocess.TimeoutExpired:
        return f"timed out after {timeout} s"
    except (OSError, subprocess.SubprocessError) as exc:
        return str(exc) or repr(exc)


def launch_session(work_dir: str, argv: list[str]) -> tuple[str | None, str | None]:
    """Start the session; ``(short id, None)``, or ``(None, launch_error)``."""
    if not Path(work_dir).is_dir():
        return None, f"no directory {work_dir}"
    result = _claude(argv, LAUNCH_TIMEOUT_S, cwd=work_dir)
    if isinstance(result, str):
        return None, result
    if result.returncode != 0:
        return None, last_line(result)
    lines = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
    for line in lines:
        match = _BACKGROUNDED.match(line)
        if match:
            return match.group(1), None
    return None, f"unexpected output: {lines[0] if lines else '(none)'}"


def listed_sessions() -> dict[str, str | None] | None:
    """The background sessions ``claude agents --json`` lists: ``sessionId`` by short ``id``.

    ``None`` when the listing cannot be read: never to be taken for "nothing is running".
    """
    result = _claude(["claude", "agents", "--json"], CLAUDE_TIMEOUT_S)
    if isinstance(result, str) or result.returncode != 0:
        return None
    try:
        entries = json.loads(result.stdout)
    except ValueError:
        return None
    if not isinstance(entries, list):
        return None
    listed: dict[str, str | None] = {}
    for entry in entries:
        if isinstance(entry, dict) and isinstance(entry.get("id"), str):
            full = entry.get("sessionId")
            listed[entry["id"]] = full if isinstance(full, str) else None
    return listed


def remove_session(session: str, timeout: int = CLAUDE_TIMEOUT_S) -> str | None:
    """``claude rm <id>``: ``None`` when it is gone (removed now, or already); else why it failed."""
    result = _claude(["claude", "rm", session], timeout)
    if isinstance(result, str):
        return result
    if result.returncode == 0 or _NO_SESSION in f"{result.stdout}\n{result.stderr}":
        return None
    return last_line(result)


def _launch_message(
    *, title: str, manual: str, started: str | None, running: str | None, error: str | None, recorded: bool
) -> str:
    if running is not None:
        return (
            f'"{title}" is already running (session {running}). Open it and tell it to go on.\n'
            f"If you archived it, it cannot be opened: remove it with claude rm {running}, then start it again."
        )
    if started is not None:
        lines = [
            f'Started "{title}" (session {started}). It is in the desktop app\'s sidebar and on the phone.',
            f"In a terminal: claude attach {started}",
        ]
        if not recorded:
            lines.append(f"Not recorded: archiving it does not stop it (claude rm {started}).")
        return "\n".join(lines)
    if error is None:
        return f"Not started. {_BY_HAND}\n  {manual}"
    return f"The session did not start: {error}\n{_MAY_HAVE_STARTED}\n{_BY_HAND}\n  {manual}"


def build_payload(
    work_dir: str,
    issue: int | str,
    title: str,
    *,
    next_cmd: str,
    lane: str | None = None,
    short_name: str | None = None,
    launch: bool = False,
) -> dict:
    """Pin the next phase's agent and, with ``launch``, start its session (QS-466 C5).

    Order: the agent (an unknown phase raises ``UnknownPhaseError``, a
    ``ValueError``, before anything runs), the CLI floor warning, the model
    and effort for ``lane``, the pin, then the record: the short name is
    resolved (``short_name``, else the stored one, else the title's first
    three words) and stored. With ``launch``, a session of this phase that
    is recorded and still listed is reported and nothing starts; otherwise
    the session is started and recorded. The pin is always written first.

    A record that cannot be located or saved never fails the call: a
    session that started without being recorded is reported as such.

    Returns ``agent``, ``phase_agent_pinned``, ``phase_model``,
    ``launch_error`` (why the launch failed, else ``None``) and
    ``message`` (the text to show the user as it is).
    """
    agent = resolve_agent_for_next_cmd(next_cmd)
    phase = phase_name(next_cmd)
    # Best-effort CLI floor check: warn to stderr if the local ``claude``
    # predates the build ``claude-opus-5-5`` needs. Never blocks or alters
    # the payload. Runs AFTER the resolution so that an unknown phase raises
    # first and never spawns ``claude``.
    _warn_if_cli_below_floor()
    # ``agent`` is a PHASE_TO_AGENT value here, and every one has a policy
    # row (SPHarness/tests/test_models.py). The model is resolved BEFORE the
    # settings write: a class lacking a model row would otherwise leave the
    # pin written and then raise.
    model_class = models.resolve(lane, agent)
    effort = models.effort_for(model_class)
    phase_model = models.model_for(model_class)
    pinned = _write_phase_agent(work_dir, agent, effort)

    path = sessions.record_path(work_dir, issue)
    # Load, check, launch and save under the record's lock: a second hand-off
    # of the task waits, then sees the session this one started (review F-016).
    with sessions.locked(path):
        record = sessions.load(path)
        name = sessions.resolve_short_name(record, short_name, title)
        title_shown = session_title(issue, phase, name)
        argv = launch_argv(agent, title_shown, phase)
        manual = manual_command(work_dir, argv)

        started = running = error = None
        if launch:
            # D21: one session per phase word — the two implement phases share one worktree.
            word = phase_word(phase)
            mine = [entry["id"] for entry in record["sessions"] if PHASE_WORD.get(entry["phase"]) == word]
            listed = listed_sessions() if mine else {}
            if listed is None:
                error = (
                    "the running sessions could not be read (claude agents --json), and a session of this phase "
                    f"is recorded ({mine[-1]}): not starting a second one"
                )
            else:
                running = next((sid for sid in reversed(mine) if sid in listed), None)
                if running is None:
                    started, error = launch_session(work_dir, argv)
            if started is not None:
                full = (listed_sessions() or {}).get(started)
                sessions.add_session(record, phase=phase, id=started, session_id=full, title=title_shown)
        recorded = path is not None and sessions.save(path, record)

    return {
        "agent": agent,
        "phase_agent_pinned": pinned,
        # The desktop app's model picker decides a session opened by hand
        # there; the payload names the phase's model for it.
        "phase_model": phase_model,
        "launch_error": error,
        "message": _launch_message(
            title=title_shown, manual=manual, started=started, running=running, error=error, recorded=recorded
        ),
    }


# --------------------------------------------------------------------------- #
# QS-498 — the sweep of the ghost sessions, and the guard's removal
# --------------------------------------------------------------------------- #

# The sweep runs at the end of a finish, under the caller's 300 s command
# timeout (R2-23): its listing and its removals get less than the usual 30 s.
SWEEP_TIMEOUT_S = 15
# At most this many ``claude rm`` at once: a sweep may find dozens of ghosts (F-003).
REMOVE_WORKERS = 6
# What introduces, in the notice of an archived session, the command that starts its phase again. The finish
# reads it: a report that holds one keeps its session open (QS-614 D8).
RESTART_HINT = "To start that phase again: "


def background_sessions(timeout: int = CLAUDE_TIMEOUT_S) -> tuple[list[dict[str, Any]] | None, str | None]:
    """The background sessions of ``claude agents --json --all``, stopped ones included, that have an ``id``.

    ``(entries, None)``, or ``(None, why the listing could not be read)``.
    ``listed_sessions`` stays without ``--all``: the launch check must not
    count a stopped session as running.
    """
    result = _claude(["claude", "agents", "--json", "--all"], timeout)
    if isinstance(result, str):
        return None, result
    if result.returncode != 0:
        return None, last_line(result)
    try:
        entries = json.loads(result.stdout)
    except ValueError:
        return None, "its output is not JSON"
    if not isinstance(entries, list):
        return None, "its output is not a list"
    return [
        entry
        for entry in entries
        if isinstance(entry, dict)
        and entry.get("kind") == "background"
        and isinstance(entry.get("id"), str)
        and entry["id"]
    ], None


def remove_sessions(ids: Sequence[str], timeout: int = CLAUDE_TIMEOUT_S) -> list[str | None]:
    """``claude rm`` on each id, at most :data:`REMOVE_WORKERS` at once; one answer per id, in order."""
    if not ids:
        return []
    with ThreadPoolExecutor(max_workers=min(len(ids), REMOVE_WORKERS)) as pool:
        # Through the module's name, so that a test that patches ``remove_session`` sees its fake.
        return list(pool.map(lambda session: remove_session(session, timeout=timeout), ids))


def _session_match(short_id: str) -> tuple[bool, bool, str]:
    """``(the job directory is named short_id, the session id starts with it, the session id)``.

    The two tests of :func:`is_current_session` and :func:`is_guarded_session`,
    in one place so that the two rules cannot drift.
    """
    job = os.environ.get("CLAUDE_JOB_DIR", "")
    current = os.environ.get("CLAUDE_CODE_SESSION_ID", "")
    return bool(job) and Path(job).name == short_id, bool(current) and current.startswith(short_id), current


def is_current_session(short_id: str) -> bool:
    """The session this runs in is the one whose listing ``id`` is ``short_id``.

    A background session's ``$CLAUDE_JOB_DIR`` ends with that id and keeps
    it across ``/clear``, which gives the session a new
    ``CLAUDE_CODE_SESSION_ID`` (review F-017); otherwise that id starts the
    session id, as it does until a ``/clear``.

    A ``claude`` started from that session's shell inherits its
    ``$CLAUDE_JOB_DIR`` and is taken for the session too, on purpose: the
    finish and the sweep then spare its parent (QS-510 D5). The archive
    guard uses the stricter :func:`is_guarded_session`.
    """
    by_job, by_id, _current = _session_match(short_id)
    return by_job or by_id


def is_guarded_session(short_id: str, directory: Path) -> bool:
    """The archive guard's test of "this process is the pipeline session ``short_id``" (QS-510 C1).

    The session id starts with ``short_id``; or ``$CLAUDE_JOB_DIR`` is named
    ``short_id`` and ``directory/guard/<short_id>.cleared`` holds the
    session id, which the guard recorded at a ``/clear`` of that job. A
    ``claude`` started from the session's shell shares the job but has
    another id, and registered none: it is not the session. Never raises.
    """
    by_job, by_id, current = _session_match(short_id)
    if by_id:
        return True
    return by_job and bool(current) and sessions.read_cleared_session(directory, short_id) == current


def is_clearing_session(short_id: str, directory: Path) -> bool:
    """A ``/clear`` (``SessionStart`` with ``source: clear``) is the pipeline session ``short_id``'s own (QS-510 C3).

    ``$CLAUDE_JOB_DIR`` is named ``short_id`` and ``CLAUDE_PID`` is set and
    is the process the session's hooks recorded in
    ``directory/guard/<short_id>.pid``: a ``/clear`` keeps the session's
    process, and a ``claude`` started from its shell runs in another one
    (review F-004). Never raises.
    """
    by_job, _by_id, _current = _session_match(short_id)
    process = os.environ.get("CLAUDE_PID", "")
    return by_job and bool(process) and sessions.read_session_process(directory, short_id) == process


def ghosts(main_dir: str | Path, entries: list[dict[str, Any]]) -> list[tuple[dict[str, Any], int]]:
    """The entries of ``entries`` that are ghosts (QS-498 C1), each with its issue.

    A background session named ``<prefix>_<N> <phase word> …`` whose ``cwd`` is
    a directory named ``<prefix>_<N>`` that no longer exists, in one of the
    worktrees directories of ``main_dir`` (:func:`_worktrees_dirs`), and
    that is not the session this runs in. The directories are compared
    through their parent, resolved: the worktree itself is gone. An entry
    that cannot be read (a number too long, a path with a NUL) is no ghost
    (review F-012).
    """
    known = _worktrees_dirs(main_dir)
    found = []
    for entry in entries:
        try:
            issue = _ghost_issue(known, entry)
        except ValueError, OSError:
            continue
        if issue is not None and not is_current_session(entry["id"]):
            found.append((entry, issue))
    return found


def _worktrees_dirs(main_dir: str | Path) -> set[str]:
    """The worktrees directories of ``main_dir``, resolved (QS-514): the default one, where the worktrees made
    before the settings are, and the one the settings give now — left out when they cannot be read."""
    known = {os.path.realpath(project_settings.default_worktrees_dir(main_dir))}
    try:
        known.add(os.path.realpath(project_settings.worktrees_dir(main_dir)))
    except project_settings.SettingsError:
        pass
    return known


def _ghost_issue(known: set[str], entry: dict[str, Any]) -> int | None:
    """The issue of ``entry`` when it is a pipeline session whose worktree, under one of ``known``, is gone."""
    name, cwd = entry.get("name"), entry.get("cwd")
    names = task_names.names()
    parsed = names.parse_session(name) if isinstance(name, str) else None
    if parsed is None or parsed[1] not in PHASE_WORD.values() or not isinstance(cwd, str) or not cwd:
        return None
    issue = parsed[0]
    where = Path(cwd)
    if where.name != names.branch(issue) or os.path.realpath(where.parent) not in known:
        return None
    return issue if _gone(where) else None


def _gone(path: Path) -> bool:
    """``path`` does not exist; one that cannot be looked at (EACCES, an I/O error) is not gone (review F-014)."""
    try:
        os.stat(path)
    except FileNotFoundError, NotADirectoryError:
        return True
    except OSError:
        return False
    return False


def _notice_line(main_dir: str | Path, notice: dict[str, Any]) -> str:
    """C2's third line: the archived session, and the command that starts its phase again while it is not over.

    The phase is over when the worktree is gone, or when the task's record
    does not end with this session: it is gone (the task was finished), it
    cannot be read, it no longer holds the session, or a later session of
    the task was launched.
    """
    when = datetime.fromisoformat(notice["at"]).astimezone().strftime("%Y-%m-%d %H:%M")
    line = (
        f"{notice['title']} ({notice['id']}) was archived on {when} while its task was running: "
        "the pipeline stopped it and started its removal."
    )
    if not Path(notice["worktree"]).is_dir():
        return line
    record, _problem = sessions.read(sessions.record_path(main_dir, notice["issue"]))
    ids = [entry["id"] for entry in record["sessions"]]
    if not ids or ids[-1] != notice["id"]:
        return line
    command = [
        "python", "SPHarness/scripts/next_step.py", "--next-cmd", notice["phase"], "--work-dir", notice["worktree"],
        "--issue", str(notice["issue"]), "--title", notice["short_name"] or notice["title"], "--launch",
    ]  # fmt: skip
    return f"{line} {RESTART_HINT}{shlex.join(command)}"


def _notice_lines(main_dir: str | Path, notices: list[dict[str, Any]]) -> list[str]:
    """The notices' lines; one that cannot be written out (a date out of range) is skipped with a warning (F-012)."""
    lines = []
    for notice in notices:
        try:
            lines.append(_notice_line(main_dir, notice))
        except Exception as exc:  # noqa: BLE001 — a notice must never stop the sweep (review F-012)
            print(f"warning: a notice of an archived session could not be shown ({exc}): {notice}", file=sys.stderr)
    return lines


def sweep(main_dir: str | Path | None) -> dict[str, Any]:
    """Remove the ghost sessions of the repository of ``main_dir`` and take the pending notices (QS-498 C2).

    Returns ``lines`` (C2's lines, in order: removed, not removed, notices)
    and ``listing_error`` (why the listing could not be read, else
    ``None``). Each session removed leaves its task's record and loses its
    guard state. With no ``main_dir`` nothing runs. Never raises: what
    goes wrong inside is a warning line (review F-012).
    """
    if main_dir is None:
        return {"lines": [], "listing_error": None}
    try:
        return _sweep(main_dir)
    except Exception as exc:  # noqa: BLE001 — the sweep never fails the script that calls it (C2)
        return {
            "lines": [f"Warning: the sweep of the ghost sessions stopped ({type(exc).__name__}: {exc})."],
            "listing_error": None,
        }


def _sweep(main_dir: str | Path) -> dict[str, Any]:
    entries, listing_error = background_sessions(SWEEP_TIMEOUT_S)
    found = ghosts(main_dir, entries or [])
    errors = remove_sessions([entry["id"] for entry, _issue in found], timeout=SWEEP_TIMEOUT_S)
    directory = sessions.sessions_dir(main_dir)
    removed: list[str] = []
    failed: list[str] = []
    dropped: dict[int, list[str]] = {}
    for (entry, issue), error in zip(found, errors, strict=True):
        name, session = entry["name"], entry["id"]
        if error is not None:
            failed.append(
                f"Warning: the session {name} ({session}) could not be removed ({error}): "
                f"its worktree is gone; remove it with claude rm {session}."
            )
            continue
        removed.append(f"Removed a session whose worktree is gone: {name} ({session}).")
        dropped.setdefault(issue, []).append(session)
        if directory is not None:
            sessions.forget_guard_state(directory, session)
    for issue, ids in dropped.items():
        sessions.drop_sessions(sessions.record_path(main_dir, issue), ids)
    notices = sessions.take_notices(directory) if directory is not None else []
    return {
        "lines": [*removed, *failed, *_notice_lines(main_dir, notices)],
        "listing_error": listing_error,
    }


def sweep_and_warn(main_dir: str | Path | None) -> list[str]:
    """:func:`sweep` for a script (QS-498 C7): its lines; a listing that cannot be read is a ``warning:`` on stderr."""
    result = sweep(main_dir)
    if result["listing_error"] is not None:
        print(
            f"warning: the running sessions could not be read ({result['listing_error']}): "
            "no ghost session was looked for",
            file=sys.stderr,
        )
    return result["lines"]


def remove_session_detached(session: str) -> None:
    """``claude rm <id>`` in its own process session, every stream closed, not waited for; never raises.

    The archive guard runs it from a hook of the session it removes: a
    child of that session would die with it and leave it listed as stopped.
    """
    with contextlib.suppress(OSError, ValueError, subprocess.SubprocessError):
        subprocess.Popen(
            ["claude", "rm", session],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

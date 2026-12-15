"""The record of the sessions the pipeline started for a task (QS-466 C4).

One JSON file per task, ``<git common dir>/sph-sessions/<prefix>_<N>.json``:
under the repository's shared git directory, so it is never committed, is
the same file from every worktree of the repository, and outlives the
task's worktree until the finish deletes it::

    {
      "short_name": "launch agents auto",
      "sessions": [
        {"phase": "create-plan", "id": "d689aff2",
         "session_id": "d689aff2-…", "title": "<prefix>_466 plan launch agents auto"}
      ]
    }

The same directory (QS-498 C5; ``SPH_SESSIONS_DIR`` replaces it, for the
tests) holds, never committed, the archive guard's files:
``guard/<id>``, one word per session (``connected`` or ``archived``);
``guard/<id>.cleared``, the session id the session ``<id>`` got at its
last ``/clear`` (QS-510 C2); ``guard/<id>.pid``, the session's process
(QS-510 C4); and ``notices.jsonl``, one line per session
the guard found archived, taken by the next sweep.

Nothing here knows about Claude Code: ``launchers/claude.py`` starts the
sessions and sweeps the ghosts, ``finish_task.py`` removes them,
``session_guard.py`` writes the guard's files.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import sys
from collections.abc import Collection, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import task_names  # type: ignore[import-not-found]

from utils import git_common_dir  # type: ignore[import-not-found]

SHORT_NAME_MAX = 40
SESSIONS_DIR_ENV = "SPH_SESSIONS_DIR"
GUARD_STATES = ("connected", "archived")
_SESSION_KEYS = ("phase", "id", "session_id", "title")
_NOTICES = "notices.jsonl"


def sessions_dir(work_dir: str | Path) -> Path | None:
    """The directory of the records and of the guard's files, or ``None`` when ``work_dir`` is not in a repository.

    ``<git common dir>/sph-sessions``, or ``$SPH_SESSIONS_DIR`` when it is set
    and not empty: the variable replaces the directory, not the check.
    """
    if not Path(work_dir).is_dir():
        return None
    common = git_common_dir(Path(work_dir))
    if common is None:
        return None
    chosen = os.environ.get(SESSIONS_DIR_ENV, "")
    return Path(chosen) if chosen else common / "sph-sessions"


def record_path(work_dir: str | Path, issue: int | str) -> Path | None:
    """Where the record of ``issue`` lives, or ``None`` when ``work_dir`` is not in a repository."""
    directory = sessions_dir(work_dir)
    return None if directory is None else directory / task_names.names().sessions_record(issue)


def empty() -> dict[str, Any]:
    return {"short_name": None, "sessions": []}


def _valid_session(entry: Any) -> bool:
    if not isinstance(entry, dict) or set(entry) != set(_SESSION_KEYS):
        return False
    if not all(isinstance(entry[key], str) and entry[key] for key in ("phase", "id", "title")):
        return False
    return entry["session_id"] is None or isinstance(entry["session_id"], str)


def _valid(record: Any) -> bool:
    if not isinstance(record, dict) or not isinstance(record.get("sessions"), list):
        return False
    if not (record.get("short_name") is None or isinstance(record["short_name"], str)):
        return False
    return all(_valid_session(entry) for entry in record["sessions"])


def read(path: Path | None) -> tuple[dict[str, Any], str | None]:
    """The record at ``path`` and ``None``; or an empty record and why the file cannot be used.

    A file that does not exist is an empty record with no problem.
    """
    if path is None or not path.exists():
        return empty(), None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return empty(), f"it cannot be read ({exc})"
    if not _valid(record):
        return empty(), "it is not a session record"
    return {"short_name": record.get("short_name"), "sessions": list(record["sessions"])}, None


def load(path: Path | None) -> dict[str, Any]:
    """The record at ``path``; an empty one when it does not exist (silently) or cannot be used (with a warning)."""
    record, problem = read(path)
    if problem is not None:
        print(f"warning: the session record {path}: {problem}; starting a new one", file=sys.stderr)
    return record


def lock_path(path: Path) -> Path:
    """The lock file beside the record at ``path``."""
    return path.with_name(f"{path.name}.lock")


@contextlib.contextmanager
def locked(path: Path | None) -> Iterator[None]:
    """Hold the record's exclusive lock (``flock``) for a load, a launch and a save.

    Two hand-offs of one task then run one after the other, and the second
    sees the session the first one started. Best-effort: with no record
    path, a lock file that cannot be opened, or a filesystem where ``flock``
    fails, it runs unlocked.
    """
    if path is None:
        yield
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(lock_path(path), "a")  # noqa: SIM115 — held across the yield
    except OSError:
        yield
        return
    with handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX)
        except OSError:
            yield
            return
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def save(path: Path, record: dict[str, Any]) -> bool:
    """Write ``record`` to ``path`` through a temporary sibling; ``False`` with a warning when it cannot be written."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        print(f"warning: the session record {path} could not be written ({exc})", file=sys.stderr)
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        return False
    return True


def normalize(text: str) -> str:
    """Runs of whitespace become one space, the ends are trimmed, cut to :data:`SHORT_NAME_MAX` and trimmed again."""
    return " ".join(text.split())[:SHORT_NAME_MAX].strip()


def resolve_short_name(record: dict[str, Any], given: str | None, title: str) -> str:
    """C3: ``given`` when not empty, else the stored name, else the title's first three words, lower-cased.

    The name used is stored in ``record``. A title with no word gives ``task``.
    """
    for candidate in (given, record.get("short_name"), " ".join(title.split()[:3]).lower()):
        name = normalize(candidate or "")
        if name:
            break
    else:
        name = "task"
    record["short_name"] = name
    return name


def add_session(record: dict[str, Any], *, phase: str, id: str, session_id: str | None, title: str) -> None:
    """Append one launched session to ``record``."""
    record["sessions"].append({"phase": phase, "id": id, "session_id": session_id, "title": title})


def drop_sessions(path: Path | None, ids: Collection[str]) -> None:
    """Take the sessions ``ids`` out of the record at ``path``, under its lock.

    A record that does not exist or cannot be used is left alone, and no
    file is created for it: neither the record nor its lock.
    """
    if path is None or not path.exists() or read(path)[1] is not None:
        return
    with locked(path):
        record, problem = read(path)
        if problem is not None:
            return
        record["sessions"] = [entry for entry in record["sessions"] if entry["id"] not in ids]
        save(path, record)


# --------------------------------------------------------------------------- #
# The archive guard's files (QS-498 C5). Every function here is silent and
# never raises: the guard runs before every shell command of every session.
# --------------------------------------------------------------------------- #


def _guard_path(directory: Path, session: str) -> Path:
    return directory / "guard" / session


def _claim_path(directory: Path, session: str) -> Path:
    """Created (``O_EXCL``) by the one hook that moves the state to ``archived``."""
    return directory / "guard" / f"{session}.archived"


def _cleared_path(directory: Path, session: str) -> Path:
    """The session id ``session`` got at its last ``/clear`` (QS-510 C2)."""
    return directory / "guard" / f"{session}.cleared"


def _process_path(directory: Path, session: str) -> Path:
    """The process (``CLAUDE_PID``) of ``session``, recorded by its hooks (QS-510 C4)."""
    return directory / "guard" / f"{session}.pid"


def _read_guard_file(path: Path) -> str | None:
    """The stripped text of ``path``, or ``None`` when it cannot be read."""
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError, ValueError:
        return None


def _write_guard_file(path: Path, text: str) -> bool:
    """Write ``text`` to ``path`` through a temporary sibling; ``False``, and no temporary left, when it cannot."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except OSError, ValueError:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        return False
    return True


def read_guard_state(directory: Path, session: str) -> str | None:
    """``connected``, ``archived``, or ``None`` (no state, or one that cannot be read)."""
    state = _read_guard_file(_guard_path(directory, session))
    return state if state in GUARD_STATES else None


def write_guard_state(directory: Path, session: str, state: str) -> bool:
    """Write ``state`` through a temporary sibling; ``False`` when it cannot be written.

    ``connected`` also forgets an earlier move to ``archived``, so that a
    later archive is reported again.
    """
    if not _write_guard_file(_guard_path(directory, session), state):
        return False
    if state == "connected":
        with contextlib.suppress(OSError):
            _claim_path(directory, session).unlink(missing_ok=True)
    return True


def claim_archive(directory: Path, session: str) -> bool:
    """Move the state of ``session`` from ``connected`` to ``archived``: ``True`` for the one call that does it.

    Two hooks of one session (two sub-agents) can find it archived at the
    same time; only the one that creates the claim file reports it. When
    the claim cannot be written at all, the archive is reported all the same.
    """
    claim = _claim_path(directory, session)
    try:
        claim.parent.mkdir(parents=True, exist_ok=True)
        os.close(os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        return False
    except OSError:
        return True
    write_guard_state(directory, session, "archived")
    return True


def read_cleared_session(directory: Path, session: str) -> str | None:
    """The session id recorded at the last ``/clear`` of ``session``, or ``None`` (none, or one that cannot be read)."""
    return _read_guard_file(_cleared_path(directory, session))


def write_cleared_session(directory: Path, session: str, session_id: str) -> bool:
    """Record ``session_id`` as the id ``session`` got at its ``/clear``; ``False`` when it cannot be written."""
    return _write_guard_file(_cleared_path(directory, session), session_id + "\n")


def read_session_process(directory: Path, session: str) -> str | None:
    """The process recorded for ``session``, or ``None`` (none, or one that cannot be read)."""
    return _read_guard_file(_process_path(directory, session))


def write_session_process(directory: Path, session: str, process: str) -> bool:
    """Record ``process`` (its ``CLAUDE_PID``) as the process of ``session``; ``False`` when it cannot be written."""
    return _write_guard_file(_process_path(directory, session), process + "\n")


def forget_guard_state(directory: Path, session: str, *, cleared: bool = True) -> None:
    """Delete the guard's files of ``session``; its ``.cleared`` and ``.pid`` files only when ``cleared`` is true.

    The guard's ``SessionStart`` passes ``cleared=False``: the id recorded
    at a ``/clear`` outlives a restart of the session in its job, and the
    recorded process is never missing — the guard rewrites it when it
    changed, and a rewrite that fails leaves the last one (review F-012).
    """
    paths = [_guard_path(directory, session), _claim_path(directory, session)]
    if cleared:
        paths += [_cleared_path(directory, session), _process_path(directory, session)]
    for path in paths:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


def append_notice(directory: Path, notice: dict[str, Any]) -> bool:
    """Append ``notice`` as one line of ``notices.jsonl``; ``False`` when it cannot be written."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with open(directory / _NOTICES, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(notice) + "\n")
    except OSError:
        return False
    return True


def _valid_notice(notice: Any) -> bool:
    if not isinstance(notice, dict) or not isinstance(notice.get("issue"), int):
        return False
    if not all(isinstance(notice.get(key), str) and notice[key] for key in ("at", "id", "phase", "title", "worktree")):
        return False
    if "short_name" not in notice or not (notice["short_name"] is None or isinstance(notice["short_name"], str)):
        return False
    try:
        return datetime.fromisoformat(notice["at"]).tzinfo is not None
    except ValueError:
        return False


def take_notices(directory: Path) -> list[dict[str, Any]]:
    """The pending notices, each given once: the file is renamed to a name of this run, read, then deleted.

    No file is no notice. A line that does not parse is skipped, with a
    warning on stderr.
    """
    taken = directory / f"{_NOTICES}.{os.getpid()}.taken"
    try:
        os.replace(directory / _NOTICES, taken)
    except OSError:
        return []
    try:
        text = taken.read_text(encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"warning: the notices of archived sessions could not be read ({exc})", file=sys.stderr)
        text = ""
    with contextlib.suppress(OSError):
        taken.unlink()
    notices = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            notice = json.loads(line)
        except ValueError:
            notice = None
        if _valid_notice(notice):
            notices.append(notice)
        else:
            print(f"warning: a notice of an archived session was skipped: {line}", file=sys.stderr)
    return notices

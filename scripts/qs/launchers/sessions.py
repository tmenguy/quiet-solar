"""The record of the sessions the pipeline started for a task (QS-466 C4).

One JSON file per task, ``<git common dir>/qs-sessions/QS_<N>.json``:
under the repository's shared git directory, so it is never committed, is
the same file from every worktree of the repository, and outlives the
task's worktree until the finish deletes it::

    {
      "short_name": "launch agents auto",
      "sessions": [
        {"phase": "create-plan", "id": "d689aff2",
         "session_id": "d689aff2-…", "title": "QS_466 plan launch agents auto"}
      ]
    }

Nothing here knows about Claude Code: ``launchers/claude.py`` starts the
sessions and ``finish_task.py`` removes them.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from utils import git_common_dir  # type: ignore[import-not-found]

SHORT_NAME_MAX = 40
_SESSION_KEYS = ("phase", "id", "session_id", "title")


def record_path(work_dir: str | Path, issue: int | str) -> Path | None:
    """Where the record of ``issue`` lives, or ``None`` when ``work_dir`` is not in a repository."""
    if not Path(work_dir).is_dir():
        return None
    common = git_common_dir(Path(work_dir))
    if common is None:
        return None
    return common / "qs-sessions" / f"QS_{issue}.json"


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

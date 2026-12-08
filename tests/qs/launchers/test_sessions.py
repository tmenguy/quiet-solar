"""QS-466 C3/C4 — the record of the sessions a task's hand-offs started."""

from __future__ import annotations

import errno
import json
import os
import subprocess
from pathlib import Path

import pytest


def _sessions():
    from launchers import sessions  # type: ignore[import-not-found]

    return sessions


def test_record_path_is_under_the_git_common_dir(tmp_path: Path) -> None:
    sessions = _sessions()
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    assert sessions.record_path(str(repo), 466) == (repo / ".git").resolve() / "qs-sessions" / "QS_466.json"


def test_record_path_is_none_for_a_missing_dir(tmp_path: Path) -> None:
    assert _sessions().record_path(str(tmp_path / "missing"), 1) is None


def test_record_path_is_none_outside_a_repository(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / ".git").write_text("not a pointer\n")
    assert _sessions().record_path(str(plain), 1) is None


def test_a_missing_record_is_empty_and_silent(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sessions = _sessions()
    assert sessions.load(tmp_path / "QS_1.json") == {"short_name": None, "sessions": []}
    assert sessions.load(None) == {"short_name": None, "sessions": []}
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        '{"short_name": 3, "sessions": []}',
        '{"short_name": "x", "sessions": {}}',
        '{"short_name": "x", "sessions": [{"phase": "create-plan"}]}',
        '{"short_name": "x", "sessions": [{"phase": "p", "id": "", "session_id": null, "title": "t"}]}',
        '{"short_name": "x", "sessions": [{"phase": "p", "id": "i", "session_id": 4, "title": "t"}]}',
    ],
)
def test_an_unreadable_record_counts_as_empty(tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str) -> None:
    sessions = _sessions()
    path = tmp_path / "QS_1.json"
    path.write_text(content, encoding="utf-8")
    record = sessions.load(path)
    assert record == {"short_name": None, "sessions": []}
    assert "warning" in capsys.readouterr().err
    # ... and it is rewritten by the next save.
    sessions.add_session(record, phase="create-plan", id="abcd1234", session_id=None, title="QS_1 plan x")
    assert sessions.save(path, record)
    assert sessions.load(path)["sessions"][0]["id"] == "abcd1234"


def test_an_unreadable_file_counts_as_empty(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "QS_1.json"
    path.mkdir()  # a directory: reading it raises OSError
    assert _sessions().load(path) == {"short_name": None, "sessions": []}
    assert "cannot be read" in capsys.readouterr().err
    record, problem = _sessions().read(path)
    assert record == {"short_name": None, "sessions": []}
    assert problem is not None and problem.startswith("it cannot be read")


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    sessions = _sessions()
    path = tmp_path / "deep" / "qs-sessions" / "QS_7.json"
    record = sessions.empty()
    sessions.resolve_short_name(record, "launch agents auto", "ignored")
    sessions.add_session(record, phase="create-plan", id="d689aff2", session_id="d689aff2-full", title="T")
    assert sessions.save(path, record) is True
    assert json.loads(path.read_text()) == {
        "short_name": "launch agents auto",
        "sessions": [{"phase": "create-plan", "id": "d689aff2", "session_id": "d689aff2-full", "title": "T"}],
    }
    assert sessions.load(path) == record
    assert list(path.parent.iterdir()) == [path]  # no temporary file left


def test_a_save_that_fails_warns_and_returns_false(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sessions = _sessions()
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert sessions.save(blocker / "qs-sessions" / "QS_1.json", sessions.empty()) is False
    assert "could not be written" in capsys.readouterr().err


def test_short_name_precedence() -> None:
    sessions = _sessions()
    record = sessions.empty()
    assert sessions.resolve_short_name(record, None, "Claude Code automatic sessions start") == "claude code automatic"
    # the stored one wins over the title
    assert sessions.resolve_short_name(record, "", "Other Title Words Here") == "claude code automatic"
    # the argument wins over the stored one
    assert sessions.resolve_short_name(record, "launch agents", "Other") == "launch agents"
    assert record["short_name"] == "launch agents"
    # a blank argument does not count
    assert sessions.resolve_short_name(record, "   ", "Other") == "launch agents"


def test_short_name_is_normalized_and_stored() -> None:
    sessions = _sessions()
    record = sessions.empty()
    name = sessions.resolve_short_name(record, "  launch \t agents\n auto  ", "x")
    assert name == "launch agents auto"
    assert record["short_name"] == name
    long = "word " * 20
    cut = sessions.resolve_short_name(record, long, "x")
    assert len(cut) <= 40 and not cut.endswith(" ") and cut.startswith("word word")


def test_short_name_of_an_empty_title() -> None:
    sessions = _sessions()
    record = sessions.empty()
    assert sessions.resolve_short_name(record, None, "   ") == "task"


def test_locked_is_exclusive_and_released(tmp_path: Path) -> None:
    import fcntl

    sessions = _sessions()
    path = tmp_path / "deep" / "QS_1.json"
    with sessions.locked(path):
        with open(sessions.lock_path(path), "a") as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with open(sessions.lock_path(path), "a") as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)  # released


@pytest.mark.parametrize("code", [errno.ENOLCK, errno.ENOTSUP, errno.EOPNOTSUPP])
def test_locked_runs_unlocked_when_flock_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    """QS-500 AC-1: a filesystem where ``flock`` fails runs the body unlocked, and never unlocks."""
    import fcntl

    sessions = _sessions()
    operations: list[int] = []

    def failing_flock(handle: object, operation: int) -> None:
        operations.append(operation)
        if operation == fcntl.LOCK_EX:
            raise OSError(code, os.strerror(code))

    monkeypatch.setattr(sessions.fcntl, "flock", failing_flock)
    ran: list[bool] = []
    with sessions.locked(tmp_path / "QS_1.json"):
        ran.append(True)
    assert ran == [True]
    assert operations == [fcntl.LOCK_EX]


def test_a_body_error_propagates_when_flock_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """QS-500 Contract: on the unlocked fallback, an error raised by the body still reaches the caller."""
    import fcntl

    sessions = _sessions()

    def failing_flock(handle: object, operation: int) -> None:
        if operation == fcntl.LOCK_EX:
            raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))

    monkeypatch.setattr(sessions.fcntl, "flock", failing_flock)
    with pytest.raises(ValueError, match="from the body"):
        with sessions.locked(tmp_path / "QS_1.json"):
            raise ValueError("from the body")


def test_locked_without_a_path_or_a_usable_directory_does_not_lock(tmp_path: Path) -> None:
    sessions = _sessions()
    with sessions.locked(None):
        pass
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with sessions.locked(blocker / "QS_1.json"):  # the directory cannot be made: no lock, no error
        pass

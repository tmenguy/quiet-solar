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


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo


def test_record_path_is_under_the_git_common_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SPH_SESSIONS_DIR")
    sessions = _sessions()
    repo = _repo(tmp_path)
    assert sessions.record_path(str(repo), 466) == (repo / ".git").resolve() / "sph-sessions" / "SMP_466.json"


def test_record_path_is_none_for_a_missing_dir(tmp_path: Path) -> None:
    assert _sessions().record_path(str(tmp_path / "missing"), 1) is None


def test_record_path_is_none_outside_a_repository(tmp_path: Path) -> None:
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / ".git").write_text("not a pointer\n")
    assert _sessions().record_path(str(plain), 1) is None


def test_a_missing_record_is_empty_and_silent(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sessions = _sessions()
    assert sessions.load(tmp_path / "SMP_1.json") == {"short_name": None, "sessions": []}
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
    path = tmp_path / "SMP_1.json"
    path.write_text(content, encoding="utf-8")
    record = sessions.load(path)
    assert record == {"short_name": None, "sessions": []}
    assert "warning" in capsys.readouterr().err
    # ... and it is rewritten by the next save.
    sessions.add_session(record, phase="create-plan", id="abcd1234", session_id=None, title="SMP_1 sph-plan x")
    assert sessions.save(path, record)
    assert sessions.load(path)["sessions"][0]["id"] == "abcd1234"


def test_an_unreadable_file_counts_as_empty(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "SMP_1.json"
    path.mkdir()  # a directory: reading it raises OSError
    assert _sessions().load(path) == {"short_name": None, "sessions": []}
    assert "cannot be read" in capsys.readouterr().err
    record, problem = _sessions().read(path)
    assert record == {"short_name": None, "sessions": []}
    assert problem is not None and problem.startswith("it cannot be read")


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    sessions = _sessions()
    path = tmp_path / "deep" / "sph-sessions" / "SMP_7.json"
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
    assert sessions.save(blocker / "sph-sessions" / "SMP_1.json", sessions.empty()) is False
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
    path = tmp_path / "deep" / "SMP_1.json"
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
    with sessions.locked(tmp_path / "SMP_1.json"):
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
        with sessions.locked(tmp_path / "SMP_1.json"):
            raise ValueError("from the body")


def test_locked_without_a_path_or_a_usable_directory_does_not_lock(tmp_path: Path) -> None:
    sessions = _sessions()
    with sessions.locked(None):
        pass
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with sessions.locked(blocker / "SMP_1.json"):  # the directory cannot be made: no lock, no error
        pass


# --------------------------------------------------------------------------- #
# QS-498 C5 — the sessions directory, the guard state, the notices
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("value", ["", None])
def test_the_sessions_directory_is_under_the_git_common_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv("SPH_SESSIONS_DIR")
    else:
        monkeypatch.setenv("SPH_SESSIONS_DIR", value)
    repo = _repo(tmp_path)
    assert _sessions().sessions_dir(repo) == (repo / ".git").resolve() / "sph-sessions"


def test_the_sessions_directory_can_be_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AC-23: ``SPH_SESSIONS_DIR`` holds the records, the guard states and the notices; not outside a repository."""
    sessions = _sessions()
    chosen = tmp_path / "chosen"
    monkeypatch.setenv("SPH_SESSIONS_DIR", str(chosen))
    repo = _repo(tmp_path)
    assert sessions.sessions_dir(repo) == chosen
    assert sessions.record_path(repo, 498) == chosen / "SMP_498.json"
    assert sessions.write_guard_state(chosen, "abcd1234", "connected")
    assert (chosen / "guard" / "abcd1234").read_text(encoding="utf-8") == "connected"
    assert sessions.append_notice(chosen, _notice())
    assert (chosen / "notices.jsonl").exists()
    plain = tmp_path / "plain"
    plain.mkdir()
    assert sessions.sessions_dir(plain) is None
    assert sessions.record_path(plain, 1) is None


def test_the_guard_state(tmp_path: Path) -> None:
    sessions = _sessions()
    assert sessions.read_guard_state(tmp_path, "abcd1234") is None
    for state in ("connected", "archived", "connected"):
        assert sessions.write_guard_state(tmp_path, "abcd1234", state)
        assert sessions.read_guard_state(tmp_path, "abcd1234") == state
    assert sorted(path.name for path in (tmp_path / "guard").iterdir()) == ["abcd1234"]  # no temporary file left
    sessions.forget_guard_state(tmp_path, "abcd1234")
    assert sessions.read_guard_state(tmp_path, "abcd1234") is None
    sessions.forget_guard_state(tmp_path, "abcd1234")  # already gone: nothing to do


def test_a_guard_state_that_cannot_be_used(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sessions = _sessions()
    (tmp_path / "guard").mkdir()
    (tmp_path / "guard" / "abcd1234").write_text("something else", encoding="utf-8")
    assert sessions.read_guard_state(tmp_path, "abcd1234") is None
    (tmp_path / "guard" / "abcd1234").unlink()
    (tmp_path / "guard" / "abcd1234").mkdir()  # a directory: it cannot be read, written or deleted as a file
    assert sessions.read_guard_state(tmp_path, "abcd1234") is None
    assert sessions.write_guard_state(tmp_path, "abcd1234", "connected") is False
    sessions.forget_guard_state(tmp_path, "abcd1234")
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert sessions.write_guard_state(blocker, "abcd1234", "connected") is False
    assert capsys.readouterr().err == ""


def test_the_move_to_archived_is_made_once(tmp_path: Path) -> None:
    """R2-25: of two hooks that both saw ``connected``, only the first one moves the state (and writes the notice)."""
    sessions = _sessions()
    sessions.write_guard_state(tmp_path, "abcd1234", "connected")
    assert sessions.claim_archive(tmp_path, "abcd1234") is True
    assert sessions.read_guard_state(tmp_path, "abcd1234") == "archived"
    assert sessions.claim_archive(tmp_path, "abcd1234") is False
    # Connected again, then archived again: a new move.
    sessions.write_guard_state(tmp_path, "abcd1234", "connected")
    assert sessions.claim_archive(tmp_path, "abcd1234") is True
    # A session that starts again forgets everything.
    sessions.forget_guard_state(tmp_path, "abcd1234")
    assert list((tmp_path / "guard").iterdir()) == []


def test_the_cleared_id_round_trips(tmp_path: Path) -> None:
    """QS-510 AC-4: written then read gives the id back, with no temporary file left; missing reads ``None``."""
    sessions = _sessions()
    assert sessions.read_cleared_session(tmp_path, "abcd1234") is None
    assert sessions.write_cleared_session(tmp_path, "abcd1234", "8106c72e-de71")
    assert sessions.read_cleared_session(tmp_path, "abcd1234") == "8106c72e-de71"
    assert sessions.write_cleared_session(tmp_path, "abcd1234", "9999ffff-newer")
    assert sessions.read_cleared_session(tmp_path, "abcd1234") == "9999ffff-newer"
    assert sorted(path.name for path in (tmp_path / "guard").iterdir()) == ["abcd1234.cleared"]


def test_a_cleared_id_that_cannot_be_written_or_read_is_silent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """QS-510 AC-4: a ``.cleared`` path that is a directory reads ``None`` and cannot be written; no temporary left."""
    sessions = _sessions()
    (tmp_path / "guard" / "abcd1234.cleared").mkdir(parents=True)
    assert sessions.read_cleared_session(tmp_path, "abcd1234") is None
    assert sessions.write_cleared_session(tmp_path, "abcd1234", "8106c72e-de71") is False
    assert sorted(path.name for path in (tmp_path / "guard").iterdir()) == ["abcd1234.cleared"]
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert sessions.write_cleared_session(blocker, "abcd1234", "8106c72e-de71") is False
    # A session id that cannot be encoded (review F-001): False, and no temporary file left.
    (tmp_path / "guard" / "abcd1234.cleared").rmdir()
    assert sessions.write_cleared_session(tmp_path, "abcd1234", "8106c72e-\udcff") is False
    assert list((tmp_path / "guard").iterdir()) == []
    assert capsys.readouterr().err == ""


def test_the_session_process_round_trips(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Review F-004, F-012: ``guard/<id>.pid`` holds the session's process; kept with ``cleared=False``."""
    sessions = _sessions()
    assert sessions.read_session_process(tmp_path, "abcd1234") is None
    assert sessions.write_session_process(tmp_path, "abcd1234", "64004")
    assert sessions.read_session_process(tmp_path, "abcd1234") == "64004"
    assert sorted(path.name for path in (tmp_path / "guard").iterdir()) == ["abcd1234.pid"]
    assert sessions.write_cleared_session(tmp_path, "abcd1234", "8106c72e-de71")
    assert sessions.write_guard_state(tmp_path, "abcd1234", "connected")
    sessions.forget_guard_state(tmp_path, "abcd1234", cleared=False)
    assert sorted(path.name for path in (tmp_path / "guard").iterdir()) == ["abcd1234.cleared", "abcd1234.pid"]
    sessions.forget_guard_state(tmp_path, "abcd1234")
    assert list((tmp_path / "guard").iterdir()) == []
    (tmp_path / "guard" / "abcd1234.pid").mkdir()
    assert sessions.read_session_process(tmp_path, "abcd1234") is None
    assert sessions.write_session_process(tmp_path, "abcd1234", "64004") is False
    assert capsys.readouterr().err == ""


def test_forget_guard_state_keeps_the_cleared_id_on_request(tmp_path: Path) -> None:
    """QS-510 AC-4: ``cleared=False`` keeps the ``.cleared`` file; the default deletes it with the rest."""
    sessions = _sessions()
    sessions.write_guard_state(tmp_path, "abcd1234", "connected")
    assert sessions.claim_archive(tmp_path, "abcd1234")
    assert sessions.write_cleared_session(tmp_path, "abcd1234", "8106c72e-de71")
    sessions.forget_guard_state(tmp_path, "abcd1234", cleared=False)
    assert sorted(path.name for path in (tmp_path / "guard").iterdir()) == ["abcd1234.cleared"]
    assert sessions.read_cleared_session(tmp_path, "abcd1234") == "8106c72e-de71"
    sessions.forget_guard_state(tmp_path, "abcd1234")
    assert list((tmp_path / "guard").iterdir()) == []


def test_a_move_that_cannot_be_recorded_is_still_made(tmp_path: Path) -> None:
    """C4: a state that cannot be written does not stop the archive from being reported."""
    sessions = _sessions()
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert sessions.claim_archive(blocker, "abcd1234") is True


def _notice(**changes: object) -> dict:
    notice = {
        "at": "2026-12-08T21:02:03+00:00",
        "issue": 498,
        "id": "7e61b548",
        "phase": "implement-setup-task",
        "title": "SMP_498 sph-implem ghost sessions sweep",
        "short_name": "ghost sessions sweep",
        "worktree": "/x/sample-worktrees/SMP_498",
    }
    notice.update(changes)
    return notice


def test_the_notices_are_taken_once(tmp_path: Path) -> None:
    sessions = _sessions()
    assert sessions.take_notices(tmp_path) == []
    first, second = _notice(), _notice(id="aaaa1111", short_name=None)
    assert sessions.append_notice(tmp_path, first)
    assert sessions.append_notice(tmp_path, second)
    assert sessions.take_notices(tmp_path) == [first, second]
    assert sessions.take_notices(tmp_path) == []
    assert list(tmp_path.iterdir()) == []  # the file is deleted, and nothing is left


def test_a_notice_that_cannot_be_written(tmp_path: Path) -> None:
    sessions = _sessions()
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert sessions.append_notice(blocker, _notice()) is False


@pytest.mark.parametrize(
    "line",
    [
        "{not json",
        "[]",
        json.dumps({**_notice(), "issue": "498"}),
        json.dumps({**_notice(), "id": ""}),
        json.dumps({**_notice(), "short_name": 3}),
        json.dumps({**_notice(), "at": "yesterday"}),
        json.dumps({**_notice(), "at": "2026-12-08T21:02:03"}),
        json.dumps({key: value for key, value in _notice().items() if key != "phase"}),
    ],
)
def test_a_broken_notice_line_is_skipped(tmp_path: Path, capsys: pytest.CaptureFixture[str], line: str) -> None:
    """AC-14: a line that does not parse is skipped, with a warning on stderr; the others are taken."""
    sessions = _sessions()
    good = _notice()
    (tmp_path / "notices.jsonl").write_text(f"{json.dumps(good)}\n{line}\n\n", encoding="utf-8")
    assert sessions.take_notices(tmp_path) == [good]
    assert "warning: a notice" in capsys.readouterr().err


def test_a_notice_file_that_cannot_be_read(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sessions = _sessions()
    (tmp_path / "notices.jsonl").write_bytes(b"\xff\xfe not utf-8\n")
    assert sessions.take_notices(tmp_path) == []
    assert "warning: the notices" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_a_notice_file_that_cannot_be_taken(tmp_path: Path) -> None:
    sessions = _sessions()
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert sessions.take_notices(blocker) == []


def test_drop_sessions_keeps_the_rest_of_the_record(tmp_path: Path) -> None:
    """AC-5, in part: the removed ids leave the record; the short name and the other sessions stay."""
    sessions = _sessions()
    path = tmp_path / "SMP_42.json"
    record = sessions.empty()
    record["short_name"] = "a b"
    for sid in ("aaaa1111", "bbbb2222", "cccc3333"):
        sessions.add_session(record, phase="create-plan", id=sid, session_id=None, title=f"SMP_42 sph-plan {sid}")
    sessions.save(path, record)
    sessions.drop_sessions(path, ["aaaa1111", "cccc3333"])
    assert sessions.load(path) == {
        "short_name": "a b",
        "sessions": [
            {"phase": "create-plan", "id": "bbbb2222", "session_id": None, "title": "SMP_42 sph-plan bbbb2222"}
        ],
    }


def test_drop_sessions_creates_no_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """AC-5, in part: no record, a record that cannot be used, no path: nothing is written, no lock either."""
    sessions = _sessions()
    sessions.drop_sessions(None, ["aaaa1111"])
    sessions.drop_sessions(tmp_path / "SMP_1.json", ["aaaa1111"])
    assert list(tmp_path.iterdir()) == []
    broken = tmp_path / "SMP_2.json"
    broken.write_text("{not json", encoding="utf-8")
    sessions.drop_sessions(broken, ["aaaa1111"])
    assert sorted(path.name for path in tmp_path.iterdir()) == ["SMP_2.json"]
    assert broken.read_text(encoding="utf-8") == "{not json"
    assert capsys.readouterr().err == ""

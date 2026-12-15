"""QS-498 C1/C2 — the sweep of the sessions whose worktree is gone.

``claude`` is the fake on ``PATH`` (``SPHarness/tests/conftest.py``): the sweep runs
its real commands against it. The records go to ``_record_under_tmp``, the
guard's files and the notices to ``$SPH_SESSIONS_DIR``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests._sample import SAMPLE_BASE, SAMPLE_NAMES, SAMPLE_SETTINGS, Sample
from SPHarness.tests.conftest import FakeClaude, write_settings


def _launcher() -> Any:
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    return claude_launcher


def _sessions() -> Any:
    from launchers import sessions  # type: ignore[import-not-found]

    return sessions


@pytest.fixture
def main(sample: Sample) -> Path:
    """The sample's main checkout, ``<tmp>/sample/repo``: its worktrees go to ``<tmp>/sample/repo-worktrees``."""
    return sample.main


def _worktree(main: Path, issue: int) -> Path:
    return main.parent / f"{main.name}-worktrees" / SAMPLE_NAMES.branch(issue)


def _entry(main: Path, issue: int = 42, *, sid: str = "aaaa1111", word: str = "sph-plan", **changes: Any) -> dict:
    entry = {
        "id": sid,
        "sessionId": f"{sid}-4003-8f18-00aa9692ed24",
        "kind": "background",
        "name": f"SMP_{issue} {word} a b",
        "cwd": str(_worktree(main, issue)),
        "state": "running",
        "startedAt": 1765227723000,
    }
    entry.update(changes)
    return entry


def _removed(fake_claude: FakeClaude) -> list[str]:
    return [call[1] for call in fake_claude.calls() if call[:1] == ["rm"]]


def _ghost_case(case: str, main: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict, Path]:
    """The listing entry of ``case``, and the main checkout given to the sweep."""
    if case == "ghost":
        return _entry(main), main
    if case == "ghost through a link":
        alias = tmp_path / "alias"
        alias.symlink_to(main.parent)
        return _entry(main), alias / main.name
    if case == "interactive":
        return _entry(main, kind="interactive"), main
    if case == "another name":
        return _entry(main, name="SMP_42 review a b"), main
    if case == "another number":
        return _entry(main, name="SMP_43 sph-plan a b"), main
    if case == "a zero-padded directory":  # QS-519: SMP_07 is not the directory of issue 7
        return _entry(main, 7, cwd=str(_worktree(main, 7).with_name("SMP_07"))), main
    if case == "a zero-padded name and directory":
        return _entry(main, 7, name="SMP_07 sph-plan a b", cwd=str(_worktree(main, 7).with_name("SMP_07"))), main
    if case == "outside the worktrees":
        return _entry(main, cwd=str(tmp_path / "elsewhere" / "SMP_42")), main
    if case == "worktree exists":
        _worktree(main, 42).mkdir(parents=True)
        return _entry(main), main
    if case == "own session after /clear":  # F-017: a new session id, the same job
        monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "8106c72e-de71-482b-b6ff-f23244229314")
        monkeypatch.setenv("CLAUDE_JOB_DIR", str(tmp_path / "jobs" / "aaaa1111"))
        return _entry(main), main
    assert case == "own session"
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "aaaa1111-4003-8f18-00aa9692ed24")
    return _entry(main), main


@pytest.mark.parametrize(
    ("case", "ghost"),
    [
        ("ghost", True),
        ("ghost through a link", True),
        ("interactive", False),
        ("another name", False),
        ("another number", False),
        ("a zero-padded directory", False),
        ("a zero-padded name and directory", False),
        ("outside the worktrees", False),
        ("worktree exists", False),
        ("own session", False),
        ("own session after /clear", False),
    ],
)
def test_only_a_pipeline_session_whose_worktree_is_gone_is_removed(
    main: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_claude: FakeClaude, case: str, ghost: bool
) -> None:
    """AC-1."""
    entry, given = _ghost_case(case, main, tmp_path, monkeypatch)
    fake_claude.agents([entry])
    result = _launcher().sweep(given)
    assert _removed(fake_claude) == (["aaaa1111"] if ghost else [])
    expected = ["Removed a session whose worktree is gone: SMP_42 sph-plan a b (aaaa1111)."] if ghost else []
    assert result == {"lines": expected, "listing_error": None}


@pytest.mark.parametrize("name", ["SMP_42 sph-plan", "SMP_42 sph-diag x", "SMP_42 sph-implem y z"])
def test_the_name_may_end_after_the_phase_word(main: Path, fake_claude: FakeClaude, name: str) -> None:
    fake_claude.agents([_entry(main, name=name)])
    _launcher().sweep(main)
    assert _removed(fake_claude) == ["aaaa1111"]


@pytest.mark.parametrize(
    "changes",
    [
        {"name": "SMP_42 sph-planning a b"},
        {"name": "SMP_42 plan a b"},
        {"name": "SMP_x sph-plan a b"},
        {"name": None},
        {"cwd": None},
        {"id": ""},
    ],
)
def test_an_entry_that_does_not_match_is_left(main: Path, fake_claude: FakeClaude, changes: dict) -> None:
    fake_claude.agents([_entry(main, **changes), "garbage"])
    assert _launcher().sweep(main)["lines"] == []
    assert _removed(fake_claude) == []


def test_a_stopped_ghost_is_removed(main: Path, fake_claude: FakeClaude) -> None:
    """AC-2: the listing includes the stopped sessions, and a stopped ghost is removed like a running one."""
    fake_claude.agents([_entry(main, state="stopped")])
    _launcher().sweep(main)
    assert fake_claude.calls() == [["agents", "--json", "--all"], ["rm", "aaaa1111"]]


@pytest.mark.parametrize(
    ("answer", "error"),
    [
        ("{not json", "its output is not JSON"),
        ('{"id": "x"}', "its output is not a list"),
        ("process", "error: unknown option '--all'"),
        ("not found", "claude was not found"),
    ],
)
def test_an_unreadable_listing_removes_nothing(
    main: Path, monkeypatch: pytest.MonkeyPatch, fake_claude: FakeClaude, answer: str, error: str
) -> None:
    """AC-3: nothing removed, nothing raised, ``listing_error`` says why; the notices are still taken."""
    claude_launcher = _launcher()
    if answer == "process":
        failed = subprocess.CompletedProcess(["claude"], 1, "", "error: unknown option '--all'\n")
        monkeypatch.setattr(claude_launcher, "_claude", lambda *_a, **_k: failed)
    elif answer == "not found":
        monkeypatch.setattr(claude_launcher, "_claude", lambda *_a, **_k: "claude was not found")
    else:
        fake_claude.agents(answer)
    _write_notice(main)
    result = claude_launcher.sweep(main)
    assert result["listing_error"] == error
    assert _removed(fake_claude) == []
    [line] = result["lines"]
    assert line.startswith("SMP_42 sph-implem a b (bbbb2222) was archived on ")


def test_without_a_main_checkout_nothing_runs(fake_claude: FakeClaude) -> None:
    """AC-3: no main checkout, no ``claude`` command, no line."""
    assert _launcher().sweep(None) == {"lines": [], "listing_error": None}
    assert fake_claude.calls() == []


def test_a_failed_removal_is_a_warning_line(main: Path, fake_claude: FakeClaude) -> None:
    """AC-4: the second line of C2, after the removed ones; the other ghosts are still removed."""
    fake_claude.agents([_entry(main, 42, sid="aaaa1111"), _entry(main, 43, sid="bbbb2222", word="sph-implem")])
    fake_claude.fail_rm("aaaa1111")
    result = _launcher().sweep(main)
    assert sorted(_removed(fake_claude)) == ["aaaa1111", "bbbb2222"]
    assert result["lines"] == [
        "Removed a session whose worktree is gone: SMP_43 sph-implem a b (bbbb2222).",
        "Warning: the session SMP_42 sph-plan a b (aaaa1111) could not be removed (error: the removal failed): "
        "its worktree is gone; remove it with claude rm aaaa1111.",
    ]


def test_a_removed_session_leaves_the_record(main: Path, fake_claude: FakeClaude, _record_under_tmp: Path) -> None:
    """AC-5: the record keeps its short name and its other sessions; the guard state is deleted."""
    sessions = _sessions()
    path = _record_under_tmp / "SMP_42.json"
    record = sessions.empty()
    record["short_name"] = "a b"
    sessions.add_session(record, phase="create-plan", id="aaaa1111", session_id=None, title="SMP_42 sph-plan a b")
    sessions.add_session(record, phase="implement-task", id="bbbb2222", session_id=None, title="SMP_42 sph-implem a b")
    sessions.save(path, record)
    directory = sessions.sessions_dir(main)
    sessions.write_guard_state(directory, "aaaa1111", "connected")
    sessions.write_guard_state(directory, "bbbb2222", "connected")
    assert sessions.write_cleared_session(directory, "aaaa1111", "8106c72e-x")  # QS-510 C2
    fake_claude.agents([_entry(main)])
    _launcher().sweep(main)
    assert sessions.load(path) == {
        "short_name": "a b",
        "sessions": [
            {"phase": "implement-task", "id": "bbbb2222", "session_id": None, "title": "SMP_42 sph-implem a b"}
        ],
    }
    assert sessions.read_guard_state(directory, "aaaa1111") is None
    assert sessions.read_cleared_session(directory, "aaaa1111") is None
    assert sessions.read_guard_state(directory, "bbbb2222") == "connected"


def test_a_ghost_without_a_record_is_removed_and_creates_no_file(
    main: Path, fake_claude: FakeClaude, _record_under_tmp: Path
) -> None:
    """AC-5: neither a record nor a lock file is created for it."""
    fake_claude.agents([_entry(main)])
    assert _launcher().sweep(main)["lines"] == [
        "Removed a session whose worktree is gone: SMP_42 sph-plan a b (aaaa1111)."
    ]
    assert list(_record_under_tmp.iterdir()) == []


def test_a_main_checkout_outside_a_repository_still_sweeps(tmp_path: Path, fake_claude: FakeClaude) -> None:
    """No sessions directory: the ghosts are removed, there is no notice to take."""
    main = tmp_path / "repo"
    main.mkdir()
    fake_claude.agents([_entry(main)])
    assert _launcher().sweep(main)["lines"] == [
        "Removed a session whose worktree is gone: SMP_42 sph-plan a b (aaaa1111)."
    ]


# --------------------------------------------------------------------------- #
# The notices (C2's third line)
# --------------------------------------------------------------------------- #


@pytest.fixture
def paris(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TZ", "Europe/Paris")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def _write_notice(main: Path, **changes: Any) -> dict:
    notice = {
        "at": "2026-12-08T21:02:03+00:00",
        "issue": 42,
        "id": "bbbb2222",
        "phase": "implement-task",
        "title": "SMP_42 sph-implem a b",
        "short_name": "a b",
        "worktree": str(_worktree(main, 42)),
    }
    notice.update(changes)
    sessions = _sessions()
    assert sessions.append_notice(sessions.sessions_dir(main), notice)
    return notice


def _record_ids(records: Path, *ids: str) -> None:
    sessions = _sessions()
    record = sessions.empty()
    record["short_name"] = "a b"
    for sid in ids:
        sessions.add_session(record, phase="implement-task", id=sid, session_id=None, title=f"SMP_42 sph-implem {sid}")
    sessions.save(records / "SMP_42.json", record)


@pytest.mark.usefixtures("paris")
def test_a_notice_is_printed_once(main: Path, fake_claude: FakeClaude, _record_under_tmp: Path) -> None:
    """AC-14: the third line of C2, with the command that starts the phase again; the next sweep prints nothing."""
    worktree = _worktree(main, 42)
    worktree.mkdir(parents=True)
    _record_ids(_record_under_tmp, "aaaa1111", "bbbb2222")
    _write_notice(main, short_name="ghost sessions")
    first = _launcher().sweep(main)["lines"]
    assert first == [
        "SMP_42 sph-implem a b (bbbb2222) was archived on 2026-12-08 22:02 while its task was running: "
        "the pipeline stopped it and started its removal. To start that phase again: "
        f"python SPHarness/scripts/next_step.py --next-cmd implement-task --work-dir {worktree} --issue 42 "
        "--title 'ghost sessions' --launch"
    ]
    assert _launcher().sweep(main)["lines"] == []


def test_a_notice_without_a_short_name_uses_the_title(
    main: Path, fake_claude: FakeClaude, _record_under_tmp: Path
) -> None:
    _worktree(main, 42).mkdir(parents=True)
    _record_ids(_record_under_tmp, "bbbb2222")
    _write_notice(main, short_name=None)
    [line] = _launcher().sweep(main)["lines"]
    assert line.endswith("--title 'SMP_42 sph-implem a b' --launch")


@pytest.mark.parametrize("record", ["gone", "unreadable", "without the session"])
def test_a_notice_of_a_session_no_longer_recorded_has_no_command(
    main: Path, fake_claude: FakeClaude, _record_under_tmp: Path, record: str
) -> None:
    """F-002: the record is gone (a finish with --keep-worktree), unreadable, or no longer holds the session."""
    _worktree(main, 42).mkdir(parents=True)
    if record == "unreadable":
        (_record_under_tmp / "SMP_42.json").write_text("{truncated", encoding="utf-8")
    elif record == "without the session":
        _record_ids(_record_under_tmp, "aaaa1111")
    _write_notice(main)
    [line] = _launcher().sweep(main)["lines"]
    assert line.endswith("the pipeline stopped it and started its removal.")


@pytest.mark.parametrize(
    ("zone", "at"), [("America/New_York", "0001-01-01T00:00:00+00:00"), ("Asia/Tokyo", "9999-12-31T23:59:59+00:00")]
)
def test_a_notice_whose_date_cannot_be_shown_is_skipped(
    main: Path,
    fake_claude: FakeClaude,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    zone: str,
    at: str,
) -> None:
    """F-012: the sweep never raises: a notice it cannot write out is skipped, with a warning on stderr."""
    monkeypatch.setenv("TZ", zone)
    time.tzset()
    try:
        _write_notice(main, at=at)
        _write_notice(main, id="cccc3333")
        lines = _launcher().sweep(main)["lines"]
    finally:
        monkeypatch.undo()
        time.tzset()
    assert [line.split()[4] for line in lines] == ["(cccc3333)"]
    assert "warning: a notice of an archived session could not be shown" in capsys.readouterr().err


@pytest.mark.usefixtures("paris")
def test_a_notice_of_a_task_that_is_gone_has_no_command(
    main: Path, fake_claude: FakeClaude, _record_under_tmp: Path
) -> None:
    """AC-14: the worktree no longer exists: the line ends after "removal."."""
    _record_ids(_record_under_tmp, "bbbb2222")
    _write_notice(main)
    assert _launcher().sweep(main)["lines"] == [
        "SMP_42 sph-implem a b (bbbb2222) was archived on 2026-12-08 22:02 while its task was running: "
        "the pipeline stopped it and started its removal."
    ]


def test_a_notice_of_a_phase_that_is_over_has_no_command(
    main: Path, fake_claude: FakeClaude, _record_under_tmp: Path
) -> None:
    """AC-14: the record holds a session launched after this one."""
    _worktree(main, 42).mkdir(parents=True)
    _record_ids(_record_under_tmp, "bbbb2222", "cccc3333")
    _write_notice(main)
    [line] = _launcher().sweep(main)["lines"]
    assert line.endswith("the pipeline stopped it and started its removal.")


def test_the_lines_come_in_order(main: Path, fake_claude: FakeClaude) -> None:
    """C2: the removed sessions, then the failed removals, then the notices."""
    fake_claude.agents([_entry(main, 42, sid="aaaa1111"), _entry(main, 43, sid="cccc3333")])
    fake_claude.fail_rm("aaaa1111")
    _write_notice(main)
    lines = _launcher().sweep(main)["lines"]
    assert [line.split()[0] for line in lines] == ["Removed", "Warning:", "SMP_42"]


# --------------------------------------------------------------------------- #
# The pieces
# --------------------------------------------------------------------------- #


def test_background_sessions_keeps_the_background_ones_with_an_id(fake_claude: FakeClaude) -> None:
    fake_claude.agents(
        [
            {"kind": "interactive", "sessionId": "i", "pid": 1},
            {"kind": "background", "id": "aaaa1111"},
            {"kind": "background"},
            {"kind": "background", "id": 3},
            "garbage",
        ]
    )
    assert _launcher().background_sessions() == ([{"kind": "background", "id": "aaaa1111"}], None)


def test_remove_sessions_runs_at_most_a_few_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """F-003: dozens of ghosts never start dozens of ``claude`` processes at once."""
    import threading

    claude_launcher = _launcher()
    lock = threading.Lock()
    running = [0, 0]  # now, most

    def remove_session(session: str, timeout: int = 0) -> str | None:
        with lock:
            running[0] += 1
            running[1] = max(running[1], running[0])
        time.sleep(0.02)
        with lock:
            running[0] -= 1
        return None

    monkeypatch.setattr(claude_launcher, "remove_session", remove_session)
    ids = [f"{n:08d}" for n in range(40)]
    assert claude_launcher.remove_sessions(ids) == [None] * 40
    assert 1 < running[1] <= claude_launcher.REMOVE_WORKERS


def test_remove_sessions_runs_in_parallel_and_keeps_the_order(monkeypatch: pytest.MonkeyPatch) -> None:
    """R2-31: through the module's ``remove_session``, so that a test that patches it sees its fake."""
    import threading

    claude_launcher = _launcher()
    barrier = threading.Barrier(2, timeout=5)
    seen: list[tuple[str, int]] = []

    def remove_session(session: str, timeout: int = 0) -> str | None:
        barrier.wait()
        seen.append((session, timeout))
        return None if session == "aaaa1111" else "boom"

    monkeypatch.setattr(claude_launcher, "remove_session", remove_session)
    assert claude_launcher.remove_sessions(["aaaa1111", "bbbb2222"], timeout=7) == [None, "boom"]
    assert sorted(seen) == [("aaaa1111", 7), ("bbbb2222", 7)]
    assert claude_launcher.remove_sessions([]) == []


def test_remove_session_detached(monkeypatch: pytest.MonkeyPatch) -> None:
    """``claude rm <id>`` in its own process session, every stream closed, not waited for."""
    claude_launcher = _launcher()
    seen: dict = {}

    class Popen:
        def __init__(self, argv: list[str], **kwargs: Any) -> None:
            seen.update(argv=argv, **kwargs)

    monkeypatch.setattr(claude_launcher.subprocess, "Popen", Popen)
    claude_launcher.remove_session_detached("aaaa1111")
    assert seen["argv"] == ["claude", "rm", "aaaa1111"]
    assert seen["start_new_session"] is True
    for stream in ("stdin", "stdout", "stderr"):
        assert seen[stream] is subprocess.DEVNULL


def test_remove_session_detached_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    claude_launcher = _launcher()

    def popen(*_a: Any, **_k: Any) -> None:
        raise FileNotFoundError("claude")

    monkeypatch.setattr(claude_launcher.subprocess, "Popen", popen)
    claude_launcher.remove_session_detached("aaaa1111")


def test_remove_session_detached_really_runs(fake_claude: FakeClaude) -> None:
    _launcher().remove_session_detached("aaaa1111")
    deadline = time.monotonic() + 10
    while ["rm", "aaaa1111"] not in fake_claude.calls() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert ["rm", "aaaa1111"] in fake_claude.calls()


def test_ghosts_in_the_known_worktrees_dirs(main: Path, tmp_path: Path, fake_claude: FakeClaude) -> None:
    """QS-514 AC-10: a gone <prefix>_<N> under the default directory or the one the settings give is a ghost; elsewhere it is not."""
    write_settings(main, {**SAMPLE_SETTINGS, "worktrees_dir": "../custom/{project}"})
    fake_claude.agents(
        [
            _entry(main, 42, sid="aaaa1111"),
            _entry(main, 43, sid="bbbb2222", cwd=str(main.parent / "custom" / "repo" / "SMP_43")),
            _entry(main, 44, sid="cccc3333", cwd=str(tmp_path / "elsewhere" / "SMP_44")),
            _entry(main, 45, sid="dddd4444", cwd=str(main.parent / "custom" / "repo" / "SMP_46")),
        ]
    )
    _launcher().sweep(main)
    assert sorted(_removed(fake_claude)) == ["aaaa1111", "bbbb2222"]


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        '{"worktrees_dir": null}',
        '{"worktrees_dir": "../wt\\ud800"}',  # review F-006: a lone surrogate
        "[" * 1_000_000 + "]" * 1_000_000,  # review F-010: RecursionError in json.loads
    ],
)
def test_unreadable_settings_keep_the_default_dir(main: Path, fake_claude: FakeClaude, content: str) -> None:
    """QS-514 AC-10: settings that cannot be read leave the default directory; the sweep does not raise."""
    write_settings(main, content)
    fake_claude.agents([_entry(main, 42)])
    result = _launcher().sweep(main)
    assert _removed(fake_claude) == ["aaaa1111"]
    assert result["listing_error"] is None


def test_worktree_of_branch(tmp_path: Path, sample: Sample) -> None:
    """QS-514 AC-9: the worktree git lists for a branch, wherever it is; the main checkout is never one."""
    import utils  # type: ignore[import-not-found]

    main = sample.main
    elsewhere = tmp_path / "elsewhere" / "SMP_5"
    renamed = tmp_path / "elsewhere" / "other-name"
    for path, name in ((elsewhere, "SMP_5"), (renamed, "SMP_6")):
        sample.git("worktree", "add", "-q", "-b", name, str(path))

    def real(path: Path | None) -> str | None:
        return None if path is None else os.path.realpath(path)

    assert real(utils.worktree_of_branch("SMP_5", main)) == os.path.realpath(elsewhere)
    assert real(utils.worktree_of_branch("SMP_6", main)) == os.path.realpath(renamed)
    assert utils.worktree_of_branch("SMP_7", main) is None
    assert utils.worktree_of_branch("SMP_", main) is None
    assert utils.worktree_of_branch(SAMPLE_BASE, main) is None  # the main checkout's branch
    # A worktree whose directory is gone is still listed by git, so still returned.
    shutil.rmtree(elsewhere)
    assert real(utils.worktree_of_branch("SMP_5", main)) == os.path.realpath(elsewhere)
    # git fails: not a repository.
    assert utils.worktree_of_branch("SMP_5", tmp_path / "nowhere") is None


# --------------------------------------------------------------------------- #
# Review round 2 — the sweep never raises (F-012), "gone" means gone (F-014)
# --------------------------------------------------------------------------- #


def test_a_malformed_listing_entry_is_skipped(main: Path, fake_claude: FakeClaude) -> None:
    """F-012: a name too long for ``int`` or a ``cwd`` with a NUL is skipped; the real ghost is still removed."""
    fake_claude.agents(
        [
            _entry(main, sid="bbbb2222", name=f"SMP_{'9' * 5000} sph-plan x"),
            _entry(main, sid="cccc3333", cwd=str(main.parent / "bad\x00dir" / "SMP_42")),
            _entry(main),
        ]
    )
    assert _launcher().sweep(main)["lines"] == [
        "Removed a session whose worktree is gone: SMP_42 sph-plan a b (aaaa1111)."
    ]
    assert _removed(fake_claude) == ["aaaa1111"]


def test_a_notice_without_a_short_name_key_is_skipped(
    main: Path, fake_claude: FakeClaude, capsys: pytest.CaptureFixture[str]
) -> None:
    """F-012: the key must be there (``null`` is allowed); a notice without it is a broken line."""
    notice = _write_notice(main)
    sessions = _sessions()
    directory = sessions.sessions_dir(main)
    (directory / "notices.jsonl").write_text(
        json.dumps({key: value for key, value in notice.items() if key != "short_name"}) + "\n", encoding="utf-8"
    )
    assert _launcher().sweep(main)["lines"] == []
    assert "warning: a notice of an archived session was skipped" in capsys.readouterr().err


def test_a_notice_that_breaks_its_line_is_skipped(
    main: Path, fake_claude: FakeClaude, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    claude_launcher = _launcher()

    def broken(*_a: Any) -> str:
        raise KeyError("short_name")

    monkeypatch.setattr(claude_launcher, "_notice_line", broken)
    _write_notice(main)
    assert claude_launcher.sweep(main)["lines"] == []
    assert "could not be shown" in capsys.readouterr().err


def test_the_sweep_never_raises(main: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """F-012: whatever goes wrong inside, the sweep gives back a warning line, never an exception."""
    claude_launcher = _launcher()

    def boom(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("unexpected")

    monkeypatch.setattr(claude_launcher, "background_sessions", boom)
    assert claude_launcher.sweep(main) == {
        "lines": ["Warning: the sweep of the ghost sessions stopped (RuntimeError: unexpected)."],
        "listing_error": None,
    }


@pytest.mark.parametrize(
    ("error", "gone"),
    [(FileNotFoundError, True), (NotADirectoryError, True), (PermissionError, False), (OSError, False)],
)
def test_only_a_worktree_that_does_not_exist_is_gone(
    main: Path, fake_claude: FakeClaude, monkeypatch: pytest.MonkeyPatch, error: type, gone: bool
) -> None:
    """F-014: a worktree that cannot be looked at (EACCES, an I/O error) is not taken for gone."""
    import os as real_os

    claude_launcher = _launcher()
    worktree = str(_worktree(main, 42))
    real_stat = real_os.stat

    def stat(path: Any, *a: Any, **k: Any) -> Any:
        if str(path) == worktree:
            raise error(5, "stat failed")
        return real_stat(path, *a, **k)

    monkeypatch.setattr(claude_launcher.os, "stat", stat)
    fake_claude.agents([_entry(main)])
    claude_launcher.sweep(main)
    assert _removed(fake_claude) == (["aaaa1111"] if gone else [])


@pytest.mark.parametrize(
    ("job", "current", "short", "expected"),
    [
        ("/u/.claude/jobs/aaaa1111", "8106c72e-x", "aaaa1111", True),
        ("", "aaaa1111-x", "aaaa1111", True),
        ("/u/.claude/jobs/bbbb2222", "aaaa1111-x", "aaaa1111", True),
        ("/u/.claude/jobs/bbbb2222", "8106c72e-x", "aaaa1111", False),
        ("", "", "aaaa1111", False),
    ],
)
def test_is_current_session(
    monkeypatch: pytest.MonkeyPatch, job: str, current: str, short: str, expected: bool
) -> None:
    """F-017: a background session keeps its job (``$CLAUDE_JOB_DIR``) across /clear, not its session id."""
    monkeypatch.setenv("CLAUDE_JOB_DIR", job)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", current)
    assert _launcher().is_current_session(short) is expected


@pytest.mark.parametrize(
    ("job", "current", "cleared", "expected"),
    [
        ("", "aaaa1111-x", None, True),  # the session id starts with the id
        ("/u/.claude/jobs/aaaa1111", "8106c72e-x", "8106c72e-x", True),  # /clear'ed, registered
        ("/u/.claude/jobs/aaaa1111", "8106c72e-x", None, False),  # a nested claude
        ("/u/.claude/jobs/aaaa1111", "8106c72e-x", "9999ffff-y", False),  # registered for another id
        ("/u/.claude/jobs/aaaa1111", "", "", False),  # an empty file, no session id
        ("/u/.claude/jobs/aaaa1111", "8106c72e-x", "<dir>", False),  # cannot be read
        ("", "", None, False),  # neither variable
    ],
)
def test_is_guarded_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job: str, current: str, cleared: str | None, expected: bool
) -> None:
    """QS-510 AC-1: the job directory counts only for the id registered at a ``/clear`` of that job."""
    monkeypatch.setenv("CLAUDE_JOB_DIR", job)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", current)
    path = tmp_path / "guard" / "aaaa1111.cleared"
    if cleared == "<dir>":
        path.mkdir(parents=True)
    elif cleared is not None:
        path.parent.mkdir(parents=True)
        path.write_text(cleared + "\n", encoding="utf-8")
    assert _launcher().is_guarded_session("aaaa1111", tmp_path) is expected


@pytest.mark.parametrize(
    ("job", "pid", "recorded", "expected"),
    [
        ("/u/.claude/jobs/aaaa1111", "64004", "64004", True),  # the session's own /clear
        ("/u/.claude/jobs/aaaa1111", "70001", "64004", False),  # a nested claude's /clear
        ("/u/.claude/jobs/aaaa1111", "64004", None, False),  # no process recorded yet
        ("/u/.claude/jobs/aaaa1111", "", "", False),  # no process at all
        ("/u/.claude/jobs/bbbb2222", "64004", "64004", False),  # another job
        ("", "64004", "64004", False),  # no job
    ],
)
def test_is_clearing_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, job: str, pid: str, recorded: str | None, expected: bool
) -> None:
    """Review F-004: a /clear is the session's own when its job is the session's and its process the recorded one."""
    monkeypatch.setenv("CLAUDE_JOB_DIR", job)
    monkeypatch.setenv("CLAUDE_PID", pid)
    if recorded is not None:
        path = tmp_path / "guard" / "aaaa1111.pid"
        path.parent.mkdir(parents=True)
        path.write_text(recorded, encoding="utf-8")
    assert _launcher().is_clearing_session("aaaa1111", tmp_path) is expected

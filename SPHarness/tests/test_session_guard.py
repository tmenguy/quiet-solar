"""QS-498 C4 — the archive guard, ``SPHarness/scripts/session_guard.py``.

The guard runs in this process, with its stdin and its environment set by
the test; the detached ``claude rm`` is replaced by a recorder. The record,
the guard state and the notices live in ``$SPH_SESSIONS_DIR`` (temporary).
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS
from SPHarness.tests._sample import SAMPLE_NAMES, SAMPLE_SETTINGS
from SPHarness.tests.conftest import FakeClaude, write_settings

SID = "aaaa1111"
FULL = f"{SID}-394c-4003-8f18-00aa9692ed24"
JOB = f"/Users/x/.claude/jobs/{SID}"
CLEARED = "8106c72e-de71-482b-b6ff-f23244229314"
CHILD = "00b0b3e8-1c2d-4e5f-8a9b-0c1d2e3f4a5b"
PID = "64004"  # the session's process (CLAUDE_PID)
CHILD_PID = "70001"  # a claude started from its shell
SCRIPT = HARNESS_SCRIPTS / "session_guard.py"
ARCHIVED_TEXT = (
    "This session was archived (its Remote Control was ended): the pipeline removes it. "
    "Its commits and its worktree stay."
)


def _sessions() -> Any:
    from launchers import sessions  # type: ignore[import-not-found]

    return sessions


class Guard:
    """One pipeline session of #42, recorded, in the worktree ``project``."""

    def __init__(self, project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        from launchers import claude as claude_launcher  # type: ignore[import-not-found]

        self.project = project
        self.monkeypatch = monkeypatch
        self.removed: list[str] = []
        sessions = _sessions()
        self.path = sessions.record_path(project, 42)
        self.directory = self.path.parent
        record = sessions.empty()
        record["short_name"] = "a b"
        sessions.add_session(record, phase="create-plan", id="0000aaaa", session_id=None, title="SMP_42 sph-plan a b")
        sessions.add_session(record, phase="implement-task", id=SID, session_id=FULL, title="SMP_42 sph-implem a b")
        sessions.save(self.path, record)
        monkeypatch.setattr(claude_launcher, "remove_session_detached", self.removed.append)
        monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", FULL)
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(project))
        monkeypatch.setenv("CLAUDE_PID", PID)

    def connected(self, yes: bool) -> None:
        if yes:
            self.monkeypatch.setenv("CLAUDE_CODE_BRIDGE_SESSION_ID", "session_01Ec2BDhr2jmgC6UJHEee1Ur")
        else:
            self.monkeypatch.delenv("CLAUDE_CODE_BRIDGE_SESSION_ID", raising=False)

    def state(self) -> str | None:
        return _sessions().read_guard_state(self.directory, SID)

    def cleared(self) -> str | None:
        return _sessions().read_cleared_session(self.directory, SID)

    def process(self) -> str | None:
        return _sessions().read_session_process(self.directory, SID)

    def record_process(self) -> None:
        """The session ran a hook before: its process is recorded."""
        assert _sessions().write_session_process(self.directory, SID, PID)

    def files(self) -> list[str]:
        guard = self.directory / "guard"
        return sorted(path.name for path in guard.iterdir()) if guard.is_dir() else []

    def set_state(self, state: str) -> None:
        assert _sessions().write_guard_state(self.directory, SID, state)

    def notices(self) -> list[dict]:
        path = self.directory / "notices.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def run(self, event: str = "PreToolUse", stdin: str | None = None, **fields: Any) -> int:
        import session_guard  # type: ignore[import-not-found]

        payload = {"hook_event_name": event, "session_id": FULL, **fields}
        if event == "PreToolUse":
            payload.update(tool_name="Bash", tool_input={"command": "git push"})
        self.monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload) if stdin is None else stdin))
        return session_guard.main()


@pytest.fixture
def guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Guard:
    """The task's worktree carries the sample's ``.sph/settings.json`` (read from disk, no commit): the script run as a
    subprocess reads them."""
    project = tmp_path / "repo-worktrees" / SAMPLE_NAMES.branch(42)
    project.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    write_settings(project, SAMPLE_SETTINGS)
    return Guard(project, monkeypatch)


@pytest.mark.parametrize("event", ["PreToolUse", "Stop"])
def test_a_connected_session_is_marked(guard: Guard, capsys: pytest.CaptureFixture[str], event: str) -> None:
    """AC-11."""
    guard.connected(True)
    assert guard.run(event) == 0
    assert guard.state() == "connected"
    assert guard.run(event) == 0  # already connected: nothing changes
    assert guard.state() == "connected"
    assert guard.removed == []
    assert capsys.readouterr().err == ""


def test_a_reconnected_session_is_connected_again(guard: Guard) -> None:
    """AC-11: a state ``archived`` becomes ``connected`` again."""
    guard.set_state("archived")
    guard.connected(True)
    assert guard.run() == 0
    assert guard.state() == "connected"
    assert guard.removed == []


@pytest.mark.parametrize(("event", "code"), [("PreToolUse", 2), ("Stop", 0)])
def test_an_archived_session_removes_itself(
    guard: Guard, capsys: pytest.CaptureFixture[str], event: str, code: int
) -> None:
    """AC-12: the state ``archived``, one notice, the detached removal, the text on stderr; 2 blocks the command."""
    guard.set_state("connected")
    guard.connected(False)
    assert guard.run(event) == code
    assert guard.state() == "archived"
    assert guard.removed == [SID]
    assert capsys.readouterr().err.strip() == ARCHIVED_TEXT
    [notice] = guard.notices()
    at = notice.pop("at")
    assert at.endswith("+00:00")
    assert notice == {
        "issue": 42,
        "id": SID,
        "phase": "implement-task",
        "title": "SMP_42 sph-implem a b",
        "short_name": "a b",
        "worktree": str(guard.project),
    }


@pytest.fixture
def read_only(guard: Guard) -> Iterator[None]:
    """The guard's directory and the sessions directory can be read, not written."""
    guard.set_state("connected")
    dirs = [guard.directory / "guard", guard.directory]
    for directory in dirs:
        directory.chmod(0o500)
    yield
    for directory in dirs:
        directory.chmod(0o700)


@pytest.mark.usefixtures("read_only")
def test_the_removal_needs_neither_the_state_nor_the_notice(guard: Guard, capsys: pytest.CaptureFixture[str]) -> None:
    """AC-12: a state or a notice that cannot be written does not stop the removal."""
    guard.connected(False)
    assert guard.run() == 2
    assert guard.state() == "connected"  # could not be written
    assert guard.notices() == []
    assert guard.removed == [SID]
    assert ARCHIVED_TEXT in capsys.readouterr().err


def test_a_second_command_after_the_archive_is_blocked_too(guard: Guard) -> None:
    """AC-22: every later shell command is blocked and starts the removal again; one notice only."""
    guard.set_state("connected")
    guard.connected(False)
    assert guard.run() == 2
    assert guard.run() == 2
    assert guard.run("Stop") == 0
    assert guard.removed == [SID, SID, SID]
    assert len(guard.notices()) == 1


def test_two_hooks_at_once_write_one_notice(guard: Guard) -> None:
    """R2-25: two sub-agents both read ``connected``; only the hook that moves the state writes the notice."""
    sessions = _sessions()
    guard.set_state("connected")
    guard.connected(False)
    real_read = sessions.read_guard_state
    guard.monkeypatch.setattr(sessions, "read_guard_state", lambda *_a: "connected")  # both saw it before the move
    assert guard.run() == 2
    assert guard.run() == 2
    guard.monkeypatch.setattr(sessions, "read_guard_state", real_read)
    assert len(guard.notices()) == 1
    assert guard.state() == "archived"


@pytest.mark.parametrize(
    "case",
    ["not a task directory", "no session id", "not recorded", "unreadable record", "stdin not JSON", "no state"],
)
def test_the_guard_leaves_every_other_session_alone(
    guard: Guard, tmp_path: Path, capsys: pytest.CaptureFixture[str], case: str
) -> None:
    """AC-13: exit 0, nothing written, nothing removed."""
    guard.connected(case != "no state")
    stdin = None
    if case == "not a task directory":
        other = tmp_path / "repo"
        other.mkdir()
        subprocess.run(["git", "init", "-q", str(other)], check=True)
        guard.monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(other))
    elif case == "no session id":
        guard.monkeypatch.delenv("CLAUDE_CODE_SESSION_ID")
    elif case == "not recorded":
        guard.monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "ffff9999-started-by-hand")
    elif case == "unreadable record":
        guard.path.write_text("{truncated", encoding="utf-8")
    elif case == "stdin not JSON":
        stdin = "not json"
    before = {path.relative_to(guard.directory) for path in guard.directory.rglob("*")}
    assert guard.run(stdin=stdin) == 0
    assert guard.run("Stop", stdin=stdin) == 0
    after = {path.relative_to(guard.directory) for path in guard.directory.rglob("*")}
    # A recorded session that has not connected yet only gets its process recorded (review F-004).
    assert after - before == ({Path("guard"), Path("guard", f"{SID}.pid")} if case == "no state" else set())
    assert before <= after
    assert guard.removed == []
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("stdin", ["[]", ""])
def test_a_hook_input_that_is_not_an_object_is_ignored(guard: Guard, stdin: str) -> None:
    guard.set_state("connected")
    guard.connected(False)
    assert guard.run(stdin=stdin) == 0
    assert guard.removed == []


@pytest.mark.parametrize("source", ["startup", "resume", "clear"])
def test_a_resumed_session_is_not_taken_for_archived(guard: Guard, source: str) -> None:
    """AC-21: ``SessionStart`` forgets the state; the first command without the variable then removes nothing."""
    if source == "clear":
        guard.monkeypatch.setenv("CLAUDE_JOB_DIR", JOB)  # a real /clear keeps the session's job and process
        guard.record_process()
    guard.set_state("connected")
    guard.connected(False)
    assert guard.run("SessionStart", source=source) == 0
    assert guard.state() is None
    assert guard.run() == 0
    assert guard.removed == []
    assert guard.notices() == []


def test_a_compaction_keeps_the_state(guard: Guard) -> None:
    """AC-21: ``SessionStart`` with ``source: compact`` keeps the state."""
    guard.set_state("connected")
    guard.connected(False)
    assert guard.run("SessionStart", source="compact") == 0
    assert guard.state() == "connected"
    assert guard.removed == []


def test_the_script_runs_as_a_hook(guard: Guard, fake_claude: FakeClaude) -> None:
    """The file itself, as the hook command runs it: stdin, environment, exit code, stderr, a real (fake) removal."""
    guard.set_state("connected")
    guard.connected(False)
    payload = json.dumps({"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": "ls"}})
    result = subprocess.run(
        [sys.executable, str(SCRIPT)], input=payload, capture_output=True, text=True, env=dict(os.environ)
    )
    assert result.returncode == 2
    assert result.stderr.strip() == ARCHIVED_TEXT
    assert result.stdout == ""
    # QS-557: the script read the issue from the worktree's name with the sample's prefix.
    (notice,) = guard.notices()
    assert (notice["issue"], Path(notice["worktree"]).name) == (42, SAMPLE_NAMES.branch(42))


def test_a_cleared_session_is_still_guarded(guard: Guard) -> None:
    """F-017, QS-510 AC-3: /clear registers the new session id for the job; the session is then guarded by it."""
    guard.monkeypatch.setenv("CLAUDE_JOB_DIR", JOB)
    guard.connected(True)
    assert guard.run() == 0  # a command before the /clear: connected, its process recorded
    assert guard.process() == PID
    guard.monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", CLEARED)
    assert guard.run("SessionStart", source="clear") == 0
    assert guard.cleared() == CLEARED
    assert guard.run() == 0
    assert guard.state() == "connected"
    guard.connected(False)
    assert guard.run() == 2
    assert guard.removed == [SID]


@pytest.mark.parametrize("source", ["startup", "resume"])
def test_a_session_start_keeps_the_cleared_id(guard: Guard, source: str) -> None:
    """QS-510 AC-3: a later ``SessionStart`` forgets the state and its claim, never the id registered at /clear."""
    sessions = _sessions()
    guard.monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", CLEARED)
    guard.monkeypatch.setenv("CLAUDE_JOB_DIR", JOB)
    assert sessions.write_cleared_session(guard.directory, SID, CLEARED)
    guard.set_state("connected")
    assert sessions.claim_archive(guard.directory, SID)
    assert guard.run("SessionStart", source=source) == 0
    assert guard.files() == [f"{SID}.cleared", f"{SID}.pid"]
    assert guard.cleared() == CLEARED
    assert guard.process() == PID


def test_a_second_clear_registers_the_newer_id(guard: Guard) -> None:
    """QS-510 AC-3: a second /clear replaces the registered id; the older one is no longer the session."""
    guard.monkeypatch.setenv("CLAUDE_JOB_DIR", JOB)
    guard.record_process()
    guard.monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", CLEARED)
    assert guard.run("SessionStart", source="clear") == 0
    newer = "9999ffff-aaaa-4bbb-8ccc-dddddddddddd"
    guard.monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", newer)
    assert guard.run("SessionStart", source="clear") == 0
    assert guard.cleared() == newer
    guard.set_state("connected")
    guard.connected(False)
    guard.monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", CLEARED)  # the id of the first /clear
    assert guard.run() == 0
    assert guard.removed == []
    guard.monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", newer)
    assert guard.run() == 2
    assert guard.removed == [SID]


@pytest.mark.parametrize("job", ["", "/Users/x/.claude/jobs/ffff9999"])
def test_a_clear_outside_a_recorded_job_registers_nothing(guard: Guard, job: str) -> None:
    """QS-510 C3: ``source: clear`` with no job, or the job of no recorded session, is no pipeline session."""
    if job:
        guard.monkeypatch.setenv("CLAUDE_JOB_DIR", job)
    guard.set_state("connected")
    assert guard.run("SessionStart", source="clear") == 0
    assert guard.files() == [SID]
    assert guard.state() == "connected"
    assert not list(guard.directory.glob("guard/*.cleared"))


@pytest.mark.parametrize("case", ["start", "archive", "reconnect", "parent cleared", "clear"])
def test_a_nested_claude_leaves_its_parent_alone(guard: Guard, capsys: pytest.CaptureFixture[str], case: str) -> None:
    """QS-510 AC-2: a ``claude`` started from the session's shell has its job, another id and another process."""
    sessions = _sessions()
    guard.record_process()  # the parent ran a hook before
    guard.monkeypatch.setenv("CLAUDE_JOB_DIR", JOB)
    guard.monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", CHILD)
    guard.monkeypatch.setenv("CLAUDE_PID", CHILD_PID)
    claim = guard.directory / "guard" / f"{SID}.archived"  # the parent's archive claim
    if case == "start":
        guard.set_state("connected")
        claim.touch()
        assert guard.run("SessionStart", source="startup") == 0
        assert guard.state() == "connected"
        assert claim.exists()
    elif case == "archive":
        guard.set_state("connected")
        guard.connected(False)
        assert guard.run() == 0
        assert guard.state() == "connected"
        assert guard.notices() == []
    elif case == "reconnect":
        guard.set_state("archived")
        guard.connected(True)  # inherited from the parent's shell
        assert guard.run() == 0
        assert guard.state() == "archived"
    else:
        # The parent was /clear'ed; the child starts, or is /clear'ed itself (review F-004).
        assert sessions.write_cleared_session(guard.directory, SID, CLEARED)
        guard.set_state("connected")
        claim.touch()
        assert guard.run("SessionStart", source="startup" if case == "parent cleared" else "clear") == 0
        guard.connected(False)
        assert guard.run() == 0
        assert guard.state() == "connected"
        assert claim.exists()
        assert guard.cleared() == CLEARED
    assert guard.process() == PID
    assert guard.removed == []
    assert capsys.readouterr().err == ""


def test_a_recorded_session_records_its_process(guard: Guard) -> None:
    """Review F-004: every hook of the session records its ``CLAUDE_PID``, written only when it changes."""
    guard.connected(True)
    assert guard.run() == 0
    assert guard.process() == PID
    path = guard.directory / "guard" / f"{SID}.pid"
    stamp = path.stat().st_mtime_ns, path.stat().st_ino
    assert guard.run("Stop") == 0
    assert (path.stat().st_mtime_ns, path.stat().st_ino) == stamp
    guard.monkeypatch.setenv("CLAUDE_PID", "64999")  # the session woken in its job, in a new process
    assert guard.run() == 0
    assert guard.process() == "64999"
    path.unlink()
    guard.monkeypatch.delenv("CLAUDE_PID")
    assert guard.run() == 0
    assert guard.process() is None


@pytest.mark.parametrize("source", ["startup", "resume", "clear"])
def test_a_session_start_never_loses_the_process(guard: Guard, source: str) -> None:
    """Review F-012: a ``SessionStart`` keeps ``guard/<id>.pid`` even when its rewrite fails, so a later /clear matches."""
    guard.monkeypatch.setenv("CLAUDE_JOB_DIR", JOB)
    guard.record_process()
    guard.monkeypatch.setattr(_sessions(), "write_session_process", lambda *_a: False)  # the disk is full
    if source == "clear":
        guard.monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", CLEARED)
    guard.set_state("connected")
    assert guard.run("SessionStart", source=source) == 0
    assert guard.state() is None  # the session was recognized: its state is forgotten
    assert guard.process() == PID


def test_a_clear_before_any_recorded_process_registers_nothing(guard: Guard) -> None:
    """Review F-004: with no process recorded for the session, a /clear in its job is taken for a nested one."""
    guard.monkeypatch.setenv("CLAUDE_JOB_DIR", JOB)
    guard.monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", CLEARED)
    guard.set_state("connected")
    assert guard.run("SessionStart", source="clear") == 0
    assert guard.cleared() is None
    assert guard.state() == "connected"
    assert guard.files() == [SID]


# --------------------------------------------------------------------------- #
# QS-521 AC-7 — the guard and the project's prefix
# --------------------------------------------------------------------------- #


def _zz_project(tmp_path: Path, name: str, settings: str) -> Path:
    """A main checkout named ``name`` whose tracked settings file holds ``settings``."""
    project = tmp_path / "work" / name
    project.mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    write_settings(project, settings)
    return project


def _run_guard(monkeypatch: pytest.MonkeyPatch, project: Path | str, session: str | None = FULL) -> int:
    import session_guard  # type: ignore[import-not-found]

    if session is None:
        monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
    else:
        monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", session)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(project))
    monkeypatch.setenv("CLAUDE_PID", PID)
    monkeypatch.delenv("CLAUDE_CODE_BRIDGE_SESSION_ID", raising=False)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps({"hook_event_name": "PreToolUse", "session_id": FULL})))
    return session_guard.main()


def _watch_reads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    import project_settings  # type: ignore[import-not-found]

    seen: list[str] = []
    real_run = subprocess.run
    real_prefix = project_settings.project_prefix

    def run(cmd: Any, *a: Any, **k: Any) -> Any:
        seen.append(f"command {cmd}")
        return real_run(cmd, *a, **k)

    def prefix(main: Any) -> Any:
        seen.append(f"read {main}")
        return real_prefix(main)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(project_settings, "project_prefix", prefix)
    return seen


@pytest.mark.real_task_names
@pytest.mark.parametrize(("name", "session"), [("ZZ_7", None), ("sample", FULL)])
def test_the_guard_reads_nothing_outside_a_task_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], name: str, session: Any
) -> None:
    project = _zz_project(tmp_path, name, "not json")
    seen = _watch_reads(monkeypatch)
    assert _run_guard(monkeypatch, project, session) == 0
    assert seen == []
    assert capsys.readouterr() == ("", "")


@pytest.mark.real_task_names
def test_bad_settings_leave_the_guard_at_exit_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    removed: list[str] = []
    monkeypatch.setattr(claude_launcher, "remove_session_detached", removed.append)
    project = _zz_project(tmp_path, "ZZ_7", "not json")
    record = Path(os.environ["SPH_SESSIONS_DIR"])
    sessions = _sessions()
    rec = sessions.empty()
    sessions.add_session(rec, phase="implement-task", id=SID, session_id=FULL, title="ZZ_7 sph-implem a b")
    sessions.save(record / "ZZ_7.json", rec)
    sessions.write_guard_state(record, SID, "connected")
    assert _run_guard(monkeypatch, project) == 0
    assert removed == []
    assert capsys.readouterr() == ("", "")


@pytest.mark.real_task_names
def test_the_guard_removes_an_archived_session_under_another_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    removed: list[str] = []
    monkeypatch.setattr(claude_launcher, "remove_session_detached", removed.append)
    project = _zz_project(tmp_path, "ZZ_7", json.dumps({"project_prefix": "ZZ"}))
    directory = Path(os.environ["SPH_SESSIONS_DIR"])
    sessions = _sessions()
    rec = sessions.empty()
    sessions.add_session(rec, phase="implement-task", id=SID, session_id=FULL, title="ZZ_7 sph-implem a b")
    sessions.save(directory / "ZZ_7.json", rec)
    sessions.write_guard_state(directory, SID, "connected")
    assert _run_guard(monkeypatch, project) == 2
    assert removed == [SID]
    assert capsys.readouterr().err.strip() == ARCHIVED_TEXT
    assert [notice["issue"] for notice in _notices(directory)] == [7]


def _notices(directory: Path) -> list[dict]:
    path = directory / "notices.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.mark.real_task_names
@pytest.mark.parametrize("other", ["sample", "default"])
def test_the_guard_ignores_another_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], other: str
) -> None:
    """A ``ZZ`` project's guard ignores a task of another prefix: the sample's, and the default one, which a
    guard that ignored the settings would take for its own."""
    import task_names  # type: ignore[import-not-found]
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    names = SAMPLE_NAMES if other == "sample" else task_names.TaskNames(task_names.PROJECT_PREFIX)
    removed: list[str] = []
    monkeypatch.setattr(claude_launcher, "remove_session_detached", removed.append)
    project = _zz_project(tmp_path, names.branch(7), json.dumps({"project_prefix": "ZZ"}))
    directory = Path(os.environ["SPH_SESSIONS_DIR"])
    sessions = _sessions()
    rec = sessions.empty()
    sessions.add_session(
        rec, phase="implement-task", id=SID, session_id=FULL, title=names.session_name(7, "sph-implem", "a b")
    )
    sessions.save(directory / names.sessions_record(7), rec)
    sessions.write_guard_state(directory, SID, "connected")
    assert _run_guard(monkeypatch, project) == 0
    assert removed == []
    assert capsys.readouterr() == ("", "")


@pytest.mark.real_task_names
def test_a_task_directory_that_is_gone_leaves_the_guard_at_exit_0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run_guard(monkeypatch, tmp_path / "gone" / "ZZ_7") == 0
    assert capsys.readouterr() == ("", "")

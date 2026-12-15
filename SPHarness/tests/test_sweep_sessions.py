"""QS-498 C3/AC-6 — ``SPHarness/scripts/sweep_sessions.py``, run as a script against the fake ``claude``."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS
from SPHarness.tests._sample import SAMPLE_SETTINGS
from SPHarness.tests.conftest import FakeClaude, write_settings

SCRIPT = HARNESS_SCRIPTS / "sweep_sessions.py"


def _run(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """The script as a child process."""
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, cwd=str(cwd))


def _main(cwd: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> tuple[int, dict]:
    """The script in this process: its exit code and its JSON."""
    import sweep_sessions  # type: ignore[import-not-found]

    monkeypatch.chdir(cwd)
    monkeypatch.setattr(sys, "argv", ["sweep_sessions.py"])
    code = 0
    try:
        sweep_sessions.main()
    except SystemExit as exc:
        code = int(exc.code or 0)
    return code, json.loads(capsys.readouterr().out)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A main checkout with the sample's ``.sph/settings.json`` (read from disk, no commit): the script run as a child
    process reads them too."""
    main = tmp_path / "repo"
    main.mkdir()
    subprocess.run(["git", "init", "-q", str(main)], check=True)
    write_settings(main, SAMPLE_SETTINGS)
    (main / "sub").mkdir()
    return main


def test_the_command_prints_what_it_removed(repo: Path, fake_claude: FakeClaude) -> None:
    """From a subdirectory: the main checkout is the parent of the git common dir."""
    ghost = {
        "id": "aaaa1111",
        "kind": "background",
        "name": "SMP_42 sph-plan a b",
        "cwd": str(repo.parent / "repo-worktrees" / "SMP_42"),
    }
    fake_claude.agents([ghost])
    result = _run(repo / "sub")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {
        "listing_error": None,
        "message": "Removed a session whose worktree is gone: SMP_42 sph-plan a b (aaaa1111).",
    }
    assert ["rm", "aaaa1111"] in fake_claude.calls()


def test_no_ghost(repo: Path, fake_claude: FakeClaude, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    assert _main(repo, monkeypatch, capsys) == (0, {"listing_error": None, "message": "No ghost session."})


def test_an_unreadable_listing_is_exit_zero(
    repo: Path, fake_claude: FakeClaude, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    fake_claude.agents("{not json")
    assert _main(repo, monkeypatch, capsys) == (
        0,
        {
            "listing_error": "its output is not JSON",
            "message": "Warning: the running sessions could not be read (its output is not JSON): "
            "no ghost session was looked for.",
        },
    )


def test_the_warning_comes_before_the_notices(
    repo: Path, fake_claude: FakeClaude, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from launchers import sessions  # type: ignore[import-not-found]

    notice = {
        "at": "2026-12-08T21:02:03+00:00",
        "issue": 42,
        "id": "bbbb2222",
        "phase": "implement-task",
        "title": "SMP_42 sph-implem a b",
        "short_name": "a b",
        "worktree": str(repo.parent / "repo-worktrees" / "SMP_42"),
    }
    assert sessions.append_notice(sessions.sessions_dir(repo), notice)
    fake_claude.agents("{not json")
    message = _main(repo, monkeypatch, capsys)[1]["message"].splitlines()
    assert message[0].startswith("Warning: the running sessions could not be read")
    assert message[1].startswith("SMP_42 sph-implem a b (bbbb2222) was archived on ")


def test_outside_a_repository_is_exit_one(
    tmp_path: Path, fake_claude: FakeClaude, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    code, out = _main(tmp_path, monkeypatch, capsys)
    assert code == 1
    assert out["error"] == "not in a git repository"
    assert str(tmp_path) in out["detail"]
    assert fake_claude.calls() == []


def test_an_argument_is_refused(repo: Path) -> None:
    assert _run(repo, "--bogus").returncode == 2

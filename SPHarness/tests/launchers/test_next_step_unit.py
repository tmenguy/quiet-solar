"""In-process unit tests for ``SPHarness/scripts/next_step.py``.

Subprocess tests in ``test_next_step_cli.py`` cover the happy path and
JSON error contract. These tests verify behaviour that's awkward to
exercise via subprocess — specifically, the narrowing of the
``except`` clause to ``UnknownPhaseError`` only.

Importing ``next_step`` in-process is safe under the launcher conftest
which adds ``SPHarness/scripts/`` to ``sys.path`` and tears it down per-test.
"""

from __future__ import annotations

import sys

import pytest


def _set_argv(monkeypatch: pytest.MonkeyPatch, next_cmd: str = "create-plan") -> None:
    """Install a minimal valid sys.argv for ``next_step.main()``."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "next_step.py",
            "--next-cmd",
            next_cmd,
            "--work-dir",
            "/tmp/work",
            "--issue",
            "1",
            "--title",
            "Title",
        ],
    )


def test_next_step_propagates_non_phase_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-phase ``ValueError`` from build_payload propagates uncaught.

    Only ``UnknownPhaseError`` is caught; everything else propagates (a
    non-zero exit with the original traceback) instead of being
    misreported as 'unknown phase'.
    """
    import next_step  # type: ignore[import-not-found]

    def build_payload(*_args: object, **_kwargs: object) -> dict:
        raise ValueError("totally unrelated failure mode")

    monkeypatch.setattr(next_step.claude_launcher, "build_payload", build_payload)
    _set_argv(monkeypatch)

    with pytest.raises(ValueError) as excinfo:
        next_step.main()

    # The original message survives — proving we did not silently
    # rewrite it as 'unknown phase'.
    assert "unrelated failure mode" in str(excinfo.value)


def test_next_step_catches_unknown_phase_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``UnknownPhaseError`` is caught and JSON-formatted as exit 1."""
    import json

    import next_step  # type: ignore[import-not-found]
    from launchers.phases import UnknownPhaseError  # type: ignore[import-not-found]

    def build_payload(*_args: object, **_kwargs: object) -> dict:
        raise UnknownPhaseError("synthetic-bad", ["a", "b"])

    monkeypatch.setattr(next_step.claude_launcher, "build_payload", build_payload)
    _set_argv(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        next_step.main()
    assert excinfo.value.code == 1

    out = capsys.readouterr().out
    payload = json.loads(out)
    assert payload["error"] == "unknown phase"
    assert payload["value"] == "synthetic-bad"
    assert payload["known"] == ["a", "b"]


def test_next_step_catches_model_policy_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: object
) -> None:
    """``ModelPolicyError`` is JSON-formatted as exit 1, not a traceback."""
    import json

    import next_step  # type: ignore[import-not-found]
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    def _no_row(_lane: object, stem: str) -> str:
        raise claude_launcher.models.ModelPolicyError(stem)

    monkeypatch.setattr(claude_launcher.models, "resolve", _no_row)
    _set_argv(monkeypatch)
    # Keep the render prelude's side effects inside tmp_path.
    argv = list(sys.argv)
    argv[argv.index("--work-dir") + 1] = str(tmp_path)
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as excinfo:
        next_step.main()
    assert excinfo.value.code == 1

    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "no model policy row"
    assert payload["value"] == "sph-create-plan"
    assert "sph-create-plan" in payload["detail"]


def test_next_step_exits_zero_on_happy_path(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The launcher's payload is printed as is, with exit 0."""
    import json

    import next_step  # type: ignore[import-not-found]

    def build_payload(*_args: object, **_kwargs: object) -> dict:
        return {"launch_error": None, "message": "y"}

    monkeypatch.setattr(next_step.claude_launcher, "build_payload", build_payload)
    _set_argv(monkeypatch)

    with pytest.raises(SystemExit) as excinfo:
        next_step.main()
    assert excinfo.value.code == 0

    assert json.loads(capsys.readouterr().out) == {"launch_error": None, "message": "y"}


# --------------------------------------------------------------------------- #
# QS-498 C7 — the hand-off sweeps the repository of --work-dir
# --------------------------------------------------------------------------- #


def _repo(tmp_path) -> object:
    import subprocess

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    return repo


def _sweep_returns(monkeypatch: pytest.MonkeyPatch, lines: list[str], seen: list) -> None:
    import next_step  # type: ignore[import-not-found]

    def sweep(main_dir: object) -> dict:
        seen.append(main_dir)
        return {"lines": lines, "listing_error": None}

    monkeypatch.setattr(next_step.claude_launcher, "sweep", sweep)


def _main_with(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], work_dir: object, *extra: str
) -> dict:
    import json

    import next_step  # type: ignore[import-not-found]

    monkeypatch.setattr(
        next_step.claude_launcher, "build_payload", lambda *_a, **_k: {"launch_error": None, "message": "LAUNCH TEXT"}
    )
    argv = [
        "next_step.py",
        "--next-cmd",
        "create-plan",
        "--work-dir",
        str(work_dir),
        "--issue",
        "1",
        "--title",
        "T",
        *extra,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as excinfo:
        next_step.main()
    assert excinfo.value.code == 0
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("launch", [False, True])
def test_the_sweep_lines_follow_the_launch_text(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path, launch: bool
) -> None:
    """AC-8: with and without ``--launch``, the lines follow the launch text after a blank line."""
    seen: list = []
    _sweep_returns(
        monkeypatch, ["Removed a session whose worktree is gone: SMP_9 sph-plan x (aaaa1111).", "second"], seen
    )
    out = _main_with(monkeypatch, capsys, _repo(tmp_path), *(["--launch"] if launch else []))
    assert out["message"] == (
        "LAUNCH TEXT\n\nRemoved a session whose worktree is gone: SMP_9 sph-plan x (aaaa1111).\nsecond"
    )
    assert len(seen) == 1


def test_no_sweep_line_leaves_the_message_as_it_is(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    _sweep_returns(monkeypatch, [], [])
    assert _main_with(monkeypatch, capsys, _repo(tmp_path))["message"] == "LAUNCH TEXT"


def test_the_sweep_uses_the_repository_of_the_work_dir(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    """AC-8: the main checkout of ``--work-dir``, whatever the current directory; none outside a repository."""
    repo = _repo(tmp_path)
    (repo / "sub").mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    seen: list = []
    _sweep_returns(monkeypatch, [], seen)
    _main_with(monkeypatch, capsys, repo / "sub")
    _main_with(monkeypatch, capsys, elsewhere)
    assert [None if main is None else main.resolve() for main in seen] == [repo.resolve(), None]


def test_an_unknown_phase_runs_no_sweep(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path
) -> None:
    import next_step  # type: ignore[import-not-found]

    seen: list = []
    _sweep_returns(monkeypatch, ["x"], seen)
    argv = ["next_step.py", "--next-cmd", "bogus", "--work-dir", str(_repo(tmp_path)), "--issue", "1", "--title", "T"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as excinfo:
        next_step.main()
    assert excinfo.value.code == 1
    assert seen == []


def test_a_sweep_that_cannot_list_does_not_fail_the_hand_off(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path, fake_claude
) -> None:
    """AC-10: exit 0, the message unchanged; the listing is a ``warning:`` on stderr."""
    import json

    import next_step  # type: ignore[import-not-found]

    fake_claude.agents("{not json")
    monkeypatch.setattr(
        next_step.claude_launcher, "build_payload", lambda *_a, **_k: {"launch_error": None, "message": "LAUNCH TEXT"}
    )
    argv = [
        "next_step.py",
        "--next-cmd",
        "create-plan",
        "--work-dir",
        str(_repo(tmp_path)),
        "--issue",
        "1",
        "--title",
        "T",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as excinfo:
        next_step.main()
    assert excinfo.value.code == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"launch_error": None, "message": "LAUNCH TEXT"}
    assert "warning: the running sessions could not be read (its output is not JSON)" in captured.err

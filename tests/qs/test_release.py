"""Tests for ``scripts/qs/release.py``: the pull is followed by an agent render."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest


def _setup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, calls: list) -> object:
    import release
    import render_agents

    def fake_git(args, check=True):
        calls.append(("git", args[0]))
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(release, "run_git", fake_git)
    monkeypatch.setattr(release, "get_current_branch", lambda: "main")
    monkeypatch.setattr(release, "get_main_worktree", lambda: tmp_path)
    monkeypatch.setattr(sys, "argv", ["release.py", "--dry-run"])
    return render_agents


def test_dry_run_renders_the_agents_after_the_pull(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import release

    calls: list = []
    render_agents = _setup(monkeypatch, tmp_path, calls)
    monkeypatch.setattr(render_agents, "render_all", lambda wd: calls.append(("render", wd)) or [])

    release.main()

    assert calls.index(("git", "pull")) < calls.index(("render", tmp_path))
    assert json.loads(capsys.readouterr().out)["dry_run"] is True


def test_a_failed_render_warns_and_the_release_goes_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import release

    render_agents = _setup(monkeypatch, tmp_path, [])

    def boom(wd):
        raise render_agents.RenderError("broken template")

    monkeypatch.setattr(render_agents, "render_all", boom)

    release.main()

    captured = capsys.readouterr()
    assert "broken template" in captured.err
    assert json.loads(captured.out)["dry_run"] is True

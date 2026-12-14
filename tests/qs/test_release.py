"""Tests for ``scripts/qs/release.py``: the checks around the release."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.qs._sample import SAMPLE_PRODUCT

pytestmark = pytest.mark.usefixtures("sample_product")

_SHA = "a" * 40


class FakeRepo:
    """Answers the git and gh calls of ``release.py``; records them."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.answers: dict[tuple[str, ...], tuple[int, str]] = {
            ("rev-parse", "HEAD"): (0, _SHA),
            ("diff", "--cached", "--quiet"): (1, ""),
        }
        self.remote: dict[str, str] = {}
        self.runs = '[{"status": "completed", "conclusion": "success"}]'

    def git(self, args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
        key = tuple(args)
        self.calls.append(key)
        if args[:2] == ["push", "origin"]:
            ref = "refs/heads/main" if args[2] == "main" else f"refs/tags/{args[2]}"
            self.remote[ref] = _SHA
        if args[:2] == ["ls-remote", "origin"]:
            sha = self.remote.get(args[2])
            return subprocess.CompletedProcess(args, 0, f"{sha}\t{args[2]}\n" if sha else "", "")
        rc, out = self.answers.get(key, (0, ""))
        return subprocess.CompletedProcess(args, rc, out, "boom" if rc else "")

    def gh(self, args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
        self.calls.append(("gh", *args))
        return subprocess.CompletedProcess(args, 0, self.runs, "")


@pytest.fixture(autouse=True)
def _no_real_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    """A test that reaches the real repository depends on its tags, so on the day it runs."""
    import release

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"release.py called the real repository: {args}")

    monkeypatch.setattr(release, "run_git", refuse)
    monkeypatch.setattr(release, "run_gh", refuse)


def _next_tag(monkeypatch: pytest.MonkeyPatch, repo: FakeRepo) -> str:
    """The tag the fake repository's release will get, computed against that repository."""
    import release

    monkeypatch.setattr(release, "run_git", repo.git)
    return release.determine_next_tag()


def _run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, repo: FakeRepo, argv: list[str], render: Any = None) -> int:
    import release
    import render_agents

    manifest = tmp_path / release.MANIFEST
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text('{"version": "old"}')
    monkeypatch.setattr(release, "run_git", repo.git)
    monkeypatch.setattr(release, "run_gh", repo.gh)
    monkeypatch.setattr(release, "get_current_branch", lambda: "main")
    monkeypatch.setattr(release, "get_main_worktree", lambda: tmp_path)

    def record_render(wd: Any) -> list[Any]:
        repo.calls.append(("render",))
        return []

    monkeypatch.setattr(render_agents, "render_all", render or record_render)
    monkeypatch.setattr(sys, "argv", ["release.py", *argv])
    return release.main()


def _out(capsys: pytest.CaptureFixture[str]) -> Any:
    return json.loads(capsys.readouterr().out)


def test_dry_run_pulls_renders_and_names_tag_and_head(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = FakeRepo()
    assert _run(monkeypatch, tmp_path, repo, ["--dry-run"]) == 0
    assert repo.calls.index(("pull",)) < repo.calls.index(("render",))
    out = _out(capsys)
    assert out["dry_run"] is True
    assert out["head"] == _SHA
    assert out["tag"].startswith("v")
    assert not any(call[0] in ("push", "commit") or call == ("tag", out["tag"]) for call in repo.calls)


def test_a_failed_render_warns_and_the_release_goes_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import render_agents

    def boom(wd: Any) -> None:
        raise render_agents.RenderError("broken template")

    assert _run(monkeypatch, tmp_path, FakeRepo(), ["--dry-run"], render=boom) == 0
    captured = capsys.readouterr()
    assert "broken template" in captured.err
    assert json.loads(captured.out)["dry_run"] is True


@pytest.mark.parametrize(
    ("key", "error"),
    [
        (("status", "--porcelain"), "the working tree is not clean"),
        (("log", "--oneline", "origin/main..main"), "main has commits that origin does not have"),
    ],
)
def test_unsafe_tree_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    key: tuple[str, ...],
    error: str,
) -> None:
    repo = FakeRepo()
    repo.answers[key] = (0, "something")
    assert _run(monkeypatch, tmp_path, repo, ["--dry-run"]) == 1
    assert _out(capsys)["error"].startswith(error)


@pytest.mark.parametrize("argv", [[], ["--tag", "v1"], ["--dry-run", "--tag", "v1", "--head", _SHA]])
def test_the_real_run_needs_the_approved_dry_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    repo = FakeRepo()
    assert _run(monkeypatch, tmp_path, repo, argv) == 2
    assert repo.calls == []


def test_a_changed_head_releases_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:

    repo = FakeRepo()
    tag = _next_tag(monkeypatch, repo)
    assert _run(monkeypatch, tmp_path, repo, ["--tag", tag, "--head", "b" * 40]) == 1
    assert "nothing was released" in _out(capsys)["error"]
    assert not any(call[0] == "push" for call in repo.calls)


def test_release_publishes_and_checks_the_remote(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:

    repo = FakeRepo()
    tag = _next_tag(monkeypatch, repo)
    assert _run(monkeypatch, tmp_path, repo, ["--tag", tag, "--head", _SHA]) == 0
    out = _out(capsys)
    assert out["status"] == "released"
    assert out["checks"] == {"tag_on_origin": True, "main_on_origin": "same", "workflow": "passed"}
    assert repo.calls.index(("push", "origin", "main")) < repo.calls.index(("push", "origin", tag))
    assert tag.lstrip("v") in (tmp_path / SAMPLE_PRODUCT / "manifest.json").read_text()


def test_a_second_release_of_the_day_gets_the_next_index(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from datetime import datetime

    today = datetime.now().strftime("%Y.%m.%d")
    repo = FakeRepo()
    repo.answers[("tag", "--list", f"v{today}.*")] = (0, f"v{today}.0\nv{today}.1\n")
    tag = _next_tag(monkeypatch, repo)
    assert tag == f"v{today}.2"
    assert _run(monkeypatch, tmp_path, repo, ["--tag", tag, "--head", _SHA]) == 0
    assert _out(capsys)["status"] == "released"


def test_a_failed_push_reports_the_state(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:

    repo = FakeRepo()
    tag = _next_tag(monkeypatch, repo)
    repo.answers[("push", "origin", tag)] = (1, "")
    assert _run(monkeypatch, tmp_path, repo, ["--tag", tag, "--head", _SHA]) == 1
    out = _out(capsys)
    assert out["error"] == f"git push origin {tag} failed"
    assert set(out["state"]) == {"status", "unpushed", "local_tag", "remote_tag"}


@pytest.mark.default_prefix_values
def test_the_manifest_bumped_is_the_installations(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """QS-573 D3: unpatched, the release bumps this installation's manifest under the main checkout."""
    import release

    manifest = tmp_path / "custom_components" / "quiet_solar" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"domain": "x", "version": "old"}')
    monkeypatch.setattr(release, "get_main_worktree", lambda: tmp_path)
    assert release.bump_manifest("2026.12.14.0") == manifest
    assert json.loads(manifest.read_text()) == {"domain": "x", "version": "2026.12.14.0"}


@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        ("[]", "pending"),
        ('[{"status": "in_progress", "conclusion": ""}]', "pending"),
        ('[{"status": "completed", "conclusion": "cancelled"}]', "failed"),
        ("not json", "unavailable"),
    ],
)
def test_workflow_state(monkeypatch: pytest.MonkeyPatch, runs: str, expected: str) -> None:
    import release

    repo = FakeRepo()
    repo.runs = runs
    monkeypatch.setattr(release, "run_gh", repo.gh)
    assert release.workflow_state("v1") == expected


@pytest.mark.real_task_names
def test_bad_project_settings_warn_and_the_release_goes_on(
    monkeypatch: pytest.MonkeyPatch, git_main: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """QS-521 AC-8 (D7): the render fails with its warning, which names the file, and returns."""
    import release

    from tests.qs.conftest import write_settings

    path = write_settings(git_main, "not json")
    monkeypatch.setattr(release, "get_main_worktree", lambda: git_main)
    release.render_agents_after_pull()
    err = capsys.readouterr().err
    assert err.startswith("warning: agent render failed (")
    assert str(path) in err

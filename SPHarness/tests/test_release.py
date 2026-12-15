"""Tests for ``SPHarness/scripts/release.py``: the checks around the release.

The release runs on the sample: its base ``trunk`` (the setting
``base_branch``) and a sample release step (QS-579) that records its
directory and its version, and changes a file of the main checkout.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests._sample import SAMPLE_BASE
from SPHarness.tests.conftest import write_settings, write_step

_SHA = "a" * 40
_STEP = """#!/bin/sh
printf '%s|%s\\n' "$PWD" "$*" >> step.log
echo "the step says out"
echo "the step says err" >&2
exit {status}
"""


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
            ref = f"refs/heads/{SAMPLE_BASE}" if args[2] == SAMPLE_BASE else f"refs/tags/{args[2]}"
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


def _project(main: Path, settings: dict[str, Any] | None = None, status: int = 0) -> Path:
    """The sample's settings under ``main`` (base ``trunk``, the release step ``step.sh``, updated with
    ``settings``) and the step, which exits ``status``."""
    step = write_step(main, "step.sh", _STEP.format(status=status))
    write_settings(main, {"base_branch": SAMPLE_BASE, "release_step": "step.sh", **(settings or {})})
    return step


def _step_runs(main: Path) -> list[list[str]]:
    log = main / "step.log"
    return [line.split("|") for line in log.read_text().splitlines()] if log.exists() else []


def _run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    repo: FakeRepo,
    argv: list[str],
    render: Any = None,
    *,
    branch: str = SAMPLE_BASE,
) -> int:
    import release
    import render_agents

    if not (tmp_path / ".sph" / "settings.json").exists():
        _project(tmp_path)
    monkeypatch.setattr(release, "run_git", repo.git)
    monkeypatch.setattr(release, "run_gh", repo.gh)
    monkeypatch.setattr(release, "get_current_branch", lambda: branch)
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
        (
            ("log", "--oneline", f"origin/{SAMPLE_BASE}..{SAMPLE_BASE}"),
            f"{SAMPLE_BASE} has commits that origin does not",
        ),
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
    assert out["checks"] == {"tag_on_origin": True, "base_on_origin": "same", "workflow": "passed"}
    assert repo.calls.index(("push", "origin", SAMPLE_BASE)) < repo.calls.index(("push", "origin", tag))
    assert _step_runs(tmp_path) == [[str(tmp_path), tag.lstrip("v")]]
    commit = ("commit", "-m", f"bump version to {tag.lstrip('v')}")
    assert repo.calls.index(("add", "--all")) < repo.calls.index(commit) < repo.calls.index(("tag", tag))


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
def test_bad_project_settings_make_the_render_warn(
    monkeypatch: pytest.MonkeyPatch, git_main: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """QS-521 AC-8 (D7): the render after the pull fails with its warning, which names the file, and returns
    (QS-579 D10: the release itself stops on settings it cannot read, before the pull)."""
    import release

    from SPHarness.tests.conftest import write_settings

    path = write_settings(git_main, "not json")
    monkeypatch.setattr(release, "get_main_worktree", lambda: git_main)
    release.render_agents_after_pull()
    err = capsys.readouterr().err
    assert err.startswith("warning: agent render failed (")
    assert str(path) in err


# --------------------------------------------------------------------------- #
# QS-579 — the project's base and release step
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("argv", [["--dry-run"], ["--tag", "v1", "--head", _SHA]])
def test_the_release_is_refused_off_the_base(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    """AC-6: the branch checked is the setting ``base_branch``; ``main`` is refused when the base is ``trunk``."""
    repo = FakeRepo()
    assert _run(monkeypatch, tmp_path, repo, argv, branch="main") == 1
    assert _out(capsys)["error"] == f"Must be on {SAMPLE_BASE} branch, currently on main"
    assert ("pull",) not in repo.calls


def test_the_step_changing_nothing_commits_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """AC-7: nothing staged, no commit and no push of the base; the tag is still made and pushed."""
    repo = FakeRepo()
    repo.answers[("diff", "--cached", "--quiet")] = (0, "")
    tag = _next_tag(monkeypatch, repo)
    assert _run(monkeypatch, tmp_path, repo, ["--tag", tag, "--head", _SHA]) == 0
    assert _out(capsys)["status"] == "released"
    assert ("add", "--all") in repo.calls
    assert not any(call[0] == "commit" for call in repo.calls)
    assert ("push", "origin", SAMPLE_BASE) not in repo.calls
    assert ("push", "origin", tag) in repo.calls


def test_the_dry_run_does_not_run_the_step(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _run(monkeypatch, tmp_path, FakeRepo(), ["--dry-run"]) == 0
    assert _step_runs(tmp_path) == []


@pytest.mark.parametrize("argv", [["--dry-run"], ["--tag", "v1", "--head", _SHA]])
def test_no_release_step_is_refused_before_the_pull(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    """AC-7, D2: exit 1, the detail naming the key and the file; nothing pulled."""
    write_settings(tmp_path, {"base_branch": SAMPLE_BASE})
    repo = FakeRepo()
    assert _run(monkeypatch, tmp_path, repo, argv) == 1
    out = _out(capsys)
    assert out["error"] == "no release step"
    assert "release_step" in out["detail"]
    assert ".sph/settings.json" in out["detail"]
    assert repo.calls == []


def test_a_failed_step_commits_and_tags_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """AC-7: the step's error, its exit code and output in the detail, the state; no add, no commit, no tag."""
    _project(tmp_path, status=4)
    repo = FakeRepo()
    tag = _next_tag(monkeypatch, repo)
    assert _run(monkeypatch, tmp_path, repo, ["--tag", tag, "--head", _SHA]) == 1
    out = _out(capsys)
    assert out["error"] == "the release step failed"
    assert "exit 4" in out["detail"]
    assert "the step says out" in out["detail"]
    assert "the step says err" in out["detail"]
    assert out["tag"] == tag
    assert set(out["state"]) == {"status", "unpushed", "local_tag", "remote_tag"}
    assert ("log", "--oneline", f"origin/{SAMPLE_BASE}..{SAMPLE_BASE}") in repo.calls
    assert not any(call[0] in ("add", "commit", "push") or call == ("tag", tag) for call in repo.calls)


def test_a_step_that_cannot_start_is_a_failed_step(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    step = _project(tmp_path)
    repo = FakeRepo()
    tag = _next_tag(monkeypatch, repo)
    step.write_text("#!/nonexistent/interpreter\n")
    assert _run(monkeypatch, tmp_path, repo, ["--tag", tag, "--head", _SHA]) == 1
    assert _out(capsys)["error"] == "the release step failed"
    assert not any(call[0] == "commit" or call == ("tag", tag) for call in repo.calls)


def test_the_output_is_one_json_object_whatever_the_step_prints(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    repo = FakeRepo()
    tag = _next_tag(monkeypatch, repo)
    assert _run(monkeypatch, tmp_path, repo, ["--tag", tag, "--head", _SHA]) == 0
    assert json.loads(capfd.readouterr().out)["status"] == "released"


@pytest.mark.real_task_base
@pytest.mark.real_task_names
@pytest.mark.parametrize("argv", [["--dry-run"], ["--tag", "v1", "--head", _SHA]])
@pytest.mark.parametrize(
    ("content", "name", "what"),
    [
        ("not json", "settings.json", "not valid JSON"),
        ({"base_branch": "a..b", "release_step": "step.sh"}, "settings.json", "base_branch"),
        # Review F-005: the check every other reader of the base applies (task_base.setting).
        (
            {"project_prefix": "SMP", "base_branch": "SMP_12", "release_step": "step.sh"},
            "settings.json",
            "shaped like a task branch",
        ),
        ({"project_prefix": "1x", "release_step": "step.sh"}, "settings.json", "project_prefix"),
        ({"base_branch": SAMPLE_BASE, "release_step": "../step.sh"}, "settings.json", "release_step"),
        ({"release_step": "step.sh"}, "settings.local.json", "release_step"),
    ],
)
def test_bad_settings_stop_the_release_with_exit_2(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    content: Any,
    name: str,
    what: str,
) -> None:
    """AC-7, D10: ``bad project settings`` naming the file, before the pull; the stop every script prints, its
    line on stderr too (review F-006)."""
    _project(tmp_path)
    path = write_settings(tmp_path, content, name)
    repo = FakeRepo()
    assert _run(monkeypatch, tmp_path, repo, argv) == 2
    captured = capsys.readouterr()
    out = json.loads(captured.out)
    assert out["error"] == "bad project settings"
    assert out["detail"].startswith(str(path))
    assert what in out["detail"]
    assert captured.err.startswith(f"error: bad project settings: {path}")
    assert repo.calls == []

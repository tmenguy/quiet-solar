"""Tests for ``SPHarness/scripts/release.py``: the checks around the release.

The release runs on the sample: its base ``trunk`` (the setting
``base_branch``) and a sample release step, the brick ``release.sh``, that records its
directory and its version, and changes a file of the main checkout.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests._sample import SAMPLE_BASE, HarnessOrigin, Sample, make_submodule
from SPHarness.tests.conftest import harness_missing, write_brick, write_harness_python, write_settings

_SHA = "a" * 40
_STEP = """printf '%s|%s\\n' "$PWD" "$*" >> step.log
echo "the step says out"
echo "the step says err" >&2
exit {status}"""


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
    """The sample's settings under ``main`` (base ``trunk``, updated with ``settings``) and its release step, which
    exits ``status``."""
    write_settings(main, {"base_branch": SAMPLE_BASE, **(settings or {})})
    return write_brick(main, "release.sh", _STEP.format(status=status))


def _step_runs(main: Path) -> list[list[str]]:
    log = main / "step.log"
    return [line.split("|") for line in log.read_text().splitlines()] if log.exists() else []


def _run(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    repo: FakeRepo,
    argv: list[str],
    *,
    render: tuple[int, str] = (0, ""),
    branch: str = SAMPLE_BASE,
) -> int:
    """``release.main`` on the fakes; ``render`` is the exit code and the stderr of the render's subprocess."""
    import release

    if not (tmp_path / ".sph" / "settings.json").exists():
        _project(tmp_path)
    monkeypatch.setattr(release, "run_git", repo.git)
    monkeypatch.setattr(release, "run_gh", repo.gh)
    monkeypatch.setattr(release, "get_current_branch", lambda: branch)
    monkeypatch.setattr(release, "get_main_worktree", lambda: tmp_path)

    def run_render(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert cmd[1:] == [str(tmp_path / "SPHarness/scripts/render_agents.py"), "--work-dir", str(tmp_path)]
        repo.calls.append(("render",))
        return subprocess.CompletedProcess(cmd, render[0], "", render[1])

    write_harness_python(tmp_path)
    monkeypatch.setattr(release, "run", run_render)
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
    render = (1, "a line\nerror: broken template\n")
    assert _run(monkeypatch, tmp_path, FakeRepo(), ["--dry-run"], render=render) == 0
    captured = capsys.readouterr()
    assert captured.err == (
        "warning: agent render failed (error: broken template); run python SPHarness/scripts/render_agents.py\n"
    )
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


def test_the_render_runs_the_pulled_scripts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The pull may change any script; the render reads them all from the tree, none from the modules
    the release loaded before the pull."""
    import release
    import targets  # type: ignore[import-not-found]

    assert not hasattr(targets, "PULLED")
    scripts = tmp_path / "SPHarness" / "scripts"
    scripts.mkdir(parents=True)
    (scripts / "targets.py").write_text("PULLED = 'new'\n", encoding="utf-8")
    (scripts / "render_agents.py").write_text(
        "import pathlib, sys, targets\npathlib.Path(sys.argv[2], 'rendered').write_text(targets.PULLED)\n",
        encoding="utf-8",
    )
    write_harness_python(tmp_path)
    monkeypatch.setattr(release, "get_main_worktree", lambda: tmp_path)
    release.render_agents_after_pull()
    assert capsys.readouterr() == ("", "")
    assert (tmp_path / "rendered").read_text(encoding="utf-8") == "new"


def test_without_the_harness_environment_the_render_warns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import release

    monkeypatch.setattr(release, "get_main_worktree", lambda: tmp_path)
    release.render_agents_after_pull()
    assert capsys.readouterr().err == (
        f"warning: agent render failed ({harness_missing(tmp_path)}); run python SPHarness/scripts/render_agents.py\n"
    )


# --------------------------------------------------------------------------- #
# The harness as a submodule
# --------------------------------------------------------------------------- #

UPDATE = "git submodule update --init SPHarness"


@pytest.fixture
def harness(sample: Sample, monkeypatch: pytest.MonkeyPatch) -> HarnessOrigin:
    """The sample with its harness as a submodule, whose render records its version; its main checkout is the current
    directory, and git is real."""
    import release

    import utils  # type: ignore[import-not-found]

    script = sample.main / "SPHarness" / "scripts" / "render_agents.py"
    script.parent.mkdir(parents=True)
    script.write_text(_render("1"), encoding="utf-8")
    sample.git("add", "-A")
    sample.git("commit", "-q", "-m", "the harness")
    harness = make_submodule(sample.root, sample.main)
    (sample.main / ".git" / "info" / "exclude").write_text("rendered\n.sph/venv\n", encoding="utf-8")
    write_harness_python(sample.main)
    monkeypatch.setattr(release, "run_git", utils.run_git)
    monkeypatch.chdir(sample.main)
    return harness


def _render(version: str) -> str:
    return f"import pathlib, sys\npathlib.Path(sys.argv[2], 'rendered').write_text({version!r})\n"


def _pulled(harness: HarnessOrigin) -> str:
    """Origin's base records a new version of the harness, which the pull will bring."""
    commit = harness.version({"scripts/render_agents.py": _render("2")})
    harness.recorded_elsewhere(commit)
    return commit


def test_the_pulled_version_of_the_submodule_renders_the_agents(
    sample: Sample, harness: HarnessOrigin, capsys: pytest.CaptureFixture[str]
) -> None:
    import release

    commit = _pulled(harness)
    release.prepare(SAMPLE_BASE)
    assert harness.git("rev-parse", "HEAD", cwd=sample.main / "SPHarness") == commit
    assert (sample.main / "rendered").read_text(encoding="utf-8") == "2"
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("work", ["edited", "commit", "another version"])
def test_the_work_in_the_submodule_is_left_and_refuses_the_release(
    sample: Sample, harness: HarnessOrigin, capsys: pytest.CaptureFixture[str], work: str
) -> None:
    """The warning says to save it first; another published version is moved, and the release goes on."""
    import release

    inside = sample.main / "SPHarness"
    if work == "another version":
        other = harness.version({"other.py": "other\n"}, branch="side")
        harness.git("fetch", "-q", "origin", "side", cwd=inside)
        harness.git("checkout", "-q", other, cwd=inside)
    else:
        (inside / "scripts" / "render_agents.py").write_text(_render("mine"), encoding="utf-8")
    if work == "commit":
        harness.git("commit", "-q", "-a", "-m", "mine", cwd=inside)
    commit = _pulled(harness)
    if work == "another version":
        release.prepare(SAMPLE_BASE)
        assert harness.git("rev-parse", "HEAD", cwd=inside) == commit
        return
    with pytest.raises(release.ReleaseError, match="the working tree is not clean"):
        release.prepare(SAMPLE_BASE)
    [warning] = capsys.readouterr().err.splitlines()
    assert warning.startswith("warning: ") and " first, then run: " in warning and warning.endswith(UPDATE)
    assert (inside / "scripts" / "render_agents.py").read_text(encoding="utf-8") == _render("mine")


def test_a_submodule_that_cannot_be_updated_is_said_after_the_pull(
    sample: Sample, harness: HarnessOrigin, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its origin does not answer: the project is pulled all the same, and the warning names the command."""
    import release

    _pulled(harness)
    harness.gone()
    with pytest.raises(release.ReleaseError, match="the working tree is not clean"):
        release.prepare(SAMPLE_BASE)
    [warning] = capsys.readouterr().err.splitlines()
    assert warning.startswith("warning: ") and warning.endswith(f"run: {UPDATE}")
    assert sample.git("rev-parse", "HEAD").stdout == sample.git("rev-parse", "HEAD", cwd=sample.origin).stdout


def test_a_submodule_that_is_not_filled_lets_the_release_go_on(
    sample: Sample, harness: HarnessOrigin, capsys: pytest.CaptureFixture[str]
) -> None:
    """Git calls the tree clean: the two warnings say that the harness is not there and that nothing was rendered."""
    import release

    sample.git("submodule", "--quiet", "deinit", "-f", "SPHarness")
    (sample.main / "SPHarness" / "mine.log").write_text("mine\n", encoding="utf-8")
    release.prepare(SAMPLE_BASE)
    left, render = capsys.readouterr().err.splitlines()
    assert left.startswith("warning: ") and "it holds mine.log" in left
    assert render.startswith("warning: agent render failed (")


# --------------------------------------------------------------------------- #
# The project's base and release step, the brick release.sh
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("argv", [["--dry-run"], ["--tag", "v1", "--head", _SHA]])
def test_the_release_is_refused_off_the_base(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    """The branch checked is the setting ``base_branch``; ``main`` is refused when the base is ``trunk``."""
    repo = FakeRepo()
    assert _run(monkeypatch, tmp_path, repo, argv, branch="main") == 1
    assert _out(capsys)["error"] == f"Must be on {SAMPLE_BASE} branch, currently on main"
    assert ("pull",) not in repo.calls


def test_the_step_changing_nothing_commits_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nothing staged, no commit and no push of the base; the tag is still made and pushed."""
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
    """Exit 1, the detail naming the brick; nothing pulled."""
    write_settings(tmp_path, {"base_branch": SAMPLE_BASE})
    repo = FakeRepo()
    assert _run(monkeypatch, tmp_path, repo, argv) == 1
    out = _out(capsys)
    assert out["error"] == "no release step"
    assert str(tmp_path / "scripts/project/release.sh") in out["detail"]
    assert repo.calls == []


def test_a_failed_step_commits_and_tags_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The step's error, its exit code and output in the detail, the state; no add, no commit, no tag."""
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
    _project(tmp_path)
    repo = FakeRepo()
    tag = _next_tag(monkeypatch, repo)
    monkeypatch.setenv("PATH", str(tmp_path))  # no bash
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
        ({"project_prefix": "SMP", "base_branch": "a..b"}, "settings.json", "base_branch"),
        # The check every other reader of the base applies (task_base.setting).
        (
            {"project_prefix": "SMP", "base_branch": "SMP_12"},
            "settings.json",
            "shaped like a task branch",
        ),
        ({"project_prefix": "1x"}, "settings.json", "project_prefix"),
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
    """``bad project settings`` naming the file, before the pull; the stop every script prints, its
    line on stderr too."""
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

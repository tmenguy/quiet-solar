"""The two pipelines in one repository: neither touches what the other holds (QS-597 AC-4, D12).

The one module that reads both trees; it goes with the old pipeline. Each test
runs the real scripts of both, as subprocesses, in a repository both know: the
new one's are ``SPHarness/scripts/``, the old one's ``scripts/qs/``. What keeps
them apart is what each reads: its own sessions directory under the git
directory, its own phase words in the session names (the sweep knows a
leftover session by its name), its own prefix in ``.claude/agents/``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest

from SPHarness.tests._gitrepo import BASH, Repo, make_repo
from SPHarness.tests._paths import PROJECT_ROOT
from SPHarness.tests._sample import SAMPLE_NAMES, SAMPLE_SETTINGS, Sample
from SPHarness.tests.conftest import FakeClaude

pytestmark = pytest.mark.project_check

ISSUE = 7
BRANCH = SAMPLE_NAMES.branch(ISSUE)
WORKTREE_STEP = PROJECT_ROOT / "scripts" / "worktree-step.sh"


@dataclass(frozen=True)
class Pipeline:
    """One of the two: where its scripts are, its names, and the words of its sessions."""

    scripts: Path
    home: str
    sessions: str
    agent: str
    plan: str
    implem: str

    @property
    def venv(self) -> Path:
        return Path(self.home) / "venv"


NEW = Pipeline(PROJECT_ROOT / "SPHarness" / "scripts", ".sph", "sph-sessions", "sph-", "sph-plan", "sph-implem")
OLD = Pipeline(PROJECT_ROOT / "scripts" / "qs", ".qs", "qs-sessions", "qs-", "plan", "implem")
# (the one that acts, the one whose things must stay)
BOTH_WAYS = pytest.mark.parametrize(("actor", "other"), [(NEW, OLD), (OLD, NEW)], ids=["new-acts", "old-acts"])


class Repository:
    """The sample with both pipelines' settings, whose sessions directories are the real ones, under ``.git``."""

    def __init__(self, sample: Sample) -> None:
        self.sample = sample
        for pipeline in (NEW, OLD):
            settings = sample.main / pipeline.home / "settings.json"
            settings.parent.mkdir(exist_ok=True)
            settings.write_text(json.dumps(SAMPLE_SETTINGS), encoding="utf-8")
        (sample.main / ".gitignore").write_text(
            ".claude/\n.qs/venv\n.sph/venv\n.lane_check_cache\nvenv\nconfig/\n.mypy_cache/\n.testmondata*\n",
            encoding="utf-8",
        )
        sample.git("add", "-A")
        sample.git("commit", "-q", "-m", "both pipelines")
        sample.git("push", "-q")
        # The fixture `_no_real_sessions` changed PATH (the fake claude) after the sample took its environment.
        env = {**sample.env, "PATH": os.environ["PATH"]}
        self.env = {key: value for key, value in env.items() if not key.endswith("_SESSIONS_DIR")}

    def worktree(self) -> Path:
        work = self.sample.worktrees / BRANCH
        self.sample.git("worktree", "add", "-q", "-b", BRANCH, str(work))
        self.sample.git("push", "-q", "-u", "origin", BRANCH, cwd=work)
        return work

    def run(
        self, pipeline: Pipeline, script: str, *args: str, cwd: Path | None = None, stdin: str = "", **env: str
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(pipeline.scripts / script), *args],
            cwd=cwd or self.sample.main,
            env={**self.env, **env},
            input=stdin,
            capture_output=True,
            text=True,
            check=False,
        )

    def directory(self, pipeline: Pipeline) -> Path:
        return self.sample.main / ".git" / pipeline.sessions

    def record(self, pipeline: Pipeline, session: str) -> Path:
        """A record of ``pipeline`` for the task, whose plan session is ``session``; its path."""
        path = self.directory(pipeline) / SAMPLE_NAMES.sessions_record(ISSUE)
        path.parent.mkdir(exist_ok=True)
        title = SAMPLE_NAMES.session_name(ISSUE, pipeline.plan, "a b")
        entry = {"phase": "create-plan", "id": session, "session_id": f"{session}-full", "title": title}
        path.write_text(json.dumps({"short_name": "a b", "sessions": [entry]}), encoding="utf-8")
        return path


@pytest.fixture
def both(sample: Sample) -> Repository:
    return Repository(sample)


@BOTH_WAYS
def test_the_guard_acts_only_for_its_own_sessions(both: Repository, actor: Pipeline, other: Pipeline) -> None:
    """Both guards run at each event of a session: the one that did not record it writes nothing."""
    work = both.worktree()
    record = both.record(other, "aaaa1111")
    before = record.read_bytes()
    event = {"hook_event_name": "SessionStart", "session_id": "aaaa1111-full", "source": "startup", "cwd": str(work)}
    env = {"CLAUDE_CODE_SESSION_ID": "aaaa1111-full", "CLAUDE_PROJECT_DIR": str(work), "CLAUDE_PID": "4242"}
    results = [
        both.run(pipeline, "session_guard.py", cwd=work, stdin=json.dumps(event), **env) for pipeline in (actor, other)
    ]
    assert [(result.returncode, result.stderr) for result in results] == [(0, ""), (0, "")]
    assert results[0].stdout == ""
    assert not both.directory(actor).exists()
    assert (both.directory(other) / "guard" / "aaaa1111.pid").is_file()  # the one that recorded it does act
    assert record.read_bytes() == before


@BOTH_WAYS
def test_the_sweep_leaves_the_others_leftover_session(
    both: Repository, fake_claude: FakeClaude, actor: Pipeline, other: Pipeline
) -> None:
    """A session of each pipeline in a worktree that is gone: each sweep removes and unrecords its own alone."""
    gone = str(both.sample.worktrees / BRANCH)
    fake_claude.agents(
        [
            {"id": sid, "kind": "background", "cwd": gone, "name": SAMPLE_NAMES.session_name(ISSUE, word, "a b")}
            for sid, word in (("aaaa1111", actor.plan), ("bbbb2222", other.implem), ("cccc3333", other.plan))
        ]
    )
    own = both.record(actor, "aaaa1111")
    record = both.record(other, "cccc3333")
    before = record.read_bytes()
    both.env.update({key: value for key, value in os.environ.items() if "_FAKE_CLAUDE_" in key})
    result = both.run(actor, "sweep_sessions.py")
    assert result.returncode == 0, result.stderr
    assert [call for call in fake_claude.calls() if call[0] == "rm"] == [["rm", "aaaa1111"]]
    assert json.loads(own.read_text(encoding="utf-8"))["sessions"] == []
    assert record.read_bytes() == before


@BOTH_WAYS
def test_the_finish_leaves_the_others_records(
    both: Repository, fake_claude: FakeClaude, tmp_path: Path, actor: Pipeline, other: Pipeline
) -> None:
    """A task with no PR, finished by ``actor``: the other's record of the same issue stays, its session too."""
    work = both.worktree()
    both.record(actor, "aaaa1111")
    record = both.record(other, "cccc3333")
    before = record.read_bytes()
    gh = tmp_path / "gh-bin" / "gh"
    gh.parent.mkdir()
    gh.write_text("#!/bin/sh\necho '[]'\n", encoding="utf-8")
    gh.chmod(0o755)
    both.env.update({key: value for key, value in os.environ.items() if "_FAKE_CLAUDE_" in key})
    both.env["PATH"] = f"{gh.parent}{os.pathsep}{both.env['PATH']}"
    # The sweep that ends the finish sees it, its worktree just removed.
    name = SAMPLE_NAMES.session_name(ISSUE, other.plan, "a b")
    fake_claude.agents([{"id": "cccc3333", "kind": "background", "cwd": str(work), "name": name}])
    done = json.loads(both.run(actor, "finish_task.py", "--work-dir", str(work)).stdout)
    assert done["status"] == "done", done
    assert not work.exists()
    assert [call for call in fake_claude.calls() if call[0] == "rm"] == [["rm", "aaaa1111"]]
    assert not (both.directory(actor) / SAMPLE_NAMES.sessions_record(ISSUE)).exists()
    assert record.read_bytes() == before


@BOTH_WAYS
def test_the_render_keeps_the_others_agents(both: Repository, actor: Pipeline, other: Pipeline) -> None:
    """Each renderer prunes the agents of its own prefix that have no template, and no other."""
    agents = both.sample.main / ".claude" / "agents"
    agents.mkdir(parents=True)
    (agents / f"{other.agent}no-template.md").write_text("the other's\n", encoding="utf-8")
    (agents / f"{actor.agent}no-template.md").write_text("its own\n", encoding="utf-8")
    assert both.run(actor, "render_agents.py", "--work-dir", str(both.sample.main)).returncode == 0
    names = {path.name for path in agents.iterdir()}
    assert f"{other.agent}no-template.md" in names
    assert f"{actor.agent}no-template.md" not in names
    assert f"{actor.agent}create-plan.md" in names
    assert both.run(other, "render_agents.py", "--work-dir", str(both.sample.main)).returncode == 0
    assert {f"{actor.agent}create-plan.md", f"{other.agent}create-plan.md"} <= {path.name for path in agents.iterdir()}


@pytest.mark.parametrize("present", [(NEW, OLD), (NEW,)], ids=["both", "its-own"])
def test_a_worktree_of_the_new_setup_has_both_environments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, present: tuple[Pipeline, ...]
) -> None:
    """AC-9: the setup script links its own environment, this installation's step the other one's."""
    repo: Repo = make_repo(tmp_path, monkeypatch)
    for pipeline in present:
        (repo.clone / pipeline.venv / "bin").mkdir(parents=True)
    result = repo.setup(BRANCH, step=WORKTREE_STEP)
    assert result.returncode == 0, result.stdout + result.stderr
    work = repo.worktrees / BRANCH
    for pipeline in (NEW, OLD):
        link = work / pipeline.venv
        assert link.is_symlink() is (pipeline in present)
        if pipeline in present:
            assert link.resolve() == (repo.clone / pipeline.venv).resolve()


def test_the_hooks_of_both_run_in_a_worktree_with_both_environments(tmp_path: Path) -> None:
    """AC-9: with both environments, no hook of ``.claude/settings.json`` prints anything."""
    for pipeline in (NEW, OLD):
        python = tmp_path / pipeline.venv / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        python.chmod(0o755)
    settings = json.loads((PROJECT_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    commands = [hook["command"] for groups in settings["hooks"].values() for group in groups for hook in group["hooks"]]
    assert len(commands) == 6
    env = {"PATH": os.environ["PATH"], "CLAUDE_PROJECT_DIR": str(tmp_path)}
    for command in commands:
        result = subprocess.run([BASH, "-c", command], env=env, capture_output=True, text=True, check=False)
        assert (result.returncode, result.stdout, result.stderr) == (0, "", "")

"""Behaviour of ``SPHarness/scripts/finish_task.py``.

A real git setup under ``tmp_path``, built from the sample project (a bare
origin, a main checkout on its base, a task worktree on the sample's branch of
issue 42) and a fake GitHub: ``utils.run`` is replaced by a
runner that answers ``gh`` itself (a merge is a real merge in the throwaway
origin) and passes ``git`` and the main checkout's stub scripts on. The
runner refuses any command that would work outside ``tmp_path``.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests._fake_github import FakeGitHub
from SPHarness.tests._sample import (
    SAMPLE_BASE,
    SAMPLE_NAMES,
    SAMPLE_PRODUCT,
    SAMPLE_SETTINGS,
    SAMPLE_TESTS,
    make_sample,
)
from SPHarness.tests.conftest import FakeClaude, harness_missing, write_harness_python, write_notice, write_settings

ISSUE = 42
BRANCH = SAMPLE_NAMES.branch(ISSUE)
PR = 7
PR_URL = "https://github.com/tmenguy/quiet-solar/pull/7"
KEYS = {"status", "message", "done", "run", "question", "answers", "failed", "pr", "pr_url", "close_session"}

# What the main checkout's own scripts are replaced by: they record their call. The verify stub stands for the
# project's after-merge step (QS-580): two lines and a blank one, nothing (`.gate-silent`), or a failure
# (`.gate-fails`).
AFTER_MERGE_LINE = "Testmon baseline of main: copied from the worktree (main's tree is the worktree's)."
FAILED_LINE = "Warning: the testmon baseline of main was not refreshed: the seed did not start (no such interpreter)."
GATE_STUB = f"""\
import json, pathlib, sys
root = pathlib.Path(__file__).resolve().parents[2]
with open(root / ".gate-calls", "a") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\\n")
if (root / ".gate-fails").exists():
    print({FAILED_LINE!r})
    sys.exit(1)
if not (root / ".gate-silent").exists():
    print("a first line")
    print({AFTER_MERGE_LINE!r})
    print()
"""
RENDER_STUB = """\
import json, pathlib, sys
root = pathlib.Path(__file__).resolve().parents[2]
(root / ".rendered").write_text(json.dumps(sys.argv[1:]))
"""

Response = tuple[int, str, str]


def ok(obj: Any) -> Response:
    return (0, json.dumps(obj), "")


def check(name: str, bucket: str) -> dict[str, str]:
    return {"name": name, "state": bucket.upper(), "bucket": bucket, "link": f"https://ci/{name}"}


GREEN = [check("Tests", "pass"), check("Lint", "pass")]
PENDING = [check("Tests", "pending"), check("Lint", "pass")]
RED = [check("Tests", "fail"), check("Lint", "pass")]


# --------------------------------------------------------------------------- #
# The throwaway repository
# --------------------------------------------------------------------------- #


@dataclass
class World:
    root: Path
    origin: Path
    main: Path
    work: Path
    branch: str = BRANCH
    base: str = SAMPLE_BASE

    def git(self, *args: str, cwd: Path | None = None) -> str:
        result = subprocess.run(["git", *args], cwd=str(cwd or self.main), capture_output=True, text=True, check=True)
        return result.stdout.strip()

    def origin_heads(self) -> set[str]:
        out = self.git("for-each-ref", "--format=%(refname:short)", "refs/heads", cwd=self.origin)
        return set(out.split())

    def branch_head(self) -> str:
        return self.git("rev-parse", f"refs/heads/{self.branch}", cwd=self.origin)

    def commit(self, name: str, cwd: Path | None = None) -> str:
        where = cwd or self.work
        (where / name).parent.mkdir(parents=True, exist_ok=True)
        (where / name).write_text(f"{name}\n")
        self.git("add", name, cwd=where)
        self.git("commit", "-q", "-m", name, cwd=where)
        return self.git("rev-parse", "HEAD", cwd=where)

    def push_from_elsewhere(self, branch: str, name: str) -> str:
        """Someone else commits ``name`` on ``branch`` and pushes it."""
        other = self.root / "other"
        if not other.exists():
            subprocess.run(["git", "clone", "-q", str(self.origin), str(other)], check=True, capture_output=True)
        self.git("fetch", "-q", "origin", cwd=other)
        self.git("checkout", "-q", "-B", branch, f"origin/{branch}", cwd=other)
        sha = self.commit(name, cwd=other)
        self.git("push", "-q", "origin", branch, cwd=other)
        return sha

    def gate_calls(self) -> list[list[str]]:
        calls = self.main / ".gate-calls"
        return [json.loads(line) for line in calls.read_text().splitlines()] if calls.exists() else []


def make_world(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    branch: str = BRANCH,
    settings: dict[str, Any] | None = None,
    base: str = SAMPLE_BASE,
    settings_text: str | None = None,
) -> World:
    """The sample project, its task worktree on ``branch`` cut from ``origin/<base>``.

    The main checkout and the origin are on the sample's base; another
    ``base`` is pushed from it. ``settings`` updates the sample's tracked
    ``.sph/settings.json``; ``settings_text``, when given, is that file's raw
    text. Either is in the sample's one commit, as a file, so the main
    checkout stays clean and on the sample's base.
    """
    root = tmp_path.resolve()
    files = {
        ".gitignore": ".testmondata*\n*.log\n.gate-*\n.rendered\n.sph/venv\n",
        "SPHarness/scripts/verify.py": GATE_STUB,
        "SPHarness/scripts/render_agents.py": RENDER_STUB,
    }
    if settings is not None or settings_text is not None:
        files[".sph/settings.json"] = (
            settings_text if settings_text is not None else json.dumps({**SAMPLE_SETTINGS, **(settings or {})})
        )
    sample = make_sample(root, monkeypatch, files=files)
    world = World(
        root=root,
        origin=sample.origin,
        main=sample.main,
        work=sample.worktrees / branch,
        branch=branch,
        base=base,
    )
    if base != SAMPLE_BASE:
        world.git("push", "-q", "origin", f"{SAMPLE_BASE}:{base}")
        world.git("fetch", "-q", "origin")
    write_harness_python(world.main)  # QS-589: the main checkout's harness environment
    world.git("worktree", "add", "-q", "-b", branch, str(world.work), f"origin/{base}")
    world.commit("feature.txt")
    world.git("push", "-q", "-u", "origin", branch, cwd=world.work)
    (world.work / ".testmondata").write_text("the worktree's baseline")
    return world


# --------------------------------------------------------------------------- #
# The fake GitHub
# --------------------------------------------------------------------------- #


@dataclass
class Clock:
    t: float = 0.0
    sleeps: list[float] = field(default_factory=list)

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


class FakeGh:
    """One pull request of the task branch, and the runner that stands in for ``utils.run``."""

    def __init__(self, world: World, real_run: Callable[..., subprocess.CompletedProcess[str]]) -> None:
        self.world = world
        self.real_run = real_run
        self.exists = True
        self.state = "OPEN"
        self.draft = False
        self.mergeable = "MERGEABLE"
        self.checks: list[Response] = [ok(GREEN)]  # a queue: the last answer repeats
        self.merge_answers: list[str] = ["merge"]  # a queue: merge, refuse, merged-meanwhile, new-commit
        self.files = ["SPHarness/scripts/tool.py"]
        self.page = 100  # how many files one page of GitHub's list holds
        self.refuse: set[str] = set()  # gh reads answered with a failure: list, view
        self.fail_git: tuple[str, ...] | None = None  # a git command (its words after -C <dir>) that fails
        self.issues = FakeGitHub()
        # QS-540: the PR's base, the task's issue, the repository's labels and default branch.
        self.base = world.base
        self.issue_state = "OPEN"
        self.issue_labels: list[str] = ["kind:feature", "target:factory"]
        self.repo_labels: set[str] = set()
        self.default_branch = SAMPLE_BASE
        self.retarget: str | None = None  # the base the PR is moved to on GitHub while the finish waits
        self.merged_head: str | None = None
        self.gh: list[list[str]] = []

    # -- what the tests read ---------------------------------------------------

    def calls(self, *words: str) -> list[list[str]]:
        return [cmd for cmd in self.gh if cmd[1 : 1 + len(words)] == list(words)]

    def head(self) -> str:
        return self.merged_head or self.world.branch_head()

    def merge_now(self) -> None:
        """The PR is merged on GitHub: a merge commit on the origin's base branch."""
        origin = self.world.origin
        self.merged_head = self.world.branch_head()
        branch, base = self.world.branch, self.world.base
        tree = self.world.git("merge-tree", "--write-tree", base, branch, cwd=origin).splitlines()[0]
        commit = self.world.git("commit-tree", tree, "-p", base, "-p", branch, "-m", f"Merge #{PR}", cwd=origin)
        self.world.git("update-ref", f"refs/heads/{base}", commit, cwd=origin)
        self.state = "MERGED"

    # -- the runner ------------------------------------------------------------

    def _inside(self, path: str | os.PathLike[str]) -> bool:
        return Path(path).resolve().is_relative_to(self.world.root)

    @staticmethod
    def _take(queue: list[Any]) -> Any:
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "git":
            where = cmd[2] if cmd[1] == "-C" else (kwargs.get("cwd") or os.getcwd())
            assert self._inside(where), f"git outside the throwaway repository: {cmd}"
            words = tuple(cmd[3:] if cmd[1] == "-C" else cmd[1:])
            if self.fail_git is not None and words[: len(self.fail_git)] == self.fail_git:
                return subprocess.CompletedProcess(cmd, 1, "", "fatal: the remote hung up")
            return self.real_run(cmd, **kwargs)
        if cmd[0] == str(self.world.main / ".sph" / "venv" / "bin" / "python"):
            assert self._inside(cmd[1]), f"a script outside the throwaway repository: {cmd}"
            return self.real_run(cmd, **kwargs)
        assert cmd[0] == "gh", cmd
        assert self._inside(kwargs.get("cwd") or os.getcwd()), f"gh outside the throwaway repository: {cmd}"
        self.gh.append(list(cmd))
        if cmd[1:3] == ["api", "graphql"]:
            return self.issues(cmd, **kwargs)
        if cmd[1] == "api":
            return subprocess.CompletedProcess(cmd, *self._files(cmd))
        if cmd[1] in ("issue", "label", "repo"):
            if f"{cmd[1]} {cmd[2]}" in self.refuse:
                return subprocess.CompletedProcess(cmd, 1, "", "gh: Bad Gateway (HTTP 502)")
            rc, out, err = getattr(self, f"_{cmd[1]}_{cmd[2]}")(cmd)
            return subprocess.CompletedProcess(cmd, rc, out, err)
        assert cmd[1] == "pr", cmd
        rc, out, err = getattr(self, f"_pr_{cmd[2]}")(cmd)
        return subprocess.CompletedProcess(cmd, rc, out, err)

    def _pr_list(self, cmd: list[str]) -> Response:
        assert cmd[3:7] == ["--head", self.world.branch, "--state", "all"], cmd
        if "list" in self.refuse:
            return (1, "", "gh: Bad Gateway (HTTP 502)")
        return ok([{"number": PR, "url": PR_URL, "state": self.state, "baseRefName": self.base}] if self.exists else [])

    def _issue_view(self, cmd: list[str]) -> Response:
        labels = [{"name": name} for name in self.issue_labels]
        return ok({"number": int(cmd[3]), "state": self.issue_state, "labels": labels})

    def _issue_edit(self, cmd: list[str]) -> Response:
        for flag, value in zip(cmd, cmd[1:], strict=False):
            if flag == "--remove-label":
                self.issue_labels.remove(value)
            elif flag == "--add-label":
                assert value in self.repo_labels, f"the label {value} does not exist"
                self.issue_labels.append(value)
        return (0, "", "")

    def _issue_close(self, cmd: list[str]) -> Response:
        self.issue_state = "CLOSED"
        return (0, "", "")

    def _label_list(self, cmd: list[str]) -> Response:
        search = cmd[cmd.index("--search") + 1]
        return ok([{"name": name} for name in sorted(self.repo_labels) if search.lower() in name.lower()])

    def _label_create(self, cmd: list[str]) -> Response:
        self.repo_labels.add(cmd[3])
        return (0, "", "")

    def _repo_view(self, cmd: list[str]) -> Response:
        return ok({"defaultBranchRef": {"name": self.default_branch}})

    def _pr_view(self, cmd: list[str]) -> Response:
        if "view" in self.refuse:
            return (1, "", "gh: Bad Gateway (HTTP 502)")
        return ok(
            {
                "state": self.state,
                "isDraft": self.draft,
                "mergeable": self.mergeable,
                "mergeStateStatus": "DIRTY" if self.mergeable == "CONFLICTING" else "CLEAN",
                "headRefOid": self.head(),
                "headRefName": self.world.branch,
                "baseRefName": self.base,
            }
        )

    def _pr_checks(self, cmd: list[str]) -> Response:
        return self._take(self.checks)

    def _pr_diff(self, cmd: list[str]) -> Response:
        return (1, "", "could not find pull request diff: HTTP 406: the diff exceeded the maximum number of lines")

    def _files(self, cmd: list[str]) -> Response:
        """The list of the PR's files: its first page, or every page with ``--paginate``."""
        assert any(word.startswith(f"repos/{{owner}}/{{repo}}/pulls/{PR}/files") for word in cmd), cmd
        assert cmd[-2:] == ["--jq", ".[].filename"], cmd
        shown = self.files if "--paginate" in cmd else self.files[: self.page]
        return (0, "".join(f"{name}\n" for name in shown), "")

    def _pr_merge(self, cmd: list[str]) -> Response:
        if self.retarget is not None:
            self.base = self.retarget
        answer = self._take(self.merge_answers)
        if answer == "refuse":
            return (1, "", "GraphQL: Pull request is not mergeable (mergePullRequest)")
        if answer == "merged-meanwhile":
            self.merge_now()
            return (1, "", "GraphQL: Pull request is already merged")
        if answer == "new-commit":
            self.world.push_from_elsewhere(BRANCH, "pushed-meanwhile.txt")
        if cmd[cmd.index("--match-head-commit") + 1] != self.world.branch_head():
            return (1, "", "GraphQL: Head branch was modified. Review and try the merge again.")
        self.merge_now()
        return (0, "", "")


@dataclass
class Env:
    world: World
    gh: FakeGh
    clock: Clock
    wall: dict[str, float]
    module: Any
    # QS-466: ``claude rm`` is faked: the ids it was given, and its answer per id (``None`` = removed).
    removed: list[str] = field(default_factory=list)
    rm_errors: dict[str, str] = field(default_factory=dict)
    real_remove_session: Callable[[str], str | None] | None = None


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    return make_env(make_world(tmp_path, monkeypatch), monkeypatch)


def make_env(world: World, monkeypatch: pytest.MonkeyPatch) -> Env:
    import finish_task  # type: ignore[import-not-found]
    import pr_ready  # type: ignore[import-not-found]

    import utils  # type: ignore[import-not-found]

    # finish_task changes the process's directory: this restores it afterwards.
    monkeypatch.chdir(world.root)
    fake = FakeGh(world, utils.run)
    clock = Clock()
    wall = {"t": 1_000_000.0}
    monkeypatch.setattr(utils, "run", fake)
    monkeypatch.setattr(finish_task, "run", fake)
    monkeypatch.setattr(pr_ready, "_now", clock.now)
    monkeypatch.setattr(pr_ready, "_sleep", clock.sleep)
    monkeypatch.setattr(finish_task, "_now", lambda: wall["t"])
    env = Env(
        world=world,
        gh=fake,
        clock=clock,
        wall=wall,
        module=finish_task,
        real_remove_session=finish_task.claude_launcher.remove_session,
    )
    # QS-466: no test removes a real session, and none runs as the session that runs the tests.
    monkeypatch.delenv("CLAUDE_CODE_SESSION_ID", raising=False)
    # QS-498: the records and the guard's files stay inside the throwaway repository's directory.
    monkeypatch.setenv("SPH_SESSIONS_DIR", str(world.root / "sph-sessions"))

    def remove_session(session: str, timeout: int = 0) -> str | None:
        env.removed.append(session)
        return env.rm_errors.get(session)

    monkeypatch.setattr(finish_task.claude_launcher, "remove_session", remove_session)
    return env


def finish(env: Env, capsys: pytest.CaptureFixture[str], *flags: str, work_dir: Path | None = None) -> dict[str, Any]:
    rc = env.module.main(["--work-dir", str(work_dir or env.world.work), *flags])
    out = json.loads(capsys.readouterr().out)
    assert set(out) == KEYS, out
    assert rc == env.module.EXIT_CODES[out["status"]]
    assert isinstance(out["message"], str) and out["message"]
    return out


def assert_untouched(env: Env) -> None:
    """Nothing was merged and nothing was removed."""
    assert env.gh.calls("pr", "merge") == []
    assert env.gh.state != "MERGED"
    assert env.world.work.is_dir()
    assert BRANCH in env.world.origin_heads()
    assert env.world.gate_calls() == []


def assert_cleaned(env: Env) -> None:
    """The worktree and the remote branch are gone; the local branch stays."""
    assert not env.world.work.exists()
    assert BRANCH not in env.world.origin_heads()
    assert BRANCH in env.world.git("branch", "--format=%(refname:short)").split()
    assert str(env.world.work) not in env.world.git("worktree", "list", "--porcelain")


# --------------------------------------------------------------------------- #
# An open PR, green: merged and cleaned up
# --------------------------------------------------------------------------- #


def test_green_pr_is_merged_and_everything_follows(env: Env, capsys) -> None:
    head = env.world.branch_head()
    out = finish(env, capsys)

    assert out["status"] == "done"
    assert (out["pr"], out["pr_url"]) == (PR, PR_URL)
    # Exactly the validated head, and no --admin.
    assert env.gh.calls("pr", "merge") == [["gh", "pr", "merge", str(PR), "--merge", "--match-head-commit", head]]
    # Main is fast-forwarded to the merge, and its agents are rendered by its own script.
    assert env.world.git("rev-parse", "HEAD") == env.world.git(
        "rev-parse", f"refs/heads/{SAMPLE_BASE}", cwd=env.world.origin
    )
    assert (env.world.main / "feature.txt").is_file()
    assert json.loads((env.world.main / ".rendered").read_text()) == ["--work-dir", str(env.world.main)]
    # Main's own after-merge step ran in it, with the worktree; its last line is reported.
    assert env.world.gate_calls() == [["--after-merge", str(env.world.work)]]
    assert AFTER_MERGE_LINE in out["done"]
    assert_cleaned(env)
    assert "What this merge unblocked" in out["message"]
    assert out["question"] is None and out["answers"] == [] and out["run"] is None


def test_github_is_asked_each_fact_once(env: Env, capsys) -> None:
    """The merge is into the setting base: the files the release hint reads are asked once (QS-579 D3)."""
    finish(env, capsys)
    assert [cmd[1:3] for cmd in env.gh.gh] == [
        ["pr", "list"],
        ["pr", "view"],
        ["pr", "checks"],
        ["pr", "merge"],
        ["pr", "view"],
        ["issue", "view"],
        ["label", "list"],
        ["label", "create"],
        ["issue", "edit"],
        ["repo", "view"],
        ["api", "graphql"],
        ["api", "--paginate"],
    ]


def test_ci_that_finishes_during_the_wait_is_merged_in_the_same_run(env: Env, capsys) -> None:
    env.gh.checks = [ok(PENDING), ok(PENDING), ok(GREEN)]
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert env.clock.sleeps == [15, 15]
    assert_cleaned(env)


def test_the_work_dir_may_be_a_subdirectory_or_the_current_directory(env: Env, capsys, monkeypatch) -> None:
    sub = env.world.work / "docs"
    assert sub.is_dir()
    monkeypatch.chdir(sub)
    rc = env.module.main([])
    out = json.loads(capsys.readouterr().out)
    assert (rc, out["status"]) == (0, "done")
    assert_cleaned(env)


# --------------------------------------------------------------------------- #
# The baseline of main after the merge
# --------------------------------------------------------------------------- #


def test_the_after_merge_step_runs_in_main_with_the_worktree(env: Env, capsys) -> None:
    """QS-580 AC-10: main's own ``verify.py --after-merge <worktree>``, run in main; its last non-empty line only."""
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert env.world.gate_calls() == [["--after-merge", str(env.world.work)]]
    assert AFTER_MERGE_LINE in out["done"]
    assert "a first line" not in out["message"]


def test_a_step_that_prints_nothing_adds_no_line(env: Env, capsys) -> None:
    """A project with no ``after_merge``: ``verify.py`` prints nothing, and the finish reports nothing."""
    (env.world.main / ".gate-silent").touch()
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert env.world.gate_calls() == [["--after-merge", str(env.world.work)]]
    assert not [line for line in out["done"] if "after-merge" in line or "baseline" in line]


def test_a_failed_step_is_a_warning_that_names_the_command(env: Env, capsys) -> None:
    (env.world.main / ".gate-fails").touch()
    out = finish(env, capsys)
    assert out["status"] == "done"
    [warning] = [line for line in out["done"] if "after-merge" in line]
    assert warning.startswith("Warning: ")
    assert f"python SPHarness/scripts/verify.py --after-merge {env.world.work}" in warning
    assert FAILED_LINE in warning
    assert_cleaned(env)


def test_a_main_checkout_without_verify_runs_no_step(env: Env, capsys) -> None:
    script = env.world.work / "SPHarness" / "scripts" / "verify.py"
    env.world.git("rm", "-q", str(script), cwd=env.world.work)
    env.world.git("commit", "-q", "-m", "no verify.py", cwd=env.world.work)
    env.world.git("push", "-q", "origin", BRANCH, cwd=env.world.work)
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert env.world.gate_calls() == []
    assert_cleaned(env)


def test_a_main_checkout_on_another_branch_is_left_alone(env: Env, capsys) -> None:
    env.world.git("checkout", "-q", "-b", "side")
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert "the main checkout is on 'side'" in out["message"]
    assert env.world.git("branch", "--show-current") == "side"
    assert not (env.world.main / ".rendered").exists()
    assert env.world.gate_calls() == []
    assert_cleaned(env)


def test_the_render_and_the_step_run_on_the_main_checkouts_harness_interpreter(env: Env, capsys) -> None:
    """QS-589 AC-7: the runner accepts no other interpreter for a script; both ran."""
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert "Agents rendered on main." in out["done"]
    assert env.world.gate_calls() == [["--after-merge", str(env.world.work)]]


def test_without_the_harness_environment_each_step_is_a_warning(env: Env, capsys) -> None:
    """QS-589 AC-7: the render and the after-merge step are skipped, each with the message; the finish goes on."""
    (env.world.main / ".sph" / "venv" / "bin" / "python").unlink()
    out = finish(env, capsys)
    assert out["status"] == "done"
    message = harness_missing(env.world.main)
    warnings = [line for line in out["done"] if message in line]
    assert len(warnings) == 2 and all(line.startswith("Warning: ") for line in warnings)
    assert not (env.world.main / ".rendered").exists()
    assert env.world.gate_calls() == []
    assert_cleaned(env)


def test_a_failed_render_is_a_warning(env: Env, capsys) -> None:
    script = env.world.work / "SPHarness" / "scripts" / "render_agents.py"
    script.write_text("import sys\nprint('error: no model policy row', file=sys.stderr)\nsys.exit(1)\n")
    env.world.git("commit", "-q", "-am", "a renderer that fails", cwd=env.world.work)
    env.world.git("push", "-q", "origin", BRANCH, cwd=env.world.work)
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert "the agents could not be rendered on main (error: no model policy row)" in out["message"]
    assert_cleaned(env)


# --------------------------------------------------------------------------- #
# What the merge unblocked, and the release hint
# --------------------------------------------------------------------------- #


def test_the_report_lists_what_the_merge_unblocked(env: Env, capsys) -> None:
    env.gh.issues.add(ISSUE, title="This task")
    env.gh.issues.add(50, title="The next slice", labels=["kind:feature", "target:factory"], blocked_by=[ISSUE])
    out = finish(env, capsys)
    assert "| #50 | The next slice |" in out["message"]
    assert "/sph-setup-task --issue <N>" in out["message"]


def test_unreadable_issues_do_not_stop_the_clean_up(env: Env, capsys) -> None:
    env.gh.issues.refuse = {"bulk"}
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert "What this merge unblocked could not be read" in out["message"]
    assert_cleaned(env)


@pytest.fixture
def release_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    """A task whose PR goes to the sample's base, the setting ``base_branch`` (QS-579 D3)."""
    return make_env(make_world(tmp_path, monkeypatch, base=SAMPLE_BASE), monkeypatch)


@pytest.mark.parametrize(
    ("files", "hint"),
    [
        ([f"{SAMPLE_PRODUCT}/home_model/load.py", "SPHarness/scripts/x.py"], True),
        ([f"{SAMPLE_PRODUCT}/home_model/load.py"], True),
        ([f"{SAMPLE_TESTS}/test_load.py", "docs/product/glossary.md", f"{SAMPLE_PRODUCT}/home_model/load.py"], True),
        # QS-612: the product's tests and docs ship in no release.
        ([f"{SAMPLE_TESTS}/test_load.py"], False),
        (["docs/product/glossary.md"], False),
        (["SPHarness/scripts/x.py", "SPHarness/docs/rules.md"], False),
        ([], False),
    ],
)
def test_release_is_suggested_when_product_code_was_merged(
    release_env: Env, capsys, files: list[str], hint: bool
) -> None:
    """AC-9: a merge into the setting base of a path ``targets.Classes`` calls shipped (QS-612 AC-6).

    The fake refuses ``gh pr diff``, as GitHub does above 20,000 lines (QS-608 D5).
    """
    release_env.gh.files = files
    out = finish(release_env, capsys)
    assert ("/sph-release" in out["message"]) is hint
    assert len(release_env.gh.calls("api", "--paginate")) == 1


def test_release_is_suggested_for_a_product_file_on_the_second_page(release_env: Env, capsys) -> None:
    """QS-608 AC-2: GitHub gives the list of files page by page."""
    factory = [f"SPHarness/scripts/{n}.py" for n in range(release_env.gh.page)]
    release_env.gh.files = [*factory, f"{SAMPLE_PRODUCT}/home_model/load.py"]
    assert "/sph-release" in finish(release_env, capsys)["message"]


@pytest.mark.real_paths
def test_the_release_is_told_by_the_paths_of_the_main_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """QS-620 AC-3: the worktree, whose own setting differs, is about to go. The main checkout is on another branch,
    so that the merge does not bring it the worktree's setting."""
    world = make_world(tmp_path, monkeypatch, settings={"paths": {"shipped": ["lib/"]}})
    world.git("checkout", "-q", "-b", "elsewhere")
    write_settings(world.work, {**SAMPLE_SETTINGS, "paths": {"factory": ["lib/"]}})
    world.git("commit", "-q", "-am", "paths", cwd=world.work)
    world.git("push", "-q", "origin", world.branch, cwd=world.work)
    env = make_env(world, monkeypatch)
    env.gh.files = ["lib/a.py"]
    assert "/sph-release" in finish(env, capsys)["message"]


@pytest.mark.real_paths
def test_paths_that_cannot_be_used_suggest_no_release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """QS-620 AC-2: the merge is done by then: no release is suggested, a warning says why."""
    settings = {key: value for key, value in SAMPLE_SETTINGS.items() if key != "paths"}
    world = make_world(tmp_path, monkeypatch, settings_text=json.dumps(settings))
    env = make_env(world, monkeypatch)
    env.gh.files = [f"{SAMPLE_PRODUCT}/a.py"]
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert "/sph-release" not in out["message"]
    [warning] = [line for line in out["done"] if line.startswith("Warning:")]
    assert f"{world.main / '.sph' / 'settings.json'}: paths is missing" in warning
    assert not world.work.exists()


# --------------------------------------------------------------------------- #
# An open PR that is not ready
# --------------------------------------------------------------------------- #


def test_pending_ci_is_a_wait(env: Env, capsys) -> None:
    env.gh.checks = [ok(PENDING)]
    out = finish(env, capsys)
    assert out["status"] == "waiting"
    assert sum(env.clock.sleeps) == env.module.WAIT_S
    assert out["run"] == f"python SPHarness/scripts/finish_task.py --work-dir {env.world.work}"
    assert "1 of 2 check(s) pending: Tests" in out["message"]
    assert_untouched(env)


def test_a_long_wait_becomes_a_question(env: Env, capsys) -> None:
    env.gh.checks = [ok(PENDING)]
    statuses = []
    for minutes in (0, 10, 20, 31, 34, 50, 61):
        env.wall["t"] = 1_000_000.0 + minutes * 60
        out = finish(env, capsys, "--wait", "0")
        statuses.append(out["status"])
    assert statuses == ["waiting", "waiting", "waiting", "question", "waiting", "waiting", "question"]
    command = f"python SPHarness/scripts/finish_task.py --work-dir {env.world.work} --wait 0"
    assert out["answers"] == [
        {"answer": "keep waiting", "run": command},
        {"answer": "stop and leave everything as it is", "run": None},
        {"answer": "merge anyway", "run": f"{command} --merge-anyway"},
    ]
    assert out["question"] == out["message"]
    assert_untouched(env)


def test_the_wait_starts_again_for_a_new_commit_and_after_a_pause(env: Env, capsys) -> None:
    env.gh.checks = [ok(PENDING)]
    finish(env, capsys, "--wait", "0")
    env.wall["t"] += 25 * 60
    assert finish(env, capsys, "--wait", "0")["status"] == "waiting"
    # A new commit: its CI has just started.
    env.world.push_from_elsewhere(BRANCH, "fix.txt")
    env.wall["t"] += 10 * 60
    assert finish(env, capsys, "--wait", "0")["status"] == "waiting"
    # Nobody ran finish-task for two hours: that was not a wait.
    env.wall["t"] += 120 * 60
    assert finish(env, capsys, "--wait", "0")["status"] == "waiting"


def test_a_failed_check_blocks(env: Env, capsys) -> None:
    env.gh.checks = [ok(RED)]
    out = finish(env, capsys)
    assert out["status"] == "blocked"
    assert out["failed"] == [{"name": "Tests", "link": "https://ci/Tests"}]
    assert "https://ci/Tests" in out["message"]
    assert env.clock.sleeps == []
    assert_untouched(env)


@pytest.mark.parametrize("checks", [RED, PENDING], ids=["failed", "pending"])
def test_merge_anyway_merges_without_green_checks(env: Env, capsys, checks: list[dict[str, str]]) -> None:
    env.gh.checks = [ok(checks)]
    head = env.world.branch_head()
    out = finish(env, capsys, "--merge-anyway")
    assert out["status"] == "done"
    assert env.gh.calls("pr", "merge") == [
        ["gh", "pr", "merge", str(PR), "--merge", "--match-head-commit", head, "--admin"]
    ]
    assert env.clock.sleeps == []
    assert_cleaned(env)


def test_merge_anyway_on_a_green_pr_is_a_plain_merge(env: Env, capsys) -> None:
    finish(env, capsys, "--merge-anyway")
    assert "--admin" not in env.gh.calls("pr", "merge")[0]


@pytest.mark.parametrize("blocker", ["draft", "conflict", "uncommitted", "unpushed"])
@pytest.mark.parametrize("flags", [(), ("--merge-anyway",)], ids=["plain", "merge-anyway"])
def test_what_merge_anyway_cannot_get_past(env: Env, capsys, blocker: str, flags: tuple[str, ...]) -> None:
    if blocker == "draft":
        env.gh.draft = True
    elif blocker == "conflict":
        env.gh.mergeable = "CONFLICTING"
    elif blocker == "uncommitted":
        (env.world.work / "notes.txt").write_text("not committed\n")
    else:
        env.world.commit("local-only.txt")
    out = finish(env, capsys, *flags)
    assert out["status"] == "blocked"
    assert f"- {blocker}:" in out["message"]
    assert_untouched(env)


# --------------------------------------------------------------------------- #
# GitHub refuses the merge
# --------------------------------------------------------------------------- #


def test_a_refused_merge_blocks_and_removes_nothing(env: Env, capsys) -> None:
    env.gh.merge_answers = ["refuse"]
    out = finish(env, capsys)
    assert out["status"] == "blocked"
    assert "GitHub refused to merge PR #7: GraphQL: Pull request is not mergeable" in out["message"]
    assert len(env.gh.calls("pr", "merge")) == 1
    assert env.world.work.is_dir() and BRANCH in env.world.origin_heads()
    assert env.world.gate_calls() == []


def test_a_merge_refused_because_already_merged_is_cleaned_up(env: Env, capsys) -> None:
    env.gh.merge_answers = ["merged-meanwhile"]
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert_cleaned(env)


def test_a_merge_refused_for_a_new_commit_waits_for_its_ci(env: Env, capsys) -> None:
    env.gh.merge_answers = ["new-commit"]
    out = finish(env, capsys)
    assert out["status"] == "waiting"
    assert len(env.gh.calls("pr", "merge")) == 1
    assert env.world.work.is_dir() and BRANCH in env.world.origin_heads()
    # The next run merges the new head.
    env.gh.merge_answers = ["merge"]
    assert finish(env, capsys)["status"] == "done"
    assert env.gh.calls("pr", "merge")[1][6] == env.gh.merged_head


# --------------------------------------------------------------------------- #
# A PR merged before the run
# --------------------------------------------------------------------------- #


def test_an_already_merged_pr_is_cleaned_up_without_a_merge(env: Env, capsys) -> None:
    env.gh.merge_now()
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert env.gh.calls("pr", "merge") == [] and env.gh.calls("pr", "checks") == []
    assert env.world.gate_calls() == [["--after-merge", str(env.world.work)]]
    assert_cleaned(env)


@pytest.mark.parametrize("work", ["uncommitted", "unpushed"])
def test_local_work_after_the_merge_is_a_question(env: Env, capsys, work: str) -> None:
    env.gh.merge_now()
    if work == "uncommitted":
        (env.world.work / "notes.txt").write_text("not committed\n")
    else:
        env.world.commit("after-the-merge.txt")
    out = finish(env, capsys)
    assert out["status"] == "question"
    command = f"python SPHarness/scripts/finish_task.py --work-dir {env.world.work}"
    assert out["answers"] == [
        {"answer": "yes", "run": f"{command} --discard-local-work"},
        {"answer": "no, keep the worktree", "run": f"{command} --keep-worktree"},
    ]
    assert env.world.work.is_dir() and BRANCH in env.world.origin_heads()
    assert env.world.gate_calls() == []


def test_discard_local_work_removes_the_worktree(env: Env, capsys) -> None:
    env.gh.merge_now()
    (env.world.work / "notes.txt").write_text("not committed\n")
    assert finish(env, capsys, "--discard-local-work")["status"] == "done"
    assert_cleaned(env)


def test_keep_worktree_does_everything_else(env: Env, capsys) -> None:
    env.gh.merge_now()
    (env.world.work / "notes.txt").write_text("not committed\n")
    out = finish(env, capsys, "--keep-worktree")
    assert out["status"] == "done"
    assert (env.world.work / "notes.txt").is_file()
    assert BRANCH not in env.world.origin_heads()
    assert (env.world.main / ".rendered").exists()
    assert f"Worktree kept, with its local work: {env.world.work}" in out["message"]


# --------------------------------------------------------------------------- #
# No PR, or a PR closed unmerged
# --------------------------------------------------------------------------- #


def test_no_pr_and_a_clean_worktree_is_removed_at_once(env: Env, capsys) -> None:
    env.gh.exists = False
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert out["pr"] is None
    assert [cmd[1:3] for cmd in env.gh.gh] == [["pr", "list"]]
    assert env.world.gate_calls() == []
    assert not (env.world.main / ".rendered").exists()
    assert_cleaned(env)


@pytest.mark.parametrize("work", ["uncommitted", "unpushed"])
def test_no_pr_with_local_work_is_a_question(env: Env, capsys, work: str) -> None:
    env.gh.exists = False
    if work == "uncommitted":
        (env.world.work / "notes.txt").write_text("not committed\n")
    else:
        env.world.commit("local-only.txt")
    out = finish(env, capsys)
    assert out["status"] == "question"
    command = f"python SPHarness/scripts/finish_task.py --work-dir {env.world.work} --discard-local-work"
    assert out["answers"] == [{"answer": "yes", "run": command}, {"answer": "no", "run": None}]
    assert env.world.work.is_dir() and BRANCH in env.world.origin_heads()

    assert finish(env, capsys, "--discard-local-work")["status"] == "done"
    assert_cleaned(env)


def test_a_pr_closed_unmerged_is_a_question(env: Env, capsys) -> None:
    env.gh.state = "CLOSED"
    out = finish(env, capsys)
    assert out["status"] == "question"
    assert out["answers"][0]["run"].endswith("--cleanup-closed-pr")
    assert env.world.work.is_dir() and BRANCH in env.world.origin_heads()

    out = finish(env, capsys, "--cleanup-closed-pr")
    assert out["status"] == "done"
    assert env.gh.calls("pr", "merge") == []
    assert env.world.gate_calls() == []
    assert_cleaned(env)


def test_a_closed_pr_with_local_work_needs_both_answers(env: Env, capsys) -> None:
    env.gh.state = "CLOSED"
    (env.world.work / "notes.txt").write_text("not committed\n")
    out = finish(env, capsys)
    assert out["answers"][0]["run"].endswith("--discard-local-work --cleanup-closed-pr")
    out = finish(env, capsys, "--cleanup-closed-pr")
    assert out["status"] == "question"
    assert env.world.work.is_dir()
    assert finish(env, capsys, "--cleanup-closed-pr", "--discard-local-work")["status"] == "done"
    assert_cleaned(env)


# --------------------------------------------------------------------------- #
# Doubts and failures: nothing is removed
# --------------------------------------------------------------------------- #


def test_an_unreadable_pr_list_is_not_taken_for_no_pr(env: Env, capsys) -> None:
    env.gh.refuse = {"list"}
    out = finish(env, capsys)
    assert out["status"] == "error"
    assert "Bad Gateway" in out["message"]
    assert_untouched(env)


def test_an_unreadable_pr_is_an_error(env: Env, capsys) -> None:
    env.gh.refuse = {"view"}
    out = finish(env, capsys, "--merge-anyway")
    assert out["status"] == "error"
    assert_untouched(env)


def test_the_main_checkout_is_refused(env: Env, capsys) -> None:
    out = finish(env, capsys, work_dir=env.world.main)
    assert out["status"] == "error"
    assert "is the main checkout" in out["message"]
    assert env.gh.gh == []
    assert_untouched(env)


def test_a_worktree_that_is_not_on_a_task_branch_is_refused(env: Env, capsys) -> None:
    other = env.world.root / "repo-worktrees" / "scratch"
    env.world.git("worktree", "add", "-q", "-b", "scratch", str(other), f"origin/{SAMPLE_BASE}")
    out = finish(env, capsys, work_dir=other)
    assert out["status"] == "error"
    assert "not on a task branch" in out["message"]
    assert other.is_dir() and env.gh.gh == []


def test_a_directory_that_is_no_work_tree_is_refused(env: Env, capsys, tmp_path: Path) -> None:
    out = finish(env, capsys, work_dir=tmp_path / "nowhere")
    assert out["status"] == "error"
    assert env.gh.gh == []


@pytest.mark.parametrize("argv", [["--bogus"], ["--wait", "-1"], ["--wait", "soon"]])
def test_bad_arguments_are_an_error_object(env: Env, capsys, argv: list[str]) -> None:
    rc = env.module.main(argv)
    out = json.loads(capsys.readouterr().out)
    assert rc == 2 and out["status"] == "error" and set(out) == KEYS
    assert env.gh.gh == []


def test_a_clean_up_step_that_fails_stops_there_and_a_rerun_completes(env: Env, capsys) -> None:
    env.gh.fail_git = ("push", "origin", "--delete")
    out = finish(env, capsys)
    assert out["status"] == "error"
    assert "the remote branch SMP_42 could not be deleted" in out["message"]
    assert "Run finish-task again" in out["message"]
    assert env.gh.state == "MERGED"
    # The step after the failed one did not run.
    assert env.world.work.is_dir() and BRANCH in env.world.origin_heads()

    env.gh.fail_git = None
    assert finish(env, capsys)["status"] == "done"
    assert len(env.gh.calls("pr", "merge")) == 1
    assert_cleaned(env)


def test_a_worktree_that_cannot_be_removed_is_an_error(env: Env, capsys, monkeypatch) -> None:
    import cleanup_worktree  # type: ignore[import-not-found]

    env.gh.exists = False
    monkeypatch.setattr(cleanup_worktree, "remove_worktree", lambda work_dir: "refusing to remove it: no proof")
    out = finish(env, capsys)
    assert out["status"] == "error"
    assert "the worktree could not be removed: refusing to remove it: no proof" in out["message"]
    assert env.world.work.is_dir()


def test_an_unexpected_exception_is_an_error_object(env: Env, capsys, monkeypatch) -> None:
    def boom(*_a: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(env.module, "find_pr", boom)
    out = finish(env, capsys)
    assert out["status"] == "error" and "boom" in out["message"]
    assert_untouched(env)


# --------------------------------------------------------------------------- #
# QS-466 — the sessions the pipeline started are removed when the task is done
# --------------------------------------------------------------------------- #

PLAN = {"phase": "create-plan", "id": "aaaa1111", "session_id": "aaaa1111-full", "title": "SMP_42 sph-plan a b"}
IMPLEM = {"phase": "implement-task", "id": "bbbb2222", "session_id": "bbbb2222-full", "title": "SMP_42 sph-implem a b"}


def _record_sessions(env: Env, *entries: dict[str, Any]) -> Path:
    from launchers import sessions  # type: ignore[import-not-found]

    path = sessions.record_path(env.world.main, ISSUE)
    assert path is not None and env.world.root in path.parents  # the throwaway repository, never the real one
    assert sessions.save(path, {"short_name": "a b", "sessions": list(entries)})
    return path


def _ready_for(env: Env, path_name: str) -> tuple[str, ...]:
    if path_name == "merge":
        return ()
    if path_name == "keep-worktree":
        env.gh.merge_now()
        return ("--keep-worktree",)
    env.gh.exists = False  # abandoned: no PR
    return ()


@pytest.mark.parametrize("path_name", ["merge", "keep-worktree", "abandon"])
def test_done_removes_the_task_sessions(env: Env, capsys, path_name: str) -> None:
    """AC-12: every recorded session is removed, named in ``done`` and ``message``; the record is deleted."""
    record = _record_sessions(env, PLAN, IMPLEM)
    out = finish(env, capsys, *_ready_for(env, path_name))
    assert out["status"] == "done"
    assert env.removed == ["aaaa1111", "bbbb2222"]
    for line in ("Session removed: SMP_42 sph-plan a b.", "Session removed: SMP_42 sph-implem a b."):
        assert line in out["done"]
        assert line in out["message"]
    assert not record.exists()
    assert out["close_session"] is None


@pytest.mark.parametrize("state", ["waiting", "question", "blocked", "error"])
def test_an_unfinished_run_removes_no_session(env: Env, capsys, monkeypatch, state: str) -> None:
    """QS-614 AC-5: nor does it close the session it runs in."""
    record = _record_sessions(env, PLAN, IMPLEM)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "bbbb2222-full")
    if state == "waiting":
        env.gh.checks = [ok(PENDING)]
    elif state == "question":
        env.gh.exists = False
        (env.world.work / "notes.txt").write_text("not committed\n")
    elif state == "blocked":
        env.gh.checks = [ok(RED)]
    else:
        env.gh.refuse = {"view"}
    out = finish(env, capsys)
    assert out["status"] == state
    assert env.removed == []
    assert record.exists()
    assert out["close_session"] is None


STAYS_LISTED = "stays listed"


@pytest.mark.parametrize("path_name", ["merge", "abandon"])
def test_the_own_session_is_left_to_close_itself(env: Env, capsys, monkeypatch, path_name: str) -> None:
    """AC-13, QS-614 AC-4: the session this run is in is kept, and ``close_session`` removes it, for a merge and for
    an abandoned task."""
    record = _record_sessions(env, PLAN, IMPLEM)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "bbbb2222-full")
    out = finish(env, capsys, *_ready_for(env, path_name))
    assert out["status"] == "done"
    assert env.removed == ["aaaa1111"]
    assert out["close_session"] == "claude rm bbbb2222"
    assert "Session removed: SMP_42 sph-implem a b." not in out["message"]
    assert STAYS_LISTED not in out["message"]
    assert not record.exists()


def test_without_an_own_session_everything_is_removed(env: Env, capsys, monkeypatch) -> None:
    _record_sessions(env, PLAN, IMPLEM)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "cccc3333-a-session-started-by-hand")
    out = finish(env, capsys)
    assert env.removed == ["aaaa1111", "bbbb2222"]
    assert out["close_session"] is None


def test_a_session_already_gone_is_fine(env: Env, capsys, monkeypatch) -> None:
    """AC-14: the real ``remove_session``, a ``claude rm`` that answers ``No session matching``: no warning."""
    claude_launcher = env.module.claude_launcher
    _record_sessions(env, PLAN)
    monkeypatch.setattr(claude_launcher, "remove_session", env.real_remove_session)
    real_run = subprocess.run
    seen: list[list[str]] = []

    def fake_run(cmd, *a, **k):
        if isinstance(cmd, list) and cmd[:2] == ["claude", "rm"]:
            seen.append(cmd)
            return subprocess.CompletedProcess(cmd, 1, "", "No session matching 'aaaa1111'\n")
        return real_run(cmd, *a, **k)

    monkeypatch.setattr(claude_launcher.subprocess, "run", fake_run)
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert seen == [["claude", "rm", "aaaa1111"]]
    assert "Session removed: SMP_42 sph-plan a b." in out["done"]
    assert not any(line.startswith("Warning") and "session" in line for line in out["done"])


def test_a_failed_removal_is_a_warning(env: Env, capsys) -> None:
    record = _record_sessions(env, PLAN, IMPLEM)
    env.rm_errors["aaaa1111"] = "claude was not found"
    out = finish(env, capsys)
    assert out["status"] == "done"
    warning = (
        "Warning: the session SMP_42 sph-plan a b could not be removed (claude was not found); "
        "remove it with claude rm aaaa1111."
    )
    assert warning in out["done"] and warning in out["message"]
    assert "Session removed: SMP_42 sph-implem a b." in out["done"]
    assert not record.exists()


def test_a_record_that_cannot_be_deleted_is_a_warning(env: Env, capsys, monkeypatch) -> None:
    record = _record_sessions(env, PLAN)
    real_unlink = Path.unlink

    def unlink(self: Path, *a: Any, **k: Any) -> None:
        if self == record:
            raise PermissionError(13, "Permission denied")
        real_unlink(self, *a, **k)

    monkeypatch.setattr(Path, "unlink", unlink)
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert any(line.startswith(f"Warning: the session record {record} could not be deleted") for line in out["done"])


def test_no_record_removes_nothing(env: Env, capsys) -> None:
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert env.removed == []
    assert out["close_session"] is None


@pytest.mark.parametrize("content", ["{truncated", '{"short_name": "a b", "sessions": [{"phase": "create-plan"}]}'])
def test_an_unusable_record_is_kept_with_a_warning(env: Env, capsys, content: str) -> None:
    """F-003: a record that cannot be used is not deleted, and ``done`` says how to find its sessions."""
    record = _record_sessions(env, PLAN)
    record.write_text(content, encoding="utf-8")
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert env.removed == []
    assert record.read_text(encoding="utf-8") == content
    warning = next(line for line in out["done"] if line.startswith(f"Warning: the session record {record}"))
    assert "claude agents" in warning and "claude rm <id>" in warning
    assert warning in out["message"]
    assert out["close_session"] is None


def test_the_sessions_are_removed_in_parallel(env: Env, capsys, monkeypatch) -> None:
    """F-009: the removals run at the same time, so a slow ``claude rm`` does not add up per session."""
    import threading

    _record_sessions(env, PLAN, IMPLEM)
    barrier = threading.Barrier(2, timeout=5)

    def remove_session(session: str, timeout: int = 0) -> str | None:
        barrier.wait()  # raises BrokenBarrierError when the calls run one after another
        env.removed.append(session)
        return None

    monkeypatch.setattr(env.module.claude_launcher, "remove_session", remove_session)
    out = finish(env, capsys)
    assert sorted(env.removed) == ["aaaa1111", "bbbb2222"]
    # The lines keep the order of the record.
    lines = [line for line in out["done"] if line.startswith("Session removed")]
    assert lines == ["Session removed: SMP_42 sph-plan a b.", "Session removed: SMP_42 sph-implem a b."]


# --------------------------------------------------------------------------- #
# QS-498 — a finish that is done sweeps the sessions whose worktree is gone
# --------------------------------------------------------------------------- #

BY_HAND = "dddd4444"


def _listed_by_hand(env: Env, fake_claude: FakeClaude) -> None:
    """A session of the task started by hand with the manual line: in the worktree, in no record."""
    entry = {"id": BY_HAND, "kind": "background", "name": "SMP_42 sph-implem a b", "cwd": str(env.world.work)}
    fake_claude.agents([entry])


@pytest.mark.parametrize("path_name", ["merge", "abandon"])
def test_a_done_finish_sweeps_the_sessions_left(env: Env, capsys, fake_claude: FakeClaude, path_name: str) -> None:
    """AC-9: the worktree removed, a session of the task started by hand is removed after the recorded ones."""
    _record_sessions(env, PLAN)
    _listed_by_hand(env, fake_claude)
    out = finish(env, capsys, *_ready_for(env, path_name))
    assert out["status"] == "done"
    assert env.removed == ["aaaa1111", BY_HAND]
    line = f"Removed a session whose worktree is gone: SMP_42 sph-implem a b ({BY_HAND})."
    assert out["done"][-1] == line
    assert line in out["message"]


def test_the_finish_never_sweeps_its_own_session(
    env: Env, capsys, fake_claude: FakeClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    _listed_by_hand(env, fake_claude)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", f"{BY_HAND}-394c-4003-8f18-00aa9692ed24")
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert env.removed == []
    assert ["agents", "--json", "--all"] in fake_claude.calls()


def test_a_kept_worktree_keeps_its_sessions(env: Env, capsys, fake_claude: FakeClaude) -> None:
    """AC-9: with ``--keep-worktree`` the sweep runs and removes nothing of this task."""
    _listed_by_hand(env, fake_claude)
    out = finish(env, capsys, *_ready_for(env, "keep-worktree"))
    assert out["status"] == "done"
    assert env.removed == []
    assert ["agents", "--json", "--all"] in fake_claude.calls()


@pytest.mark.parametrize("state", ["waiting", "question", "blocked", "error"])
def test_no_sweep_before_the_finish_is_done(env: Env, capsys, fake_claude: FakeClaude, state: str) -> None:
    if state == "waiting":
        env.gh.checks = [ok(PENDING)]
    elif state == "question":
        env.gh.exists = False
        (env.world.work / "notes.txt").write_text("not committed\n")
    elif state == "blocked":
        env.gh.checks = [ok(RED)]
    else:
        env.gh.refuse = {"view"}
    assert finish(env, capsys)["status"] == state
    assert fake_claude.calls() == []


def test_the_finish_forgets_the_guard_states(env: Env, capsys, monkeypatch: pytest.MonkeyPatch) -> None:
    """C9: the guard state of every recorded session is deleted, the own session's included."""
    from launchers import sessions  # type: ignore[import-not-found]

    directory = _record_sessions(env, PLAN, IMPLEM).parent
    for entry in (PLAN, IMPLEM):
        sessions.write_guard_state(directory, entry["id"], "connected")
        assert sessions.write_cleared_session(directory, entry["id"], f"{entry['id']}-cleared")  # QS-510 C2
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "bbbb2222-full")
    out = finish(env, capsys)
    assert out["close_session"] == "claude rm bbbb2222"
    assert sessions.read_guard_state(directory, "aaaa1111") is None
    assert sessions.read_guard_state(directory, "bbbb2222") is None
    assert list((directory / "guard").iterdir()) == []


def test_a_sweep_that_cannot_list_does_not_fail_the_finish(env: Env, fake_claude: FakeClaude, capsys) -> None:
    """AC-10: the finish is ``done`` all the same; the listing is a ``warning:`` on stderr."""
    _record_sessions(env, PLAN)
    fake_claude.agents("{not json")
    rc = env.module.main(["--work-dir", str(env.world.work)])
    captured = capsys.readouterr()
    out = json.loads(captured.out)
    assert rc == 0 and out["status"] == "done"
    assert set(out) == KEYS
    assert "Session removed: SMP_42 sph-plan a b." in out["done"]
    assert not any("worktree is gone" in line for line in out["done"])
    assert "warning: the running sessions could not be read (its output is not JSON)" in captured.err


def test_a_cleared_session_is_still_the_own_one(env: Env, capsys, monkeypatch) -> None:
    """F-017: run from a session whose id changed with /clear, the finish keeps it, for ``close_session``."""
    _record_sessions(env, PLAN, IMPLEM)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "8106c72e-de71-482b-b6ff-f23244229314")
    monkeypatch.setenv("CLAUDE_JOB_DIR", "/Users/x/.claude/jobs/bbbb2222")
    out = finish(env, capsys)
    assert env.removed == ["aaaa1111"]
    assert out["close_session"] == "claude rm bbbb2222"


def test_the_finish_never_sweeps_its_own_cleared_session(
    env: Env, capsys, fake_claude: FakeClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    """QS-510 AC-5 (review R1-1, D5): a /clear'ed session listed with its worktree gone is kept, not swept."""
    from launchers import sessions  # type: ignore[import-not-found]

    directory = _record_sessions(env, PLAN, IMPLEM).parent
    cleared = "8106c72e-de71-482b-b6ff-f23244229314"
    assert sessions.write_cleared_session(directory, "bbbb2222", cleared)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", cleared)
    monkeypatch.setenv("CLAUDE_JOB_DIR", "/Users/x/.claude/jobs/bbbb2222")
    entry = {"id": "bbbb2222", "kind": "background", "name": "SMP_42 sph-implem a b", "cwd": str(env.world.work)}
    fake_claude.agents([entry])
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert env.removed == ["aaaa1111"]
    assert out["close_session"] == "claude rm bbbb2222"


# --------------------------------------------------------------------------- #
# QS-614 — a clean finish closes its session; one with something to act on leaves it open
# --------------------------------------------------------------------------- #


def _in_own_session(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    """The task's sessions are recorded, and the finish runs in the implement session."""
    _record_sessions(env, PLAN, IMPLEM)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "bbbb2222-full")


def _archived_session(env: Env, *, over: bool) -> None:
    """The notice of an archived session of task 43; its phase can be started again unless it is ``over``."""
    from launchers import sessions  # type: ignore[import-not-found]

    notice = write_notice(env.world.main, 43, id="eeee5555")
    if not over:
        Path(notice["worktree"]).mkdir()
        entry = {"phase": notice["phase"], "id": notice["id"], "session_id": None, "title": notice["title"]}
        assert sessions.save(sessions.record_path(env.world.main, 43), {"short_name": "a b", "sessions": [entry]})


@pytest.mark.parametrize("readable", [True, False])
def test_what_the_report_names_next_does_not_keep_the_session(
    release_env: Env, capsys, monkeypatch, readable: bool
) -> None:
    """AC-4: the unblocked issues, read or not, the release and a notice without a command are no reason to stay."""
    env = release_env
    _in_own_session(env, monkeypatch)
    _archived_session(env, over=True)
    env.gh.files = [f"{SAMPLE_PRODUCT}/home_model/load.py"]
    env.gh.issues.add(ISSUE, title="This task")
    env.gh.issues.add(50, title="The next slice", labels=["kind:feature", "target:factory"], blocked_by=[ISSUE])
    if not readable:
        env.gh.issues.refuse = {"bulk"}
    out = finish(env, capsys)
    assert ("| #50 | The next slice |" if readable else "could not be read") in out["message"]
    assert "/sph-release" in out["message"]
    assert any("(eeee5555) was archived on" in line for line in out["done"])
    assert out["close_session"] == "claude rm bbbb2222"


@pytest.mark.parametrize("path_name", ["merge", "abandon"])
def test_a_warning_keeps_the_session(env: Env, capsys, monkeypatch, path_name: str) -> None:
    """AC-5: a warning of the report is something to act on."""
    _in_own_session(env, monkeypatch)
    env.rm_errors["aaaa1111"] = "claude was not found"
    out = finish(env, capsys, *_ready_for(env, path_name))
    assert out["status"] == "done"
    assert any(line.startswith("Warning:") for line in out["done"])
    assert out["close_session"] is None
    assert STAYS_LISTED not in out["message"]


def test_a_warning_of_the_sweep_keeps_the_session(
    env: Env, capsys, fake_claude: FakeClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-5: the verdict is taken after the sweep."""
    _in_own_session(env, monkeypatch)
    _listed_by_hand(env, fake_claude)
    env.rm_errors[BY_HAND] = "claude was not found"
    out = finish(env, capsys)
    assert out["done"][-1].startswith("Warning: the session SMP_42 sph-implem a b")
    assert out["close_session"] is None


def test_a_notice_with_a_command_keeps_the_session(env: Env, capsys, monkeypatch) -> None:
    """AC-5: the pipeline shows the notice once: its command would go with the session."""
    _in_own_session(env, monkeypatch)
    _archived_session(env, over=False)
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert "SPHarness/scripts/next_step.py --next-cmd implement-task" in out["done"][-1]
    assert out["close_session"] is None
    assert STAYS_LISTED not in out["message"]


def test_a_kept_worktree_without_an_own_session_says_nothing_of_it(env: Env, capsys) -> None:
    """AC-5: the "stays listed" line is for a recorded session only."""
    _record_sessions(env, PLAN, IMPLEM)
    out = finish(env, capsys, *_ready_for(env, "keep-worktree"))
    assert out["status"] == "done"
    assert out["close_session"] is None
    assert STAYS_LISTED not in out["message"]


def test_a_session_left_open_goes_with_the_next_sweep(
    env: Env, capsys, fake_claude: FakeClaude, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AC-6: its worktree is gone, so the sweep of a setup, a hand-off or another finish removes it."""
    _in_own_session(env, monkeypatch)
    env.rm_errors["aaaa1111"] = "claude was not found"
    entry = {"id": "bbbb2222", "kind": "background", "name": IMPLEM["title"], "cwd": str(env.world.work)}
    fake_claude.agents([entry])
    assert finish(env, capsys)["close_session"] is None
    assert "bbbb2222" not in env.removed
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "cccc3333-another-session")
    lines = env.module.claude_launcher.sweep(env.world.main)["lines"]
    assert lines == ["Removed a session whose worktree is gone: SMP_42 sph-implem a b (bbbb2222)."]
    assert env.removed[-1] == "bbbb2222"


# --------------------------------------------------------------------------- #
# QS-521 AC-13 — another prefix, and the order of the clean-up (D15)
# --------------------------------------------------------------------------- #

ZZ_PLAN = {"phase": "create-plan", "id": "aaaa1111", "session_id": "aaaa1111-full", "title": "ZZ_7 sph-plan a b"}
ZZ_IMPLEM = {"phase": "implement-task", "id": "bbbb2222", "session_id": "bbbb2222-full", "title": "ZZ_7 sph-implem a b"}


@dataclass
class Order:
    """What happened around the worktree's removal."""

    events: list[str] = field(default_factory=list)
    after_removal: list[str] = field(default_factory=list)  # what touched the worktree or the prefix afterwards
    removed_worktree: bool = False


@pytest.fixture
def zz_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    world = make_world(tmp_path, monkeypatch, branch="ZZ_7", settings={"project_prefix": "ZZ"})
    env = make_env(world, monkeypatch)
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "bbbb2222-full")
    return env


def _zz_record(env: Env) -> Path:
    from launchers import sessions  # type: ignore[import-not-found]

    path = Path(os.environ["SPH_SESSIONS_DIR"]) / "ZZ_7.json"
    assert sessions.save(path, {"short_name": "a b", "sessions": [ZZ_PLAN, ZZ_IMPLEM]})
    return path


def _watch(env: Env, monkeypatch: pytest.MonkeyPatch, record: Path) -> Order:
    """Log the session removals, the worktree's removal and what runs after it."""
    import cleanup_worktree  # type: ignore[import-not-found]
    import project_settings  # type: ignore[import-not-found]
    import task_names  # type: ignore[import-not-found]

    order = Order()
    work = str(env.world.work)
    remove_session = env.module.claude_launcher.remove_session

    def logged_remove_session(session: str, timeout: int = 0) -> str | None:
        order.events.append(f"rm {session}")
        return remove_session(session, timeout)

    real_remove = cleanup_worktree.remove_worktree

    def remove_worktree(work_dir: Path) -> str | None:
        order.events.append(f"worktree (record {'kept' if record.exists() else 'gone'})")
        error = real_remove(work_dir)
        order.removed_worktree = not env.world.work.exists()
        return error

    real_run = subprocess.run

    def run(cmd: Any, *a: Any, **k: Any) -> Any:
        if order.removed_worktree:
            words = [str(word) for word in cmd] if isinstance(cmd, list) else [str(cmd)]
            if any(work in word for word in words) or work in str(k.get("cwd") or os.getcwd()):
                order.after_removal.append(f"command {words}")
        return real_run(cmd, *a, **k)

    real_prefix = project_settings.project_prefix
    real_names = task_names.names

    def project_prefix(main: Any) -> Any:
        if order.removed_worktree:
            order.after_removal.append(f"project_prefix({main})")
        return real_prefix(main)

    def names(where: Any = None, *, main: Any = None) -> Any:
        if order.removed_worktree and (where is not None or main is not None):
            order.after_removal.append(f"names({where}, main={main})")
        return real_names(where, main=main)

    def unlink(self: Path, *a: Any, **k: Any) -> None:
        if self == record:
            order.events.append("record deleted")
        real_unlink(self, *a, **k)

    real_unlink = Path.unlink
    monkeypatch.setattr(env.module.claude_launcher, "remove_session", logged_remove_session)
    monkeypatch.setattr(cleanup_worktree, "remove_worktree", remove_worktree)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(project_settings, "project_prefix", project_prefix)
    monkeypatch.setattr(task_names, "names", names)
    monkeypatch.setattr(Path, "unlink", unlink)
    return order


@pytest.mark.real_task_names
@pytest.mark.parametrize("path_name", ["merge", "abandon"])
def test_the_sessions_go_before_the_worktree_and_the_record_after_it(
    zz_env: Env, capsys, fake_claude: FakeClaude, monkeypatch: pytest.MonkeyPatch, path_name: str
) -> None:
    env = zz_env
    record = _zz_record(env)
    ghost = {"id": "cccc3333", "kind": "background", "name": "ZZ_7 sph-plan by hand", "cwd": str(env.world.work)}
    fake_claude.agents([ghost])
    if path_name == "abandon":
        env.gh.exists = False
    order = _watch(env, monkeypatch, record)
    out = finish(env, capsys)
    assert out["status"] == "done", out
    assert order.events == ["rm aaaa1111", "worktree (record kept)", "record deleted", "rm cccc3333"]
    assert order.after_removal == []
    assert "Session removed: ZZ_7 sph-plan a b." in out["done"]
    assert out["close_session"] == "claude rm bbbb2222"
    assert not record.exists()
    assert not env.world.work.exists()


@pytest.mark.real_task_names
def test_a_failed_worktree_removal_keeps_the_record_for_the_rerun(
    zz_env: Env, capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cleanup_worktree  # type: ignore[import-not-found]
    from launchers import sessions  # type: ignore[import-not-found]

    env = zz_env
    record = _zz_record(env)
    real_remove = cleanup_worktree.remove_worktree
    monkeypatch.setattr(cleanup_worktree, "remove_worktree", lambda work_dir: "refusing to remove it: no proof")
    out = finish(env, capsys)
    assert out["status"] == "error"
    assert out["close_session"] is None
    assert env.removed == ["aaaa1111"]
    assert record.exists()
    assert [entry["id"] for entry in sessions.read(record)[0]["sessions"]] == ["bbbb2222"]

    monkeypatch.setattr(cleanup_worktree, "remove_worktree", real_remove)
    out = finish(env, capsys)
    assert out["status"] == "done", out
    assert env.removed == ["aaaa1111"]
    assert not any("session" in line.lower() and "could not" in line for line in out["done"])
    assert out["close_session"] == "claude rm bbbb2222"
    assert not record.exists()


@pytest.mark.real_task_names
def test_keep_worktree_removes_the_sessions_and_deletes_the_record(zz_env: Env, capsys) -> None:
    env = zz_env
    record = _zz_record(env)
    env.gh.merge_now()
    out = finish(env, capsys, "--keep-worktree")
    assert out["status"] == "done", out
    assert env.removed == ["aaaa1111"]
    assert env.world.work.is_dir()
    assert not record.exists()
    # QS-614: a kept worktree keeps the session, and the report says how to remove it.
    assert out["close_session"] is None
    assert out["message"].endswith("\n\nThis session stays listed until you remove it: claude rm bbbb2222.")


@pytest.mark.real_task_names
def test_the_finish_reads_the_issue_with_the_main_checkouts_prefix(zz_env: Env, capsys) -> None:
    env = zz_env
    env.gh.exists = False
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert "ZZ_7 has no PR." in out["message"]


def _bad_settings_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, content: str) -> Env:
    """The world whose tracked settings are ``content`` (committed: the main checkout stays clean), or whose local
    settings are ``content`` (the local file is not tracked)."""
    if name == "settings.json":
        return make_env(make_world(tmp_path, monkeypatch, settings_text=content), monkeypatch)
    env = make_env(make_world(tmp_path, monkeypatch), monkeypatch)
    (env.world.main / ".sph" / name).write_text(content)
    return env


@pytest.mark.real_task_names
@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("settings.json", "not json"),
        ("settings.json", '{"project_prefix": "7x"}'),
        ("settings.local.json", '{"project_prefix": "ZZ"}'),
    ],
)
def test_bad_settings_stop_the_finish_before_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, name: str, content: str
) -> None:
    """AC-6: status ``error``, every key and ``error``/``detail``, exit 2, nothing on stderr, nothing touched."""
    env = _bad_settings_env(tmp_path, monkeypatch, name, content)
    path = env.world.main / ".sph" / name
    rc = env.module.main(["--work-dir", str(env.world.work)])
    captured = capsys.readouterr()
    out = json.loads(captured.out)
    assert rc == 2
    assert set(out) == KEYS | {"error", "detail"}
    assert out["status"] == "error"
    assert out["error"] == "bad project settings"
    assert out["detail"].startswith(str(path))
    assert str(path) in out["message"]
    assert captured.err == ""
    assert env.gh.gh == []
    assert_untouched(env)


@pytest.mark.real_task_names
def test_a_session_added_meanwhile_stays_in_the_kept_record(
    zz_env: Env, capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review F-001: the record is trimmed under its lock from its current content, not from the copy read first."""
    import cleanup_worktree  # type: ignore[import-not-found]
    from launchers import sessions  # type: ignore[import-not-found]

    env = zz_env
    record = _zz_record(env)
    late = {"phase": "implement-task", "id": "dddd4444", "session_id": "dddd4444-full", "title": "ZZ_7 sph-implem late"}
    remove_session = env.module.claude_launcher.remove_session

    def remove_and_hand_off(session: str, timeout: int = 0) -> str | None:
        with sessions.locked(record):
            current = sessions.load(record)
            current["sessions"].append(late)
            sessions.save(record, current)
        return remove_session(session, timeout)

    monkeypatch.setattr(env.module.claude_launcher, "remove_session", remove_and_hand_off)
    monkeypatch.setattr(cleanup_worktree, "remove_worktree", lambda work_dir: "refusing to remove it: no proof")
    assert finish(env, capsys)["status"] == "error"
    assert [entry["id"] for entry in sessions.read(record)[0]["sessions"]] == ["bbbb2222", "dddd4444"]


# --------------------------------------------------------------------------- #
# QS-540 — the PR's base
# --------------------------------------------------------------------------- #


@pytest.fixture
def integration_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    """A task cut from ``origin/integration``, whose PR goes to ``integration``; the main checkout on the base."""
    return make_env(make_world(tmp_path, monkeypatch, base="integration"), monkeypatch)


def test_the_default_base_labels_the_issue_and_closes_nothing(env: Env, capsys) -> None:
    """AC-1, AC-4: an issue with no ``base:`` label gains ``base:<base>`` (the label made); GitHub closes it."""
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert "PR #7 is merged into trunk." in out["message"]
    assert "Main checkout fast-forwarded to origin/trunk." in out["message"]
    assert env.gh.issue_labels == ["kind:feature", "target:factory", "base:trunk"]
    assert "base:trunk" in env.gh.repo_labels
    assert env.gh.issue_state == "OPEN"
    assert env.gh.calls("issue", "close") == []


def test_a_labelled_issue_is_not_edited(env: Env, capsys) -> None:
    env.gh.issue_labels.append("base:trunk")
    env.gh.repo_labels.add("base:trunk")
    finish(env, capsys)
    assert env.gh.calls("issue", "edit") == [] and env.gh.calls("label") == []


def test_a_merge_into_another_branch_closes_the_issue(integration_env: Env, capsys) -> None:
    """AC-4: the main checkout on the base is left with the warning; ``base:trunk`` replaced; the issue closed."""
    env = integration_env
    env.gh.issue_labels.append("base:trunk")
    env.gh.repo_labels.add("base:trunk")
    main_head = env.world.git("rev-parse", "HEAD")
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert "PR #7 is merged into integration." in out["message"]
    assert "Warning: the main checkout is on 'trunk', not on integration: it was left as it is." in out["message"]
    assert env.world.git("rev-parse", "HEAD") == main_head
    assert env.gh.issue_labels == ["kind:feature", "target:factory", "base:integration"]
    assert env.gh.calls("issue", "close") == [
        ["gh", "issue", "close", str(ISSUE), "--comment", f"Merged into integration by #{PR}."]
    ]
    assert env.gh.issue_state == "CLOSED"
    assert "Issue #42 closed: merged into integration." in out["message"]
    assert "/sph-release" not in out["message"]
    assert_cleaned(env)


def test_a_merge_into_another_branch_fast_forwards_a_checkout_on_it(integration_env: Env, capsys) -> None:
    """AC-4: the main checkout on ``integration`` is fast-forwarded to ``origin/integration``."""
    env = integration_env
    env.world.git("checkout", "-q", "-b", "integration", "origin/integration")
    out = finish(env, capsys)
    assert "Main checkout fast-forwarded to origin/integration." in out["message"]
    assert env.world.git("rev-parse", "HEAD") == env.world.git(
        "rev-parse", "refs/heads/integration", cwd=env.world.origin
    )
    assert (env.world.main / "feature.txt").is_file()


def test_an_issue_already_closed_is_not_closed_again(integration_env: Env, capsys) -> None:
    """Review F-008: and the default branch is not read for it."""
    integration_env.gh.issue_state = "CLOSED"
    finish(integration_env, capsys)
    assert integration_env.gh.calls("issue", "close") == []
    assert integration_env.gh.calls("repo", "view") == []


def test_a_pr_retargeted_during_the_wait_follows_its_new_base(integration_env: Env, capsys) -> None:
    """Review F-013: the PR listed on the base is merged into ``integration``; the finish follows the merged base."""
    env = integration_env
    env.gh.base, env.gh.retarget = SAMPLE_BASE, "integration"
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert "PR #7 is merged into integration." in out["message"]
    assert env.gh.issue_labels == ["kind:feature", "target:factory", "base:integration"]
    assert env.gh.issue_state == "CLOSED"


def test_an_unreadable_merged_base_keeps_the_listed_one(integration_env: Env, capsys, monkeypatch) -> None:
    env = integration_env
    real = env.gh._pr_view
    calls = {"n": 0}

    def view(cmd: list[str]) -> Response:
        if "baseRefName" in cmd[-1] and "headRefOid" not in cmd[-1]:
            return (1, "", "gh: Bad Gateway (HTTP 502)")
        calls["n"] += 1
        return real(cmd)

    monkeypatch.setattr(env.gh, "_pr_view", view)
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert "PR #7 is merged into integration." in out["message"]
    assert any(line.startswith("Warning:") and "base" in line for line in out["done"])


def test_the_release_is_suggested_only_for_the_setting_base(integration_env: Env, capsys) -> None:
    """AC-9: no hint, and no list of files asked, for a merge into another base."""
    integration_env.gh.files = [f"{SAMPLE_PRODUCT}/home_model/load.py"]
    out = finish(integration_env, capsys)
    assert "/sph-release" not in out["message"]
    assert integration_env.gh.calls("api", "--paginate") == []


def test_another_default_branch_closes_a_merge_into_main(env: Env, capsys) -> None:
    """D13: the default branch is read from GitHub, not taken for the setting."""
    env.gh.default_branch = "develop"
    out = finish(env, capsys)
    assert env.gh.issue_state == "CLOSED"
    assert "Issue #42 closed: merged into trunk." in out["message"]


@pytest.mark.parametrize(
    ("refused", "command"),
    [
        ("issue view", "gh issue edit 42 --add-label base:integration"),
        ("label list", "gh label create base:integration"),
        ("issue edit", "gh issue edit 42 --add-label base:integration"),
        ("repo view", "gh issue close 42 --comment"),
        ("issue close", "gh issue close 42 --comment"),
    ],
)
def test_a_failed_label_or_close_is_a_warning(integration_env: Env, capsys, refused: str, command: str) -> None:
    """D13: each failure is a ``Warning:`` line that names the command to run by hand; the clean-up goes on."""
    env = integration_env
    env.gh.refuse.add(refused)
    out = finish(env, capsys)
    assert out["status"] == "done"
    warnings = [line for line in out["done"] if line.startswith("Warning:")]
    assert any(command in line for line in warnings), warnings
    assert_cleaned(env)


def test_a_base_with_a_problem_skips_the_label_and_the_close(integration_env: Env, capsys) -> None:
    """A PR retargeted by hand onto a task branch: no label, no close, a warning."""
    env = integration_env
    env.gh.base = "SMP_12"
    out = finish(env, capsys)
    assert out["status"] == "done"
    assert env.gh.calls("issue") == [] and env.gh.calls("label") == []
    assert any(line.startswith("Warning:") and "SMP_12" in line for line in out["done"])


def test_the_conflict_advice_names_the_base(integration_env: Env, capsys) -> None:
    integration_env.gh.mergeable = "CONFLICTING"
    out = finish(integration_env, capsys)
    assert "merge origin/integration into the branch in the implement session, and push" in out["message"]


def test_the_protected_branches_are_never_deleted(env: Env) -> None:
    """AC-7: ``main``, ``master`` (always), the setting's base and the PR's base."""
    module = env.module
    for branch, setting, pr_base in (
        ("main", SAMPLE_BASE, None),
        ("master", SAMPLE_BASE, None),
        (SAMPLE_BASE, SAMPLE_BASE, None),
        ("beta-test", "beta-test", None),
        ("integration", SAMPLE_BASE, "integration"),
    ):
        task = module.Task(
            work_dir=env.world.work, main_dir=env.world.main, branch=branch, issue=ISSUE, setting=setting
        )
        with pytest.raises(module.Stop) as exc:
            module._delete_remote_branch(task, [], pr_base)
        assert "protected" in exc.value.message
    assert {SAMPLE_BASE, "SMP_42"} <= env.world.origin_heads()


@pytest.mark.real_task_base
def test_the_setting_is_protected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    """AC-2: a worktree on the setting's base is not a task's."""
    world = make_world(tmp_path, monkeypatch, settings={"base_branch": "beta-test"})
    world.git("push", "-q", "origin", f"{SAMPLE_BASE}:beta-test")
    env = make_env(world, monkeypatch)
    other = world.root / "repo-worktrees" / "beta"
    world.git("fetch", "-q", "origin")
    world.git("worktree", "add", "-q", "-b", "beta-test", str(other), "origin/beta-test")
    out = finish(env, capsys, work_dir=other)
    assert out["status"] == "error"
    assert "not on a task branch" in out["message"]
    assert env.gh.gh == []


@pytest.mark.real_task_base
@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("settings.json", json.dumps({**SAMPLE_SETTINGS, "base_branch": "a..b"})),
        ("settings.json", json.dumps({**SAMPLE_SETTINGS, "base_branch": SAMPLE_NAMES.branch(12)})),
        ("settings.local.json", '{"base_branch": "trunk"}'),
    ],
)
def test_a_bad_base_setting_stops_the_finish_before_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys, name: str, content: str
) -> None:
    """AC-6: status ``error``, ``bad project settings`` naming the file, nothing touched."""
    env = _bad_settings_env(tmp_path, monkeypatch, name, content)
    path = env.world.main / ".sph" / name
    rc = env.module.main(["--work-dir", str(env.world.work)])
    out = json.loads(capsys.readouterr().out)
    assert rc == 2
    assert out["status"] == "error"
    assert out["error"] == "bad project settings"
    assert out["detail"].startswith(str(path))
    assert env.gh.gh == []
    assert_untouched(env)

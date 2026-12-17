"""``SPHarness/scripts/pr_ready.py``, the readiness verdict of ``finish-task``.

``utils.run`` is patched with a runner that answers ``gh`` itself and passes
``git`` on to the real ``utils.run``: a real git repository in ``tmp_path``
serves the local check: the sample project, on the task branch of issue 485. The clock and the sleep are the module's ``_now`` /
``_sleep`` hooks, driven by a fake clock, so no test sleeps.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS
from SPHarness.tests._sample import SAMPLE_BASE, SAMPLE_NAMES, HarnessOrigin, make_sample, make_submodule

PR = 485
BRANCH = SAMPLE_NAMES.branch(PR)


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


@dataclass
class Repo:
    origin: Path
    work: Path

    def git(self, *args: str, cwd: Path | None = None) -> str:
        result = subprocess.run(["git", *args], cwd=str(cwd or self.work), capture_output=True, text=True, check=True)
        return result.stdout.strip()

    def head(self) -> str:
        return self.git("rev-parse", "HEAD")

    def commit(self, name: str, cwd: Path | None = None) -> str:
        where = cwd or self.work
        (where / name).write_text(f"{name}\n")
        self.git("add", name, cwd=where)
        self.git("commit", "-q", "-m", name, cwd=where)
        return self.git("rev-parse", "HEAD", cwd=where)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Repo:
    """The sample project's origin and main checkout, on the task branch ``SMP_485``, pushed; isolated git config."""
    sample = make_sample(tmp_path, monkeypatch, files={".gitignore": "ignored.txt\n"})
    r = Repo(origin=sample.origin, work=sample.main)
    r.git("checkout", "-q", "-b", BRANCH)
    r.git("push", "-q", "-u", "origin", BRANCH)
    return r


@dataclass
class Clock:
    t: float = 0.0
    sleeps: list[float] = field(default_factory=list)
    on_sleep: list[Callable[[], None]] = field(default_factory=list)

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds
        if self.on_sleep:
            self.on_sleep.pop(0)()


Response = tuple[int, str, str]


def ok(obj: Any) -> Response:
    return (0, json.dumps(obj), "")


def check(name: str, bucket: str) -> dict[str, str]:
    state = {"pass": "SUCCESS", "skipping": "SKIPPED", "pending": "IN_PROGRESS", "fail": "FAILURE"}
    return {"name": name, "state": state.get(bucket, "WHATEVER"), "bucket": bucket, "link": f"https://ci/{name}"}


GREEN = [
    check("Tests (100% Coverage)", "pass"),
    check("Ruff Lint & Format", "pass"),
    check("Optional check", "skipping"),
]


class FakeGh:
    """Answers ``gh pr view`` / ``gh pr checks``; passes ``git`` to the real runner.

    ``views`` / ``checks`` are response queues: each call takes the first one
    and the last one repeats.
    """

    def __init__(self, real_run: Callable[..., subprocess.CompletedProcess[str]], clock: Clock) -> None:
        self.real_run = real_run
        self.clock = clock
        self.views: list[Response] = []
        self.checks: list[Response] = [ok(GREEN)]
        self.gh_calls: list[tuple[float, list[str]]] = []
        self.git_calls: list[list[str]] = []
        self.gh_kwargs: list[dict[str, Any]] = []

    def view(self, **fields: Any) -> dict[str, Any]:
        return {
            "state": "OPEN",
            "isDraft": False,
            "mergeable": "MERGEABLE",
            "mergeStateStatus": "CLEAN",
            "headRefName": BRANCH,
            **fields,
        }

    @staticmethod
    def _take(queue: list[Response]) -> Response:
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "git":
            self.git_calls.append(cmd)
            return self.real_run(cmd, **kwargs)
        assert cmd[0] == "gh", cmd
        self.gh_calls.append((self.clock.t, cmd))
        self.gh_kwargs.append(kwargs)
        if cmd[1:3] == ["pr", "view"]:
            rc, out, err = self._take(self.views)
        elif cmd[1:3] == ["pr", "checks"]:
            rc, out, err = self._take(self.checks)
        else:
            raise AssertionError(f"unexpected gh call: {cmd}")
        return subprocess.CompletedProcess(cmd, rc, out, err)

    def times(self, sub: str) -> list[float]:
        return [t for t, cmd in self.gh_calls if cmd[2] == sub]


@pytest.fixture
def env(repo: Repo, monkeypatch: pytest.MonkeyPatch) -> tuple[Repo, FakeGh, Clock, Any]:
    import pr_ready  # type: ignore[import-not-found]

    import utils  # type: ignore[import-not-found]

    clock = Clock()
    fake = FakeGh(utils.run, clock)
    fake.views = [ok(fake.view(headRefOid=repo.head()))]
    monkeypatch.setattr(utils, "run", fake)
    monkeypatch.setattr(pr_ready, "_now", clock.now)
    monkeypatch.setattr(pr_ready, "_sleep", clock.sleep)
    return repo, fake, clock, pr_ready


KEYS = {"status", "pr", "head_sha", "checks", "failed", "pending", "blockers", "local", "detail"}


def run_main(capsys: pytest.CaptureFixture[str], module: Any, *args: str) -> tuple[int, dict[str, Any]]:
    rc = module.main(list(args))
    out = capsys.readouterr().out
    data = json.loads(out)
    assert set(data) == KEYS, data
    assert set(data["checks"]) == {"total", "passed", "skipped", "pending", "failed"}
    assert set(data["local"]) == {"uncommitted", "unpushed", "harness_unpushed"}
    assert isinstance(data["detail"], str) and data["detail"]
    return rc, data


def ready_args(repo: Repo, wait: int = 0) -> list[str]:
    return ["--pr", str(PR), "--work-dir", str(repo.work), "--wait", str(wait)]


# --------------------------------------------------------------------------- #
# Ready
# --------------------------------------------------------------------------- #


def test_ready_when_all_green(env, capsys) -> None:
    repo, fake, clock, pr_ready = env
    (repo.work / "ignored.txt").write_text("a gitignored file never blocks\n")
    rc, out = run_main(capsys, pr_ready, *ready_args(repo, wait=180))
    assert rc == 0
    assert out["status"] == "ready"
    assert out["pr"] == PR
    assert out["head_sha"] == repo.head()
    assert out["checks"] == {"total": 3, "passed": 2, "skipped": 1, "pending": 0, "failed": 0}
    assert out["failed"] == [] and out["pending"] == [] and out["blockers"] == []
    assert out["local"] == {"uncommitted": [], "unpushed": 0, "harness_unpushed": 0}
    # A ready verdict returns at once: no wait.
    assert clock.sleeps == []
    # gh reads the repository of the worktree it checks.
    assert all(kw.get("cwd") == str(repo.work) for kw in fake.gh_kwargs)
    assert all(kw.get("check") is False for kw in fake.gh_kwargs)


def test_ready_with_has_hooks(env, capsys) -> None:
    repo, fake, _clock, pr_ready = env
    fake.views = [ok(fake.view(headRefOid=repo.head(), mergeStateStatus="HAS_HOOKS"))]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo))
    assert (rc, out["status"]) == (0, "ready")


def test_ready_when_local_head_is_behind_pr_head(env, capsys) -> None:
    repo, fake, _clock, pr_ready = env
    pr_head = repo.commit("later.txt")
    repo.git("push", "-q", "origin", BRANCH)
    repo.git("reset", "-q", "--hard", "HEAD~1")
    fake.views = [ok(fake.view(headRefOid=pr_head))]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo))
    assert (rc, out["status"]) == (0, "ready")
    assert out["head_sha"] == pr_head
    assert out["local"] == {"uncommitted": [], "unpushed": 0, "harness_unpushed": 0}


# --------------------------------------------------------------------------- #
# Failed
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("bucket", ["fail", "cancel", "weird"])
def test_failed_check_stops_at_once(env, capsys, bucket: str) -> None:
    repo, fake, clock, pr_ready = env
    fake.checks = [ok([check("Tests shard 1/4", "pass"), check("Tests shard 2/4", "pending"), check("Lint", bucket)])]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo, wait=180))
    assert rc == 1
    assert out["status"] == "failed"
    assert out["failed"] == [{"name": "Lint", "link": "https://ci/Lint"}]
    assert out["pending"] == ["Tests shard 2/4"]
    assert out["checks"] == {"total": 3, "passed": 1, "skipped": 0, "pending": 1, "failed": 1}
    assert out["head_sha"] == repo.head()
    assert "Lint" in out["detail"]
    # At the first reading, even while another check is pending.
    assert clock.sleeps == []
    assert fake.times("checks") == [0.0]


# --------------------------------------------------------------------------- #
# Pending
# --------------------------------------------------------------------------- #


def test_pending_until_wait_elapses(env, capsys) -> None:
    repo, fake, clock, pr_ready = env
    fake.checks = [ok([check("Tests (100% Coverage)", "pending"), check("Lint", "pass")])]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo, wait=45))
    assert rc == 4
    assert out["status"] == "pending"
    assert out["pending"] == ["Tests (100% Coverage)"]
    assert out["checks"] == {"total": 2, "passed": 1, "skipped": 0, "pending": 1, "failed": 0}
    assert "Tests (100% Coverage)" in out["detail"]
    assert fake.times("view") == [0.0, 15.0, 30.0, 45.0]
    assert clock.t == 45.0


def test_last_reading_at_wait_deadline(env, capsys) -> None:
    repo, fake, clock, pr_ready = env
    assert pr_ready.POLL_S == 15
    fake.checks = [ok([check("Tests (100% Coverage)", "pending")])]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo, wait=40))
    assert (rc, out["status"]) == (4, "pending")
    # Every POLL_S, the last sleep cut so that the last reading starts at t = --wait.
    assert fake.times("view") == [0.0, 15.0, 30.0, 40.0]
    assert clock.sleeps == [15.0, 15.0, 10.0]
    # --wait 0: one reading, no sleep.
    clock.t, clock.sleeps[:] = 0.0, []
    fake.gh_calls.clear()
    rc, out = run_main(capsys, pr_ready, *ready_args(repo, wait=0))
    assert (rc, out["status"]) == (4, "pending")
    assert fake.times("view") == [0.0]
    assert clock.sleeps == []


def test_last_reading_never_starts_after_the_deadline(env, capsys, monkeypatch) -> None:
    """A reading that overruns the deadline is the last one."""
    repo, fake, clock, pr_ready = env
    fake.checks = [ok([check("Tests (100% Coverage)", "pending")])]
    original = fake.__call__

    def slow(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        result = original(cmd, **kwargs)
        if cmd[:3] == ["gh", "pr", "checks"]:
            clock.t += 20.0  # a slow reading
        return result

    import utils  # type: ignore[import-not-found]

    monkeypatch.setattr(utils, "run", slow)
    rc, out = run_main(capsys, pr_ready, *ready_args(repo, wait=30))
    assert (rc, out["status"]) == (4, "pending")
    # 0 → ends at 20; the next one is due at 15, already late: starts at 20, ends at 40 > 30.
    assert fake.times("view") == [0.0, 20.0]
    assert clock.sleeps == []


def test_no_checks_reported_is_pending(env, capsys) -> None:
    repo, fake, _clock, pr_ready = env
    fake.checks = [(1, "", "no checks reported on the 'SMP_485' branch")]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo, wait=15))
    assert (rc, out["status"]) == (4, "pending")
    assert out["checks"]["total"] == 0
    assert "no check" in out["detail"]
    # An empty JSON list is "no check reported" too.
    fake.checks = [ok([])]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo))
    assert (rc, out["status"]) == (4, "pending")


@pytest.mark.parametrize("state", ["BLOCKED", "UNSTABLE", "UNKNOWN", "BEHIND", "SOMETHING_NEW"])
def test_merge_state_not_clean_is_pending(env, capsys, state: str) -> None:
    repo, fake, _clock, pr_ready = env
    fake.views = [ok(fake.view(headRefOid=repo.head(), mergeStateStatus=state))]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo, wait=30))
    assert (rc, out["status"]) == (4, "pending")
    assert f"mergeStateStatus {state}" in out["detail"]
    assert out["blockers"] == []
    assert out["checks"]["passed"] == 2


def test_mergeable_unknown_is_pending(env, capsys) -> None:
    repo, fake, _clock, pr_ready = env
    fake.views = [ok(fake.view(headRefOid=repo.head(), mergeable="UNKNOWN"))]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo, wait=15))
    assert (rc, out["status"]) == (4, "pending")
    assert "mergeable UNKNOWN" in out["detail"]


def test_turns_ready_during_wait(env, capsys) -> None:
    repo, fake, clock, pr_ready = env
    fake.checks = [ok([check("Tests (100% Coverage)", "pending")]), ok(GREEN)]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo, wait=180))
    assert (rc, out["status"]) == (0, "ready")
    # It returns at the poll where the verdict stopped being pending.
    assert fake.times("view") == [0.0, 15.0]
    assert clock.t == 15.0


# --------------------------------------------------------------------------- #
# Blocked
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("fields", "code"),
    [
        ({"state": "CLOSED"}, "closed"),
        ({"state": "MERGED", "mergeable": "UNKNOWN", "mergeStateStatus": "UNKNOWN"}, "merged"),
        ({"isDraft": True, "mergeStateStatus": "DRAFT"}, "draft"),
        ({"mergeable": "CONFLICTING"}, "conflict"),
        ({"mergeStateStatus": "DIRTY"}, "conflict"),
    ],
    ids=["closed", "merged", "draft", "conflicting", "dirty"],
)
def test_pr_side_blockers(env, capsys, fields: dict[str, Any], code: str) -> None:
    repo, fake, clock, pr_ready = env
    fake.views = [ok(fake.view(headRefOid=repo.head(), **fields))]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo, wait=180))
    assert rc == 2
    assert out["status"] == "blocked"
    assert out["blockers"] == [code]
    assert out["head_sha"] == repo.head()
    assert clock.sleeps == []
    if code in ("closed", "merged", "draft"):
        # Rules 1-3 decide before the checks are read.
        assert fake.times("checks") == []
        assert out["checks"]["total"] == 0


def test_blockers_list_every_code(env, capsys) -> None:
    repo, fake, _clock, pr_ready = env
    fake.views = [ok(fake.view(headRefOid=repo.head(), isDraft=True, mergeable="CONFLICTING"))]
    (repo.work / "notes.txt").write_text("x\n")
    rc, out = run_main(capsys, pr_ready, *ready_args(repo))
    assert (rc, out["status"]) == (2, "blocked")
    assert out["blockers"] == ["draft", "conflict", "uncommitted"]


def test_conflict_comes_after_a_failed_check(env, capsys) -> None:
    repo, fake, _clock, pr_ready = env
    fake.views = [ok(fake.view(headRefOid=repo.head(), mergeable="CONFLICTING"))]
    fake.checks = [ok([check("Lint", "fail")])]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo))
    assert (rc, out["status"]) == (1, "failed")
    assert out["blockers"] == ["conflict"]


def test_modified_file_blocks(env, capsys) -> None:
    repo, _fake, clock, pr_ready = env
    (repo.work / ".gitignore").write_text("changed\n")
    rc, out = run_main(capsys, pr_ready, *ready_args(repo, wait=180))
    assert (rc, out["status"]) == (2, "blocked")
    assert out["blockers"] == ["uncommitted"]
    assert out["local"] == {"uncommitted": ["M .gitignore"], "unpushed": 0, "harness_unpushed": 0}
    assert clock.sleeps == []


def test_untracked_file_blocks(env, capsys) -> None:
    repo, fake, _clock, pr_ready = env
    (repo.work / "notes.txt").write_text("x\n")
    (repo.work / "ignored.txt").write_text("gitignored: not listed\n")
    rc, out = run_main(capsys, pr_ready, *ready_args(repo))
    assert (rc, out["status"]) == (2, "blocked")
    assert out["blockers"] == ["uncommitted"]
    assert out["local"]["uncommitted"] == ["?? notes.txt"]
    assert fake.times("checks") == []


def test_unpushed_commit_blocks_before_waiting(env, capsys) -> None:
    repo, fake, clock, pr_ready = env
    pr_head = repo.head()
    repo.commit("local1.txt")
    repo.commit("local2.txt")
    fake.views = [ok(fake.view(headRefOid=pr_head))]
    fake.checks = [ok([check("Tests (100% Coverage)", "pending")])]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo, wait=180))
    assert (rc, out["status"]) == (2, "blocked")
    assert out["blockers"] == ["unpushed"]
    assert out["local"] == {"uncommitted": [], "unpushed": 2, "harness_unpushed": 0}
    assert "2" in out["detail"]
    # At the first reading, before any wait.
    assert clock.sleeps == []


def test_worktree_dirtied_during_wait_blocks(env, capsys) -> None:
    repo, fake, clock, pr_ready = env
    fake.checks = [ok([check("Tests (100% Coverage)", "pending")])]
    clock.on_sleep.append(lambda: (repo.work / "late.txt").write_text("x\n"))
    rc, out = run_main(capsys, pr_ready, *ready_args(repo, wait=180))
    assert (rc, out["status"]) == (2, "blocked")
    assert out["blockers"] == ["uncommitted"]
    assert out["local"]["uncommitted"] == ["?? late.txt"]
    assert fake.times("view") == [0.0, 15.0]


def test_merged_with_local_work_reports_both(env, capsys) -> None:
    repo, fake, _clock, pr_ready = env
    pr_head = repo.head()
    repo.commit("local.txt")
    (repo.work / "notes.txt").write_text("x\n")
    fake.views = [ok(fake.view(headRefOid=pr_head, state="MERGED", mergeable="UNKNOWN", mergeStateStatus="UNKNOWN"))]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo))
    assert (rc, out["status"]) == (2, "blocked")
    assert out["blockers"] == ["merged", "uncommitted", "unpushed"]
    assert out["local"] == {"uncommitted": ["?? notes.txt"], "unpushed": 1, "harness_unpushed": 0}


# --------------------------------------------------------------------------- #
# The harness as a submodule
# --------------------------------------------------------------------------- #


@pytest.fixture
def harness(env, repo: Repo) -> HarnessOrigin:
    """The sample's ``SPHarness/`` made a submodule, on the base and on the branch, both pushed."""
    (repo.work / "SPHarness").mkdir()
    (repo.work / "SPHarness" / "tool.py").write_text("1\n")
    repo.git("add", "-A")
    repo.git("commit", "-q", "-m", "the harness")
    harness = make_submodule(repo.origin.parent, repo.work)
    repo.git("push", "-q", "origin", f"HEAD:{SAMPLE_BASE}")
    repo.git("fetch", "-q", "origin")
    return harness


def _made_inside(repo: Repo) -> str:
    """A commit made in the submodule, which its origin does not have, recorded by the project; the project's."""
    repo.commit("mine.py", cwd=repo.work / "SPHarness")
    repo.git("commit", "-q", "-m", "record it", "SPHarness")
    return repo.head()


def test_a_submodule_with_nothing_of_its_own_blocks_nothing(env, capsys, harness: HarnessOrigin) -> None:
    repo, fake, _clock, pr_ready = env
    fake.views = [ok(fake.view(headRefOid=repo.head(), baseRefName=SAMPLE_BASE))]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo))
    assert (rc, out["status"]) == (0, "ready")
    assert out["local"]["harness_unpushed"] == 0


@pytest.mark.parametrize("behind", [False, True])
def test_an_unpublished_commit_of_the_submodule_blocks(env, capsys, harness: HarnessOrigin, behind: bool) -> None:
    """Recorded by the PR's head, whether the worktree is on it or behind it: the project's status is clean."""
    repo, fake, clock, pr_ready = env
    head = _made_inside(repo)
    repo.git("push", "-q", "--no-recurse-submodules", "origin", BRANCH)
    if behind:
        repo.git("reset", "-q", "--hard", "HEAD~1")
        repo.git("submodule", "--quiet", "update", "--init", "SPHarness")
    fake.views = [ok(fake.view(headRefOid=head, baseRefName=SAMPLE_BASE))]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo, wait=180))
    assert (rc, out["status"]) == (2, "blocked")
    assert out["blockers"] == ["harness-unpushed"]
    assert out["local"] == {"uncommitted": [], "unpushed": 0, "harness_unpushed": 1}
    assert "1 commit(s) inside SPHarness/ that are on no branch of its origin" in out["detail"]
    assert clock.sleeps == [] and fake.times("checks") == []


@pytest.mark.parametrize("fetched", [False, True])
def test_a_merged_pr_still_shows_the_commit_it_brought(env, capsys, harness: HarnessOrigin, fetched: bool) -> None:
    """The base records it once merged: it is the task's all the same, and only the worktree holds it."""
    repo, fake, _clock, pr_ready = env
    head = _made_inside(repo)
    base = repo.git("rev-parse", f"origin/{SAMPLE_BASE}")
    merge = repo.git("commit-tree", f"{head}^{{tree}}", "-p", base, "-p", head, "-m", "merge")
    repo.git("push", "-q", "--no-recurse-submodules", "origin", f"{head}:{BRANCH}", f"{merge}:{SAMPLE_BASE}")
    if not fetched:
        repo.git("update-ref", f"refs/remotes/origin/{SAMPLE_BASE}", base)
    view = {"state": "MERGED", "baseRefName": SAMPLE_BASE, "mergeCommit": {"oid": merge if fetched else "a" * 40}}
    fake.views = [ok(fake.view(headRefOid=head, **view))]
    _rc, out = run_main(capsys, pr_ready, *ready_args(repo))
    assert out["blockers"] == ["merged", "harness-unpushed"]


def test_a_submodule_that_cannot_be_read_is_a_failed_read(env, capsys, harness: HarnessOrigin) -> None:
    repo, fake, _clock, pr_ready = env
    fake.views = [ok(fake.view(headRefOid=repo.head(), baseRefName=SAMPLE_BASE))]
    inside = repo.work / "SPHarness" / ".git"
    real = fake.real_run

    def run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:3] == ["git", "-C", str(inside.parent)] and cmd[3] == "rev-list":
            return subprocess.CompletedProcess(cmd, 128, "", "fatal: bad object")
        return real(cmd, **kwargs)

    fake.real_run = run
    rc, out = run_main(capsys, pr_ready, *ready_args(repo))
    assert (rc, out["status"]) == (3, "error")
    assert "fatal: bad object" in out["detail"]


# --------------------------------------------------------------------------- #
# Failures
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "response",
    [(1, "", "GraphQL: Could not resolve to a PullRequest"), (0, "not json", ""), (0, "[1, 2]", "")],
    ids=["exit-1", "not-json", "not-an-object"],
)
def test_gh_view_unreadable_is_error(env, capsys, response: Response) -> None:
    repo, fake, _clock, pr_ready = env
    fake.views = [response]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo, wait=30))
    assert rc == 3
    assert out["status"] == "error"
    assert out["head_sha"] is None
    assert out["pr"] == PR
    assert "gh pr view" in out["detail"]
    # Retried at every poll while --wait lasts.
    assert fake.times("view") == [0.0, 15.0, 30.0]


def test_gh_view_without_head_is_a_failed_read(env, capsys) -> None:
    repo, fake, _clock, pr_ready = env
    fake.views = [ok(fake.view(headRefOid=None))]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo))
    assert (rc, out["status"]) == (3, "error")
    assert "headRefOid" in out["detail"]


@pytest.mark.parametrize(
    "response",
    [(1, "", "HTTP 502: Bad Gateway"), (0, "", ""), (0, '{"not": "a list"}', ""), (0, "[1]", "")],
    ids=["gh-error", "empty", "not-a-list", "not-a-check"],
)
def test_checks_unreadable_is_a_failed_read(env, capsys, response: Response) -> None:
    repo, fake, _clock, pr_ready = env
    fake.checks = [response]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo))
    assert (rc, out["status"]) == (3, "error")
    assert "gh pr checks" in out["detail"]


def test_checks_json_read_whatever_the_exit_code(env, capsys) -> None:
    """``gh pr checks`` may exit 8 on pending checks: stdout is still read."""
    repo, fake, _clock, pr_ready = env
    fake.checks = [(8, json.dumps([check("Tests (100% Coverage)", "pending")]), "")]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo))
    assert (rc, out["status"]) == (4, "pending")


def test_transient_failure_is_retried(env, capsys) -> None:
    repo, fake, _clock, pr_ready = env
    fake.views = [(1, "", "HTTP 502"), ok(fake.view(headRefOid=repo.head()))]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo, wait=180))
    assert (rc, out["status"]) == (0, "ready")
    assert fake.times("view") == [0.0, 15.0]


def test_late_failure_keeps_last_verdict(env, capsys) -> None:
    repo, fake, _clock, pr_ready = env
    fake.checks = [ok([check("Tests (100% Coverage)", "pending")]), (1, "", "HTTP 502")]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo, wait=30))
    assert (rc, out["status"]) == (4, "pending")
    assert out["pending"] == ["Tests (100% Coverage)"]
    assert fake.times("view") == [0.0, 15.0, 30.0]


def test_missing_head_is_fetched(env, capsys, tmp_path: Path) -> None:
    repo, fake, _clock, pr_ready = env
    other = tmp_path / "other"
    subprocess.run(["git", "clone", "-q", "-b", BRANCH, str(repo.origin), str(other)], check=True, capture_output=True)
    pr_head = repo.commit("pushed-elsewhere.txt", cwd=other)
    repo.git("push", "-q", "origin", BRANCH, cwd=other)
    assert subprocess.run(["git", "cat-file", "-e", f"{pr_head}^{{commit}}"], cwd=repo.work).returncode != 0
    fake.views = [ok(fake.view(headRefOid=pr_head))]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo))
    assert (rc, out["status"]) == (0, "ready")
    assert out["head_sha"] == pr_head
    assert ["git", "-C", str(repo.work), "fetch", "origin", pr_head] in fake.git_calls


def test_head_still_missing_is_a_failed_read(env, capsys) -> None:
    repo, fake, _clock, pr_ready = env
    fake.views = [ok(fake.view(headRefOid="1234567890123456789012345678901234567890"))]
    rc, out = run_main(capsys, pr_ready, *ready_args(repo))
    assert (rc, out["status"]) == (3, "error")
    assert "1234567890123456789012345678901234567890" in out["detail"]


def test_git_status_failure_is_a_failed_read(env, capsys, monkeypatch) -> None:
    repo, fake, _clock, pr_ready = env
    original = fake.__call__

    def broken(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:1] == ["git"] and "status" in cmd:
            return subprocess.CompletedProcess(cmd, 128, "", "fatal: index file corrupt")
        return original(cmd, **kwargs)

    import utils  # type: ignore[import-not-found]

    monkeypatch.setattr(utils, "run", broken)
    rc, out = run_main(capsys, pr_ready, *ready_args(repo))
    assert (rc, out["status"]) == (3, "error")
    assert "git status" in out["detail"]


@pytest.mark.parametrize(
    ("command", "rc", "stdout"),
    [("merge-base", 128, ""), ("rev-list", 128, ""), ("rev-list", 0, "not a number")],
    ids=["merge-base-error", "rev-list-error", "rev-list-garbage"],
)
def test_ancestry_failure_is_a_failed_read(env, capsys, monkeypatch, command: str, rc: int, stdout: str) -> None:
    repo, fake, _clock, pr_ready = env
    pr_head = repo.head()
    repo.commit("local.txt")
    fake.views = [ok(fake.view(headRefOid=pr_head))]
    original = fake.__call__

    def broken(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:1] == ["git"] and command in cmd:
            return subprocess.CompletedProcess(cmd, rc, stdout, "fatal: broken")
        return original(cmd, **kwargs)

    import utils  # type: ignore[import-not-found]

    monkeypatch.setattr(utils, "run", broken)
    code, out = run_main(capsys, pr_ready, *ready_args(repo))
    assert (code, out["status"]) == (3, "error")
    assert command in out["detail"]


@pytest.mark.parametrize(
    "case",
    [
        "missing-pr",
        "zero-pr",
        "bad-pr",
        "negative-wait",
        "missing-work-dir",
        "work-dir-absent",
        "outside-git",
        "git-dir",
    ],
)
def test_bad_arguments_are_errors(env, capsys, tmp_path: Path, case: str) -> None:
    repo, fake, clock, pr_ready = env
    outside = tmp_path / "plain"
    outside.mkdir()
    work = str(repo.work)
    args = {
        "missing-pr": ["--work-dir", work],
        "zero-pr": ["--pr", "0", "--work-dir", work],
        "bad-pr": ["--pr", "abc", "--work-dir", work],
        "negative-wait": ["--pr", str(PR), "--work-dir", work, "--wait", "-1"],
        "missing-work-dir": ["--pr", str(PR)],
        "work-dir-absent": ["--pr", str(PR), "--work-dir", str(tmp_path / "nope")],
        "outside-git": ["--pr", str(PR), "--work-dir", str(outside)],
        "git-dir": ["--pr", str(PR), "--work-dir", str(repo.work / ".git")],
    }[case]
    rc, out = run_main(capsys, pr_ready, *args)
    assert rc == 3
    assert out["status"] == "error"
    assert out["head_sha"] is None
    # At once: no wait, no gh call.
    assert clock.sleeps == []
    assert fake.gh_calls == []


def test_unexpected_exception_is_error(env, capsys, monkeypatch) -> None:
    repo, _fake, _clock, pr_ready = env

    def boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("unexpected")

    monkeypatch.setattr(pr_ready, "run_gh", boom)
    rc, out = run_main(capsys, pr_ready, *ready_args(repo))
    assert (rc, out["status"]) == (3, "error")
    assert "unexpected" in out["detail"]
    assert out["pr"] == PR


def test_exit_codes() -> None:
    import pr_ready  # type: ignore[import-not-found]

    assert pr_ready.EXIT_CODES == {"ready": 0, "failed": 1, "blocked": 2, "error": 3, "pending": 4}


def test_script_runs_as_a_command(repo: Repo) -> None:
    """``python SPHarness/scripts/pr_ready.py`` prints the JSON verdict (bad arguments: no gh needed)."""
    script = HARNESS_SCRIPTS / "pr_ready.py"
    result = subprocess.run(
        [sys.executable, str(script), "--pr", "-3", "--work-dir", str(repo.work)], capture_output=True, text=True
    )
    assert result.returncode == 3
    assert json.loads(result.stdout)["status"] == "error"

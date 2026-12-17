"""Real-git tests for ``SPHarness/scripts/worktree-setup.sh``.

The ``<prefix>_<N>`` task path: a branch cut from ``origin/<base>``, published
with an upstream; a re-run is a no-op. The script links and copies nothing
of the main checkout but the harness's environment: a project's own
worktree step, given as its fourth argument, does.

The fixture is the sample project (``SPHarness/tests/_sample.py``: a bare ``origin``
on the base ``trunk`` plus its clone, with an isolated git config) holding a
copy of the script; the branches are the sample's names. The script runs
under ``/bin/bash`` when it exists (macOS bash 3.2), else ``bash``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import pytest

from SPHarness.tests._gitrepo import Repo, make_repo
from SPHarness.tests._sample import (
    SAMPLE_BASE,
    SAMPLE_IDENTITY,
    SAMPLE_NAMES,
    SAMPLE_PAGES,
    SAMPLE_PATHS,
    SAMPLE_PREFIX,
    SAMPLE_PRODUCT,
    HarnessOrigin,
    make_submodule,
    write_files,
)
from SPHarness.tests.conftest import write_brick

BRANCH = SAMPLE_NAMES.branch(42)
OTHER_BRANCH = SAMPLE_NAMES.branch(43)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Repo]:
    yield make_repo(tmp_path, monkeypatch)


def test_the_repository_is_the_sample(repo: Repo) -> None:
    """Origin on the sample's base; the clone tracks the sample's files, the script and
    ``.gitignore``, and nothing else; the author is the sample's."""
    assert repo.git("symbolic-ref", "HEAD", cwd=repo.origin).stdout.strip() == f"refs/heads/{SAMPLE_BASE}"
    assert repo.git("branch", "--show-current").stdout.strip() == SAMPLE_BASE
    tracked = set(repo.git("ls-files").stdout.splitlines())
    assert tracked == {
        ".sph/settings.json",
        f"{SAMPLE_PRODUCT}/__init__.py",
        "README.md",
        *SAMPLE_PAGES,
        "SPHarness/scripts/worktree-setup.sh",
        ".gitignore",
    }
    assert (repo.clone / ".gitignore").read_text(encoding="utf-8") == (
        "venv\nvenv/\nconfig/\n.mypy_cache/\n.testmondata\n__pycache__/\n"
    )
    assert json.loads((repo.clone / ".sph" / "settings.json").read_text(encoding="utf-8"))["project_prefix"] == (
        SAMPLE_PREFIX
    )
    assert repo.git("config", "user.name").stdout.strip() == SAMPLE_IDENTITY[0]
    assert repo.git("status", "--porcelain").stdout == ""
    assert repo.git("rev-parse", "HEAD").stdout.strip() == repo.git("rev-parse", f"origin/{SAMPLE_BASE}").stdout.strip()


def assert_not_seeded(repo: Repo, wt: Path) -> None:
    """With no step, the worktree holds none of the main checkout's untracked items, though the main
    checkout holds them."""
    for item in ("venv", "config/secrets.yaml", ".mypy_cache", ".testmondata"):
        assert (repo.clone / item).exists()
        assert not (wt / item).exists()
        assert not (wt / item).is_symlink()
    assert not (wt / "config").exists()


def test_no_step_links_no_untracked_package(repo: Repo) -> None:
    """An untracked package of the main checkout's package directory is not linked
    into the worktree without a step."""
    packages = Path(SAMPLE_PATHS["shipped"][0])
    (repo.clone / packages / "other").mkdir(parents=True)
    (repo.clone / packages / "other" / "__init__.py").write_text("")
    res = repo.setup(BRANCH)
    assert res.returncode == 0, res.stdout + res.stderr
    wt = repo.worktrees / BRANCH
    assert (wt / packages / "__init__.py").is_file()
    assert not (wt / packages / "other").exists()
    assert not (wt / packages / "other").is_symlink()
    assert_not_seeded(repo, wt)


def upstream(repo: Repo, cwd: Path) -> str:
    res = repo.git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}", cwd=cwd, check=False)
    return res.stdout.strip() if res.returncode == 0 else ""


def origin_heads(repo: Repo) -> set[str]:
    out = repo.git("ls-remote", "--heads", str(repo.origin)).stdout
    return {line.split()[1].removeprefix("refs/heads/") for line in out.splitlines()}


def test_task_mode(repo: Repo) -> None:
    res = repo.setup(BRANCH)
    assert res.returncode == 0, res.stdout + res.stderr
    wt = repo.worktrees / BRANCH
    assert repo.git("rev-parse", "--abbrev-ref", "HEAD", cwd=wt).stdout.strip() == BRANCH
    assert upstream(repo, wt) == f"origin/{BRANCH}"
    assert BRANCH in origin_heads(repo)
    assert_not_seeded(repo, wt)

    again = repo.setup(BRANCH)
    assert again.returncode == 0
    assert "already set up" in again.stdout
    import setup_task  # SPHarness/scripts is on sys.path only through the autouse fixture

    # setup_task.py reads this line to keep the recorded sessions.
    assert setup_task._worktree_kept(again.stdout, BRANCH)


def test_a_partial_worktree_is_reported_rebuilt(repo: Repo) -> None:
    """setup_task.py reads the recovery line of a rebuilt tracked worktree."""
    import setup_task  # SPHarness/scripts is on sys.path only through the autouse fixture

    assert repo.setup(BRANCH).returncode == 0
    wt = repo.worktrees / BRANCH
    repo.git("branch", "--unset-upstream", cwd=wt)
    again = repo.setup(BRANCH)
    assert again.returncode == 0, again.stdout + again.stderr
    assert setup_task._worktree_rebuilt(again.stdout)
    assert not setup_task._worktree_kept(again.stdout, BRANCH)


def test_a_locked_partial_worktree_is_not_reported_rebuilt(repo: Repo) -> None:
    """A locked worktree survives the failed `git worktree remove --force`, so it was not rebuilt."""
    import setup_task  # SPHarness/scripts is on sys.path only through the autouse fixture

    assert repo.setup(BRANCH).returncode == 0
    wt = repo.worktrees / BRANCH
    repo.git("branch", "--unset-upstream", cwd=wt)
    repo.git("worktree", "lock", str(wt))
    again = repo.setup(BRANCH)
    assert again.returncode != 0, again.stdout + again.stderr
    assert setup_task._RECOVERY_LINES[0] in setup_task._lines(again.stdout)
    assert str(wt) in repo.git("worktree", "list", "--porcelain").stdout
    assert not setup_task._worktree_rebuilt(again.stdout)


def test_a_stale_directory_is_reported_rebuilt(repo: Repo) -> None:
    """setup_task.py reads the recovery line of a directory that is not a worktree."""
    import setup_task  # SPHarness/scripts is on sys.path only through the autouse fixture

    (repo.worktrees / BRANCH).mkdir(parents=True)
    res = repo.setup(BRANCH)
    assert res.returncode == 0, res.stdout + res.stderr
    assert setup_task._worktree_rebuilt(res.stdout)
    assert not setup_task._worktree_kept(res.stdout, BRANCH)


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["x"],
        [BRANCH],
        [BRANCH, "<dir>"],
        [BRANCH, "<dir>", SAMPLE_BASE, "x"],
        ["x", "<dir>", SAMPLE_BASE],
        [BRANCH, "relative/dir", SAMPLE_BASE],
        ["42", "<dir>", SAMPLE_BASE],
        [f"{SAMPLE_PREFIX}-42", "<dir>", SAMPLE_BASE],
        [f"{SAMPLE_PREFIX}_", "<dir>", SAMPLE_BASE],
        ["_42", "<dir>", SAMPLE_BASE],
        [f"{BRANCH}x", "<dir>", SAMPLE_BASE],
        [f"4{BRANCH}", "<dir>", SAMPLE_BASE],
        [f"{SAMPLE_PREFIX}_4 2", "<dir>", SAMPLE_BASE],
        [BRANCH, "<dir>", "a..b"],
        [BRANCH, "<dir>", "-x"],
        [BRANCH, "<dir>", "@{-1}"],
        [BRANCH, "<dir>", ""],
    ],
)
def test_usage_errors(repo: Repo, args: list[str]) -> None:
    """The first argument is a task branch, the directory a required absolute
    path, the base a branch name; nothing is created on a usage error."""
    given = repo.root / "given"
    res = repo.run(*[str(given) if arg == "<dir>" else arg for arg in args])
    assert res.returncode == 1, res.stdout + res.stderr
    if "relative/dir" not in args:  # a good directory: the count, the branch or the base is what is refused
        assert res.stdout.startswith("Usage: "), res.stdout
        assert "<base>" in res.stdout
    assert not repo.worktrees.exists()
    assert not given.exists()
    assert not (repo.clone / "relative").exists()
    assert repo.git("worktree", "list", "--porcelain").stdout.count("worktree ") == 1


def test_worktree_in_a_given_directory(repo: Repo) -> None:
    """A directory outside the repository at another depth, and an ignored one inside it."""
    outside = repo.root / "a" / "b" / "c"
    res = repo.setup(BRANCH, outside)
    assert res.returncode == 0, res.stdout + res.stderr
    wt = outside / BRANCH
    assert repo.git("rev-parse", "--abbrev-ref", "HEAD", cwd=wt).stdout.strip() == BRANCH
    assert upstream(repo, wt) == f"origin/{BRANCH}"
    assert_not_seeded(repo, wt)
    assert not repo.worktrees.exists()

    again = repo.setup(BRANCH, f"{outside}//")
    assert again.returncode == 0, again.stdout + again.stderr
    assert "already set up" in again.stdout

    (repo.clone / ".git" / "info").mkdir(exist_ok=True)
    (repo.clone / ".git" / "info" / "exclude").write_text("/.worktrees/\n")
    inside = repo.clone / ".worktrees"
    res = repo.setup(OTHER_BRANCH, inside)
    assert res.returncode == 0, res.stdout + res.stderr
    assert_not_seeded(repo, inside / OTHER_BRANCH)
    assert repo.git("status", "--porcelain").stdout == ""


# ---------------------------------------------------------------------------
# A worktree git still lists but whose directory was deleted
# ---------------------------------------------------------------------------


def _listed(repo: Repo, branch: str) -> list[str]:
    """The paths git lists, in porcelain form, for a worktree on ``branch``."""
    paths = []
    for block in repo.git("worktree", "list", "--porcelain").stdout.split("\n\n"):
        lines = block.splitlines()
        if f"branch refs/heads/{branch}" in lines:
            paths.append(lines[0].removeprefix("worktree "))
    return paths


def _commit(repo: Repo, wt: Path, name: str) -> str:
    (wt / name).write_text(f"{name}\n")
    repo.git("add", name, cwd=wt)
    repo.git("commit", "-q", "-m", name, cwd=wt)
    return repo.git("rev-parse", "HEAD", cwd=wt).stdout.strip()


@pytest.mark.parametrize("branch", [BRANCH, "XY_42"])
def test_a_deleted_worktree_is_rebuilt(repo: Repo, branch: str) -> None:
    """The directory removed by hand, no prune: a re-run rebuilds the worktree."""
    assert repo.setup(branch).returncode == 0
    wt = repo.worktrees / branch
    shutil.rmtree(wt)
    res = repo.setup(branch)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "is listed by git but its directory is gone." in res.stdout
    assert repo.git("rev-parse", "--abbrev-ref", "HEAD", cwd=wt).stdout.strip() == branch
    assert upstream(repo, wt) == f"origin/{branch}"
    assert_not_seeded(repo, wt)
    assert len(_listed(repo, branch)) == 1


def test_a_deleted_worktree_is_rebuilt_elsewhere(repo: Repo) -> None:
    """The whole old directory A deleted, the re-run given B: the worktree is in B, A is gone."""
    a, b = repo.root / "A", repo.root / "B"
    assert repo.setup(BRANCH, a).returncode == 0
    shutil.rmtree(a)
    res = repo.setup(BRANCH, b)
    assert res.returncode == 0, res.stdout + res.stderr
    wt = b / BRANCH
    assert repo.git("rev-parse", "--abbrev-ref", "HEAD", cwd=wt).stdout.strip() == BRANCH
    assert upstream(repo, wt) == f"origin/{BRANCH}"
    assert _listed(repo, BRANCH) == [str(wt)]
    assert str(a) not in repo.git("worktree", "list", "--porcelain").stdout
    assert not a.exists()


@pytest.mark.parametrize("reason", [None, "on an external volume"])
def test_a_deleted_locked_worktree_is_refused(repo: Repo, reason: str | None) -> None:
    """A locked registration is never removed: exit 1 with the unlock hint."""
    assert repo.setup(BRANCH).returncode == 0
    wt = repo.worktrees / BRANCH
    repo.git("worktree", "lock", *(["--reason", reason] if reason else []), str(wt))
    (listed,) = _listed(repo, BRANCH)
    shutil.rmtree(wt)
    res = repo.setup(BRANCH)
    assert res.returncode == 1, res.stdout + res.stderr
    assert f"  git worktree unlock {listed}" in res.stderr.splitlines()
    assert _listed(repo, BRANCH) == [listed]


@pytest.mark.parametrize("case", ["ahead", "stale-directory", "diverged"])
def test_a_deleted_worktree_keeps_local_commits(repo: Repo, case: str) -> None:
    """The local branch survives the deleted directory; its commits are never reset away."""
    a, b = repo.root / "A", repo.root / "B"
    assert repo.setup(BRANCH, a).returncode == 0
    old = a / BRANCH
    base = repo.git("rev-parse", "HEAD", cwd=old).stdout.strip()
    if case == "diverged":
        tree = repo.git("rev-parse", f"{base}^{{tree}}").stdout.strip()
        other = repo.git("commit-tree", tree, "-p", base, "-m", "elsewhere").stdout.strip()
        repo.git("push", "-q", "origin", f"{other}:refs/heads/{BRANCH}")
    tip = _commit(repo, old, "local.txt")
    shutil.rmtree(old)
    target = a
    if case == "stale-directory":
        target = b
        (b / BRANCH).mkdir(parents=True)
    res = repo.setup(BRANCH, target)
    assert repo.git("rev-parse", f"refs/heads/{BRANCH}").stdout.strip() == tip
    if case == "diverged":
        assert res.returncode == 1, res.stdout + res.stderr
        assert "has commits not in local" in res.stdout
        return
    assert res.returncode == 0, res.stdout + res.stderr
    wt = target / BRANCH
    assert repo.git("rev-parse", "HEAD", cwd=wt).stdout.strip() == tip
    assert repo.git("ls-remote", "--heads", str(repo.origin), BRANCH).stdout.split()[0] == tip
    assert "resetting local" not in res.stdout


def test_every_deleted_registration_of_the_branch_is_removed(repo: Repo) -> None:
    """Two registrations on the branch (a `git worktree add -f` by hand), both deleted: each one is
    removed, the worktree rebuilt."""
    a, c = repo.root / "A", repo.root / "C"
    assert repo.setup(BRANCH, a).returncode == 0
    shutil.rmtree(a / BRANCH)
    repo.git("worktree", "add", "-q", "-f", str(c / BRANCH), BRANCH)
    assert len(_listed(repo, BRANCH)) == 2
    shutil.rmtree(c / BRANCH)
    res = repo.setup(BRANCH, a)
    assert res.returncode == 0, res.stdout + res.stderr
    assert _listed(repo, BRANCH) == [str(a / BRANCH)]
    assert "git worktree unlock" not in res.stderr


@pytest.mark.parametrize("elsewhere", [False, True])
def test_a_recreated_directory_holding_only_clutter_is_rebuilt(repo: Repo, elsewhere: bool) -> None:
    """The directory deleted, then recreated without its `.git` holding only tool clutter: the
    registration is removed and the worktree rebuilt, in the same directory or in another one."""
    a, b = repo.root / "A", repo.root / "B"
    assert repo.setup(BRANCH, a).returncode == 0
    old = a / BRANCH
    shutil.rmtree(old)
    (old / "__pycache__").mkdir(parents=True)
    (old / ".DS_Store").write_text("")
    target = b if elsewhere else a
    res = repo.setup(BRANCH, target)
    assert res.returncode == 0, res.stdout + res.stderr
    assert _listed(repo, BRANCH) == [str(target / BRANCH)]
    assert repo.git("rev-parse", "--abbrev-ref", "HEAD", cwd=target / BRANCH).stdout.strip() == BRANCH
    if elsewhere:
        assert not old.exists()


@pytest.mark.parametrize("case", ["files", "a-file", "locked", "dotfile", "many"])
def test_a_recreated_directory_holding_files_is_refused(repo: Repo, case: str) -> None:
    """The path recreated without its `.git` holds files, is not a directory, or its registration is
    locked: exit 1 with the reason, nothing touched. A user dotfile (`.envrc`) is not clutter there.
    A directory with many entries is refused with its message, not killed by SIGPIPE."""
    assert repo.setup(BRANCH).returncode == 0
    old = repo.worktrees / BRANCH
    (listed,) = _listed(repo, BRANCH)
    if case == "locked":
        repo.git("worktree", "lock", str(old))
    shutil.rmtree(old)
    if case == "a-file":
        old.write_text("keep me\n")
        kept = old
    elif case == "dotfile":
        old.mkdir(parents=True)
        kept = old / ".envrc"
        kept.write_text("keep me\n")
    elif case == "many":
        old.mkdir(parents=True)
        for i in range(3000):
            (old / f"note-{i:04d}-{'x' * 40}.md").write_text("")
        kept = old / "keep.md"
        kept.write_text("keep me\n")
    else:
        (old / ".claude").mkdir(parents=True)
        kept = old / ".claude" / "notes.md"
        kept.write_text("keep me\n")
    res = repo.setup(BRANCH)
    assert res.returncode == 1, res.stdout + res.stderr
    expected = {
        "files": f"  {listed}/.claude",
        "a-file": "  (not a readable directory)",
        "locked": f"  git worktree unlock {listed}",
        "dotfile": f"  {listed}/.envrc",
        "many": f"Move these files out of {listed}, remove the directory, and re-run the setup.",
    }[case]
    assert expected in res.stderr.splitlines(), res.stderr
    assert kept.read_text() == "keep me\n"
    assert _listed(repo, BRANCH) == [listed]


def test_a_moved_worktree_is_repaired_not_rebuilt(repo: Repo) -> None:
    """A worktree moved by hand into the directory given is relinked with `git worktree repair`;
    its ignored files survive."""
    a, b = repo.root / "A", repo.root / "B"
    assert repo.setup(BRANCH, a).returncode == 0
    (a / BRANCH / "config").mkdir()
    (a / BRANCH / "config" / "local.yaml").write_text("mine\n")  # ignored: config/
    b.mkdir()
    (a / BRANCH).rename(b / BRANCH)
    res = repo.setup(BRANCH, b)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "already set up" in res.stdout
    assert (b / BRANCH / "config" / "local.yaml").read_text() == "mine\n"
    assert _listed(repo, BRANCH) == [str(b / BRANCH)]


def test_an_unreadable_worktree_is_not_taken_for_a_deleted_one(repo: Repo) -> None:
    """A listed worktree that cannot be read stops the setup on its permissions; nothing is removed."""
    if os.geteuid() == 0:
        pytest.skip("root reads any directory")
    assert repo.setup(BRANCH).returncode == 0
    wt = repo.worktrees / BRANCH
    (listed,) = _listed(repo, BRANCH)
    wt.chmod(0)
    try:
        res = repo.setup(BRANCH)
    finally:
        wt.chmod(0o755)
    assert res.returncode == 1, res.stdout + res.stderr
    assert f"Error: worktree {listed} is listed by git but cannot be read." in res.stderr.splitlines(), res.stderr
    assert "Move these files" not in res.stderr
    assert _listed(repo, BRANCH) == [listed]
    assert (wt / ".git").exists()


@pytest.mark.parametrize("deeper", [False, True])
def test_a_moved_worktree_with_relative_paths_is_repaired(repo: Repo, deeper: bool) -> None:
    """With `worktree.useRelativePaths` (git 2.48+) the `.git` file and the registration hold
    relative paths; the moved worktree is still recognised and repaired. Moved to another depth, its
    relative `gitdir:` no longer resolves, and its registration is found by name, as `git worktree repair` does."""
    repo.git("config", "worktree.useRelativePaths", "true")
    a, b = repo.root / "A", repo.root / ("B/sub" if deeper else "B")
    assert repo.setup(BRANCH, a).returncode == 0
    gitfile = (a / BRANCH / ".git").read_text()
    if "gitdir: /" in gitfile:
        pytest.skip("git older than 2.48 writes absolute paths")
    (a / BRANCH / "config").mkdir()
    (a / BRANCH / "config" / "local.yaml").write_text("mine\n")
    b.mkdir(parents=True)
    (a / BRANCH).rename(b / BRANCH)
    res = repo.setup(BRANCH, b)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "was moved here by hand" in res.stdout
    assert (b / BRANCH / "config" / "local.yaml").read_text() == "mine\n"
    assert _listed(repo, BRANCH) == [str(b / BRANCH)]


def test_a_failed_content_check_removes_nothing(repo: Repo) -> None:
    """The content check before `rm -rf` fails closed: a `find` that fails (not a SIGPIPE) stops the
    setup with a message, and the recreated directory is left as it is."""
    assert repo.setup(BRANCH).returncode == 0
    old = repo.worktrees / BRANCH
    (listed,) = _listed(repo, BRANCH)
    shutil.rmtree(old)
    (old / "__pycache__").mkdir(parents=True)
    shim = repo.root / "shim"
    shim.mkdir()
    (shim / "find").write_text("#!/bin/sh\nexit 1\n")
    (shim / "find").chmod(0o755)
    repo.env = {**repo.env, "PATH": f"{shim}:{repo.env['PATH']}"}
    res = repo.setup(BRANCH)
    assert res.returncode == 1, res.stdout + res.stderr
    assert f"Error: could not list the content of {listed}." in res.stderr.splitlines(), res.stderr
    assert (old / "__pycache__").is_dir()
    assert _listed(repo, BRANCH) == [listed]


# --------------------------------------------------------------------------- #
# The task's base
# --------------------------------------------------------------------------- #


def test_a_new_branch_starts_from_the_base(repo: Repo) -> None:
    """A new branch is cut from ``origin/<base>``, which no local branch needs to hold."""
    (repo.clone / "INTEGRATION.md").write_text("on integration\n")
    repo.git("checkout", "-q", "-b", "integration")
    repo.git("add", "-A")
    repo.git("commit", "-q", "-m", "integration")
    repo.git("push", "-q", "origin", "integration")
    repo.git("checkout", "-q", SAMPLE_BASE)
    repo.git("branch", "-q", "-D", "integration")
    res = repo.setup(BRANCH, base="integration")
    assert res.returncode == 0, res.stdout + res.stderr
    wt = repo.worktrees / BRANCH
    assert (wt / "INTEGRATION.md").exists()
    tip = repo.git("rev-parse", "origin/integration").stdout.strip()
    assert repo.git("merge-base", "HEAD", "origin/integration", cwd=wt).stdout.strip() == tip
    assert upstream(repo, wt) == f"origin/{BRANCH}"


def test_the_divergence_warning_names_the_base(repo: Repo) -> None:
    """An existing branch is compared with ``origin/<base>``."""
    repo.git("push", "-q", "origin", f"{SAMPLE_BASE}:integration")
    repo.git("checkout", "-q", "-b", BRANCH)
    (repo.clone / "X.md").write_text("x\n")
    repo.git("add", "-A")
    repo.git("commit", "-q", "-m", "x")
    repo.git("checkout", "-q", SAMPLE_BASE)
    (repo.clone / "Y.md").write_text("y\n")
    repo.git("checkout", "-q", "-b", "other")
    repo.git("add", "-A")
    repo.git("commit", "-q", "-m", "y")
    repo.git("push", "-q", "origin", "other:integration", "--force")
    repo.git("checkout", "-q", SAMPLE_BASE)
    res = repo.setup(BRANCH, base="integration")
    assert res.returncode == 0, res.stdout + res.stderr
    assert f"Warning: Branch {BRANCH} has diverged from origin/integration." in res.stdout


def test_no_warning_on_a_branch_that_holds_its_base(repo: Repo) -> None:
    repo.git("branch", BRANCH)
    res = repo.setup(BRANCH)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "diverged" not in res.stdout


def test_no_warning_on_a_branch_with_work_on_an_up_to_date_base(repo: Repo) -> None:
    """A branch holding its own commits on top of its base has not diverged."""
    repo.git("checkout", "-q", "-b", BRANCH)
    (repo.clone / "STORY.md").write_text("story\n")
    repo.git("add", "-A")
    repo.git("commit", "-q", "-m", "story")
    repo.git("checkout", "-q", SAMPLE_BASE)
    res = repo.setup(BRANCH)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "diverged" not in res.stdout


# --------------------------------------------------------------------------- #
# The project's worktree brick
# --------------------------------------------------------------------------- #


def _recording_step(repo: Repo, status: int = 0, extra: str = "") -> tuple[Path, Path]:
    """The main checkout's brick ``worktree.sh``, neither tracked nor executable: it appends to its log its directory, its arguments and the task
    branches origin holds when it runs, runs ``extra``, prints a line on each stream, and exits ``status``."""
    log = repo.root / "step.log"
    body = (
        f'printf "%s|%s|%s|%s\\n" "$PWD" "$1" "$2" "$(git ls-remote --heads origin | wc -l | tr -d " ")" >> "{log}"\n'
        f"{extra}\n"
        "echo 'the step says out'\n"
        "echo 'the step says err' >&2\n"
        f"exit {status}"
    )
    return write_brick(repo.clone, "worktree.sh", body), log


def _runs(log: Path) -> list[list[str]]:
    return [line.split("|") for line in log.read_text().splitlines()] if log.exists() else []


def test_the_step_runs_once_in_the_worktree_before_the_push(repo: Repo) -> None:
    """Once, with the main checkout and the worktree, in the worktree, before the push; its output on the
    script's stderr."""
    _, log = _recording_step(repo)
    res = repo.setup(BRANCH)
    assert res.returncode == 0, res.stdout + res.stderr
    wt = repo.worktrees / BRANCH
    main_dir = repo.git("worktree", "list", "--porcelain").stdout.splitlines()[0].removeprefix("worktree ")
    ((cwd, given_main, given_wt, heads),) = _runs(log)
    assert Path(cwd).resolve() == wt.resolve()
    assert given_main == main_dir
    assert given_wt == str(wt)
    assert heads == "1"  # the base alone: the task branch is pushed after the step
    assert BRANCH in origin_heads(repo)
    for line in ("the step says out", "the step says err"):
        assert line in res.stderr.splitlines()
        assert line not in res.stdout
    assert res.stdout.splitlines()[-1] == f"To start working: cd {wt}"


def test_the_step_does_not_run_on_a_worktree_already_set_up(repo: Repo) -> None:
    _, log = _recording_step(repo)
    assert repo.setup(BRANCH).returncode == 0
    again = repo.setup(BRANCH)
    assert again.returncode == 0, again.stdout + again.stderr
    assert "already set up" in again.stdout
    assert len(_runs(log)) == 1


@pytest.mark.parametrize("case", ["new-branch", "tracked-branch", "unignored-file"])
def test_a_failing_step_fails_the_setup_and_the_next_one_runs_it_again(repo: Repo, case: str) -> None:
    """Exit 1, the error line on stderr, nothing pushed, the worktree removed and its branch kept; the
    next setup creates the worktree again and runs the step. On a branch that already tracks
    ``origin/<branch>``, which the early return would otherwise keep; after a step that wrote a file git
    does not ignore, which the cleanliness check would otherwise refuse."""
    wt = repo.worktrees / BRANCH
    _, log = _recording_step(repo)
    if case == "tracked-branch":
        assert repo.setup(BRANCH).returncode == 0
        shutil.rmtree(wt)
    extra = 'touch "$2/generated.txt"' if case == "unignored-file" else ""
    failing, _ = _recording_step(repo, status=3, extra=extra)
    tip = repo.git("rev-parse", BRANCH, check=False).stdout.strip()
    res = repo.setup(BRANCH)
    assert res.returncode == 1, res.stdout + res.stderr
    assert f"Error: the project's worktree step failed (exit 3): {failing}" in res.stderr.splitlines()
    assert "the step says out" in res.stderr.splitlines()
    assert (BRANCH in origin_heads(repo)) is (case == "tracked-branch")
    assert not wt.exists()
    assert _listed(repo, BRANCH) == []
    if case == "tracked-branch":
        assert repo.git("rev-parse", BRANCH).stdout.strip() == tip

    runs = len(_runs(log))
    _recording_step(repo)
    again = repo.setup(BRANCH)
    assert again.returncode == 0, again.stdout + again.stderr
    assert "already set up" not in again.stdout
    assert len(_runs(log)) == runs + 1
    assert not (wt / "generated.txt").exists()
    assert BRANCH in origin_heads(repo)
    assert upstream(repo, wt) == f"origin/{BRANCH}"


def test_a_worktree_the_failed_step_cannot_remove_is_said(repo: Repo) -> None:
    """When the worktree a failed step leaves cannot be removed (here a step that locks it), the script says so
    on stderr and still exits 1."""
    failing, _ = _recording_step(repo, status=3, extra='git -C "$2" worktree lock "$2"')
    res = repo.setup(BRANCH)
    assert res.returncode == 1, res.stdout + res.stderr
    wt = repo.worktrees / BRANCH
    assert f"Warning: could not remove the worktree {wt}; remove it before the next setup:" in res.stderr
    assert f"Error: the project's worktree step failed (exit 3): {failing}" in res.stderr.splitlines()


def test_a_brick_that_is_no_file_fails_the_setup(repo: Repo) -> None:
    """A dangling link is no "nothing to do": the project meant to have one."""
    brick = repo.clone / "scripts" / "project" / "worktree.sh"
    brick.parent.mkdir(parents=True)
    brick.symlink_to(repo.root / "nowhere")
    res = repo.setup(BRANCH)
    assert res.returncode == 1, res.stdout + res.stderr
    assert f"step failed (exit 127): {brick}" in res.stderr


def test_a_fourth_argument_is_a_usage_error(repo: Repo) -> None:
    """The script finds the brick by itself."""
    res = repo.run(BRANCH, str(repo.worktrees), SAMPLE_BASE, "scripts/step.sh")
    assert res.returncode == 1, res.stdout + res.stderr
    assert res.stdout.startswith("Usage: ") and res.stdout.rstrip().endswith("<branch> <worktrees_dir> <base>")
    assert not repo.worktrees.exists()


# --------------------------------------------------------------------------- #
# The harness's environment is linked, before the project's step
# --------------------------------------------------------------------------- #


def test_the_harness_environment_is_linked_before_the_step(repo: Repo) -> None:
    """The worktree's ``.sph/venv`` is a link to the main checkout's, made before the step runs; said on
    stderr."""
    venv = repo.clone / ".sph" / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").write_text("#!/bin/sh\nexit 0\n")
    _, log = _recording_step(repo, extra='test -L "$2/.sph/venv" || exit 9')
    res = repo.setup(BRANCH)
    assert res.returncode == 0, res.stdout + res.stderr
    link = repo.worktrees / BRANCH / ".sph" / "venv"
    assert link.is_symlink() and link.resolve() == venv.resolve()
    assert len(_runs(log)) == 1
    assert f"Linked the harness's environment: {link} -> {venv}" in res.stderr.splitlines()
    assert repo.git("status", "--porcelain", cwd=repo.worktrees / BRANCH).stdout == ""


def test_without_the_harness_environment_the_setup_says_so_and_succeeds(repo: Repo) -> None:
    res = repo.setup(BRANCH)
    assert res.returncode == 0, res.stdout + res.stderr
    wt = repo.worktrees / BRANCH
    assert not os.path.lexists(wt / ".sph" / "venv")
    python = repo.clone / ".sph" / "venv" / "bin" / "python"
    message = f"the harness's environment is missing: {python} — run: python3 SPHarness/scripts/harness_env.py --setup"
    assert message in res.stderr.splitlines()


# --------------------------------------------------------------------------- #
# The harness as a submodule
# --------------------------------------------------------------------------- #

SUBMODULE_COMMAND = "git submodule update --init SPHarness"


@pytest.fixture
def harness(repo: Repo) -> HarnessOrigin:
    """``repo``, its ``SPHarness/`` made a submodule that holds a file ``version``."""
    (repo.clone / "SPHarness" / "version").write_text("1\n", encoding="utf-8")
    return make_submodule(repo.root, repo.main)


def _version(tree: Path) -> str:
    return (tree / "SPHarness" / "version").read_text(encoding="utf-8")


def _record_version(harness: HarnessOrigin, branch: str, version: str) -> None:
    """``branch`` of origin records a new version of the harness, pushed from another checkout."""
    harness.recorded_elsewhere(harness.version({"version": f"{version}\n"}), branch=branch)


def _seen_by_the_brick(repo: Repo) -> Path:
    """The brick logs the version of the harness that its worktree holds when it runs."""
    log = repo.root / "seen"
    write_brick(repo.clone, "worktree.sh", f'cat "$2/SPHarness/version" >>"{log}"')
    return log


def test_a_submodule_is_filled_before_the_step(repo: Repo, harness: HarnessOrigin) -> None:
    """At the commit that the branch records, not the one of the main checkout, which is behind."""
    _record_version(harness, SAMPLE_BASE, "2")
    seen = _seen_by_the_brick(repo)
    res = repo.setup(BRANCH)
    assert res.returncode == 0, res.stdout + res.stderr
    wt = repo.worktrees / BRANCH
    assert (_version(wt), seen.read_text(encoding="utf-8"), _version(repo.clone)) == ("2\n", "2\n", "1\n")
    assert repo.git("status", "--porcelain", cwd=wt).stdout == ""
    assert "already set up" in repo.setup(BRANCH).stdout


def test_a_rebuilt_worktree_reset_to_its_origin_branch_has_its_version(repo: Repo, harness: HarnessOrigin) -> None:
    """The local branch is behind origin's: the reset records another commit than the one filled first."""
    assert repo.setup(BRANCH).returncode == 0
    wt = repo.worktrees / BRANCH
    _record_version(harness, BRANCH, "2")
    repo.git("branch", "--unset-upstream", cwd=wt)  # a partial state: the next setup rebuilds it
    res = repo.setup(BRANCH)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "Worktree was rebuilt; resetting local" in res.stdout
    assert _version(wt) == "2\n"
    assert repo.git("status", "--porcelain", cwd=wt).stdout == ""


@pytest.mark.parametrize("partial", [False, True], ids=["new", "rebuilt"])
def test_a_submodule_that_cannot_be_filled_leaves_no_worktree(
    repo: Repo, harness: HarnessOrigin, partial: bool
) -> None:
    """Its origin cannot be reached: git's error and what to run, the worktree removed, the branch kept; the next setup
    succeeds, also when this one was rebuilding a worktree whose local branch was behind origin's."""
    wt = repo.worktrees / BRANCH
    if partial:
        assert repo.setup(BRANCH).returncode == 0
        repo.git("branch", "--unset-upstream", cwd=wt)
    _record_version(harness, BRANCH if partial else SAMPLE_BASE, "2")
    harness.gone()
    res = repo.setup(BRANCH)
    assert res.returncode == 1, res.stdout + res.stderr
    assert "fatal: " in res.stderr  # git's own words
    last = res.stderr.splitlines()[-1]
    assert last.startswith("Error: SPHarness/ could not be filled"), res.stderr
    assert last.endswith("then run the setup again")
    for command in (SUBMODULE_COMMAND, "git submodule sync SPHarness"):  # the second for an address that changed
        assert command in last
    assert not wt.exists()
    assert _listed(repo, BRANCH) == []
    assert repo.git("show-ref", "--verify", f"refs/heads/{BRANCH}").returncode == 0
    harness.back()
    res = repo.setup(BRANCH)
    assert res.returncode == 0, res.stdout + res.stderr
    assert _version(wt) == "2\n"


def test_a_failed_step_in_a_rebuilt_worktree_lets_the_next_setup_succeed(repo: Repo) -> None:
    """The local branch was behind origin's: it is aligned before anything can fail."""
    assert repo.setup(BRANCH).returncode == 0
    wt = repo.worktrees / BRANCH
    tip = _commit(repo, wt, "more.txt")
    repo.git("push", "-q", "origin", BRANCH, cwd=wt)
    repo.git("reset", "-q", "--hard", "HEAD~1", cwd=wt)
    repo.git("branch", "--unset-upstream", cwd=wt)
    brick = write_brick(repo.clone, "worktree.sh", "exit 3")
    assert repo.setup(BRANCH).returncode == 1
    brick.unlink()
    res = repo.setup(BRANCH)
    assert res.returncode == 0, res.stdout + res.stderr
    assert repo.git("rev-parse", "HEAD", cwd=wt).stdout.strip() == tip


def test_a_worktree_left_empty_is_filled_where_it_is(repo: Repo, harness: HarnessOrigin) -> None:
    """A setup killed while it filled it leaves a worktree that looks set up. What else it holds stays, and a fill that
    fails removes nothing: this run did not make it."""
    assert repo.setup(BRANCH).returncode == 0
    wt = repo.worktrees / BRANCH
    repo.git("submodule", "--quiet", "deinit", "-f", "SPHarness", cwd=wt)
    shutil.rmtree(wt.parent.parent / "repo" / ".git" / "worktrees" / BRANCH / "modules")
    (wt / "notes.txt").write_text("mine\n")
    harness.gone()
    res = repo.setup(BRANCH)
    assert res.returncode == 1, res.stdout + res.stderr
    assert res.stderr.splitlines()[-1].startswith("Error: SPHarness/ could not be filled")
    assert (wt / "notes.txt").is_file()
    harness.back()
    res = repo.setup(BRANCH)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "already set up" in res.stdout
    assert _version(wt) == "1\n"
    assert (wt / "notes.txt").is_file()


def _merged_the_move(repo: Repo, leftovers: dict[str, str]) -> Path:
    """A task's worktree that held ``SPHarness/`` as a directory, with ``leftovers``, and merged the base that made it
    a submodule."""
    (repo.clone / "SPHarness" / "version").write_text("1\n", encoding="utf-8")
    repo.git("add", "SPHarness")
    repo.git("commit", "-q", "-m", "a version")
    repo.git("push", "-q")
    assert repo.setup(BRANCH).returncode == 0
    wt = repo.worktrees / BRANCH
    write_files(wt / "SPHarness", leftovers)
    make_submodule(repo.root, repo.main)
    repo.git("merge", "-q", SAMPLE_BASE, cwd=wt)
    return wt


CACHES = {"scripts/__pycache__/a.cpython-314.pyc": "x", "tests/agents/__pycache__/b.cpython-314.pyc": "x"}


@pytest.mark.parametrize("leftovers", [CACHES, {}], ids=["caches", "nothing"])
def test_a_worktree_that_merged_the_move_is_filled(repo: Repo, leftovers: dict[str, str]) -> None:
    """Its caches look like a harness, and git fills no directory that holds something."""
    wt = _merged_the_move(repo, leftovers)
    res = repo.setup(BRANCH)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "already set up" in res.stdout
    assert _version(wt) == "1\n"
    assert not (wt / "SPHarness" / "tests").exists()
    assert repo.git("status", "--porcelain", cwd=wt).stdout == ""


@pytest.mark.parametrize("name", ["mine.log", "scripts/__pycache__/mine.md", "scripts/__pycache__/sub/a.pyc", "a.pyc"])
def test_another_file_there_stops_the_setup(repo: Repo, name: str) -> None:
    """Named, with nothing removed; what the message says works."""
    wt = _merged_the_move(repo, {**CACHES, name: "mine\n"})
    before = sorted(wt.rglob("*"))
    res = repo.setup(BRANCH)
    assert res.returncode == 1, res.stdout + res.stderr
    assert "already set up" not in res.stdout
    said = res.stderr.splitlines()
    assert f"  {name}" in said and not any(line.endswith("cpython-314.pyc") for line in said)
    command = f"  rm -rf SPHarness && {SUBMODULE_COMMAND}"
    assert command in said and "move out what you want to keep" in res.stderr
    assert sorted(wt.rglob("*")) == before
    subprocess.run(["sh", "-c", command], cwd=wt, check=True, capture_output=True)
    assert repo.setup(BRANCH).returncode == 0
    assert _version(wt) == "1\n"


@pytest.mark.parametrize("count", [5, 6, 3000])
def test_the_setup_says_when_it_does_not_name_every_file(repo: Repo, count: int) -> None:
    """The command it gives deletes them all."""
    _merged_the_move(repo, {f"n{number}.md": "mine\n" for number in range(count)})
    res = repo.setup(BRANCH)
    assert res.returncode == 1, res.stdout + res.stderr
    said = res.stderr.splitlines()
    assert len([line for line in said if line.startswith("  n")]) == 5
    assert ("  and more" in said) is (count > 5)


def test_a_directory_there_that_cannot_be_read_stops_the_setup(repo: Repo) -> None:
    if os.geteuid() == 0:
        pytest.skip("root reads any directory")
    wt = _merged_the_move(repo, CACHES)
    closed = wt / "SPHarness" / "tests"
    closed.chmod(0)
    try:
        res = repo.setup(BRANCH)
    finally:
        closed.chmod(0o755)
    assert res.returncode == 1, res.stdout + res.stderr
    assert "could not list the content of" in res.stderr
    assert all((wt / "SPHarness" / name).is_file() for name in CACHES)


def test_a_fill_killed_after_its_git_file_is_finished(repo: Repo, harness: HarnessOrigin) -> None:
    """The submodule is cloned and none of its files is written: git, whose ``HEAD`` is already at the recorded commit,
    finds nothing to do."""
    assert repo.setup(BRANCH).returncode == 0
    wt = repo.worktrees / BRANCH
    (Path(harness.git("rev-parse", "--absolute-git-dir", cwd=wt / "SPHarness")) / "index").unlink()
    shutil.rmtree(wt / "SPHarness" / "scripts")
    (wt / "SPHarness" / "version").unlink()
    assert [path.name for path in (wt / "SPHarness").iterdir()] == [".git"]
    repo.git("submodule", "update", "--init", "SPHarness", cwd=wt)
    assert not (wt / "SPHarness" / "version").exists()
    res = repo.setup(BRANCH)
    assert res.returncode == 0, res.stdout + res.stderr
    assert _version(wt) == "1\n"


def test_a_moved_worktree_that_holds_the_submodule_stops_the_setup(repo: Repo, harness: HarnessOrigin) -> None:
    """Git no longer manages such a folder: nothing is changed, and the place to move it back to is named."""
    a, b = repo.root / "A", repo.root / "B"
    assert repo.setup(BRANCH, a).returncode == 0
    (listed,) = _listed(repo, BRANCH)
    b.mkdir()
    (a / BRANCH).rename(b / BRANCH)
    gitfile = (b / BRANCH / ".git").read_text(encoding="utf-8")
    res = repo.setup(BRANCH, b)
    assert res.returncode == 1, res.stdout + res.stderr
    assert f"  mv {b / BRANCH} {listed}" in res.stderr.splitlines()
    assert _listed(repo, BRANCH) == [listed]
    assert (b / BRANCH / ".git").read_text(encoding="utf-8") == gitfile
    (b / BRANCH).rename(listed)
    res = repo.setup(BRANCH, a)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "already set up" in res.stdout
    assert repo.git("status", "--porcelain", cwd=Path(listed)).stdout == ""

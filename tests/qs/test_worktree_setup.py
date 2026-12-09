"""Real-git tests for ``scripts/worktree-setup.sh``.

The ``QS_<N>`` task path: a branch cut from ``origin/main``, published with an
upstream, the worktree seeded from the main checkout; a re-run is a no-op.

The fixture is a bare ``origin`` plus a clone holding a copy of the script,
with an isolated git config. The script runs under ``/bin/bash`` when it
exists (macOS bash 3.2), else ``bash``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.qs._gitrepo import Repo, make_repo


@pytest.fixture
def repo(tmp_path: Path) -> Iterator[Repo]:
    yield make_repo(tmp_path)


def assert_seeded(wt: Path) -> None:
    assert (wt / "venv").is_symlink()
    assert (wt / "config" / "secrets.yaml").is_symlink()
    assert (wt / "custom_components" / "other").is_symlink()
    for cache in (".mypy_cache", ".testmondata"):
        assert (wt / cache).exists()
        assert not (wt / cache).is_symlink()


def upstream(repo: Repo, cwd: Path) -> str:
    res = repo.git("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}", cwd=cwd, check=False)
    return res.stdout.strip() if res.returncode == 0 else ""


def origin_heads(repo: Repo) -> set[str]:
    out = repo.git("ls-remote", "--heads", str(repo.origin)).stdout
    return {line.split()[1].removeprefix("refs/heads/") for line in out.splitlines()}


def test_task_mode(repo: Repo) -> None:
    res = repo.setup("QS_42")
    assert res.returncode == 0, res.stdout + res.stderr
    wt = repo.worktrees / "QS_42"
    assert repo.git("rev-parse", "--abbrev-ref", "HEAD", cwd=wt).stdout.strip() == "QS_42"
    assert upstream(repo, wt) == "origin/QS_42"
    assert "QS_42" in origin_heads(repo)
    assert_seeded(wt)

    again = repo.setup("QS_42")
    assert again.returncode == 0
    assert "already set up" in again.stdout
    import setup_task  # scripts/qs is on sys.path only through the autouse fixture

    # QS-501: setup_task.py reads this line to keep the recorded sessions.
    assert setup_task._worktree_kept(again.stdout, "QS_42")


def test_a_partial_worktree_is_reported_rebuilt(repo: Repo) -> None:
    """QS-501 F-003: setup_task.py reads the recovery line of a rebuilt tracked worktree."""
    import setup_task  # scripts/qs is on sys.path only through the autouse fixture

    assert repo.setup("QS_42").returncode == 0
    wt = repo.worktrees / "QS_42"
    repo.git("branch", "--unset-upstream", cwd=wt)
    again = repo.setup("QS_42")
    assert again.returncode == 0, again.stdout + again.stderr
    assert setup_task._worktree_rebuilt(again.stdout)
    assert not setup_task._worktree_kept(again.stdout, "QS_42")


def test_a_locked_partial_worktree_is_not_reported_rebuilt(repo: Repo) -> None:
    """QS-504: a locked worktree survives the failed `git worktree remove --force`, so it was not rebuilt."""
    import setup_task  # scripts/qs is on sys.path only through the autouse fixture

    assert repo.setup("QS_42").returncode == 0
    wt = repo.worktrees / "QS_42"
    repo.git("branch", "--unset-upstream", cwd=wt)
    repo.git("worktree", "lock", str(wt))
    again = repo.setup("QS_42")
    assert again.returncode != 0, again.stdout + again.stderr
    assert setup_task._RECOVERY_LINES[0] in setup_task._lines(again.stdout)
    assert str(wt) in repo.git("worktree", "list", "--porcelain").stdout
    assert not setup_task._worktree_rebuilt(again.stdout)


def test_a_stale_directory_is_reported_rebuilt(repo: Repo) -> None:
    """QS-501 F-003: setup_task.py reads the recovery line of a directory that is not a worktree."""
    import setup_task  # scripts/qs is on sys.path only through the autouse fixture

    (repo.worktrees / "QS_42").mkdir(parents=True)
    res = repo.setup("QS_42")
    assert res.returncode == 0, res.stdout + res.stderr
    assert setup_task._worktree_rebuilt(res.stdout)
    assert not setup_task._worktree_kept(res.stdout, "QS_42")


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["x"],
        ["QS_42"],
        ["x", "<dir>"],
        ["QS_42", "relative/dir"],
        ["QS_42", "<dir>", "x"],
        ["42", "<dir>"],
        ["QS-42", "<dir>"],
        ["QS_", "<dir>"],
        ["_42", "<dir>"],
        ["QS_42x", "<dir>"],
        ["4QS_42", "<dir>"],
        ["QS_4 2", "<dir>"],
    ],
)
def test_usage_errors(repo: Repo, args: list[str]) -> None:
    """QS-514 AC-7, QS-519 AC-6: the first argument is a task branch, the directory a required absolute path;
    nothing is created on a usage error."""
    given = repo.root / "given"
    res = repo.run(*[str(given) if arg == "<dir>" else arg for arg in args])
    assert res.returncode == 1, res.stdout + res.stderr
    if args[1:] == ["<dir>"]:  # a good directory: the branch is what is refused
        assert res.stdout.startswith("Usage: "), res.stdout
    assert not repo.worktrees.exists()
    assert not given.exists()
    assert not (repo.clone / "relative").exists()
    assert repo.git("worktree", "list", "--porcelain").stdout.count("worktree ") == 1


def _links_to_main(repo: Repo, wt: Path) -> None:
    for link, source in (
        ("venv", "venv"),
        ("config/secrets.yaml", "config/secrets.yaml"),
        ("custom_components/other", "custom_components/other"),
    ):
        assert (wt / link).is_symlink()
        assert Path((wt / link).readlink()).is_absolute()
        assert (wt / link).resolve() == (repo.clone / source).resolve()


def test_worktree_in_a_given_directory(repo: Repo) -> None:
    """QS-514 AC-6: a directory outside the repository at another depth, and an ignored one inside it."""
    outside = repo.root / "a" / "b" / "c"
    res = repo.setup("QS_42", outside)
    assert res.returncode == 0, res.stdout + res.stderr
    wt = outside / "QS_42"
    assert repo.git("rev-parse", "--abbrev-ref", "HEAD", cwd=wt).stdout.strip() == "QS_42"
    assert upstream(repo, wt) == "origin/QS_42"
    assert_seeded(wt)
    _links_to_main(repo, wt)
    assert not repo.worktrees.exists()

    again = repo.setup("QS_42", f"{outside}//")
    assert again.returncode == 0, again.stdout + again.stderr
    assert "already set up" in again.stdout

    (repo.clone / ".git" / "info").mkdir(exist_ok=True)
    (repo.clone / ".git" / "info" / "exclude").write_text("/.worktrees/\n")
    inside = repo.clone / ".worktrees"
    res = repo.setup("QS_43", inside)
    assert res.returncode == 0, res.stdout + res.stderr
    _links_to_main(repo, inside / "QS_43")
    assert repo.git("status", "--porcelain").stdout == ""

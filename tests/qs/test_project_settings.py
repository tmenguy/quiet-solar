"""Tests for ``scripts/qs/project_settings.py`` (QS-514): the project's settings, ``.qs/settings.json``.

The settings are read in a temporary main checkout. The git calls of
``unignored_problem`` run in ``git_main`` (``tests/qs/conftest.py``), under an
isolated git configuration: the developer's global excludes are never read
(finding F11 of QS-311).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from tests.qs.conftest import write_settings

REPO_ROOT = Path(__file__).resolve().parents[2]


def _ps() -> Any:
    import project_settings  # type: ignore[import-not-found]

    return project_settings


@pytest.fixture
def main(tmp_path: Path) -> Path:
    """A main checkout named ``repo``, without settings."""
    repo = tmp_path / "work" / "repo"
    repo.mkdir(parents=True)
    return repo


# --------------------------------------------------------------------------- #
# AC-1 — the shipped file keeps today's directory
# --------------------------------------------------------------------------- #


def test_shipped_settings_keep_todays_directory(main: Path) -> None:
    shipped = REPO_ROOT / ".qs" / "settings.json"
    assert json.loads(shipped.read_text(encoding="utf-8")) == {"worktrees_dir": "../{project}-worktrees"}
    write_settings(main, shipped.read_text(encoding="utf-8"))
    assert _ps().worktrees_dir(main) == main.parent / "repo-worktrees"


def test_no_settings_file_gives_the_default(main: Path) -> None:
    ps = _ps()
    assert ps.DEFAULT_WORKTREES_DIR == "../{project}-worktrees"
    assert ps.load(main) == {}
    assert ps.worktrees_dir(main) == main.parent / "repo-worktrees"
    assert ps.default_worktrees_dir(main) == main.parent / "repo-worktrees"


def test_a_relative_main_is_made_absolute(main: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(main.parent)
    write_settings(main, {"worktrees_dir": "wt"})
    assert _ps().worktrees_dir("repo") == main / "wt"
    assert _ps().default_worktrees_dir("repo/") == main.parent / "repo-worktrees"


def test_the_default_reads_no_file(main: Path) -> None:
    write_settings(main, "not json")
    assert _ps().default_worktrees_dir(main) == main.parent / "repo-worktrees"


# --------------------------------------------------------------------------- #
# AC-2 — the forms of the value
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("../worktrees/{project}", "<parent>/worktrees/repo"),
        ("../{project}-worktrees", "<parent>/repo-worktrees"),
        ("/any/where", "/any/where"),
        ("/any/{project}/x/../y", "/any/repo/y"),
        ("~/wt/{project}", "<home>/wt/repo"),
        ("~", "<home>"),
        (".worktrees", "<main>/.worktrees"),
        ("{project}/{project}", "<main>/repo/repo"),
        ("{other}/{ project }", "<main>/{other}/{ project }"),
    ],
)
def test_worktrees_dir_forms(main: Path, monkeypatch: pytest.MonkeyPatch, value: str, expected: str) -> None:
    home = main.parent.parent / "home"
    monkeypatch.setenv("HOME", str(home))
    write_settings(main, {"worktrees_dir": value})
    want = expected.replace("<parent>", str(main.parent)).replace("<home>", str(home)).replace("<main>", str(main))
    assert _ps().worktrees_dir(main) == Path(want)


# --------------------------------------------------------------------------- #
# AC-3 — the local file over the tracked one
# --------------------------------------------------------------------------- #


def test_local_file_overrides_the_tracked_one(main: Path) -> None:
    ps = _ps()
    write_settings(main, {"worktrees_dir": "/tracked", "other": 1})
    assert ps.worktrees_dir(main) == Path("/tracked")
    write_settings(main, {"worktrees_dir": "/local", "unknown": [1]}, "settings.local.json")
    assert ps.load(main) == {"worktrees_dir": "/local", "other": 1, "unknown": [1]}
    assert ps.worktrees_dir(main) == Path("/local")


def test_a_local_file_alone_is_read(main: Path) -> None:
    write_settings(main, {"worktrees_dir": "/local"}, "settings.local.json")
    assert _ps().worktrees_dir(main) == Path("/local")


def test_a_local_file_without_the_key_keeps_the_tracked_value(main: Path) -> None:
    write_settings(main, {"worktrees_dir": "/tracked"})
    write_settings(main, {}, "settings.local.json")
    assert _ps().worktrees_dir(main) == Path("/tracked")


# --------------------------------------------------------------------------- #
# AC-4 — a bad file is an error that names it
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("name", ["settings.json", "settings.local.json"])
@pytest.mark.parametrize(
    ("content", "what"),
    [
        (b"\xff\xfe{}", "decoded"),
        ("not json", "JSON"),
        ("[]", "object"),
        ('"x"', "object"),
        ({"worktrees_dir": None}, "worktrees_dir"),
        ({"worktrees_dir": ""}, "worktrees_dir"),
        ({"worktrees_dir": 3}, "worktrees_dir"),
        ({"worktrees_dir": ["/a"]}, "worktrees_dir"),
        ({"worktrees_dir": "/a\u0000b"}, "worktrees_dir"),
        ({"worktrees_dir": "/a\ud800b"}, "worktrees_dir"),
        ({"worktrees_dir": "/a\udc80b"}, "worktrees_dir"),  # review F-025: surrogateescape's range too
        ("[" * 1_000_000 + "]" * 1_000_000, "JSON"),  # RecursionError in json.loads
    ],
)
def test_bad_settings_name_the_file(main: Path, name: str, content: Any, what: str) -> None:
    ps = _ps()
    if name == "settings.local.json":
        write_settings(main, {"worktrees_dir": "/ok"})
    path = write_settings(main, content, name)
    for call in (ps.load, ps.worktrees_dir):
        with pytest.raises(ps.SettingsError) as exc:
            call(main)
        assert str(path) in str(exc.value)
        assert what in str(exc.value)


def test_a_settings_path_that_cannot_be_read_names_the_file(main: Path) -> None:
    ps = _ps()
    path = main / ".qs" / "settings.json"
    path.mkdir(parents=True)
    with pytest.raises(ps.SettingsError) as exc:
        ps.load(main)
    assert str(path) in str(exc.value)


def test_a_byte_order_mark_is_read(main: Path) -> None:
    write_settings(main, b"\xef\xbb\xbf" + json.dumps({"worktrees_dir": "/bom"}).encode())
    assert _ps().worktrees_dir(main) == Path("/bom")


# --------------------------------------------------------------------------- #
# AC-8 — a directory inside the main checkout
# --------------------------------------------------------------------------- #


def test_directory_inside_the_repository(git_main: Path, tmp_path: Path) -> None:
    ps = _ps()
    alias = tmp_path / "alias"
    alias.symlink_to(git_main.parent)
    for main in (git_main, alias / "repo"):
        # The main checkout itself, and its .git: refused, each with its own text.
        itself = ps.unignored_problem(main, main, "QS_0")
        in_git = ps.unignored_problem(main, main / ".git" / "wt", "QS_0")
        assert itself is not None and "main checkout itself" in itself
        assert in_git is not None and "main checkout's .git" in in_git
        assert "main checkout's .git" in (ps.unignored_problem(main, main / ".git", "QS_0") or "")
        # Not ignored: the line to add, from the repository root.
        problem = ps.unignored_problem(main, main / ".worktrees", "QS_0")
        assert problem is not None and "/.worktrees/" in problem
        assert ".gitignore" in problem and ".git/info/exclude" in problem
        nested = ps.unignored_problem(main, main / "a" / "b", "QS_0")
        assert nested is not None and "/a/b/" in nested

    (git_main / ".gitignore").write_text("/.worktrees/\n")
    (git_main / ".git" / "info").mkdir(exist_ok=True)
    (git_main / ".git" / "info" / "exclude").write_text("/a/\n")
    for main in (git_main, alias / "repo"):
        assert ps.unignored_problem(main, main / ".worktrees", "QS_0") is None
        assert ps.unignored_problem(main, main / "a" / "b", "QS_0") is None


def test_a_directory_whose_name_starts_with_a_dash(git_main: Path) -> None:
    """F-001: the path is given to git after ``--``, never read as an option."""
    ps = _ps()
    problem = ps.unignored_problem(git_main, git_main / "-wt", "QS_0")
    assert problem is not None and "/-wt/" in problem
    (git_main / ".gitignore").write_text("/-wt/\n")
    assert ps.unignored_problem(git_main, git_main / "-wt", "QS_0") is None


def test_a_directory_whose_name_starts_with_a_colon(git_main: Path) -> None:
    """F-024: ``:wt`` is not read as pathspec magic (which would check ``wt``)."""
    ps = _ps()
    (git_main / ".gitignore").write_text("/wt/\n")
    problem = ps.unignored_problem(git_main, git_main / ":wt", "QS_0")
    assert problem is not None and "/:wt/" in problem
    assert ps.unignored_problem(git_main, git_main / "wt", "QS_0") is None


def test_the_probe_is_the_name_git_is_asked_about(git_main: Path) -> None:
    """QS-519 D7: the worktree name tested is the caller's, so a rule for another prefix is read right."""
    ps = _ps()
    (git_main / ".gitignore").write_text("/wt/ZZ_*\n")
    assert ps.unignored_problem(git_main, git_main / "wt", "ZZ_0") is None
    assert ps.unignored_problem(git_main, git_main / "wt", "QS_0") is not None


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes anywhere")
def test_a_directory_that_cannot_be_created(tmp_path: Path) -> None:
    """F-023: the deepest existing ancestor must be a writable directory."""
    ps = _ps()
    assert ps.uncreatable_problem(tmp_path / "a" / "b") is None
    assert ps.uncreatable_problem(tmp_path) is None
    blocker = tmp_path / "file"
    blocker.write_text("x")
    problem = ps.uncreatable_problem(blocker / "wt")
    assert problem is not None and str(blocker) in problem
    dangling = tmp_path / "link"  # review round 3: a link to an unmounted volume
    dangling.symlink_to(tmp_path / "nowhere" / "wt")
    problem = ps.uncreatable_problem(dangling / "repo")
    assert problem is not None and str(dangling) in problem
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        problem = ps.uncreatable_problem(locked / "wt" / "repo")
        assert problem is not None and str(locked) in problem
    finally:
        locked.chmod(0o700)


def test_a_name_too_long_cannot_be_looked_at(tmp_path: Path) -> None:
    """QS-518 AC-4: a path lstat cannot look at (a component over 255 bytes) is reported, not taken as missing."""
    directory = tmp_path / ("x" * 256) / "wt"
    problem = _ps().uncreatable_problem(directory)
    assert problem is not None and f"{directory} cannot be looked at (" in problem


def test_a_name_too_long_below_a_missing_directory(tmp_path: Path) -> None:
    """QS-518 review F-001: lstat stops at the first missing directory, so a too-long name below it is caught by
    its length against the filesystem's limit."""
    long = "x" * 256
    for directory in (tmp_path / "missing" / long / "wt", tmp_path / "missing" / long):
        problem = _ps().uncreatable_problem(directory)
        assert problem is not None and f"{directory} cannot be created: the name {long} is longer than" in problem
    assert _ps().uncreatable_problem(tmp_path / "missing" / ("x" * 255) / "wt") is None


def test_a_name_limit_the_filesystem_does_not_give(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """QS-518 review F-001: with no limit known, the names are not checked; lstat alone decides."""
    ps = _ps()

    def no_limit(_path: str, _name: str) -> int:
        raise OSError("not supported")

    monkeypatch.setattr(ps.os, "pathconf", no_limit)
    assert ps.uncreatable_problem(tmp_path / "missing" / ("x" * 256)) is None


def _case_insensitive(path: Path) -> bool:
    probe = path / "CaseProbe"
    probe.mkdir()
    try:
        return (path / "caseprobe").exists()
    finally:
        probe.rmdir()


def test_paths_written_in_another_case(git_main: Path) -> None:
    """F-004: on a case-insensitive volume (macOS), the checks compare the directories, not their spelling."""
    if not _case_insensitive(git_main.parent):
        pytest.skip("the volume is case-sensitive")
    ps = _ps()
    (git_main / ".gitignore").write_text("/.GIT/wt/\n/wt/\n")
    other_case = git_main.parent / git_main.name.upper()
    assert "main checkout's .git" in (ps.unignored_problem(git_main, git_main / ".GIT" / "wt", "QS_0") or "")
    assert "main checkout itself" in (ps.unignored_problem(git_main, other_case, "QS_0") or "")
    nested = ps.unignored_problem(git_main, other_case / "tasks", "QS_0")
    assert nested is not None and "/tasks/" in nested
    assert ps.unignored_problem(git_main, other_case / "wt", "QS_0") is None


def test_the_global_excludes_count(git_main: Path) -> None:
    ignore = Path(os.environ["XDG_CONFIG_HOME"]) / "git" / "ignore"
    ignore.parent.mkdir(parents=True)
    ignore.write_text(".wt/\n")
    assert _ps().unignored_problem(git_main, git_main / ".wt", "QS_0") is None


def test_a_directory_outside_needs_no_git_call(main: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ps = _ps()

    def no_call(cmd: list[str], **_kwargs: Any) -> Any:
        raise AssertionError(f"a command ran: {cmd}")

    monkeypatch.setattr(ps.subprocess, "run", no_call)
    assert ps.unignored_problem(main, main.parent / "repo-worktrees", "QS_0") is None
    assert ps.unignored_problem(main, main.parent / "repo2", "QS_0") is None
    assert ps.unignored_problem(main, Path("/elsewhere"), "QS_0") is None


def test_a_check_git_cannot_answer_says_it_failed(main: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ps = _ps()
    # A real git, in a directory that is no repository: exit 128.
    problem = ps.unignored_problem(main, main / ".worktrees", "QS_0")
    assert problem is not None and "could not check" in problem and "git" in problem
    monkeypatch.setattr(ps.subprocess, "run", lambda cmd, **_k: subprocess.CompletedProcess(cmd, 2, "", ""))
    problem = ps.unignored_problem(main, main / ".worktrees", "QS_0")
    assert problem is not None and "exited 2" in problem

    def missing(cmd: list[str], **_k: Any) -> Any:
        raise FileNotFoundError("git")

    monkeypatch.setattr(ps.subprocess, "run", missing)
    problem = ps.unignored_problem(main, main / ".worktrees", "QS_0")
    assert problem is not None and "git" in problem

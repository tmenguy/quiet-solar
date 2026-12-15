"""Tests for ``SPHarness/scripts/project_settings.py`` (QS-514): the project's settings, ``.sph/settings.json``.

The settings are read in a temporary main checkout. The git calls of
``unignored_problem`` run in ``git_main`` (``SPHarness/tests/conftest.py``), under an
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

from SPHarness.tests._sample import SAMPLE_NAMES
from SPHarness.tests.conftest import write_settings, write_step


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
# AC-1 — the shipped file keeps today's directory: test_project_settings_project.py
# --------------------------------------------------------------------------- #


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
    path = main / ".sph" / "settings.json"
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
        itself = ps.unignored_problem(main, main, SAMPLE_NAMES.branch(0))
        in_git = ps.unignored_problem(main, main / ".git" / "wt", SAMPLE_NAMES.branch(0))
        assert itself is not None and "main checkout itself" in itself
        assert in_git is not None and "main checkout's .git" in in_git
        assert "main checkout's .git" in (ps.unignored_problem(main, main / ".git", SAMPLE_NAMES.branch(0)) or "")
        # Not ignored: the line to add, from the repository root.
        problem = ps.unignored_problem(main, main / ".worktrees", SAMPLE_NAMES.branch(0))
        assert problem is not None and "/.worktrees/" in problem
        assert ".gitignore" in problem and ".git/info/exclude" in problem
        nested = ps.unignored_problem(main, main / "a" / "b", SAMPLE_NAMES.branch(0))
        assert nested is not None and "/a/b/" in nested

    (git_main / ".gitignore").write_text("/.worktrees/\n")
    (git_main / ".git" / "info").mkdir(exist_ok=True)
    (git_main / ".git" / "info" / "exclude").write_text("/a/\n")
    for main in (git_main, alias / "repo"):
        assert ps.unignored_problem(main, main / ".worktrees", SAMPLE_NAMES.branch(0)) is None
        assert ps.unignored_problem(main, main / "a" / "b", SAMPLE_NAMES.branch(0)) is None


def test_a_directory_whose_name_starts_with_a_dash(git_main: Path) -> None:
    """F-001: the path is given to git after ``--``, never read as an option."""
    ps = _ps()
    problem = ps.unignored_problem(git_main, git_main / "-wt", SAMPLE_NAMES.branch(0))
    assert problem is not None and "/-wt/" in problem
    (git_main / ".gitignore").write_text("/-wt/\n")
    assert ps.unignored_problem(git_main, git_main / "-wt", SAMPLE_NAMES.branch(0)) is None


def test_a_directory_whose_name_starts_with_a_colon(git_main: Path) -> None:
    """F-024: ``:wt`` is not read as pathspec magic (which would check ``wt``)."""
    ps = _ps()
    (git_main / ".gitignore").write_text("/wt/\n")
    problem = ps.unignored_problem(git_main, git_main / ":wt", SAMPLE_NAMES.branch(0))
    assert problem is not None and "/:wt/" in problem
    assert ps.unignored_problem(git_main, git_main / "wt", SAMPLE_NAMES.branch(0)) is None


def test_the_probe_is_the_name_git_is_asked_about(git_main: Path) -> None:
    """QS-519 D7: the worktree name tested is the caller's, so a rule for another prefix is read right."""
    ps = _ps()
    (git_main / ".gitignore").write_text("/wt/ZZ_*\n")
    assert ps.unignored_problem(git_main, git_main / "wt", "ZZ_0") is None
    assert ps.unignored_problem(git_main, git_main / "wt", SAMPLE_NAMES.branch(0)) is not None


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
    assert "main checkout's .git" in (
        ps.unignored_problem(git_main, git_main / ".GIT" / "wt", SAMPLE_NAMES.branch(0)) or ""
    )
    assert "main checkout itself" in (ps.unignored_problem(git_main, other_case, SAMPLE_NAMES.branch(0)) or "")
    nested = ps.unignored_problem(git_main, other_case / "tasks", SAMPLE_NAMES.branch(0))
    assert nested is not None and "/tasks/" in nested
    assert ps.unignored_problem(git_main, other_case / "wt", SAMPLE_NAMES.branch(0)) is None


def test_the_global_excludes_count(git_main: Path) -> None:
    ignore = Path(os.environ["XDG_CONFIG_HOME"]) / "git" / "ignore"
    ignore.parent.mkdir(parents=True)
    ignore.write_text(".wt/\n")
    assert _ps().unignored_problem(git_main, git_main / ".wt", SAMPLE_NAMES.branch(0)) is None


def test_a_directory_outside_needs_no_git_call(main: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ps = _ps()

    def no_call(cmd: list[str], **_kwargs: Any) -> Any:
        raise AssertionError(f"a command ran: {cmd}")

    monkeypatch.setattr(ps.subprocess, "run", no_call)
    assert ps.unignored_problem(main, main.parent / "repo-worktrees", SAMPLE_NAMES.branch(0)) is None
    assert ps.unignored_problem(main, main.parent / "repo2", SAMPLE_NAMES.branch(0)) is None
    assert ps.unignored_problem(main, Path("/elsewhere"), SAMPLE_NAMES.branch(0)) is None


def test_a_check_git_cannot_answer_says_it_failed(main: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ps = _ps()
    # A real git, in a directory that is no repository: exit 128.
    problem = ps.unignored_problem(main, main / ".worktrees", SAMPLE_NAMES.branch(0))
    assert problem is not None and "could not check" in problem and "git" in problem
    monkeypatch.setattr(ps.subprocess, "run", lambda cmd, **_k: subprocess.CompletedProcess(cmd, 2, "", ""))
    problem = ps.unignored_problem(main, main / ".worktrees", SAMPLE_NAMES.branch(0))
    assert problem is not None and "exited 2" in problem

    def missing(cmd: list[str], **_k: Any) -> Any:
        raise FileNotFoundError("git")

    monkeypatch.setattr(ps.subprocess, "run", missing)
    problem = ps.unignored_problem(main, main / ".worktrees", SAMPLE_NAMES.branch(0))
    assert problem is not None and "git" in problem


# --------------------------------------------------------------------------- #
# QS-521 AC-2 — the project's prefix, from the tracked file
# --------------------------------------------------------------------------- #

GOOD_PREFIXES = ["SMP", "zz9", "A", "Ab" + "c" * 14, "x1Y2"]
BAD_PREFIXES: list[Any] = [
    None,
    3,
    3.5,
    True,
    ["SMP"],
    {"a": 1},
    "",
    "7x",
    "a-b",
    "a_b",
    "SMP\n",
    "Q S",
    "A" * 17,
    "é",
    "Qé",
    "QＳ",
]


def test_no_file_gives_no_prefix(main: Path) -> None:
    assert _ps().project_prefix(main) is None


def test_no_key_gives_no_prefix(main: Path) -> None:
    write_settings(main, {"worktrees_dir": "/a"})
    assert _ps().project_prefix(main) is None


@pytest.mark.parametrize("value", GOOD_PREFIXES)
def test_a_good_prefix_is_returned_as_it_is(main: Path, value: str) -> None:
    write_settings(main, {"project_prefix": value})
    assert _ps().project_prefix(main) == value


@pytest.mark.parametrize("value", BAD_PREFIXES)
def test_a_bad_prefix_names_the_tracked_file(main: Path, value: Any) -> None:
    ps = _ps()
    path = write_settings(main, {"project_prefix": value})
    with pytest.raises(ps.SettingsError) as exc:
        ps.project_prefix(main)
    assert str(exc.value).startswith(str(path))
    assert "project_prefix" in str(exc.value)


@pytest.mark.parametrize(
    "content",
    [b"\xff\xfe{}", "not json", "[]", '"x"', "[" * 1_000_000 + "]" * 1_000_000],
)
def test_an_unusable_tracked_file_names_it(main: Path, content: Any) -> None:
    ps = _ps()
    path = write_settings(main, content)
    with pytest.raises(ps.SettingsError) as exc:
        ps.project_prefix(main)
    assert str(exc.value).startswith(str(path))


def test_a_tracked_path_that_cannot_be_read_names_it(main: Path) -> None:
    ps = _ps()
    path = main / ".sph" / "settings.json"
    path.mkdir(parents=True)
    with pytest.raises(ps.SettingsError) as exc:
        ps.project_prefix(main)
    assert str(exc.value).startswith(str(path))


def test_a_bad_worktrees_dir_does_not_hide_the_prefix(main: Path) -> None:
    write_settings(main, {"worktrees_dir": None, "project_prefix": "ZZ"})
    assert _ps().project_prefix(main) == "ZZ"


def test_the_prefix_reads_a_byte_order_mark(main: Path) -> None:
    write_settings(main, b"\xef\xbb\xbf" + json.dumps({"project_prefix": "ZZ"}).encode())
    assert _ps().project_prefix(main) == "ZZ"


def test_a_relative_main_gives_the_prefix(main: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(main.parent)
    write_settings(main, {"project_prefix": "ZZ"})
    assert _ps().project_prefix("repo") == "ZZ"


def test_the_prefix_runs_no_git_command(main: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_call(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("a command ran")

    monkeypatch.setattr(subprocess, "run", no_call)
    write_settings(main, {"project_prefix": "ZZ"})
    assert _ps().project_prefix(main) == "ZZ"


# --------------------------------------------------------------------------- #
# QS-521 AC-3 — the key is refused in the local file
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("value", ["SMP", "ZZ", None, 3, ""])
@pytest.mark.parametrize("tracked", [None, {"project_prefix": "SMP"}])
def test_the_key_in_the_local_file_names_it(main: Path, value: Any, tracked: Any) -> None:
    ps = _ps()
    if tracked is not None:
        write_settings(main, tracked)
    path = write_settings(main, {"project_prefix": value}, "settings.local.json")
    with pytest.raises(ps.SettingsError) as exc:
        ps.project_prefix(main)
    assert str(exc.value).startswith(str(path))
    assert ".sph/settings.json" in str(exc.value)


def test_the_tracked_file_is_named_first(main: Path) -> None:
    ps = _ps()
    tracked = write_settings(main, {"project_prefix": "7x"})
    write_settings(main, {"project_prefix": "ZZ"}, "settings.local.json")
    with pytest.raises(ps.SettingsError) as exc:
        ps.project_prefix(main)
    assert str(exc.value).startswith(str(tracked))


@pytest.mark.parametrize(
    "content",
    [
        b"\xff\xfe{}",
        "not json",
        "[]",
        '["project_prefix"]',
        "[" * 1_000_000 + "]" * 1_000_000,
        {"worktrees_dir": None},
        {"worktrees_dir": "/local"},
    ],
)
def test_an_unusable_local_file_does_not_stop_the_prefix(main: Path, content: Any) -> None:
    write_settings(main, {"project_prefix": "ZZ"})
    write_settings(main, content, "settings.local.json")
    assert _ps().project_prefix(main) == "ZZ"


def test_a_local_path_that_cannot_be_read_does_not_stop_the_prefix(main: Path) -> None:
    write_settings(main, {"project_prefix": "ZZ"})
    (main / ".sph" / "settings.local.json").mkdir()
    assert _ps().project_prefix(main) == "ZZ"


def test_the_local_file_still_replaces_worktrees_dir(main: Path) -> None:
    write_settings(main, {"worktrees_dir": "/tracked", "project_prefix": "ZZ"})
    write_settings(main, {"worktrees_dir": "/local"}, "settings.local.json")
    assert _ps().worktrees_dir(main) == Path("/local")
    assert _ps().project_prefix(main) == "ZZ"


def test_load_neither_checks_nor_refuses_the_prefix(main: Path) -> None:
    write_settings(main, {"project_prefix": "7x"})
    write_settings(main, {"project_prefix": "ZZ"}, "settings.local.json")
    assert _ps().load(main) == {"project_prefix": "ZZ"}


# --------------------------------------------------------------------------- #
# <prefix>-545 AC-5 — the project's terms, from the tracked file
# --------------------------------------------------------------------------- #


def test_no_file_or_no_key_gives_no_term(main: Path) -> None:
    assert _ps().project_terms(main) == []
    write_settings(main, {"project_prefix": "ZZ"})
    assert _ps().project_terms(main) == []


def test_the_terms_are_returned_in_file_order(main: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_call(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("a command ran")

    monkeypatch.setattr(subprocess, "run", no_call)
    terms = ["widget", "Acme Corp", "acme_x", "w.json", "w9", "a-b c.d/e"]
    write_settings(main, {"project_terms": terms})
    assert _ps().project_terms(main) == terms
    assert _ps().project_terms(main, lambda text: None) == terms


@pytest.mark.parametrize(
    "value",
    [
        None,
        "acme",
        {"acme": 1},
        3,
        [3],
        [None],
        [["acme"]],
        [""],
        ["   "],
        [" acme"],
        ["acme "],
        ["acme\n"],
        ["--"],
        ["é"],
        ["17"],
        ["2024-01"],
        ["Big  Corp"],
        ["Big \tCorp"],
        ["Big\n\nCorp"],
        ["acme", "ACME"],
        ["Widget", "widget"],
    ],
)
def test_a_bad_term_list_names_the_tracked_file(main: Path, value: Any) -> None:
    ps = _ps()
    path = write_settings(main, {"project_terms": value})
    with pytest.raises(ps.SettingsError) as exc:
        ps.project_terms(main)
    assert str(exc.value).startswith(str(path))
    assert "project_terms" in str(exc.value)


def test_a_term_the_caller_calls_the_prefix_is_refused(main: Path) -> None:
    ps = _ps()
    path = write_settings(main, {"project_terms": ["acme", "Zz"]})
    with pytest.raises(ps.SettingsError) as exc:
        ps.project_terms(main, lambda text: "Zz" if "Zz" in text else None)
    assert str(exc.value).startswith(str(path))
    assert '"Zz" holds Zz, the prefix of the task names' in str(exc.value)
    assert ps.project_terms(main) == ["acme", "Zz"]


# The terms of the issue the ratchet cannot count as written; test_project_traces.py imports them.
ISSUE_TERMS = [
    pytest.param("Big\tCorp", id="tab"),
    pytest.param("Home\nAssistant", id="newline"),
    pytest.param("Big\u00a0Corp", id="nbsp"),
    pytest.param("Big  Corp", id="two-spaces"),
    pytest.param("545 fix", id="leading-digits"),
    pytest.param("17", id="digits"),
    pytest.param("\u00e9nergie", id="non-ascii"),
]
_OUTSIDE_THE_RULE = [
    *ISSUE_TERMS,
    pytest.param("Acme\x7fCorp", id="del"),
    pytest.param(".json", id="leading-punctuation"),
    pytest.param("", id="empty"),
    pytest.param(" acme", id="leading-space"),
    pytest.param("acme\n", id="trailing-newline"),
]


@pytest.mark.parametrize("term", _OUTSIDE_THE_RULE)
def test_a_refused_term_is_named(main: Path, term: str) -> None:
    """Review F-012, F-017, F-020, F-021, F-022 of QS-545: one rule, the error names the term and the file."""
    ps = _ps()
    path = write_settings(main, {"project_terms": ["acme", term]})
    with pytest.raises(ps.SettingsError) as exc:
        ps.project_terms(main)
    assert str(exc.value) == (
        f"{path}: project_terms: {json.dumps(term)} must be printable ASCII, start with a letter and separate "
        "its words with single spaces"
    )


@pytest.mark.real_task_names
@pytest.mark.parametrize(("term", "held"), [("zz", "zz"), ("ZZ_SESSIONS_DIR", "ZZ"), ("big zz-17", "zz")])
def test_a_term_holding_the_explicit_prefix_is_refused(main: Path, term: str, held: str) -> None:
    """Review F-007: the error names the term, the prefix it holds, and the file."""
    import task_names  # type: ignore[import-not-found]

    ps = _ps()
    path = write_settings(main, {"project_prefix": "ZZ", "project_terms": ["acme", term]})
    with pytest.raises(ps.SettingsError) as exc:
        ps.project_terms(main, task_names.names(main=main).prefix_in)
    assert str(exc.value).startswith(str(path))
    assert f"{json.dumps(term)} holds {held}, the prefix of the task names" in str(exc.value)


@pytest.mark.real_task_names
def test_a_term_with_the_prefix_inside_a_word_is_accepted(main: Path) -> None:
    import task_names  # type: ignore[import-not-found]

    write_settings(main, {"project_prefix": "ZZ", "project_terms": ["ZZTop", "jazz"]})
    assert _ps().project_terms(main, task_names.names(main=main).prefix_in) == ["ZZTop", "jazz"]


@pytest.mark.real_task_names
def test_the_default_prefix_is_refused_as_a_term(main: Path) -> None:
    import task_names  # type: ignore[import-not-found]

    ps = _ps()
    write_settings(main, {"project_terms": [task_names.PROJECT_PREFIX.lower() + "-17"]})
    with pytest.raises(ps.SettingsError):
        ps.project_terms(main, task_names.names(main=main).prefix_in)


@pytest.mark.parametrize("value", [["acme"], [], None])
def test_the_terms_in_the_local_file_name_it(main: Path, value: Any) -> None:
    ps = _ps()
    write_settings(main, {"project_terms": ["widget"]})
    path = write_settings(main, {"project_terms": value}, "settings.local.json")
    with pytest.raises(ps.SettingsError) as exc:
        ps.project_terms(main)
    assert str(exc.value).startswith(str(path))
    assert "project_terms cannot be set here" in str(exc.value)


def test_read_object_reads_a_json_object(tmp_path: Path) -> None:
    """Review F-004: the one reader of a JSON-object file, shared with the ratchet's baseline."""
    ps = _ps()
    path = tmp_path / "x.json"
    assert ps.read_object(path) is None
    path.write_bytes(b"\xef\xbb\xbf" + b'{"a": 1}')
    assert ps.read_object(path) == {"a": 1}


def test_read_object_takes_a_pairs_hook(tmp_path: Path) -> None:
    ps = _ps()
    path = tmp_path / "x.json"
    path.write_text('{"a": 1, "a": 2}', encoding="utf-8")

    def no_duplicate(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        raise ValueError("written twice")

    with pytest.raises(ps.SettingsError) as exc:
        ps.read_object(path, object_pairs_hook=no_duplicate)
    assert str(exc.value) == f"{path}: not valid JSON (written twice)"


# --------------------------------------------------------------------------- #
# QS-521 — the lookup of the main checkout moved here
# --------------------------------------------------------------------------- #


def test_utils_reexports_the_lookup() -> None:
    import utils  # type: ignore[import-not-found]

    assert utils.git_common_dir is _ps().git_common_dir
    assert utils.main_checkout_of is _ps().main_checkout_of


def test_main_checkout_of_a_repository(git_main: Path) -> None:
    (git_main / "sub").mkdir()
    assert _ps().main_checkout_of(git_main / "sub") == git_main.resolve()
    assert _ps().main_checkout_of(git_main.parent / "missing") is None


def test_directory_not_found_is_a_settings_error() -> None:
    assert issubclass(_ps().DirectoryNotFound, _ps().SettingsError)


# --------------------------------------------------------------------------- #
# QS-540 AC-6 — the setting base_branch
# --------------------------------------------------------------------------- #


def test_the_base_constants() -> None:
    assert _ps().DEFAULT_BASE_BRANCH == "main"
    assert _ps().ALWAYS_PROTECTED == ("main", "master")


def test_no_file_or_no_key_gives_main_with_no_git(main: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"unexpected command {args}")

    monkeypatch.setattr(subprocess, "run", refuse)
    assert _ps().base_branch(main) == "main"
    write_settings(main, {"project_prefix": "ZZ"})
    assert _ps().base_branch(main) == "main"


@pytest.mark.parametrize("value", ["main", "beta-test", "integration", "release_2", "feature/x", "a" * 45])
def test_a_good_base_is_returned_as_it_is(main: Path, value: str) -> None:
    write_settings(main, {"base_branch": value})
    assert _ps().base_branch(main) == value
    assert _ps().base_problem(value) is None


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        7,
        ["main"],
        "a..b",
        "a,b",
        "HEAD",
        "@",
        "@{-1}",
        "-x",
        "a b",
        "a" * 46,
        "x.lock",
        "a~1",
        "a\0b",
        "\ud800",
        "\udc80",
    ],
)
def test_a_bad_base_names_the_tracked_file(main: Path, value: Any) -> None:
    ps = _ps()
    assert ps.base_problem(value) is not None
    path = write_settings(main, {"base_branch": value})
    with pytest.raises(ps.SettingsError) as exc:
        ps.base_branch(main)
    assert str(exc.value).startswith(str(path))
    assert "base_branch" in str(exc.value)


def test_a_task_shaped_setting_is_left_to_task_base(main: Path) -> None:
    write_settings(main, {"base_branch": "SMP_12"})
    assert _ps().base_problem("SMP_12") is None
    assert _ps().base_branch(main) == "SMP_12"


def test_the_problem_runs_git_only_on_a_plausible_string(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"unexpected command {args}")

    monkeypatch.setattr(subprocess, "run", refuse)
    for value in (None, 7, "", "HEAD", "@", "a,b", "a" * 46):
        assert _ps().base_problem(value) is not None


def test_the_problem_when_git_cannot_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise OSError("no git")

    monkeypatch.setattr(subprocess, "run", broken)
    assert "no git" in _ps().base_problem("main")


def test_the_problem_refuses_what_git_rewrites(monkeypatch: pytest.MonkeyPatch) -> None:
    """``check-ref-format --branch`` exits 0 but prints another name (``@{-1}`` in a repository)."""
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a[0], 0, stdout="other\n", stderr="")
    )
    assert _ps().base_problem("@{-1}") is not None


@pytest.mark.parametrize("value", ["main", None, 7])
@pytest.mark.parametrize("tracked", [None, {"base_branch": "main"}])
def test_the_base_in_the_local_file_names_it(main: Path, value: Any, tracked: Any) -> None:
    ps = _ps()
    if tracked is not None:
        write_settings(main, tracked)
    path = write_settings(main, {"base_branch": value}, "settings.local.json")
    with pytest.raises(ps.SettingsError) as exc:
        ps.base_branch(main)
    assert str(exc.value).startswith(str(path))
    assert ".sph/settings.json" in str(exc.value)


def test_a_bad_tracked_base_is_named_before_the_local_file(main: Path) -> None:
    ps = _ps()
    tracked = write_settings(main, {"base_branch": "a..b"})
    write_settings(main, {"base_branch": "main"}, "settings.local.json")
    with pytest.raises(ps.SettingsError) as exc:
        ps.base_branch(main)
    assert str(exc.value).startswith(str(tracked))


@pytest.mark.parametrize("content", ["not json", "[]", {"worktrees_dir": None}])
def test_an_unusable_local_file_does_not_stop_the_base(main: Path, content: Any) -> None:
    write_settings(main, {"base_branch": "beta-test"})
    write_settings(main, content, "settings.local.json")
    assert _ps().base_branch(main) == "beta-test"


@pytest.mark.parametrize("content", ["not json", "[]", b"\xff\xfe{}"])
def test_an_unusable_tracked_file_stops_the_base(main: Path, content: Any) -> None:
    ps = _ps()
    path = write_settings(main, content)
    with pytest.raises(ps.SettingsError) as exc:
        ps.base_branch(main)
    assert str(exc.value).startswith(str(path))


@pytest.mark.parametrize("value", ["a\0b", "\ud800", "\udc80"])
def test_what_git_cannot_take_is_refused_without_git(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    """Review F-002: a NUL or a lone surrogate is refused before git runs, never a traceback."""

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"unexpected command {args}")

    monkeypatch.setattr(subprocess, "run", refuse)
    assert _ps().base_problem(value) is not None


def test_an_extra_check_names_the_tracked_file(main: Path) -> None:
    """Review F-005: the caller's own check runs on the tracked value, its error names the tracked file."""
    ps = _ps()
    path = write_settings(main, {"base_branch": "SMP_12"})
    with pytest.raises(ps.SettingsError) as exc:
        ps.base_branch(main, lambda value: f"{value} is shaped like a task branch")
    assert str(exc.value) == f"{path}: base_branch: SMP_12 is shaped like a task branch"
    assert ps.base_branch(main, lambda value: None) == "SMP_12"


def test_the_extra_check_is_not_run_on_the_default(main: Path) -> None:
    assert _ps().base_branch(main, lambda value: "never") == "main"


@pytest.mark.parametrize(
    "value", ["FETCH_HEAD", "ORIG_HEAD", "MERGE_HEAD", "CHERRY_PICK_HEAD", "head", "Head", "fetch_head"]
)
def test_names_git_reads_as_special_refs_are_refused(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    """Review F-030: HEAD in any case (a case-insensitive filesystem opens .git/HEAD) and every *_HEAD pseudo-ref,
    refused by name, before git runs."""

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"unexpected command {args}")

    monkeypatch.setattr(subprocess, "run", refuse)
    problem = _ps().base_problem(value)
    assert problem is not None and value in problem


@pytest.mark.parametrize("value", ["ahead", "head-fix", "my_head_branch", "overhead"])
def test_names_that_only_hold_head_stay_valid(value: str) -> None:
    assert _ps().base_problem(value) is None


# --------------------------------------------------------------------------- #
# The setting verify: the project's verification commands, read by verify.py
# --------------------------------------------------------------------------- #

_VERIFY = {
    "quick": ["python", "run.py", "--quick"],
    "commit": ["python", "run.py", "--commit"],
    "full": ["make", "check"],
}


def test_a_verify_command_is_read_from_the_tracked_file(main: Path) -> None:
    write_settings(main, {"verify": _VERIFY})
    assert _ps().verify_command(main, "quick") == ["python", "run.py", "--quick"]
    assert _ps().verify_command(main, "full") == ["make", "check"]


@pytest.mark.parametrize("settings", [None, {}, {"verify": {}}, {"verify": {"quick": ["x"]}}])
def test_an_absent_verify_command_is_none(main: Path, settings: dict[str, Any] | None) -> None:
    if settings is not None:
        write_settings(main, settings)
    assert _ps().verify_command(main, "after_merge") is None


def test_an_unknown_verify_key_is_ignored(main: Path) -> None:
    write_settings(main, {"verify": {**_VERIFY, "lint": 3}})
    assert _ps().verify_command(main, "commit") == ["python", "run.py", "--commit"]


@pytest.mark.parametrize(
    ("value", "key"),
    [
        ([], "verify"),
        ("python x", "verify"),
        ({"quick": "python x"}, "verify.quick"),
        ({"quick": []}, "verify.quick"),
        ({"commit": [""]}, "verify.commit"),
        ({"full": ["python", 3]}, "verify.full"),
        ({"after_merge": None}, "verify.after_merge"),
    ],
)
def test_a_bad_verify_value_names_the_file_and_the_key(main: Path, value: Any, key: str) -> None:
    ps = _ps()
    path = write_settings(main, {"verify": value})
    with pytest.raises(ps.SettingsError) as exc:
        ps.verify_command(main, "quick")
    assert str(exc.value).startswith(f"{path}: {key} ")


def test_verify_in_the_local_file_is_refused(main: Path) -> None:
    ps = _ps()
    write_settings(main, {"verify": _VERIFY})
    local = write_settings(main, {"verify": _VERIFY}, name="settings.local.json")
    with pytest.raises(ps.SettingsError) as exc:
        ps.verify_command(main, "quick")
    assert str(exc.value).startswith(f"{local}: verify cannot be set here")


# --------------------------------------------------------------------------- #
# QS-579 AC-1 — the project's steps: worktree_step and release_step
# --------------------------------------------------------------------------- #

STEP_KEYS = ("worktree_step", "release_step")


def _step(main: Path, relative: str = "scripts/step.sh", mode: int = 0o755) -> Path:
    return write_step(main, relative, mode=mode)


@pytest.mark.parametrize("key", STEP_KEYS)
def test_no_file_or_no_key_gives_no_step(main: Path, key: str) -> None:
    reader = getattr(_ps(), key)
    assert reader(main) is None
    write_settings(main, {"base_branch": "trunk"})
    assert reader(main) is None


@pytest.mark.parametrize("key", STEP_KEYS)
@pytest.mark.parametrize("value", ["scripts/step.sh", "./scripts/step.sh", "scripts/../scripts/step.sh"])
def test_a_valid_step_is_its_absolute_path(main: Path, key: str, value: str) -> None:
    step = _step(main)
    write_settings(main, {key: value})
    found = getattr(_ps(), key)(main)
    assert found == step
    assert found.is_absolute()


@pytest.mark.parametrize("key", STEP_KEYS)
def test_a_relative_main_gives_an_absolute_step(main: Path, key: str, monkeypatch: pytest.MonkeyPatch) -> None:
    step = _step(main)
    write_settings(main, {key: "scripts/step.sh"})
    monkeypatch.chdir(main.parent)
    assert getattr(_ps(), key)(Path(main.name)) == step


@pytest.mark.parametrize("key", STEP_KEYS)
@pytest.mark.parametrize(
    ("value", "what"),
    [
        (None, "must be a non-empty string"),
        (3, "must be a non-empty string"),
        (["scripts/step.sh"], "must be a non-empty string"),
        ("", "must be a non-empty string"),
        ("a\0b", "must be a non-empty string"),
        ("\ud800", "must be a non-empty string"),
        ("<abs>", "must be relative to the repository root"),
        ("../step.sh", "leaves the repository"),
        ("scripts/../../step.sh", "leaves the repository"),
        (".", "is not a regular file"),
        ("scripts/missing.sh", "is not a regular file"),
        ("scripts", "is not a regular file"),
        ("scripts/plain.sh", "is not executable"),
    ],
)
def test_a_bad_step_names_the_tracked_file(main: Path, key: str, value: Any, what: str) -> None:
    ps = _ps()
    step = _step(main)
    _step(main, "scripts/plain.sh", 0o644)
    path = write_settings(main, {key: str(step) if value == "<abs>" else value})
    with pytest.raises(ps.SettingsError) as exc:
        getattr(ps, key)(main)
    assert str(exc.value).startswith(f"{path}: {key}"), exc.value
    assert what in str(exc.value)


@pytest.mark.parametrize("key", STEP_KEYS)
@pytest.mark.parametrize("value", ["scripts/step.sh", None])
@pytest.mark.parametrize("tracked", [False, True])
def test_a_step_in_the_local_file_names_it(main: Path, key: str, value: Any, tracked: bool) -> None:
    ps = _ps()
    _step(main)
    if tracked:
        write_settings(main, {key: "scripts/step.sh"})
    path = write_settings(main, {key: value}, "settings.local.json")
    with pytest.raises(ps.SettingsError) as exc:
        getattr(ps, key)(main)
    assert str(exc.value).startswith(str(path))
    assert ".sph/settings.json" in str(exc.value)


@pytest.mark.parametrize("key", STEP_KEYS)
def test_an_unusable_tracked_file_stops_the_step(main: Path, key: str) -> None:
    ps = _ps()
    path = write_settings(main, "not json")
    with pytest.raises(ps.SettingsError) as exc:
        getattr(ps, key)(main)
    assert str(exc.value).startswith(str(path))

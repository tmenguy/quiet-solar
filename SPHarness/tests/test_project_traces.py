"""Tests for ``SPHarness/scripts/project_traces.py`` (<prefix>-545): no pipeline file holds a trace of the project.

Each test builds a small tree in ``tmp_path`` whose tracked settings give
the prefix ``ZZ`` and invented terms, and calls ``main``; the check on the
project's own tree is in ``test_project_traces_project.py`` (QS-547). The
whole module reads the real settings
(``real_task_names``): the in-process ``task_names.names`` would otherwise
answer the sample's prefix whatever the tree.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests.conftest import write_settings
from SPHarness.tests.test_project_settings import ISSUE_TERMS

pytestmark = pytest.mark.real_task_names

TERMS = ["acme", "Big Corp"]
PARTS = [
    "SPHarness/**/*.py",
    "SPHarness/**/*.j2",
    "SPHarness/**/*.sh",
    "SPHarness/**/*.md",
    ".claude/commands/sph-*.md",
]


def _pt() -> Any:
    import project_traces  # type: ignore[import-not-found]

    return project_traces


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    """A tree whose tracked settings give the prefix ``ZZ`` and the terms ``acme`` and ``Big Corp``."""
    root = tmp_path / "tree"
    root.mkdir()
    write_settings(root, {"project_prefix": "ZZ", "project_terms": TERMS})
    return root


def put(root: Path, path: str, text: str) -> Path:
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target


def run(root: Path, capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = _pt().main(["--root", str(root), *args])
    out, err = capsys.readouterr()
    return code, out, err


def run_json(root: Path, capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, dict[str, Any]]:
    code, out, _ = run(root, capsys, "--json", *args)
    return code, json.loads(out)


# --------------------------------------------------------------------------- #
# A trace fails, and is shown
# --------------------------------------------------------------------------- #


def test_a_tree_with_no_trace_passes(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "SPHarness/scripts/a.py", "x = 1  # ZZ-17\n")
    code, out, err = run(tree, capsys)
    assert (code, err) == (0, "")
    assert "SPHarness/scripts/a.py" not in out
    assert run_json(tree, capsys)[1]["files"] == []


def test_an_empty_tree_passes(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(tree, capsys)[0] == 0


def test_any_trace_fails_with_its_line(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "SPHarness/docs/clean.md", "nothing here\n")
    put(tree, "SPHarness/scripts/a.py", "x = acme + acme\ny = 1\n  ZZ_7 Big Corp acme  \n")
    code, out, err = run(tree, capsys)
    assert (code, err) == (1, "")
    assert out.splitlines()[:3] == [
        "SPHarness/scripts/a.py: 5 traces",
        "  SPHarness/scripts/a.py:1: [acme ×2] x = acme + acme",
        "  SPHarness/scripts/a.py:3: [acme, Big Corp, prefix] ZZ_7 Big Corp acme",
    ]
    assert "clean.md" not in out


def test_the_files_are_sorted_by_path(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "SPHarness/tests/b.py", "acme\n")
    put(tree, "SPHarness/scripts/z.py", "acme acme\n")
    put(tree, "SPHarness/docs/m.md", "acme\n")
    _, data = run_json(tree, capsys)
    paths = ["SPHarness/docs/m.md", "SPHarness/scripts/z.py", "SPHarness/tests/b.py"]
    assert [item["path"] for item in data["files"]] == paths
    _, out, _ = run(tree, capsys)
    assert [line.split(":")[0] for line in out.splitlines() if line.endswith(" traces")][:3] == paths


def test_a_long_line_is_cut(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "SPHarness/scripts/a.py", "\t acme " + "x" * 200 + "\n")
    _, out, _ = run(tree, capsys)
    assert f"  SPHarness/scripts/a.py:1: [acme] {('acme ' + 'x' * 200)[:100]}\n" in out


def test_a_tree_with_no_prefix_stops(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """QS-620: without the prefix there is nothing true to count."""
    root = tmp_path / "bare"
    put(root, "SPHarness/scripts/a.py", "the pipeline\n")
    code, out, _ = run(root, capsys)
    assert code == 2
    assert json.loads(out)["detail"].startswith(f"{root / '.sph' / 'settings.json'}: project_prefix is missing")


# --------------------------------------------------------------------------- #
# AC-4 — what a trace is, and which files are read
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("text", "terms", "prefix"),
    [
        ("acme/x", {"acme": 1}, 0),
        ("x.acme", {"acme": 1}, 0),
        ("_acme", {"acme": 1}, 0),
        ("self.acme_widget", {"acme": 1}, 0),
        ("ACME Acme acme", {"acme": 3}, 0),
        ("acmes", {}, 0),
        ("bigacme", {}, 0),
        ("acme9", {}, 0),
        ("big  corp", {"Big Corp": 1}, 0),
        ("BigCorp", {}, 0),
        ("see ZZ-17", {}, 0),
        ("ZZ-17.story.md", {}, 1),
        ("ZZ_SESSIONS_DIR", {}, 1),
        ("zz and ZZTop", {}, 0),
        ("ZZ_7 and ZZ-17", {}, 1),
    ],
)
def test_what_counts(
    tree: Path, capsys: pytest.CaptureFixture[str], text: str, terms: dict[str, int], prefix: int
) -> None:
    put(tree, "SPHarness/scripts/a.py", text + "\n")
    _, data = run_json(tree, capsys)
    assert data["terms"] == {"acme": terms.get("acme", 0), "Big Corp": terms.get("Big Corp", 0)}
    assert data["prefix"] == prefix
    assert data["total"] == sum(terms.values()) + prefix


def test_a_past_task_reference_is_counted_apart(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "SPHarness/scripts/a.py", "(ZZ-17: x) see ZZ-18. and ZZ-19.story.md\n")
    _, data = run_json(tree, capsys)
    assert data["past_task_references"] == 2
    assert data["prefix"] == 1
    assert data["parts"]["SPHarness/**/*.py"]["past_task_references"] == 2


def test_a_two_word_term_across_lines_counts_once_on_its_first_line(
    tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    put(tree, "SPHarness/docs/a.md", "one\nthe Big\nCorp way\n")
    code, data = run_json(tree, capsys)
    assert data["terms"]["Big Corp"] == 1
    assert data["files"] == [
        {"path": "SPHarness/docs/a.md", "count": 1, "lines": [{"line": 2, "labels": ["Big Corp"]}]}
    ]


def test_terms_are_counted_independently(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "tree"
    write_settings(root, {"project_prefix": "ZZ", "project_terms": ["acme", "acme widget"]})
    put(root, "SPHarness/scripts/a.py", "acme widget acme\r\nacme\rwidget\n")
    _, data = run_json(root, capsys)
    assert data["terms"] == {"acme": 3, "acme widget": 2}
    assert data["files"][0]["lines"] == [
        {"line": 1, "labels": ["acme", "acme", "acme widget"]},
        {"line": 2, "labels": ["acme", "acme widget"]},
    ]


def test_the_pipeline_files_are_the_five_parts(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    read = [
        "SPHarness/scripts/a.py",
        "SPHarness/scripts/a\\b.py",
        "SPHarness/scripts/sub/deep/b.py",
        "SPHarness/scripts/agent_templates/t.md.j2",
        "SPHarness/scripts/worktree-setup.sh",
        "SPHarness/tests/sub/c.py",
        "SPHarness/docs/d.md",
        "SPHarness/docs/lanes/e.md",
        "SPHarness/README.md",
        "SPHarness/__init__.py",
        "SPHarness/scripts/agent_templates/sub/t.j2",
        "SPHarness/scripts/other.sh",
        ".claude/commands/sph-x.md",
    ]
    skipped = [
        "SPHarness/scripts/a.txt",
        "SPHarness/scripts/.hidden/f.py",
        "SPHarness/scripts/.f.py",
        "SPHarness/pytest.ini",
        "SPHarness/tests/data/a.json",
        "scripts/other.sh",
        "scripts/x.py",
        "SPHarness/tests/c.txt",
        "tests/other.py",
        "SPHarness/docs/.y/z.md",
        "SPHarness/docs/.z.md",
        "SPHarness/docs/a.txt",
        # QS-582 D6, D8: the project's pages are the project's.
        "docs/project/rules.md",
        "docs/other.md",
        ".sph/x.py",
        ".claude/commands/x.md",
        ".claude/commands/.sph-x.md",
        ".claude/commands/sub/sph-x.md",
        ".claude/agents/x.md",
    ]
    for path in read + skipped:
        put(tree, path, "acme\n")
    code, data = run_json(tree, capsys)
    assert sorted(item["path"] for item in data["files"]) == sorted(read)
    assert {label: part["files"] for label, part in data["parts"].items()} == {
        "SPHarness/**/*.py": 5,
        "SPHarness/**/*.j2": 2,
        "SPHarness/**/*.sh": 2,
        "SPHarness/**/*.md": 3,
        ".claude/commands/sph-*.md": 1,
    }
    assert code == 1


def test_a_term_spelled_like_the_prefix_label_keeps_its_own_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Review F-001: the prefix and a term named ``prefix`` are told apart by rank, not by label."""
    root = tmp_path / "tree"
    write_settings(root, {"project_prefix": "ZZ", "project_terms": ["prefix", "acme"]})
    put(root, "SPHarness/scripts/a.py", "ZZ prefix acme\n")
    _, data = run_json(root, capsys)
    assert (data["prefix"], data["terms"]) == (1, {"prefix": 1, "acme": 1})
    assert data["files"][0]["lines"] == [{"line": 1, "labels": ["prefix", "acme", "prefix"]}]


def test_a_byte_order_mark_does_not_hide_a_reference(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Review F-009: a file that starts with a BOM and a past-task reference."""
    target = tree / "SPHarness" / "scripts" / "a.py"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"\xef\xbb\xbfZZ-17 x\n")
    _, data = run_json(tree, capsys)
    assert (data["prefix"], data["past_task_references"]) == (0, 1)


def test_a_file_is_read_as_utf8_with_replacement(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tree / "SPHarness" / "scripts" / "a.py"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"\xff acme \xfe\n")
    _, data = run_json(tree, capsys)
    assert data["terms"]["acme"] == 1


# --------------------------------------------------------------------------- #
# AC-5 — the stops
# --------------------------------------------------------------------------- #


def _assert_stop(code: int, out: str, err: str, error: str, named: str) -> None:
    assert code == 2
    stop = json.loads(out)
    assert set(stop) == {"error", "detail"}
    assert stop["error"] == error
    assert named in stop["detail"]
    assert err == f"error: {error}: {stop['detail']}\n"


@pytest.mark.parametrize("mode", [[], ["--json"]])
def test_terms_in_the_local_file_stop(tree: Path, capsys: pytest.CaptureFixture[str], mode: list[str]) -> None:
    write_settings(tree, {"project_terms": ["acme"]}, "settings.local.json")
    _assert_stop(*run(tree, capsys, *mode), "bad project settings", "settings.local.json")


@pytest.mark.parametrize("term", ["zZ", "ZZ_SESSIONS_DIR", "zz-17"])
def test_a_term_holding_the_prefix_stops(tmp_path: Path, capsys: pytest.CaptureFixture[str], term: str) -> None:
    root = tmp_path / "tree"
    write_settings(root, {"project_prefix": "ZZ", "project_terms": ["acme", term]})
    _assert_stop(*run(root, capsys), "bad project settings", "settings.json")


@pytest.mark.parametrize("term", ISSUE_TERMS)
def test_a_term_outside_the_rule_stops(tree: Path, capsys: pytest.CaptureFixture[str], term: str) -> None:
    """Review F-020, F-021, F-022 of QS-545: a term that cannot be counted as written stops it."""
    write_settings(tree, {"project_prefix": "ZZ", "project_terms": ["acme", term]})
    named = f"settings.json: project_terms: {json.dumps(term)} must be printable ASCII"
    _assert_stop(*run(tree, capsys), "bad project settings", named)


@pytest.mark.parametrize("mode", [[], ["--json"]])
def test_an_unreadable_file_stops(tree: Path, capsys: pytest.CaptureFixture[str], mode: list[str]) -> None:
    """Review F-002: a file that cannot be read is no trace: exit 2, the stop naming it."""
    target = put(tree, "SPHarness/scripts/a.py", "acme\n")
    target.chmod(0)
    try:
        if os.access(target, os.R_OK):
            pytest.skip("this user reads any file")
        _assert_stop(*run(tree, capsys, *mode), "unreadable file", "SPHarness/scripts/a.py")
    finally:
        target.chmod(0o644)


def test_an_unreadable_directory_stops(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Review F-011: its files are not taken for clean."""
    put(tree, "SPHarness/scripts/b.py", "acme acme\n")
    put(tree, "SPHarness/scripts/sub/a.py", "acme\n")
    sub = tree / "SPHarness" / "scripts" / "sub"
    sub.chmod(0)
    try:
        if os.access(sub, os.R_OK):
            pytest.skip("this user reads any directory")
        _assert_stop(*run(tree, capsys), "unreadable directory", "SPHarness/scripts/sub")
        _assert_stop(*run(tree, capsys, "--json"), "unreadable directory", "SPHarness/scripts/sub")
    finally:
        sub.chmod(0o755)


def test_a_part_under_an_unsearchable_parent_stops(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Review F-011 reopened: a part directory that cannot be looked at is not a missing one."""
    put(tree, ".claude/commands/sph-a.md", "acme\n")
    parent = tree / ".claude"
    parent.chmod(0)
    try:
        if os.access(parent, os.X_OK):
            pytest.skip("this user searches any directory")
        _assert_stop(*run(tree, capsys, "--json"), "unreadable directory", ".claude/commands")
    finally:
        parent.chmod(0o755)


def test_a_listable_but_unsearchable_directory_stops(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Review F-011 reopened: its names are listed, but its files cannot be looked at."""
    put(tree, "SPHarness/scripts/b.py", "acme\n")
    put(tree, "SPHarness/scripts/sub/a.py", "acme\n")
    sub = tree / "SPHarness" / "scripts" / "sub"
    sub.chmod(0o444)
    try:
        if os.access(sub, os.X_OK):
            pytest.skip("this user searches any directory")
        _assert_stop(*run(tree, capsys, "--json"), "unreadable file", "SPHarness/scripts/sub/a.py")
    finally:
        sub.chmod(0o755)


def test_a_part_path_that_is_a_file_has_no_file(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "SPHarness/scripts/a.py", "clean\n")
    put(tree, ".claude/commands", "not a directory\n")
    assert run(tree, capsys)[0] == 0


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")
def test_a_name_that_is_no_regular_file_is_not_read(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "SPHarness/scripts/a.py", "acme\n")
    os.mkfifo(tree / "SPHarness" / "scripts" / "pipe.py")
    code, data = run_json(tree, capsys)
    assert (code, data["parts"]["SPHarness/**/*.py"]["files"]) == (1, 1)


def test_a_missing_part_directory_is_no_error(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "SPHarness/scripts/a.py", "clean\n")
    assert not (tree / ".claude").exists()
    assert run(tree, capsys)[0] == 0


def test_a_file_gone_before_its_read_stops(
    tree: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    put(tree, "SPHarness/scripts/a.py", "acme\n")

    def gone(path: Path) -> str:
        raise FileNotFoundError(2, "No such file or directory", str(path))

    monkeypatch.setattr(_pt(), "read_text", gone)
    _assert_stop(*run(tree, capsys), "unreadable file", "SPHarness/scripts/a.py")


@pytest.mark.parametrize("what", ["missing", "file"])
def test_a_root_that_is_no_directory_stops(tmp_path: Path, capsys: pytest.CaptureFixture[str], what: str) -> None:
    root = tmp_path / "x"
    if what == "file":
        root.write_text("x", encoding="utf-8")
    _assert_stop(*run(root, capsys), "directory not found", str(root))
    _assert_stop(*run(root, capsys, "--json"), "directory not found", str(root))


# --------------------------------------------------------------------------- #
# AC-6 — the JSON object and the summary
# --------------------------------------------------------------------------- #


def test_the_json_object(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "SPHarness/scripts/a.py", "acme acme ZZ_1\nsee ZZ-4\n")
    put(tree, "SPHarness/scripts/b.py", "clean\n")
    put(tree, "SPHarness/tests/t.py", "Big Corp\n")
    code, data = run_json(tree, capsys)
    assert code == 1
    assert data == {
        "ok": False,
        "total": 4,
        "past_task_references": 1,
        "prefix": 1,
        "terms": {"acme": 2, "Big Corp": 1},
        "parts": {
            label: {"files": 0, "files_with_traces": 0, "traces": 0, "past_task_references": 0} for label in PARTS
        }
        | {
            "SPHarness/**/*.py": {"files": 3, "files_with_traces": 2, "traces": 4, "past_task_references": 1},
        },
        "files": [
            {
                "path": "SPHarness/scripts/a.py",
                "count": 3,
                "lines": [{"line": 1, "labels": ["acme", "acme", "prefix"]}],
            },
            {"path": "SPHarness/tests/t.py", "count": 1, "lines": [{"line": 1, "labels": ["Big Corp"]}]},
        ],
    }
    assert list(data["parts"]) == PARTS


def test_the_text_summary(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "SPHarness/scripts/a.py", "acme acme ZZ_1\nsee ZZ-4\n")
    put(tree, "SPHarness/tests/t.py", "Big Corp\n")
    code, out, _ = run(tree, capsys)
    assert code == 1
    assert out.splitlines() == [
        "SPHarness/scripts/a.py: 3 traces",
        "  SPHarness/scripts/a.py:1: [acme ×2, prefix] acme acme ZZ_1",
        "SPHarness/tests/t.py: 1 traces",
        "  SPHarness/tests/t.py:1: [Big Corp] Big Corp",
        "SPHarness/**/*.py: 2 files, 4 traces in 2 files, 1 past-task references",
        "SPHarness/**/*.j2: 0 files, 0 traces in 0 files, 0 past-task references",
        "SPHarness/**/*.sh: 0 files, 0 traces in 0 files, 0 past-task references",
        "SPHarness/**/*.md: 0 files, 0 traces in 0 files, 0 past-task references",
        ".claude/commands/sph-*.md: 0 files, 0 traces in 0 files, 0 past-task references",
        "prefix: 1 traces",
        "term acme: 2 traces",
        "term Big Corp: 1 traces",
        "total: 4 traces, 1 past-task references",
    ]


def test_the_help_runs(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        _pt().main(["--help"])
    assert exc.value.code == 0
    assert "--json" in capsys.readouterr().out

"""Tests for ``scripts/qs/project_traces.py`` (<prefix>-545): the ratchet on the project's traces in the pipeline.

Each test builds a small tree in ``tmp_path`` whose tracked settings give
the prefix ``ZZ`` and invented terms, and calls ``main``; one test runs the
check on the repository itself. The whole module reads the real settings
(``real_task_names``): the in-process ``task_names.names`` would otherwise
answer the default prefix whatever the tree.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from tests.qs.conftest import write_settings

pytestmark = pytest.mark.real_task_names

REPO_ROOT = Path(__file__).resolve().parents[2]
BASELINE = ".qs/traces-baseline.json"
TERMS = ["acme", "Big Corp"]
PARTS = [
    "scripts/qs/**/*.py",
    "scripts/qs/agent_templates/*.j2",
    "scripts/worktree-setup.sh",
    "tests/qs/**/*.py",
    "docs/workflow/**/*.md",
    ".claude/commands/*.md",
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


def put_baseline(root: Path, counts: dict[str, int] | str) -> Path:
    text = counts if isinstance(counts, str) else json.dumps(counts)
    return put(root, BASELINE, text)


def run(root: Path, capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, str, str]:
    code = _pt().main(["--root", str(root), *args])
    out, err = capsys.readouterr()
    return code, out, err


def run_json(root: Path, capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, dict[str, Any]]:
    code, out, _ = run(root, capsys, "--json", *args)
    return code, json.loads(out)


# --------------------------------------------------------------------------- #
# AC-1 — the repository is within its baseline
# --------------------------------------------------------------------------- #


def test_the_pipeline_is_within_its_baseline(capsys: pytest.CaptureFixture[str]) -> None:
    code = _pt().main([])
    out, _ = capsys.readouterr()
    assert code == 0, out
    baseline = json.loads((REPO_ROOT / BASELINE).read_text(encoding="utf-8"))
    assert "scripts/qs/project_traces.py" not in baseline
    assert "tests/qs/test_project_traces.py" not in baseline


# --------------------------------------------------------------------------- #
# AC-2 — a rise, a new file, a fall, a file gone, no baseline
# --------------------------------------------------------------------------- #


def test_a_tree_at_its_baseline_passes(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "scripts/qs/a.py", "x = acme + acme\n")
    put_baseline(tree, {"scripts/qs/a.py": 2})
    code, out, err = run(tree, capsys)
    assert code == 0
    assert err == ""
    assert "note:" not in out
    assert "scripts/qs/a.py:" not in out


def test_a_rise_fails_with_every_trace_line(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "scripts/qs/a.py", "x = acme + acme\ny = 1\n  ZZ_7 Big Corp acme  \n")
    put_baseline(tree, {"scripts/qs/a.py": 2})
    code, out, _ = run(tree, capsys)
    assert code == 1
    lines = out.splitlines()
    start = lines.index("scripts/qs/a.py: 5 traces, baseline 2")
    assert lines[start + 1 : start + 3] == [
        "  scripts/qs/a.py:1: [acme ×2] x = acme + acme",
        "  scripts/qs/a.py:3: [acme, Big Corp, prefix] ZZ_7 Big Corp acme",
    ]


def test_a_new_traced_file_fails(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "docs/workflow/new.md", "Big Corp\n")
    put(tree, "docs/workflow/clean.md", "nothing here\n")
    put_baseline(tree, {})
    code, out, _ = run(tree, capsys)
    assert code == 1
    assert "docs/workflow/new.md: 1 traces, not in the baseline\n  docs/workflow/new.md:1: [Big Corp] Big Corp\n" in out
    assert "clean.md" not in out


def test_the_failing_files_are_sorted_by_path(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "tests/qs/b.py", "acme\n")
    put(tree, "scripts/qs/z.py", "acme acme\n")
    put(tree, "docs/workflow/m.md", "acme\n")
    put_baseline(tree, {"scripts/qs/z.py": 1})
    code, data = run_json(tree, capsys)
    assert code == 1
    code, out, _ = run(tree, capsys)
    headers = [line for line in out.splitlines() if line.endswith(("not in the baseline", "baseline 1"))]
    assert headers == [
        "docs/workflow/m.md: 1 traces, not in the baseline",
        "scripts/qs/z.py: 2 traces, baseline 1",
        "tests/qs/b.py: 1 traces, not in the baseline",
    ]
    assert [item["path"] for item in data["new_files"]] == ["docs/workflow/m.md", "tests/qs/b.py"]


def test_a_long_line_is_cut(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "scripts/qs/a.py", "\t acme " + "x" * 200 + "\n")
    put_baseline(tree, {})
    _, out, _ = run(tree, capsys)
    assert f"  scripts/qs/a.py:1: [acme] {('acme ' + 'x' * 200)[:100]}\n" in out


def test_a_fall_passes_with_a_note(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "scripts/qs/a.py", "acme\n")
    put_baseline(tree, {"scripts/qs/a.py": 3, "scripts/qs/gone.py": 2})
    code, out, _ = run(tree, capsys)
    assert code == 0
    assert "note: scripts/qs/a.py: 1 traces, baseline 3; run python scripts/qs/project_traces.py --lower\n" in out
    assert "note: scripts/qs/gone.py: 0 traces, baseline 2; run python scripts/qs/project_traces.py --lower\n" in out
    code, data = run_json(tree, capsys)
    assert data["ok"] is True
    assert data["lowerable"] == [
        {"path": "scripts/qs/a.py", "count": 1, "baseline": 3},
        {"path": "scripts/qs/gone.py", "count": 0, "baseline": 2},
    ]


def test_no_baseline_fails_every_traced_file(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "scripts/qs/a.py", "acme\n")
    put(tree, "tests/qs/b.py", "clean\n")
    code, out, _ = run(tree, capsys)
    assert code == 1
    assert "scripts/qs/a.py: 1 traces, not in the baseline" in out
    assert "no baseline: run python scripts/qs/project_traces.py --lower to create .qs/traces-baseline.json\n" in out
    assert not (tree / BASELINE).exists()
    code, data = run_json(tree, capsys)
    assert (code, data["ok"], data["baseline_found"]) == (1, False, False)


def test_an_empty_tree_without_baseline_still_says_so(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Review F-010: an absent baseline fails even with nothing traced, and the output says how to create it."""
    code, out, _ = run(tree, capsys)
    assert code == 1
    assert out.splitlines()[0] == (
        "no baseline: run python scripts/qs/project_traces.py --lower to create .qs/traces-baseline.json"
    )


# --------------------------------------------------------------------------- #
# AC-3 — --lower
# --------------------------------------------------------------------------- #


def test_lower_refuses_a_rise(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "scripts/qs/a.py", "acme acme\n")
    put(tree, "scripts/qs/b.py", "acme\n")
    path = put_baseline(tree, {"scripts/qs/a.py": 1, "scripts/qs/b.py": 5})
    before = path.read_bytes()
    code, out, _ = run(tree, capsys, "--lower")
    assert code == 1
    assert "baseline not lowered: counts would rise\n" in out
    assert "scripts/qs/a.py: 2 traces, baseline 1" in out
    assert "note:" not in out  # review F-014: a refused --lower never invites --lower again
    assert path.read_bytes() == before
    code, data = run_json(tree, capsys, "--lower")
    assert (code, data["ok"], data["lowered"]) == (1, False, "refused")
    assert data["lowerable"] == [{"path": "scripts/qs/b.py", "count": 1, "baseline": 5}]
    assert path.read_bytes() == before


def test_lower_refuses_a_new_file(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "scripts/qs/a.py", "acme\n")
    path = put_baseline(tree, "{}")
    code, out, _ = run(tree, capsys, "--lower")
    assert code == 1
    assert "baseline not lowered: files outside the baseline have traces\n" in out
    assert path.read_text(encoding="utf-8") == "{}"


def test_lower_names_both_causes(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Review F-014: the refusal names its cause; the lowerable file gets no note inviting --lower."""
    put(tree, "scripts/qs/a.py", "acme acme\n")
    put(tree, "scripts/qs/b.py", "acme\n")
    put(tree, "docs/workflow/n.md", "acme\n")
    put_baseline(tree, {"scripts/qs/a.py": 1, "scripts/qs/b.py": 2})
    code, out, _ = run(tree, capsys, "--lower")
    assert code == 1
    assert "baseline not lowered: counts would rise and files outside the baseline have traces\n" in out
    assert "note:" not in out


def test_lower_lowers_and_drops_zeros(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "scripts/qs/a.py", "acme acme\n")
    put(tree, "tests/qs/b.py", "acme\n")
    put(tree, "scripts/qs/c.py", "acme\n")
    path = put_baseline(tree, {"tests/qs/b.py": 1, "scripts/qs/a.py": 3, "scripts/qs/gone.py": 1, "scripts/qs/c.py": 1})
    code, out, _ = run(tree, capsys, "--lower")
    assert code == 0
    assert "baseline lowered: 2 files changed\n" in out
    assert "note:" not in out
    assert path.read_text(encoding="utf-8") == (
        '{\n  "scripts/qs/a.py": 2,\n  "scripts/qs/c.py": 1,\n  "tests/qs/b.py": 1\n}\n'
    )
    assert sorted(p.name for p in path.parent.iterdir()) == ["settings.json", "traces-baseline.json"]


def test_lower_with_json_gives_the_state_after_the_write(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "scripts/qs/a.py", "acme\n")
    put_baseline(tree, {"scripts/qs/a.py": 4})
    code, data = run_json(tree, capsys, "--lower")
    assert code == 0
    assert data["ok"] is True
    assert data["lowered"] == "lowered"
    assert data["baseline_found"] is True
    assert data["rises"] == data["new_files"] == data["lowerable"] == []


def test_lower_writes_an_absent_baseline(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "scripts/qs/a.py", "acme\n")
    put(tree, ".claude/commands/x.md", "Big Corp, acme\n")
    code, out, _ = run(tree, capsys, "--lower")
    assert code == 0
    assert "baseline written: 2 files\n" in out
    assert "no baseline:" not in out
    assert "not in the baseline" not in out
    assert json.loads((tree / BASELINE).read_text(encoding="utf-8")) == {
        ".claude/commands/x.md": 2,
        "scripts/qs/a.py": 1,
    }


def test_lower_creates_the_settings_directory(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    import task_names  # type: ignore[import-not-found]

    root = tmp_path / "bare"
    put(root, "scripts/qs/a.py", f"the {task_names.PROJECT_PREFIX} pipeline\n")
    code, data = run_json(root, capsys, "--lower")
    assert (code, data["lowered"], data["baseline_found"], data["ok"]) == (0, "written", False, True)
    assert json.loads((root / BASELINE).read_text(encoding="utf-8")) == {"scripts/qs/a.py": 1}
    assert data["terms"] == {}
    assert data["prefix"] == 1


def test_lower_leaves_an_unchanged_baseline_as_it_is(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "scripts/qs/a.py", "acme\n")
    path = put_baseline(tree, '{"scripts/qs/a.py":1}')
    code, out, _ = run(tree, capsys, "--lower")
    assert code == 0
    assert "baseline up to date\n" in out
    assert path.read_text(encoding="utf-8") == '{"scripts/qs/a.py":1}'
    code, data = run_json(tree, capsys, "--lower")
    assert data["lowered"] == "unchanged"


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
    put(tree, "scripts/qs/a.py", text + "\n")
    _, data = run_json(tree, capsys)
    assert data["terms"] == {"acme": terms.get("acme", 0), "Big Corp": terms.get("Big Corp", 0)}
    assert data["prefix"] == prefix
    assert data["total"] == sum(terms.values()) + prefix


def test_a_past_task_reference_is_counted_apart(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "scripts/qs/a.py", "(ZZ-17: x) see ZZ-18. and ZZ-19.story.md\n")
    _, data = run_json(tree, capsys)
    assert data["past_task_references"] == 2
    assert data["prefix"] == 1
    assert data["parts"]["scripts/qs/**/*.py"]["past_task_references"] == 2


def test_a_two_word_term_across_lines_counts_once_on_its_first_line(
    tree: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    put(tree, "docs/workflow/a.md", "one\nthe Big\nCorp way\n")
    code, data = run_json(tree, capsys)
    assert data["terms"]["Big Corp"] == 1
    assert data["new_files"] == [
        {"path": "docs/workflow/a.md", "count": 1, "lines": [{"line": 2, "labels": ["Big Corp"]}]}
    ]


def test_terms_are_counted_independently(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "tree"
    write_settings(root, {"project_prefix": "ZZ", "project_terms": ["acme", "acme widget"]})
    put(root, "scripts/qs/a.py", "acme widget acme\r\nacme\rwidget\n")
    _, data = run_json(root, capsys)
    assert data["terms"] == {"acme": 3, "acme widget": 2}
    assert data["new_files"][0]["lines"] == [
        {"line": 1, "labels": ["acme", "acme", "acme widget"]},
        {"line": 2, "labels": ["acme", "acme widget"]},
    ]


def test_the_pipeline_files_are_the_six_parts(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    read = [
        "scripts/qs/a.py",
        "scripts/qs/sub/deep/b.py",
        "scripts/qs/agent_templates/t.md.j2",
        "scripts/worktree-setup.sh",
        "tests/qs/sub/c.py",
        "docs/workflow/d.md",
        "docs/workflow/lanes/e.md",
        ".claude/commands/x.md",
    ]
    skipped = [
        "scripts/qs/a.txt",
        "scripts/qs/.hidden/f.py",
        "scripts/qs/.f.py",
        "scripts/qs/agent_templates/sub/t.j2",
        "scripts/other.sh",
        "scripts/x.py",
        "tests/qs/c.txt",
        "tests/other.py",
        "docs/workflow/.y/z.md",
        "docs/workflow/.z.md",
        "docs/workflow/a.txt",
        "docs/workflow/project-rules.md",
        "docs/workflow/project-context.md",
        "docs/other.md",
        ".claude/commands/.x.md",
        ".claude/commands/sub/x.md",
        ".claude/agents/x.md",
    ]
    for path in read + skipped:
        put(tree, path, "acme\n")
    code, data = run_json(tree, capsys)
    assert sorted(item["path"] for item in data["new_files"]) == sorted(read)
    assert {label: part["files"] for label, part in data["parts"].items()} == {
        "scripts/qs/**/*.py": 2,
        "scripts/qs/agent_templates/*.j2": 1,
        "scripts/worktree-setup.sh": 1,
        "tests/qs/**/*.py": 1,
        "docs/workflow/**/*.md": 2,
        ".claude/commands/*.md": 1,
    }
    put_baseline(tree, {path: 1 for path in read})
    assert run(tree, capsys)[0] == 0


def test_a_term_spelled_like_the_prefix_label_keeps_its_own_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Review F-001: the prefix and a term named ``prefix`` are told apart by rank, not by label."""
    root = tmp_path / "tree"
    write_settings(root, {"project_prefix": "ZZ", "project_terms": ["prefix", "acme"]})
    put(root, "scripts/qs/a.py", "ZZ prefix acme\n")
    _, data = run_json(root, capsys)
    assert (data["prefix"], data["terms"]) == (1, {"prefix": 1, "acme": 1})
    assert data["new_files"][0]["lines"] == [{"line": 1, "labels": ["prefix", "acme", "prefix"]}]


def test_a_byte_order_mark_does_not_hide_a_reference(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Review F-009: a file that starts with a BOM and a past-task reference."""
    target = tree / "scripts" / "qs" / "a.py"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"\xef\xbb\xbfZZ-17 x\n")
    _, data = run_json(tree, capsys)
    assert (data["prefix"], data["past_task_references"]) == (0, 1)


def test_a_file_is_read_as_utf8_with_replacement(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = tree / "scripts" / "qs" / "a.py"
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


@pytest.mark.parametrize("mode", [[], ["--json"], ["--lower"]])
def test_terms_in_the_local_file_stop(tree: Path, capsys: pytest.CaptureFixture[str], mode: list[str]) -> None:
    write_settings(tree, {"project_terms": ["acme"]}, "settings.local.json")
    _assert_stop(*run(tree, capsys, *mode), "bad project settings", "settings.local.json")


@pytest.mark.parametrize("term", ["zZ", "ZZ_SESSIONS_DIR", "zz-17"])
def test_a_term_holding_the_prefix_stops(tmp_path: Path, capsys: pytest.CaptureFixture[str], term: str) -> None:
    root = tmp_path / "tree"
    write_settings(root, {"project_prefix": "ZZ", "project_terms": ["acme", term]})
    _assert_stop(*run(root, capsys), "bad project settings", "settings.json")


@pytest.mark.parametrize(
    "term",
    [
        pytest.param("Big\tCorp", id="tab"),
        pytest.param("Home\nAssistant", id="newline"),
        pytest.param("Big\u00a0Corp", id="nbsp"),
        pytest.param("Big  Corp", id="two-spaces"),
        pytest.param("545 fix", id="leading-digits"),
        pytest.param("17", id="digits"),
        pytest.param("\u00e9nergie", id="non-ascii"),
    ],
)
def test_a_term_outside_the_rule_stops(tree: Path, capsys: pytest.CaptureFixture[str], term: str) -> None:
    """Review F-020, F-021, F-022 of QS-545: a term the ratchet cannot count as written stops it."""
    write_settings(tree, {"project_prefix": "ZZ", "project_terms": ["acme", term]})
    named = f"settings.json: project_terms: {json.dumps(term)} must be printable ASCII"
    _assert_stop(*run(tree, capsys), "bad project settings", named)


@pytest.mark.parametrize("mode", [[], ["--json"]])
def test_an_unreadable_file_stops(tree: Path, capsys: pytest.CaptureFixture[str], mode: list[str]) -> None:
    """Review F-002: a file that cannot be read is no rise: exit 2, the stop naming it."""
    put_baseline(tree, {})
    target = put(tree, "scripts/qs/a.py", "acme\n")
    target.chmod(0)
    try:
        if os.access(target, os.R_OK):
            pytest.skip("this user reads any file")
        _assert_stop(*run(tree, capsys, *mode), "unreadable file", "scripts/qs/a.py")
    finally:
        target.chmod(0o644)


def test_an_unreadable_directory_stops(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Review F-011: its files are not counted 0, which --lower would drop from the baseline."""
    put(tree, "scripts/qs/b.py", "acme acme\n")
    put(tree, "scripts/qs/sub/a.py", "acme\n")
    path = put_baseline(tree, {"scripts/qs/b.py": 2, "scripts/qs/sub/a.py": 1})
    before = path.read_bytes()
    sub = tree / "scripts" / "qs" / "sub"
    sub.chmod(0)
    try:
        if os.access(sub, os.R_OK):
            pytest.skip("this user reads any directory")
        _assert_stop(*run(tree, capsys), "unreadable directory", "scripts/qs/sub")
        _assert_stop(*run(tree, capsys, "--lower"), "unreadable directory", "scripts/qs/sub")
        assert path.read_bytes() == before
    finally:
        sub.chmod(0o755)


def test_a_part_under_an_unsearchable_parent_stops(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Review F-011 reopened: a part directory that cannot be looked at is not a missing one."""
    put(tree, "tests/qs/a.py", "acme\n")
    path = put_baseline(tree, {"tests/qs/a.py": 1})
    before = path.read_bytes()
    parent = tree / "tests"
    parent.chmod(0)
    try:
        if os.access(parent, os.X_OK):
            pytest.skip("this user searches any directory")
        _assert_stop(*run(tree, capsys, "--lower"), "unreadable directory", "tests/qs")
        assert path.read_bytes() == before
    finally:
        parent.chmod(0o755)


def test_a_listable_but_unsearchable_directory_stops(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Review F-011 reopened: its names are listed, but its files cannot be looked at."""
    put(tree, "scripts/qs/b.py", "acme\n")
    put(tree, "scripts/qs/sub/a.py", "acme\n")
    path = put_baseline(tree, {"scripts/qs/b.py": 1, "scripts/qs/sub/a.py": 1})
    before = path.read_bytes()
    sub = tree / "scripts" / "qs" / "sub"
    sub.chmod(0o444)
    try:
        if os.access(sub, os.X_OK):
            pytest.skip("this user searches any directory")
        _assert_stop(*run(tree, capsys, "--lower"), "unreadable file", "scripts/qs/sub/a.py")
        assert path.read_bytes() == before
    finally:
        sub.chmod(0o755)


def test_a_part_path_that_is_a_file_has_no_file(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "scripts/qs/a.py", "acme\n")
    put(tree, ".claude/commands", "not a directory\n")
    put_baseline(tree, {"scripts/qs/a.py": 1})
    assert run(tree, capsys)[0] == 0


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no named pipes here")
def test_a_name_that_is_no_regular_file_is_not_read(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "scripts/qs/a.py", "acme\n")
    os.mkfifo(tree / "scripts" / "qs" / "pipe.py")
    put_baseline(tree, {"scripts/qs/a.py": 1})
    code, data = run_json(tree, capsys)
    assert (code, data["parts"]["scripts/qs/**/*.py"]["files"]) == (0, 1)


def test_a_missing_part_directory_is_no_error(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "scripts/qs/a.py", "acme\n")
    put_baseline(tree, {"scripts/qs/a.py": 1})
    assert not (tree / ".claude").exists()
    assert run(tree, capsys)[0] == 0


def test_a_file_gone_before_its_read_stops(
    tree: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    put_baseline(tree, {})
    put(tree, "scripts/qs/a.py", "acme\n")

    def gone(path: Path) -> str:
        raise FileNotFoundError(2, "No such file or directory", str(path))

    monkeypatch.setattr(_pt(), "read_text", gone)
    _assert_stop(*run(tree, capsys), "unreadable file", "scripts/qs/a.py")


def test_a_baseline_that_cannot_be_written_stops(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Review F-003: exit 2, no temporary file left in ``.qs/``."""
    put(tree, "scripts/qs/a.py", "acme\n")
    settings_dir = tree / ".qs"
    settings_dir.chmod(0o555)
    try:
        if os.access(settings_dir, os.W_OK):
            pytest.skip("this user writes anywhere")
        _assert_stop(*run(tree, capsys, "--lower"), "baseline not written", BASELINE)
        assert sorted(p.name for p in settings_dir.iterdir()) == ["settings.json"]
    finally:
        settings_dir.chmod(0o755)


def test_the_baseline_gets_the_mode_of_a_plain_file(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "scripts/qs/a.py", "acme\n")
    assert run(tree, capsys, "--lower")[0] == 0
    umask = os.umask(0)
    os.umask(umask)
    assert (tree / BASELINE).stat().st_mode & 0o777 == 0o666 & ~umask


@pytest.mark.parametrize(
    "content",
    [
        "not json",
        "[]",
        '"x"',
        '{"scripts/qs/a.py": 1, "scripts/qs/a.py": 1}',
        '{"scripts/qs/a.py": 0}',
        '{"scripts/qs/a.py": -1}',
        '{"scripts/qs/a.py": true}',
        '{"scripts/qs/a.py": 1.5}',
        '{"scripts/qs/a.py": "1"}',
        '{"scripts/qs/a.py": null}',
        '{"docs/workflow/.y/z.md": 1}',
        '{".claude/commands/sub/x.md": 1}',
        '{"./scripts/qs/x.py": 1}',
        '{"/scripts/qs/x.py": 1}',
        '{"scripts/qs/../qs/x.py": 1}',
        '{"scripts/qs//x.py": 1}',
        '{"scripts/qs\\\\x.py": 1}',
        '{"scripts/qs/x.txt": 1}',
        '{"scripts/qs/agent_templates/sub/t.j2": 1}',
        '{"docs/workflow/project-rules.md": 1}',
        '{"docs/workflow/project-context.md": 1}',
        '{"scripts/worktree-setup.sh/x": 1}',
        '{"": 1}',
        "[" * 100_000 + "]" * 100_000,
    ],
)
def test_a_bad_baseline_stops(tree: Path, capsys: pytest.CaptureFixture[str], content: str) -> None:
    put_baseline(tree, content)
    _assert_stop(*run(tree, capsys), "bad baseline", BASELINE)
    code, out, err = run(tree, capsys, "--lower")
    _assert_stop(code, out, err, "bad baseline", BASELINE)
    assert (tree / BASELINE).read_text(encoding="utf-8") == content


def test_a_baseline_that_is_not_utf8_stops(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tree / BASELINE).write_bytes(b'{"\xff": 1}')
    _assert_stop(*run(tree, capsys, "--json"), "bad baseline", BASELINE)


def test_a_baseline_that_cannot_be_read_stops(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tree / BASELINE).mkdir()
    _assert_stop(*run(tree, capsys), "bad baseline", BASELINE)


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
    put(tree, "scripts/qs/a.py", "acme acme ZZ_1\nsee ZZ-4\n")
    put(tree, "scripts/qs/b.py", "clean\n")
    put(tree, "tests/qs/t.py", "Big Corp\n")
    put_baseline(tree, {"scripts/qs/a.py": 2, "tests/qs/t.py": 1, "docs/workflow/gone.md": 1})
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
            "scripts/qs/**/*.py": {"files": 2, "files_with_traces": 1, "traces": 3, "past_task_references": 1},
            "tests/qs/**/*.py": {"files": 1, "files_with_traces": 1, "traces": 1, "past_task_references": 0},
        },
        "baseline_found": True,
        "rises": [
            {
                "path": "scripts/qs/a.py",
                "count": 3,
                "baseline": 2,
                "lines": [{"line": 1, "labels": ["acme", "acme", "prefix"]}],
            }
        ],
        "new_files": [],
        "lowerable": [{"path": "docs/workflow/gone.md", "count": 0, "baseline": 1}],
        "lowered": None,
    }
    assert list(data["parts"]) == PARTS


def test_the_text_summary(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "scripts/qs/a.py", "acme acme ZZ_1\nsee ZZ-4\n")
    put(tree, "tests/qs/t.py", "Big Corp\n")
    put_baseline(tree, {"scripts/qs/a.py": 3, "tests/qs/t.py": 1})
    code, out, _ = run(tree, capsys)
    assert code == 0
    assert out.splitlines() == [
        "scripts/qs/**/*.py: 1 files, 3 traces in 1 files, 1 past-task references",
        "scripts/qs/agent_templates/*.j2: 0 files, 0 traces in 0 files, 0 past-task references",
        "scripts/worktree-setup.sh: 0 files, 0 traces in 0 files, 0 past-task references",
        "tests/qs/**/*.py: 1 files, 1 traces in 1 files, 0 past-task references",
        "docs/workflow/**/*.md: 0 files, 0 traces in 0 files, 0 past-task references",
        ".claude/commands/*.md: 0 files, 0 traces in 0 files, 0 past-task references",
        "prefix: 1 traces",
        "term acme: 2 traces",
        "term Big Corp: 1 traces",
        "total: 4 traces, 1 past-task references",
    ]


def test_the_text_order(tree: Path, capsys: pytest.CaptureFixture[str]) -> None:
    put(tree, "scripts/qs/a.py", "acme\n")
    put(tree, "scripts/qs/b.py", "acme acme\n")
    put_baseline(tree, {"scripts/qs/a.py": 2, "scripts/qs/b.py": 3})
    code, out, _ = run(tree, capsys, "--lower")
    assert code == 0
    lines = out.splitlines()
    assert lines[0] == "baseline lowered: 2 files changed"
    assert lines[1].startswith("scripts/qs/**/*.py:")
    put(tree, "scripts/qs/c.py", "acme\n")
    put(tree, "scripts/qs/b.py", "acme\n")
    code, out, _ = run(tree, capsys)
    lines = out.splitlines()
    assert lines[:3] == [
        "scripts/qs/c.py: 1 traces, not in the baseline",
        "  scripts/qs/c.py:1: [acme] acme",
        "note: scripts/qs/b.py: 1 traces, baseline 2; run python scripts/qs/project_traces.py --lower",
    ]
    assert lines[3].startswith("scripts/qs/**/*.py:")


def test_the_help_runs(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        _pt().main(["--help"])
    assert exc.value.code == 0
    assert "--lower" in capsys.readouterr().out

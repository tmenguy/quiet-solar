"""Tests for ``SPHarness/scripts/check_doc_drift.py``.

The drift checker exists so the doc hierarchy under ``docs/product/``
stays anchored to the source files it claims to ``covers:``. Every
test here drives the script through an isolated ``tmp_path`` repo —
no dependency on the real ``docs/product/`` contents (which don't
exist yet at the time these tests were written).

The 12 acceptance-criterion tests from AC-8 are present and named
verbatim. A handful of additional tests cover branches that the
named 12 don't reach (``--paths``-less mode that calls git, the
non-JSON text output paths, the "covers not a list" malformed
branch, etc.) so the script reaches 100% coverage without any
``# pragma: no cover`` markers (AC-8 requirement).

The autouse ``_add_harness_scripts_to_syspath`` fixture in
``SPHarness/tests/conftest.py`` puts ``SPHarness/scripts/`` on ``sys.path``, so
tests can ``import check_doc_drift`` in-process — both faster than
subprocess and visible to coverage measurement.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS
from SPHarness.tests._sample import SAMPLE_BASE, SAMPLE_NAMES, SAMPLE_PRODUCT, SAMPLE_TESTS
from SPHarness.tests.conftest import git_commit_all, write_settings

# Module-level constant for the script's path (review-fix #01 N5): a future
# move of the script produces a clear ``script_path.is_file()`` failure
# instead of an opaque ``ModuleNotFoundError`` deep inside ``runpy``.
CHECK_DOC_DRIFT_PATH = HARNESS_SCRIPTS / "check_doc_drift.py"


# ---------------------------------------------------------------------------
# Test helpers


def _setup_repo(tmp_path: Path) -> Path:
    """Create a minimal ``repo_root`` layout under ``tmp_path``.

    The drift checker expects ``docs/product/`` and the tracked product
    (the sample's, ``src/sample/``) to live at the repo root. We
    materialize both directories so the tests can drop docs and
    source files into them without further setup.
    """
    (tmp_path / "docs" / "product").mkdir(parents=True)
    (tmp_path / SAMPLE_PRODUCT).mkdir(parents=True)
    return tmp_path


def _make_source(repo: Path, rel: str) -> Path:
    """Touch a file at ``repo/rel`` so a ``covers:`` entry resolves."""
    src = repo / rel
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_text("# source\n", encoding="utf-8")
    return src


def _write_doc(
    repo: Path,
    slug: str,
    *,
    covers: list[str] | None,
    last_verified: str = "2026-05-19",
    kind: str = "concept",
    subdir: str = "concepts",
) -> Path:
    """Write a doc with the canonical frontmatter shape.

    ``covers=None`` omits the key entirely (mimics an index/glossary
    doc that isn't drift-tracked). ``covers=[]`` writes an empty list.
    """
    lines = [
        "---",
        f"title: Title for {slug}",
        f"slug: {slug}",
        f"kind: {kind}",
    ]
    if covers is not None:
        lines.append("covers:")
        for entry in covers:
            lines.append(f"  - {entry}")
    lines.extend([f"last_verified: {last_verified}", "---", "", f"# {slug}", "", "body", ""])
    doc_path = repo / "docs" / "product" / subdir / f"{slug}.md"
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text("\n".join(lines), encoding="utf-8")
    return doc_path


def _import_module() -> Any:
    """Return the freshly-imported ``check_doc_drift`` module.

    Imported per-test (under the autouse conftest fixture) so the
    syspath setup/teardown stays consistent with the other
    ``SPHarness/tests/`` modules.
    """
    import check_doc_drift  # type: ignore[import-not-found]

    return check_doc_drift


# ---------------------------------------------------------------------------
# AC-8 — the 12 named tests


def test_clean_when_no_changes(tmp_path: Path) -> None:
    """No modified sources → clean gate, exit 0."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    _write_doc(repo, "foo", covers=[f"{SAMPLE_PRODUCT}/foo.py"])

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 0


def test_drift_when_source_modified_alone(tmp_path: Path) -> None:
    """A covered source is modified but the doc is not → exit 1."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    _write_doc(repo, "foo", covers=[f"{SAMPLE_PRODUCT}/foo.py"])

    mod = _import_module()
    exit_code = mod.main(
        [
            "--repo-root",
            str(repo),
            "--paths",
            f"{SAMPLE_PRODUCT}/foo.py",
        ]
    )
    assert exit_code == 1


def test_silent_when_doc_co_modified(tmp_path: Path) -> None:
    """Source AND doc co-modified → no drift."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    doc = _write_doc(repo, "foo", covers=[f"{SAMPLE_PRODUCT}/foo.py"])

    mod = _import_module()
    exit_code = mod.main(
        [
            "--repo-root",
            str(repo),
            "--paths",
            f"{SAMPLE_PRODUCT}/foo.py",
            str(doc.relative_to(repo)),
        ]
    )
    assert exit_code == 0


def test_handles_added_source(tmp_path: Path) -> None:
    """An added source covered by a doc still flags drift unless co-mod.

    ``--diff-filter=ACMRD`` includes ``A`` (added). The drift
    detector should treat an added source identically to a modified
    one: if a doc covers it but isn't co-modified, drift.
    """
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/new.py")
    _write_doc(repo, "new", covers=[f"{SAMPLE_PRODUCT}/new.py"])

    mod = _import_module()
    exit_code = mod.main(
        [
            "--repo-root",
            str(repo),
            "--paths",
            f"{SAMPLE_PRODUCT}/new.py",
        ]
    )
    assert exit_code == 1


def test_handles_renamed_source_exits_2(tmp_path: Path) -> None:
    """Rename = delete + add. The doc still references the old path → exit 2."""
    repo = _setup_repo(tmp_path)
    # Old path doesn't exist any more (the rename has happened); the
    # doc's ``covers:`` is stale.
    _write_doc(repo, "renamed", covers=[f"{SAMPLE_PRODUCT}/old_path.py"])

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 2


def test_handles_deleted_source_exits_2(tmp_path: Path) -> None:
    """A doc covering a deleted source → exit 2 (missing covers path)."""
    repo = _setup_repo(tmp_path)
    _write_doc(repo, "deleted", covers=[f"{SAMPLE_PRODUCT}/deleted.py"])

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 2


@pytest.mark.parametrize(
    "text",
    [
        "# no frontmatter at all\n",
        "",
        "\n---\ntitle: not on the first line\n---\n",
        "--- a dash line of prose\n",
        "----\nfour dashes\n",
        "# a title\n\n---\n\na rule in the body\n",
    ],
    ids=["prose", "empty", "late", "prose-dashes", "four-dashes", "rule"],
)
def test_a_page_with_no_header_is_left_alone(tmp_path: Path, capsys: pytest.CaptureFixture[str], text: str) -> None:
    """QS-617 AC-7: a page that does not start with a ``---`` line covers no source; nothing is said of it, and the
    pages next to it are read as before."""
    repo = _setup_repo(tmp_path)
    source = f"{SAMPLE_PRODUCT}/foo.py"
    _make_source(repo, source)
    _write_doc(repo, "foo", covers=[source])
    plain = repo / "docs" / "product" / "plain.md"
    plain.write_text(text, encoding="utf-8")

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 0
    captured = capsys.readouterr()
    assert "plain.md" not in captured.out + captured.err
    assert mod.main(["--repo-root", str(repo), "--paths", source]) == 1
    captured = capsys.readouterr()
    assert "stale: docs/product/concepts/foo.md" in captured.out
    assert "plain.md" not in captured.out + captured.err


@pytest.mark.parametrize(
    "text",
    ["---\ntitle: bad\nslug: bad\n# never closed\n", "---", "--- \ntitle: x\n"],
    ids=["open", "alone", "trailing-space"],
)
def test_malformed_frontmatter_exits_2(tmp_path: Path, text: str) -> None:
    """A header that is opened and never closed → exit 2."""
    repo = _setup_repo(tmp_path)
    bad = repo / "docs" / "product" / "concepts" / "bad.md"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text(text, encoding="utf-8")

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 2


def test_missing_covers_path_exits_2(tmp_path: Path) -> None:
    """A ``covers:`` path that doesn't exist on disk → exit 2."""
    repo = _setup_repo(tmp_path)
    _write_doc(
        repo,
        "missing",
        covers=[f"{SAMPLE_PRODUCT}/never_existed.py"],
    )

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 2


def test_paths_flag_overrides_staged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``--paths`` bypasses the git invocation entirely.

    The test installs a ``subprocess.run`` that would explode if it
    were called for the git path. ``--paths`` must short-circuit
    before reaching it.
    """
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    _write_doc(repo, "foo", covers=[f"{SAMPLE_PRODUCT}/foo.py"])

    mod = _import_module()

    def _no_git_calls(*_args: object, **_kwargs: object) -> SimpleNamespace:
        raise AssertionError("git should not have been invoked when --paths is supplied")

    monkeypatch.setattr(mod.subprocess, "run", _no_git_calls)

    # Empty --paths means "no modifications" → clean.
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 0


def test_json_schema_matches(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``--json`` emits the AC-7 schema: stale_docs / missing_covers / malformed_frontmatter."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    _write_doc(repo, "foo", covers=[f"{SAMPLE_PRODUCT}/foo.py"])

    mod = _import_module()
    exit_code = mod.main(
        [
            "--repo-root",
            str(repo),
            "--paths",
            f"{SAMPLE_PRODUCT}/foo.py",
            "--json",
        ]
    )
    assert exit_code == 1

    payload = json.loads(capsys.readouterr().out)
    assert set(payload.keys()) >= {"stale_docs", "missing_covers", "malformed_frontmatter"}
    assert isinstance(payload["stale_docs"], list)
    assert len(payload["stale_docs"]) == 1
    entry = payload["stale_docs"][0]
    assert set(entry.keys()) >= {"doc", "stale_sources", "last_verified"}
    assert entry["doc"].endswith("foo.md")
    assert entry["stale_sources"] == [f"{SAMPLE_PRODUCT}/foo.py"]
    assert entry["last_verified"] == "2026-05-19"
    assert payload["missing_covers"] == []
    assert payload["malformed_frontmatter"] == []


def test_ignores_paths_outside_the_tracked_product(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A ``covers:`` entry outside the tracked product → warning only.

    The off-tree path must NOT be added to ``missing_covers`` (which
    would trigger exit 2). A warning lands on stderr instead.
    """
    repo = _setup_repo(tmp_path)
    _write_doc(repo, "off_tree", covers=["SPHarness/docs/foo.md"])

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 0
    captured = capsys.readouterr()
    assert "SPHarness/docs/foo.md" in captured.err


def test_a_covered_test_file_of_the_product_is_tracked(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """QS-580 D8: an entry ``targets.classify`` gives ``product`` is tracked, a test file of the product included:
    changed alone it fails, changed with its doc it passes, and no warning says it is ignored."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_TESTS}/factories.py")
    _write_doc(repo, "testing", covers=[f"{SAMPLE_TESTS}/factories.py"])

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths", f"{SAMPLE_TESTS}/factories.py"]) == 1
    assert "stale: docs/product/concepts/testing.md" in capsys.readouterr().out
    assert (
        mod.main(
            ["--repo-root", str(repo), "--paths", f"{SAMPLE_TESTS}/factories.py", "docs/product/concepts/testing.md"]
        )
        == 0
    )
    assert "ignored" not in capsys.readouterr().err


def test_an_entry_under_the_code_docs_root_is_not_tracked(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """QS-580 D8: the code docs are product, but a doc covering another doc is not drift-tracked."""
    repo = _setup_repo(tmp_path)
    _write_doc(repo, "index", covers=["docs/product/concepts/other.md"])

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths", "docs/product/concepts/other.md"]) == 0
    assert "docs/product/concepts/other.md" in capsys.readouterr().err


def test_the_code_docs_root_is_read_from_targets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """QS-580 D9: the checker scans ``targets.CODE_DOCS_ROOT``, not a path of its own."""
    import targets  # type: ignore[import-not-found]

    assert targets.CODE_DOCS_ROOT == "docs/product/"
    monkeypatch.setattr(targets, "CODE_DOCS_ROOT", "handbook/")
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    doc = repo / "handbook" / "foo.md"
    doc.parent.mkdir(parents=True)
    doc.write_text(f"---\ncovers:\n  - {SAMPLE_PRODUCT}/foo.py\n---\n", encoding="utf-8")

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths", f"{SAMPLE_PRODUCT}/foo.py"]) == 1


def test_works_in_arbitrary_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The script is cwd-independent — only ``--repo-root`` matters."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    _write_doc(repo, "foo", covers=[f"{SAMPLE_PRODUCT}/foo.py"])

    foreign = tmp_path / "foreign"
    foreign.mkdir()
    monkeypatch.chdir(foreign)

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 0


# ---------------------------------------------------------------------------
# Additional tests for branches the named-12 don't reach (kept for the
# AC-8 "100% coverage, no # pragma: no cover" rule).


def test_staged_diff_default_path_invokes_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without ``--paths``, the script reads from ``git diff --cached``."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    _write_doc(repo, "foo", covers=[f"{SAMPLE_PRODUCT}/foo.py"])

    mod = _import_module()

    captured_cmd: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> SimpleNamespace:
        captured_cmd.append(cmd)
        return SimpleNamespace(
            returncode=0,
            stdout=f"{SAMPLE_PRODUCT}/foo.py\n\n",
            stderr="",
        )

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    exit_code = mod.main(["--repo-root", str(repo)])
    assert exit_code == 1  # source modified, doc not co-modified → drift
    assert captured_cmd, "git was not invoked"
    # Review-fix #01 S8 inserts ``-c core.quotepath=false`` before
    # the ``diff`` subcommand. Verify the canonical post-S8 layout.
    assert captured_cmd[0][:6] == [
        "git",
        "-c",
        "core.quotepath=false",
        "diff",
        "--cached",
        "--diff-filter=ACMRD",
    ]


def test_staged_diff_git_failure_handled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """If ``git diff`` fails, the script logs and treats the diff as empty."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    _write_doc(repo, "foo", covers=[f"{SAMPLE_PRODUCT}/foo.py"])

    mod = _import_module()

    def fake_run(*_args: object, **_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(returncode=128, stdout="", stderr="fatal: not a git repo\n")

    monkeypatch.setattr(mod.subprocess, "run", fake_run)

    exit_code = mod.main(["--repo-root", str(repo)])
    assert exit_code == 0
    assert "git diff failed" in capsys.readouterr().err


def test_malformed_yaml_payload(tmp_path: Path) -> None:
    """YAML that can't be parsed → malformed, exit 2."""
    repo = _setup_repo(tmp_path)
    bad = repo / "docs" / "product" / "concepts" / "yaml_bad.md"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text(
        "---\n:\n  - this is\n   - intentionally invalid yaml mapping\n---\n\nbody\n",
        encoding="utf-8",
    )

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 2


def test_malformed_frontmatter_not_a_mapping(tmp_path: Path) -> None:
    """Frontmatter whose YAML payload is a list (not a dict) → malformed."""
    repo = _setup_repo(tmp_path)
    bad = repo / "docs" / "product" / "concepts" / "list_fm.md"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("---\n- foo\n- bar\n---\n\nbody\n", encoding="utf-8")

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 2


def test_malformed_covers_not_a_list(tmp_path: Path) -> None:
    """``covers: <string>`` instead of a list → malformed."""
    repo = _setup_repo(tmp_path)
    bad = repo / "docs" / "product" / "concepts" / "bad_covers_scalar.md"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text(
        f"---\ntitle: x\nslug: x\nkind: concept\ncovers: {SAMPLE_PRODUCT}/x.py\n---\n\nbody\n",
        encoding="utf-8",
    )

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 2


def test_malformed_covers_item_not_string(tmp_path: Path) -> None:
    """A ``covers:`` list with a non-string item → malformed."""
    repo = _setup_repo(tmp_path)
    bad = repo / "docs" / "product" / "concepts" / "bad_covers_item.md"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text(
        "---\ntitle: x\nslug: x\nkind: concept\ncovers:\n  - 123\n---\n\nbody\n",
        encoding="utf-8",
    )

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 2


def test_doc_without_covers_is_not_tracked(tmp_path: Path) -> None:
    """A doc without a ``covers:`` key (like ``index.md``) is silently skipped."""
    repo = _setup_repo(tmp_path)
    _write_doc(repo, "index", covers=None, subdir=".")

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 0


def test_docs_root_missing_is_clean(tmp_path: Path) -> None:
    """No ``docs/product/`` tree → clean (nothing to check)."""
    # Don't call _setup_repo here — we want docs/product/ to NOT exist.
    (tmp_path / SAMPLE_PRODUCT).mkdir(parents=True)

    mod = _import_module()
    assert mod.main(["--repo-root", str(tmp_path), "--paths"]) == 0


def test_text_output_for_stale(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Non-JSON mode prints stale-doc lines to stdout."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    _write_doc(repo, "foo", covers=[f"{SAMPLE_PRODUCT}/foo.py"])

    mod = _import_module()
    exit_code = mod.main(
        [
            "--repo-root",
            str(repo),
            "--paths",
            f"{SAMPLE_PRODUCT}/foo.py",
        ]
    )
    assert exit_code == 1
    out = capsys.readouterr().out
    assert "foo.md" in out
    assert "stale" in out.lower()


def test_text_output_for_missing_covers(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Non-JSON mode prints missing-covers lines to stdout."""
    repo = _setup_repo(tmp_path)
    _write_doc(repo, "gone", covers=[f"{SAMPLE_PRODUCT}/gone.py"])

    mod = _import_module()
    exit_code = mod.main(["--repo-root", str(repo), "--paths"])
    assert exit_code == 2
    out = capsys.readouterr().out
    assert "gone.py" in out
    assert "gone.md" in out


def test_text_output_for_malformed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Non-JSON mode prints malformed-doc lines to stdout."""
    repo = _setup_repo(tmp_path)
    bad = repo / "docs" / "product" / "concepts" / "bad.md"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("---\nnever closed\n", encoding="utf-8")

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 2
    out = capsys.readouterr().out
    assert "bad.md" in out
    assert "malformed" in out.lower()


def test_last_verified_non_date_string_stringified(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A quoted ``last_verified`` value (or non-date) is stringified verbatim.

    PyYAML parses ``last_verified: 2026-05-19`` as ``datetime.date``;
    we want to preserve quoted strings (e.g., ``"unknown"``) as-is.
    Exercises the ``str(value)`` fallback in
    ``_stringify_last_verified``.
    """
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    bad_lv = repo / "docs" / "product" / "concepts" / "foo.md"
    bad_lv.parent.mkdir(parents=True, exist_ok=True)
    bad_lv.write_text(
        "---\n"
        "title: foo\n"
        "slug: foo\n"
        "kind: concept\n"
        "covers:\n"
        f"  - {SAMPLE_PRODUCT}/foo.py\n"
        'last_verified: "unknown"\n'
        "---\n\nbody\n",
        encoding="utf-8",
    )

    mod = _import_module()
    exit_code = mod.main(
        [
            "--repo-root",
            str(repo),
            "--paths",
            f"{SAMPLE_PRODUCT}/foo.py",
            "--json",
        ]
    )
    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["stale_docs"][0]["last_verified"] == "unknown"


def test_script_main_entry_invokes_sys_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``python check_doc_drift.py`` exits via ``sys.exit(main())``.

    Executes the script through ``runpy`` with ``run_name='__main__'``
    so the ``if __name__ == '__main__':`` guard fires under the
    coverage tracer. AC-8's "no ``# pragma: no cover``" rule means
    every line must be reached by a real test.
    """
    import runpy

    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    _write_doc(repo, "foo", covers=[f"{SAMPLE_PRODUCT}/foo.py"])

    # Review-fix #01 N5: assert the path exists before invoking runpy
    # so a future relocation produces a clear failure here, not deep
    # inside ``runpy.run_path``.
    script_path = CHECK_DOC_DRIFT_PATH
    assert script_path.is_file(), f"check_doc_drift.py not found at {script_path} — has the script moved?"

    monkeypatch.setattr(
        "sys.argv",
        [str(script_path), "--repo-root", str(repo), "--paths"],
    )

    with pytest.raises(SystemExit) as excinfo:
        runpy.run_path(str(script_path), run_name="__main__")

    assert excinfo.value.code == 0


def test_json_schema_for_missing_and_malformed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """JSON output carries both ``missing_covers`` and ``malformed_frontmatter``."""
    repo = _setup_repo(tmp_path)
    _write_doc(repo, "gone", covers=[f"{SAMPLE_PRODUCT}/gone.py"])
    bad = repo / "docs" / "product" / "concepts" / "bad.md"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("---\nnever closed\n", encoding="utf-8")

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths", "--json"]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["stale_docs"] == []
    assert any("gone.py" in entry for entry in payload["missing_covers"])
    assert any("bad.md" in entry for entry in payload["malformed_frontmatter"])


# ---------------------------------------------------------------------------
# Review-fix #01 — tests for the must-fix / should-fix / nice-to-have
# findings landed in QS-185's review fix #01.


# M1: ``_git_staged_paths`` doesn't catch ``FileNotFoundError``


def test_git_not_on_path_returns_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``FileNotFoundError`` from a missing ``git`` binary is treated as 'no git env'.

    Review-fix #01 M1: in a sandboxed CI image with no ``git`` on
    ``PATH``, ``subprocess.run(['git', ...])`` raises
    ``FileNotFoundError``. The module contract promises a clean
    empty-diff return; this test pins that contract.
    """
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    _write_doc(repo, "foo", covers=[f"{SAMPLE_PRODUCT}/foo.py"])

    mod = _import_module()

    def _no_git(*_args: object, **_kwargs: object) -> SimpleNamespace:
        raise FileNotFoundError("git: command not found")

    monkeypatch.setattr(mod.subprocess, "run", _no_git)

    assert mod.main(["--repo-root", str(repo)]) == 0
    assert "git" in capsys.readouterr().err.lower()


# M2: ``--paths`` doesn't normalize path forms


def test_paths_flag_accepts_absolute_paths(tmp_path: Path) -> None:
    """An absolute path inside the repo is normalized to a relative POSIX form."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    _write_doc(repo, "foo", covers=[f"{SAMPLE_PRODUCT}/foo.py"])

    mod = _import_module()
    abs_source = str(repo / SAMPLE_PRODUCT / "foo.py")
    assert mod.main(["--repo-root", str(repo), "--paths", abs_source]) == 1


def test_paths_flag_accepts_dot_prefix(tmp_path: Path) -> None:
    """A leading ``./`` is stripped before matching."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    _write_doc(repo, "foo", covers=[f"{SAMPLE_PRODUCT}/foo.py"])

    mod = _import_module()
    assert (
        mod.main(
            [
                "--repo-root",
                str(repo),
                "--paths",
                f"./{SAMPLE_PRODUCT}/foo.py",
            ]
        )
        == 1
    )


def test_paths_flag_accepts_backslashes(tmp_path: Path) -> None:
    """Windows-style backslashes are converted to forward slashes."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    _write_doc(repo, "foo", covers=[f"{SAMPLE_PRODUCT}/foo.py"])

    mod = _import_module()
    assert (
        mod.main(
            [
                "--repo-root",
                str(repo),
                "--paths",
                SAMPLE_PRODUCT.replace("/", "\\") + "\\foo.py",
            ]
        )
        == 1
    )


def test_paths_flag_strips_trailing_slash(tmp_path: Path) -> None:
    """Trailing-slash variants normalize the same way as the canonical form."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    _write_doc(repo, "foo", covers=[f"{SAMPLE_PRODUCT}/foo.py"])

    mod = _import_module()
    # No trailing slash on a *file* is impossible to construct
    # naturally, but the normalizer should still tolerate a stray
    # one. Exercise the strip branch explicitly.
    assert (
        mod.main(
            [
                "--repo-root",
                str(repo),
                "--paths",
                f"{SAMPLE_PRODUCT}/foo.py/",
            ]
        )
        == 1
    )


def test_paths_flag_absolute_outside_repo_kept_as_is(tmp_path: Path) -> None:
    """An absolute path outside ``repo_root`` keeps its absolute form.

    The normalizer can't relativize it; the entry is then simply
    irrelevant to drift detection (no source matches), so the gate
    stays clean.
    """
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    _write_doc(repo, "foo", covers=[f"{SAMPLE_PRODUCT}/foo.py"])

    # Use ``/etc/hostname`` as a stable absolute path that won't be
    # under ``repo``. On systems where it doesn't exist, the test is
    # still valid because we only care about path-string handling.
    outside = "/etc/hostname"

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths", outside]) == 0


# S4: ``subprocess.run`` lacks ``timeout``


def test_git_timeout_handled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A hung ``git diff`` (index lock contention) is bounded by ``timeout=``."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    _write_doc(repo, "foo", covers=[f"{SAMPLE_PRODUCT}/foo.py"])

    mod = _import_module()

    def _timeout(*_args: object, **_kwargs: object) -> SimpleNamespace:
        raise subprocess.TimeoutExpired(cmd=["git"], timeout=30)

    monkeypatch.setattr(mod.subprocess, "run", _timeout)

    assert mod.main(["--repo-root", str(repo)]) == 0
    assert "timeout" in capsys.readouterr().err.lower()


def test_git_invocation_passes_timeout_and_check_false(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``_git_staged_paths`` invokes ``subprocess.run`` with safety kwargs."""
    repo = _setup_repo(tmp_path)

    mod = _import_module()

    captured_kwargs: dict[str, Any] = {}

    def _capture(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        captured_kwargs.update(kwargs)
        captured_kwargs["__cmd__"] = cmd
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(mod.subprocess, "run", _capture)

    mod.main(["--repo-root", str(repo)])

    assert captured_kwargs.get("check") is False, "subprocess.run must pass check=False explicitly (review-fix #01 S4)"
    assert "timeout" in captured_kwargs and captured_kwargs["timeout"] >= 1, (
        "subprocess.run must pass a finite timeout (review-fix #01 S4)"
    )


# S5: closing-delimiter / line-ending robustness


def test_frontmatter_without_trailing_newline_is_valid(tmp_path: Path) -> None:
    """A doc that ends with ``---`` (no trailing newline) is accepted."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    doc_path = repo / "docs" / "product" / "concepts" / "foo.md"
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text(
        "---\n"
        "title: foo\n"
        "slug: foo\n"
        "kind: concept\n"
        "covers:\n"
        f"  - {SAMPLE_PRODUCT}/foo.py\n"
        "last_verified: 2026-05-19\n"
        "---",  # no trailing newline; no body
        encoding="utf-8",
    )

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 0


def test_frontmatter_with_bare_cr_lineendings_is_normalized(tmp_path: Path) -> None:
    """Bare ``\\r`` line endings (legacy macOS / corrupted files) parse correctly."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    doc_path = repo / "docs" / "product" / "concepts" / "foo.md"
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_bytes(
        b"---\r"
        b"title: foo\r"
        b"slug: foo\r"
        b"kind: concept\r"
        b"covers:\r" + f"  - {SAMPLE_PRODUCT}/foo.py\r".encode() + b"last_verified: 2026-05-19\r"
        b"---\r"
        b"\r"
        b"body\r"
    )

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 0


# S6: UTF-8 BOM at start of doc


def test_doc_with_utf8_bom_parses_correctly(tmp_path: Path) -> None:
    """A doc saved with a UTF-8 BOM (Windows editors) is not flagged malformed."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    doc_path = repo / "docs" / "product" / "concepts" / "foo.md"
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_bytes(
        b"\xef\xbb\xbf"  # UTF-8 BOM
        b"---\n"
        b"title: foo\n"
        b"slug: foo\n"
        b"kind: concept\n"
        b"covers:\n" + f"  - {SAMPLE_PRODUCT}/foo.py\n".encode() + b"last_verified: 2026-05-19\n"
        b"---\n"
        b"\n"
        b"body\n"
    )

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 0


# S7: duplicate ``covers:`` entries


def test_duplicate_covers_entries_dedup_in_json_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A doc with the same source in ``covers:`` twice de-dups in the JSON report."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    doc_path = repo / "docs" / "product" / "concepts" / "foo.md"
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text(
        "---\n"
        "title: foo\n"
        "slug: foo\n"
        "kind: concept\n"
        "covers:\n"
        f"  - {SAMPLE_PRODUCT}/foo.py\n"
        f"  - {SAMPLE_PRODUCT}/foo.py\n"
        "last_verified: 2026-05-19\n"
        "---\n",
        encoding="utf-8",
    )

    mod = _import_module()
    exit_code = mod.main(
        [
            "--repo-root",
            str(repo),
            "--paths",
            f"{SAMPLE_PRODUCT}/foo.py",
            "--json",
        ]
    )
    assert exit_code == 1
    payload = json.loads(capsys.readouterr().out)
    sources = payload["stale_docs"][0]["stale_sources"]
    assert sources == [f"{SAMPLE_PRODUCT}/foo.py"], (
        f"Duplicate covers entries should de-dup in the JSON output; got {sources!r}"
    )


# S8: git path quoting / non-ASCII filenames


def test_git_invocation_disables_quotepath(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``_git_staged_paths`` passes ``-c core.quotepath=false`` to git.

    Without this flag, git's default ``core.quotepath=true`` returns
    non-ASCII paths in C-style escapes, which never match
    ``source_to_docs`` keys (review-fix #01 S8).
    """
    repo = _setup_repo(tmp_path)

    mod = _import_module()
    captured_cmd: list[str] = []

    def _capture(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        captured_cmd.extend(cmd)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(mod.subprocess, "run", _capture)
    mod.main(["--repo-root", str(repo)])

    cmd_str = " ".join(captured_cmd)
    assert "core.quotepath=false" in cmd_str, (
        f"git invocation must disable quotepath (review-fix #01 S8); got: {cmd_str}"
    )


# N7: leading whitespace on covers entry


def test_covers_entry_with_stray_whitespace_is_normalized(tmp_path: Path) -> None:
    """``covers:`` entries with stray leading/trailing whitespace still resolve.

    Review-fix #01 N7: a YAML quoted-string indent can produce
    ``"  src/sample/foo.py"``, which previously
    failed the tracked-prefix check and was treated as off-tree
    (warning only).
    """
    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    doc_path = repo / "docs" / "product" / "concepts" / "foo.md"
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text(
        "---\n"
        "title: foo\n"
        "slug: foo\n"
        "kind: concept\n"
        "covers:\n"
        f'  - "  {SAMPLE_PRODUCT}/foo.py  "\n'
        "last_verified: 2026-05-19\n"
        "---\n",
        encoding="utf-8",
    )

    mod = _import_module()
    # The normalized entry resolves under the tracked product,
    # so modifying that source flags drift on the doc.
    exit_code = mod.main(
        [
            "--repo-root",
            str(repo),
            "--paths",
            f"{SAMPLE_PRODUCT}/foo.py",
        ]
    )
    assert exit_code == 1


# N8: directory ``covers:`` entries


def test_covers_entry_pointing_to_directory_is_malformed(tmp_path: Path) -> None:
    """A ``covers:`` entry pointing to a directory is flagged malformed.

    Directory entries don't cascade to their contents, so accepting
    them silently misses every drift inside that directory. Explicit
    rejection is the safer contract.
    """
    repo = _setup_repo(tmp_path)
    # Create a directory inside the tracked tree.
    (repo / SAMPLE_PRODUCT / "home_model").mkdir(parents=True, exist_ok=True)
    _write_doc(repo, "dir_covers", covers=[f"{SAMPLE_PRODUCT}/home_model"])

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 2


# N9: rglob follows symlinks


def test_rglob_skips_symlinks(tmp_path: Path) -> None:
    """Symlinked docs inside ``docs/product/`` are skipped to avoid cycles.

    Review-fix #01 N9: ``Path.rglob('*.md')`` follows symlinks by
    default. A self-referential symlink would hang the scan; a
    symlink pointing into another tree would duplicate reports.
    """
    if not hasattr(os, "symlink"):  # pragma: no cover — platform guard
        pytest.skip("symlinks unavailable on this platform")

    repo = _setup_repo(tmp_path)
    _make_source(repo, f"{SAMPLE_PRODUCT}/foo.py")
    real_doc = _write_doc(repo, "foo", covers=[f"{SAMPLE_PRODUCT}/foo.py"])

    symlink_target = repo / "docs" / "product" / "concepts" / "symlinked.md"
    try:
        os.symlink(real_doc, symlink_target)
    except OSError, NotImplementedError:  # pragma: no cover — Windows without admin
        pytest.skip("symlink creation requires elevated privileges on this platform")

    mod = _import_module()
    # The symlinked doc shouldn't double-report drift or cause a cycle.
    assert (
        mod.main(
            [
                "--repo-root",
                str(repo),
                "--paths",
                f"{SAMPLE_PRODUCT}/foo.py",
            ]
        )
        == 1
    )


# N10: misleading "NoneType" message when ``covers:`` is null


def test_null_covers_value_emits_clear_message(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``covers:`` with no value yields a help-tier message, not 'NoneType'."""
    repo = _setup_repo(tmp_path)
    doc_path = repo / "docs" / "product" / "concepts" / "nullc.md"
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text(
        "---\n"
        "title: nullc\n"
        "slug: nullc\n"
        "kind: concept\n"
        "covers:\n"  # no value → parses to None
        "last_verified: 2026-05-19\n"
        "---\n",
        encoding="utf-8",
    )

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths"]) == 2
    err = capsys.readouterr().err
    # The legacy message would say "NoneType"; the new message names
    # the actionable fix.
    assert "covers" in err.lower()
    assert "omit the key" in err or "covers: []" in err


# N11: ``--repo-root`` validation


def test_nonexistent_repo_root_exits_nonzero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A non-existent ``--repo-root`` exits with a clear non-zero error code."""
    missing = tmp_path / "does_not_exist"
    assert not missing.exists()

    mod = _import_module()
    exit_code = mod.main(["--repo-root", str(missing), "--paths"])
    assert exit_code != 0
    err = capsys.readouterr().err
    assert "repo-root" in err.lower() or str(missing) in err


# ---------------------------------------------------------------------------
# The story's ``Doc-OK`` lines


SOURCE = f"{SAMPLE_PRODUCT}/foo.py"
DOC = "docs/product/concepts/foo.md"


def _stale_repo(tmp_path: Path) -> Path:
    """A repo where changing ``SOURCE`` alone leaves ``DOC`` stale."""
    repo = _setup_repo(tmp_path)
    _make_source(repo, SOURCE)
    _write_doc(repo, "foo", covers=[SOURCE])
    return repo


def _write_story(repo: Path, issue: int, body: str) -> Path:
    story = repo / SAMPLE_NAMES.story_path(issue)
    story.parent.mkdir(parents=True, exist_ok=True)
    story.write_text(body, encoding="utf-8")
    return story


def test_doc_ok_line_in_the_given_story_satisfies_the_doc(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _stale_repo(tmp_path)
    story = _write_story(repo, 12, f"# Story\n\nSome text.\n\nDoc-OK: {DOC} — only a log message changed\n")

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--story", str(story), "--paths", SOURCE]) == 0
    assert f"doc-ok: {DOC} — only a log message changed" in capsys.readouterr().out


@pytest.mark.parametrize(
    "line",
    [
        f"- Doc-OK: `{DOC}` — a bullet, the path in backticks",
        f"  Doc-OK: {DOC} - a plain dash",
        f"Doc-OK: ./{DOC} — a dotted path",
    ],
)
def test_doc_ok_line_tolerates_markdown_dressing(tmp_path: Path, line: str) -> None:
    repo = _stale_repo(tmp_path)
    story = _write_story(repo, 12, f"{line}\n")

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--story", str(story), "--paths", SOURCE]) == 0


@pytest.mark.parametrize(
    "line",
    [
        f"Doc-OK: {DOC}",
        f"Doc-OK: {DOC} —",
        "Doc-OK: docs/product/concepts/other.md — the wrong doc",
        f"Doc OK {DOC} — not the form",
    ],
    ids=["no-reason", "empty-reason", "another-doc", "another-form"],
)
def test_a_line_that_declares_nothing_leaves_the_doc_stale(tmp_path: Path, line: str) -> None:
    repo = _stale_repo(tmp_path)
    story = _write_story(repo, 12, f"{line}\n")

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--story", str(story), "--paths", SOURCE]) == 1


def test_story_is_found_from_the_task_branch(tmp_path: Path) -> None:
    repo = _stale_repo(tmp_path)
    _write_story(repo, 34, f"Doc-OK: {DOC} — not concerned\n")

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--branch", SAMPLE_NAMES.branch(34), "--paths", SOURCE]) == 0
    # Another task's story, and a branch that is no task branch, declare nothing.
    assert mod.main(["--repo-root", str(repo), "--branch", SAMPLE_NAMES.branch(35), "--paths", SOURCE]) == 1
    assert mod.main(["--repo-root", str(repo), "--branch", "harness-simplification", "--paths", SOURCE]) == 1


def test_story_is_found_from_the_current_branch(tmp_path: Path) -> None:
    repo = _stale_repo(tmp_path)
    _write_story(repo, 34, f"Doc-OK: {DOC} — not concerned\n")
    subprocess.run(["git", "init", "-q", "-b", SAMPLE_NAMES.branch(34), str(repo)], check=True)

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--paths", SOURCE]) == 0


def test_without_a_story_only_a_modified_doc_satisfies(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A branch that is no task branch has no story: the check still runs."""
    repo = _stale_repo(tmp_path)

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--branch", SAMPLE_BASE, "--paths", SOURCE]) == 1
    assert mod.main(["--repo-root", str(repo), "--branch", SAMPLE_BASE, "--paths", SOURCE, DOC]) == 0
    capsys.readouterr()


def test_stale_doc_output_names_both_ways_out(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _stale_repo(tmp_path)
    story = _write_story(repo, 12, "# Story\n")

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--story", str(story), "--paths", SOURCE]) == 1
    out = capsys.readouterr().out
    assert f"update {DOC}" in out
    assert SAMPLE_NAMES.story_path(12) in out
    assert f"Doc-OK: {DOC} — " in out


def test_missing_story_file_exits_2(tmp_path: Path) -> None:
    repo = _stale_repo(tmp_path)

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--story", SAMPLE_NAMES.story_path(99), "--paths", SOURCE]) == 2


def test_json_reports_the_story_and_the_declared_docs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _stale_repo(tmp_path)
    story = _write_story(repo, 12, f"Doc-OK: {DOC} — not concerned\n")

    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--story", str(story), "--paths", SOURCE, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["stale_docs"] == []
    assert payload["doc_ok"] == [{"doc": DOC, "reason": "not concerned"}]
    assert payload["story"] == SAMPLE_NAMES.story_path(12)


def test_a_zero_padded_branch_is_read_as_its_number(tmp_path: Path) -> None:
    """QS-519 F-011: ``<prefix>_007`` is issue 7 here as in every other reader, so its story is
    ``<prefix>-7.story.md``."""
    mod = _import_module()
    stories = tmp_path / "docs" / "stories"
    stories.mkdir(parents=True)
    (stories / "SMP-007.story.md").write_text("old form\n", encoding="utf-8")
    assert mod._find_story(tmp_path, "SMP_007") is None
    (stories / "SMP-7.story.md").write_text("story\n", encoding="utf-8")
    assert mod._find_story(tmp_path, "SMP_007") == stories / "SMP-7.story.md"
    assert mod._find_story(tmp_path, "SMP_٣") is None


# ---------------------------------------------------------------------------
# QS-521 AC-9 — the story of another prefix, and settings that cannot give it


def _git_repo(tmp_path: Path, settings: str | None) -> Path:
    """A stale repo that is a git main checkout, with ``settings`` as its tracked settings file."""
    repo = _stale_repo(tmp_path)
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    if settings is not None:
        write_settings(repo, settings)
    return repo


@pytest.mark.real_task_names
def test_another_prefix_finds_its_story(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _git_repo(tmp_path, json.dumps({"project_prefix": "ZZ"}))
    story = repo / "docs" / "stories" / "ZZ-7.story.md"
    story.parent.mkdir(parents=True)
    story.write_text(f"Doc-OK: {DOC} — not concerned\n", encoding="utf-8")
    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--branch", "ZZ_7", "--paths", SOURCE, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["story"] == "docs/stories/ZZ-7.story.md"
    assert mod.main(["--repo-root", str(repo), "--branch", "SMP_7", "--paths", SOURCE]) == 1


@pytest.mark.real_task_names
def test_bad_settings_stop_the_story_lookup(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo = _git_repo(tmp_path, "not json")
    mod = _import_module()
    with pytest.raises(SystemExit) as exc:
        mod.main(["--repo-root", str(repo), "--branch", "ZZ_7", "--paths", SOURCE])
    assert exc.value.code == 2
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "bad project settings"
    assert str(repo / ".sph" / "settings.json") in out["detail"]


@pytest.mark.real_task_names
@pytest.mark.parametrize(
    ("branch", "paths", "code"),
    [("ZZ_7", [], 0), (SAMPLE_BASE, [SOURCE], 1)],
    ids=["no-drift", "not-a-task-branch"],
)
def test_the_prefix_is_not_read_without_a_story_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, branch: str, paths: list[str], code: int
) -> None:
    import project_settings  # type: ignore[import-not-found]

    repo = _git_repo(tmp_path, "not json")
    monkeypatch.setattr(project_settings, "project_prefix", lambda _main: (_ for _ in ()).throw(AssertionError("read")))
    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--branch", branch, "--paths", *paths]) == code


@pytest.mark.real_paths
@pytest.mark.parametrize("content", [None, {"paths": []}])
def test_paths_that_cannot_be_used_stop_the_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: Any
) -> None:
    """QS-620 AC-2: exit 2, even with nothing modified: without them no doc is tracked, which would pass."""
    repo = _git_repo(tmp_path, None if content is None else json.dumps(content))
    with pytest.raises(SystemExit) as exc:
        _import_module().main(["--repo-root", str(repo), "--paths"])
    assert exc.value.code == 2
    out = json.loads(capsys.readouterr().out)
    assert out["error"] == "bad project settings"
    assert out["detail"].startswith(f"{repo.resolve() / '.sph' / 'settings.json'}: paths")


@pytest.mark.real_paths
def test_the_paths_of_the_checked_tree_say_what_is_tracked(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """QS-620 AC-3: a worktree that classifies the source otherwise than the main checkout."""
    repo = _git_repo(tmp_path, json.dumps({"paths": {"shipped": [SOURCE]}}))
    git_commit_all(repo)
    work = tmp_path / "wt"
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "-q", "-b", "feature", str(work)], check=True)
    write_settings(work, {"paths": {"factory": [SOURCE]}})
    mod = _import_module()
    assert mod.main(["--repo-root", str(repo), "--branch", "feature", "--paths", SOURCE]) == 1
    assert mod.main(["--repo-root", str(work), "--branch", "feature", "--paths", SOURCE]) == 0
    assert "ignored (not drift-tracked)" in capsys.readouterr().err

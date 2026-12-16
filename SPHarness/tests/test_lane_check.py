"""``lane_check``: the declaration of the task's lane, and what its change set crosses.

Moved with their code from the project's gate tests (QS-580 D13), run on
the sample's names and product.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from SPHarness.tests._sample import SAMPLE_NAMES, SAMPLE_PRODUCT, SAMPLE_TESTS, Sample
from SPHarness.tests.conftest import write_settings

FACTORY_TASK = ["kind:feature", "target:factory"]
PRODUCT_TASK = ["kind:bug", "target:product"]
ISSUE = 332
BRANCH = SAMPLE_NAMES.branch(ISSUE)
STORY = SAMPLE_NAMES.story_path(ISSUE)
PRODUCT_FILE = f"{SAMPLE_PRODUCT}/a.py"
TEST_FILE = f"{SAMPLE_TESTS}/test_a.py"


@pytest.fixture
def lane(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The module; its repository a directory that is no git repository, the label cache in ``tmp_path``."""
    import change_set  # type: ignore[import-not-found]
    import lane_check  # type: ignore[import-not-found]

    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setattr(change_set, "REPO_ROOT", root)
    monkeypatch.setattr(change_set, "LABEL_CACHE_FILE", tmp_path / ".lane_check_cache")
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    return lane_check


def _task(lane: Any, labels: list[str] | None, changed: list[str] | None, *, ci: bool | None = None) -> Any:
    """The task branch of issue 332, its labels and its tracked change set; ``ci`` forces the CI test."""
    cs = lane.change_set
    stack = [
        patch.object(cs, "task_issue", return_value=(ISSUE, BRANCH)),
        patch.object(cs, "issue_labels", return_value=labels),
        patch.object(cs, "paths", return_value=changed),
    ]
    if ci is not None:
        stack.append(patch.object(cs, "is_ci", return_value=ci))
    return stack


def _check(lane: Any, labels: list[str] | None, changed: list[str] | None, *, ci: bool | None = None) -> Any:
    patches = _task(lane, labels, changed, ci=ci)
    for p in patches:
        p.start()
    try:
        return lane.check()
    finally:
        for p in reversed(patches):
            p.stop()


def test_a_branch_that_is_no_task_skips_silently(lane: Any) -> None:
    with (
        patch.object(lane.change_set, "task_issue", return_value=None),
        patch.object(lane.change_set, "paths") as paths,
    ):
        assert lane.check() == lane.LaneCheckResult(None, None, None)
    paths.assert_not_called()


def test_a_missing_declaration_fails_with_the_backfill(lane: Any) -> None:
    res = _check(lane, ["bug"], ["SPHarness/docs/x.md"])
    assert res.declaration_missing is not None
    assert f"gh issue edit {ISSUE} --add-label" in res.declaration_missing
    assert "<N>" not in res.declaration_missing
    assert res.warning is None


def test_a_cross_target_diff_warns_and_lists_every_crossing_file(lane: Any) -> None:
    res = _check(lane, FACTORY_TASK, ["SPHarness/scripts/x.py", PRODUCT_FILE, TEST_FILE, STORY])
    assert res.declaration_missing is None
    assert res.warning is not None
    assert PRODUCT_FILE in res.warning and TEST_FILE in res.warning
    assert STORY not in res.warning
    assert "split" in res.warning.lower()
    assert "verify these serve the declared factory purpose" in res.warning.lower()
    assert "SPHarness/docs/lane-model.md" in res.warning


def test_no_crossing_means_no_warning(lane: Any) -> None:
    res = _check(lane, FACTORY_TASK, ["SPHarness/scripts/x.py", "SPHarness/docs/lanes/bug-product.md", "README.md"])
    assert res == lane.LaneCheckResult(None, None, None)


def test_unknown_paths_are_an_fyi_and_neutral_ones_stay_silent(lane: Any) -> None:
    res = _check(lane, FACTORY_TASK, ["mystery.bin", STORY, "scripts/x.sh"])
    assert res.fyi is not None and "mystery.bin" in res.fyi and STORY not in res.fyi
    assert res.warning is None and res.declaration_missing is None


def test_two_labels_are_a_complete_declaration(lane: Any) -> None:
    res = _check(lane, ["kind:feature", "target:factory"], [PRODUCT_FILE])
    assert res.declaration_missing is None and res.warning is not None


def test_a_product_task_warns_on_a_factory_file(lane: Any) -> None:
    res = _check(lane, PRODUCT_TASK, ["SPHarness/scripts/x.py"])
    assert res.warning is not None and "target:product" in res.warning


@pytest.mark.parametrize("ci", [False, True], ids=["local", "ci"])
@pytest.mark.parametrize("unreadable", ["labels", "change-set"])
def test_an_unreadable_input_skips_locally_and_fails_in_ci(lane: Any, ci: bool, unreadable: str) -> None:
    labels = None if unreadable == "labels" else FACTORY_TASK
    changed = None if unreadable == "change-set" else ["SPHarness/scripts/x.py"]
    res = _check(lane, labels, changed, ci=ci)
    if ci:
        assert res.declaration_missing is not None and "failing closed in CI" in res.declaration_missing
    else:
        assert res.declaration_missing is None
        assert res.warning is not None and "skipping (local)" in res.warning


def test_null_labels_fail_the_declaration_rather_than_the_read(lane: Any) -> None:
    """``"labels": null`` is a declaration failure, actionable, not a ``gh`` failure."""
    answer = subprocess.CompletedProcess([], 0, stdout=json.dumps({"labels": None}), stderr="")
    with (
        patch.object(lane.change_set, "task_issue", return_value=(ISSUE, BRANCH)),
        patch.object(lane.change_set, "paths", return_value=["SPHarness/scripts/x.py"]),
        patch.object(lane.change_set, "is_ci", return_value=False),
        patch.object(lane.change_set, "run", return_value=answer),
    ):
        res = lane.check()
    assert res.declaration_missing is not None and f"gh issue edit {ISSUE}" in res.declaration_missing


@pytest.mark.real_task_names
def test_bad_settings_fail_the_check_on_a_task_branch(lane: Any) -> None:
    root = lane.change_set.REPO_ROOT
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    path = write_settings(root, '{"project_prefix": "7x"}')
    answer = subprocess.CompletedProcess([], 0, stdout="ZZ_7\n", stderr="")
    with patch.object(lane.change_set, "run", return_value=answer):
        res = lane.check()
    assert res.declaration_missing is not None
    assert res.declaration_missing.startswith("lane check FAILED: bad project settings")
    assert str(path) in res.declaration_missing and res.warning is None


@pytest.mark.real_task_names
def test_a_branch_that_is_no_task_reads_no_settings(lane: Any) -> None:
    import project_settings  # type: ignore[import-not-found]

    write_settings(lane.change_set.REPO_ROOT, "not json")
    answer = subprocess.CompletedProcess([], 0, stdout="feature\n", stderr="")
    with (
        patch.object(lane.change_set, "run", return_value=answer),
        patch.object(project_settings, "project_prefix", side_effect=AssertionError("read")),
        patch.object(lane.change_set, "paths") as paths,
    ):
        assert lane.check() == lane.LaneCheckResult(None, None, None)
    paths.assert_not_called()


@pytest.mark.real_paths
@pytest.mark.parametrize("content", [None, {"paths": {"product": ["src/", "src"]}}])
def test_paths_that_cannot_be_used_fail_the_check(lane: Any, content: Any) -> None:
    """QS-620 AC-2: the stop's text names the checked tree's file."""
    if content is not None:
        write_settings(lane.change_set.REPO_ROOT, content)
    res = _check(lane, FACTORY_TASK, ["SPHarness/scripts/x.py"])
    tracked = lane.change_set.REPO_ROOT / ".sph" / "settings.json"
    assert res.declaration_missing is not None
    assert res.declaration_missing.startswith(f"lane check FAILED: bad project settings — {tracked}: paths")
    assert res.warning is None and res.fyi is None


@pytest.mark.real_paths
def test_the_check_reads_the_paths_of_the_checked_tree(
    lane: Any, monkeypatch: pytest.MonkeyPatch, sample: Sample, sample_worktree: Path
) -> None:
    """QS-620 AC-3: a pull request that adds a directory and its class is checked with its own setting."""
    paths = {**sample.settings["paths"], "factory": ["new/"]}
    write_settings(sample_worktree, {**sample.settings, "paths": paths})
    found = {}
    for tree in (sample.main, sample_worktree):
        monkeypatch.setattr(lane.change_set, "REPO_ROOT", tree)
        found[tree] = _check(lane, PRODUCT_TASK, ["new/x.sh"])
    assert found[sample.main].fyi is not None and found[sample.main].warning is None
    assert "the setting `paths`" in found[sample.main].fyi
    assert found[sample_worktree].fyi is None and "new/x.sh" in found[sample_worktree].warning


# --------------------------------------------------------------------------- #
# Printing the verdict
# --------------------------------------------------------------------------- #


def test_a_warning_and_an_fyi_go_to_stderr_only(lane: Any, capsys: pytest.CaptureFixture[str]) -> None:
    assert lane.emit_result(lane.LaneCheckResult(None, "WARN-TEXT", "FYI-TEXT")) == 0
    captured = capsys.readouterr()
    assert captured.out == "" and "WARN-TEXT" in captured.err and "FYI-TEXT" in captured.err


def test_a_missing_declaration_is_a_failure(lane: Any, capsys: pytest.CaptureFixture[str]) -> None:
    assert lane.emit_result(lane.LaneCheckResult("MISSING-TEXT", None, None)) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "MISSING-TEXT" in captured.err


def test_a_skip_is_silent(lane: Any, capsys: pytest.CaptureFixture[str]) -> None:
    assert lane.emit_result(lane.LaneCheckResult(None, None, None)) == 0
    assert capsys.readouterr() == ("", "")


def test_run_forwards_the_branch_override(lane: Any) -> None:
    with patch.object(lane, "check", return_value=lane.LaneCheckResult()) as check:
        assert lane.run(BRANCH) == 0
    check.assert_called_once_with(BRANCH)


def test_run_writes_a_warning_to_the_step_summary(
    lane: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    patches = _task(lane, FACTORY_TASK, [PRODUCT_FILE])
    for p in patches:
        p.start()
    try:
        assert lane.run(None) == 0
    finally:
        for p in reversed(patches):
            p.stop()
    assert PRODUCT_FILE in summary.read_text(encoding="utf-8")
    capsys.readouterr()


def test_a_step_summary_that_cannot_be_written_is_no_failure(
    lane: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "missing" / "summary.md"))
    with patch.object(lane, "check", return_value=lane.LaneCheckResult(warning="W")):
        assert lane.run(None) == 0


def test_run_fails_closed_on_a_git_failure_in_ci(lane: Any) -> None:
    patches = _task(lane, FACTORY_TASK, None, ci=True)
    for p in patches:
        p.start()
    try:
        assert lane.run(None) == 1
    finally:
        for p in reversed(patches):
            p.stop()

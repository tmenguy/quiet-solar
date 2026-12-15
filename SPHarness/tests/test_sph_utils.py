"""Tests for SPHarness/scripts/utils.py workflow helper functions."""

from __future__ import annotations

import json
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS
from SPHarness.tests._sample import SAMPLE_PRODUCT

# Add SPHarness/scripts to path so we can import utils
sys.path.insert(0, str(HARNESS_SCRIPTS))

from utils import atomic_write, find_pr_for_branch, get_changed_files  # type: ignore[import-not-found]  # noqa: E402

# --- find_pr_for_branch tests ---


def test_find_pr_for_branch_found(monkeypatch):
    """Returns PR info when a PR exists for the branch."""

    def fake_run(cmd, **kwargs):
        result = MagicMock(returncode=0, stderr="")
        result.stdout = json.dumps([{"number": 42, "url": "https://github.com/org/repo/pull/42", "state": "OPEN"}])
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = find_pr_for_branch("SMP_51")
    assert result is not None
    assert result["pr_number"] == 42
    assert result["url"] == "https://github.com/org/repo/pull/42"


def test_find_pr_for_branch_not_found(monkeypatch):
    """Returns None when no PR exists."""

    def fake_run(cmd, **kwargs):
        result = MagicMock(returncode=0, stderr="")
        result.stdout = "[]"
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = find_pr_for_branch("SMP_99")
    assert result is None


def test_find_pr_for_branch_gh_error(monkeypatch):
    """Returns None on gh CLI error."""

    def fake_run(cmd, **kwargs):
        result = MagicMock(returncode=1, stdout="", stderr="not found")
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = find_pr_for_branch("SMP_51")
    assert result is None


# --- get_changed_files tests ---


def test_get_changed_files_success(monkeypatch):
    """Returns list of changed files."""

    def fake_run(cmd, **kwargs):
        result = MagicMock(returncode=0, stderr="")
        result.stdout = f"{SAMPLE_PRODUCT}/foo.py\ntests/test_foo.py\n"
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = get_changed_files("trunk")
    assert result == [f"{SAMPLE_PRODUCT}/foo.py", "tests/test_foo.py"]


def test_get_changed_files_diffs_against_the_base_on_origin(monkeypatch):
    """QS-540 D9: the diff is against ``origin/<base>``, which a local branch of that name may not exist for."""
    seen = []

    def fake_run(cmd, **kwargs):
        seen.append(cmd)
        return MagicMock(returncode=0, stdout="a.py\n", stderr="")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert get_changed_files("beta-test") == ["a.py"]
    assert seen == [["git", "diff", "--name-only", "origin/beta-test...HEAD"]]


def test_get_changed_files_empty(monkeypatch):
    """Returns empty list when no changes."""

    def fake_run(cmd, **kwargs):
        result = MagicMock(returncode=0, stderr="")
        result.stdout = ""
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = get_changed_files("trunk")
    assert result == []


def test_get_changed_files_git_error(monkeypatch):
    """Returns empty list on git error."""

    def fake_run(cmd, **kwargs):
        result = MagicMock(returncode=1, stdout="", stderr="error")
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = get_changed_files("trunk")
    assert result == []


# --- atomic_write tests (<prefix>-545 review F-003) ---


def test_atomic_write_writes_the_text_with_a_plain_files_mode(tmp_path):
    import os

    target = tmp_path / "new" / "dir" / "out.json"
    atomic_write(target, "{}\n")
    assert target.read_text(encoding="utf-8") == "{}\n"
    umask = os.umask(0)
    os.umask(umask)
    assert target.stat().st_mode & 0o777 == 0o666 & ~umask
    assert sorted(p.name for p in target.parent.iterdir()) == ["out.json"]


def test_atomic_write_leaves_no_temporary_file_on_failure(tmp_path, monkeypatch):
    import os

    def boom(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="replace failed"):
        atomic_write(tmp_path / "out.json", "{}")
    assert list(tmp_path.iterdir()) == []


def test_atomic_write_raises_on_a_lone_surrogate(tmp_path):
    with pytest.raises(ValueError):
        atomic_write(tmp_path / "out.json", "\ud800")
    assert list(tmp_path.iterdir()) == []

"""Tests for scripts/qs/utils.py workflow helper functions."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

# Add scripts/qs to path so we can import utils
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts" / "qs"))

from utils import find_pr_for_branch, get_changed_files

# --- find_pr_for_branch tests ---


def test_find_pr_for_branch_found(monkeypatch):
    """Returns PR info when a PR exists for the branch."""

    def fake_run(cmd, **kwargs):
        result = MagicMock(returncode=0, stderr="")
        result.stdout = json.dumps([{"number": 42, "url": "https://github.com/org/repo/pull/42", "state": "OPEN"}])
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = find_pr_for_branch("QS_51")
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
    result = find_pr_for_branch("QS_99")
    assert result is None


def test_find_pr_for_branch_gh_error(monkeypatch):
    """Returns None on gh CLI error."""

    def fake_run(cmd, **kwargs):
        result = MagicMock(returncode=1, stdout="", stderr="not found")
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = find_pr_for_branch("QS_51")
    assert result is None


# --- get_changed_files tests ---


def test_get_changed_files_success(monkeypatch):
    """Returns list of changed files."""

    def fake_run(cmd, **kwargs):
        result = MagicMock(returncode=0, stderr="")
        result.stdout = "custom_components/quiet_solar/foo.py\ntests/test_foo.py\n"
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = get_changed_files("main")
    assert result == ["custom_components/quiet_solar/foo.py", "tests/test_foo.py"]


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
    result = get_changed_files("main")
    assert result == []


def test_get_changed_files_git_error(monkeypatch):
    """Returns empty list on git error."""

    def fake_run(cmd, **kwargs):
        result = MagicMock(returncode=1, stdout="", stderr="error")
        return result

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = get_changed_files("main")
    assert result == []

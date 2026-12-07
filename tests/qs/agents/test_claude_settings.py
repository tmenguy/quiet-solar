"""``.claude/settings.json`` lets the agents run their scripts without a prompt."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = (
    "check_doc_drift.py",
    "finish_task.py",
    "issue_links.py",
    "pr_ready.py",
    "review_ledger.py",
    "split_task.py",
    "what_next.py",
)


def _allow() -> list[str]:
    settings = json.loads((REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    return settings["permissions"]["allow"]


@pytest.mark.parametrize("script", SCRIPTS)
def test_settings_allow_the_script_from_any_directory(script: str) -> None:
    """Both forms: run from the worktree root, and through a path that ends in ``scripts/qs/``."""
    assert (REPO_ROOT / "scripts" / "qs" / script).is_file()
    allow = _allow()
    assert f"Bash(python scripts/qs/{script}:*)" in allow
    assert f"Bash(python **/scripts/qs/{script}:*)" in allow


def test_settings_allow_git_show() -> None:
    """A planner reads its parent task's story from ``main`` with ``git show``."""
    assert "Bash(git show:*)" in _allow()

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
    "sweep_sessions.py",
    "what_next.py",
)


def _settings() -> dict:
    return json.loads((REPO_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))


def _allow() -> list[str]:
    return _settings()["permissions"]["allow"]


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


GUARD = (
    'if [ -x "$CLAUDE_PROJECT_DIR/venv/bin/python" ]; then exec "$CLAUDE_PROJECT_DIR/venv/bin/python" '
    '"$CLAUDE_PROJECT_DIR/scripts/qs/session_guard.py"; fi'
)


def test_the_archive_guard_is_declared() -> None:
    """QS-498 AC-15: one command, the same for the three events; ``PreToolUse`` on ``Bash`` only."""
    assert (REPO_ROOT / "scripts" / "qs" / "session_guard.py").is_file()
    hooks = _settings()["hooks"]
    assert set(hooks) == {"SessionStart", "PreToolUse", "Stop"}
    for event, groups in hooks.items():
        [group] = groups
        assert group.get("matcher") == ("Bash" if event == "PreToolUse" else None), event
        assert group["hooks"] == [{"type": "command", "command": GUARD, "timeout": 10}], event

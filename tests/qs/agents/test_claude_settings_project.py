"""``.claude/settings.json`` lets the agents run their scripts without a prompt.

Split from ``test_claude_settings.py`` (QS-547 D6): these tests read this
installation's ``.claude/settings.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.qs._paths import HARNESS_SCRIPTS, PROJECT_ROOT
from tests.qs.agents.test_claude_settings import TRACES, _allows

pytestmark = pytest.mark.project_check

SCRIPTS = (
    "check_doc_drift.py",
    "finish_task.py",
    "issue_links.py",
    "pr_ready.py",
    "review_ledger.py",
    "split_task.py",
    "sweep_sessions.py",
    "verify.py",
    "what_next.py",
)


def _settings() -> dict:
    return json.loads((PROJECT_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))


def _allow() -> list[str]:
    return _settings()["permissions"]["allow"]


@pytest.mark.parametrize("script", SCRIPTS)
def test_settings_allow_the_script_from_any_directory(script: str) -> None:
    """Both forms: run from the worktree root, and through a path that ends in ``scripts/qs/``."""
    assert (HARNESS_SCRIPTS / script).is_file()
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
    assert (HARNESS_SCRIPTS / "session_guard.py").is_file()
    hooks = _settings()["hooks"]
    assert set(hooks) == {"SessionStart", "PreToolUse", "Stop"}
    for event, groups in hooks.items():
        [group] = groups
        assert group.get("matcher") == ("Bash" if event == "PreToolUse" else None), event
        assert group["hooks"] == [{"type": "command", "command": GUARD, "timeout": 10}], event


# The ratchet on the project's traces (<prefix>-545 D15): its check runs without a prompt, its --lower prompts.
TRACES_RULES = (
    f"Bash(python {TRACES})",
    f"Bash(python {TRACES} --json)",
    f"Bash(python **/{TRACES})",
    f"Bash(python **/{TRACES} --json)",
)
LOWER_COMMANDS = [
    f"python {where}{TRACES} {args}"
    for where in ("", "/x/")
    for args in ("--lower", "--json --lower", "--lower --json")
]


def test_the_traces_check_is_allowed_exactly() -> None:
    assert (HARNESS_SCRIPTS / Path(TRACES).name).is_file()
    allow = _allow()
    assert all(rule in allow for rule in TRACES_RULES)
    assert _allows(f"Bash(python **/{TRACES})", f"python /x/{TRACES}")


@pytest.mark.parametrize("command", LOWER_COMMANDS)
def test_no_rule_allows_lowering_the_baseline(command: str) -> None:
    assert [rule for rule in _allow() if _allows(rule, command)] == []

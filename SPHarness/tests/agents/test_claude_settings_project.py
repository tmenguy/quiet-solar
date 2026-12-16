"""``.claude/settings.json`` lets the agents run their scripts without a prompt.

Split from ``test_claude_settings.py`` (QS-547 D6): these tests read this
installation's ``.claude/settings.json``.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS, PROJECT_ROOT
from SPHarness.tests.agents._rendered import agents_dir
from SPHarness.tests.agents.test_claude_settings import TRACES, _allows
from SPHarness.tests.conftest import write_harness_python

pytestmark = pytest.mark.project_check

SCRIPTS = (
    "check_doc_drift.py",
    "finish_task.py",
    "harness_env.py",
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
    """Both forms: run from the worktree root, and through a path that ends in ``SPHarness/scripts/``."""
    assert (HARNESS_SCRIPTS / script).is_file()
    allow = _allow()
    assert f"Bash(python SPHarness/scripts/{script}:*)" in allow
    assert f"Bash(python **/SPHarness/scripts/{script}:*)" in allow


def test_settings_allow_every_script_a_rendered_agent_runs() -> None:
    """QS-620 AC-11: in both forms; the ratchet's rules are exact, and no agent runs it."""
    called = {
        script
        for path in agents_dir().glob("*.md")
        for script in re.findall(r"\bpython SPHarness/scripts/(\w+\.py)", path.read_text(encoding="utf-8"))
    }
    assert {"review_ledger.py", "setup_task.py"} <= called
    allow = _allow()
    for form in ("python SPHarness/scripts/{}", "python /x/SPHarness/scripts/{}"):
        commands = [f"{form.format(script)} --flag" for script in sorted(called)]
        assert [command for command in commands if not any(_allows(rule, command) for rule in allow)] == []


@pytest.mark.parametrize(
    "command",
    [
        "python -m SPHarness.scripts.setup_task 42",
        "python -c 'import SPHarness.scripts.review_ledger'",
        "python -c 'import sys; sys.path.insert(0, \"SPHarness/scripts\"); import review_ledger'",
    ],
)
def test_no_rule_allows_a_module_of_the_harness(command: str) -> None:
    """QS-620 AC-11: an agent runs the harness by its scripts only."""
    assert [rule for rule in _allow() if _allows(rule, command)] == []
    assert [
        rule for rule in _allow() if "SPHarness.scripts" in rule or rule.startswith(("Bash(python -", "Bash(python:"))
    ] == []


def test_settings_allow_git_show() -> None:
    """A planner reads its parent task's story from ``main`` with ``git show``."""
    assert "Bash(git show:*)" in _allow()


def test_settings_allow_the_harness_setup_in_its_python3_form() -> None:
    """QS-589 AC-4: the missing-environment message names ``python3 SPHarness/scripts/harness_env.py --setup``."""
    allow = _allow()
    assert "Bash(python3 SPHarness/scripts/harness_env.py:*)" in allow
    assert "Bash(python3 **/SPHarness/scripts/harness_env.py:*)" in allow


MISSING = (
    "the harness's environment is missing: $CLAUDE_PROJECT_DIR/.sph/venv/bin/python"
    " — run: python3 SPHarness/scripts/harness_env.py --setup"
)
GUARD = (
    'if [ -x "$CLAUDE_PROJECT_DIR/.sph/venv/bin/python" ]; then exec "$CLAUDE_PROJECT_DIR/.sph/venv/bin/python" '
    '"$CLAUDE_PROJECT_DIR/SPHarness/scripts/session_guard.py"; fi; [ -d "$CLAUDE_PROJECT_DIR" ] || exit 0; '
    f'echo "{MISSING}" >&2; exit 1'
)


def test_the_archive_guard_is_declared() -> None:
    """QS-498 AC-15, QS-608 AC-6: one group with one command, the same for the three events; ``PreToolUse`` on
    ``Bash`` only."""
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


def _hook_commands() -> list[str]:
    return [hook["command"] for groups in _settings()["hooks"].values() for group in groups for hook in group["hooks"]]


@pytest.mark.parametrize("built", [True, False], ids=["built", "missing"])
def test_each_hook_runs_the_guard_on_the_harness_environment_or_says_it_is_missing(tmp_path: Path, built: bool) -> None:
    """QS-589 AC-4, D6: the guard on ``.sph/venv``'s interpreter, no ``venv`` needed; without it, the message on
    stderr and exit 1, a non-blocking hook error."""
    project = tmp_path / "project"
    (project / "venv" / "bin").mkdir(parents=True)  # the project's venv is never run
    (project / "venv" / "bin" / "python").write_text("#!/bin/sh\necho venv >&2\nexit 7\n")
    (project / "venv" / "bin" / "python").chmod(0o755)
    log = tmp_path / "calls"
    if built:
        write_harness_python(project, f'#!/bin/sh\necho "$@" >> "{log}"\nexit 0\n')
    env = {"PATH": os.environ["PATH"], "CLAUDE_PROJECT_DIR": str(project)}
    commands = _hook_commands()
    assert len(commands) == 3
    for command in commands:
        result = subprocess.run(["sh", "-c", command], env=env, capture_output=True, text=True, check=False)
        if built:
            assert (result.returncode, result.stderr) == (0, "")
        else:
            assert result.returncode == 1
            assert result.stderr == MISSING.replace("$CLAUDE_PROJECT_DIR", str(project)) + "\n"
    calls = log.read_text().splitlines() if built else []
    assert calls == ([str(project / "SPHarness" / "scripts" / "session_guard.py")] * 3 if built else [])


def test_a_hook_in_a_removed_project_says_nothing(tmp_path: Path) -> None:
    """QS-589 review F-010: after the finish removed the worktree, its session's hooks have nothing to guard and
    no environment to ask for."""
    env = {"PATH": os.environ["PATH"], "CLAUDE_PROJECT_DIR": str(tmp_path / "removed")}
    for command in _hook_commands():
        result = subprocess.run(["sh", "-c", command], env=env, capture_output=True, text=True, check=False)
        assert (result.returncode, result.stdout, result.stderr) == (0, "", "")

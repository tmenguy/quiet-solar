"""What the harness puts in a project's ``.claude/settings.json``: the agents run their scripts without a prompt.

The original is read, ``SPHarness/install/claude-settings.json``;
``check_project.py`` says whether a project holds it.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
from pathlib import Path

import pytest

from SPHarness.tests._paths import HARNESS_INSTALL, HARNESS_SCRIPTS
from SPHarness.tests.agents._rendered import agents_dir
from SPHarness.tests.conftest import write_harness_python, write_step

# The check of the project's traces: the one script whose rules name each form it may run in.
TRACES = "SPHarness/scripts/project_traces.py"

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
    return json.loads((HARNESS_INSTALL / "claude-settings.json").read_text(encoding="utf-8"))


def _allow() -> list[str]:
    return _settings()["permissions"]["allow"]


def _allows(rule: str, command: str) -> bool:
    """Whether the allow rule ``rule`` lets ``command`` run: ``Bash(`` and ``)`` stripped, a trailing ``:*`` as
    ``*``, then a shell-style match of the whole command."""
    if not (rule.startswith("Bash(") and rule.endswith(")")):
        return False
    pattern = rule[len("Bash(") : -1]
    if pattern.endswith(":*"):
        pattern = pattern[: -len(":*")] + "*"
    return fnmatch.fnmatchcase(command, pattern)


def test_the_matcher_matches_a_prefix_rule() -> None:
    assert _allows("Bash(python SPHarness/scripts/what_next.py:*)", "python SPHarness/scripts/what_next.py --text")
    assert not _allows("Bash(python SPHarness/scripts/what_next.py:*)", f"python {TRACES} --json")


@pytest.mark.parametrize("script", ["sync_project.py", "check_project.py"])
def test_no_rule_allows_the_installation_by_itself(script: str) -> None:
    """With one for the sync, an agent could change the original, run it, and widen its own rights unasked."""
    commands = [f"python SPHarness/scripts/{script}", f"python /x/SPHarness/scripts/{script} --check"]
    assert [rule for rule in _allow() for command in commands if _allows(rule, command)] == []


@pytest.mark.parametrize("script", SCRIPTS)
def test_settings_allow_the_script_from_any_directory(script: str) -> None:
    """Both forms: run from the worktree root, and through a path that ends in ``SPHarness/scripts/``."""
    assert (HARNESS_SCRIPTS / script).is_file()
    allow = _allow()
    assert f"Bash(python SPHarness/scripts/{script}:*)" in allow
    assert f"Bash(python **/SPHarness/scripts/{script}:*)" in allow


def test_settings_allow_every_script_a_rendered_agent_runs() -> None:
    """In both forms; the rules of the check of the traces are exact, and no agent runs it."""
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
    """An agent runs the harness by its scripts only."""
    assert [rule for rule in _allow() if _allows(rule, command)] == []
    assert [
        rule for rule in _allow() if "SPHarness.scripts" in rule or rule.startswith(("Bash(python -", "Bash(python:"))
    ] == []


def test_settings_allow_git_show() -> None:
    """A planner reads its parent task's story from ``main`` with ``git show``."""
    assert "Bash(git show:*)" in _allow()


def test_settings_allow_the_harness_setup_in_its_python3_form() -> None:
    """The missing-environment message names ``python3 SPHarness/scripts/harness_env.py --setup``."""
    allow = _allow()
    assert "Bash(python3 SPHarness/scripts/harness_env.py:*)" in allow
    assert "Bash(python3 **/SPHarness/scripts/harness_env.py:*)" in allow


MISSING = (
    "the harness's environment is missing: $CLAUDE_PROJECT_DIR/.sph/venv/bin/python"
    " — run: python3 SPHarness/scripts/harness_env.py --setup"
)
EMPTY = (
    "SPHarness/ is empty or incomplete: $CLAUDE_PROJECT_DIR/SPHarness/scripts/session_guard.py is missing"
    " — run: git submodule update --init SPHarness; when git says that the directory is not empty, move out what you want"
    " to keep, then run: rm -rf SPHarness && git submodule update --init SPHarness"
)
GUARD = (
    '[ -d "$CLAUDE_PROJECT_DIR" ] || exit 0; '
    '[ -f "$CLAUDE_PROJECT_DIR/SPHarness/scripts/session_guard.py" ] || { '
    f'echo "{EMPTY}" >&2; exit 1; }}; '
    'if [ -x "$CLAUDE_PROJECT_DIR/.sph/venv/bin/python" ]; then exec "$CLAUDE_PROJECT_DIR/.sph/venv/bin/python" '
    '"$CLAUDE_PROJECT_DIR/SPHarness/scripts/session_guard.py"; fi; '
    f'echo "{MISSING}" >&2; exit 1'
)


def test_the_archive_guard_is_declared() -> None:
    """One group with one command, the same for the three events; ``PreToolUse`` on
    ``Bash`` only."""
    assert (HARNESS_SCRIPTS / "session_guard.py").is_file()
    hooks = _settings()["hooks"]
    assert set(hooks) == {"SessionStart", "PreToolUse", "Stop"}
    for event, groups in hooks.items():
        [group] = groups
        assert group.get("matcher") == ("Bash" if event == "PreToolUse" else None), event
        assert group["hooks"] == [{"type": "command", "command": GUARD, "timeout": 10}], event


# The check of the project's traces runs without a prompt, in these forms only.
TRACES_RULES = (
    f"Bash(python {TRACES})",
    f"Bash(python {TRACES} --json)",
    f"Bash(python **/{TRACES})",
    f"Bash(python **/{TRACES} --json)",
)


def test_the_traces_check_is_allowed_exactly() -> None:
    assert (HARNESS_SCRIPTS / Path(TRACES).name).is_file()
    allow = _allow()
    assert all(rule in allow for rule in TRACES_RULES)
    assert _allows(f"Bash(python **/{TRACES})", f"python /x/{TRACES}")


def _hook_commands() -> list[str]:
    return [hook["command"] for groups in _settings()["hooks"].values() for group in groups for hook in group["hooks"]]


@pytest.mark.parametrize("built", [True, False], ids=["built", "missing"])
def test_each_hook_runs_the_guard_on_the_harness_environment_or_says_it_is_missing(tmp_path: Path, built: bool) -> None:
    """The guard on ``.sph/venv``'s interpreter, no ``venv`` needed; without it, the message on
    stderr and exit 1, a non-blocking hook error."""
    project = tmp_path / "project"
    (project / "venv" / "bin").mkdir(parents=True)  # the project's venv is never run
    (project / "venv" / "bin" / "python").write_text("#!/bin/sh\necho venv >&2\nexit 7\n")
    (project / "venv" / "bin" / "python").chmod(0o755)
    write_step(project, "SPHarness/scripts/session_guard.py", "")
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


@pytest.mark.parametrize("built", [True, False], ids=["built", "missing"])
def test_a_hook_without_the_harness_says_it_and_blocks_nothing(tmp_path: Path, built: bool) -> None:
    """``SPHarness/`` is empty, as a clone or a worktree leaves a submodule. Python, given a file that is not there,
    exits 2, which blocks the command, the one that fills the directory included. After a merge that made it a
    submodule, what git does not track is still there: the message says that case too."""
    project = tmp_path / "project"
    (project / "SPHarness").mkdir(parents=True)
    if built:
        write_harness_python(project)
    env = {"PATH": os.environ["PATH"], "CLAUDE_PROJECT_DIR": str(project)}
    for command in _hook_commands():
        result = subprocess.run(["sh", "-c", command], env=env, capture_output=True, text=True, check=False)
        assert (result.returncode, result.stdout) == (1, "")
        assert result.stderr == EMPTY.replace("$CLAUDE_PROJECT_DIR", str(project)) + "\n"


def test_a_hook_in_a_removed_project_says_nothing(tmp_path: Path) -> None:
    """After the finish removed the worktree, its session's hooks have nothing to guard and
    no environment to ask for."""
    env = {"PATH": os.environ["PATH"], "CLAUDE_PROJECT_DIR": str(tmp_path / "removed")}
    for command in _hook_commands():
        result = subprocess.run(["sh", "-c", command], env=env, capture_output=True, text=True, check=False)
        assert (result.returncode, result.stdout, result.stderr) == (0, "", "")

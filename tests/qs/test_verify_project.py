"""The harness calls the contract, never the project's gate by name (QS-580 AC-5, AC-6).

Reads this installation: the agent templates, the slash commands, the
Claude settings, ``CLAUDE.md``, the harness's scripts and the harness tests.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
from pathlib import Path

import pytest

from tests.qs._paths import AGENT_TEMPLATES, HARNESS_SCRIPTS, HARNESS_TESTS, PROJECT_ROOT, WORKTREE_SETUP

pytestmark = pytest.mark.project_check

# The project's gate, by its module name: `tests/test_quality_gate.py`, a project test file the harness classifies,
# is not a call of it.
_GATE = re.compile(r"(?<!test_)quality_gate")
_GATE_MODULE = "quality_gate"


def _callers() -> list[Path]:
    """The files that call the project's verification: the harness's and the agents'."""
    scripts = [
        path
        for path in sorted(HARNESS_SCRIPTS.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix in (".py", ".j2", ".md", ".sh")
    ]
    commands = sorted((PROJECT_ROOT / ".claude" / "commands").glob("*.md"))
    return [
        *scripts,
        *commands,
        PROJECT_ROOT / ".claude" / "settings.json",
        PROJECT_ROOT / "CLAUDE.md",
        WORKTREE_SETUP,
    ]


def test_the_callers_hold_the_templates_and_the_scripts() -> None:
    callers = set(_callers())
    assert AGENT_TEMPLATES / "_implement.md.j2" in callers
    assert HARNESS_SCRIPTS / "verify.py" in callers
    assert HARNESS_SCRIPTS / "finish_task.py" in callers


def test_no_caller_names_the_gate() -> None:
    """AC-5: they name ``scripts/qs/verify.py`` and its modes."""
    found = [
        f"{path.relative_to(PROJECT_ROOT)}:{number}: {line.strip()}"
        for path in _callers()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if _GATE.search(line)
    ]
    assert found == []


def test_the_claude_settings_allow_verify_in_both_forms() -> None:
    allow = json.loads((PROJECT_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))["permissions"]["allow"]
    assert "Bash(python scripts/qs/verify.py:*)" in allow
    assert "Bash(python **/scripts/qs/verify.py:*)" in allow


def _imports(tree: ast.Module) -> set[str]:
    names = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    names |= {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
    return {name.split(".")[0] for name in names}


def test_no_harness_test_imports_the_gate() -> None:
    """AC-6: the helpers they need are the harness's (``gate_helpers``); the gate's tests are the project's."""
    importing = [
        path.relative_to(HARNESS_TESTS).as_posix()
        for path in sorted(HARNESS_TESTS.rglob("*.py"))
        if _GATE_MODULE in _imports(ast.parse(path.read_text(encoding="utf-8")))
    ]
    assert importing == []


def test_the_import_scan_sees_an_import() -> None:
    assert _imports(ast.parse("import quality_gate\nfrom quality_gate import x\nfrom a.b import c\n")) == {
        "quality_gate",
        "a",
    }


def test_the_harness_coverage_data_is_ignored() -> None:
    """QS-590 AC-5: the measured run's data, under ``.qs/coverage/`` (``scripts/qs/coverage.ini``), is never tracked."""
    data = [".qs/coverage/.coverage", ".qs/coverage/.coverage.host.1.x"]
    result = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "check-ignore", *data], capture_output=True, text=True, check=False
    )
    assert result.stdout.splitlines() == data, result.stderr

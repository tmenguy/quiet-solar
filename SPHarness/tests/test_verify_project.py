"""The harness calls the project's bricks, never a file of the project's own (QS-580 AC-5, AC-6, QS-616 AC-8).

Reads this installation: the agent templates, the slash commands, the
Claude settings, the entry files ``AGENTS.md`` and ``CLAUDE.md``, the harness's scripts and the harness tests.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pytest

from SPHarness.tests._paths import AGENT_TEMPLATES, HARNESS_SCRIPTS, HARNESS_TESTS, PROJECT_ROOT, WORKTREE_SETUP

pytestmark = pytest.mark.project_check

# The project's gate, by its module name: `tests/test_quality_gate.py`, a project test file the harness classifies,
# is not a call of it.
_GATE = re.compile(r"(?<!test_)quality_gate")


def _callers() -> list[Path]:
    """The files that call the project's verification: the harness's and the agents'."""
    scripts = [
        path
        for path in sorted(HARNESS_SCRIPTS.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix in (".py", ".j2", ".md", ".sh")
    ]
    commands = sorted((PROJECT_ROOT / ".claude" / "commands").glob("sph-*.md"))
    return [
        *scripts,
        *commands,
        PROJECT_ROOT / ".claude" / "settings.json",
        PROJECT_ROOT / "AGENTS.md",
        PROJECT_ROOT / "CLAUDE.md",
        WORKTREE_SETUP,
    ]


def test_the_callers_hold_the_templates_and_the_scripts() -> None:
    callers = set(_callers())
    assert AGENT_TEMPLATES / "_implement.md.j2" in callers
    assert HARNESS_SCRIPTS / "verify.py" in callers
    assert HARNESS_SCRIPTS / "finish_task.py" in callers


def test_no_caller_names_the_gate() -> None:
    """AC-5: they name ``SPHarness/scripts/verify.py`` and its modes."""
    found = [
        f"{path.relative_to(PROJECT_ROOT)}:{number}: {line.strip()}"
        for path in _callers()
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if _GATE.search(line)
    ]
    assert found == []


def test_the_claude_settings_allow_verify_in_both_forms() -> None:
    allow = json.loads((PROJECT_ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))["permissions"]["allow"]
    assert "Bash(python SPHarness/scripts/verify.py:*)" in allow
    assert "Bash(python **/SPHarness/scripts/verify.py:*)" in allow


def _imports(tree: ast.Module) -> set[str]:
    """The top-level names of the modules ``tree`` imports, a relative import apart."""
    names = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    names |= {
        node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module and not node.level
    }
    return {name.split(".")[0] for name in names}


def _project_modules() -> set[str]:
    """What a module of the project is imported by: the repository's top-level packages but the harness's, and the
    modules of its ``scripts/``."""
    packages = {path.parent.name for path in PROJECT_ROOT.glob("*/__init__.py")} - {"SPHarness"}
    return packages | {path.stem for path in (PROJECT_ROOT / "scripts").glob("*.py")}


def test_no_harness_module_or_test_imports_the_project() -> None:
    """AC-8: the two sides meet at the bricks only."""
    modules = _project_modules()
    assert {"quality_gate", "tests"} <= modules
    found = {
        f"{path.relative_to(PROJECT_ROOT)}: {name}"
        for directory in (HARNESS_SCRIPTS, HARNESS_TESTS)
        for path in directory.rglob("*.py")
        for name in _imports(ast.parse(path.read_text(encoding="utf-8"))) & modules
    }
    assert found == set()


def test_the_import_scan_sees_an_import() -> None:
    source = "import quality_gate\nfrom quality_gate import x\nfrom a.b import c\nfrom .tests import d\n"
    assert _imports(ast.parse(source)) == {"quality_gate", "a"}


_BRICKS = "scripts/project"
_BRICKS_RE = re.compile(rf"{_BRICKS}(?!\w)")


def _brick_paths(path: Path) -> list[str]:
    """The code of a harness's script that writes the bricks' directory: its strings, the docstrings apart; a shell
    script's lines, the comments apart."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".sh":
        return [line for line in text.splitlines() if _BRICKS_RE.search(line) and not line.lstrip().startswith("#")]
    tree = ast.parse(text)
    prose = {
        id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and _BRICKS_RE.search(node.value)
        and id(node) not in prose
    ]


def test_the_bricks_place_has_two_homes() -> None:
    """AC-8: ``bricks.py``, which the Python scripts ask, and the shell script, which cannot."""
    homes = {
        path.relative_to(HARNESS_SCRIPTS).as_posix(): _brick_paths(path)
        for path in sorted(HARNESS_SCRIPTS.rglob("*"))
        if path.suffix in (".py", ".sh") and _brick_paths(path)
    }
    assert homes == {
        "bricks.py": [_BRICKS],
        "worktree-setup.sh": ['BRICK="${MAIN_DIR}/scripts/project/worktree.sh"'],
    }

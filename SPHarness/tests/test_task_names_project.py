"""The prefix guard on this installation: its prefix, its tree, its ``pytest.ini``.

Split from ``test_task_names.py`` (QS-547 D6, D19, D21). The guard reads the
prefix from the setting ``project_prefix`` of the tree it checks (<prefix>-548
D2): here, this installation's ``.sph/settings.json``. The nested run starts in
this installation's root and reads its ``pytest.ini``.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from SPHarness.tests._paths import AGENT_TEMPLATES, HARNESS_SCRIPTS, HARNESS_TESTS, PROJECT_ROOT, WORKTREE_SETUP
from SPHarness.tests.test_task_names import (
    guard_names,
    guard_patterns,
    script_offences,
    shell_offences,
    template_offences,
)

pytestmark = pytest.mark.project_check

GUARD_NAMES = guard_names(PROJECT_ROOT)


def test_the_guard_patterns_are_those_of_this_installation() -> None:
    """<prefix>-548 AC-1: the guard's patterns are those of the names the tree's settings give."""
    tree = guard_names(PROJECT_ROOT)
    assert GUARD_NAMES.prefix == tree.prefix
    standalone, exempt = guard_patterns(tree)
    assert standalone.pattern == tree.standalone_prefix().pattern
    assert exempt.pattern.endswith("|" + tree.past_task_reference().pattern)
    assert exempt.flags == tree.past_task_reference().flags


def test_no_script_writes_the_prefix() -> None:
    scripts = sorted(path for path in HARNESS_SCRIPTS.rglob("*.py") if path.name != "task_names.py")
    assert scripts
    offences = [line for path in scripts for line in script_offences(path, GUARD_NAMES)]
    assert offences == []


def test_no_template_writes_the_prefix() -> None:
    templates = sorted(AGENT_TEMPLATES.glob("*.j2"))
    assert templates
    offences = {path.name: template_offences(path.read_text(encoding="utf-8"), GUARD_NAMES) for path in templates}
    assert {name: lines for name, lines in offences.items() if lines} == {}
    assert shell_offences(WORKTREE_SETUP.read_text(encoding="utf-8"), GUARD_NAMES) == []


def test_the_guard_module_collects_on_its_own() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "--confcutdir=SPHarness/tests",
            str(HARNESS_TESTS / "test_task_names.py"),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

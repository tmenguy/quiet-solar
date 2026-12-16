"""The prefix guard on the project's prefix: no file of the harness writes it.

The guard of ``test_task_names.py`` reads the prefix from the setting
``project_prefix`` of the tree it checks (<prefix>-548 D2): here, the project's
``.sph/settings.json``.
"""

from __future__ import annotations

import pytest

from SPHarness.tests._paths import AGENT_TEMPLATES, HARNESS_SCRIPTS, PROJECT_ROOT, WORKTREE_SETUP
from SPHarness.tests.test_task_names import (
    guard_names,
    guard_patterns,
    script_offences,
    shell_offences,
    template_offences,
)

pytestmark = pytest.mark.project_check


def test_the_guard_patterns_are_those_of_the_project() -> None:
    """<prefix>-548 AC-1: the guard's patterns are those of the names the tree's settings give."""
    tree = guard_names(PROJECT_ROOT)
    standalone, exempt = guard_patterns(tree)
    assert standalone.pattern == tree.standalone_prefix().pattern
    assert exempt.pattern.endswith("|" + tree.past_task_reference().pattern)
    assert exempt.flags == tree.past_task_reference().flags


def test_no_script_writes_the_prefix() -> None:
    scripts = sorted(path for path in HARNESS_SCRIPTS.rglob("*.py") if path.name != "task_names.py")
    assert scripts
    names = guard_names(PROJECT_ROOT)
    offences = [line for path in scripts for line in script_offences(path, names)]
    assert offences == []


def test_no_template_writes_the_prefix() -> None:
    templates = sorted(AGENT_TEMPLATES.glob("*.j2"))
    assert templates
    names = guard_names(PROJECT_ROOT)
    offences = {path.name: template_offences(path.read_text(encoding="utf-8"), names) for path in templates}
    assert {name: lines for name, lines in offences.items() if lines} == {}
    assert shell_offences(WORKTREE_SETUP.read_text(encoding="utf-8"), names) == []

"""The matcher of ``.claude/settings.json``'s allow rules, on strings.

The tests that read the project's ``.claude/settings.json`` are in
``test_claude_settings_project.py`` (QS-547 D6).
"""

from __future__ import annotations

import fnmatch

# The check of the project's traces (<prefix>-545 D15): the one script whose rules name each form it may run in.
TRACES = "SPHarness/scripts/project_traces.py"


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

"""This installation's rule files: the method's rules and the project's, and the ``CLAUDE.md`` that imports them.

Split from ``test_rule_files.py`` (QS-547 D6): these tests read
``SPHarness/docs/`` and ``CLAUDE.md``.
"""

from __future__ import annotations

import pytest

from SPHarness.tests._paths import PROJECT_ROOT
from SPHarness.tests.agents._rendered import agents_dir, collapsed
from SPHarness.tests.agents.test_rule_files import _headings, _imports, _sections

pytestmark = pytest.mark.project_check

WORKFLOW = PROJECT_ROOT / "SPHarness" / "docs"
RULES = WORKFLOW / "rules.md"
PROJECT_RULES = WORKFLOW / "project-rules.md"
METHOD_HEADINGS = [
    "Sources of truth",
    "Lanes",
    "Tests",
    "The quality gate",
    "Doc maintenance",
    "Issues from a task",
    "Pull requests",
    "Commits",
]
EXCEPT = "(except `SPHarness/docs/method.md`)"
AS_CODE = "the root `CLAUDE.md` and the page it imports, `SPHarness/docs/method.md`"


def test_the_method_rules_have_their_headings_and_open_on_the_project_part() -> None:
    """AC-1: the headings of the contract, in order; the opening names the project's file."""
    text = RULES.read_text(encoding="utf-8")
    assert _headings(RULES) == METHOD_HEADINGS
    opening = text.split("\n## ", 1)[0]
    assert "[project-rules.md](project-rules.md)" in opening
    assert "| [overview.md](overview.md) |" in opening  # the on-demand table


def test_each_project_section_points_to_the_method_section() -> None:
    """AC-3: a subset of the method's headings plus ``Product rules``; each points to its own."""
    project = _sections(PROJECT_RULES)
    headings = [heading for heading, _ in project]
    method = set(_headings(RULES))
    assert len(headings) == len(set(headings)), headings
    assert set(headings) <= method | {"Product rules"}
    assert {"Lanes", "The quality gate", "Doc maintenance"} <= set(headings)
    for heading, body in project:
        if heading == "Product rules":
            continue
        first = body.strip().split("\n", 1)[0]
        assert first == f'The method\'s rule: [rules.md](rules.md) "{heading}".', heading
        assert heading in method, heading


def test_claude_md_imports_the_method_page() -> None:
    """Contracts: the import line stands on its own, outside any code block."""
    text = (PROJECT_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert _imports(text) == ["SPHarness/docs/method.md"]
    assert (WORKFLOW / "method.md").read_text(encoding="utf-8").startswith("# The development method\n")


def test_the_imported_page_is_code_for_the_reviewers() -> None:
    """AC-11: every definition of agent text excepts ``method.md``; it is code next to ``CLAUDE.md``."""
    expected = {
        "sph-review-correctness-hunter": (2, True),
        "sph-review-fit-auditor": (1, True),
        "sph-review-edge-case-hunter": (1, False),
    }
    for stem, (excepts, as_code) in expected.items():
        text = collapsed((agents_dir() / f"{stem}.md").read_text(encoding="utf-8"))
        assert text.count(EXCEPT) == excepts, stem
        assert (AS_CODE in text) is as_code, stem
    review = collapsed((WORKFLOW / "adversarial-review.md").read_text(encoding="utf-8"))
    assert review.count(EXCEPT) == 2

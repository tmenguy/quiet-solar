"""This installation's rule files: the method's rules and the project's, and the entry files that lead to the method.

Split from ``test_rule_files.py`` (QS-547 D6): these tests read
``SPHarness/docs/``, the project's pages, ``AGENTS.md`` and ``CLAUDE.md``.
"""

from __future__ import annotations

import pytest

from SPHarness.tests._paths import PROJECT_ROOT
from SPHarness.tests.agents._rendered import agents_dir, collapsed
from SPHarness.tests.agents.test_rule_files import _headings, _imports, _sections

pytestmark = pytest.mark.project_check

WORKFLOW = PROJECT_ROOT / "SPHarness" / "docs"
RULES = WORKFLOW / "rules.md"
PROJECT_RULES = PROJECT_ROOT / "docs" / "project" / "rules.md"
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
AS_CODE = "the root `AGENTS.md` and `CLAUDE.md`, and `SPHarness/docs/method.md`"


def test_the_method_rules_have_their_headings_and_open_on_the_project_part() -> None:
    """AC-1: the headings of the contract, in order; the opening names the project's file."""
    text = RULES.read_text(encoding="utf-8")
    assert _headings(RULES) == METHOD_HEADINGS
    opening = text.split("\n## ", 1)[0]
    assert "[docs/project/rules.md](../../docs/project/rules.md)" in opening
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
        pointer = " ".join(body.strip().split("\n\n", 1)[0].split())
        assert f'[SPHarness/docs/rules.md](../../SPHarness/docs/rules.md) "{heading}"' in pointer, heading
        assert heading in method, heading


def test_the_entry_files_lead_to_the_method_page() -> None:
    """QS-620 AC-12: ``CLAUDE.md``, which Claude Code reads, is one line that imports ``AGENTS.md``, which the other
    tools read and which imports the method page, on its own line, outside any code block. The path is the same from
    both files: they are at the root."""
    assert (PROJECT_ROOT / "CLAUDE.md").read_text(encoding="utf-8") == "@AGENTS.md\n"
    assert _imports((PROJECT_ROOT / "AGENTS.md").read_text(encoding="utf-8")) == ["SPHarness/docs/method.md"]
    assert (WORKFLOW / "method.md").read_text(encoding="utf-8").startswith("# The development method\n")


def test_the_method_page_is_code_for_the_reviewers() -> None:
    """AC-11: every definition of agent text excepts ``method.md``; it is code next to the entry files."""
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

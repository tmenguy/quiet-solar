"""The project's rule files: its part of the rules points to the method's, and the entry files lead to the method."""

from __future__ import annotations

import pytest

from SPHarness.tests._paths import HARNESS_DOCS, PROJECT_ROOT
from SPHarness.tests.agents.test_rule_files import _headings, _imports, _sections

pytestmark = pytest.mark.project_check

PROJECT_RULES = PROJECT_ROOT / "docs" / "project" / "rules.md"


def test_each_project_section_points_to_the_method_section() -> None:
    """AC-3: a subset of the method's headings plus ``Product rules``; each points to its own."""
    project = _sections(PROJECT_RULES)
    headings = [heading for heading, _ in project]
    method = set(_headings(HARNESS_DOCS / "rules.md"))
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

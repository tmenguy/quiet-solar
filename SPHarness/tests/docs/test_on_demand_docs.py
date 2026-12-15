"""The on-demand docs a prompt points to name scripts and flags that exist.

A rare procedure lives in a side file instead of a system prompt. It keeps
the cross-checks the prompts have (``SPHarness/tests/agents/test_prompts_match_code.py``):
a path or a CLI flag named there exists (``test_on_demand_docs_project.py``,
which reads this installation's docs, QS-547 D6), and a prompt still points
to the file.
"""

from __future__ import annotations

import pytest

from SPHarness.tests.agents._rendered import agents_dir

SIDE_FILES = ("SPHarness/docs/split.md", "SPHarness/docs/planner-issues.md")


@pytest.mark.parametrize("doc", SIDE_FILES)
def test_a_rendered_prompt_points_to_the_side_file(doc: str) -> None:
    assert any(doc in path.read_text(encoding="utf-8") for path in agents_dir().glob("*.md"))

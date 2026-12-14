"""The bound render inlines no lane file of this installation.

Split by body from ``test_render_agents.py``'s
``test_bound_render_prints_the_task_values`` (QS-547 D21): the render's
own asserts stay there; this test reads ``docs/workflow/lanes/bug-product.md``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.qs._paths import PROJECT_ROOT
from tests.qs.test_render_agents import _render_real, r

pytestmark = pytest.mark.project_check


@pytest.mark.parametrize("labels", [["kind:feature", "target:product"], ["kind:bug", "target:product"]])
def test_the_bound_render_inlines_no_lane_file(tmp_path: Path, labels: list[str]) -> None:
    out = _render_real(tmp_path, bound=True, labels=labels)
    lane_doc = (PROJECT_ROOT / "docs" / "workflow" / "lanes" / "bug-product.md").read_text()
    lane_marker = lane_doc.splitlines()[0]
    for stem in r.ORCHESTRATORS | r.SUBAGENTS:
        text = (out / ".claude" / "agents" / f"{stem}.md").read_text()
        assert lane_marker not in text, stem

"""The two planners render for every lane, and route by the declared target.

``qs-create-plan`` and ``qs-diagnose-task`` share one body and branch on the
task's ``kind``, ``target`` and lane at render time. Every branch must
render, and the phase the plan hands off to is the one the target declares.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.qs.agents._rendered import REPO_ROOT

import render_agents  # type: ignore[import-not-found]  # isort: skip

TEMPLATES = REPO_ROOT / "scripts" / "qs" / "agent_templates"
PLANNERS = ("qs-create-plan", "qs-diagnose-task")
LABEL_SETS = [
    ["kind:feature", "target:product"],
    ["kind:feature", "target:factory"],
    ["kind:bug", "target:product"],
    ["kind:bug", "target:factory"],
    [],
]
_NEXT_CMD_RE = re.compile(r'--next-cmd\s+"?([^"\s]+)')


def _render(tmp_path: Path, labels: list[str]) -> dict[str, str]:
    context = render_agents.build_render_context(
        tmp_path, bound=True, issue=42, title="A title", labels=labels, fetch=False
    )
    render_agents.render_all(tmp_path, context=context, out_root=tmp_path, templates_dir=TEMPLATES)
    return {stem: (tmp_path / ".claude" / "agents" / f"{stem}.md").read_text(encoding="utf-8") for stem in PLANNERS}


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_planners_render_for_every_lane(tmp_path: Path, labels: list[str]) -> None:
    for text in _render(tmp_path, labels).values():
        assert "[[" not in text
        assert "[%" not in text


@pytest.mark.parametrize(
    ("labels", "phase"),
    [
        (["kind:feature", "target:product"], "implement-task"),
        (["kind:feature", "target:factory"], "implement-setup-task"),
        (["kind:bug", "target:factory"], "implement-setup-task"),
        # No declared target: the agent resolves the phase at run time.
        ([], "{{NEXT_PHASE}}"),
    ],
)
def test_the_plan_hands_off_to_the_phase_of_the_declared_target(
    tmp_path: Path, labels: list[str], phase: str
) -> None:
    plan = _render(tmp_path, labels)["qs-create-plan"]
    assert _NEXT_CMD_RE.findall(plan) == [phase]

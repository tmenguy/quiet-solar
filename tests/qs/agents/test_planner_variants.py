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
from tests.qs.agents.test_prompts_match_code import _section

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


def _collapsed(text: str) -> str:
    """The text on single spaces: the prompts wrap their lines."""
    return re.sub(r"\s+", " ", text)


def _durable(text: str) -> str:
    return _collapsed(_section(text, "**Durable decisions.**", "**Follow-ups.**"))


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_a_durable_decision_goes_to_the_owner_of_its_doc(tmp_path: Path, labels: list[str]) -> None:
    """QS-487 AC-4: the owner of a doc comes from ``targets.py``; no label is hard-coded."""
    for stem, text in _render(tmp_path, labels).items():
        section = _durable(text)
        assert "scripts/qs/targets.py" in section, stem
        # The first column may be `neutral` or `unknown`: the owner is mapped to a declarable target,
        # and classify() matches by prefix, so the path is repo-relative.
        assert "`product` or `factory`" in section, stem
        assert "repo-relative" in section, stem
        assert "target:factory" not in section, stem
        assert "target:product" not in section, stem


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_a_diagnosis_never_records_a_durable_decision_in_the_fix(tmp_path: Path, labels: list[str]) -> None:
    """QS-487 AC-5: a diagnosis offers a follow-up only; a plan may record the decision in its own story."""
    rendered = _render(tmp_path, labels)
    diagnosis = _durable(rendered["qs-diagnose-task"])
    assert "follow-up" in diagnosis
    assert "acceptance criterion" not in diagnosis
    plan = _durable(rendered["qs-create-plan"])
    assert "follow-up" in plan
    assert "acceptance criterion" in plan


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_a_doc_criterion_is_a_manual_check_in_a_product_story(tmp_path: Path, labels: list[str]) -> None:
    """QS-487 AC-6: a product (or unlabelled) plan verifies a doc criterion by a named manual check."""
    text = _render(tmp_path, labels)["qs-create-plan"]
    if "target:factory" in labels:
        assert "a doc is not code" not in _collapsed(text)
        assert "**Docs to maintain.**" not in text
        return
    assert "a doc is not code" in _collapsed(text)
    assert "manual check" in _collapsed(_section(text, "**Docs to maintain.**", "**Status line.**"))

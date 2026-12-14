"""The two planners render for every lane, and route by the declared target.

``qs-create-plan`` and ``qs-diagnose-task`` share one body and branch on the
task's ``kind``, ``target`` and lane at render time. Every branch must
render, and the phase the plan hands off to is the one the target declares.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.qs.agents._rendered import REPO_ROOT, collapsed, section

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
def test_the_plan_hands_off_to_the_phase_of_the_declared_target(tmp_path: Path, labels: list[str], phase: str) -> None:
    plan = _render(tmp_path, labels)["qs-create-plan"]
    assert _NEXT_CMD_RE.findall(plan) == [phase]


def _durable(text: str) -> str:
    return collapsed(section(text, "**Durable decisions.**", "**Follow-ups.**"))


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
def test_the_durable_route_names_both_rule_files(tmp_path: Path, labels: list[str]) -> None:
    """QS-546 AC-6: a rule of the method goes to ``rules.md``, a rule of this project to ``project-rules.md``."""
    for stem, text in _render(tmp_path, labels).items():
        durable = _durable(text)
        assert "`docs/workflow/rules.md` (a rule of the method)" in durable, stem
        assert "`docs/workflow/project-rules.md` (a rule of this project)" in durable, stem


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
        assert "a doc is not code" not in collapsed(text)
        assert "**Docs to maintain.**" not in text
        return
    assert "a doc is not code" in collapsed(text)
    assert "manual check" in collapsed(section(text, "**Docs to maintain.**", "**Status line.**"))


_KEEP = {"qs-create-plan": "Keep discussing", "qs-diagnose-task": "Keep diagnosing"}
_CONTRACT = {
    "qs-create-plan": "a `Contracts` entry",
    "qs-diagnose-task": "the `Root cause`, the `Fix plan` or an `Acceptance` entry",
}


def _in_order(text: str, fragments: list[str]) -> None:
    """Each fragment occurs, its first occurrence after the first occurrence of the one before."""
    position = -1
    for fragment in fragments:
        found = text.find(fragment, position + 1)
        assert found > position, (fragment, text)
        position = found


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_planners_ask_the_next_step_with_a_recommendation(tmp_path: Path, labels: list[str]) -> None:
    """QS-523 AC-1, AC-2, AC-4, QS-560 AC-1: the next step is one question whose recommendation follows five rules."""
    for stem, text in _render(tmp_path, labels).items():
        assert text.index("**Status line.**") < text.index("**Next-step question.**"), stem
        step = collapsed(section(text, "**Next-step question.**", "## REVIEW"))
        for label in ("Finalize", "Review", _KEEP[stem]):
            assert f"`{label}`" in step, (stem, label)
        other = next(keep for name, keep in _KEEP.items() if name != stem)
        assert f"`{other}`" not in step, stem
        _in_order(
            step,
            [
                "1. a `critical` finding is still `open`",
                "a `discuss` finding is still `open`",
                "2. the review record holds 3 rounds or more",
                "3. no round has run yet, or only round 1 has",
                "4. the last round accepted a `critical` or `redesign` finding",
                f"{_CONTRACT[stem]} changed since the last round, whatever the cause",
                "5. otherwise → `Finalize`",
            ],
        )
        assert "the story changed since its last review" not in step, stem
        assert "as the status line counts it" not in step, stem
        assert "(recommended)" in step, stem
        status = collapsed(section(text, "**Status line.**", "**Next-step question.**"))
        assert "next-step question" in status, stem
        assert "only its first line" in status, stem
        assert "offer a review" not in status, stem


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_triage_ends_with_the_next_step_question(tmp_path: Path, labels: list[str]) -> None:
    """QS-523 AC-3: round 1's `discuss` questions are asked before round 2; every review ends on the question."""
    for stem, text in _render(tmp_path, labels).items():
        triage = collapsed(section(text, "## TRIAGE", "## FINALIZE"))
        _in_order(
            triage,
            [
                "When round 1 accepted a `critical` finding",
                "ask round 1's `discuss` questions",
                "next-step question",
            ],
        )
        assert triage.index("next-step question") > triage.index("When round 1 accepted a `critical` finding"), stem


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_finalize_from_the_question_skips_the_advisory_repeat(tmp_path: Path, labels: list[str]) -> None:
    """QS-523 AC-7, QS-560 AC-2: the advisory review question follows the next-step rules, and is skipped after a
    `Finalize` picked from the next-step question."""
    for stem, text in _render(tmp_path, labels).items():
        advisory = collapsed(section(text, "### Advisory questions", "### Commit and hand off"))
        _in_order(
            advisory,
            [
                "picked `Finalize` from the next-step question",
                "on the current story version",
                "the next-step rules would recommend `Review`",
                f"{_CONTRACT[stem]} changed at the alignment check",
                "run a review before shipping?",
            ],
        )
        assert "The story changed since its last review" not in advisory, stem


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_every_alignment_question_can_follow_the_plan(tmp_path: Path, labels: list[str]) -> None:
    """QS-523 AC-8: every alignment question ends with `Don't care, follow the plan`; `Explain first` is gone."""
    for stem, text in _render(tmp_path, labels).items():
        question = collapsed(section(text, "**The question.**", "**Explaining.**"))
        for fragment in ("Don't care, follow the plan", "whatever it is", "2 to 3 options"):
            assert fragment in question, (stem, fragment)
        assert "Explain first" not in text, stem


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_a_failed_commit_or_push_stops_before_the_launch(tmp_path: Path, labels: list[str]) -> None:
    """QS-523 review F-003: without the launch question, a failed commit or push is a stop, before the banner."""
    for stem, text in _render(tmp_path, labels).items():
        handoff = collapsed(text[text.index("### Commit and hand off") :])
        _in_order(handoff, ["the commit or the push fails", "show the error and stop", "✅", "--launch"])
        assert handoff.index("show the error and stop") < handoff.index("✅"), stem


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_a_session_that_did_not_run_the_last_review_counts_the_story_as_changed(
    tmp_path: Path, labels: list[str]
) -> None:
    """QS-523 review F-013: a resumed session cannot tell a change from the status line.

    QS-560 AC-1: the next-step rules no longer read the status line; rule 3 reads round 1 from the review record,
    which a resumed session has too.
    """
    for text in _render(tmp_path, labels).values():
        status = collapsed(section(text, "**Status line.**", "**Next-step question.**"))
        _in_order(status, ["A story never reviewed counts as changed", "did not run the last review"])
        step = collapsed(section(text, "**Next-step question.**", "## REVIEW"))
        _in_order(step, ["3. no round has run yet, or only round 1 has", "the review record's `## Round 1`", "4. "])


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_the_review_record_is_committed_whenever_it_exists(tmp_path: Path, labels: list[str]) -> None:
    """QS-523 review F-017: the alignment check writes the record even without a review; it ships with the story."""
    for text in _render(tmp_path, labels).values():
        commit = collapsed(section(text, "### Commit and hand off", "When there is nothing to commit"))
        assert "when the record does not exist" in commit
        assert "when no review was run" not in commit


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_following_the_plan_still_routes_the_follow_ups(tmp_path: Path, labels: list[str]) -> None:
    """QS-523 review F-018: `Don't care, follow the plan` asks nothing more, but drops no durable route nor follow-up."""
    for text in _render(tmp_path, labels).values():
        question = collapsed(section(text, "**The question.**", "**Explaining.**"))
        _in_order(question, ["no follow-up question", "still marked and routed", "`Follow-ups` entries"])


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_triage_drops_what_does_not_matter(tmp_path: Path, labels: list[str]) -> None:
    """QS-560 AC-3: triage rejects hypothetical cases and implementation details, asks only the forks that matter,
    settles the others as a planner's call, and checks the correction at the cap."""
    for stem, text in _render(tmp_path, labels).items():
        triage = collapsed(section(text, "## TRIAGE", "## FINALIZE"))
        for fragment in (
            "`rejected — hypothetical`",
            "`rejected — implementation detail`",
            f"changes behaviour, scope or {_CONTRACT[stem]}",
            "`(planner's call)`",
            "`## Check after round <n>`",
        ):
            assert fragment in triage, (stem, fragment)
        assert "never yours: batch them all" not in triage, stem
        _in_order(triage, ["`rejected — implementation detail`", "From round 2 on, the story changes only"])


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_the_check_at_the_cap_is_announced_and_finalize_goes_on(tmp_path: Path, labels: list[str]) -> None:
    """QS-560 review F-002, F-003: the delta auditor's prompt announces the check, and a check run from FINALIZE
    goes on to the advisory questions instead of asking the next-step question again."""
    for stem, text in _render(tmp_path, labels).items():
        check = collapsed(section(text, "**The check at the cap.**", "## FINALIZE"))
        _in_order(check, ["its prompt announcing the check", "`## Check after round <n>`", "the unified diff"])
        _in_order(
            check,
            ["then ask the next-step question", "for a check run from FINALIZE, go on to the advisory questions"],
        )

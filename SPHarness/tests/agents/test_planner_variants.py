"""The two planners render for every lane, and route by the declared target.

``sph-create-plan`` and ``sph-diagnose-task`` share one body and branch on the
task's ``kind``, ``target`` and lane at render time. Every branch must
render, and the phase the plan hands off to is the one the target declares.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from SPHarness.tests._paths import AGENT_TEMPLATES
from SPHarness.tests._sample import write_sample_pages
from SPHarness.tests.agents._rendered import collapsed, section

import render_agents  # type: ignore[import-not-found]  # isort: skip

TEMPLATES = AGENT_TEMPLATES
PLANNERS = ("sph-create-plan", "sph-diagnose-task")
LABEL_SETS = [
    ["kind:feature", "target:product"],
    ["kind:feature", "target:factory"],
    ["kind:bug", "target:product"],
    ["kind:bug", "target:factory"],
    [],
]
_NEXT_CMD_RE = re.compile(r'--next-cmd\s+"?([^"\s]+)')


def _render(tmp_path: Path, labels: list[str]) -> dict[str, str]:
    write_sample_pages(tmp_path)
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
    plan = _render(tmp_path, labels)["sph-create-plan"]
    assert _NEXT_CMD_RE.findall(plan) == [phase]


def _durable(text: str) -> str:
    return collapsed(section(text, "**Durable decisions.**", "**Follow-ups.**"))


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_a_durable_decision_goes_to_the_owner_of_its_doc(tmp_path: Path, labels: list[str]) -> None:
    """QS-487 AC-4: the owner of a doc comes from ``targets.py``; no label is hard-coded."""
    for stem, text in _render(tmp_path, labels).items():
        section = _durable(text)
        assert "SPHarness/scripts/targets.py" in section, stem
        # The first column may be `neutral` or `unknown`: the owner is mapped to a declarable target,
        # and classify() matches by prefix, so the path is repo-relative.
        assert "`product` or `factory`" in section, stem
        assert "repo-relative" in section, stem
        assert "target:factory" not in section, stem
        assert "target:product" not in section, stem


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_the_durable_route_names_both_rule_files(tmp_path: Path, labels: list[str]) -> None:
    """QS-546 AC-6: a rule of the method goes to ``rules.md``, a rule of this project to ``docs/project/rules.md``."""
    for stem, text in _render(tmp_path, labels).items():
        durable = _durable(text)
        assert "`SPHarness/docs/rules.md` (a rule of the method)" in durable, stem
        assert "`docs/project/rules.md` (a rule of this project)" in durable, stem


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_a_diagnosis_never_records_a_durable_decision_in_the_fix(tmp_path: Path, labels: list[str]) -> None:
    """QS-487 AC-5: a diagnosis offers a follow-up only; a plan may record the decision in its own story."""
    rendered = _render(tmp_path, labels)
    diagnosis = _durable(rendered["sph-diagnose-task"])
    assert "follow-up" in diagnosis
    assert "acceptance criterion" not in diagnosis
    plan = _durable(rendered["sph-create-plan"])
    assert "follow-up" in plan
    assert "acceptance criterion" in plan


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_a_doc_criterion_is_a_manual_check_in_a_product_story(tmp_path: Path, labels: list[str]) -> None:
    """QS-487 AC-6: a product (or unlabelled) plan verifies a doc criterion by a named manual check."""
    text = _render(tmp_path, labels)["sph-create-plan"]
    if "target:factory" in labels:
        assert "a doc is not code" not in collapsed(text)
        assert "**Docs to maintain.**" not in text
        return
    assert "a doc is not code" in collapsed(text)
    assert "manual check" in collapsed(section(text, "**Docs to maintain.**", "**Status line.**"))


_KEEP = {"sph-create-plan": "keep discussing", "sph-diagnose-task": "keep diagnosing"}
_CONTRACT = {
    "sph-create-plan": "a `Contracts` entry",
    "sph-diagnose-task": "the `Root cause`, the `Fix plan` or an `Acceptance` entry",
}


def _in_order(text: str, fragments: list[str]) -> None:
    """Each fragment occurs, its first occurrence after the first occurrence of the one before."""
    position = -1
    for fragment in fragments:
        found = text.find(fragment, position + 1)
        assert found > position, (fragment, text)
        position = found


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_no_next_step_question_is_left(tmp_path: Path, labels: list[str]) -> None:
    """QS-614 AC-1: the question, its options and its "once per version" bookkeeping are gone."""
    for stem, text in _render(tmp_path, labels).items():
        flat = collapsed(text)
        assert "next-step question" not in flat.lower(), stem
        for gone in ("`Finalize`", "`Review`", f"`{_KEEP[stem].capitalize()}`", "once per version", "story vN", "`vN`"):
            assert gone not in flat, (stem, gone)


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_the_planner_goes_on_by_itself(tmp_path: Path, labels: list[str]) -> None:
    """QS-614 AC-1: a stable story is reviewed, a clean round opens the alignment check, both without asking."""
    for stem, text in _render(tmp_path, labels).items():
        opening = collapsed(text[: text.index("## Start")])
        assert "It goes on by itself where nothing is left to decide" in opening, stem
        assert f'("{_KEEP[stem]}", "review", "finalize", "show' in opening, stem
        assert text.index("**Status line.**") < text.index("**The automatic steps.**"), stem
        steps = collapsed(section(text, "**The automatic steps.**", "## REVIEW"))
        _in_order(
            steps,
            [
                "in the same turn, without asking",
                f"1. *In {_MODE[stem].removeprefix('## ')}, the story looks stable and no round has run*",
                "no question to the user is waiting for its answer",
                "what the story holds, with a link to it, and start REVIEW",
                "2. *A round is over*",
                "its `discuss` answers integrated",
                "its check (TRIAGE) run when it is due",
                "no `critical` (deferred ones included) or `discuss` finding is `open` in the review record",
                "give the round's summary and start FINALIZE, at the alignment check",
                "goes back to FINALIZE where it stopped",
                "asks only about what the round changed",
            ],
        )


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_what_stops_the_automatic_steps(tmp_path: Path, labels: list[str]) -> None:
    """QS-614 AC-1, D3, D4: an open `critical` or `discuss` finding, a discussion in progress; a change the user sends
    while a review runs is taken in before the alignment check."""
    for stem, text in _render(tmp_path, labels).items():
        steps = collapsed(section(text, "**The automatic steps.**", "## REVIEW"))
        _in_order(
            steps,
            [
                "an open `critical` or `discuss` finding",
                "step 2 does not start: ask about that point, or say what is missing",
                "a discussion in progress",
                "asked a question, objected or put forward an idea that is not settled, asked to wait",
                "the issue says that the subject must be discussed",
                "Neither step starts before the user says so, in any words",
                "An answer to your question, or an instruction you carried out, is not a discussion",
                "a disagreement inside the alignment check is settled there",
                "**A change the user sends while a review runs**",
                "once the round is triaged, before step 2",
                "It counts as a change made after the triage",
                f"the check is due when it touches {_CONTRACT[stem]}",
            ],
        )


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_the_status_line_keeps_its_state(tmp_path: Path, labels: list[str]) -> None:
    """QS-614 D12: the version label goes, the rest of the block stays."""
    for stem, text in _render(tmp_path, labels).items():
        status = collapsed(section(text, "**Status line.**", "**The automatic steps.**"))
        assert (
            "] story · changed since last review: yes · last review: round 1 · open criticals: 1 "
            f'next: {_KEEP[stem]} · "review" · "show '
        ) in status, stem


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_triage_ends_on_the_second_step(tmp_path: Path, labels: list[str]) -> None:
    """QS-523 AC-3, QS-572 AC-5, QS-614 AC-2: a round's `discuss` questions, then the check, then step 2; no
    automatic round 2."""
    for stem, text in _render(tmp_path, labels).items():
        triage = collapsed(section(text, "## TRIAGE", "## FINALIZE"))
        _in_order(
            triage,
            [
                "After the round, ask its `discuss` questions",
                "run the check when it is due",
                "go on to step 2 of the automatic steps",
                "No round follows by itself",
            ],
        )
        assert "run round 2 right after" not in triage, stem


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_the_advisory_questions_stand_alone(tmp_path: Path, labels: list[str]) -> None:
    """QS-523 AC-7, QS-572 AC-5, QS-614 AC-2: the advisory review question is asked only when no round has run, with
    no skip left; a contract changed at the alignment check runs the check."""
    for stem, text in _render(tmp_path, labels).items():
        advisory = collapsed(section(text, "### Advisory questions", "### Commit and hand off"))
        _in_order(
            advisory,
            [
                f"{_CONTRACT[stem]} changed at the alignment check after a round, run the check",
                "When no round has run",
                "run a review before shipping?",
                "`critical` findings are still `open`",
            ],
        )
        assert "skip the next two questions" not in advisory, stem
        assert "story version" not in advisory, stem
        assert "The story changed since its last review" not in advisory, stem


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_every_alignment_question_can_follow_the_plan(tmp_path: Path, labels: list[str]) -> None:
    """QS-523 AC-8: every alignment question ends with `Don't care, follow the plan`; `Explain first` is gone."""
    for stem, text in _render(tmp_path, labels).items():
        question = collapsed(section(text, "**The question.**", "**An answer that differs from the story**"))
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
    """QS-523 review F-013: a resumed session cannot tell a change from the status line."""
    for text in _render(tmp_path, labels).values():
        status = collapsed(section(text, "**Status line.**", "**The automatic steps.**"))
        _in_order(status, ["A story never reviewed counts as changed", "did not run the last review"])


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
        question = collapsed(section(text, "**The question.**", "**An answer that differs from the story**"))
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
            f"changes neither behaviour, scope nor {_CONTRACT[stem]}",
            "`(planner's call)`",
            "`## Check after round <n>`",
        ):
            assert fragment in triage, (stem, fragment)
        assert "never yours: batch them all" not in triage, stem
        _in_order(triage, ["`rejected — implementation detail`", "From round 2 on, the story changes only"])


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_the_planner_judges_a_reviewers_discuss(tmp_path: Path, labels: list[str]) -> None:
    """QS-592 AC-1, AC-2, AC-3: a `discuss` finding is a reviewer's proposal the planner judges; three cases never
    reach the user (already answered, an option shown broken, no behaviour/scope/contract change); only what is left
    is asked; the old filter and the cheap-revert clause are gone; the in-place list covers case 1's row. Review
    F-003: evidence against the user's own choice goes to the user. F-002: a contract changed by case 1 or 2 is
    checked."""
    for stem, text in _render(tmp_path, labels).items():
        triage = collapsed(section(text, "## TRIAGE", "## FINALIZE"))
        _in_order(
            triage,
            [
                "a `discuss` finding is a reviewer's proposal, not a verdict: you judge it.",
                "It is **not** a question for the user when",
                "1. the user already answered it, in the issue or in an answer of this task",
                "write the row as their choice, citing the answer, state `resolved`;",
                "2. the reviewer's evidence shows one option breaks something (a test, a run, a contract)",
                "that is a false sentence of the story, not a choice — correct it, state `resolved`;",
                f"3. it changes neither behaviour, scope nor {_CONTRACT[stem]}",
                "one of your own calls (**Your own calls.**, above)",
                "`(planner's call)` row, state `resolved`",
                "Only what is left goes to the user",
                "each is `open` until they answer",
            ],
        )
        assert "goes to the user only when the choice changes behaviour" not in triage, stem
        assert "could change it back cheaply" not in triage, stem
        in_place = collapsed(section(text, "**From round 2 on", "**The review record**"))
        assert "the row of a `discuss` finding you settled — a `(planner's call)`, or the user's choice of case 1" in (
            in_place
        ), stem
        _in_order(
            triage,
            [
                f"3. it changes neither behaviour, scope nor {_CONTRACT[stem]}",
                "Evidence that the user's own choice breaks something is neither case 1 nor case 2: it goes to the user.",
                "Only what is left goes to the user",
            ],
        )
        check = collapsed(section(text, "**The check.**", "## FINALIZE"))
        assert (
            "or while triaging it, by a `discuss` finding you settled under case 1 or 2: any other edit you made while "
            "triaging its findings does not count"
        ) in check, stem


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_the_check_is_announced_and_finalize_goes_on(tmp_path: Path, labels: list[str]) -> None:
    """QS-560 review F-002, F-003: the delta auditor's prompt announces the check, and a check run from FINALIZE
    goes on to the advisory questions instead of going back to step 2. QS-572 D5: the check follows any round, not
    only the third. QS-614 AC-2: it runs at the same moments, said without the next-step question."""
    for stem, text in _render(tmp_path, labels).items():
        check = collapsed(section(text, "**The check.**", "## FINALIZE"))
        _in_order(check, ["It is due, once a round has run", "when the last round accepted a `critical` or `redesign`"])
        assert "the cap" not in check, stem
        _in_order(check, ["its prompt announcing the check", "`## Check after round <n>`", "the unified diff"])
        _in_order(
            check,
            [
                "right after the round's correction",
                'before the alignment check starts, whether by step 2 or by "finalize"',
                "in FINALIZE, before the advisory questions",
                "then go on to step 2 — or, for a check run from FINALIZE, to the advisory questions",
            ],
        )


def _roster(text: str) -> str:
    return section(text, "A review is always the whole roster", "Each returns ranked findings")


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_the_round_1_roster_follows_the_lane(tmp_path: Path, labels: list[str]) -> None:
    """QS-572 AC-5: factory plans get two reviewers, product (and unknown) plans the dev proxy too; diagnoses
    their two; the slice auditor only for a split, never for a bug; no critic, no premise checker."""
    rendered = _render(tmp_path, labels)
    plan, diagnosis = _roster(rendered["sph-create-plan"]), _roster(rendered["sph-diagnose-task"])
    reviewers = set(re.findall(r"^- `(sph-[a-z-]+)`", plan, re.MULTILINE))
    expected = {"sph-plan-concrete-planner", "sph-plan-scope-guardian", "sph-plan-delta-auditor"}
    if "target:factory" not in labels:
        expected.add("sph-plan-dev-proxy")
    if "kind:bug" not in labels:
        expected.add("sph-plan-slice-auditor")
        assert "only when the story has a `Split` section" in collapsed(plan)
    assert reviewers == expected
    assert set(re.findall(r"^- `(sph-[a-z-]+)`", diagnosis, re.MULTILINE)) == {
        "sph-diag-root-cause-skeptic",
        "sph-diag-fix-minimalist",
        "sph-plan-delta-auditor",
    }
    for text in rendered.values():
        assert "sph-plan-" + "critic" not in text and "sph-plan-" + "premise" not in text
        assert "in a round the user asked for after round 1" in collapsed(_roster(text))


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_the_check_needs_a_round(tmp_path: Path, labels: list[str]) -> None:
    """QS-572 review F-004: with no review round, there is nothing to check — FINALIZE asks for a review instead."""
    for stem, text in _render(tmp_path, labels).items():
        check = collapsed(section(text, "**The check.**", "## FINALIZE"))
        assert "once a round has run" in check, stem
        advisory = collapsed(section(text, "### Advisory questions", "### Commit and hand off"))
        _in_order(advisory, ["changed at the alignment check after a round, run the check"])


_MODE = {"sph-create-plan": "## DISCUSS", "sph-diagnose-task": "## DIAGNOSE"}


@pytest.mark.parametrize("labels", LABEL_SETS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_the_planner_settles_its_own_calls_at_every_moment(tmp_path: Path, labels: list[str]) -> None:
    """QS-586 AC-1, AC-2, AC-3: a choice that changes neither behaviour, scope nor a contract is the planner's own
    call at every moment, never asked; TRIAGE points to that rule; the alignment check lists the calls, asks none
    of them but a durable one."""
    for stem, text in _render(tmp_path, labels).items():
        _in_order(text, ["**Asking the user.**", "**Your own calls.**", _MODE[stem]])
        own = collapsed(section(text, "**Your own calls.**", _MODE[stem]))
        for fragment in (
            f"changes neither behaviour, scope nor {_CONTRACT[stem]}",
            "at intake, while drafting, after a review and at FINALIZE",
            "without asking",
            "`(planner's call)`",
            "the alternative you rejected",
            "A durable decision is still asked at the alignment check",
        ):
            assert fragment in own, (stem, fragment)
        triage = collapsed(section(text, "## TRIAGE", "## FINALIZE"))
        for fragment in (
            f"changes neither behaviour, scope nor {_CONTRACT[stem]}",
            "`(planner's call)`",
            "**Your own calls.**",
        ):
            assert fragment in triage, (stem, fragment)
        ask = collapsed(section(text, "**What to ask.**", "**The question.**"))
        for fragment in (
            "The text of the first question lists each `(planner's call)` row",
            "with no question of its own",
            "No question asks a planner's call, except a durable one",
            "A reopened call has its row rewritten in place, marked as the user's choice",
        ):
            assert fragment in ask, (stem, fragment)

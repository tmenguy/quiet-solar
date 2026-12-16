"""The principles of the project are read and protected by the agents (QS-619).

A breach of a principle is the user's decision. One rule, ``principle_rule()``
of ``_macros.md.j2``, reaches every agent that reports, judges or settles one;
one reviewer answers for the principles in each review.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from SPHarness.tests._paths import AGENT_TEMPLATES
from SPHarness.tests._sample import write_sample_pages
from SPHarness.tests.agents._rendered import collapsed, section

import render_agents  # type: ignore[import-not-found]  # isort: skip
import review_ledger  # type: ignore[import-not-found]  # isort: skip
import targets  # type: ignore[import-not-found]  # isort: skip

PAGE = "docs/product/principles.md"
ACCEPTED = "`Principle accepted: <"
PLANNERS = ("sph-create-plan", "sph-diagnose-task")
IMPLEMENTERS = ("sph-implement-task", "sph-implement-setup-task")
FIT, HUNTER = "sph-review-fit-auditor", "sph-review-correctness-hunter"
VERIFIER = "sph-review-finding-verifier"
CODE_REVIEWERS = (FIT, HUNTER)
LANES = [
    pytest.param(labels, id="+".join(labels) if labels else "unbound")
    for labels in (
        *([f"kind:{kind}", f"target:{target}"] for kind in targets.KINDS for target in targets.TARGETS),
        None,
    )
]
# What a plan or diagnosis reviewer is told when it answers for the principles.
PLAN_PART = "In this review you alone answer for them"

PRINCIPLE_RULE = collapsed(
    """**A breach of a principle.** The principles are the numbered list of
    `docs/product/principles.md`, what every task respects; the text under
    another heading of that page is not one. Going against a principle is
    the user's decision, never an agent's: that the story plans it, in its
    `Decisions` or its `Contracts`, does not settle it. Only a row of
    `Decisions` that holds `Principle accepted: <the principle's title>`
    covers a breach, which is then not a finding; only the user's answer to
    a question that names the principle gives that line. The title of a
    breach starts with `Principle:`, and its text quotes both the sentence
    of the principle and the line that breaks it: no "spirit of the page",
    and no finding without the two quotes. A change to the page itself is
    judged by the page as it was before: removing, weakening or reordering a
    principle is a breach, which a row with its old title covers; adding one
    is not."""
)


def _render(tmp_path: Path, labels: list[str] | None) -> dict[str, str]:
    """Every agent, rendered for the sample; ``labels=None`` is a render with no task bound."""
    write_sample_pages(tmp_path)
    context = render_agents.build_render_context(
        tmp_path,
        bound=labels is not None,
        issue=42 if labels is not None else None,
        title="T",
        labels=labels,
        fetch=False,
    )
    render_agents.render_all(tmp_path, context=context, out_root=tmp_path, templates_dir=AGENT_TEMPLATES)
    agents = tmp_path / ".claude" / "agents"
    return {path.stem: path.read_text(encoding="utf-8") for path in sorted(agents.glob("*.md"))}


def _plan_side(labels: list[str] | None) -> set[str]:
    """The plan and diagnosis reviewers that answer for the principles with these labels."""
    factory = labels is not None and "target:factory" in labels
    return {"sph-diag-fix-minimalist", "sph-plan-dev-proxy", *(["sph-plan-concrete-planner"] if factory else [])}


@pytest.mark.parametrize("labels", LANES)
def test_every_agent_that_reads_the_principles_holds_the_rule(tmp_path: Path, labels: list[str] | None) -> None:
    """The same words for all of them; the implementers hold a short form."""
    agents = _render(tmp_path, labels)
    carriers = {stem for stem, text in agents.items() if PRINCIPLE_RULE in collapsed(text)}
    assert carriers == {*PLANNERS, *CODE_REVIEWERS, VERIFIER, *_plan_side(labels)}
    assert all(collapsed(agents[stem]).count(PRINCIPLE_RULE) == 1 for stem in carriers)


@pytest.mark.parametrize("labels", LANES)
def test_one_plan_reviewer_answers_for_the_principles(tmp_path: Path, labels: list[str] | None) -> None:
    """AC-4: exactly one of the reviewers that the lane's planner spawns, and it reports a ``discuss``."""
    agents = _render(tmp_path, labels)
    bug_product = labels == ["kind:bug", "target:product"]
    planner = agents["sph-diagnose-task" if bug_product else "sph-create-plan"]
    review = section(planner, "## REVIEW", "## TRIAGE")
    roster = [stem for stem in agents if f"- `{stem}`" in review]
    assert len(roster) > 1
    answering = [stem for stem in roster if PLAN_PART in collapsed(agents[stem])]
    if bug_product:
        assert answering == ["sph-diag-fix-minimalist"]
    elif labels is not None and "target:factory" in labels:
        assert answering == ["sph-plan-concrete-planner"]
    else:
        assert answering == ["sph-plan-dev-proxy"]
    assert "Report a breach under `discuss`, never in another category" in collapsed(agents[answering[0]])


@pytest.mark.parametrize("bug_product", [False, True])
@pytest.mark.parametrize(("mode", "n"), [("full", 1), ("full", 2), ("delta", 3), ("delta", 4), ("check", 2)])
def test_one_code_reviewer_answers_for_the_principles(tmp_path: Path, bug_product: bool, mode: str, n: int) -> None:
    """AC-4: the fit auditor in round 1, the correctness hunter from round 2 on, nobody in a ``check`` round."""
    agents = {stem: collapsed(text) for stem, text in _render(tmp_path, None).items()}
    assert "In round 1 you alone answer for them" in agents[FIT]
    assert "In round 1 another reviewer answers for them: report no breach" in agents[HUNTER]
    assert "From round 2 on you alone do" in agents[HUNTER]
    roster = review_ledger._roster(bug_product, mode, n)
    reading = [stem for stem in roster if PAGE in agents[stem]]
    answering = [stem for stem in reading if stem != HUNTER or n > 1]
    assert answering == ([] if mode == "check" else [FIT if n == 1 else HUNTER])


@pytest.mark.parametrize("labels", LANES)
def test_the_planner_never_settles_a_breach(tmp_path: Path, labels: list[str] | None) -> None:
    """AC-5: no planner's call, no rejection and no case of a ``discuss`` finding applies to it."""
    agents = _render(tmp_path, labels)
    for stem in PLANNERS:
        calls = collapsed(section(agents[stem], "**Your own calls.**", "**Intake questions.**"))
        for fragment in (
            "a choice that goes against a principle is never one of your own calls, at any moment",
            "at intake, while drafting or at the alignment check",
            "in a question that names the principle",
            "On their yes, write the `Principle accepted:` line in the choice's `Decisions` row",
        ):
            assert fragment in calls, (stem, fragment)
        triage = collapsed(section(agents[stem], "## TRIAGE", "**From round 2 on"))
        exception = triage[triage.index("None of this settles a `Principle:` finding") :]
        assert triage.index("`rejected — implementation detail`") < triage.index(exception)
        for fragment in (
            "it is neither hypothetical nor a detail of the implementation",
            "none of the three cases applies to it",
            "Ask the user",
            "unless a `Principle accepted:` row covers it",
        ):
            assert fragment in exception, (stem, fragment)


@pytest.mark.parametrize("labels", LANES)
def test_a_durable_decision_on_the_product_has_two_places(tmp_path: Path, labels: list[str] | None) -> None:
    """The page of the principles for what every task must respect, the page of its subject for the rest."""
    agents = _render(tmp_path, labels)
    for stem in PLANNERS:
        durable = collapsed(section(agents[stem], "**Durable decisions.**", "**Follow-ups.**"))
        assert f"`{PAGE}` (a decision on how the product works that every task must respect)" in durable, stem
        assert "the page under `docs/product/` that states it (any other decision on how the product works)" in durable


@pytest.mark.parametrize("labels", LANES)
def test_the_implementers_stop_and_ask(tmp_path: Path, labels: list[str] | None) -> None:
    """AC-11: before they start, a breach that no row covers is the user's; their yes is one line of the story."""
    agents = _render(tmp_path, labels)
    for stem in IMPLEMENTERS:
        opening = collapsed(section(agents[stem], "## Where the task stands", "## Phase protocol"))
        for fragment in (
            "the story, the code you are about to write or a review fix goes against one",
            f"no row of the story's `Decisions` holds the line {ACCEPTED}its title>`",
            "stop and ask, naming the principle",
            "On a yes, write that line in a row, in the commit of the code concerned",
        ):
            assert fragment in opening, (stem, fragment)


@pytest.mark.parametrize("labels", LANES)
def test_the_question_of_a_breach_has_two_options(tmp_path: Path, labels: list[str] | None) -> None:
    """AC-11: "fix" or "keep it", in every lane, with no follow-up; a breach is merged with the same breach only."""
    agents = _render(tmp_path, labels)
    for stem in IMPLEMENTERS:
        triage = section(agents[stem], "#### Action `triage`", "#### Action `fix-then-review`")
        option = collapsed(section(triage, "- `Principle:`", "- `Pre-existing:`"))
        for fragment in (
            '"fix" and "keep it: the principle is knowingly broken here"',
            'in every lane, never "follow-up"',
            '(`recommended` says "skip")',
            "The ledger records it, not the story",
        ):
            assert fragment in option, (stem, fragment)
        assert '"skip" and "keep it" the second' in collapsed(triage), stem
        assert "the last two kinds are asked as" in collapsed(triage), stem
        consolidate = collapsed(section(agents[stem], "3. **Consolidate.**", "4. **Verify.**"))
        assert "Merge a `Principle:` finding only with another one about the same breach" in consolidate, stem


def test_the_code_reviewers_report_a_breach_in_one_form(tmp_path: Path) -> None:
    """AC-11: always ``must-fix`` and ``[discuss]``, on its ``Rule:`` line; the page is read as it was before the PR."""
    agents = _render(tmp_path, None)
    for stem in CODE_REVIEWERS:
        text = collapsed(agents[stem])
        for fragment in (
            "unless it breaks a principle",
            "When the PR changes the page, read it as it was with the `git show` command that the brief gives",
            "A breach is always reported under `#### must-fix`, tagged `[discuss]`, with its `Rule:` line and no "
            "`Reproduces when:` line",
            f'Rule: {PAGE} — "<the sentence of the principle>"',
            "or the page of the principles as it was",
        ):
            assert fragment in text, (stem, fragment)
    fit = collapsed(section(agents[FIT], "**The principles.**", "**A breach of a principle.**"))
    assert (
        "the changed text too: the files of `docs/`, `SPHarness/docs/` and `SPHarness/scripts/agent_templates/`, "
        "never `docs/stories/`"
    ) in fit
    hunter = collapsed(section(agents[HUNTER], "**The principles.**", "**A breach of a principle.**"))
    assert "in a full round the changed agent text too" in hunter


def test_the_verifier_judges_a_breach_for_the_user(tmp_path: Path) -> None:
    """The verifier's answer is the one ``add`` accepts: a verdict, the grade and the question."""
    text = _render(tmp_path, None)[VERIFIER]
    verdicts = collapsed(section(text, "2. **Verdicts.**", "3. **Grade.**"))
    breach = verdicts[verdicts.index("a breach of a principle") :]
    for fragment in (
        "always gets a verdict, whatever its severity and whoever reports it",
        "or a `Principle accepted:` row covers it — never because the story plans it",
    ):
        assert fragment in breach, fragment
    grade = collapsed(section(text, "3. **Grade.**", "4. **Decisions for the user.**"))
    (row,) = [line for line in text.splitlines() if line.strip().startswith("| `must-fix` |")]
    assert "a principle is broken" in row
    for fragment in (
        "except for a breach of a principle, whoever reports it",
        "a breach of a principle is always a question",
        "`CONFIRMED`, it is `must-fix` with `needs_user: true`",
        "`PLAUSIBLE`, it is `should-fix` with `needs_user: true` and `grave_if_true: true`",
        "It is never `settled`",
        "keeping the breach, which the ledger then records — no row is added to the story",
    ):
        assert fragment in grade, fragment
    relations = collapsed(section(text, "5. **Relations**", "6. **Dropped findings.**"))
    assert "a breach of a principle relates only to a ledger finding about the same breach" in relations

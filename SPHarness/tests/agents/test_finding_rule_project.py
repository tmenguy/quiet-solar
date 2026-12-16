"""This installation's review doc states the finding rule once, and the replaced rules are gone (QS-560).

Split from ``test_finding_rule.py``: these tests read ``SPHarness/docs/``.
"""

from __future__ import annotations

import pytest

from SPHarness.tests._paths import PROJECT_ROOT
from SPHarness.tests.agents._rendered import collapsed

pytestmark = pytest.mark.project_check

WORKFLOW = PROJECT_ROOT / "SPHarness" / "docs"


def test_the_review_doc_states_the_rules_once() -> None:
    """AC-8: the review doc states the finding rule once; the replaced sentences are gone."""
    review = collapsed((WORKFLOW / "adversarial-review.md").read_text(encoding="utf-8"))
    assert review.count("A finding states its consequence: what behaviour breaks, and for whom.") == 1
    assert "a `nice-to-have` that carries a question is still asked" not in review
    assert "a story changed since its last review" not in review
    protocols = collapsed((WORKFLOW / "phase-protocols.md").read_text(encoding="utf-8"))
    assert "if the plan changed since the last review" not in protocols


def test_the_review_doc_extends_the_planners_call_beyond_reviews() -> None:
    """QS-586 AC-4: the planner's call holds at intake, while drafting and at FINALIZE; the alignment check lists
    the calls without asking them."""
    review = collapsed((WORKFLOW / "adversarial-review.md").read_text(encoding="utf-8"))
    assert "The rule holds outside reviews too: at intake, while drafting and at FINALIZE" in review
    assert "the alignment check lists the story's planner's calls without asking them" in review


def test_the_review_doc_lets_the_planner_judge_a_discuss() -> None:
    """QS-592 AC-4: a reviewer's `discuss` is the planner's to judge, with its three cases; it is no longer called a
    decision for the user. Review F-003: evidence against the user's own choice goes to the user; F-002: a contract
    changed by a `discuss` the planner settled is checked."""
    review = collapsed((WORKFLOW / "adversarial-review.md").read_text(encoding="utf-8"))
    assert "`discuss` is a decision for the user" not in review
    assert "`discuss` is a proposed decision, not a defect, which the planner judges" in review
    for fragment in (
        "A reviewer's `discuss` is the planner's to judge",
        "when the user already answered it",
        "when the reviewer's evidence shows that one option breaks something",
        "when it changes neither behaviour, scope nor a contract",
        "Evidence that the user's own choice breaks something is neither the first nor the second case: it goes to "
        "the user, with what is left, in one batch",
        "or while triaging, by a `discuss` the planner settled because the user had already answered it or an option "
        "was shown broken (not the planner's other corrections while triaging)",
        "the row of a `discuss` finding the planner settled — a `(planner's call)`, or the user's choice",
    ):
        assert fragment in review, fragment
    assert "goes to the user only when the choice changes behaviour" not in review


def test_the_review_doc_asks_the_user_only_real_decisions() -> None:
    """QS-600 AC-3: the verifier judges a reviewer's `[discuss]`; what it settles is listed and can be changed until
    the merge. No doc says any more that the tag, or a changed contract, is always a question."""
    review = collapsed((WORKFLOW / "adversarial-review.md").read_text(encoding="utf-8"))
    for fragment in (
        "a proposal that the finding verifier judges",
        "`needs_user` marks a choice that is still open and is the user's",
        "A pre-existing bug, an `Altitude:` finding and an added suppression are always a question",
        "A finding tagged `[discuss]` is a question when",
        "A finding without the tag is a defect to fix",
        "`settled` marks a fix that settles a choice",
        "lists in `settled` what they settled without asking",
        "The user may change one of them until the merge, as often as they want",
        "a finding the user changed after the stop is not one",
        "back to `open` when the user changes a choice settled without asking",
    ):
        assert fragment in review, fragment
    for gone in (
        "`needs_user` marks a decision rather than a fix",
        "when it is a decision for the user rather than a fix",
        "the reviewer tagged it `[discuss]`",
    ):
        assert gone not in review, gone
    protocols = collapsed((WORKFLOW / "phase-protocols.md").read_text(encoding="utf-8"))
    assert (
        "A fix that would change a `Contracts` entry or an acceptance criterion is the user's decision" not in protocols
    )
    assert "The user is asked only a choice that is still open and theirs" in protocols


def test_no_doc_names_the_questions_that_are_gone() -> None:
    """QS-614 AC-9: the next-step question and "Close this session?" are gone from every page."""
    for page in sorted(WORKFLOW.rglob("*.md")):
        text = collapsed(page.read_text(encoding="utf-8")).lower()
        for gone in (
            "next-step question",
            "close this session",
            "keep it open",
            "once per stable version",
            "runs on demand inside the planner",
        ):
            assert gone not in text, (page.name, gone)


def test_the_docs_state_the_automatic_steps() -> None:
    """QS-614 AC-9: the two steps and what stops them, when the session closes itself, what the user's go is."""
    expected = {
        "adversarial-review.md": (
            "The **plan review** starts by itself, inside the planner's mode loop, once the story is stable",
            "a stable story that no round has read is reviewed",
            "a clean round opens the alignment check",
            "An open `critical` or `discuss` finding stops the second step",
            "a discussion in progress stops both, until the user says to go on",
            "The planner asks the user at three moments",
        ),
        "harness.md": (
            "the session closes itself",
            "stays open, with no question, when the report holds a warning",
            "the command that starts its phase again",
            "It also stays open when the user wrote to it while the finish ran",
            "for the implem session, the alignment check — is the go",
        ),
        "phase-protocols.md": (
            "**REVIEW** (by itself, once the story is stable",
            "**FINALIZE** (by itself, after a clean round",
            "the alignment check is the go for the implement session",
            "the session that holds the user runs it, without asking",
        ),
    }
    for page, fragments in expected.items():
        text = collapsed((WORKFLOW / page).read_text(encoding="utf-8"))
        for fragment in fragments:
            assert fragment in text, (page, fragment)

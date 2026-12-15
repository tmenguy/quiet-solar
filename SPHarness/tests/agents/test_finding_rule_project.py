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

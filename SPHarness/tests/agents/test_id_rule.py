"""QS-524 — an ID shown to the user says what it is, and links to where it sits.

The rule lives in the ``ask_format()`` macro, which the two planners and the
two implement agents render; the review loop's ``triage`` and ``ask-user``
steps show each finding with its title and its ``where``.
"""

from __future__ import annotations

import pytest

from SPHarness.tests.agents._rendered import agents_dir, collapsed, section

ASKING_AGENTS = ("sph-create-plan", "sph-diagnose-task", "sph-implement-task", "sph-implement-setup-task")
IMPLEMENT_AGENTS = ("sph-implement-task", "sph-implement-setup-task")
SHOW_FINDINGS = (
    "In the chat message, before the question, show each finding: its ID linked to its `where`, and its `title`"
)


def _raw(stem: str) -> str:
    return (agents_dir() / f"{stem}.md").read_text(encoding="utf-8")


def _step(stem: str, action: str) -> str:
    """The review-loop step of ``action``, from its heading to the next ``####`` heading, on single spaces."""
    return collapsed(section(_raw(stem), f"#### Action `{action}`", "####"))


@pytest.mark.parametrize("stem", ASKING_AGENTS)
def test_every_asking_agent_carries_the_id_rule(stem: str) -> None:
    """AC-1 — the phrase the first time, every time in a question, and the `#L<line>` link."""
    text = collapsed(_raw(stem))
    assert "the first time a message shows an ID" in text
    assert "in a question, every ID carries its phrase" in text
    assert "<path>#L<line>" in text
    assert "any other `where`: no link" in text  # F-005: the Design's catch-all


@pytest.mark.parametrize("stem", IMPLEMENT_AGENTS)
def test_the_review_loop_shows_each_finding_with_its_title_and_where(stem: str) -> None:
    """AC-5 — triage and ask-user show the findings in the chat message before asking."""
    triage = _step(stem, "triage")
    ask_user = _step(stem, "ask-user")
    assert SHOW_FINDINGS in triage
    assert SHOW_FINDINGS in ask_user
    assert "`findings`" in ask_user


@pytest.mark.parametrize("stem", IMPLEMENT_AGENTS)
def test_the_settled_findings_are_shown_and_can_be_changed(stem: str) -> None:
    """QS-600 AC-7 — shown at each round and before the finish, never waited on, with the steps after a change."""
    triage = _step(stem, "triage")
    for fragment in (
        "When `settled` is not empty",
        "for each finding, its ID linked to its `where`, its `title` and its `note`",
        "settled without asking",
        "may change one until the merge",
        "go on without waiting for an answer",
    ):
        assert fragment in triage, fragment
    assert triage.index("When `settled` is not empty") < triage.index("Then close the round")
    offer = collapsed(section(_raw(stem), "### 6. Offer the finish", "**The finish runs as a sub-agent.**"))
    for fragment in (
        "When the `settled` of `finish` is not empty",
        "its ID, what was done and the other option, in plain words",
        "may change one until the merge",
        # Review F-003: a finding the user left unfixed is never reported as fixed.
        "One left unfixed when the user stopped the loop is not fixed: say so, with the outcome of its follow-up, "
        "and offer no change of it",
    ):
        assert fragment in offer, fragment
    assert offer.index("When the `settled` of `finish`") < offer.index("Finish the task?")
    change = collapsed(section(_raw(stem), "#### On the user's request", "### 6. Offer the finish"))
    change = change[change.index("A change of a finding listed as settled, until the merge, the loop closed or not") :]
    steps = ("`set`", "make the change, or undo the fix, and commit it", "`close-round`", "`next-round`", "same offer")
    positions = [change.index(step) for step in steps]
    assert positions == sorted(positions)
    # Review F-005: `set` is refused while the reviewers run, and the list is shown without waiting.
    assert "While a round is being reviewed, first finish recording it (`add`)" in change

"""QS-524 — an ID shown to the user says what it is, and links to where it sits.

The rule lives in the ``ask_format()`` macro, which the two planners and the
two implement agents render; the review loop's ``triage`` and ``ask-user``
steps show each finding with its title and its ``where``.
"""

from __future__ import annotations

import re

import pytest

from tests.qs.agents import _rendered

ASKING_AGENTS = ("qs-create-plan", "qs-diagnose-task", "qs-implement-task", "qs-implement-setup-task")
IMPLEMENT_AGENTS = ("qs-implement-task", "qs-implement-setup-task")
SHOW_FINDINGS = "In the chat message, before the question, show each finding: its ID linked to its `where`, and its `title`"


def _text(stem: str) -> str:
    """The rendered agent, whitespace collapsed so a wrapped sentence still matches."""
    return " ".join((_rendered.agents_dir() / f"{stem}.md").read_text(encoding="utf-8").split())


def _step(text: str, action: str) -> str:
    """The review-loop step of ``action``, from its heading to the next ``####`` heading."""
    match = re.search(rf"#### Action `{action}` (.*?)(?= ####|$)", text)
    assert match, f"no step for the action {action}"
    return match.group(1)


@pytest.mark.parametrize("stem", ASKING_AGENTS)
def test_every_asking_agent_carries_the_id_rule(stem: str) -> None:
    """AC-1 — the phrase the first time, every time in a question, and the `#L<line>` link."""
    text = _text(stem)
    assert "the first time a message shows an ID" in text
    assert "in a question, every ID carries its phrase" in text
    assert "<path>#L<line>" in text


@pytest.mark.parametrize("stem", IMPLEMENT_AGENTS)
def test_the_review_loop_shows_each_finding_with_its_title_and_where(stem: str) -> None:
    """AC-5 — triage and ask-user show the findings in the chat message before asking."""
    text = _text(stem)
    triage = _step(text, "triage")
    ask_user = _step(text, "ask-user")
    assert SHOW_FINDINGS in triage
    assert SHOW_FINDINGS in ask_user
    assert "`findings`" in ask_user

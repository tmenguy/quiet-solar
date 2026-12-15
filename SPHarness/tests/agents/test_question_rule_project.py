"""This installation's docs hold the explaining procedure and say any question can be explained (QS-596).

Split from ``test_question_rule.py``: these tests read ``SPHarness/docs/``.
"""

from __future__ import annotations

import pytest

from SPHarness.tests._paths import PROJECT_ROOT
from SPHarness.tests.agents._rendered import collapsed

pytestmark = pytest.mark.project_check

WORKFLOW = PROJECT_ROOT / "SPHarness" / "docs"


def _doc(name: str) -> str:
    return collapsed((WORKFLOW / name).read_text(encoding="utf-8"))


def test_the_explaining_page_holds_the_procedure() -> None:
    """AC-5 — the trigger, a batch, the clear answers kept, a mixed answer, each option explained, the HTML page,
    only the unclear questions asked again; `rules.md` lists the page."""
    page = _doc("explaining.md")
    for fragment in (
        "a free answer that is a doubt, in any words or language",
        "one question or several questions of a batch",
        "Keep the clear answers",
        "gets both",
        "explain it and each of its options",
        "where the decision sits",
        "one concrete case walked step by step (input → what happens → result)",
        "what each option changes in it",
        "a small text diagram",
        "Do not send the same options again without that",
        "`.sph/explain/<prefix>-<N>-<slug>.html`",
        "publish it with the artifact tool when the session has one",
        "ask only those questions again, with their options",
    ):
        assert fragment in page, fragment
    rules = _doc("rules.md")
    assert "| [explaining.md](explaining.md) | the user's free answer to a question is a doubt |" in rules


def test_the_docs_say_any_question_can_be_explained() -> None:
    """AC-6 — the review doc says any planner question can be explained; the implement edit scope names
    `.sph/explain/`."""
    review = _doc("adversarial-review.md")
    assert "Any question, at any of these moments, can be explained on request ([explaining.md](explaining.md))" in (
        review
    )
    protocols = _doc("phase-protocols.md")
    implement = protocols[protocols.index("## `implement-task` / `implement-setup-task`") :]
    scope = implement[: implement.index("**Output**")]
    assert "explanation pages under `.sph/explain/`" in scope

"""QS-596 — a question is written for the user, and explained on request.

The step-back rule, the fixed line and the pointer to the explaining page
live in the ``ask_format()`` macro, which the two planners and the two
implement agents render; ``sph-setup-task`` renders none of them.
"""

from __future__ import annotations

import pytest

from SPHarness.tests._paths import HARNESS_DOCS
from SPHarness.tests.agents._rendered import agents_dir, collapsed, section

ASKING_AGENTS = ("sph-create-plan", "sph-diagnose-task", "sph-implement-task", "sph-implement-setup-task")
PLANNERS = ("sph-create-plan", "sph-diagnose-task")
FIXED_LINE = 'Not clear? Answer "explain".'
PAGE = "SPHarness/docs/explaining.md"


def _text(stem: str) -> str:
    return collapsed((agents_dir() / f"{stem}.md").read_text(encoding="utf-8"))


@pytest.mark.parametrize("stem", ASKING_AGENTS)
def test_every_asking_agent_steps_back(stem: str) -> None:
    """AC-1 — the reader with no story or code in mind, the stake, the options as what they change, IDs and code
    names as references only, the script-written question asked as written."""
    text = _text(stem)
    for fragment in (
        "**Step back.**",
        "by someone who knows the project but has not just read the story or the code",
        "what is at stake for the project or its user, in plain words",
        "each option as what it changes for them",
        "IDs and code names may follow as references, never as the explanation",
        "A question a script writes is asked as written",
    ):
        assert fragment in text, (stem, fragment)


def test_setup_asks_without_the_question_rule() -> None:
    """AC-1, AC-2, AC-3 — `sph-setup-task` is left out (D2)."""
    text = _text("sph-setup-task")
    assert "**Step back.**" not in text
    assert FIXED_LINE not in text
    assert PAGE not in text


@pytest.mark.parametrize("stem", ASKING_AGENTS)
def test_every_asking_agent_carries_the_fixed_line(stem: str) -> None:
    """AC-2 — the line, text and not an option, once per question in the tool and once at the end in text; the
    closed list of routine questions that carry none."""
    text = _text(stem)
    rule = collapsed(section((agents_dir() / f"{stem}.md").read_text(encoding="utf-8"), "**Not clear?**", "**IDs.**"))
    assert FIXED_LINE in rule, stem
    for fragment in (
        "text, never an option",
        "in the question tool, at the end of each question",
        "in text, once, after the last question",
        "carry no line, and they are these only",
        '"Finish the task?"',
        '"run a review before shipping?"',
        '"apply every recommended option" / "decide one by one" opener',
    ):
        assert fragment in rule, (stem, fragment)
    # QS-614: the two questions that had only one sensible answer are gone.
    assert "next-step question" not in rule and "Close this session?" not in rule, stem
    assert text.index("**decision format**") < text.index("**Step back.**") < text.index("**Not clear?**")
    assert text.index("**Not clear?**") < text.index("**IDs.**"), stem


@pytest.mark.parametrize("stem", ASKING_AGENTS)
def test_every_asking_agent_reads_the_explaining_page(stem: str) -> None:
    """AC-3 — a doubt in any words, on one question or several, sends the agent to the page; no inline procedure."""
    text = _text(stem)
    rule = collapsed(section((agents_dir() / f"{stem}.md").read_text(encoding="utf-8"), "**Not clear?**", "**IDs.**"))
    for fragment in (
        "A free answer that is a doubt, in any words or language, about one question or several",
        f"read `{PAGE}` and apply it",
    ):
        assert fragment in rule, (stem, fragment)
    assert "**Explaining.**" not in text, stem


def test_the_product_implement_agent_may_write_explanation_pages() -> None:
    """AC-3 — `sph-implement-task`'s **Edit scope.** names `.sph/explain/` (D12)."""
    raw = (agents_dir() / "sph-implement-task.md").read_text(encoding="utf-8")
    scope = collapsed(section(raw, "**Edit scope.**", "**Docs.**"))
    assert "explanation pages under `.sph/explain/`" in scope


@pytest.mark.parametrize("stem", PLANNERS)
def test_the_alignment_check_re_asks_in_its_own_form(stem: str) -> None:
    """AC-4 — an explained alignment question is asked again with no recommended label, `Don't care` last."""
    raw = (agents_dir() / f"{stem}.md").read_text(encoding="utf-8")
    question = collapsed(section(raw, "**The question.**", "**An answer that differs from the story**"))
    assert (
        "An alignment question explained on request is asked again in this same form: no recommended label, "
        "`Don't care, follow the plan` last."
    ) in question, stem


def _doc(name: str) -> str:
    return collapsed((HARNESS_DOCS / name).read_text(encoding="utf-8"))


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

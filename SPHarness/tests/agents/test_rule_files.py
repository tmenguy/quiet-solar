"""The method's rules and the project's, in two files, and the agents that read them.

``SPHarness/docs/rules.md`` holds the method's rules; ``docs/project/rules.md``
holds the project's part, under the same headings, each section pointing to the
method's. ``SPHarness/docs/method.md`` is the page the root ``AGENTS.md`` imports:
the code reviewers review it as code, like that file and ``CLAUDE.md``.

The project's pages and the entry files are checked by ``check_project.py``;
these tests read the harness's docs and the agents rendered from the
templates.
"""

from __future__ import annotations

from SPHarness.tests._paths import HARNESS_DOCS
from SPHarness.tests.agents._rendered import agents_dir, collapsed

RULES_PATH = "SPHarness/docs/rules.md"
PROJECT_RULES_PATH = "docs/project/rules.md"
METHOD_HEADINGS = [
    "Sources of truth",
    "Lanes",
    "Tests",
    "The quality gate",
    "Doc maintenance",
    "Issues from a task",
    "Pull requests",
    "Commits",
]
EXCEPT = "(except `SPHarness/docs/method.md`)"
AS_CODE = "the root `AGENTS.md` and `CLAUDE.md`, and `SPHarness/docs/method.md`"


def test_the_method_rules_have_their_headings_and_open_on_the_project_part() -> None:
    """The headings of the contract, in order; the opening names the project's file."""
    import check_project  # type: ignore[import-not-found]

    rules = (HARNESS_DOCS / "rules.md").read_text(encoding="utf-8")
    assert [heading for heading, _ in check_project.sections(rules)] == METHOD_HEADINGS
    opening = rules.split("\n## ", 1)[0]
    assert "[docs/project/rules.md](../../docs/project/rules.md)" in opening
    assert "| [overview.md](overview.md) |" in opening  # the on-demand table


def test_the_method_page_opens_on_its_title() -> None:
    assert (HARNESS_DOCS / "method.md").read_text(encoding="utf-8").startswith("# The development method\n")


def test_the_method_page_is_code_for_the_reviewers() -> None:
    """Every definition of agent text excepts ``method.md``; it is code next to the entry files."""
    expected = {
        "sph-review-correctness-hunter": (2, True),
        "sph-review-fit-auditor": (1, True),
        "sph-review-edge-case-hunter": (1, False),
    }
    for stem, (excepts, as_code) in expected.items():
        text = collapsed((agents_dir() / f"{stem}.md").read_text(encoding="utf-8"))
        assert text.count(EXCEPT) == excepts, stem
        assert (AS_CODE in text) is as_code, stem
    review = collapsed((HARNESS_DOCS / "adversarial-review.md").read_text(encoding="utf-8"))
    assert review.count(EXCEPT) == 2


def test_rules_are_read_before_project_rules() -> None:
    """Every rendered agent that reads the project's rules reads the method's first. The pointer to what the
    project's gate checks is no reading."""
    readers = []
    for path in sorted(agents_dir().glob("*.md")):
        text = collapsed(path.read_text(encoding="utf-8")).replace(f'(`{PROJECT_RULES_PATH}`, "The quality gate")', "")
        if PROJECT_RULES_PATH not in text:
            continue
        readers.append(path.stem)
        first_rules = text.find(RULES_PATH)
        assert first_rules != -1, path.stem
        assert first_rules < text.find(PROJECT_RULES_PATH), path.stem
    assert readers

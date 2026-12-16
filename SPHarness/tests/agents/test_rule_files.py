"""The method's rules and the project's, in two files, and the agents that read them.

``SPHarness/docs/rules.md`` holds the method's rules; ``docs/project/rules.md``
holds the project's part, under the same headings, each section pointing to the
method's. ``SPHarness/docs/method.md`` is the page the root ``AGENTS.md`` imports:
the code reviewers review it as code, like that file and ``CLAUDE.md``.

The tests that read the project's pages and the entry files are in
``test_rule_files_project.py``; these read the harness's docs, the agents
rendered from the templates, and strings.
"""

from __future__ import annotations

import re
from pathlib import Path

from SPHarness.tests._paths import HARNESS_DOCS
from SPHarness.tests.agents._rendered import agents_dir, collapsed, without_fences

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


def _sections(path: Path) -> list[tuple[str, str]]:
    """Each ``## `` heading of ``path`` with the text under it, in order; fenced blocks are blanked."""
    parts = re.split(r"^## (.+)$", without_fences(path.read_text(encoding="utf-8")), flags=re.MULTILINE)
    return [(parts[i].strip(), parts[i + 1]) for i in range(1, len(parts), 2)]


def _imports(text: str) -> list[str]:
    """The pages the text of an entry file imports: its ``@<path>`` lines outside any fence."""
    return re.findall(r"^@(\S+)$", without_fences(text), flags=re.MULTILINE)


def _headings(path: Path) -> list[str]:
    return [heading for heading, _ in _sections(path)]


def test_the_method_rules_have_their_headings_and_open_on_the_project_part() -> None:
    """AC-1: the headings of the contract, in order; the opening names the project's file."""
    rules = HARNESS_DOCS / "rules.md"
    assert _headings(rules) == METHOD_HEADINGS
    opening = rules.read_text(encoding="utf-8").split("\n## ", 1)[0]
    assert "[docs/project/rules.md](../../docs/project/rules.md)" in opening
    assert "| [overview.md](overview.md) |" in opening  # the on-demand table


def test_the_method_page_opens_on_its_title() -> None:
    assert (HARNESS_DOCS / "method.md").read_text(encoding="utf-8").startswith("# The development method\n")


def test_the_method_page_is_code_for_the_reviewers() -> None:
    """AC-11: every definition of agent text excepts ``method.md``; it is code next to the entry files."""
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
    """AC-5: every rendered agent that reads the project's rules reads the method's first. The pointer to what the
    project's gate checks (QS-620) is no reading."""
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


def test_sections_keep_duplicates_and_skip_fenced_headings(tmp_path: Path) -> None:
    """Review F-010: a duplicate heading stays visible; a ``## `` line in a fence is not a heading."""
    page = tmp_path / "page.md"
    page.write_text("# T\n\n## A\none\n\n```bash\n## not a heading\n```\n\n## A\ntwo\n", encoding="utf-8")
    assert [(heading, body.strip()) for heading, body in _sections(page)] == [
        ("A", "one"),
        ("A", "two"),
    ]


def test_the_import_check_reads_every_fence_kind() -> None:
    """Review F-017: an import inside a ``~~~`` fence is not an import."""
    assert _imports("x\n\n@SPHarness/docs/method.md\n") == ["SPHarness/docs/method.md"]
    assert _imports("~~~\n@SPHarness/docs/method.md\n~~~\n") == []
    assert _imports("```\n@SPHarness/docs/method.md\n```\n") == []

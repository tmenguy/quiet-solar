"""The method's rules and the project's, in two files, and the agents that read them.

``docs/workflow/rules.md`` holds the method's rules; ``docs/workflow/project-rules.md``
holds the project's part, under the same headings, each section pointing to the
method's. ``docs/workflow/method.md`` is the method's part of ``CLAUDE.md``, which
imports it: the code reviewers review it as code, like the root ``CLAUDE.md``.
"""

from __future__ import annotations

import re
from pathlib import Path

from tests.qs.agents._rendered import REPO_ROOT, agents_dir, collapsed, without_fences

WORKFLOW = REPO_ROOT / "docs" / "workflow"
RULES = WORKFLOW / "rules.md"
PROJECT_RULES = WORKFLOW / "project-rules.md"
RULES_PATH = "docs/workflow/rules.md"
PROJECT_RULES_PATH = "docs/workflow/project-rules.md"
METHOD_HEADINGS = [
    "Sources of truth",
    "Lanes",
    "Tests",
    "The quality gate",
    "Doc maintenance",
    "Issues from a task",
    "Commits",
]
EXCEPT = "(except `docs/workflow/method.md`)"
AS_CODE = "the root `CLAUDE.md` and the page it imports, `docs/workflow/method.md`"


def _sections(path: Path) -> list[tuple[str, str]]:
    """Each ``## `` heading of ``path`` with the text under it, in order; fenced blocks are blanked."""
    parts = re.split(r"^## (.+)$", without_fences(path.read_text(encoding="utf-8")), flags=re.MULTILINE)
    return [(parts[i].strip(), parts[i + 1]) for i in range(1, len(parts), 2)]


def _imports(text: str) -> list[str]:
    """The pages a ``CLAUDE.md`` text imports: its ``@<path>`` lines outside any fence."""
    return re.findall(r"^@(\S+)$", without_fences(text), flags=re.MULTILINE)


def _headings(path: Path) -> list[str]:
    return [heading for heading, _ in _sections(path)]


def test_the_method_rules_have_their_headings_and_open_on_the_project_part() -> None:
    """AC-1: the headings of the contract, in order; the opening names the project's file."""
    text = RULES.read_text(encoding="utf-8")
    assert _headings(RULES) == METHOD_HEADINGS
    opening = text.split("\n## ", 1)[0]
    assert "[project-rules.md](project-rules.md)" in opening
    assert "| [overview.md](overview.md) |" in opening  # the on-demand table


def test_each_project_section_points_to_the_method_section() -> None:
    """AC-3: a subset of the method's headings plus ``Product rules``; each points to its own."""
    project = _sections(PROJECT_RULES)
    headings = [heading for heading, _ in project]
    method = set(_headings(RULES))
    assert len(headings) == len(set(headings)), headings
    assert set(headings) <= method | {"Product rules"}
    assert {"Lanes", "The quality gate", "Doc maintenance"} <= set(headings)
    for heading, body in project:
        if heading == "Product rules":
            continue
        first = body.strip().split("\n", 1)[0]
        assert first == f'The method\'s rule: [rules.md](rules.md) "{heading}".', heading
        assert heading in method, heading


def test_claude_md_imports_the_method_page() -> None:
    """Contracts: the import line stands on its own, outside any code block."""
    text = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert _imports(text) == ["docs/workflow/method.md"]
    assert (WORKFLOW / "method.md").read_text(encoding="utf-8").startswith("# The development method\n")


def test_rules_are_read_before_project_rules() -> None:
    """AC-5: every rendered agent that names the project's rules names the method's first."""
    readers = []
    for path in sorted(agents_dir().glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if PROJECT_RULES_PATH not in text:
            continue
        readers.append(path.stem)
        first_rules = text.find(RULES_PATH)
        assert first_rules != -1, path.stem
        assert first_rules < text.find(PROJECT_RULES_PATH), path.stem
    assert readers


def test_the_imported_page_is_code_for_the_reviewers() -> None:
    """AC-11: every definition of agent text excepts ``method.md``; it is code next to ``CLAUDE.md``."""
    expected = {
        "qs-review-correctness-hunter": (2, True),
        "qs-review-fit-auditor": (1, True),
        "qs-review-edge-case-hunter": (1, False),
    }
    for stem, (excepts, as_code) in expected.items():
        text = collapsed((agents_dir() / f"{stem}.md").read_text(encoding="utf-8"))
        assert text.count(EXCEPT) == excepts, stem
        assert (AS_CODE in text) is as_code, stem
    review = collapsed((WORKFLOW / "adversarial-review.md").read_text(encoding="utf-8"))
    assert review.count(EXCEPT) == 2


def test_sections_keep_duplicates_and_skip_fenced_headings(tmp_path: Path) -> None:
    """Review F-010: a duplicate heading stays visible; a ``## `` line in a fence is not a heading."""
    page = tmp_path / "page.md"
    page.write_text("# T\n\n## A\none\n\n```bash\n## not a heading\n```\n\n## A\ntwo\n", encoding="utf-8")
    assert [(heading, body.strip()) for heading, body in _sections(page)] == [
        ("A", "one"),
        ("A", "two"),
    ]


def test_the_import_check_reads_every_fence_kind(tmp_path: Path) -> None:
    """Review F-017: an import inside a ``~~~`` fence is not an import."""
    assert _imports("x\n\n@docs/workflow/method.md\n") == ["docs/workflow/method.md"]
    assert _imports("~~~\n@docs/workflow/method.md\n~~~\n") == []
    assert _imports("```\n@docs/workflow/method.md\n```\n") == []

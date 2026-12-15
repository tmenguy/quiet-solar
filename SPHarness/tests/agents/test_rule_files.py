"""The method's rules and the project's, in two files, and the agents that read them.

``SPHarness/docs/rules.md`` holds the method's rules; ``docs/workflow/project-rules.md``
holds the project's part, under the same headings, each section pointing to the
method's. ``SPHarness/docs/method.md`` is the method's part of ``CLAUDE.md``, which
imports it: the code reviewers review it as code, like the root ``CLAUDE.md``.

The tests that read this installation's ``SPHarness/docs/`` and ``CLAUDE.md``
are in ``test_rule_files_project.py`` (QS-547 D6); these read the agents
rendered from the templates, and strings.
"""

from __future__ import annotations

import re
from pathlib import Path

from SPHarness.tests.agents._rendered import agents_dir, without_fences

RULES_PATH = "SPHarness/docs/rules.md"
PROJECT_RULES_PATH = "docs/workflow/project-rules.md"


def _sections(path: Path) -> list[tuple[str, str]]:
    """Each ``## `` heading of ``path`` with the text under it, in order; fenced blocks are blanked."""
    parts = re.split(r"^## (.+)$", without_fences(path.read_text(encoding="utf-8")), flags=re.MULTILINE)
    return [(parts[i].strip(), parts[i + 1]) for i in range(1, len(parts), 2)]


def _imports(text: str) -> list[str]:
    """The pages a ``CLAUDE.md`` text imports: its ``@<path>`` lines outside any fence."""
    return re.findall(r"^@(\S+)$", without_fences(text), flags=re.MULTILINE)


def _headings(path: Path) -> list[str]:
    return [heading for heading, _ in _sections(path)]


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
    assert _imports("x\n\n@SPHarness/docs/method.md\n") == ["SPHarness/docs/method.md"]
    assert _imports("~~~\n@SPHarness/docs/method.md\n~~~\n") == []
    assert _imports("```\n@SPHarness/docs/method.md\n```\n") == []

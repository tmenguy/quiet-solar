"""No doc links to a rendered agent file.

The agent files under ``.claude/agents/`` are gitignored rendered outputs —
a Markdown link to one would dangle on a fresh clone. The tracked source of
truth is a template under ``SPHarness/scripts/agent_templates/``; docs must link
there (or not at all).

This scans ``SPHarness/docs/**``, ``docs/agents/**``, the project's pages and
``CLAUDE.md`` for Markdown link targets pointing at ``.claude/agents/*.md``
and fails on any hit.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from SPHarness.tests._paths import PROJECT_ROOT

pytestmark = pytest.mark.project_check

# Markdown link target that lands on a rendered agent file, at any depth
# of ``../`` prefix.
_AGENT_LINK_RE = re.compile(r"\]\([^)]*\.claude/agents/[^)]+\.md\)")


def _scanned_files() -> list[Path]:
    files: list[Path] = [PROJECT_ROOT / "CLAUDE.md"]
    for root in ("SPHarness/docs", "docs/agents"):
        files.extend(sorted((PROJECT_ROOT / root).rglob("*.md")))
    files.extend(sorted((PROJECT_ROOT / "docs/workflow").glob("project-*.md")))
    return [f for f in files if f.is_file()]


@pytest.mark.parametrize("path", _scanned_files(), ids=lambda p: str(p.relative_to(PROJECT_ROOT)))
def test_no_links_to_rendered_agent_files(path: Path) -> None:
    hits = _AGENT_LINK_RE.findall(path.read_text(encoding="utf-8"))
    assert not hits, (
        f"{path.relative_to(PROJECT_ROOT)} links to a rendered agent file "
        f"{hits}; link to the template under SPHarness/scripts/agent_templates/ "
        f"instead (QS-357 AC12)."
    )

"""The on-demand docs a prompt points to name scripts and flags that exist.

A rare procedure lives in a side file instead of a system prompt. It keeps
the cross-checks the prompts have (``tests/qs/agents/test_prompts_match_code.py``):
a path or a CLI flag named there exists, and a prompt still points to the file.
"""

from __future__ import annotations

import pytest

from tests.qs.agents._rendered import REPO_ROOT, agents_dir
from tests.qs.agents.test_prompts_match_code import _CALL_RE, _FLAG_RE, _PATH_RE

SIDE_FILES = ("docs/workflow/split.md", "docs/workflow/planner-issues.md")


@pytest.mark.parametrize("doc", SIDE_FILES)
def test_a_rendered_prompt_points_to_the_side_file(doc: str) -> None:
    assert any(doc in path.read_text(encoding="utf-8") for path in agents_dir().glob("*.md"))


@pytest.mark.parametrize("doc", SIDE_FILES)
def test_paths_and_flags_named_in_the_side_file_exist(doc: str) -> None:
    text = (REPO_ROOT / doc).read_text(encoding="utf-8")
    assert not [path for path in _PATH_RE.findall(text) if not (REPO_ROOT / path).exists()]
    unknown = set()
    checked = 0
    for script, rest in _CALL_RE.findall(text):
        source = (REPO_ROOT / "scripts" / "qs" / f"{script}.py").read_text(encoding="utf-8")
        for flag in _FLAG_RE.findall(rest):
            checked += 1
            if f'"{flag}"' not in source:
                unknown.add(f"{script}.py {flag}")
    assert checked, "no script call found: the scan is broken"
    assert not unknown, "\n".join(sorted(unknown))

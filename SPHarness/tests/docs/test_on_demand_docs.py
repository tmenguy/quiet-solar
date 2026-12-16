"""The on-demand docs a prompt points to name scripts and flags that exist.

A rare procedure lives in a side file instead of a system prompt. It keeps
the cross-checks the prompts have (``SPHarness/tests/agents/test_prompts_match_code.py``):
a path of the harness or a CLI flag named there exists, and a prompt still
points to the file.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS
from SPHarness.tests.agents._rendered import agents_dir
from SPHarness.tests.agents.test_prompts_match_code import _CALL_RE, _FLAG_RE, _PATH_RE

SIDE_FILES = ("SPHarness/docs/split.md", "SPHarness/docs/planner-issues.md")


@pytest.mark.parametrize("doc", SIDE_FILES)
def test_a_rendered_prompt_points_to_the_side_file(doc: str) -> None:
    assert any(doc in path.read_text(encoding="utf-8") for path in agents_dir().glob("*.md"))


@pytest.mark.parametrize("doc", SIDE_FILES)
def test_paths_and_flags_named_in_the_side_file_exist(harness_alone: Path, doc: str) -> None:
    text = (harness_alone / doc).read_text(encoding="utf-8")
    paths = [path for path in _PATH_RE.findall(text) if path.startswith("SPHarness/")]
    assert paths, "no path found: the scan is broken"
    assert not [path for path in paths if not (harness_alone / path).exists()]
    unknown = set()
    checked = 0
    for script, rest in _CALL_RE.findall(text):
        source = (HARNESS_SCRIPTS / f"{script}.py").read_text(encoding="utf-8")
        for flag in _FLAG_RE.findall(rest):
            checked += 1
            if f'"{flag}"' not in source:
                unknown.add(f"{script}.py {flag}")
    assert checked, "no script call found: the scan is broken"
    assert not unknown, "\n".join(sorted(unknown))

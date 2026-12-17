"""The rendered agents hold no word of the project, its setting ``project_terms``.

They are rendered for the sample project, in every lane and unbound.
"""

from __future__ import annotations

from pathlib import Path

import project_settings  # type: ignore[import-not-found]
import project_traces  # type: ignore[import-not-found]
import pytest

from SPHarness.tests._paths import PROJECT_ROOT
from SPHarness.tests.test_render_agents import _EVERY_LANE_LABELS, _render_real

pytestmark = pytest.mark.project_check


def _words_in(out: Path, words: list[str]) -> dict[str, list[str]]:
    """Each rendered agent that holds one of ``words``, with the words it holds."""
    patterns = [(word, project_traces.term_pattern(word)) for word in words]
    found = {}
    for path in sorted((out / ".claude" / "agents").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if held := [word for word, pattern in patterns if pattern.search(text)]:
            found[path.stem] = held
    return found


@pytest.mark.parametrize(
    "labels",
    [None, *_EVERY_LANE_LABELS],
    ids=lambda labels: "unbound" if labels is None else "+".join(labels) or "no-labels",
)
def test_the_sample_render_holds_no_word_of_the_project(tmp_path: Path, labels: list[str] | None) -> None:
    """With the sample's names and product, in every lane and unbound."""
    out = _render_real(tmp_path, bound=labels is not None, labels=labels)
    assert list((out / ".claude" / "agents").glob("*.md"))
    assert _words_in(out, project_settings.project_terms(PROJECT_ROOT)) == {}


def test_the_matcher_finds_a_word(tmp_path: Path) -> None:
    """The scan above bites: a word written in a rendered agent is found."""
    agents = tmp_path / ".claude" / "agents"
    agents.mkdir(parents=True)
    (agents / "sph-x.md").write_text("calls SampleHandler.run", encoding="utf-8")
    assert _words_in(tmp_path, ["sample_engine", "SampleHandler"]) == {"sph-x": ["SampleHandler"]}

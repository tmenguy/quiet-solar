"""The rendered agents hold nothing of the project.

Rendered for the sample project, in every lane and unbound:

- QS-620: no agent cites a past task of the project, whose prefix its
  settings give;
- QS-581: no agent holds a word of the project, its setting
  ``project_terms``.
"""

from __future__ import annotations

from pathlib import Path

import project_settings  # type: ignore[import-not-found]
import project_traces  # type: ignore[import-not-found]
import pytest

from SPHarness.tests._paths import PROJECT_ROOT
from SPHarness.tests.test_render_agents import _EVERY_LANE_LABELS, _render_real
from SPHarness.tests.test_task_names import guard_names, leaked_prefixes

pytestmark = pytest.mark.project_check


@pytest.mark.parametrize("labels", [None, *_EVERY_LANE_LABELS], ids=str)
def test_no_agent_cites_a_past_task_of_the_project(tmp_path: Path, labels: list[str] | None) -> None:
    """QS-520 F-009: the source guard lets a template cite one; the rendered agents are what keeps it inside a Jinja
    comment."""
    out = _render_real(tmp_path, bound=labels is not None, labels=labels)
    texts = {path.stem: path.read_text(encoding="utf-8") for path in (out / ".claude" / "agents").glob("*.md")}
    assert texts
    names = guard_names(PROJECT_ROOT)
    assert leaked_prefixes(f"see {names.ref(466)}", names, exempt=False) == [names.prefix]
    assert {stem for stem, text in texts.items() if leaked_prefixes(text, names, exempt=False)} == set()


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
    """QS-581 AC-3: with the sample's names and product, in every lane and unbound."""
    out = _render_real(tmp_path, bound=labels is not None, labels=labels)
    assert list((out / ".claude" / "agents").glob("*.md"))
    assert _words_in(out, project_settings.project_terms(PROJECT_ROOT)) == {}


def test_the_matcher_finds_a_word(tmp_path: Path) -> None:
    """The scan above bites: a word written in a rendered agent is found."""
    agents = tmp_path / ".claude" / "agents"
    agents.mkdir(parents=True)
    (agents / "sph-x.md").write_text("calls SampleHandler.run", encoding="utf-8")
    assert _words_in(tmp_path, ["sample_engine", "SampleHandler"]) == {"sph-x": ["SampleHandler"]}

"""The rendered agents against this installation's own files.

- The bound render inlines no lane file of this installation. Split by
  body from ``test_render_agents.py``'s
  ``test_bound_render_prints_the_task_values`` (QS-547 D21): the render's
  own asserts stay there; this test reads ``docs/workflow/lanes/bug-product.md``.
- QS-581: rendered for the sample project, no agent holds a word of this
  installation (its ``project_terms``, read from ``.qs/settings.json``, and
  a few of its identifiers that are no term); rendered for this
  installation, each passage that lost its knowledge names the page that
  holds it.
"""

from __future__ import annotations

import json
from pathlib import Path

import project_traces  # type: ignore[import-not-found]
import pytest

from tests.qs._paths import PROJECT_ROOT
from tests.qs.agents._rendered import collapsed, section
from tests.qs.test_render_agents import _EVERY_LANE_LABELS, _render_real, r

pytestmark = pytest.mark.project_check


@pytest.mark.parametrize("labels", [["kind:feature", "target:product"], ["kind:bug", "target:product"]])
def test_the_bound_render_inlines_no_lane_file(tmp_path: Path, labels: list[str]) -> None:
    out = _render_real(tmp_path, bound=True, labels=labels)
    lane_doc = (PROJECT_ROOT / "docs" / "workflow" / "lanes" / "bug-product.md").read_text()
    lane_marker = lane_doc.splitlines()[0]
    for stem in r.ORCHESTRATORS | r.SUBAGENTS:
        text = (out / ".claude" / "agents" / f"{stem}.md").read_text()
        assert lane_marker not in text, stem


# QS-581 D2: identifiers of this installation that are no ``project_terms`` entry.
_IDENTIFIERS = ("home_model", "ha_model", "QSDataHandler", "const.py", "async_setup_entry")


def _installation_words() -> list[str]:
    settings = json.loads((PROJECT_ROOT / ".qs" / "settings.json").read_text(encoding="utf-8"))
    return [*settings["project_terms"], *_IDENTIFIERS]


def _words_in(out: Path) -> dict[str, list[str]]:
    """Each rendered agent that holds a word of this installation, with the words it holds."""
    patterns = [(word, project_traces.term_pattern(word)) for word in _installation_words()]
    found = {}
    for path in sorted((out / ".claude" / "agents").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        if words := [word for word, pattern in patterns if pattern.search(text)]:
            found[path.stem] = words
    return found


@pytest.mark.usefixtures("sample_product")
@pytest.mark.parametrize(
    "labels",
    [None, *_EVERY_LANE_LABELS],
    ids=lambda labels: "unbound" if labels is None else "+".join(labels) or "no-labels",
)
def test_the_sample_render_holds_no_word_of_this_installation(tmp_path: Path, labels: list[str] | None) -> None:
    """QS-581 AC-3: with the sample's names and product, in every lane and unbound."""
    out = _render_real(tmp_path, bound=labels is not None, labels=labels)
    assert list((out / ".claude" / "agents").glob("*.md"))
    assert _words_in(out) == {}


def test_the_matcher_finds_a_word_of_this_installation(tmp_path: Path) -> None:
    """The scan above bites: an identifier written in a rendered agent is found."""
    agents = tmp_path / ".claude" / "agents"
    agents.mkdir(parents=True)
    (agents / "qs-x.md").write_text(f"calls {_IDENTIFIERS[2]}.run", encoding="utf-8")
    assert _words_in(tmp_path) == {"qs-x": [_IDENTIFIERS[2]]}


_CONTEXT = "`docs/workflow/project-context.md`"
_RULES = "`docs/workflow/project-rules.md`"

# QS-581 AC-6: (agent, the passage's first line, the line after it, the pages it names).
_PAGES_READ = [
    ("qs-diagnose-task", "**Intake questions.**", "**Evidence.**", (_CONTEXT,)),
    ("qs-diagnose-task", "**Evidence.**", "**Root cause.**", (_CONTEXT,)),
    ("qs-plan-concrete-planner", "## Input", "## What to look for", (_RULES, _CONTEXT)),
    ("qs-plan-concrete-planner", "- **Boundaries**", "- **Tests**", (_RULES,)),
    ("qs-plan-dev-proxy", "- **Fit**", "A finding names", (_CONTEXT,)),
    ("qs-review-correctness-hunter", "3. **API use and pitfalls.**", "4. **Wrappers.**", (_CONTEXT,)),
    ("qs-review-fit-auditor", "1. **Written rules**", "2. **Duplicates**", (_RULES,)),
    ("qs-review-fit-auditor", "3. **Leftovers**", "4. **Simplification**", (_CONTEXT,)),
    ("qs-review-fit-auditor", "5. **Efficiency**", "6. **Altitude**", (_CONTEXT,)),
    ("qs-review-finding-verifier", "## Input", "## What to do", (_CONTEXT,)),
    ("qs-review-finding-verifier", "| `Leftover:`", "| `Simpler:`", (_CONTEXT,)),
]


@pytest.mark.parametrize(
    ("stem", "start", "end", "pages"), _PAGES_READ, ids=[f"{row[0]}-{n}" for n, row in enumerate(_PAGES_READ)]
)
def test_each_moved_passage_names_its_page(
    tmp_path: Path, stem: str, start: str, end: str, pages: tuple[str, ...]
) -> None:
    """QS-581 AC-6: rendered for this installation (bug-product lane), the pointer is inside the passage."""
    out = _render_real(tmp_path, bound=True, labels=["kind:bug", "target:product"])
    passage = collapsed(section((out / ".claude" / "agents" / f"{stem}.md").read_text(encoding="utf-8"), start, end))
    assert [page for page in pages if page not in passage] == []

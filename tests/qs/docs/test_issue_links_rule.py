"""QS-467 AC-9: the issue-links rule is written in ``docs/workflow/project-rules.md``.

The section is sliced from its heading to the next heading and its
whitespace flattened, so the tokens may wrap. The ``Lanes & axes`` key
list names the four new ``context.py`` keys, each in backticks (a bare
``parent`` would match ``parent_story``).
"""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
RULES = REPO_ROOT / "docs" / "workflow" / "project-rules.md"


def _section(heading: str) -> str:
    text = RULES.read_text(encoding="utf-8")
    start = text.index(heading)
    end = text.find("\n#", start + len(heading))
    return " ".join(text[start : end if end != -1 else None].split())


def test_project_rules_state_the_issue_links_rule() -> None:
    section = _section("### Issue links")
    for token in (
        "issue_links.py",
        "sub-issue",
        "blocked by",
        "open_blockers",
        "Iceberg",
        "first slice",
        "closed parent",
        "summary",
        "never in parallel",
        "qs-links",
        "issue_links.py sync",
        "Why this exists",
        # QS-470: what to start next, and the setup stop.
        "what_next.py",
        "--despite-blockers",
        "not planned",
        "/what-next",
        "--auto",
        # QS-471: the implement agents offer their follow-ups; the discovery rule (D3).
        "implement agents",
        "end of the review loop",
        "Found during implementation",
        # QS-472: the split — its rules, and the manual cleanup of one the user regrets.
        "split_task.py",
        "qs-plan-slice-auditor",
        "Slice <k> of QS-<N>",
        "an id",
        "before the PR",
        "green point",
        "a bug never splits",
        "a brief is not a plan",
        "Follow-ups handed over:",
        "Iceberg:",
        "Narrowed to slice 1",
        "restore N's title",
        "issue_links.py remove",
        "smallest perimeter that is self-sufficient",
    ):
        assert token in section, token
    assert "#471 does that" not in section
    assert "a split is still made by hand" not in section


def test_routing_table_names_what_next() -> None:
    """QS-470: ``/what-next`` runs inline, like ``/release``."""
    text = " ".join(RULES.read_text(encoding="utf-8").split())
    assert '| "What next?" / "what can I start" | `/what-next` (runs inline) | `python scripts/qs/what_next.py --text` |' in text
    assert "`/what-next` also runs inline" in text


def test_context_key_list_names_the_link_keys() -> None:
    section = _section("### Lanes & axes")
    for key in ("`parent`", "`parent_story`", "`open_blockers`", "`links_state`"):
        assert key in section, key

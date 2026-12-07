"""QS-332: pin the three lane step kinds across both harnesses.

Canonical list (review I-2/R2-08 — kept consistent with story task 11
and AC-5):

(a) the **declaration step** — including the amended speed-rule wording —
    in ``qs-setup-task`` ×2;
(b) the **lane-read step** in the lane-aware orchestrators
    (qs-create-plan, qs-implement-task, qs-implement-setup-task, …) ×2;
(c) the **ask-and-backfill-on-declaration-FAIL step** in the implement
    variants ×2 ×2.

There is deliberately NO Lane-note relay step — surfacing the crossing
in the PR body is machine-owned by ``create_pr.py`` (review N-4), pinned
in ``tests/qs/test_create_pr.py``. ``qs-finish-task`` is deliberately
excluded from (b): it has no lane-sensitive behaviour while lanes are
identical (story D2, review SG2-03).

Pattern follows ``test_doc_maintenance_parity.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.qs.agents._rendered import agents_dir

REPO_ROOT = Path(__file__).resolve().parents[3]

HARNESS_DIRS: tuple[Path, ...] = (
    agents_dir("claude"),
    agents_dir("opencode"),
)

LANE_READ_AGENT_NAMES: tuple[str, ...] = (
    "qs-create-plan",
    "qs-implement-task",
    "qs-implement-setup-task",
    "qs-diagnose-task",
)

IMPLEMENT_AGENT_NAMES: tuple[str, ...] = (
    "qs-implement-task",
    "qs-implement-setup-task",
)

# The lane-read block's terminal sentence, per agent (review-fix #06):
# the previous first-match tuple scanned the whole file remainder, so a
# marker phrase appearing in a later paragraph of another agent's body
# could hijack the block boundary and make the whitespace assertions
# inspect arbitrary bytes (vacuous pass or spurious fail). The
# implement variants end on the before-first-commit rule; diagnose-task
# ends on the lane-independent story-overwrite guard's cold-start
# resume sentence (review-fix #05/#06/#07); the rest end on the
# read-only fallback sentence.
LANE_BLOCK_TERMINALS: dict[str, str] = {
    "qs-create-plan": "on the fallback.\n",
    "qs-implement-task": "a parallel path).\n",
    "qs-implement-setup-task": "a parallel path).\n",
    "qs-diagnose-task": "adopt it\nas the current diagnosis state (resume, don't restart).\n",
}


def _harness_id(p: Path) -> str:
    return p.parent.name.lstrip(".")


def _step(harness_dir: Path, agent_name: str, heading: str) -> str:
    """One top-level bullet of an agent, up to the next one, whitespace flattened.

    Review round 1 F-015: a token that moves out of its step must fail.
    """
    body = _body(harness_dir, agent_name)
    start = body.index(f"- {heading}")
    end = body.find("\n- ", start + 1)
    return " ".join(body[start : end if end != -1 else None].split())


def _body(harness_dir: Path, agent_name: str) -> str:
    path = harness_dir / f"{agent_name}.md"
    assert path.is_file(), f"Missing agent file: {path}"
    return path.read_text(encoding="utf-8")


# --- (a) the declaration step in qs-setup-task ------------------------------


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_setup_task_carries_the_declaration_step(harness_dir: Path) -> None:
    body = _body(harness_dir, "qs-setup-task")
    assert "Lane declaration" in body
    # Existing-issue path: use-if-complete / ask-only-missing.
    assert "declaration_complete" in body
    assert "exactly the missing axes" in body
    # New-issue path: the labels passthrough and the four options.
    assert "--labels" in body
    assert "harness feature" in body
    # The bright-line trigger (review PC-08): explicit words only.
    assert "explicit lane name" in body


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_setup_lane_question_has_four_options(harness_dir: Path) -> None:
    """QS-473 (AC-15, C14): four options, no "part of an epic?" question, no
    step that writes a ``### Parent epic`` section; ``NEXT_PHASE`` is
    ``diagnose-task`` for ``bug-product`` and ``create-plan`` for the
    three others."""
    body = " ".join(_body(harness_dir, "qs-setup-task").split())
    assert (
        "the 4 options: `bug` / `feature` (product), `harness bug` / "
        "`harness feature` (factory)."
    ) in body
    assert "part of an epic" not in body
    assert "Parent epic" not in body
    assert "epic product" not in body and "epic factory" not in body
    assert "decompose" not in body
    assert "scale" not in body
    assert (
        "Set `NEXT_PHASE = create-plan`, or `NEXT_PHASE = diagnose-task` when "
        "the resolved lane (step 1b) is `bug-product`"
    ) in body
    assert 'e.g. `--labels "kind:bug,target:product"`.' in body


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_setup_task_speed_rule_is_amended(harness_dir: Path) -> None:
    """The old absolute speed rule would contradict the one permitted
    lane question (review planner R2, story task 11)."""
    body = " ".join(_body(harness_dir, "qs-setup-task").split())
    assert "except* the single lane question" in body
    assert "lane/epic" not in body
    assert "The launcher must come within a few seconds" not in body


# --- (b) the lane-read step in the 4 lane-aware orchestrators --------------------------


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
@pytest.mark.parametrize("agent_name", LANE_READ_AGENT_NAMES)
def test_orchestrators_read_their_lane_file(harness_dir: Path, agent_name: str) -> None:
    body = _body(harness_dir, agent_name)
    assert "docs/workflow/lanes/<lane>.md" in body, (
        f"{harness_dir / f'{agent_name}.md'}: missing the lane-read step "
        "(read docs/workflow/lanes/<lane>.md, <lane> from context.py)"
    )
    # Empty-lane fallback for pre-existing worktrees / legacy tasks.
    assert "phase-protocols.md" in body


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
@pytest.mark.parametrize("agent_name", LANE_READ_AGENT_NAMES)
def test_lane_block_is_a_clean_mirrored_paragraph(
    harness_dir: Path, agent_name: str
) -> None:
    """Review-fix #01: the lane-read block must sit between exactly one
    blank line on each side in every copy — some copies had a doubled
    blank above and NO blank below (two rendered paragraphs merged).
    These files are pinned mirrors; whitespace drift is exactly the
    class the parity tests exist to prevent, and the substring pins
    above don't see it."""
    body = _body(harness_dir, agent_name)
    start = body.index("**Lane (QS-332).**")
    assert body[start - 2 : start] == "\n\n", "one blank line before the block"
    assert body[start - 3 : start] != "\n\n\n", "no doubled blank line before"
    tail = body[start:]
    sentinel = LANE_BLOCK_TERMINALS[agent_name]
    assert sentinel in tail, (
        f"{harness_dir / f'{agent_name}.md'}: lane block missing its "
        f"terminal sentence {sentinel!r}"
    )
    end = tail.index(sentinel) + len(sentinel)
    assert tail[end] == "\n", "one blank line after the block"
    assert tail[end : end + 2] != "\n\n", "no doubled blank line after"


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_finish_task_is_deliberately_not_wired(harness_dir: Path) -> None:
    """qs-finish-task has no lane-sensitive behaviour while lanes are
    identical — wiring it now would be a step with no reader (SG2-03).
    A lane PR that diverges finish behaviour adds the wiring then."""
    body = _body(harness_dir, "qs-finish-task")
    assert "docs/workflow/lanes/<lane>.md" not in body


# --- (c) ask-and-backfill in the implement variants -------------------------


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
@pytest.mark.parametrize("agent_name", IMPLEMENT_AGENT_NAMES)
def test_implement_variants_carry_ask_and_backfill(
    harness_dir: Path, agent_name: str
) -> None:
    body = _body(harness_dir, agent_name)
    assert "lane check FAILED" in body, (
        f"{harness_dir / f'{agent_name}.md'}: missing the "
        "ask-and-backfill-on-declaration-FAIL step"
    )
    assert "gh issue edit" in body
    assert "re-run the gate" in body
    # Review-fix #01: the gate's remediation may include `--remove-label`
    # lines and user-chosen substitutions — the step must say "apply the
    # remediation", not "run the exact --add-label command" (which is no
    # longer always the printed shape).
    assert "apply the remediation the gate printed" in body
    assert "run the exact `gh issue edit <N> --add-label ...` command" not in body


# --- (d) the planners' parent and blocker steps -----------------------------


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
@pytest.mark.parametrize("agent_name", ["qs-create-plan", "qs-diagnose-task"])
def test_child_planners_have_no_parent_epic_step(harness_dir: Path, agent_name: str) -> None:
    """QS-473: the parent is a native link (QS-467) — no parent-epic step."""
    body = _body(harness_dir, agent_name)
    assert "parent_epic" not in body
    assert "docs/epics/" not in body


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
@pytest.mark.parametrize("agent_name", ["qs-create-plan", "qs-diagnose-task"])
def test_child_planners_read_the_parent_task(harness_dir: Path, agent_name: str) -> None:
    """QS-467 AC-8 (D16): a child task's planner reads its parent's story, `main` first."""
    step = _step(harness_dir, agent_name, "**Parent task.**")
    for token in (
        "`parent_story`",
        "git fetch origin main",
        "git show origin/main:docs/stories/QS-<parent>.story.md",
        "issue body is the brief",
    ):
        assert token in step, f"{agent_name}: {token!r}"


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
@pytest.mark.parametrize("agent_name", ["qs-create-plan", "qs-diagnose-task"])
def test_planners_stop_on_an_open_blocker(harness_dir: Path, agent_name: str) -> None:
    """QS-467 AC-8 (D11, D17, D18): the links step repairs, reports, or stops before scoping."""
    step = _step(harness_dir, agent_name, "**Links and open blockers.**")
    for token in (
        "`links_state`",
        "`github`",
        "`github-text-stale`",
        "`text`",
        "`unknown`",
        "python scripts/qs/issue_links.py sync --issue {{issue}}",
        "the links are unknown",
        "`open_blockers`",
        "stop before scoping",
        "plan it anyway",
        "`Decisions`",
    ):
        assert token in step, f"{agent_name}: {token!r}"


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_finish_task_has_no_epic_variant(harness_dir: Path) -> None:
    """QS-473 (C8): the epic path of ``finish-task`` is gone, with
    ``cleanup_worktree.py --delete-branch``, its only caller."""
    body = " ".join(_body(harness_dir, "qs-finish-task").split())
    assert "epic" not in body.lower()
    assert "--delete-branch" not in body
    assert "`scale`" not in body

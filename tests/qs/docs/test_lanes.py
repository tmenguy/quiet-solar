"""QS-332: the 6 workflow lanes exist and are identical by construction.

Identity is ENFORCED, divergence is an allowlist (review PC-01/PC-03):
each lane file must be byte-identical to ``phase-protocols.md`` unless
its basename is in ``DIVERGED``. The set is empty at QS-332 merge; each
lane PR's (#335-#340) first act is adding its own file here. This makes
AC-1 machine-verified and closes the 7-copy silent-drift window between
this PR and the last lane PR.

Known, pre-authorized cosmetic cost (review DP2-06): relative links
inside the copies resolve wrong one directory deeper. Do NOT "fix" them
while a lane is in this identity set — that breaks identity; a lane PR
may fix its own file's links when it diverges.
"""

from __future__ import annotations

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
LANES_DIR = REPO_ROOT / "docs" / "workflow" / "lanes"
PHASE_PROTOCOLS = REPO_ROOT / "docs" / "workflow" / "phase-protocols.md"

# Lane name = {kind}-{target} for tasks, epic-{target} for epics — the
# 6 lanes of epic #321.
LANES = (
    "bug-product",
    "bug-factory",
    "feature-product",
    "feature-factory",
    "epic-product",
    "epic-factory",
)

# Lane files allowed to diverge from phase-protocols.md. EMPTY at QS-332
# merge; a lane PR adds its own basename (e.g. "bug-product.md") as its
# first act, then writes its divergence.
DIVERGED: frozenset[str] = frozenset({"bug-product.md", "epic-factory.md"})

# QS-335: required headings / sentinel lines pinned for the diverged
# bug × product lane file. Headings and sentinel lines ONLY — never
# checklist prose, which must stay free to evolve (D2).
BUG_PRODUCT_SENTINELS: tuple[str, ...] = (
    # diverged flow banner
    "setup → diagnose → fix (implement + review loop) → finish",
    # the phase section that replaces create-plan, and (QS-455) the review
    # loop's bug roster — there is no separate verify phase any more
    "## `diagnose-task` (agent: `qs-diagnose-task`)",
    "### Review loop in the bug lane",
    "review_ledger.py start-round --lane bug-product",
    # diagnose contract: checklist section headings (headings, not prose)
    "#### Generic evidence checklist",
    "#### Quiet-solar evidence checklist",
    # root-cause hard rule
    "**Hard rule: no fix plan until",
    # reproduction: demonstrate-when-feasible + fallback
    "**demonstrate when feasible**",
    "Fallback accepted: <reason>",
    # iceberg check
    "**Iceberg check**",
    # bug story template headings
    "### Bug story template",
    "**Symptom** · **Evidence** · **Root cause** · **Repro strategy** ·",
    "**Decisions** (one row per choice",
    # diagnosis roster sentinel
    "`qs-diag-root-cause-skeptic` + `qs-diag-fix-minimalist`",
    # three FINALIZE exits
    "### FINALIZE (three exits, all human-confirmed)",
    # red-test implement protocol (sanctioned ::-form)
    "### Red-test protocol",
    "sanctioned `::`-form (`pytest <file>::<test> -v`)",
    # the bug roster's own reviewer, and its `explained` input
    "`qs-review-regression-proof`",
    "It receives `explained`",
    # QS-472 D7: a bug never splits; its wider work is an `Iceberg:` discovery.
    "an `Iceberg:` discovery",
    "A diagnosis never splits",
)

# QS-340: required headings / sentinel lines pinned for the diverged
# epic × factory lane file (same headings-only discipline as above).
EPIC_FACTORY_SENTINELS: tuple[str, ...] = (
    # diverged flow banner
    "setup → decompose → finish",
    # the three phase sections of the epic flow
    "## `setup-task` (agent: `qs-setup-task`)",
    "## `decompose-epic` (agent: `qs-decompose-epic`)",
    "## `finish-task` (agent: `qs-finish-task`)",
    # the epic doc template and the issue-body conventions
    "### Epic doc template",
    "### Issue-body conventions",
    # the two script-owned FINALIZE writers
    "epic_doc.py land",
    "epic_doc.py sync-issue",
    # just-in-time child filing
    "**File children just in time**",
    # the landing rule
    "never through `create_pr.py`",
    # S2 (fix plan #04): the honest kept-branch re-run hint in finish-task
    "deleted out-of-band while still registered",
)


def test_exactly_the_six_lane_files_exist() -> None:
    assert sorted(p.name for p in LANES_DIR.glob("*.md")) == sorted(
        f"{lane}.md" for lane in LANES
    )


def test_phase_protocols_still_exists() -> None:
    """The source stays in place and stays authoritative until lanes
    diverge (its removal would break the step-5 string pin in
    ``tests/test_quality_gate.py``)."""
    assert PHASE_PROTOCOLS.is_file()


@pytest.mark.parametrize("lane", LANES)
def test_lane_file_is_byte_identical_unless_diverged(lane: str) -> None:
    lane_file = LANES_DIR / f"{lane}.md"
    if lane_file.name in DIVERGED:
        pytest.skip(f"{lane_file.name} has diverged (allowlisted)")
    assert lane_file.read_bytes() == PHASE_PROTOCOLS.read_bytes(), (
        f"docs/workflow/lanes/{lane}.md is not byte-identical to "
        f"phase-protocols.md. Until a lane PR adds it to DIVERGED, every "
        f"lane file is an exact copy — divergence happens one PR per lane "
        f"(#335-#340), whose first act is the allowlist entry."
    )


def test_diverged_entries_are_real_lane_files() -> None:
    """A typo'd allowlist entry would silently skip nothing."""
    assert DIVERGED <= {f"{lane}.md" for lane in LANES}


@pytest.mark.parametrize("sentinel", BUG_PRODUCT_SENTINELS)
def test_bug_product_lane_carries_required_sentinels(sentinel: str) -> None:
    """The diverged bug × product lane pins its headings / sentinel lines.

    Headings and sentinel lines ONLY (AC-1 / D2) — the evidence-checklist
    prose is deliberately NOT pinned so it can evolve.
    """
    text = (LANES_DIR / "bug-product.md").read_text(encoding="utf-8")
    assert sentinel in text, f"bug-product.md missing sentinel: {sentinel!r}"


@pytest.mark.parametrize("sentinel", EPIC_FACTORY_SENTINELS)
def test_epic_factory_lane_carries_required_sentinels(sentinel: str) -> None:
    """The diverged epic × factory lane pins its headings / sentinel lines (QS-340)."""
    text = (LANES_DIR / "epic-factory.md").read_text(encoding="utf-8")
    assert sentinel in text, f"epic-factory.md missing sentinel: {sentinel!r}"


def test_epic_factory_sentinels_avoid_the_banned_phrase() -> None:
    """No sentinel may pin the phrase the desktop-fallback test bans."""
    assert not [s for s in EPIC_FACTORY_SENTINELS if "by necessity" in s]


def test_epic_factory_lane_holds_no_next_step_fence() -> None:
    """The lane file is harness-agnostic prose: the hand-off block lives in
    the ``qs-decompose-epic`` template, never as a ``next_step.py`` fence
    here (a fence would need a per-harness ``--harness`` flag)."""
    text = (LANES_DIR / "epic-factory.md").read_text(encoding="utf-8")
    fences = text.split("```")[1::2]
    assert not [f for f in fences if "next_step.py" in f]

"""Pin the QS-266 interactive plan-mode loop across both harnesses.

QS-266 reshapes ``qs-create-plan`` from a linear pipeline into a
user-driven **mode loop** (DISCUSS / REVIEW / TRIAGE / FINALIZE) and
adds a fifth, diff-aware plan reviewer (``qs-plan-delta-auditor``).

The repo tests agent bodies by **static substring pinning** (see the
sibling ``test_doc_maintenance_parity.py``), not by executing the
personas. Each QS-266 acceptance criterion (AC1–AC6) is therefore a
literal marker that must appear in every harness copy of
``qs-create-plan`` — and AC7 is the existence of the new sub-agent in
both harness directories.

Pattern follows ``test_doc_maintenance_parity.py``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from tests.qs.agents._rendered import agents_dir

REPO_ROOT = Path(__file__).resolve().parents[3]

# Both harnesses to mirror across.
HARNESS_DIRS: tuple[Path, ...] = (
    agents_dir("claude"),
    agents_dir("opencode"),
)

# Markers that pin AC1–AC6 in the body of every ``qs-create-plan`` copy.
# Each entry is a literal substring that the mode-loop rewrite must
# contain. They are byte-aligned across harnesses (the core protocol
# body differs only in frontmatter + the harness-specific spawn/handoff
# and LSP sections — see project-rules.md "Harness sync").
CREATE_PLAN_REQUIRED_MARKERS: tuple[str, ...] = (
    # AC1 — mode loop present.
    "## Modes",
    "DISCUSS",
    "REVIEW",
    "TRIAGE",
    "FINALIZE",
    # AC2 — early persistence rule.
    "committed only at FINALIZE",
    # AC3 — status banner template.
    "[DISCUSS] story vN · changed-since-last-review:",
    "changed-since-last-review",
    # AC4 — three intents.
    "three intents",
    # AC5 — delta-auditor wired (round asymmetry + in-context diff +
    # finding-state model).
    "qs-plan-delta-auditor",
    "in-context diff",
    "open/resolved/rejected",
    # AC6 — advisory finalize.
    "never hard-block",
    "confirm before FINALIZE",
    "ship anyway",
)

# AC2 / AC4 — strings that the rewrite must REMOVE. The old linear
# protocol told the agent to defer writing the story (contradicts early
# persistence, F10) and there are no scoped/quick reviews (F3).
CREATE_PLAN_FORBIDDEN_MARKERS: tuple[str, ...] = (
    "Do NOT write yet",
    "do NOT write the file yet",
    "review scope",
    "quick check",
)

# AC7 — the new diff-aware reviewer exists in both harnesses.
DELTA_AUDITOR_NAME = "qs-plan-delta-auditor"


# AC8 — the three workflow docs must describe the plan reviewers (five
# global lenses + the diff-aware delta auditor), the round asymmetry
# (review-fix #01 should-fix) and, since QS-455, the one code-review loop
# and its stop rule. ``check_doc_drift.py``
# only enforces co-modification (that the docs were *edited* alongside
# the agents), not content, so without these pins a future edit could
# silently drop the round-asymmetry paragraph. Per-doc marker sets
# (each doc phrases it slightly differently — see the doc bodies).
DOC_AC8_MARKERS: dict[str, tuple[str, ...]] = {
    "docs/workflow/overview.md": (
        "qs-plan-delta-auditor",
        "Round 2+",
        "diff-aware",
        "in-context diff",
        # QS-455: five global lenses, and one review loop inside implement.
        "5 global plan reviewers",
        "qs-plan-premise-checker",
        "There is no separate review phase",
        "review_ledger.py",
        # QS-472: the slice auditor joins every create-plan round.
        "qs-plan-slice-auditor",
    ),
    "docs/workflow/adversarial-review.md": (
        "qs-plan-delta-auditor",
        "Round asymmetry",
        "round 2+",
        "diff-aware",
        # QS-455: the five lenses, the loop, the stop rule, the grid, the buckets.
        "five global plan reviewers",
        "### `qs-plan-premise-checker`",
        "## The code-review loop (QS-455)",
        "### Stop rule",
        "The cap is 4 rounds",
        "From round 3 on, only must-fix findings are fixed",
        "`graded` is final, in both directions",
        "### Triage buckets",
        "`Late should-fix`",
        "### CodeRabbit reviews once per PR",
        "review_ledger.py next-round",
        # QS-458: the enriched alignment check.
        "Explain first",
        "[Durable decision]",
        # Review round 2 F-025: DEC-28, DEC-29, DEC-30 have a written home.
        "the waves of the existing rows",
        "the wave after the last planned one",
        "empty or ambiguous",
        # QS-467: a story planner's follow-up is a sub-issue of its task.
        "--parent",
        "issue_links.py add",
        # QS-479: the convergence brakes — the check round, the cap, the harmless level,
        # and the plan review that only changes the document for critical / redesign.
        "A `check` round",
        "only while a `must-fix` is waiting",
        "or a harmless one",
        "`### Notes for the implementer`",
        "replaced by the true one",
        # QS-472: the slice auditor's lens; D16 (a brief is corrected in place) and
        # D17 (a split proposal is the user's) adjust two QS-479 rules.
        "### `qs-plan-slice-auditor`",
        "every round also runs `qs-plan-slice-auditor`",  # review F-011: the intro names it too
        "a brief of the `Split` section",
        "a removal proposal is `redesign`",
        "a split proposal is `discuss`",
    ),
    "docs/workflow/phase-protocols.md": (
        "qs-plan-delta-auditor",
        "round 2+",
        "in-context diff",
        # QS-455: the loop is a step of the implement phase.
        "the **5 global reviewers**",
        "**Review loop** (QS-455",
        "review_ledger.py next-round",
        "alignment check",
        # QS-458: at least one question, and where the explanation pages go.
        "at least one question",
        ".qs/explain/",
        # QS-472: the split check, the slice auditor, the filing, the implement split.
        "qs-plan-slice-auditor",
        "split_task.py",
        "Split before the PR",
    ),
    # QS-458: the two diverged lane files say what a planner may now write.
    # Review round 1 (F-004, F-005, F-013): `Open questions` in both templates,
    # RESUME offers the issues that declare the epic, the held-back mark.
    "docs/workflow/lanes/epic-factory.md": (
        ".qs/explain/",
        "## Open questions",
        "(held back)",
        "declare this epic",
        # Review round 2: F-017 (the parse_parent_epic forms), F-019 (a held-back-only
        # wave does not stall), F-025 (DEC-28 / DEC-29).
        "first non-empty line",
        "that is not `(held back)`",
        "the waves of the existing rows",
        "the wave after the last planned one",
    ),
    "docs/workflow/lanes/bug-product.md": (
        ".qs/explain/",
        "create_issue.py",
        "**Open questions**",
        # Review round 3 F-030.
        "already says \"Supersedes #<N>\"",
        # QS-467 AC-14: the superseding issue is a sub-issue of the bug.
        "--parent",
    ),
}

# QS-458 C-11 / C-12 / C-14: strings the workflow docs must no longer hold.
DOC_FORBIDDEN_MARKERS: dict[str, tuple[str, ...]] = {
    "docs/workflow/overview.md": (),
    "docs/workflow/adversarial-review.md": (
        "3–6 questions",
        "3-6 questions",
        "shuffled",
        # QS-479: sentences the new rules make false.
        "Every fix is followed by a review round",
        "accept (fold in)",
        # Review fixes F-001 (the pinning tests are code) and F-002 (every check round
        # gets the PR description).
        "the tests that pin text, `tests/qs/agents/` and `tests/qs/docs/`",
        "in place of the empty diff",
        # QS-472 D17: a split is the user's call.
        "a removal or split proposal is `redesign`",
        # Review F-011: the delta auditor is no longer "the sixth" reviewer.
        "plus a sixth, diff-aware",
    ),
    "docs/workflow/phase-protocols.md": (
        "3–6 questions",
        "3-6 questions",
        # QS-479: from round 2 on only critical / redesign findings are folded in.
        "Fold accepted findings into the story",
        "consolidate (plus the doc-maintenance audit)",
    ),
    "docs/workflow/lanes/epic-factory.md": (),
    "docs/workflow/lanes/bug-product.md": ("gh issue create",),
}


def _harness_id(p: Path) -> str:
    # Mirror test_doc_maintenance_parity: strip the leading dot so the
    # parametrize id is ``claude`` rather than ``.claude`` (a leading dot
    # is awkward in test-selection filters). Run these via
    # ``python scripts/qs/quality_gate.py --quick tests/qs/agents`` — the
    # single test entry point.
    return p.parent.name.lstrip(".")


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
@pytest.mark.parametrize("marker", CREATE_PLAN_REQUIRED_MARKERS)
def test_create_plan_body_contains_mode_loop_marker(
    harness_dir: Path, marker: str,
) -> None:
    """Every ``qs-create-plan`` copy pins the AC1–AC6 mode-loop markers."""
    path = harness_dir / "qs-create-plan.md"
    assert path.is_file(), f"Missing agent file: {path}"
    body = path.read_text(encoding="utf-8")
    assert marker in body, (
        f"{path}: missing QS-266 mode-loop marker {marker!r}. AC1–AC6 are "
        f"pinned as literal substrings in every harness copy of "
        f"qs-create-plan; the mode-loop rewrite must keep this marker aligned "
        f"across .claude/ and .opencode/."
    )


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
@pytest.mark.parametrize("marker", CREATE_PLAN_FORBIDDEN_MARKERS)
def test_create_plan_body_drops_linear_pipeline_marker(
    harness_dir: Path, marker: str,
) -> None:
    """The linear-pipeline / scoped-review strings are gone (AC2/AC4, F10/F3)."""
    body = (harness_dir / "qs-create-plan.md").read_text(encoding="utf-8")
    assert marker not in body, (
        f"{harness_dir / 'qs-create-plan.md'}: stale string {marker!r} must be "
        f"removed. QS-266 replaces the 'draft in memory, do not write yet' "
        f"linear protocol with early persistence (F10) and cuts scoped / "
        f"quick-check reviews (F3)."
    )


@pytest.mark.parametrize(
    ("doc_rel", "markers"),
    list(DOC_AC8_MARKERS.items()),
    # Explicit id list (one per doc) — a callable ``ids`` is invoked
    # per-arg (doc_rel AND markers), so the markers tuple rendered an
    # empty trailing-dash segment (review-fix #02). The doc path alone
    # is the clean, filterable id.
    ids=list(DOC_AC8_MARKERS.keys()),
)
def test_workflow_docs_describe_reviewers(
    doc_rel: str, markers: tuple[str, ...],
) -> None:
    """AC8 / QS-455 AC-15 — the workflow docs describe the five plan lenses + the
    delta auditor, the round asymmetry, and one code-review loop with its stop rule.

    Content pin (review-fix #01): ``check_doc_drift.py`` enforces only
    that these docs are co-edited with the agents, not what they say.
    These markers fail loudly if the round-asymmetry / delta-auditor
    prose is dropped on a future edit.
    """
    path = REPO_ROOT / doc_rel
    assert path.is_file(), f"Missing workflow doc: {path}"
    body = path.read_text(encoding="utf-8")
    for marker in markers:
        assert marker in body, (
            f"{doc_rel}: missing marker {marker!r} — the doc must keep "
            f"describing the plan reviewers (five global lenses + "
            f"qs-plan-delta-auditor in round 2+) and the one code-review loop."
        )
    flat = " ".join(body.split())  # a stale sentence may wrap across lines
    for stale in DOC_FORBIDDEN_MARKERS.get(doc_rel, ()):
        assert stale not in body and stale not in flat, f"{doc_rel}: stale {stale!r} (QS-458, QS-479)"


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_delta_auditor_exists_in_every_harness(harness_dir: Path) -> None:
    """AC7 — ``qs-plan-delta-auditor`` ships in both harness dirs."""
    path = harness_dir / f"{DELTA_AUDITOR_NAME}.md"
    assert path.is_file(), (
        f"Missing new sub-agent file: {path}. AC7 requires "
        f"qs-plan-delta-auditor in .claude/ and .opencode/ "
        f"(parity enforced by this pinning test, not the drift checker — a "
        f"brand-new single-harness agent is exempt from co-modification)."
    )


# ---------------------------------------------------------------------------
# QS-455 — plan and diagnosis reviewers (C-5, C-13, DEC-7, DEC-8; AC-14)
# ---------------------------------------------------------------------------

PLAN_REVIEWERS: tuple[str, ...] = (
    "qs-plan-critic",
    "qs-plan-concrete-planner",
    "qs-plan-dev-proxy",
    "qs-plan-scope-guardian",
    "qs-plan-premise-checker",
    "qs-plan-delta-auditor",
)
# QS-472: the slice auditor runs in every create-plan round, next to the global
# five — it is not one of them, and `qs-decompose-epic` does not get it.
SLICE_AUDITOR = "qs-plan-slice-auditor"
DIAGNOSIS_REVIEWERS: tuple[str, ...] = ("qs-diag-root-cause-skeptic", "qs-diag-fix-minimalist")
PREMISE_CHECKER = "qs-plan-premise-checker"

# The reviewers that read the repo: read-only on both harnesses.
_READ_ONLY_CLAUDE_TOOLS = {
    "qs-plan-premise-checker": {"Read", "Glob", "Grep", "LSP"},
    "qs-plan-dev-proxy": {"Read", "Glob", "Grep", "LSP"},
    "qs-plan-scope-guardian": {"Read", "Glob", "Grep"},
    "qs-plan-concrete-planner": {"Read", "Glob", "Grep", "LSP"},
    "qs-plan-slice-auditor": {"Read", "Glob", "Grep", "LSP"},
}
_READ_ONLY_BASH = {"*": "ask", "grep *": "allow", "rg *": "allow", "ls *": "allow", "wc *": "allow"}


def _frontmatter(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    return yaml.safe_load(text[4 : text.find("\n---\n", 4)])


def _flat(path: Path) -> str:
    return " ".join(path.read_text(encoding="utf-8").split())


def _alignment_block(flat: str) -> str:
    """QS-458: the text from the alignment-check heading to the advisory gate."""
    start = flat.index("**Alignment check (QS-455)**")
    end = flat.index("**Advisory gate", start)
    block = flat[start:end]
    assert '"skip alignment"' in block, "the alignment block is empty or truncated"
    return block


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
@pytest.mark.parametrize("name", PLAN_REVIEWERS + (SLICE_AUDITOR,) + DIAGNOSIS_REVIEWERS)
def test_plan_reviewer_contract(harness_dir: Path, name: str) -> None:
    """C-13: every plan / diagnosis reviewer has the ``discuss`` category, ranks its
    findings, and may answer "No findings." — none carries a quota."""
    path = harness_dir / f"{name}.md"
    assert path.is_file(), f"Missing reviewer: {path}"
    body = path.read_text(encoding="utf-8")
    flat = _flat(path)
    assert re.search(r"^#### discuss$", body, re.MULTILINE) or "#### discuss" in flat, name
    assert "`discuss`" in flat and "decision for the user" in flat
    assert '"No findings."' in flat and "valid" in flat
    assert "most important finding first" in flat
    assert "You never ask the user yourself" in flat
    for quota in ("at least 5 findings", "Produce at least", "at least five"):
        assert quota not in flat, f"{name}: {quota!r}"
    for cat in ("critical", "redesign", "improve", "clarify"):
        assert f"#### {cat}" in flat, cat


@pytest.mark.parametrize("name", sorted(_READ_ONLY_CLAUDE_TOOLS))
def test_plan_reviewers_that_read_source_are_read_only(name: str) -> None:
    """AC-14: the premise checker, the dev proxy and the scope guardian read the repo
    but cannot change it, on either harness — same grant as the concrete planner."""
    claude = _frontmatter(agents_dir("claude") / f"{name}.md")
    assert {t.strip() for t in claude["tools"].split(",")} == _READ_ONLY_CLAUDE_TOOLS[name]
    opencode = _frontmatter(agents_dir("opencode") / f"{name}.md")
    assert opencode["mode"] == "subagent" and opencode["hidden"] is True
    assert opencode["permission"]["edit"] == "deny"
    assert opencode["permission"]["bash"] == _READ_ONLY_BASH


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_premise_checker_checks_claims_against_the_repo(harness_dir: Path) -> None:
    """C-5: input = plan text + issue body; a finding is a contradicting ``path:line``
    or "no evidence found"."""
    flat = _flat(harness_dir / f"{PREMISE_CHECKER}.md")
    assert "issue body" in flat
    assert "`path:line`" in flat
    assert '"no evidence found"' in flat
    for subject in ("existing code", "tool", "root cause"):
        assert subject in flat, subject


def test_premise_checker_has_a_deep_row() -> None:
    import models  # type: ignore[import-not-found]
    import render_agents  # type: ignore[import-not-found]

    assert PREMISE_CHECKER in render_agents.SUBAGENTS
    assert models.resolve(None, PREMISE_CHECKER) == "deep"
    assert models.resolve("feature-factory", PREMISE_CHECKER) == "deep"


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_dev_proxy_reads_source_and_judges_fit(harness_dir: Path) -> None:
    """DEC-7: the dev proxy is no longer blind, and gains the fit lens."""
    body = (harness_dir / "qs-plan-dev-proxy.md").read_text(encoding="utf-8")
    flat = _flat(harness_dir / "qs-plan-dev-proxy.md")
    for gone in ("No source code access", "NEVER read source code", "never reading actual source"):
        assert gone not in body and gone not in flat, gone
    assert "**Fit**" in flat
    for lens in ("duplicat", "wrong layer", "single source of truth", "`path:line`"):
        assert lens in flat, lens


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_scope_guardian_respects_decisions_and_raises_too_little(harness_dir: Path) -> None:
    flat = _flat(harness_dir / "qs-plan-scope-guardian.md")
    assert "`Decisions`" in flat and "not drift" in flat
    assert "too little" in flat.lower()
    assert "cost" in flat and "benefit" in flat
    assert "NEVER read repo files" not in flat


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_scope_guardian_checks_size(harness_dir: Path) -> None:
    """QS-479 AC-7: the per-item size check, and a removal proposal is ``redesign``.
    QS-472 D17: a split proposal is ``discuss`` — a split is the user's call."""
    flat = _flat(harness_dir / "qs-plan-scope-guardian.md")
    size = flat[flat.index("**Size check**") :][:700]
    assert "no issue requirement and no `Decisions` row stands behind" in size
    for item in ("section", "`Contracts` entry", "acceptance criterion", "task"):
        assert item in size, item
    assert "remove it" in size and "leave as its own issue is a `discuss` finding" in size
    assert "a removal proposal is `redesign`" in flat
    assert "a split proposal is `discuss`" in flat
    assert "usually `improve`" not in flat


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_concrete_planner_walks_the_plan_for_completeness(harness_dir: Path) -> None:
    flat = _flat(harness_dir / "qs-plan-concrete-planner.md")
    assert "**Completeness**" in flat
    assert "`Verified by:`" in flat
    assert "`Contracts`" in flat


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_delta_auditor_names_the_global_five(harness_dir: Path) -> None:
    flat = _flat(harness_dir / "qs-plan-delta-auditor.md")
    assert "global five" in flat
    assert "global four" not in flat


# ---------------------------------------------------------------------------
# QS-455 — the planners' question moments (C-6, D6, DEC-17, DEC-19, DEC-23; AC-13)
# ---------------------------------------------------------------------------

# planner → (what the alignment check is about, the text that commits / lands its document)
PLANNERS: dict[str, tuple[str, str]] = {
    "qs-create-plan": ("plan", 'git commit -m "QS-{{issue}}: create plan"'),
    "qs-diagnose-task": ("diagnosis", 'git commit -m "QS-{{issue}}: diagnose"'),
    "qs-decompose-epic": ("decomposition", "`epic_doc.py land … --dry-run` preflight"),
}
IMPLEMENT_AGENTS: tuple[str, ...] = ("qs-implement-task", "qs-implement-setup-task")
INTERACTIVE_AGENTS: tuple[str, ...] = (*PLANNERS, *IMPLEMENT_AGENTS)
TEXT_FALLBACK = "answered `1A 2B …`"
STORY_HEADINGS: tuple[str, ...] = (
    "Problem",
    "Goal",
    "Decisions",
    "Contracts",
    "Design",
    "Acceptance criteria",
    "Task breakdown",
    "Out of scope",
    "Open questions",
    "Follow-ups",
    "Doc maintenance",
    "Risks",
    "Adversarial Review Notes",
)


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
@pytest.mark.parametrize("name", sorted(PLANNERS))
def test_planners_render_question_moments(harness_dir: Path, name: str) -> None:
    subject, commit_marker = PLANNERS[name]
    flat = _flat(harness_dir / f"{name}.md")

    # Intake gate: asked before drafting, only when something is missing.
    intake = flat[flat.index("**Intake questions (QS-455).**") :][:1200]
    for trigger in ("no code area", 'what "done" looks like', "design fork"):
        assert trigger in intake, trigger
    assert "ask nothing" in intake

    # Both question formats, and the text fallback.
    assert "**Decision format**" in flat and "**Alignment format**" in flat
    assert '"apply every recommended option"' in flat
    assert TEXT_FALLBACK in flat

    # The planner triages the findings itself; only `discuss` goes to the user.
    triage = flat[flat.index("**You triage the findings yourself (QS-455).**") :][:1500]
    for word in ("**accept**", "**reject**", "**defer**", "`Open questions`", "`discuss`"):
        assert word in triage, word
    assert "reopen" in triage
    assert "fix all / skip all / one by one" not in flat

    # DEC-19: one automatic round 2, when round 1 accepted a critical.
    auto = flat[flat.index("**Automatic round 2 (once).**") :][:500]
    assert "`critical`" in auto and "without asking" in auto and "once" in auto

    # The alignment check is the first step of FINALIZE, before the commit / the landing.
    check = flat.index("**Alignment check (QS-455)**")
    block = _alignment_block(flat)
    assert f"about what the {subject} **does**" in block
    finalize = flat.index("### FINALIZE (on confirmed intent)")
    assert finalize < check < flat.index("**Advisory gate")
    assert check < flat.index(commit_marker), commit_marker


# QS-479 C7: where a planner writes the notes of round 2 and later.
_STORY_NOTES = "`### Notes for the implementer` under `## Adversarial Review Notes`"
_EPIC_NOTES = "`### Notes for the child planners` under `## Adversarial review record`"


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
@pytest.mark.parametrize("name", sorted(PLANNERS))
def test_planners_render_round_two_rule(harness_dir: Path, name: str) -> None:
    """QS-479 AC-7: from round 2 on a plan review changes the document only for ``critical``
    and ``redesign`` findings; the rest is a note, with the exceptions of D10 and D17."""
    flat = _flat(harness_dir / f"{name}.md")
    start = flat.index("From round 2 on, only an accepted `critical` or `redesign` finding")
    assert flat.index("**You triage the findings yourself (QS-455).**") < start
    rule = flat[start:][:1300]
    notes, other = (_EPIC_NOTES, _STORY_NOTES) if name == "qs-decompose-epic" else (_STORY_NOTES, _EPIC_NOTES)
    assert notes in rule
    assert other not in flat
    for token in (
        "`resolved (note)`",
        "left out of the list given to the delta-auditor",
        "`Contracts` entry or an acceptance criterion",
        "replaced by the true one",
        "with nothing added",
    ):
        assert token in rule, token
    # The two sentences outside the macro no longer contradict it.
    assert "Fold accepted findings into the" not in flat
    assert "Fold in what the rule above folds" in flat
    auditor = flat[flat.index("**plus `qs-plan-delta-auditor`**") :][:700]
    assert "the notes left out" in auditor


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_delta_auditor_is_not_given_the_notes(harness_dir: Path) -> None:
    flat = _flat(harness_dir / "qs-plan-delta-auditor.md")
    assert "`resolved (note)`" in flat and "not in your list" in flat


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_create_plan_names_the_story_structure(harness_dir: Path) -> None:
    """C-15: the headings whose presence is convergence, and the AC / Contracts shapes."""
    flat = _flat(harness_dir / "qs-create-plan.md")
    structure = flat[flat.index("**Story structure (QS-455).**") :][:1600]
    for heading in STORY_HEADINGS:
        assert f"`{heading}`" in structure, heading
    for shape in ("`AC-<n>`", "`Verified by:`", "`New`", "`Changed`", '"None"'):
        assert shape in structure, shape


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_diagnose_story_adds_decisions(harness_dir: Path) -> None:
    flat = _flat(harness_dir / "qs-diagnose-task.md")
    assert "`Decisions`" in flat
    # QS-458 C-10: the story lists `Follow-ups` when non-empty — pinned on the
    # convergence bullet, not the whole file (the alignment block names it too).
    convergence = flat[flat.index("**Convergence → write the story file.**") : flat.index("**Fix plan.**")]
    assert "`Follow-ups`" in convergence
    # Review round 1 F-004: "not sure yet" lands in `Open questions`.
    assert "`Open questions`" in convergence


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
@pytest.mark.parametrize("name", ["qs-create-plan", "qs-decompose-epic"])
def test_plan_roster_is_five_global_plus_delta(harness_dir: Path, name: str) -> None:
    """DEC-7: round 1 = the 5 global lenses; round 2+ = the same 5 + the delta auditor."""
    flat = _flat(harness_dir / f"{name}.md")
    assert "**5 global reviewers**" in flat
    for reviewer in PLAN_REVIEWERS:
        assert f"`{reviewer}`" in flat, reviewer
    assert "the same 5" in flat
    for stale in ("4 global", "global four", "the same 4", "run the 4 reviewers"):
        assert stale not in flat, stale


def test_question_tool_on_interactive_agents() -> None:
    """C-6 / DEC-23: the three planners and the two implement agents hold the question
    tool on both harnesses; no other agent does — sub-agents never ask."""
    import render_agents  # type: ignore[import-not-found]

    every = render_agents.ORCHESTRATORS | render_agents.SUBAGENTS
    assert set(INTERACTIVE_AGENTS) <= render_agents.ORCHESTRATORS
    for stem in sorted(every):
        claude = _frontmatter(agents_dir("claude") / f"{stem}.md")
        opencode = _frontmatter(agents_dir("opencode") / f"{stem}.md")
        tools = {t.strip() for t in str(claude.get("tools", "")).split(",")}
        has_claude = "AskUserQuestion" in tools
        has_opencode = opencode["permission"].get("question") == "allow"
        assert "question" not in (opencode["permission"].get("bash") or {}), stem
        expected = stem in INTERACTIVE_AGENTS
        assert has_claude is expected, f"{stem}: Claude AskUserQuestion"
        assert has_opencode is expected, f"{stem}: OpenCode question"
        if expected:
            for harness in ("claude", "opencode"):
                assert TEXT_FALLBACK in _flat(agents_dir(harness) / f"{stem}.md"), f"{stem} ({harness})"
    for stem in sorted(render_agents.SUBAGENTS):
        for harness in ("claude", "opencode"):
            body = (agents_dir(harness) / f"{stem}.md").read_text(encoding="utf-8")
            assert "AskUserQuestion" not in body, f"{stem} ({harness})"


# ---------------------------------------------------------------------------
# QS-458 — the enriched alignment check (C-1 … C-15; AC-1 … AC-9)
# ---------------------------------------------------------------------------

STORY_PLANNERS: tuple[str, ...] = ("qs-create-plan", "qs-diagnose-task")
ALIGNMENT_TOKENS: tuple[str, ...] = (
    # C-1 — the three goals.
    "**Shared understanding**",
    "**Course correction**",
    "**Knowledge capture**",
    # C-2 — what to ask.
    "Ask at least one question",
    "general principle",
    # C-3 — level 1.
    "**Explain first**",
    # C-5 — a diverging answer.
    "before amending anything",
    # C-6 — the durable decision.
    "**[Durable decision]**",
    "(durable →",
    # Review round 1: F-008 (what a skip still does), F-012 (any letter case),
    # F-011 (an epic carries no kind), F-003 (the title is single-quoted).
    "no follow-up issue is filed",
    "in any letter case",
    "no `kind:*`",
    "--title '<title>'",
    # Review round 2: F-020 (no duplicate issue), F-023 (the moving position wins).
    "gh issue list --state open",
    "the moving position wins",
    # Review round 3 F-027: only this task's own open follow-up is adopted.
    'whose body opens with "Follow-up of QS-<N>"',
)


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
@pytest.mark.parametrize("name", sorted(PLANNERS))
def test_alignment_block_tokens(harness_dir: Path, name: str) -> None:
    """AC-1 / AC-2: goals, what to ask, Explain first, divergence, durable flag."""
    block = _alignment_block(_flat(harness_dir / f"{name}.md"))
    for token in ALIGNMENT_TOKENS:
        assert token in block, f"{name}: {token!r}"
    for stale in ("3–6", "3-6", "nothing is filed", '--title "<title>"'):
        assert stale not in block, f"{name}: {stale!r}"


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
@pytest.mark.parametrize("name", sorted(PLANNERS))
def test_alignment_follow_up_destination(harness_dir: Path, name: str) -> None:
    """AC-3 (C-7, C-15): a follow-up is offered as an issue; where it is recorded."""
    block = _alignment_block(_flat(harness_dir / f"{name}.md"))
    for token in ("python scripts/qs/create_issue.py", '"not yet"', "`Refs #<N>`", "### Parent epic"):
        assert token in block, f"{name}: {token!r}"
    if name in STORY_PLANNERS:
        assert "`Follow-ups`" in block, name
        # Review round 1 F-006 / F-005: attach only to a real epic; RESUME offers it.
        assert "`parent_epic_doc`" in block, name
        assert "offers to add it" in block, name
    else:
        assert "not filed" in block, name
        # Review round 1 F-013 / F-007 / F-008.
        assert "(held back)" in block, name
        assert "the waves of the existing rows" in block, name
        assert "the wave after the last planned one" in block, name
        # Review round 2 F-018: a skip on a document with no `wave` column.
        assert "appended without a wave" in block, name


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_plan_durable_routing_asks_an_unclear_target(harness_dir: Path) -> None:
    """Review round 1 F-009: an empty or ambiguous target is asked before routing."""
    block = _alignment_block(_flat(harness_dir / "qs-create-plan.md"))
    assert "empty or ambiguous" in block


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_epic_resume_offers_issues_that_declare_the_epic(harness_dir: Path) -> None:
    """Review round 1 F-005: RESUME lists open issues declaring the epic, missing from the table."""
    flat = _flat(harness_dir / "qs-decompose-epic.md")
    resume = flat[flat.index("### RESUME (re-entry") : flat.index("### FINALIZE (on confirmed intent)")]
    assert "gh issue list" in resume
    assert "### Parent epic" in resume
    assert "(held back)" in resume
    # Review round 2 F-017: the forms `targets.parse_parent_epic` reads.
    assert "first non-empty line" in resume
    assert "QS-#<N>" in resume


@pytest.mark.parametrize("name", sorted(PLANNERS))
def test_level_two_explanation_per_harness(name: str) -> None:
    """AC-4 (C-4, C-13): the HTML page on Claude only, and Claude's hard rules name its directory."""
    claude = _flat(agents_dir("claude") / f"{name}.md")
    block = _alignment_block(claude)
    assert "interactive HTML page" in block
    assert ".qs/explain/QS-{{issue}}-<slug>.html" in block
    assert ".qs/explain/" in claude[claude.index("## Hard rules") :]
    opencode = _alignment_block(_flat(agents_dir("opencode") / f"{name}.md"))
    assert "HTML" not in opencode
    assert ".qs/explain/" not in opencode


def test_artifact_tool_on_claude_planners_only() -> None:
    """AC-5 (C-8): the three planners hold `Artifact` on Claude; no other agent does,
    and no OpenCode permission names it."""
    import render_agents  # type: ignore[import-not-found]

    for stem in sorted(render_agents.ORCHESTRATORS | render_agents.SUBAGENTS):
        claude = _frontmatter(agents_dir("claude") / f"{stem}.md")
        tools = {t.strip() for t in str(claude.get("tools", "")).split(",")}
        assert ("Artifact" in tools) is (stem in PLANNERS), stem
        permission = _frontmatter(agents_dir("opencode") / f"{stem}.md")["permission"]
        keys = list(permission) + list(permission.get("bash") or {})
        assert not [k for k in keys if "artifact" in k.lower()], stem


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
@pytest.mark.parametrize("name", sorted(PLANNERS))
def test_alignment_format_names_a_neutral_order(harness_dir: Path, name: str) -> None:
    """AC-7 (C-12): a neutral ordering rule, no "shuffled", the 4-per-call cap is a tool limit."""
    flat = _flat(harness_dir / f"{name}.md")
    for token in (
        "does not depend on which one",
        "a limit of the tool, not a target",
        "**Decision format**",
        "**Alignment format**",
    ):
        assert token in flat, f"{name}: {token!r}"
    assert "shuffled" not in flat, name


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
@pytest.mark.parametrize("name", INTERACTIVE_AGENTS)
def test_ask_format_bullet_holds_the_neutral_order(harness_dir: Path, name: str) -> None:
    """Review round 1 F-015 (C-12): pinned on the "Alignment format" bullet itself."""
    flat = _flat(harness_dir / f"{name}.md")
    start = flat.index("**Alignment format**")
    bullet = flat[start : flat.index("Never ask what", start)]
    assert "does not depend on which one" in bullet
    assert "Explain first" not in bullet


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_iceberg_check_files_through_create_issue(harness_dir: Path) -> None:
    """AC-9 (C-14): the Iceberg check files its issue with create_issue.py."""
    flat = _flat(harness_dir / "qs-diagnose-task.md")
    iceberg = flat[flat.index("**Iceberg check.**") : flat.index("**Doc-maintenance sub-step.**")]
    assert "python scripts/qs/create_issue.py" in iceberg
    assert "gh issue create" not in iceberg
    # Review round 2 F-022: the back-link is never read as a parent epic.
    assert "never `Refs #<N>`" in iceberg
    # Review round 3 F-030: a re-run adopts the superseding issue it already filed.
    assert "gh issue list --state open" in iceberg
    assert "adopt" in iceberg
    # Review round 4 F-037: keyed on the body marker, not on a title a re-run may reword.
    assert '"\\"Supersedes #<N>\\" in:body"' in iceberg
    assert "in:title" not in iceberg
    # Review round 5 F-039: several matches → the oldest is adopted.
    assert "adopt the oldest" in iceberg
    # QS-467 AC-14 (D13): the superseding issue is a sub-issue of the bug.
    assert "--parent {{issue}}" in iceberg
    assert "issue_links.py add --issue" in iceberg
    assert "never re-parent" in iceberg
    assert "retry once" in iceberg
    assert "exit 3" in iceberg


@pytest.mark.parametrize("name", STORY_PLANNERS)
def test_story_planners_may_list_issues_on_opencode(name: str) -> None:
    """Review round 2 F-020: the duplicate search before filing a follow-up needs no prompt."""
    bash = _frontmatter(agents_dir("opencode") / f"{name}.md")["permission"]["bash"]
    assert bash.get("gh issue list *") == "allow", name


# QS-467: the search tokens the issue offer keeps for all three planners.
_SEARCH_TOKENS = ("gh issue list --state open", 'whose body opens with "Follow-up of QS-<N>"', "--title '<title>'")


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
@pytest.mark.parametrize("name", STORY_PLANNERS)
def test_follow_up_is_filed_as_a_sub_issue(harness_dir: Path, name: str) -> None:
    """QS-467 AC-8: a story planner's follow-up is a sub-issue of its task, with a self-contained body."""
    block = _alignment_block(_flat(harness_dir / f"{name}.md"))
    for token in (
        "--parent {{issue}}",
        "sub-issue of #{{issue}}",
        "issue_links.py add --issue",
        "## Why this exists",
        "## Scope",
        "## Done when",
        "never re-parents",
        "--blocked-by",
        *_SEARCH_TOKENS,
    ):
        assert token in block, f"{name}: {token!r}"


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
def test_epic_issue_offer_gets_no_parent(harness_dir: Path) -> None:
    """QS-467 AC-8: the epic agent's issue offer is left as it was until the last slice."""
    block = _alignment_block(_flat(harness_dir / "qs-decompose-epic.md"))
    for absent in ("--parent", "issue_links.py", "## Why this exists"):
        assert absent not in block, absent
    for token in _SEARCH_TOKENS:
        assert token in block, token


@pytest.mark.parametrize("name", STORY_PLANNERS)
def test_story_planners_may_read_main_without_a_prompt(name: str) -> None:
    """QS-467 AC-10 (D20): the Parent task step reads the parent's story from `main`."""
    bash = _frontmatter(agents_dir("opencode") / f"{name}.md")["permission"]["bash"]
    assert bash.get("git show *") == "allow", name


@pytest.mark.parametrize("harness_dir", HARNESS_DIRS, ids=_harness_id)
@pytest.mark.parametrize("name", sorted(PLANNERS))
def test_no_one_line_heredoc(harness_dir: Path, name: str) -> None:
    """Review round 1 F-002: a heredoc delimiter is never shown inline (it never terminates)."""
    assert "QS_BODY)" not in _flat(harness_dir / f"{name}.md"), name

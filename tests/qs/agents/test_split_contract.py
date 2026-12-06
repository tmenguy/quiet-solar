"""Pin the rendered text of the task split (QS-472), on both harnesses.

A planner facing an oversized feature proposes a split; on the user's yes
it narrows the story to slice 1, writes a ``Split`` section, and
``scripts/qs/split_task.py`` files the later slices. The implement agents
can do the same before their PR opens; a bug never splits.

The agents are tested by static substring pins on the **unbound** render
(see ``_rendered.py``). Each token is checked inside its own window, on
whitespace-flattened text, so a token that already stands elsewhere in
the prompt cannot satisfy a pin.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests.qs.agents._rendered import agents_dir

HARNESSES = ("claude", "opencode")
IMPLEMENT = ("qs-implement-task", "qs-implement-setup-task")
SLICE_AUDITOR = "qs-plan-slice-auditor"

# C5 — `split_criterion()`: D1, D13 and the bug rule (D7).
CRITERION_TOKENS = (
    "smallest perimeter that is self-sufficient",
    "functional",
    "technical",
    "at least two",
    "signal",
    "only works together",
    "within that target",
    "a bug never splits",
    "Iceberg issue",
    "`kind:feature`",
    "the bug's own `target`",
    "`scale:task`",
    "sub-issue of the bug",
)
# C5 — what every filing step says, whatever the phase.
FILING_TOKENS = (
    "python scripts/qs/split_task.py --issue {{issue}}",
    "never its exit code alone",
    "number of every slice",
    "`retitle` is `updated` or `unchanged`",
    "QS-{{issue}} — <slice 1 title>",
    "**0**",
    "**3**",
    "re-run once",
    "**1** or **2**",
    "`started`",
    "`false`",
    "`true`, `null` or missing",
    "cleanup procedure",
    "docs/workflow/project-rules.md",
    "python scripts/qs/context.py",
    "`title`",
    "a brief is not a plan",
    "`Follow-ups handed over:`",
    "may drop it freely",
)


def _flat(harness: str, name: str) -> str:
    return " ".join((agents_dir(harness) / f"{name}.md").read_text(encoding="utf-8").split())


def _raw(harness: str, name: str) -> str:
    return (agents_dir(harness) / f"{name}.md").read_text(encoding="utf-8")


def _between(text: str, start: str, end: str) -> str:
    begin = text.index(start)
    return text[begin : text.index(end, begin)]


def _frontmatter(harness: str, name: str) -> dict:
    text = _raw(harness, name)
    return yaml.safe_load(text[4 : text.find("\n---\n", 4)])


# ---------------------------------------------------------------------------
# AC-7 — `qs-create-plan`
# ---------------------------------------------------------------------------


def _split_check(harness: str) -> str:
    flat = _flat(harness, "qs-create-plan")
    return _between(flat, "**Split check (QS-472).**", "**Convergence → write the story file.**")


def _file_the_split(harness: str) -> str:
    flat = _flat(harness, "qs-create-plan")
    return _between(flat, "**File the split (QS-472).**", "Determine `NEXT_PHASE` (below)")


@pytest.mark.parametrize("harness", HARNESSES)
def test_create_plan_captures_kind_and_target(harness: str) -> None:
    flat = _flat(harness, "qs-create-plan")
    capture = flat[flat.index("You'll get:") :][:200]
    assert "`kind`" in capture and "`target`" in capture


@pytest.mark.parametrize("harness", HARNESSES)
def test_create_plan_split_check_holds_the_criterion(harness: str) -> None:
    check = _split_check(harness)
    for token in CRITERION_TOKENS:
        assert token in check, token


@pytest.mark.parametrize("harness", HARNESSES)
def test_create_plan_split_check_says_when_and_who_decides(harness: str) -> None:
    """D2: before the story is first written, again on growth; the user's yes; "keep as one task"."""
    check = _split_check(harness)
    for token in (
        "before the story is first written",
        "each time the scope grows",
        "an answer integrated at the alignment check",
        "an accepted review finding",
        "a `discuss` finding of the slice auditor",
        "You propose, the user decides",
        "nothing is split without their yes",
        '"keep as one task"',
        "perimeters that were considered",
        "a perimeter outside that list appears",
    ):
        assert token in check, token


@pytest.mark.parametrize("harness", HARNESSES)
def test_create_plan_split_check_holds_the_proposal(harness: str) -> None:
    check = _split_check(harness)
    for token in (
        "python scripts/qs/split_task.py --issue {{issue}} --handover",
        "`handed_over`",
        "`follow_ups`",
        "the user picks",
        "`Follow-ups handed over:",
        '"split as proposed" (recommended)',
        '"adjust the cut"',
        "| Slice | Issue | Delivers | Blocked by |",
        "(to file)",
        "`### Brief of slice <k> — <title>`",
        "`#### Why this exists`, `#### Scope`, `#### Done when`",
        "is an id",
        'The issue was opened as "<original title>".',
        "a brief is not a plan",
        "python scripts/qs/split_task.py --issue {{issue}} --check",
        "may drop it freely",
    ):
        assert token in check, token


@pytest.mark.parametrize("harness", HARNESSES)
def test_create_plan_bug_keeps_the_fix_and_offers_the_iceberg(harness: str) -> None:
    """C6, bug × factory: no split check; the surplus is a `Follow-ups` entry, offered at FINALIZE."""
    check = _split_check(harness)
    bug = check[check.index("`kind` is `bug`") :][:500]
    assert "skip" in bug
    assert "minimal fix" in bug
    assert "`Follow-ups` entry" in bug
    assert "issue offer" in bug and "FINALIZE" in bug


@pytest.mark.parametrize("harness", HARNESSES)
def test_create_plan_story_structure_names_split(harness: str) -> None:
    flat = _flat(harness, "qs-create-plan")
    structure = flat[flat.index("**Story structure (QS-455).**") :][:1600]
    assert "`Split` when the task was split" in structure


@pytest.mark.parametrize("harness", HARNESSES)
def test_create_plan_review_records_the_split_hash(harness: str) -> None:
    review = _between(_flat(harness, "qs-create-plan"), "### REVIEW", "### TRIAGE")
    record = review[review.index("**Split hash (QS-472).**") :][:500]
    assert "python scripts/qs/split_task.py --issue {{issue}} --check" in record
    assert "`split_hash: <h>`" in record
    assert "`Adversarial Review Notes`" in record
    assert "records nothing" in record


@pytest.mark.parametrize("harness", HARNESSES)
def test_create_plan_gate_compares_the_split_hash(harness: str) -> None:
    flat = _flat(harness, "qs-create-plan")
    gate = _between(flat, "**Advisory gate", "**File the split (QS-472).**")
    line = gate[gate.index("`Split` section") :][:600]
    assert "python scripts/qs/split_task.py --issue {{issue}} --check" in line
    assert "`split_hash`" in line
    assert "the split changed since the last review" in line
    assert "recorded none" in line
    assert "ship anyway" in line


@pytest.mark.parametrize("harness", HARNESSES)
def test_create_plan_keeps_the_bold_anchors_in_finalize(harness: str) -> None:
    """Other tests locate the alignment check and the advisory gate by their first bold occurrence."""
    flat = _flat(harness, "qs-create-plan")
    before = flat[: flat.index("### FINALIZE")]
    assert "**Advisory gate" not in before
    assert "**Alignment check (QS-455)**" not in before
    assert flat.count("**Advisory gate") == 1


@pytest.mark.parametrize("harness", HARNESSES)
def test_create_plan_files_the_split_between_the_gate_and_next_phase(harness: str) -> None:
    flat = _flat(harness, "qs-create-plan")
    order = [
        flat.index("**Advisory gate"),
        flat.index("**File the split (QS-472).**"),
        flat.index("Determine `NEXT_PHASE` (below)"),
    ]
    assert order == sorted(order)
    filing = _file_the_split(harness)
    for token in FILING_TOKENS:
        assert token in filing, token
    for token in ("has a `Split` section", "stop FINALIZE", "Nothing is committed", '"keep as one task" row'):
        assert token in filing, token
    # The implement-only steps stay out of the planner.
    for token in ("green point", "narrow to slice 1 (split)", "git checkout HEAD"):
        assert token not in flat, token


# ---------------------------------------------------------------------------
# AC-8 — the create-plan roster
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("harness", HARNESSES)
def test_create_plan_review_names_the_slice_auditor(harness: str) -> None:
    review = _between(_flat(harness, "qs-create-plan"), "### REVIEW", "### TRIAGE")
    round_1 = _between(review, "**Round 1:**", "**Round 2+:**")
    round_2 = _between(review, "**Round 2+:**", "Pass each global reviewer")
    artifact = _between(review, "Pass each global reviewer", "**Split hash (QS-472).**")
    assert "**5 global reviewers**" in round_1 and f"`{SLICE_AUDITOR}`" in round_1
    assert "the same 5" in round_2 and f"`{SLICE_AUDITOR}`" in round_2
    assert "**plus `qs-plan-delta-auditor`**" in round_2
    entry = artifact[artifact.index(f"`{SLICE_AUDITOR}`") :][:200]
    assert "plan + the issue body + `kind` and `target`" in entry
    assert "it reads the code itself" in entry


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize("name", ["qs-decompose-epic", "qs-diagnose-task"])
def test_other_planners_do_not_get_the_slice_auditor(harness: str, name: str) -> None:
    assert SLICE_AUDITOR not in _flat(harness, name)


# ---------------------------------------------------------------------------
# AC-9 — `qs-plan-slice-auditor`
# ---------------------------------------------------------------------------


def test_slice_auditor_is_registered_as_a_deep_sub_agent() -> None:
    import models  # type: ignore[import-not-found]
    import render_agents  # type: ignore[import-not-found]

    assert SLICE_AUDITOR in render_agents.SUBAGENTS
    assert models.resolve(None, SLICE_AUDITOR) == "deep"
    assert models.resolve("feature-factory", SLICE_AUDITOR) == "deep"


@pytest.mark.parametrize("harness", HARNESSES)
def test_slice_auditor_frontmatter(harness: str) -> None:
    front = _frontmatter(harness, SLICE_AUDITOR)
    for caller in ("qs-create-plan", "qs-implement-task", "qs-implement-setup-task"):
        assert caller in front["description"], caller
    if harness == "claude":
        assert {tool.strip() for tool in front["tools"].split(",")} == {"Read", "Glob", "Grep", "LSP"}
    else:
        assert front["mode"] == "subagent" and front["hidden"] is True
        assert front["permission"]["edit"] == "deny"


@pytest.mark.parametrize("harness", HARNESSES)
def test_slice_auditor_body(harness: str) -> None:
    flat = _flat(harness, SLICE_AUDITOR)
    for token in CRITERION_TOKENS:
        assert token in flat, token
    for token in (
        # Its input.
        "the issue body",
        "`kind`",
        "`target`",
        # The three modes.
        "**Feature, without a `Split` section.**",
        "**Feature, with a `Split` section.**",
        "**Bug.**",
        # Both lenses.
        "**Scope**",
        "**Dependencies**",
        "`path:line`",
        # A user's decision is honoured.
        '"keep as one task"',
        "do not raise it again",
        # The implement split keeps code that ships alone (D10).
        "is not a scope finding",
        # The shared finding rules.
        "most important finding first",
        "You never ask the user yourself",
    ):
        assert token in flat, token
    assert "AskUserQuestion" not in flat
    assert "split_task.py" not in flat  # it audits the story, it files nothing


# ---------------------------------------------------------------------------
# AC-10 — the implement agents
# ---------------------------------------------------------------------------


def _split_before_pr(harness: str, name: str) -> str:
    raw = _raw(harness, name)
    return _between(raw, "**Split before the PR (QS-472).**", "\n### 3.")


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize("name", IMPLEMENT)
def test_implement_captures_kind_and_target(harness: str, name: str) -> None:
    flat = _flat(harness, name)
    capture = flat[flat.index("Capture `issue`") :][:200]
    assert "`kind`" in capture and "`target`" in capture


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize("name", IMPLEMENT)
def test_implement_split_before_the_pr(harness: str, name: str) -> None:
    raw = _split_before_pr(harness, name)
    split = " ".join(raw.split())
    for token in (*CRITERION_TOKENS, *FILING_TOKENS):
        assert token in split, token
    for token in (
        # When, and who decides.
        "before the PR opens",
        "never on `kind:bug`",
        "the user decides",
        # The green point and the commit S.
        "green point",
        "QS-{{issue}}: green point before split",
        "`git status --porcelain` must print nothing",
        "No push",
        # The proposal.
        "python scripts/qs/split_task.py --issue {{issue}} --handover",
        "right after slice 1",
        "with its ACs and contracts",
        # The narrowed story.
        "python scripts/qs/split_task.py --issue {{issue}} --check",
        "by SHA and subject",
        "the removed paths",
        "split during implementation",
        # The audit, before anything is filed.
        "`qs-plan-slice-auditor`",
        "gh issue view {{issue}} --json body",
        "`kind` and `target`",
        "is not a scope finding",
        # Dropping the split.
        "restore every path changed since S",
        "git checkout HEAD --",
        # The removal, the gates, the commit.
        "`check_doc_drift.py`",
        "before each local commit",
        "the implementation's `git add` line",
        "QS-{{issue}}: narrow to slice 1 (split)",
        # Once the PR is open there is no split.
        "Once the PR is open there is no split",
    ):
        assert token in split, token
    # The order of the steps: S, ask, narrow, check, audit, remove, file, title, commit.
    steps = [
        split.index(token)
        for token in (
            "QS-{{issue}}: green point before split",
            "--handover",
            "--check",
            "`qs-plan-slice-auditor`",
            "Remove the code that leaves slice 1",
            "**File.**",
            "QS-{{issue}}: narrow to slice 1 (split)",
        )
    ]
    assert steps == sorted(steps)
    # No command of its own stages files, and no heading cuts step 2.
    lines = raw.splitlines()
    assert [line for line in lines if line.strip().startswith("git add ")] == []
    assert [line for line in lines if line.startswith("#")] == []


# ---------------------------------------------------------------------------
# AC-11 — a bug never splits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("harness", HARNESSES)
def test_diagnosis_never_splits(harness: str) -> None:
    flat = _flat(harness, "qs-diagnose-task")
    fix_plan = _between(flat, "**Fix plan.**", "**Iceberg check.**")
    assert (
        "A diagnosis never splits: the fix is minimal. Wider work is a task-size Iceberg, "
        "labelled `kind:feature`, which its own planner may split."
    ) in fix_plan
    assert "split_task.py" not in flat


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize("name", IMPLEMENT)
def test_a_wider_cause_in_a_bug_lane_is_an_iceberg_discovery(harness: str, name: str) -> None:
    flat = _flat(harness, name)
    assert "Iceberg escalation" not in flat
    assert flat.count("**Discoveries (QS-471).**") == 2  # step 2, and the loop's `fix-then-review`
    for start in (flat.index("**Discoveries (QS-471).**"), flat.rindex("**Discoveries (QS-471).**")):
        discovery = flat[start:][:1700]
        rule = discovery[discovery.index("In a bug lane") :][:400]
        assert "`kind` is `bug`" in rule
        assert "`Iceberg: <the wider work>`" in rule
        assert "a bug never splits" in rule
        assert "`kind:feature`" in rule


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize("name", IMPLEMENT)
def test_follow_up_offer_keeps_an_iceberg_apart(harness: str, name: str) -> None:
    flat = _flat(harness, name)
    offer = _between(flat, "2. **Offer the follow-ups**", "3. **File** every `pending` record")
    grouping = _between(offer, "2. **Pre-sort", "3. **Print the drafts**")
    labels = _between(offer, "3. **Print the drafts**", "4. Ask **one** question")
    question = _between(offer, "4. Ask **one** question", "5. Record every answer")
    # Step 2.2 — never grouped, after the grouping rule.
    assert grouping.index("they are separate issues") < grouping.index("An `Iceberg:` discovery")
    assert "is never grouped with another item" in grouping
    # Step 2.3 — its labels, after the labels rule.
    rule = labels[labels.index("by where the work lands") :][:400]
    assert "An `Iceberg:` discovery is the exception" in rule
    assert "`kind:feature`" in rule and "the bug's own `target`" in rule
    # Step 2.4 — a regroup that takes one in is refused.
    refused = question[question.index("counts as reopening it") :][:300]
    assert "A regroup that includes an `Iceberg:` item is refused too" in refused


# ---------------------------------------------------------------------------
# After the plan — coordination with QS-479 (the user's two decisions)
# ---------------------------------------------------------------------------

_ROUND_TWO = "From round 2 on, only an accepted `critical` or `redesign` finding"
_BRIEF_EXCEPTION = "a `clarify` finding on a brief of the `Split` section corrects that brief"


@pytest.mark.parametrize("harness", HARNESSES)
def test_a_clarify_on_a_brief_is_corrected_in_place(harness: str) -> None:
    """D16: a brief is filed verbatim as an issue, so from round 2 on it is corrected, not noted."""
    flat = _flat(harness, "qs-create-plan")
    rule = flat[flat.index(_ROUND_TWO) :][:1500]
    assert "Three exceptions are corrected in place" in rule
    assert _BRIEF_EXCEPTION in rule
    assert "filed as it stands" in rule


@pytest.mark.parametrize("harness", HARNESSES)
@pytest.mark.parametrize("name", ["qs-decompose-epic", "qs-diagnose-task"])
def test_planners_without_a_split_keep_two_exceptions(harness: str, name: str) -> None:
    flat = _flat(harness, name)
    rule = flat[flat.index(_ROUND_TWO) :][:1500]
    assert "Two exceptions are corrected in place" in rule
    assert "`Split` section" not in flat


@pytest.mark.parametrize("harness", HARNESSES)
def test_scope_guardian_sends_a_split_to_the_user(harness: str) -> None:
    """D17: the scope guardian proposes a removal (`redesign`); a split is the user's (`discuss`)."""
    flat = _flat(harness, "qs-plan-scope-guardian")
    size = flat[flat.index("**Size check**") :][:800]
    assert "propose to remove it" in size
    assert "a `discuss` finding" in size and "split" in size
    assert "a removal proposal is `redesign`" in flat
    assert "a split proposal is `discuss`" in flat
    assert "a removal or split proposal is `redesign`" not in flat
    assert "split it into its own issue" not in flat

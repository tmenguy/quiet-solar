"""Every reviewer reports real consequences only, and a plan stops at what it holds (QS-560).

``finding_rule()`` and ``plan_holds()`` of ``_macros.md.j2`` are rendered
in the same words wherever they apply; the review doc states the rule once.
"""

from __future__ import annotations

from tests.qs.agents._rendered import REPO_ROOT, agents_dir, collapsed, section

REVIEWERS = frozenset(
    {
        "qs-plan-critic",
        "qs-plan-concrete-planner",
        "qs-plan-dev-proxy",
        "qs-plan-scope-guardian",
        "qs-plan-premise-checker",
        "qs-plan-slice-auditor",
        "qs-plan-delta-auditor",
        "qs-diag-root-cause-skeptic",
        "qs-diag-fix-minimalist",
        "qs-review-blind-hunter",
        "qs-review-correctness-hunter",
        "qs-review-edge-case-hunter",
        "qs-review-fit-auditor",
        "qs-review-acceptance-auditor",
        "qs-review-regression-proof",
        "qs-review-finding-verifier",
    }
)
_REVIEWER_PREFIXES = ("qs-plan-", "qs-diag-", "qs-review-")

FINDING_RULE = collapsed(
    """**Real consequences only.** A finding states its consequence: what
    behaviour breaks, and for whom. Its scenario is one that a real
    input, file, user or run of the project reaches, not one that can
    only be constructed. A finding against a written rule, a
    `Contracts` entry or an acceptance criterion states that breach as
    its consequence: it is not hypothetical. A case that no real use
    reaches is hypothetical: name it in one line at most, its title
    starting `Hypothetical:`, in the lowest category — `clarify` in a
    plan review, `nice-to-have` in a code review — or leave it out; a
    reviewer that reports no `nice-to-have` leaves it out. The planner
    rejects a hypothetical finding, with the reason "hypothetical"; the
    finding verifier grades it `nice-to-have`."""
)
PLAN_HOLDS = collapsed(
    """**What a plan holds.** The problem, the decisions, the contracts,
    the acceptance criteria with their `Verified by:`, the tasks and the
    files they touch. Not how each function is written — a helper's
    name, an import form, a test's internals: the code and its review
    settle those."""
)
DO_NOT_ASK_FOR_MORE = "Do not ask for more: a finding about how a function is written is not one."


def _agents() -> dict[str, str]:
    return {path.stem: collapsed(path.read_text(encoding="utf-8")) for path in sorted(agents_dir().glob("*.md"))}


def test_every_reviewer_carries_the_finding_rule() -> None:
    """AC-5: the 16 reviewers, and only they, carry the rule in the same words."""
    agents = _agents()
    named = {stem for stem in agents if stem.startswith(_REVIEWER_PREFIXES)}
    assert named == REVIEWERS
    carriers = {stem for stem, text in agents.items() if FINDING_RULE in text}
    assert carriers == REVIEWERS
    for stem in REVIEWERS:
        assert agents[stem].count("**Real consequences only.**") == 1, stem


def test_the_verifier_grades_a_hypothetical_finding() -> None:
    """AC-6: a hypothetical finding is graded down, not refuted, after the fit-auditor rules of step 3."""
    text = (agents_dir() / "qs-review-finding-verifier.md").read_text(encoding="utf-8")
    verdicts = collapsed(section(text, "2. **Verdicts.**", "3. **Grade.**"))
    assert "| `Rule:` |" in verdicts
    assert "| `Deeper fix:` |" in verdicts
    grade = collapsed(section(text, "3. **Grade.**", "4. **Decisions for the user.**"))
    assert grade.index("**Real consequences only.**") < grade.index("Three more rules")
    hypothetical = grade[grade.index("Three more rules") :]
    hypothetical = hypothetical[hypothetical.index("is outside what the story delivers") :]
    for fragment in (
        "no real use reaches",
        "`reproduces_when: null`",
        "graded `nice-to-have`",
        "is not `REFUTED`",
        "no `grave_if_true`",
        "its `note` starts with `Hypothetical:`",
        "keeps its own rules",
    ):
        assert fragment in hypothetical, fragment


def test_what_a_plan_holds() -> None:
    """AC-7: the planner and the concrete planner say what a plan holds; a planner's call is a marked row."""
    agents = _agents()
    for stem in ("qs-create-plan", "qs-plan-concrete-planner"):
        assert PLAN_HOLDS in agents[stem], stem
    assert DO_NOT_ASK_FOR_MORE in agents["qs-plan-concrete-planner"]
    assert agents["qs-plan-concrete-planner"].index(PLAN_HOLDS) < agents["qs-plan-concrete-planner"].index(
        DO_NOT_ASK_FOR_MORE
    )
    for stem in ("qs-create-plan", "qs-diagnose-task"):
        assert "or a fork the planner settled, marked `(planner's call)`" in agents[stem], stem


def test_the_review_doc_states_the_rules_once() -> None:
    """AC-8: the review doc states the finding rule once; the replaced sentences are gone."""
    review = collapsed((REPO_ROOT / "docs" / "workflow" / "adversarial-review.md").read_text(encoding="utf-8"))
    assert review.count("A finding states its consequence: what behaviour breaks, and for whom.") == 1
    assert "a `nice-to-have` that carries a question is still asked" not in review
    assert "a story changed since its last review" not in review
    protocols = collapsed((REPO_ROOT / "docs" / "workflow" / "phase-protocols.md").read_text(encoding="utf-8"))
    assert "if the plan changed since the last review" not in protocols


def test_the_verifier_sees_the_users_rejection_past_a_default_skip() -> None:
    """Review F-005: a re-raise that triage skipped by default keeps the user's earlier rejection.

    ``review_ledger._resolve`` treats a re-raise of such a finding as a flip-flop; the verifier, which
    proposes the relation, reads the same `history` — whatever the region, since the default skip
    usually leaves the file untouched.
    """
    text = (agents_dir() / "qs-review-finding-verifier.md").read_text(encoding="utf-8")
    relations = collapsed(section(text, "5. **Relations**", "6. **Dropped findings.**"))
    _in = relations[relations.index("`FLIP-FLOP` —") : relations.index("a `REFUTED` finding relates")]
    for fragment in (
        "`rejected_by: default-skip`",
        "`history`",
        "`user: …`",
        "whatever the region",
        "any other `default-skip`",
    ):
        assert fragment in _in, fragment

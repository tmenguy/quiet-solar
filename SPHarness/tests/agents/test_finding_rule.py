"""Every reviewer reports real consequences only, and a plan stops at what it holds (QS-560).

The finding verifier asks the user only a choice that is still open and theirs (QS-600).

``finding_rule()`` and ``plan_holds()`` of ``_macros.md.j2`` are rendered
in the same words wherever they apply. The review doc's part is in
``test_finding_rule_project.py``.
"""

from __future__ import annotations

from SPHarness.tests.agents._rendered import agents_dir, collapsed, section

REVIEWERS = frozenset(
    {
        "sph-plan-concrete-planner",
        "sph-plan-dev-proxy",
        "sph-plan-scope-guardian",
        "sph-plan-slice-auditor",
        "sph-plan-delta-auditor",
        "sph-diag-root-cause-skeptic",
        "sph-diag-fix-minimalist",
        "sph-review-correctness-hunter",
        "sph-review-edge-case-hunter",
        "sph-review-fit-auditor",
        "sph-review-acceptance-auditor",
        "sph-review-regression-proof",
        "sph-review-finding-verifier",
    }
)
_REVIEWER_PREFIXES = ("sph-plan-", "sph-diag-", "sph-review-")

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
# QS-600: the text the story's replay was run with. A change of it is replayed again, as the story describes.
VERIFIER_STEP_4 = collapsed(
    """4. **Decisions for the user.** A reviewer's `[discuss]` is a proposal,
       not a verdict: you judge it. Set `needs_user: true` only for a choice
       that is still open and is the user's, never on a `REFUTED` finding.

       A pre-existing bug, an `Altitude:` finding and an added suppression
       are always a question.

       **A finding tagged `[discuss]`** is a question when one of these
       holds; they come before the two cases of a fix below:

       - the fix changes what an entry of the story's `Contracts` or an
         acceptance criterion promises, or adds a behaviour to it — a new
         output or refusal of a command that has an entry counts, a sentence
         on what the code already does does not;
       - two credible fixes differ in observable behaviour, and the story
         does not say which: a story that gives only the result to reach
         does not say;
       - the evidence shows that a choice the story records breaks
         something;
       - you are in doubt. Two entries of the story that disagree on the
         point are a doubt.

       Otherwise it is a fix:

       1. the story already says what the code must do there, by a contract,
          a criterion or a decision: the code, or the missing test, is
          brought in line with it;
       2. the code is right — it keeps the behaviour from before the PR, or
          follows from what the story says — and the story does not mention
          the case: the story gets the sentence that says what the code
          already does, in `Contracts` too.

       Two things are never a second credible fix: rewording the story to
       fit code that breaks it (case 1), and a new behaviour that a reviewer
       proposes where the code is right (case 2).

       **A finding without the tag** is a defect to fix. It is a question
       only when every credible fix contradicts the text of a `Contracts`
       entry, a criterion or a decision. Making the code reach what the
       story promises, adding what the story does not mention, or leaving
       the defect as it is are no reason to ask.

       Set `settled: true` when the fix settles a choice: on a tagged
       finding you turn into a fix, on a finding whose fix edits the story's
       `Contracts`, criteria or `Decisions`, and on one that has two
       credible fixes that differ in observable behaviour — you choose the
       fix. Never with `needs_user: true`, nor on a `REFUTED` finding.

       `note`: for a question, the decision to take and its options; for a
       settled finding, never `null`, the choice and the alternative set
       aside, which the user reads and may reopen."""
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
    text = (agents_dir() / "sph-review-finding-verifier.md").read_text(encoding="utf-8")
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
    for stem in ("sph-create-plan", "sph-plan-concrete-planner"):
        assert PLAN_HOLDS in agents[stem], stem
    assert DO_NOT_ASK_FOR_MORE in agents["sph-plan-concrete-planner"]
    assert agents["sph-plan-concrete-planner"].index(PLAN_HOLDS) < agents["sph-plan-concrete-planner"].index(
        DO_NOT_ASK_FOR_MORE
    )
    for stem in ("sph-create-plan", "sph-diagnose-task"):
        assert "or a fork the planner settled, marked `(planner's call)`" in agents[stem], stem


def test_the_verifier_sees_the_users_rejection_past_a_default_skip() -> None:
    """Review F-005: a re-raise that triage skipped by default keeps the user's earlier rejection.

    ``review_ledger._resolve`` treats a re-raise of such a finding as a flip-flop; the verifier, which
    proposes the relation, reads the same `history` — whatever the region, since the default skip
    usually leaves the file untouched.
    """
    text = (agents_dir() / "sph-review-finding-verifier.md").read_text(encoding="utf-8")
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


def test_the_verifier_asks_the_user_only_real_decisions() -> None:
    """QS-600 AC-1, AC-2: step 4 is, word for word, the text that was replayed; a reviewer's tag alone asks nothing."""
    text = (agents_dir() / "sph-review-finding-verifier.md").read_text(encoding="utf-8")
    assert collapsed(section(text, "4. **Decisions for the user.**", "5. **Relations**")).strip() == VERIFIER_STEP_4
    assert "the reviewer tagged it `[discuss]`" not in collapsed(text)
    notes = collapsed(section(text, "7. `note`", "## Output"))
    assert "The `note` of a settled finding (step 4) is never `null`" in notes
    assert "for a finding of `sph-review-fit-auditor` it holds the evidence line and the choice" in notes
    (row,) = [line for line in text.splitlines() if line.startswith("| `findings[].settled` |")]
    assert row == (
        "| `findings[].settled` | no (default `false`) | no | `true` only with a non-null `note`, "
        "never with `needs_user: true` nor the verdict `REFUTED` |"
    )

"""Every reviewer reports real consequences only, and a plan stops at what it holds (QS-560).

The finding verifier asks the user only a choice that is still open and theirs (QS-600).

``finding_rule()`` and ``plan_holds()`` of ``_macros.md.j2`` are rendered
in the same words wherever they apply. The review doc states the finding
rule once, and the rules it replaced are gone from the docs.
"""

from __future__ import annotations

from SPHarness.tests._paths import HARNESS_DOCS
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
    assert grade.index("**Real consequences only.**") < grade.index("Four more rules")
    hypothetical = grade[grade.index("Four more rules") :]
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


def test_the_review_doc_states_the_rules_once() -> None:
    """AC-8: the review doc states the finding rule once; the replaced sentences are gone."""
    review = collapsed((HARNESS_DOCS / "adversarial-review.md").read_text(encoding="utf-8"))
    assert review.count("A finding states its consequence: what behaviour breaks, and for whom.") == 1
    assert "a `nice-to-have` that carries a question is still asked" not in review
    assert "a story changed since its last review" not in review
    protocols = collapsed((HARNESS_DOCS / "phase-protocols.md").read_text(encoding="utf-8"))
    assert "if the plan changed since the last review" not in protocols


def test_the_review_doc_extends_the_planners_call_beyond_reviews() -> None:
    """QS-586 AC-4: the planner's call holds at intake, while drafting and at FINALIZE; the alignment check lists
    the calls without asking them."""
    review = collapsed((HARNESS_DOCS / "adversarial-review.md").read_text(encoding="utf-8"))
    assert "The rule holds outside reviews too: at intake, while drafting and at FINALIZE" in review
    assert "the alignment check lists the story's planner's calls without asking them" in review


def test_the_review_doc_lets_the_planner_judge_a_discuss() -> None:
    """QS-592 AC-4: a reviewer's `discuss` is the planner's to judge, with its three cases; it is no longer called a
    decision for the user. Review F-003: evidence against the user's own choice goes to the user; F-002: a contract
    changed by a `discuss` the planner settled is checked."""
    review = collapsed((HARNESS_DOCS / "adversarial-review.md").read_text(encoding="utf-8"))
    assert "`discuss` is a decision for the user" not in review
    assert "`discuss` is a proposed decision, not a defect, which the planner judges" in review
    for fragment in (
        "A reviewer's `discuss` is the planner's to judge",
        "when the user already answered it",
        "when the reviewer's evidence shows that one option breaks something",
        "when it changes neither behaviour, scope nor a contract",
        "Evidence that the user's own choice breaks something is neither the first nor the second case: it goes to "
        "the user, with what is left, in one batch",
        "or while triaging, by a `discuss` the planner settled because the user had already answered it or an option "
        "was shown broken (not the planner's other corrections while triaging)",
        "the row of a `discuss` finding the planner settled — a `(planner's call)`, or the user's choice",
    ):
        assert fragment in review, fragment
    assert "goes to the user only when the choice changes behaviour" not in review


def test_the_review_doc_asks_the_user_only_real_decisions() -> None:
    """QS-600 AC-3: the verifier judges a reviewer's `[discuss]`; what it settles is listed and can be changed until
    the merge. No doc says any more that the tag, or a changed contract, is always a question."""
    review = collapsed((HARNESS_DOCS / "adversarial-review.md").read_text(encoding="utf-8"))
    for fragment in (
        "a proposal that the finding verifier judges",
        "`needs_user` marks a choice that is still open and is the user's",
        "A pre-existing bug, an `Altitude:` finding and an added suppression are always a question",
        "A finding tagged `[discuss]` is a question when",
        "A finding without the tag is a defect to fix",
        "`settled` marks a fix that settles a choice",
        "lists in `settled` what they settled without asking",
        "The user may change one of them until the merge, as often as they want",
        "a finding the user changed after the stop is not one",
        "back to `open` when the user changes a choice settled without asking",
    ):
        assert fragment in review, fragment
    for gone in (
        "`needs_user` marks a decision rather than a fix",
        "when it is a decision for the user rather than a fix",
        "the reviewer tagged it `[discuss]`",
    ):
        assert gone not in review, gone
    protocols = collapsed((HARNESS_DOCS / "phase-protocols.md").read_text(encoding="utf-8"))
    assert (
        "A fix that would change a `Contracts` entry or an acceptance criterion is the user's decision" not in protocols
    )
    assert "The user is asked only a choice that is still open and theirs" in protocols


def test_no_doc_names_the_questions_that_are_gone() -> None:
    """QS-614 AC-9: the next-step question and "Close this session?" are gone from every page."""
    for page in sorted(HARNESS_DOCS.rglob("*.md")):
        text = collapsed(page.read_text(encoding="utf-8")).lower()
        for gone in (
            "next-step question",
            "close this session",
            "keep it open",
            "once per stable version",
            "runs on demand inside the planner",
        ):
            assert gone not in text, (page.name, gone)


def test_the_docs_state_the_automatic_steps() -> None:
    """QS-614 AC-9: the two steps and what stops them, when the session closes itself, what the user's go is."""
    expected = {
        "adversarial-review.md": (
            "The **plan review** starts by itself, inside the planner's mode loop, once the story is stable",
            "a stable story that no round has read is reviewed",
            "a clean round opens the alignment check",
            "An open `critical` or `discuss` finding stops the second step",
            "a discussion in progress stops both, until the user says to go on",
            "The planner asks the user at three moments",
        ),
        "harness.md": (
            "the session closes itself",
            "stays open, with no question, when the report holds a warning",
            "the command that starts its phase again",
            "It also stays open when the user wrote to it while the finish ran",
            "for the implem session, the alignment check — is the go",
        ),
        "phase-protocols.md": (
            "**REVIEW** (by itself, once the story is stable",
            "**FINALIZE** (by itself, after a clean round",
            "the alignment check is the go for the implement session",
            "the session that holds the user runs it, without asking",
        ),
    }
    for page, fragments in expected.items():
        text = collapsed((HARNESS_DOCS / page).read_text(encoding="utf-8"))
        for fragment in fragments:
            assert fragment in text, (page, fragment)

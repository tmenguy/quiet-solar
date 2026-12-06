# Adversarial review — the parallel-reviewer pattern

Two phases fan out into parallel sub-agents, each examining the same
input through a different lens: the **plan phase** (`create-plan`,
`diagnose-task`, `decompose-epic`) on the plan, and the **implement
phase** (`implement-task`, `implement-setup-task`) on its own PR. The
goal is to catch issues a single reviewer would miss because lens bias
is real: a "completeness" reviewer doesn't think about scope creep; a
"scope" reviewer doesn't enumerate edge cases.

The **plan review** is a **repeatable, on-demand** review inside the
planner's mode loop: **round 1** runs the
**five global plan reviewers**; **round 2+** runs those five
**plus a diff-aware** reviewer (`qs-plan-delta-auditor`) — see
"Round asymmetry" below. In `qs-create-plan`,
every round also runs `qs-plan-slice-auditor` (QS-472).

The **code review** is a loop the implement agent runs on its own PR,
in the same session, right after opening it (QS-455): a reviewer
fan-out, then a single **finding verifier** over their consolidated
output, then the fixes, then another round — until a rule computed by
`scripts/qs/review_ledger.py` stops it. There is no separate review
phase. See "The code-review loop" below.

The **bug × product** lane (QS-335) uses dedicated rosters — 2 diagnosis
reviewers in `diagnose-task`, and a bug roster in the review loop; see
[lanes/bug-product.md](lanes/bug-product.md).

## Why parallel, not serial

All the round's reviewers must be spawned in **one message with parallel
invocations**, not one-by-one in sequence. The one carve-out is the
code-review **finding verifier** (`qs-review-finding-verifier`): it is
not a reviewer but a sequential post-pass that runs once, *after* the
fan-out and the consolidation — it needs their output. Two reasons for
the parallel rule:

1. **Independence**: serial spawning leaks earlier findings into later
   reviewers' context. They start agreeing instead of disagreeing.
2. **Speed**: parallel ~30s reviews beat sequential ~30s reviews every
   time.

## How to spawn in parallel

In Claude Code: emit one assistant message with one `Agent` tool call
per reviewer, each with a different `subagent_type`. The harness runs
them concurrently.

In OpenCode: the same fan-out — all of the round's reviewers invoked in
parallel in one message.

## Plan reviewers (used by `qs-create-plan` and `qs-decompose-epic`)

Spawned with the plan draft (and, where noted, an additional artifact).
Each returns a findings list with categories `critical` / `redesign` /
`improve` / `clarify` / `discuss`. Findings are **ranked**, most
important first; there is no quota in either direction, and
"No findings." is a valid answer. `discuss` is a decision for the user,
not a defect — a reviewer never asks the user itself.

### `qs-plan-critic`
**Lens**: cynical, blunt. **Input**: plan draft text **only** (no
codebase, no issue body, no rules). **Looks for**: logical
contradictions, hand-waving, missing failure modes, untestable acceptance
criteria. **Hard rule**: never read repo files. If the plan can't stand
alone, that's a finding.

### `qs-plan-concrete-planner`
**Lens**: file-level concreteness and completeness. **Input**: plan +
file tree + source snippets. **Looks for**: vague file references
("update the handler"), non-existent paths, vague test specs ("write
tests"); then walks the plan as the implementer — every acceptance
criterion has a `Verified by:`, every contract a task touches is in
`Contracts`, every file that must change is assigned to a task. **Hard
rule**: no bash; read-only.

### `qs-plan-dev-proxy`
**Lens**: implementation simulator, and fit. **Input**: plan +
[project-rules.md](project-rules.md) + [project-context.md](project-context.md)
+ read-only access to the source the tasks land in. **Looks for**:
layer-boundary violations, async anti-patterns, missing context the
implementer will need, coverage infeasibility; and whether the plan
**fits** the code — a mechanism duplicating an existing one (named, with
its `path:line`), the wrong layer, a bypassed single source of truth.
**Hard rule**: read-only; a finding names what the plan gets wrong,
never a patch.

### `qs-plan-scope-guardian`
**Lens**: scope vs. issue. **Input**: plan + the GitHub issue body +
read-only access to the repo. **Looks for**: over-engineering,
gold-plating, silent requirement expansion, abstractions not justified
by the issue — and **too little**, raised as a `discuss` finding with
its cost and its benefit. The plan's `Decisions` are the user's choices,
not drift. **Size check** (QS-479): it names each `Contracts` entry,
acceptance criterion or task — and each section the story template does
not define — that no issue requirement and no `Decisions` row stands
behind, and proposes to remove it; a removal proposal is `redesign`, so
it still changes the document from round 2 on (below). A part that
could leave as its own issue is the user's call:
a split proposal is `discuss` (QS-472), and goes through the planner's
split check. **Hard rule**: compare the plan's
scope to the issue's stated scope exactly; read code only to judge
scope.

### `qs-plan-premise-checker`
**Lens**: are the plan's premises true? **Input**: plan + the GitHub
issue body + read-only access to the repo. **Looks for**: every claim
the plan makes about existing code, a tool or a root cause, checked
against the repo. A finding is the contradicting `path:line`, or "no
evidence found" with where it searched. **Hard rule**: stay on the
premises — design, scope and concreteness belong to the other lenses.

### `qs-plan-slice-auditor` (`qs-create-plan` only)
**Lens**: one release, or several? (QS-472) **Input**: plan + the GitHub
issue body + the task's `kind` and `target` + read-only access to the
repo. **Looks for**, by case: on a feature without a `Split` section, a
self-sufficient perimeter smaller than the plan — raised as a `discuss`
finding, unless a "keep as one task" row of `Decisions` already lists
it; on a feature with a `Split` section, each slice along the chain
through two lenses — **scope** (is it the smallest self-sufficient
perimeter of what was left, does slice 1 deliver value alone, is each
brief understood on its own) and **dependencies**, read in the code (a
slice that needs code only a later slice brings, an order the code
imposes that the chain does not follow, two slices that are one whole);
on a bug, whether the fix is minimal — the surplus is a `discuss`
finding for the Iceberg issue. **Hard rule**: a missing split or a
different cut is always `discuss` — a split is the user's decision. It
runs in every `qs-create-plan` round, and once when an implement agent
splits a story before its PR; `qs-decompose-epic` does not spawn it.

### `qs-plan-delta-auditor` (round 2+ only)
**Lens**: diff-aware regression/resolution. **Input**: a unified diff
between the previously-reviewed plan and the current plan (computed
**in-context** by the orchestrator — no snapshot files), plus the prior
round's accepted findings — without those kept as notes (see "Finding-state
model and planner triage"). **Looks for**: (a) whether each finding of
that list was actually resolved by the edits, and (b) new
contradictions, regressions, or scope drift the edits introduced.
**Hard rule**: operates purely on the prompt input (read-only tooling —
e.g. `tools: Read` on Claude); never diffs anything itself, never
reads repo files, stays strictly on the delta (the global five own
whole-plan coverage). Returns "No delta to review." on an empty diff.

### Round asymmetry (plan reviews only)

- **Round 1**: the **5 global reviewers** above, each on the whole plan
  — and, in `qs-create-plan`, `qs-plan-slice-auditor`.
- **Round 2+**: the same 5 global reviewers (re-run on the whole plan),
  the slice auditor again in `qs-create-plan`,
  **plus `qs-plan-delta-auditor`**. The orchestrator holds both the
  previous-reviewed plan text and the current text in-session, computes
  the unified diff **in-context**, and pastes that diff + the prior
  round's accepted-findings list (the notes left out) into the
  delta-auditor's prompt.

A review is run on the user's request (the planner offers it once per
stable version). One exception: when round 1 accepted a `critical`
finding, round 2 runs automatically, once.

### Finding-state model and planner triage

The planner triages plan findings **itself** — accept, reject (with a
one-line reason) or defer (to `Open questions`, with the assumption
used). Only `discuss` findings go to the user, in one batch.
After a review the planner's message holds the `discuss` questions, the
debatable decisions it took with their alternative, one line of counts,
and the rejected list — which the user may reopen.

In round 1 every accepted finding is folded into the document. **From
round 2 on, only an accepted `critical` or `redesign` finding is**
(QS-479): every accepted finding adds text, and the next round attacks
that text. An accepted `improve` or `clarify` finding is one line under
`### Notes for the implementer` in the story's
`## Adversarial Review Notes` (in an epic document:
`### Notes for the child planners` under
`## Adversarial review record`), marked `resolved (note)`; the rest of
the document is not changed for it, and it is left out of the list given
to the delta-auditor. Two exceptions are corrected in place, with no
note line, and stay in that list: a `clarify` finding on a `Contracts`
entry or an acceptance criterion corrects that entry, and a sentence
that a reviewer shows false is replaced by the true one, with nothing
added — what is missing stays a note. `qs-create-plan` has a third one
(QS-472): a `clarify` finding on a brief of the `Split` section corrects
that brief, because a brief is filed as it stands, as the body of an
issue whose reader never sees the notes. A `discuss` finding is handled
as in round 1: the document grows only by the user's own answers.

It keeps light per-finding state — `open` / `resolved` / `rejected` — in
the story's "Adversarial Review Notes". Re-runs **dedupe against this
state**: a `rejected` finding does not resurface as new; a `resolved`
finding the delta-auditor reports as still present flips back to `open`.

### The planner's three question moments

Questions are asked with the harness's question tool — `AskUserQuestion`
on Claude, `question` on OpenCode — as closed questions with selectable
options (numbered text only in a session that has neither):

- **Intake**, before drafting: asked only when no code area is
  identifiable, nothing says what "done" looks like, or the request sits
  on a design fork.
- **`discuss` batch**, after a review: the decisions the reviewers
  raised, with a recommended option first and a "trust you" shortcut for
  three or more.
- **Alignment check**, the first step of FINALIZE (QS-458). Three goals:
  shared understanding, course correction (an answer may reopen a
  decision), knowledge capture (an answer may bring context written
  nowhere). It always runs; "skip alignment" skips the questions only.
  - **What to ask** — at least one question, no fixed number: first the
    general principle (the approach and why it beats the expected
    alternatives), then every durable decision, then what the plan
    *does* in concrete situations for the decisions that matter (a new
    dependency, a change in how the product or pipeline runs, a departure
    from a written rule, a kept limitation, scope or rollout, a policy
    that changes behaviour). Never about code details.
  - **Level 1** — 2–4 options described with equal care, in an order
    that does not depend on the document's choice, the document's option
    landing in a different place from one question to the next; no
    recommendation. A complex question adds **Explain first**.
  - **Level 2** — on "Explain first", a doubt, or (on Claude) at the
    user's request: one concrete case walked step by step, then the same
    question again. Text with a small diagram on both harnesses; on
    Claude, for several moving parts, also a self-contained interactive
    HTML page written to `.qs/explain/` (gitignored) and published as an
    artifact when the session can.
  - **A diverging answer** is understood before it is integrated:
    inattention, a comprehension gap, or a real disagreement (ask what
    and why). Once confirmed it is integrated (its reason, unwritten
    context included, goes in the "why" of its `Decisions` entry) or
    challenged with a concrete case. "Not sure yet" → `Open questions`,
    with the provisional answer.
  - **Growth kept out** is a follow-up. In a plan or a diagnosis: an
    entry under `Follow-ups`, and an issue offered with its exact title,
    body and lane labels, filed with `create_issue.py` only on the
    user's yes ("not yet" is an option). Its body never carries
    `Refs #<N>` (read as a parent-epic declaration); when the task has a
    parent epic the user chooses whether to attach it through a
    `### Parent epic` section (only when the parent epic's document
    exists); the epic's next RESUME offers to add it to its table. In an
    epic the user says whether the work is inside it — a `not filed` row
    in a later wave, marked `(held back)` so that neither this FINALIZE
    nor a re-run files it — or outside it — a note in `Decisions` and the
    same issue offer. A legacy epic document gains a `wave` column only
    after the user confirms the waves of the existing rows. Before
    filing, an open issue with the same title that this task already
    filed (its body opens with "Follow-up of QS-<N>") is looked for and
    adopted; any other match is ignored. QS-467: in a plan or a
    diagnosis the follow-up is filed as a sub-issue of the task
    (`create_issue.py --parent`), blocked (`--blocked-by`) only when it
    cannot start before another issue is closed, and an issue found by
    the search is linked with `issue_links.py add`. Its body opens with
    "Follow-up of QS-<N>", then `## Why this exists`, `## Scope` and
    `## Done when`.
  - **[Durable decision]** — a decision that adds, changes or departs
    from a rule, a convention or an architectural decision a repo doc
    states or should state, when no doc update already planned records
    it. It is flagged in its question and marked `(durable → <doc>)` in
    `Decisions`. The doc is the one that already states the rule; else
    `docs/workflow/project-rules.md` (pipeline),
    `docs/product/architecture.md` (architecture) or
    `docs/agents/principles/` (domain). Routing: on a `target:factory`
    plan, a task and an acceptance criterion; otherwise a follow-up
    labelled `kind:feature,target:factory,scale:task` (only the factory
    implement agent may edit `docs/**`); when the target is
    empty or ambiguous, the planner asks the variant first and uses the
    answer at NEXT_PHASE too; in an epic, a child row — after a "skip alignment",
    in the wave after the last planned one (appended without a wave in a
    document with no `wave` column).

## Code reviewers (spawned by the implement agents' review loop)

Spawned on the PR. Each returns findings categorized as `must-fix` /
`should-fix` / `nice-to-have` — the **reviewer's** severity, which the
finding verifier may raise or lower. Three of them may prefix a finding
with `[discuss]` when it is a decision for the user rather than a fix.

### `qs-review-blind-hunter`
**Lens**: diff-only. **Input**: `gh pr diff <N>` output (in a delta
round, the delta diff text pasted by the orchestrator). **Looks for**:
obvious bugs visible from the diff alone — off-by-one, swapped args,
broken string literals, missing error handling, security smells.
**Muzzled (QS-453)**: reports only `must-fix` / `should-fix`, every
finding with a `Reproduces when:` scenario (no scenario → not reported);
TODO/FIXME and style/lint are left to ruff/mypy. Its independent
diff-only lens stays — it still finds must-fix issues no other reviewer
reports. **Hard rule**: NEVER read repo files. NEVER fetch the issue
body or story file.

### `qs-review-edge-case-hunter`
**Lens**: exhaustive boundaries. **Input**: PR diff + repo read-only.
**Looks for**: unhandled edge cases — empty/None/0/negative/max inputs,
cold start, concurrent state, partial failure, retry, cache miss, etc.
Walks every branching path; in a delta round it reviews the diff since
`base` but still enumerates the boundaries of every function the delta
touches. It reads code and agent text in the full rounds; in a delta
round it reviews code and skips agent text (`docs/`,
`scripts/qs/agent_templates/`) — "walk every boundary" always finds one
more unspecified case in natural-language text (QS-479). May tag
`[discuss]`. **Hard rule**: never duplicate
blind-hunter findings; stay in the edge-case lane.

### `qs-review-acceptance-auditor`
**Lens**: AC and contract traceability. **Input**: PR diff + story
file. **Looks for**: ACs from the story not implemented or not tested —
a traceability matrix — and, when the story has a `Contracts` section,
any deviation from an entry (a **must-fix**: a contract is binding). May
tag `[discuss]`. **Hard rule**: don't re-litigate design; just verify
the PR does what the story says.

### `qs-review-regression-proof` (bug × product lane)
**Lens**: does the fix remove the diagnosed cause, with a real red test?
**Input**: PR number + diagnosis story + `explained` (the files a review
fix touched, and the review ledger). See
[lanes/bug-product.md](lanes/bug-product.md). May tag `[discuss]`.

### `qs-review-coderabbit`
**Lens**: external auto-review. **Input**: PR number + a `mode`.
**Looks for**: whatever CodeRabbit flags, normalized to must-fix /
should-fix / nice-to-have — parsing only comments **authored by
CodeRabbit** (never the orchestrator's own PR comment). Its first output
line is a status, `CodeRabbit: ok` or `CodeRabbit: unavailable
(<reason>)`. **Hard rule**: never do your own analysis; if CodeRabbit
didn't flag it, don't manufacture a finding.

## The code-review loop (QS-455)

The implement agent runs the review of its own PR in its own session.
It is the **conductor**, never a reviewer and never a judge: every rule
of the loop lives in `scripts/qs/review_ledger.py`, so the agent only
runs a command and does what its JSON says. The loop is

```text
repeat:  review_ledger.py next-round   →   do its `action`
```

| `action` | What the agent does |
|---|---|
| `review` | open a round (`start-round`), spawn exactly the `roster` it returns (no reviewer in a `check` round), consolidate, run the finding verifier, record (`add`) |
| `triage` | `triage` applies the default decisions; the user is asked only what is theirs; `check-round`; commit the ledger alone — no push yet |
| `fix-then-review` | fix exactly the accepted findings (TDD, the same gates), commit, push **once** |
| `done` | commit the ledger, push, the follow-up offer (file the follow-ups worth it as linked issues, only on the user's yes), post one PR comment, hand off to `finish-task` |
| `ask-user` | a closed question: the round cap, an unverified round, or CodeRabbit |

A fresh implement session on a branch that already has a PR resumes the
loop from the ledger — `next-round` says where it stands.

### Stop rule

- **Round 1** is a full review. A clean round 1 ends the loop.
- **Round 2** is a full review again, when round 1 accepted a finding.
- **Then delta rounds** — against the last reviewed head — while the
  previous round accepted a finding. A round asked with `--force-full`,
  or one whose base is not an ancestor or is crossed by a merge, is
  full.
- **A `check` round** takes the place of a reviewer round, from round 3
  on, when the fix of the last round touched no code (QS-479): every
  changed path is text — `docs/` or `scripts/qs/agent_templates/` — or
  the fix left no commit at all (a PR-body edit). The tests that pin
  that text (`tests/qs/agents/`, `tests/qs/docs/`) are code: a fix that
  carries its test is read by reviewers. No reviewer runs: the
  finding verifier alone checks the accepted findings, with CodeRabbit
  when it is due. It is a round like any other — it counts toward the
  cap, and a fix that did not land reopens its finding. It needs a fix
  to check: a text-only change after a round that accepted nothing is
  new text, and reviewers read it (a delta round).
- **Every fix is checked** — by a reviewer round, or by a `check`
  round. In rounds 1 and 2, a fix that left no commit forces a full
  round.
- **A clean loop does not end on unreviewed code**: when nothing is left
  to fix but code changed since the last reviewed head, the next action
  is a review, not the end.
- **From round 3 on, only must-fix findings are fixed** — or asked
  about. A confirmed should-fix found that late is skipped and offered
  as a linked issue at the end of the loop, with its question when it
  carries one; a nice-to-have is skipped without asking. A round 3 or
  later that yields no must-fix therefore ends the loop — unless
  CodeRabbit still owes its review or the verifier did not run: those
  two questions are not about findings, and they stay.
- **The cap is 4 rounds.** At the cap the user is asked *before* any
  further fix, with the per-round tally of findings. The cap is
  extended, one round at a time, only while a `must-fix` is waiting for
  its fix: the question is then "fix and run one more round" or
  "finish". Otherwise `cap --decision extend` is refused and there is no
  override: the question is "finish" or "stop here", and one more round
  is had by finishing and asking "Review again".

### Rosters

`start-round` returns the roster of the round, from the task's lane:

| Round | Roster | `bug-product` |
|---|---|---|
| full | blind-hunter, edge-case-hunter, acceptance-auditor | edge-case-hunter, regression-proof |
| delta | edge-case-hunter, blind-hunter | edge-case-hunter |
| check | no reviewer | no reviewer |

plus `qs-review-coderabbit` when CodeRabbit is due (below). In the
`bug-product` lane the edge-case hunter is the only reviewer of a delta
round, and it skips agent text there: a text change in such a round is
read by no reviewer.

### CodeRabbit reviews once per PR

CodeRabbit's free plan has an hourly limit, and its re-review on every
push is switched off (`.coderabbit.yaml`). Its wrapper **reads** the
automatic review in round 1 (`mode: poll` — it never posts). When round
1 got none, it **asks** for one once (`mode: trigger`), in the first
later round that starts at or after CodeRabbit's stated retry time
(round 2 when it stated none) — and if a review landed on the PR in the
meantime, it reads that one instead of asking again. Otherwise it runs
only on the user's request ("CodeRabbit again"). When nothing is left to
fix and that retry is still owed: a remaining delay of 10 minutes or
less → the loop waits, then runs one CodeRabbit-only round; a longer or
unknown delay → the user is asked. One retry; still unavailable → the
loop ends and the PR comment says so.

### The finding verifier grades

`qs-review-finding-verifier` (read-only, `deep` class) runs once per
round, after the consolidation. It reads the code and the story, and
returns one JSON object: per finding a **verdict** (`CONFIRMED` /
`PLAUSIBLE` / `REFUTED`, with `file:line` evidence), a concrete
`reproduces_when`, the final severity **`graded`**, `needs_user`, and a
**relation** to the ledger (`NEW` / `DUPLICATE` / `REOPENS` /
`FLIP-FLOP`); plus a `RESOLVED` / `STILL-PRESENT` check of every
`accepted` finding, and `dropped` — the reviewer findings the
consolidation left out (the ledger refuses such a round). If the
verifier fails, the round is recorded **unverified** (nothing is
auto-decided). In a `check` round it runs alone — its checks are the
round. In every round it is given the PR description with the diff: a
fix may live there, in whole or in part.

`graded` is final, in both directions, by this grid:

| Severity | Criterion |
|---|---|
| `must-fix` | traced in the code (verdict `CONFIRMED`) **and** it happens in normal use of what the story delivers — wrong result, crash, lost data, blocked pipeline step — or an acceptance criterion or Contract is not met. A situation the story explicitly handles (a resume, a retry) is normal use |
| `should-fix` | real, but needs a situation the story does not claim to handle (hand-edited file, concurrent runs), or its effect disappears without user action and without data loss |
| `nice-to-have` | no concrete scenario — or a harmless one: the user is asked before anything happens and nothing is lost |

A harmless finding is `nice-to-have` whatever the reviewer reported:
that sentence is the whole definition of harmless, and the script cannot
enforce it — it is the verifier's judgement. On agent text (templates,
docs, the story) a concrete scenario is an agent following the text as
written and doing something wrong in normal use; "the text does not say
what happens when…" is not one.

`needs_user` marks a decision rather than a fix: the reviewer tagged it
`[discuss]`, fixing it would add or change a story Contract or an
acceptance criterion, or two credible fixes differ in observable
behaviour. Such a fix is never applied silently.

### Triage buckets

`review_ledger.py triage` puts each open finding in the first bucket
that matches, and applies its default:

| # | Bucket | Content | Default |
|---|---|---|---|
| 1 | `Discuss` | `needs_user`, and round ≤ 2 or `must-fix` | the user decides |
| 2 | `FLIP-FLOP` | undoes an earlier fix, or re-raises what the user rejected — and `must-fix`, or `should-fix` in round ≤ 2 | the user decides |
| 3 | `Unverified` | a finding of an unverified round — and `must-fix`, or `should-fix` in round ≤ 2 | the user decides |
| 4 | `Dropped by verifier` | verdict `REFUTED` | rejected |
| 5 | `Late should-fix` | `should-fix` in round ≥ 3 | rejected — a follow-up |
| 6 | `Blocking` | `must-fix`, or `should-fix` in round ≤ 2 | accepted — fixed |
| 7 | `Nice-to-have` | the rest | rejected |

The user is asked only about the first three, in one batch of closed
questions. "Round" is the round being triaged, not the round that first
reported the finding. From round 3 on those three hold only `must-fix`
findings (QS-479): a `should-fix` goes to `Late should-fix` whatever
else it is — a question, a flip-flop, a re-raised rejection, an
unverified round — and a `nice-to-have` to `Nice-to-have`. In rounds 1
and 2 a `nice-to-have` that carries a question is still asked, with
"skip" listed first; one that is a flip-flop or a re-raised rejection is
rejected without asking.

### The ledger

`docs/stories/QS-<N>.review_ledger.json`, written only by
`scripts/qs/review_ledger.py`. Findings get stable IDs (`F-001`…) and a
state history: `open` → `accepted` / `rejected` (by `user`,
`default-skip` or `verifier`); `accepted` → `resolved` (check) or back
to `open` (still present / reopened); `rejected` by the user → `open`
when a reviewer challenges it in changed code; `accepted` / `resolved`
(or `open`, when reopened in the same round) → `superseded` when a
FLIP-FLOP that undoes it is accepted. Repeats of decided findings are
suppressed as duplicates. The round lifecycle is git: a committed ledger
is a finished round; a dirty ledger is an unfinished round — or, once the
round is recorded, decisions or follow-up records not yet committed,
which `next-round` sends to `triage` or `done`. The loop ends with the
follow-up offer (QS-471) — the late should-fix findings, the findings
left unfixed when the user stopped the loop and the session's
discoveries, pre-sorted by the agent and filed as sub-issues of the task
only on the user's yes; `review_ledger.py followups` lists them and
`followup` records each outcome in the ledger's `followups` list — then
**one PR comment**: a summary line, the CodeRabbit status, the filed and
unfiled follow-ups, and the ledger table.

**Why not `/code-review`.** Claude Code's built-in `/code-review` was
considered as a reviewer and rejected on harness parity alone: it is
Claude-only, while both harnesses render the same reviewer roster. Its
useful ideas — a CONFIRMED / PLAUSIBLE verdict and a concrete failure
scenario per finding — are what the finding verifier reproduces.

## Don't confuse the patterns

The plan reviewers and the code reviewers are **disjoint sets**. The
plan reviewers never see the PR; the code reviewers never see the plan
draft (the acceptance-auditor sees the *final* story file, not the
draft). This separation prevents the plan reviewers from drifting into
implementation suggestions and the code reviewers from re-litigating
design.

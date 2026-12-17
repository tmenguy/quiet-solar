# Adversarial review — the parallel-reviewer pattern

Two phases fan out into parallel sub-agents, each examining the same
input through a different lens: the **plan phase** (`create-plan`,
`diagnose-task`) on the plan, and the **implement phase**
(`implement-task`, `implement-setup-task`) on its own PR. A single
reviewer misses what its lens does not look at: a "completeness"
reviewer does not think about scope creep, a "scope" reviewer does not
enumerate edge cases.

- The **plan review** starts by itself, inside the planner's mode loop,
  once the story is stable (or on the user's "review"), and
  is **one round**: the lane's plan reviewers, then — when that round's
  correction calls for it — the diff-aware `sph-plan-delta-auditor`
  alone, a check. A second round runs only on the user's request.
  `sph-create-plan` runs `sph-plan-slice-auditor` only when the story's
  `Split` section appeared or changed, or the user asked about a split.
- The **code review** is a loop the implement agent runs on its own PR,
  in the same session, right after opening it: a reviewer fan-out, one
  **finding verifier** over their consolidated output, the fixes, then
  another round — until `SPHarness/scripts/review_ledger.py` says it is over.
  There is no separate review phase. A factory task's loop is short:
  round 1, then at most a check of its must-fix fixes; CI judges the
  rest ("The factory loop").
- The **bug × product** lane has its own rosters — two diagnosis
  reviewers in `diagnose-task`, and a bug roster in the review loop; see
  [lanes/bug-product.md](lanes/bug-product.md).

## Spawning

A round's reviewers are spawned in **one message**, one `Agent` call per
reviewer: Claude Code runs them concurrently, so a round costs the time
of its slowest reviewer instead of the sum. A sub-agent sees only its
own prompt, so what keeps the reviewers independent is what the
orchestrator writes in that prompt: each one gets the same input and
never another reviewer's findings. The code-review finding verifier is
the one sequential step: it runs after the fan-out, on its output.

## What a finding is

Every reviewer, plan, diagnosis and code alike, applies one rule to
what it reports (`finding_rule` in
`SPHarness/scripts/agent_templates/_macros.md.j2`, rendered in the same words
in each of them). A finding states its consequence: what behaviour breaks, and for whom.
Its scenario is one that a real input, file, user or run of the project
reaches, not one that can only be constructed. A finding against a
written rule, a `Contracts` entry or an acceptance criterion states
that breach as its consequence: it is not hypothetical. A case that no
real use reaches is hypothetical: at most one line, its title starting
`Hypothetical:`, in the lowest category (`clarify` in a plan review,
`nice-to-have` in a code review), or left out. The planner rejects it
(`rejected — hypothetical`); the finding verifier grades it
`nice-to-have`, which triage rejects at every round.

A plan, for its part, holds the problem, the decisions, the contracts,
the acceptance criteria with their `Verified by:`, the tasks and the
files they touch — not how each function is written (`plan_holds`,
rendered in `sph-create-plan` and `sph-plan-concrete-planner`).

## The principles

The principles of the project are the numbered list of
`docs/product/principles.md`. A plan or a change that goes against one is
the user's decision ([rules.md](rules.md), "Sources of truth"), so a
breach is never settled by an agent. One reviewer answers for them in
each review:

| Review | Who answers for the principles |
|---|---|
| a plan, `target:product` (or a target not known at render time) | `sph-plan-dev-proxy` |
| a plan, `target:factory` | `sph-plan-concrete-planner` |
| a diagnosis | `sph-diag-fix-minimalist` |
| the code, round 1 | `sph-review-fit-auditor` |
| the code, a full or delta round from round 2 on | `sph-review-correctness-hunter` |
| the code, a `check` round | nobody |

They apply one text, `principle_rule` in
`SPHarness/scripts/agent_templates/_macros.md.j2`, which the planners and
the finding verifier hold too. The title of a breach starts with
`Principle:`, after an optional `[discuss] `; the finding quotes the
sentence of the principle and the line that breaks it. The rules that
let a planned or a minor finding through do not apply to it:

| For another finding | For a breach of a principle |
|---|---|
| a choice that the story's `Decisions` or `Contracts` state is not a finding | it is one, unless a row of `Decisions` holds `Principle accepted: <the principle's title>` |
| a finding of the fit auditor is `should-fix`, `must-fix` with a runtime scenario only | `must-fix` |
| a finding with no `[discuss]` is fixed without asking | always asked, at every round |
| a finding with no runtime scenario is `nice-to-have`, but from the three exempt reviewers | exempt, whoever reports it |
| a rule that the PR changes is applied as changed | the page is applied as it was before the PR: removing, weakening or reordering a principle is a breach, which a row with its old title covers; adding one is not |
| the planner settles a `discuss` in three cases, and rejects a hypothetical finding or a detail of the implementation | none of them applies: the user is asked |

What no reviewer sees:

- the fix that a `check` round follows: the verifier alone runs there,
  and it adds no finding;
- a text changed in a delta round: the correctness hunter reads the
  changed texts in a full round only;
- an edit of the plan that only the delta auditor reads: the code review
  is the net there;
- in a factory task, the code committed after round 1.

The implementer reads the principles too, and asks before it writes a
breach, whatever the round.

## Plan reviewers (spawned by `sph-create-plan` and `sph-diagnose-task`)

Each gets the story's path, which it reads itself, plus what its row
says (from round 2 on, the path of the review record too), and returns findings
ranked most important first, in the categories `critical` / `redesign` /
`improve` / `clarify` / `discuss`. There is no quota, and "No findings."
is a valid answer. `discuss` is a proposed decision, not a defect, which
the planner judges; a reviewer never asks the user itself.

| Reviewer | Sees | Looks for |
|---|---|---|
| `sph-plan-concrete-planner` | plan + repo, read-only | vague or non-existent paths, vague test specs; every acceptance criterion has a `Verified by:`, every contract a task touches is in `Contracts`, every file that must change is assigned to a task; in a factory task, the principles |
| `sph-plan-dev-proxy` | plan + project rules and context + the code the tasks land in | what would make the implementer fail (layer boundaries, async anti-patterns, missing context, coverage infeasibility), and whether the plan fits the code: a mechanism duplicating an existing one, the wrong layer, a bypassed single source of truth; in a product feature, the principles |
| `sph-plan-scope-guardian` | plan + issue body + repo | scope against the issue: over-engineering, gold-plating, silent expansion — and too little, as a `discuss`. It names each `Contracts` entry, criterion, task or extra section that no requirement and no `Decisions` row stands behind (a removal is `redesign`); a part that could leave as its own issue is `discuss` |
| `sph-plan-slice-auditor` | plan + issue body + the task's `kind` and `target` + repo | one release or several: a smaller self-sufficient perimeter (a feature without a `Split` section), each slice's scope and dependencies (a feature with one), whether a bug fix is minimal. A missing split or a different cut is always `discuss`. It also runs once when an implement agent splits a story before its PR |
| `sph-plan-delta-auditor` (the check; a requested round 2+) | the diff between the previously reviewed story and the current one, plus the review record, whose last round names the findings marked `resolved` | whether the edits resolved each of those findings, and what they broke. It reads nothing else, and answers "No delta to review." on an empty diff |

The roster of a round follows the lane:

| Planner | Lane | Roster |
|---|---|---|
| `sph-create-plan` | `target:factory` | concrete planner, scope guardian |
| `sph-create-plan` | `target:product` (or a target not known at render time) | concrete planner, scope guardian, dev proxy |
| `sph-diagnose-task` | `bug-product` | `sph-diag-root-cause-skeptic`, `sph-diag-fix-minimalist` ([lanes/bug-product.md](lanes/bug-product.md)) |

`sph-create-plan` adds the slice auditor to a round only when the
story's `Split` section appeared or changed since the last review
([split.md](split.md), "Review"), or when the user asked about a split;
a bug's plan never runs it. A plan review is **one round**, which the
planner starts by itself once the story is stable ("The automatic
steps", below). No round follows by itself: a second one runs
only when the user asks, the same roster on the whole story plus the
delta auditor, whose diff the orchestrator writes from the two texts it
holds (a new session that no longer holds the reviewed text skips it).
The check (below) runs the delta auditor alone.

### What the planner does with the findings

The planner triages plan findings itself: accept, reject (with a
one-line reason) or defer (to `Open questions`, with the assumption
used). At every round, round 1 included, it rejects a hypothetical
finding (`rejected — hypothetical`; a `critical` or `redesign` rejected
so is named among its debatable calls) and an `improve` or `clarify`
finding about the detail of the implementation — a helper's name, an
import form, a test's internals (`rejected — implementation detail`).
A reviewer's `discuss` is the planner's to judge, not a verdict: it does
not go to the user when the user already answered it, in the issue or
in an answer of the task (the row is written as the user's choice,
citing the answer); when the reviewer's evidence shows that one option
breaks something (a false sentence of the story, corrected); or when it
changes neither behaviour, scope nor a contract (a `Contracts` entry;
in a diagnosis, the `Root cause`, the `Fix plan` or an `Acceptance`
entry) — a `Decisions` row marked `(planner's call)`, named among its
debatable calls. Each is `resolved`. Evidence that the user's own
choice breaks something is neither the first nor the second case: it
goes to the user, with what is left, in one batch. A `Principle:`
finding is never settled by one of these cases, nor rejected by one of
the two reasons above: it goes to the user too. The rule
holds outside reviews too: at intake, while drafting and at FINALIZE, a
choice that changes neither behaviour, scope nor a contract is the
planner's call, named with its alternative, never asked. After a
review its message holds the `discuss` questions, the debatable
decisions it took with their alternative, one line of counts, and the
rejected list, which the user may reopen.

**The automatic steps.** The planner goes on without asking where
nothing is left to decide:

1. a stable story that no round has read is reviewed (during the
   discussion only: after an early "finalize", the user is asked);
2. a clean round opens the alignment check: its `discuss` answers are
   integrated, the check (below) has run when it is due, and no
   `critical` or `discuss` finding is `open` in the review record.

An open `critical` or `discuss` finding stops the second step: the
planner asks about that point. And a discussion in progress stops both,
until the user says to go on: a question, an objection or an idea that
is not settled, a request to wait, or an issue that says the subject
must be discussed — not an answer, nor an instruction the planner
carried out. A change the user sends while a review runs is taken in
once the round is triaged, before the second step. The alignment check
always asks, so nothing is committed before the user has answered.

**The check.** After a round, the delta auditor alone reads the
correction — a check, not a round — when the round accepted a
`critical` or `redesign` finding, or when a contract changed since the
round's triage, whatever the cause (a `discuss` answer, an edit in
discussion, an answer of the alignment check), or while triaging, by a
`discuss` the planner settled because the user had already answered it
or an option was shown broken (not the planner's other corrections
while triaging). It runs once: right after the round's correction, after
an edit in discussion before the alignment check starts, and in
FINALIZE, before the advisory questions, when the alignment check
changed a contract. Its prompt holds the diff since the last
round or check and the findings to verify, or none when only a contract
changed; a session that no longer holds the text from before skips it.
It is recorded as `## Check after round <n>`, ids continuing
`R<n>-<k>`. Its findings are triaged as usual, with no further check;
then the second automatic step applies. The FINALIZE advisory
question "run a review before shipping?" is asked only when no round
has run.

In round 1 every accepted finding is folded into the document. In a
round the user asked for after it, only an accepted `critical` or
`redesign` finding is: every
accepted finding adds text, and the next round attacks that text. An
accepted `improve` or `clarify` finding becomes one line under the story's
`Notes for the implementer`, marked `resolved (note)`; the delta
auditor does not look for it in the diff. Four things are corrected in
place instead, with no note line: a `clarify` finding on a `Contracts`
entry or an acceptance criterion, one on a brief of the `Split` section
(a brief is filed as it stands, as the body of an issue), a sentence
a reviewer shows false, and the row of a `discuss` finding the planner
settled — a `(planner's call)`, or the user's choice when the user had
already answered it.

Per-finding state — `open` / `resolved` / `resolved (note)` /
`rejected` — is kept in the review record,
`docs/stories/<prefix>-<N>.plan-review.md` (one `## Round <n>` table per
round), out of the story the implementer reads. Re-runs dedupe against
it: a `rejected` finding does not resurface as new, and one the delta
auditor reports `partial` or `not-addressed` is a finding of the new
round.

The planner asks the user at three moments, always as closed questions:
at intake (only when the request is too vague to draft), the `discuss`
batch after a review, and the alignment check that opens
FINALIZE, whose every question ends with `Don't care, follow the plan`. A
choice that changes neither behaviour, scope nor a contract is asked at
none of them: the alignment check lists the story's planner's calls
without asking them, a durable one excepted. Any question, at any of
these moments, can be explained on request ([explaining.md](explaining.md)).
The procedure of each is in the planner prompts.

## Code reviewers (spawned by the implement agents' review loop)

Each reviews the PR and returns findings as `must-fix` / `should-fix` /
`nice-to-have` — the **reviewer's** severity, which the finding verifier
may raise or lower. Each may prefix a finding with
`[discuss]` when it looks like a decision for the user rather than a fix:
a proposal that the finding verifier judges ("The finding verifier
grades"). Every
reviewer gets the same prompt, the round's `brief` printed by
`review_ledger.py start-round`: the command that prints the diff to
review, the story path, and the ledger path to ignore.

The diff of the whole PR is a local one, between the merge base of the
PR's base and the round's head: GitHub refuses a diff of more than
20,000 lines. A deleted file shows in it by its name alone
(`git diff --irreversible-delete`), and the brief gives the command that
reads its old content. A full round reviews that diff; a delta round
reviews the change since the last head, and its brief gives the command
for the whole PR too. `start-round` opens no full or delta round when
the PR's base cannot be read or fetched.

- **`sph-review-edge-case-hunter`** — the diff plus the repo, read-only:
  unhandled boundaries (empty / None / 0 / negative / max inputs, cold
  start, concurrent state, partial failure, retry, cache miss). In a
  delta round it reviews the change since the last reviewed head, still
  walks the boundaries of every function the change touches, and skips
  agent text (`docs/` and `SPHarness/docs/` (except
  `SPHarness/docs/method.md`), `SPHarness/scripts/agent_templates/`):
  "walk every boundary" always finds one more unspecified case in prose.
- **`sph-review-correctness-hunter`** — the diff plus the repo, and the
  story for intent only (what the change means to do, which choices are
  deliberate): what only shows against the repo. Five angles — a
  cross-file tracer (callers and readers of every changed signature,
  key, flag or state), removed behaviour (the guard a deleted line
  carried; a deleted code file is read in its old content, unless the
  story says its whole directory goes), API use and the pitfalls of the project's stack, as
  [docs/project/context.md](../../docs/project/context.md) describes it, wrappers that
  forward less than their callers use, and the enclosing function of
  each hunk. A bug already there that the change — the
  whole PR, not the round's diff — neither adds nor re-exposes is
  reported as `[discuss] Pre-existing:`, at most
  `should-fix`, and asked as "follow-up" / "fix here" when the verifier
  grades it `must-fix`, or `should-fix` in round ≤ 2. Every finding
  carries a `Reproduces when:` scenario, but a breach of a principle: the
  hunter answers for them from round 2 on ("The principles"). Agent text
  is read in full rounds only, for a statement the code contradicts (a
  command, flag, path or key the script does not have) or a breach of a
  principle; never the prose, never `docs/stories/`.
- **`sph-review-fit-auditor`** — the diff plus the repo, the story for
  intent only, and the rule sources: `AGENTS.md`, `CLAUDE.md` and
  `SPHarness/docs/method.md`, `SPHarness/docs/rules.md`,
  `docs/project/rules.md`, `docs/project/context.md`.
  Code only, tests included, in round 1 only (see "Rosters"); agent text
  for the principles alone, which it answers for ("The principles"),
  never `docs/stories/`. Six checks, each with its evidence line in place of a runtime scenario:
  a written rule broken (`Rule:`, the sentence quoted — the layer
  boundary, a bypassed single source of truth, the async and error
  rules, an added suppression, the test infrastructure rule), an
  existing mechanism re-implemented (`Duplicates:`), code left without a
  user (`Leftover:`), needless complexity (`Simpler:`), wasted work
  outside test code (`Cheaper:`), and a symptom patched where the cause
  sits elsewhere (`Deeper fix:`, always `[discuss] Altitude:`, asked as
  "fix" / "follow-up" / "skip"). An added `# pragma: no cover`,
  `# type: ignore` or `noqa` is a `[discuss]` question; a routine one
  passes — a `# type: ignore[<code>]` or `# noqa: <code>` the repo
  already carries, with the same code, on the same kind of statement,
  as the `# type: ignore[import-not-found]` of a sibling import in
  `SPHarness/scripts/` or `SPHarness/tests/`. A `# pragma: no cover` is always asked.
- **`sph-review-acceptance-auditor`** — the diff plus the story, two
  questions only: a traceability matrix of the acceptance criteria
  (implemented? tested? — a criterion verified by a named manual check
  is audited by doing that check on the diff), and any deviation from a
  `Contracts` entry — a must-fix, a contract being binding. It does not
  re-litigate the design, and never reads the PR body (below).
- **`sph-review-regression-proof`** (bug × product lane) — the diff plus
  the diagnosis story: does the fix remove the diagnosed cause, with a
  red test whose output the story records? See
  [lanes/bug-product.md](lanes/bug-product.md).

**The PR body is not evidence.** It holds the summary, the `Fixes #`
line, the story link and what `create_pr.py` writes
([rules.md](rules.md), "Pull requests"). No reviewer reads it for proof,
and what it shows or lacks is never a finding.

## The code-review loop

The implement agent conducts the review of its own PR; it never reviews
the code and never judges a finding. What is deterministic is a
subcommand of `SPHarness/scripts/review_ledger.py`; what needs judgment stays
with the agent — merging the reviewers' findings, fixing, wording the
follow-up issues, talking to the user. The loop is

```text
repeat:  review_ledger.py next-round   →   do its `action`
```

| `action` | What the agent does |
|---|---|
| `review` | `start-round` (syncs the branch with origin, opens the round, names the `roster` and the reviewers' `brief`); spawn the roster; merge the findings and pipe them to `consolidate` (it keys them and writes the verifier's input files); spawn the finding verifier; pipe its answer to `add` (`add --fallback` when it gave none) |
| `triage` | `triage` applies the default decisions and lists in `settled` what they settled without asking, which the agent shows without waiting; the user is asked only what `user` lists (each finding shown with its title and a link to its `where`), each answer recorded with `set`; `close-round` commits the ledger |
| `fix-then-review` | fix exactly the `findings` listed (proven by tests, the same gates) and commit; the next `start-round` pushes |
| `fix-then-finish` | a factory task whose reviews are over: fix the `findings` listed, commit, then `cap --decision fixed`; the fix is not reviewed |
| `ask-user` | show the `findings` the `question` names (ID, title, link to `where`), ask the `question` the answer carries — the round cap, or an unverified round — and do the `then` of the option chosen |
| `done` | `followups` lists what the loop leaves behind; the agent recommends, the user decides, `followup` files or drops each one; `finish` commits, pushes and posts the PR comment; offer the finish, run as an `sph-finish-task` sub-agent |

A fresh implement session on a branch that already has a PR resumes the
loop from the ledger: `next-round` says where it stands. An answer may
carry a `hint`: it is the next thing to do. Exit 1 is a refusal with an
`error`, exit 2 a corrupt ledger or project settings that cannot give
the prefix ([settings.md](settings.md)).

### Stop rule

These are the product lanes' rules; a factory task follows "The factory
loop" below.

- **Round 1** is a full review. A clean round 1 ends the loop.
- **Round 2** is a full review again, when round 1 accepted a finding.
- **Then delta rounds** — against the last reviewed head — while the
  previous round accepted a finding. A round asked with `--force-full`,
  or one whose base is not an ancestor or is crossed by a merge, is
  full.
- **A `check` round** takes the place of a reviewer round, from round 3
  on, when the fix of the last round touched no code: every changed
  path is text (`docs/` and `SPHarness/docs/` (except
  `SPHarness/docs/method.md`), `SPHarness/scripts/agent_templates/`), or
  the fix left no commit at all (declared with `--fixed-no-commit`). No
  reviewer runs: the verifier alone checks the accepted findings. It counts toward the cap, and a fix that did not
  land reopens its finding. A text-only change after a round that
  accepted nothing is new text, and reviewers read it (a delta round).
- **Every fix is checked** — by a reviewer round or by a `check` round.
  In rounds 1 and 2, a fix that left no commit forces a full round.
- **A clean loop does not end on unreviewed code**: when nothing is left
  to fix but code changed since the last reviewed head, the next action
  is a review. Nor does it end over uncommitted work: `next-round`
  refuses `done` until the worktree is committed.
- **From round 3 on, only must-fix findings are fixed** — or asked
  about. A should-fix found that late is skipped and offered as a
  follow-up issue; a nice-to-have is skipped. A round 3 or later that
  yields no must-fix therefore ends the loop. One exception, at any
  round: a finding the verifier could not prove but calls grave if true
  is asked about (see "Triage buckets").
- **The cap is 4 rounds.** At the cap the user is asked before any
  further fix, with the per-round tally of findings: "fix and run one
  more round" or "finish". The cap is reached only while an accepted
  finding is waiting for its fix — that late, a must-fix or a finding
  the user chose to fix — and it is extended one round at a time.
  "Finish" closes the loop: what is committed afterwards is reviewed
  only if the user asks to review again.

### The factory loop

`start-round` records the task's lane in the ledger (`"lane"`) when it
opens round 1, from the issue's labels; `next-round`, `triage` and `cap`
read it there. A ledger without a lane — one started before, or a
roster chosen by hand with `--bug-product` / `--no-bug-product` —
follows the product rules. A factory lane (`feature-factory`,
`bug-factory`):

- **Round 1** is a full review, triaged as in any lane (round ≤ 2).
- **Round 2** opens only when round 1 accepted a `must-fix`, and is a
  `check` round: the verifier alone checks round 1's accepted fixes,
  whatever paths the fix touched, with or without `--fixed-no-commit`.
- **The end of the reviews** — round 1 accepted findings, none of them a
  `must-fix`, or round 2 is recorded: `next-round` answers
  `fix-then-finish` while an accepted finding is left. The agent fixes,
  commits, and runs `cap --decision fixed` (refused while the worktree
  has uncommitted changes), recorded in `"closed"` with
  `"decision": "fixed"`; the next answer is `done`. Those findings are
  not follow-up candidates; the PR comment says the last fixes were not
  reviewed.
- **A must-fix still present after round 2** → the question "Round 2 is
  the last review of a factory task: … still to fix.", options
  `fix, no further review` (the steps of `fix-then-finish`) and
  `leave as a follow-up` (`cap --decision finish`).
- **An unverified round-2 check** → `keep the fixes unchecked`
  (`cap --decision fixed`) or `leave as a follow-up`
  (`cap --decision finish`); no re-run.
- **Code committed after a round that left nothing to fix** → `done`:
  no round opens, CI judges it.
- `start-round` refuses a round 2 when round 1 accepted no `must-fix`,
  and any round 3; `cap --decision extend` is refused.

### Rosters

`start-round` picks the roster from the round's mode and number and the
task's lane — the one the ledger recorded, else the issue's labels; it
fails when they cannot be read. `--bug-product` / `--no-bug-product`
choose the column by hand.

| Round | Roster | `bug-product` lane |
|---|---|---|
| full, round 1 | edge-case-hunter, correctness-hunter, fit-auditor, acceptance-auditor | edge-case-hunter, correctness-hunter, fit-auditor, regression-proof |
| full, round ≥ 2 | edge-case-hunter, correctness-hunter, acceptance-auditor | edge-case-hunter, correctness-hunter, regression-proof |
| delta | edge-case-hunter, correctness-hunter | edge-case-hunter, correctness-hunter |
| check | no reviewer | no reviewer |

The fit auditor answers for the principles in round 1, the correctness
hunter in every later round that has reviewers, and nobody in a `check`
round ("The principles").

In a delta round the edge-case hunter and the correctness hunter skip
agent text: a text change in such a round is read by no reviewer, and
is left to CI and the user.

The fit auditor runs in round 1 only: its findings are `should-fix` by
design, fixed in round 1 — a confirmed fit-auditor finding is
`should-fix` unless it meets the grid's `must-fix` row, as a breach of a
principle does. What a later
round no longer reports, on the fix it reviews:

- a follow-up candidate — a rule the fix breaks, a duplicate or a
  leftover it adds, a simpler or cheaper form, an altitude question;
- the rare `must-fix` — a rule breach that also fails in normal use (a
  blocking call in the event loop, a cycle that overruns). It now rests
  on the correctness hunter (API use, the pitfalls of the project's
  stack) and the edge-case hunter, neither of which looks for rule
  breaches.

### The finding verifier grades

`sph-review-finding-verifier` (read-only, no shell) runs once per round,
after the consolidation. It reads the files `consolidate` wrote for it
under `.sph/review/<prefix>-<N>/` — the round, the consolidated
findings, the round's diff, the PR description, the ledger, and in a
full round that deletes files their old content (`deleted.patch`, which
it searches and never reads whole) — plus the code and the story, and returns one JSON object: per finding a **verdict**
(`CONFIRMED` / `PLAUSIBLE` / `REFUTED`, with `file:line` evidence), a
concrete `reproduces_when`, the final severity **`graded`**,
`needs_user`, `settled`, `grave_if_true` and a **relation** to the ledger (`NEW` /
`DUPLICATE` / `REOPENS` / `FLIP-FLOP`); a `RESOLVED` / `STILL-PRESENT`
check of every `accepted` finding; and `dropped`, the reviewer findings
the consolidation left out (`add` refuses such a round). In a `check`
round it runs alone: its checks are the round.

`graded` is final, in both directions, by the severity grid of its
prompt (`severity_grid` in `SPHarness/scripts/agent_templates/_macros.md.j2`).
`add` enforces what follows from the grid: `must-fix` requires the
verdict `CONFIRMED`, and a finding without a verdict or without a
scenario is `nice-to-have` (the findings of the acceptance auditor, the
regression-proof reviewer and the fit auditor need no scenario, nor does
a breach of a principle).

- A breach of a principle (a title that starts with `Principle:`, after
  an optional `[discuss] `) always gets a verdict. `add` refuses a
  `CONFIRMED` one that is not `must-fix` with `needs_user: true`, a
  `PLAUSIBLE` one without `grave_if_true: true`, one with no verdict and
  one marked `settled`: each of them would miss the user. It refuses a
  breach related to a finding that is not about a principle, or repeating
  one that the user never answered, for the same reason: such a breach is
  `NEW`. The title is read from the consolidation, not from the verifier's
  answer. A breach is merged only with another finding about the same
  breach.
- A `CONFIRMED` finding of the fit auditor is `should-fix`, with or
  without a scenario — `must-fix` only by the grid's `must-fix` row,
  and never lowered as "harmless". One that is `PLAUSIBLE` or `REFUTED`
  and has no scenario is `nice-to-have`: its evidence is readable.
- A pre-existing bug (a title that starts with `Pre-existing:`, after an
  optional `[discuss] `) is at most
  `should-fix`, and a question for the user unless it is refuted —
  asked when it is `should-fix` in round ≤ 2; graded `nice-to-have`, it
  is rejected like any other.
- The **source of a merged entry** is the first of its reviewers, in
  roster order, whose findings need no scenario; when none is, the
  first in roster order. The verifier can then confirm the rule or the
  gap while refuting another reviewer's scenario, and `add` still
  accepts the entry above `nice-to-have`. A `Pre-existing:` finding is
  never merged with one that says the change introduced the bug: both
  go to the verifier.

- `needs_user` marks a choice that is still open and is the user's. A
  pre-existing bug, an `Altitude:` finding and an added suppression are
  always a question, and so is a breach of a principle. A finding tagged `[discuss]` is a question when its
  fix changes what a story Contract or an acceptance criterion promises,
  or adds a behaviour to it (a new output or refusal of a command that
  has a Contract), when two credible fixes differ in observable behaviour
  and the story does not say which, when the evidence shows that a choice
  the story records breaks something, or when the verifier is in doubt.
  Else it is a fix: the code is brought in line with what the story says,
  or the story gets the sentence that says what right code already does.
  A finding without the tag is a defect to fix, and a question only when
  every credible fix contradicts the story's text.
- `settled` marks a fix that settles a choice: a `[discuss]` turned into
  a fix, a fix that edits the story's Contracts, criteria or Decisions,
  or one picked among credible fixes that differ in observable behaviour.
  Its `note` gives the choice and the alternative set aside; `add`
  refuses it without one.
- `PLAUSIBLE` means "consistent with the code, not provable by reading
  it": the doubt caps the finding at `should-fix`. The cap is about
  certainty, not gravity, so when the finding would be `must-fix` if it
  were true the verifier sets `grave_if_true`, and the user is asked.
- **An unverified round** — the verifier gave no usable answer, twice —
  is recorded with `add --fallback`: every finding keeps its reported
  severity, none is refuted, no accepted finding is checked. Triage then
  asks the user about its must-fix findings, and its should-fix ones in
  rounds 1 and 2; the rest gets the default of its severity. The
  findings accepted earlier stay unchecked, which `next-round` raises as
  a question once nothing else is left to fix.

### Triage buckets

`review_ledger.py triage` puts each open finding in the first bucket
that matches, and applies its default. "Round" is the round being
triaged, not the one that first reported the finding.

| # | Bucket | Content | Default |
|---|---|---|---|
| 1 | `Discuss` | `needs_user`, and `must-fix`, or `should-fix` in round ≤ 2 | the user decides |
| 2 | `FLIP-FLOP` | undoes an earlier fix, or re-raises what the user rejected — and `must-fix`, or `should-fix` in round ≤ 2 | the user decides |
| 3 | `Unverified` | a finding of an unverified round — and `must-fix`, or `should-fix` in round ≤ 2 | the user decides |
| 4 | `Grave if true` | verdict `PLAUSIBLE` with `grave_if_true`, at any round | the user decides |
| 5 | `Dropped by verifier` | verdict `REFUTED` | rejected |
| 6 | `Late should-fix` | `should-fix` in round ≥ 3 | rejected — a follow-up candidate |
| 7 | `Blocking` | `must-fix`, or `should-fix` in round ≤ 2 | accepted — fixed |
| 8 | `Nice-to-have` | the rest | rejected |

The user is asked only about the first four, in one batch of closed
questions. The first three never hold a `nice-to-have`: it goes to
`Nice-to-have` and is rejected without asking at every round, a
question, a flip-flop or a re-raised rejection included; a re-raised
finding the user had left for a follow-up stays a follow-up candidate.
Such a default rejection keeps the user's decision: a later re-raise of
a finding the user rejected is still a re-raised rejection.
From round 3 on they hold only `must-fix` findings: a `should-fix` goes
to `Late should-fix` whatever else it is.

**What was settled without asking.** A `settled` finding that the
default accepts is fixed like any other, and is listed for the user, in
the `settled` of `triage` for its round, in that of `finish` for the
whole loop. It is information: the loop does not wait. The user may
change one of them until the merge, as often as they want, on a closed
loop too: `set` takes it as it takes an open finding, the agent makes the
change or undoes the fix and commits it, then runs `close-round`, and
`next-round` says what follows. While a round is being reviewed, `set`
waits for its `add`. A finding the user decided leaves the list:
a later default does not bring it back.
One left unfixed when the user stopped the loop is in the list of
`finish`; the agent says that it is not fixed. One that the default
skips (a `nice-to-have`, a `should-fix` from round 3 on) is never in it:
nothing was chosen for the user.

Three kinds of question have their own options. A breach of a principle
is asked "fix" / "keep it: the principle is knowingly broken here", in
every lane and with no "follow-up"; "keep it" is listed first when the
user already kept this breach, and is recorded with
`set --to rejected --by user`: the ledger is the record, the story is not
edited. The question that stops the loop follows the same rule: for a
breach still to fix it offers "keep it" in place of a follow-up, and
`cap --decision finish` records it as the user's. A pre-existing bug is
asked "follow-up" (listed first) / "fix here", an altitude finding
"fix" / "follow-up" / "skip"; in a `bug-product` task these two are asked
"follow-up" / "skip" only. "Follow-up" is recorded with
`set --to rejected --by user --followup`. A flip-flop or a re-raised
rejection recommends keeping the earlier decision: "follow-up" when the
user had left the finding for a follow-up, "skip" otherwise.

### The ledger

`docs/stories/<prefix>-<N>.review_ledger.json`, written only by
`SPHarness/scripts/review_ledger.py`. Findings get stable IDs (`F-<NNN>`) and a
state history: `open` → `accepted` / `rejected` (by `user`,
`default-skip` or `verifier`); `accepted` → `resolved` (check) or back
to `open` (still present / reopened); `accepted` / `resolved` by default
back to `open` when the user changes a choice settled without asking,
then from any of the three states when they change it again;
`rejected` by the user → `open`
when a reviewer challenges it in changed code; `accepted` / `resolved`
(or `open`, when reopened in the same round) → `superseded` when a
FLIP-FLOP that undoes it is accepted. Repeats of decided findings are
suppressed as duplicates.

The round lifecycle is git: a committed ledger is a finished round; a
dirty ledger is an unfinished round — or, once the round is recorded,
decisions or follow-up records not yet committed, which `next-round`
sends back through `triage`.

### Follow-ups and the end of the loop

`followups` lists what the loop leaves behind: the late should-fix
findings, the findings accepted and left unfixed when the user stopped
the loop (in a factory task, every finding still accepted; none after
`cap --decision fixed`; a finding the user changed after the stop is not
one), the findings the user left for a follow-up (`set --followup`,
`why: "user-follow-up"`), and the story's discovery lines (`D-<n>` under
`### Found during implementation`; a line that does not parse is listed
in `malformed`). A finding left for a follow-up stays a candidate when a
later round re-raises it and triage rejects it by default; a later
"skip" or "fix" from the user ends it. The agent recommends what to file, group or drop; the
user decides. Each candidate then gets one of two final outcomes:

- **`filed`** — `followup --keys … --title … --kind …`, the body on
  stdin: the issue is created as a sub-issue of the task, blocked by it
  when an item builds on the task's unmerged change (every finding
  does), labelled with the kind given and the task's own target. An open
  issue an interrupted run already filed — same title, body opening with
  `Follow-up of <prefix>-<N>` — is adopted instead of duplicated. A failure
  records nothing, so the candidate is offered again.
- **`dropped`** — `followup --keys … --drop '<reason>'`. "Not yet" is a
  drop with that reason. A dropped candidate is not offered again.

`finish` refuses while a candidate has no outcome. It commits the
ledger, pushes, and posts **one PR comment** — a summary line, the filed
and dropped follow-ups, the ledger table — unless the PR already carries
it.

## Don't confuse the patterns

The plan reviewers and the code reviewers are **disjoint sets**. The
plan reviewers never see the PR; the code reviewers never see the plan
draft (the acceptance auditor, `sph-review-regression-proof`, the
correctness hunter and the fit auditor see the *final* story file, not
the draft). This separation prevents the plan reviewers from drifting into
implementation suggestions and the code reviewers from re-litigating
design.

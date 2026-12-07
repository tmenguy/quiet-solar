# Phase protocols

Each phase's contract: where it runs, what it takes, what it changes,
what it hands to the next phase. Every lane follows this file except
`bug-product`, whose differences are in
[lanes/bug-product.md](lanes/bug-product.md). How to launch a phase is in
[harness.md](harness.md); the pipeline's shape is in
[overview.md](overview.md).

Every phase that ends in a worktree hands off with
`scripts/qs/next_step.py` and prints its `handoff_text`; the user opens
the next phase in a new session.

---

## `setup-task` (`qs-setup-task`)

**Runs on**: the main checkout.
**Input**: free text, a plan file (`--plan <path>`), an existing issue
(`--issue N`), or `--auto` (the issue `what_next.py` picks).
**Does**: the agent writes the issue title and chooses the lane (asking
the user when the request does not name it), then
`python scripts/qs/setup_task.py` does the rest: files the issue
(`--new`, with the lane labels), checks its blockers, creates and pushes
branch `QS_<N>`, creates the worktree `<repo>-worktrees/QS_<N>/` with
copies of the main checkout's caches, renders the agents and pins the
next phase.
**Stops** (exit 3, nothing created) on an open blocker or one closed as
"not planned", unless `--despite-blockers`; or when `--auto` finds
nothing to start. See [issue-links.md](issue-links.md).
**Next phase**: from the lane — `diagnose-task` for `bug-product`,
`create-plan` for the other lanes.

The agent does not analyse the request: the user's text goes into the
issue as it is, and the planner studies it with the full context. It
commits nothing and never switches the main checkout's branch.

---

## `create-plan` (`qs-create-plan`)

**Runs on**: the worktree.
**Input**: the issue (from the task facts).
**Writes**: the story, `docs/stories/QS-<N>.story.md` — written as soon as
the first discussion converges, rewritten on every change, committed at
FINALIZE; the review record, `docs/stories/QS-<N>.plan-review.md`,
when a review ran (findings, their state, the alignment answers). May
write explanation pages under `.qs/explain/` (gitignored). On the user's
yes: follow-up issues, and a split ([split.md](split.md)).
**Output**: a story with `Problem`, `Goal`, `Decisions`, `Contracts`,
`Design`, `Acceptance criteria` (each `AC-<n>` with a `Verified by:`),
`Task breakdown`, and `Notes for the implementer` when a review left
any. Each `docs/agents/` doc the plan makes stale gets an acceptance
criterion to update it or a `Doc-OK: <doc> — <reason>` line.
**Next phase**: from the declared target — `implement-task` for
`target:product`, `implement-setup-task` for `target:factory`.

The planner drives a loop the user steers:

- **DISCUSS** (default) — read the issue and the code; ask intake
  questions only when something is missing (no identifiable code area,
  no definition of done, a design fork); discuss scope, risks and
  acceptance; write the story once it converges. Check the size when the
  plan's shape is known and whenever the scope grows; the split, its
  review and its filing are in [split.md](split.md). Stop and ask first
  when the task has an open blocker or unknown links.
- **REVIEW** (on demand, offered once per stable version) — the plan
  reviewers in parallel; see [adversarial-review.md](adversarial-review.md).
  Round 2 runs by itself, once, when round 1 accepted a `critical`
  finding.
- **TRIAGE** — the planner accepts, rejects (with a reason) or defers
  each finding itself; only `discuss` findings go to the user, in one
  batch; the findings and their state go to the review record. Then
  back to DISCUSS.
- **FINALIZE** (on the user's go) — the alignment check (closed
  questions: the principle first, then the durable decisions and what the
  plan does in concrete cases); if the plan changed since the last review
  or critical findings are open, the planner says so and the user decides
  whether to review again; file the split, if any; commit and push the
  story; hand off.

The planner writes no code. Its edit scope is the story, its review
record and `.qs/explain/`.

---

## `implement-task` / `implement-setup-task` (`qs-implement-task`, `qs-implement-setup-task`)

**Runs on**: the worktree.
**Input**: the story.
**Edit scope**: `implement-task` — `custom_components/quiet_solar/`,
`tests/`, `docs/agents/` and the story; `implement-setup-task` — `scripts/`, `.claude/`,
`docs/`, `.github/`, the harness tests (`tests/qs/`,
`tests/test_quality_gate.py`), top-level config and the story. The
review ledger is written only by `review_ledger.py`.
**Output**: a PR (summary, quality checklist, risk assessment), reviewed
and fixed, its follow-ups offered, and one PR comment summarising the
review.
**Next phase**: `finish-task`.

1. Read the story. When the branch already has an open PR, go straight
   to the review loop (step 5): it resumes from the ledger.
2. TDD, task by task: a failing test, the minimum code, refactor. Record
   discoveries in the story ([issue-links.md](issue-links.md)). When the
   gate reports a stale `docs/agents/` doc the plan did not foresee,
   update the doc or add a `Doc-OK` line to the story. A story that
   turns out to hold several releases may still be split before the PR
   opens, on the user's yes ([split.md](split.md), "During
   implementation"); after that, what is left becomes discoveries.
3. `python scripts/qs/quality_gate.py --impacted` until green (see
   [project-rules.md](project-rules.md) "The quality gate").
4. Commit, push, open the PR with `scripts/qs/create_pr.py`, without
   asking.
5. The review loop: repeat `review_ledger.py next-round` and do its
   action, as [adversarial-review.md](adversarial-review.md) "The
   code-review loop" describes. The agent conducts: it never reviews the
   code or judges a finding itself; the reviewers report, the finding
   verifier grades, the script decides, the user settles what is theirs.
   A fix that would change a `Contracts` entry or an acceptance criterion
   is the user's decision. The loop ends with the follow-up offer and
   `review_ledger.py finish`.
6. Hand off to `finish-task`.

---

## `finish-task` (`qs-finish-task`)

**Runs on**: the worktree, which it removes.
**Input**: the task's PR, if any.
**Does**: a script owns the sequence. With an open PR it waits for CI,
checks that the PR is ready (every check green or skipped, not a draft,
no conflict, nothing in the worktree that is not in the PR), merges the
head it validated, updates the main checkout, re-renders its agents and
refreshes its testmon baseline; then it deletes the remote branch and
removes the worktree. Without a PR, or with a closed one, it only cleans
up.
**Output**: what was merged and removed; after a merge, the issues it
unblocked (`what_next.py --unblocked-by <N>`) with the command to start
one, and a reminder to release when production code changed.
**Next phase**: none. `release` is a separate decision, from the main
checkout.

Launching `finish-task` is the authorization to merge: the agent does
not ask again when CI is green. It stops and asks when CI is red, the PR
cannot merge, the worktree holds local work, or GitHub cannot be read;
it merges past a check only on the user's explicit words.

---

## `release` (`qs-release`)

**Runs on**: the main checkout, independent of any task.
**Does**: `python scripts/qs/release.py --dry-run` prints the tag
(`vYYYY.MM.DD.N`) and the `HEAD` it would release; after the user
approves, `python scripts/qs/release.py --tag <tag> --head <sha>` bumps
`manifest.json`, commits, tags and pushes, and refuses if the pull moved
`HEAD`. The script refuses a branch other than `main`, a dirty tree, and
local commits `origin` does not have.
**Output**: the tag; GitHub Actions builds the release.
**Next phase**: none.

Always dry-run first, and release only what the user approved. `/release`
runs in the main session (not a sub-agent), because the push needs the
user's approval in the session that does it.

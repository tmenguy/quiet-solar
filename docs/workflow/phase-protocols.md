# Phase protocols

The default flow: every lane follows this document except bug × product,
whose differences are in [lanes/bug-product.md](lanes/bug-product.md).

Each phase's agent is rendered per worktree from a Jinja template
under `scripts/qs/agent_templates/` into `.claude/agents/`, with the
task's fixed facts (issue, branch, worktree, story path, lane) written
in. Agents read what changes during the task (PR, story existence,
issue links) at runtime via `python scripts/qs/context.py`. This
document captures the contract for each phase — inputs, outputs,
hand-off, hard rules.

Each phase is invoked **as an interactive session** via
`claude --agent qs-<phase>` (the launcher form — preferred). The
slash-command form (`/<phase>`) is kept as a **degraded fallback** for
Claude Desktop and any chat without a CLI launcher. See
[overview.md](overview.md) section "Orchestrators are interactive
sessions; sub-agents are parallel fan-out" for the full rationale —
this document does not duplicate it.

---

## `setup-task` (agent: `qs-setup-task`)

**Runs on**: main checkout.
**Inputs**: free text describing a feature, OR `--issue N` to use an
existing GitHub issue, OR `--plan /path/to/plan.md`, OR `--auto` (QS-470:
the most recently unblocked issue, the `pick` of
`scripts/qs/what_next.py`). `--despite-blockers` (with `--issue N`) sets
the issue up even when a blocker is open or was closed as "not planned".
**Side effects**: creates GitHub issue, creates branch `QS_<N>`, creates
worktree at `<repo>-worktrees/QS_<N>/`.
**Output**: launcher command (`scripts/qs/launchers/claude.py`-generated)
the user runs to open a new session on the worktree — or, when the issue
has an open blocker or one closed as "not planned", the exit-3 stop
(QS-470): no branch, no worktree; the blockers and the exact command for
each way forward, no question asked.
**Next phase**: `claude --agent qs-create-plan` in the worktree
(preferred — fresh interactive session), or `/create-plan` as fallback.

**Hard rules**:
- Do NOT analyze, diagnose, or interpret user input. Pass the text
  through to the GitHub issue verbatim. Deep analysis is `/create-plan`'s
  job.
- Do NOT switch the main checkout's branch.
- Do NOT commit or push manually — setup only creates the branch and
  worktree (`scripts/worktree-setup.sh` itself publishes the branch
  via `git push -u`; that script-driven push is expected).

---

## `create-plan` (agent: `qs-create-plan`)

**Runs on**: worktree.
**Inputs**: branch `QS_<N>` (issue resolves from there).
**Side effects**: writes story file to
`docs/stories/QS-<N>.story.md` (written as soon as the first discussion
round converges, **committed only at FINALIZE**). On Claude, may write
alignment-check explanation pages under `.qs/explain/` (gitignored). May
file a follow-up issue through `create_issue.py`, only on the user's
yes. When the task is split (QS-472), also on the user's yes:
`split_task.py` files the later slices as linked issues, retitles the
task's issue to slice 1's title and marks its body.
**Output**: story file with decisions, binding contracts, acceptance
criteria (`AC-<n>`, each with a `Verified by:`), task breakdown, and
adversarial review notes appended — narrowed to slice 1, with a `Split`
section holding the briefs of the later slices, when the task was split.
**Next phase**: `claude --agent qs-implement-task` or
`claude --agent qs-implement-setup-task` in the worktree (preferred —
fresh interactive session), or `/implement-task` /
`/implement-setup-task` as fallback, chosen by the task's declared target
(`target:factory` → `implement-setup-task`, `target:product` →
`implement-task`; QS-321 — never inferred from paths).

**Phase protocol** — a **user-driven mode loop** (DISCUSS / REVIEW /
TRIAGE / FINALIZE), not a linear pipeline. DISCUSS is the durable
default; REVIEW is invoked on demand and repeatable; the story file is
the living document. Questions are closed questions asked with the
question tool (QS-455 — see
[adversarial-review.md](adversarial-review.md) "The planner's three
question moments"):

- **DISCUSS (default)**: read the issue (`gh issue view`), read
  `project-rules.md` / `project-context.md`, glob the relevant code.
  **Intake questions** come first, and only when something is missing:
  no identifiable code area, nothing that says what "done" looks like,
  or a design fork. Then discuss scope/risks/acceptance with the user —
  iterate indefinitely. **Split check** (QS-472): once the shape of the
  plan is known, and again each time the scope grows, the planner checks
  whether the task holds several releases — at least two self-sufficient
  perimeters and a signal — and, if so, proposes a split with the
  `split_task.py --handover` preview; on the user's yes the story is
  narrowed to slice 1 and gains its `Split` section. No split check on
  `kind:bug`: the surplus beyond the minimal fix is offered as an Iceberg
  issue. As soon as the first round **converges** (the
  plan has all required headings — `Problem`, `Goal`, `Decisions`,
  `Contracts`, `Design`, `Acceptance criteria`, `Task breakdown` — or
  the user says "write it"), write the story file and overwrite it on
  every later change; announce it is readable. Run the doc-maintenance
  sub-step (`check_doc_drift.py --paths`). Print the status banner and
  offer REVIEW once per stable version. The story stays uncommitted.
- **REVIEW (invoked)**: spawn the plan reviewers in parallel (one
  message). Round 1 = the **5 global reviewers**; round 2+ = the same 5
  **plus `qs-plan-delta-auditor`** fed an in-context diff + the prior
  round's accepted findings (the notes left out — see TRIAGE). Every
  round also spawns `qs-plan-slice-auditor` (QS-472: is each slice
  self-sufficient, is the order right — or is a split missing), and
  records the `split_hash` of a story that has a `Split` section. Round 2
  runs automatically, once, when
  round 1 accepted a `critical` finding. See
  [adversarial-review.md](adversarial-review.md).
- **TRIAGE**: dedupe via the finding-state model
  (`open`/`resolved`/`rejected`), present deltas first. The planner
  triages the findings **itself** (accept / reject with a reason /
  defer to `Open questions`); only `discuss` findings go to the user, in
  one batch. The rejected list is shown and reopenable. Fold in the
  accepted findings — from round 2 on only the `critical` and `redesign`
  ones: an `improve` or `clarify` one is a note under the review notes,
  except a correction in place (QS-479 — see
  [adversarial-review.md](adversarial-review.md)) — then return to
  DISCUSS.
- **FINALIZE (on confirmed intent)**: first the **alignment check** —
  at least one question, the general principle first, then the durable
  decisions and what the plan does in concrete situations; a diverging
  answer is understood before it is integrated or challenged; growth
  kept out becomes a follow-up, and a decision that changes a rule is
  marked durable (skipped only on "skip alignment", which still marks
  the durable decisions). Then an **advisory** gate (never hard-blocks) — if
  the plan changed since the last review, open criticals remain, or the
  `Split` section changed since the last review (its `split_hash`), the
  agent asks but the user decides. Then, when the story has a `Split`
  section, **file the split**: `split_task.py` files the later slices,
  then retitles the issue, then hands over the issues the task blocks
  (QS-472). Determine `NEXT_PHASE`, chosen by the
  task's declared target (`target:factory` → `implement-setup-task`,
  `target:product` → `implement-task`; QS-321 — never inferred from
  paths; an unusable target STOPs and asks the user), commit + push,
  then emit the launcher payload (preferred,
  `claude --agent qs-implement-task` / `qs-implement-setup-task`) plus
  the slash-command fallback.

**Hard rules**:
- Do not write code in this phase.
- Edit scope is the story file — written during DISCUSS/TRIAGE,
  committed only at FINALIZE — plus, on Claude, explanation pages under
  `.qs/explain/` (gitignored).
- Never skip the adversarial review for a plan you intend to ship.

---

## `implement-task` / `implement-setup-task` (agents: `qs-implement-task`, `qs-implement-setup-task`)

**Runs on**: worktree.
**Inputs**: story file from `create-plan`.
**Side effects**: writes code under `custom_components/quiet_solar/` and
`tests/` (or `scripts/`, `.claude/`, etc. for `implement-setup-task`);
auto-commits, pushes, opens PR after green quality gate; then runs the
**review loop** on that PR in the same session and records every round
in the review ledger `docs/stories/QS-<N>.review_ledger.json` (via
`scripts/qs/review_ledger.py`); may file follow-up issues through
`create_issue.py`, only on the user's yes (QS-471); may split the story
before the PR opens, through `split_task.py`, only on the user's yes
(QS-472).
**Output**: PR opened with quality checklist and risk assessment,
reviewed, fixed, its follow-ups offered as linked issues, and summarised
in one PR comment.
**Next phase**: `claude --agent qs-finish-task` in the worktree
(preferred — fresh interactive session), or `/finish-task` as fallback.

**Phase protocol**:
1. Read story file. Confirm branch state. **Resume**: when the branch
   already has an open PR, skip the implementation and go to the review
   loop (step 6).
2. TDD: write failing tests → implement minimum code → refactor.
   **Split before the PR** (QS-472, never on `kind:bug`): a story that
   turns out to hold several releases can still be split, at a green
   point of the TDD cycle — a local commit S of everything, the split
   proposal, the story narrowed to slice 1, one `qs-plan-slice-auditor`
   pass, the removal of the code that leaves slice 1, then
   `split_task.py`. Once the PR is open there is no split: what is left
   becomes follow-ups.
3. Present a short implementation summary (files modified, design
   decisions, risks) and go straight to the gate — no confirmation.
4. **ALWAYS** run the impacted inner-loop gate
   (`python scripts/qs/quality_gate.py --impacted`) before commit/PR —
   it proves the *changed lines* are 100% covered in seconds and
   self-heals a drifted testmon baseline automatically (no manual file
   deletion ever). Do **not** run, or substitute, the full gate
   locally: the whole-repo 100% gate runs authoritatively in **CI** on
   every PR, and detecting coverage lost in *unchanged* code is **CI's
   exclusive job**. The only local full-gate run is an explicit user
   request. On an `--impacted` failure, fix the **code/tests** — never
   reach for the full gate to diagnose; escalate only after 2–3
   attempts. For change sets touching any `tests/qs`-pinned non-Python
   file (agent files, commands, workflow docs,
   `.claude/settings.json`) — even when Python files changed too —
   also run `python scripts/qs/quality_gate.py --quick tests/qs`
   before commit (testmon cannot see non-Python files).
5. Auto-commit, push, open PR. No confirmation prompt — authorized by
   the workflow.
6. **Review loop** (QS-455 — see
   [adversarial-review.md](adversarial-review.md) "The code-review
   loop"). Repeat `review_ledger.py next-round`, then do its action:
   - `review` — open a round (`start-round`), spawn **in parallel**
     exactly the reviewers it returns — none in a `check` round, opened
     when the last fix touched no code — consolidate, run the
     doc-maintenance audit (not in a `check` round),
     spawn `qs-review-finding-verifier` once — a sequential post-pass
     that grades every finding — and record the round (`add`);
   - `triage` — `triage` applies the default decisions; the user is
     asked, in one batch of closed questions, only what is theirs to
     decide (`Discuss`, `FLIP-FLOP`, `Unverified`); `check-round`;
     commit the ledger alone;
   - `fix-then-review` — fix exactly the accepted findings (TDD, the
     same gates), commit, push once (the ledger commit and the fix
     together);
   - `ask-user` — the round cap (4, extended only while a `must-fix`
     is waiting for its fix) or an unverified round: the user chooses,
     `cap` records it;
   - `done` — commit the ledger, push, the follow-up offer (the late
     should-fix findings, the findings left unfixed at a stop and the
     story's `### Found during implementation` discoveries, pre-sorted,
     in one question; filed as sub-issues of the task only on the user's
     yes), then post one PR comment (summary, the filed and unfiled
     follow-ups, the ledger table).
7. Hand off: emit the launcher payload (preferred,
   `claude --agent qs-finish-task`) plus the slash-command fallback
   (`/finish-task`).

**Edit scope**:
- `qs-implement-task`: `custom_components/quiet_solar/**`, `tests/**`,
  plus the story file (for progress notes).
- `qs-implement-setup-task`: `scripts/qs/**`, `.claude/**`,
  `docs/**`, `.github/**`,
  top-level config files, plus the story file.
- Both: the review ledger is written only through
  `scripts/qs/review_ledger.py`.

**Hard rules**:
- No code without a failing test first.
- No commit without a green quality gate.
- Coverage below 100% is a hard block. No `# pragma: no cover` without
  explicit user authorization.
- In the review loop the agent is the conductor, not a reviewer: it
  never reviews the code itself and never decides a finding itself —
  the reviewers report, the finding verifier grades, `review_ledger.py`
  decides, the user settles the rest.
- Reviewer spawning must be parallel, not serial — the finding verifier
  is the one sequential post-pass.
- A fix that would add or change a story Contract or an acceptance
  criterion is never applied silently: it is the user's decision.

---

## `finish-task` (agent: `qs-finish-task`)

**Runs on**: worktree (until cleanup, then transitions out).
**Inputs**: PR number if one exists — `pr_number` may be null (the
no-PR abandon/cleanup path, Case A in the agent), in which case merge
logic is skipped entirely.
**Side effects**: merges the PR as soon as its CI is green, without
asking; deletes branch on origin, removes worktree.
**Output**: confirmation, with what this merge unblocked (QS-470) when
the PR is merged; user is directed to `/release` if appropriate.
**Next phase**: `/release` from the main checkout (independent), or
`claude --agent qs-release` if the user prefers the interactive form.
Note that `qs-finish-task` does **not** call
`scripts/qs/next_step.py --next-cmd release` to build a launcher
payload — release lives on the main checkout, which is a different
workspace, and the user invokes it manually. The agent body still
mentions both `/release` and `claude --agent qs-release` in plain prose
as alternatives (see QS-175 OUT OF SCOPE).

**Phase protocol**:
1. Show PR summary.
2. Wait for CI and check the PR is ready (QS-485):
   `python scripts/qs/pr_ready.py --pr <PR> --work-dir <wd> --wait 180`,
   in the foreground, run again while it answers `pending` — at most 10
   runs (about 30 minutes), then ask the user: keep waiting, stop, or
   merge anyway (`--admin`, on the user's explicit words only). Every
   check must pass or be skipped, and the PR must be open, not a draft,
   free of conflicts, with the worktree holding nothing that is not in
   the PR. A red CI, a PR that cannot be merged, local work or GitHub
   unreadable → STOP, nothing touched. On the merged paths (already
   merged, or merged meanwhile) the same script looks for local work
   the forced cleanup would destroy, and the agent asks first.
3. Merge on a `ready` verdict, without asking — launching `finish-task`
   is the authorization: `gh pr merge --merge --match-head-commit
   <head_sha>`, the commit the script validated.
4. Refresh the `--impacted` baseline (QS-276): capture `MAIN_DIR` (via
   `git worktree list --porcelain | head -1`) **before** cleanup,
   update the main checkout (`fetch` + `checkout main` + `pull
   --ff-only`), then refresh the testmon DB via
   `quality_gate.py --seed-testmon` — detached/best-effort, never
   blocking cleanup. A failure or stale baseline is safe (new worktrees
   just run more tests). QS-286: the detached run now emits a completion
   signal — it redirects to `.testmondata.seed.log` and writes a
   `.testmondata.seed-status` marker when done; poll it from the main
   checkout with `quality_gate.py --seed-testmon-status` (0 = safe to
   close, 4 = still running, 1 = rerun, 3 = no readable status).
5. Delete remote branch (safety check: refuse if branch is
   `main` / `master`).
6. Run `python scripts/qs/cleanup_worktree.py --work-dir <wd>
   --issue <N> --force` (force because code is safely on main).
7. Report. If merged, show what this merge unblocked
   (`python scripts/qs/what_next.py --unblocked-by <N>`, run before
   cleanup) and the command to start one — start nothing. If merged and
   production code touched, tell the user to run `/release` from main.

**Hard rules**:
- Launching `finish-task` on an open PR is the merge authorization:
  merge only on a `ready` verdict of `pr_ready.py`, with
  `--match-head-commit` — or with `--admin` on the user's explicit words
  in this session, after a fresh local check.
- Never auto-chain to `/release` — it's a separate decision.

---

## `release` (agent: `qs-release`)

**Runs on**: main checkout. Independent of any task.
**Inputs**: none (uses current date for tag derivation).
**Side effects**: bumps `manifest.json` version, commits, tags, pushes
tag.
**Output**: tag `vYYYY.MM.DD.N`; GitHub Actions runs the release
pipeline.
**Next phase**: terminal.

**Phase protocol**:
1. Confirm clean main: `git checkout main`, `git pull`, `git status`.
2. Dry run: `python scripts/qs/release.py --dry-run` → show proposed
   tag → ask for confirmation.
3. Run real: `python scripts/qs/release.py` → bumps manifest, commits,
   pushes, tags.
4. Report tag and version; note that GitHub Actions handles the rest.

**Hard rules**:
- Always dry-run first. Get user confirmation before the real run.
- Refuse to run if `git status` is not clean.

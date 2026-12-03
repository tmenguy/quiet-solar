# Phase protocols — epic × factory lane

This lane **diverges** from
[phase-protocols.md](../phase-protocols.md): an epic is an umbrella
over several tasks, not a task. It has **no implement phase and no
PR**. Its output is a rationale document on `main`
(`docs/epics/QS-<N>.md`) plus the **child issues** whose turn has come.
The flow is:

`setup → decompose → finish`

`setup-task` cuts a **short-lived docs-only worktree** `QS_<N>`,
`decompose-epic` (agent `qs-decompose-epic`) drafts and reviews the
document, files the children, lands the document on `main` and syncs
the epic issue, and `finish-task` only discards the worktree. The epic
issue stays **open** for the epic's lifetime (`scale:epic` is exempt
from the stale bot) — nothing in this lane ever closes it.
`create-plan` and `implement-*` (with its review loop) do **not** run
in this lane; each child is its own task, in its own lane.

The same flow is **re-entered** to file the next wave of children or to
amend the document (see "Re-entry" below).

Each phase is invoked **as an interactive session** via
`claude --agent qs-<phase>` (the launcher form — preferred). The
slash-command form (`/<phase>`) is kept as a **degraded fallback**. See
[overview.md](../overview.md) for the rationale.

---

## `setup-task` (agent: `qs-setup-task`)

**Runs on**: main checkout. Unchanged from the shared contract except
routing: **next phase is `decompose-epic`**, and the worktree it cuts is
a short-lived docs-only one (no PR is ever opened from it).
**Side effects**: creates (or reuses) the epic issue, branch `QS_<N>`,
worktree. `setup_task.py` allows `scale:epic` only for
`--next-cmd decompose-epic` with `target:factory` and a worktree
(`--no-worktree` is refused).
**Next phase**: `claude --agent qs-decompose-epic` in the worktree
(preferred), or `/decompose-epic` as fallback.

**Hard rules**: do NOT analyze or interpret user input — pass it
through to the issue verbatim; decomposition is `decompose-epic`'s job.

---

## `decompose-epic` (agent: `qs-decompose-epic`)

**Runs on**: the epic's worktree.
**Inputs**: branch `QS_<N>` (the epic issue resolves from there).
**Side effects**: writes `docs/epics/QS-<N>.md` (the **only** tracked
file it writes — no story file; on Claude it may also write
alignment-check explanation pages under `.qs/explain/`, gitignored); at
FINALIZE, files child issues, lands the document on `main` by one direct
commit, and edits the epic issue body. May file a standalone follow-up
issue, outside the epic, through `create_issue.py`, only on the user's
yes.
**Next phase**: `claude --agent qs-finish-task` (preferred), or
`/finish-task` as fallback — only after `epic_doc.py land` succeeded.

### Mode selection

At session start run
`python scripts/qs/epic_doc.py status --issue <N> --sync` (it fetches
`origin/main` first, and fast-forwards a reused worktree that is behind
and has nothing local):

| local doc | on `origin/main` | mode |
|---|---|---|
| absent | absent | **DECOMPOSE** — new draft |
| present | absent | **DECOMPOSE** — continue the draft left by an unfinished session; never overwrite it blindly |
| — | present | **RESUME** — continue from the local version when `local_modified` (show `diff`), else from the `origin/main` version |

### DECOMPOSE — the mode loop

The same loop as `create-plan` (DISCUSS / REVIEW / TRIAGE / FINALIZE,
the same banner and the same three intents), on the epic document:

- **DISCUSS** — read the epic issue, glob the relevant areas. Intake
  questions come first, and only when something is missing (the outcome,
  the boundaries, the order). Then discuss
  goal, evidence, design, decisions and the decomposition (each child:
  title, `kind`, `wave`, one-paragraph scope). Write the document from
  the template below as soon as the first round converges; overwrite it
  on every change; it stays uncommitted until FINALIZE. Maintainer
  decisions go into its **Decisions** section, not only into chat.
- **REVIEW** — round 1 the 5 global plan reviewers (`qs-plan-critic`,
  `qs-plan-concrete-planner`, `qs-plan-dev-proxy`,
  `qs-plan-scope-guardian`, `qs-plan-premise-checker`) on the document,
  in parallel; round 2+ plus `qs-plan-delta-auditor` with the in-context
  diff. The scope-guardian and the premise-checker get the epic issue
  body. Round 2 runs automatically, once, when round 1 accepted a
  `critical` finding.
- **TRIAGE** — the `open` / `resolved` / `rejected` finding states,
  recorded in the document's **Adversarial review record**. The
  decompose agent triages the findings itself; only `discuss` findings
  go to the user, in one batch.
- **FINALIZE** — first the alignment check (what each child delivers,
  what is left out, the order; new work kept for later is put to the
  user: inside the epic, a `not filed` row marked `(held back)`; outside it, a note
  in `Decisions` and a standalone issue offered — QS-458), then the create-plan advisory gate (the document changed
  since the last review, or `critical` findings are still `open` → ask
  "ship anyway?"; never hard-block), then the procedure below.

### RESUME

Show the decomposition table (filed vs. `not filed`, and the
`(held back)` rows) and ask what to do:
file the next child(ren), amend the document (a new decision, a
re-plan), or both — then FINALIZE. Also list the open issues that
declare this epic but are missing from the table — a child task's
planner may have filed an attached follow-up — and offer to add each as
a row (QS-458). "Declare" is what `targets.parse_parent_epic` reads: a
`### Parent epic` heading whose first non-empty line is `#<N>`, `<N>`,
`QS-<N>` or `QS-#<N>` (the issue forms write the bare number after a
blank line), or, with no such section, a `Refs #<N>` in any letter
case. Review in RESUME runs **only on the
explicit REVIEW intent**; it is never automatic.

### FINALIZE procedure

1. **Preflight**: `python scripts/qs/epic_doc.py land --issue <N>
   --message "…" --dry-run` must pass before any issue is created.
2. **File the children whose turn is now** —
   **File children just in time**: children are not exempt from the
   stale bot, so a child is filed when its turn comes and the rest stay
   `not filed` rows. Default:
   every `not filed` row of the lowest `wave` that still has a
   `not filed` row that is not `(held back)`; with no `wave` column
   (legacy documents) the maintainer names the rows.
   A row whose child cell starts with `(held back)` is never filed: the
   alignment check marks every row it adds that way, so neither this
   FINALIZE nor a re-run of it after a refusal files it, even when its
   wave is the lowest one left. The mark comes off at a later RESUME, on
   the user's yes. The check adds a `wave` column to a legacy document
   only after the user confirms the waves of the existing rows; after a
   "skip alignment", its rows go to the wave after the last planned one
   — or, with no `wave` column, are appended without a wave (QS-458).
   **Only rows marked `not filed` are filed**, and the document is
   rewritten with the new number **after each issue is created**. Before
   creating one, search for an existing issue with that exact title
   (`gh issue list --state all --search "\"<title>\" in:title"`) whose
   body declares `### Parent epic` `#<N>`, and adopt it instead (covers a
   crash between create and rewrite). Each child is created with
   `python scripts/qs/create_issue.py --title … --body … --labels
   "kind:<k>,target:factory,scale:task[,<the epic's area:* labels>]"` —
   the target is always inherited from the epic, never set per child —
   and a body in the child form of the conventions below.
3. **Land the document**: `python scripts/qs/epic_doc.py land --issue
   <N> --message "…"` — one direct commit on `main`, landing **only the
   epic's own `docs/epics/QS-<N>.md` with the SVGs its `@out` hints
   declare** (`docs/epics/img/QS-<N>-*.svg`), re-rendered in memory by
   `land` with `main`'s renderer; any other changed path, an undeclared
   SVG included, is refused (`out-of-scope`).
4. **Sync the epic issue**: `python scripts/qs/epic_doc.py sync-issue
   --issue <N>`; its JSON must report `state: OPEN`. When the document
   was redesigned and the body states things that are no longer true,
   rewrite it instead — start from the current body
   (`gh issue view <N> --json body -q .body`), edit it to match the
   document, show it to the user, then pipe it in:
   `python scripts/qs/epic_doc.py sync-issue --issue <N> --rewrite-from -
   <<'QS_EPIC_BODY'` … `QS_EPIC_BODY`. The rewrite replaces the whole
   body, then re-adds the rationale link and any missing child line; a
   child ticked in the current body stays ticked; a blank body is
   refused (`empty-body-file`).
5. **Hand off** to `finish-task`, which discards the worktree.

If step 3 fails after step 2 filed children, those children link a
document that is not on `main` yet: stop and report. Re-running
FINALIZE is safe — filed rows are skipped and `land` is idempotent.
Last-resort fallback, documented and never automated: a hand-opened PR
carrying `Refs #<N>` — never through `create_pr.py`, whose
`Fixes #<N>` would close the epic.

### The landing rule

An epic document reaches `main` by **direct commit, landing only the
epic's own `docs/epics/QS-<N>.md` with the SVGs its `@out` hints
declare** (`docs/epics/img/QS-<N>-*.svg`), through `epic_doc.py land`
only — never through `create_pr.py`. `land` re-renders those SVGs in
memory with `main`'s renderer (QS-404), so what lands always matches the
document, whatever the working-tree SVG holds. `land` refuses a non-epic
issue, any other changed path — an undeclared SVG included
(`out-of-scope`) —, a broken diagram (`diagram-error`), a stale
`docs/agents/` doc (`check_doc_drift.py`), and a doc that `main` changed
since the worktree's base (the `conflict` refusal carries the current
`origin/main` content; merge it into the local file, then re-run with
`--merged <path>=<blob>`). Only the doc can conflict: a declared SVG is
derived, so a change `main` made to it is simply re-rendered. The
working tree is never modified before the push is verified, so a failed
run never loses the draft. An amendment to an existing epic document
follows the same rule, or rides a child's own PR when that child changes
the design. See [project-rules.md](../project-rules.md) → "Epic
documents".

### Epic doc template

```markdown
# Epic QS-<N> — <title>

> **Status: <decisions recorded / implementation in progress / …>.**
> `docs/workflow/` remains authoritative for current agent behaviour
> until the children below land.

| | |
|---|---|
| **Issue** | [#<N>](<issue url>) — stays **open** for the epic's lifetime (`scale:epic` is exempt from the stale bot) |
| **Classification** | `scale:epic` × `target:factory` — no `kind` of its own; children carry their own kinds |
| **Branch / worktree / PR** | no PR; a short-lived docs-only worktree, discarded after this document reaches `main` |
| **Live state** | issue #<N>: filed children as `- [ ] #NNN` task-list lines |
| **This document** | the durable rationale: goal, evidence, design, decisions, decomposition |
| **Builds on** | <related epics or documents, or "—"> |

---

## Goal

## Evidence

## Design

## Decisions

<!-- maintainer decisions taken during decomposition, dated -->

## Open questions

<!-- when non-empty: questions left open, each with the provisional answer used -->

## Decomposition

| # | child | kind | wave | issue |
|---|---|---|---|---|
| 1 | <child title> | feature | 1 | not filed |

## Adversarial review record

<!-- per round: reviewers, findings and their open / resolved / rejected state -->

## Doc maintenance
```

The **Decomposition** table is what `epic_doc.py sync-issue` parses:
every table under `## Decomposition` (its `###` subsections included)
whose header has `child` and `issue` columns (`#`, `kind`, `wave`
optional). An issue cell is `#123`, `[#123](url)` or `not filed`;
anything else makes `sync-issue` refuse and write nothing.

### Issue-body conventions

- **Epic issue**: the first line links the rationale document
  (`**Rationale document:** [docs/epics/QS-<N>.md](…/blob/main/docs/epics/QS-<N>.md)`);
  filed children are `- [ ] #N — <child>` task-list lines; unfiled
  children are `- (not filed) <child>` lines under `## Children`.
  `epic_doc.py sync-issue` writes it: by default it adds, never deletes
  or rewrites a line it does not own (ticks and trailing text are kept);
  `sync-issue --rewrite-from -` replaces the body with a new text when
  the epic is redesigned, and still enforces these conventions on it.
- **Child issue**, in order: a link to `docs/epics/QS-<N>.md` on `main`
  as the first line; the child's scope; a `### Parent epic` section
  whose next line is `#<N>`.
- **No other `Refs #…` line anywhere in a child's body.** When the
  `### Parent epic` section is absent, `targets.parse_parent_epic` falls
  back to the **first** `Refs #N` in the body and reads it as the parent
  epic — that is how #370 was wrongly attached to #369.

### Re-entry

To file the next wave, or to amend the document: `setup-task --issue
<N>` (reuses the worktree if one survived) → `decompose-epic` (RESUME)
→ `finish-task`.

**Hard rules**:
- Refuse unless the task is `scale:epic` × `target:factory`.
- The only files written are `docs/epics/QS-<N>.md` and the SVGs its
  `@out` hints declare (`docs/epics/img/QS-<N>-*.svg`), written only
  through `python scripts/qs/mermaid_svg.py render` — plus, on Claude,
  the alignment check's explanation pages under `.qs/explain/`
  (gitignored, never committed).
- Always offer, and recommend, at least one REVIEW round before the first
  land; the FINALIZE gate is advisory (never a hard block).
- Sub-agents are spawned in parallel (one message).
- Hand off to `finish-task` only after `epic_doc.py land` succeeded.

---

## `finish-task` (agent: `qs-finish-task`)

**Runs on**: the epic's worktree. An epic never has a PR, so Case A
(no PR) is always the path. `python scripts/qs/epic_doc.py status
--issue <N>` decides, branching on the probe `status`: if it is **not
`ok`** (offline `git-error`, `undecodable`, `lookup-failed`) → STOP,
show the JSON, and never offer force-delete without a successful probe;
`status: ok` with `safe_to_discard: true` → the landed document is not
"unpushed work", clean up; `status: ok` with `safe_to_discard: false` →
show what would be lost — the `changed` paths and `unpushed_commits`
count the probe reports (notably an unlanded `docs/epics/QS-<N>.md`, but
also any other uncommitted edit or local commit) — and ask. Cleanup runs
`cleanup_worktree.py … --force --delete-branch` so a
re-entry starts fresh from `origin/main`; the remote `QS_<N>` branch is
deleted as for any task. Branch on the cleanup JSON `status`:
`removed-branch-kept` or `branch-checked-out-elsewhere` mean the local
branch was **kept** (read `branch_delete_error`) — report that honestly,
never claim it was removed. An unknown or detached HEAD lands in
`removed-branch-kept` after the worktree is removed, so it is not a
nothing-touched error; a re-run only helps if the worktree directory was
deleted out-of-band while still registered — otherwise clear a transient
git error and run `git -C <main checkout> branch -D QS_<N>` by hand, or
leave a detached/unknown-HEAD branch for the user to decide.
**Output**: "epic session closed — doc on `main`, issue #N stays open".
**Next phase**: terminal until the next re-entry.

**Hard rules**:
- Never close the epic issue.
- Refuse to delete `main` / `master`.

---

## `release` (agent: `qs-release`)

Not part of this lane — an epic ships no code.

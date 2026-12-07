# Bug × product lane — what differs from the default flow

This lane follows [phase-protocols.md](../phase-protocols.md) except for
what is stated here. Fixing a bug is not building a feature: the flow is
diagnose-first.

`setup → diagnose → fix (implement + review loop) → finish`

`setup-task` routes the lane to `diagnose-task`, which replaces
`create-plan`. The fix is implemented by `implement-task`, whose review
loop runs a bug roster.

---

## `diagnose-task` (`qs-diagnose-task`)

**Runs on**: the worktree.
**Input**: the issue (from the task facts).
**Writes**: the diagnosis story, `docs/stories/QS-<N>.story.md` — written
as soon as the diagnosis converges, committed at FINALIZE. May write
explanation pages under `.qs/explain/` (gitignored). May file an Iceberg
issue, and follow-up issues on the user's yes, both with
`python scripts/qs/create_issue.py --parent <N>`; at FINALIZE may close
the issue.
**Output**: root cause, fix plan, red-test spec.
**Next phase**: `implement-task` (a fix) or `finish-task` (closed as
superseded, or no defect), chosen at FINALIZE.

The loop is DIAGNOSE / REVIEW / TRIAGE / FINALIZE: evidence before
hypotheses, hypotheses before the cause, the cause before the plan.

### DIAGNOSE (default)

- **Evidence** — ask the user for production data before theorising,
  picking from the checklists below.
- **Root cause** — read the code, form hypotheses, confirm or eliminate
  each against the evidence. No fix plan until the root cause is stated
  in one sentence with file and function references. With too little
  evidence, ask; staying in DIAGNOSE across sessions is normal. A session
  that finds a diagnosis story already written adopts it and resumes.
- **Reproduction** — demonstrate the hypothesis live when you can, with
  throwaway, uncommitted snippets. Always write the red-test spec: the
  test file, the fixture data derived from the evidence, and the
  assertion that fails today. When no unit test can reproduce the bug
  (timing, hardware, a cloud API), the story says why, names the
  alternative proof, and carries the line `Fallback accepted: <reason>`
  once the user accepts it in the session.
- **Fix plan** — short, derived from the diagnosis: the files it expects
  to touch and a blast-radius statement. Implement may extend the list
  with a reasoned progress note in the story; the review loop flags
  unexplained extra files as must-fix. A diagnosis never splits.
- **Iceberg check** — is the cause local, or the tip of something
  generic? If generic, file one issue labelled
  `kind:feature,target:product`, a sub-issue of the bug, carrying the
  diagnosis and `Supersedes #<N>`; a re-run finds an open issue with that
  marker and reuses it rather than filing a second one. Then the user
  decides: close this bug as superseded, or ship a minimal containment
  fix here.

#### Generic evidence checklist

- exact Home Assistant and integration versions
- timeline; expected against observed; frequency, determinism
- recent changes (upgrades, config edits, Home Assistant core bumps)
- debug-level logs around the incident

#### Quiet Solar evidence checklist

- config-entry options, device setup
- entity histories of the charger, car, solar and grid sensors
- a `custom_components.quiet_solar` debug log
- the solver's inputs around the incident

### The diagnosis story

Sections: **Symptom** · **Evidence** · **Root cause** · **Repro
strategy** · **Fix plan** · **Iceberg check** · **Acceptance** (the red
tests, or the fallback proof with its `Fallback accepted:` line) ·
**Decisions** (one row per choice: decision, why, the alternative
rejected) · **Open questions** when any (each with the provisional answer
used) · **Follow-ups** when any (growth kept out of the fix, each with the
issue offered for it).

### REVIEW / TRIAGE (on demand)

The mechanics of create-plan, with the diagnosis roster: round 1 runs
`qs-diag-root-cause-skeptic` and `qs-diag-fix-minimalist` in parallel;
round 2+ adds `qs-plan-delta-auditor`. Round 2 runs by itself, once, when
round 1 accepted a `critical` finding. The diagnose agent triages the
findings itself; only `discuss` findings go to the user. The questions
come at the same three moments: intake (symptom, expected against
actual, evidence at hand), the `discuss` batch, and the alignment check
at FINALIZE (root cause, fix plan, red test).

### FINALIZE — three exits, each confirmed by the user

Commit the story when it changed. On the fix exit, write it first if it
is not written yet: the fix loop needs it.

1. **Fix** → `implement-task`.
2. **Closed as superseded** (Iceberg): close the issue with
   `gh issue close --comment` naming the superseding issue, whose body is
   now the record of the diagnosis → `finish-task`.
3. **No defect, or cannot diagnose** (works as intended, duplicate,
   evidence exhausted): the user decides whether to close (with the
   rationale) or leave open for more evidence. Either way, post the
   diagnosis so far as an issue comment → `finish-task`.

On exits 2 and 3, when a fix PR is open (`pr_number` from `context.py`),
close it first (`gh pr close <pr_number> --comment "superseded — see
issue"`): finish-task merges an open PR once its CI is green. If that
close fails, stop before the handoff. finish-task then only cleans up;
the issue is already handled.

---

## `implement-task` in this lane

Fixes the diagnosed bug under `custom_components/quiet_solar/` and
`tests/`, with the red-test protocol:

1. Write each specified regression test first. Run each one red with
   `pytest <file>::<test> -v` and record the failure output in the story
   and the PR body: it must fail for the diagnosed reason, not on an
   import or collection error.
2. Apply the minimal fix; run the tests green.
3. Fix at the diagnosed scope: no drive-by refactor or cleanup. Work
   wider than the cause is an `Iceberg:` discovery, never part of the bug
   PR; other work found on the way is a discovery
   ([issue-links.md](../issue-links.md)). A change to the planned file
   list carries a reasoned progress note.
4. With an accepted `Fallback accepted:` line, implement the plan and
   document the alternative evidence in the PR body.
5. Run the impacted gate, open the PR, run the review loop.

### Review loop in this lane

The loop is the shared one ([adversarial-review.md](../adversarial-review.md)
"The code-review loop"); only the roster differs. `review_ledger.py
start-round` reads the lane from the issue's labels and returns it
(`--bug-product` / `--no-bug-product` override it):

- **full round**: `qs-review-edge-case-hunter` (regression is the main
  risk) and `qs-review-regression-proof` (the recorded red output, root
  cause against symptom, diff against plan);
- **delta round**: `qs-review-edge-case-hunter` alone.

`qs-review-blind-hunter` and `qs-review-acceptance-auditor` do not run:
for a bug, acceptance is the red test, which `qs-review-regression-proof`
audits. It receives `explained`, the files a review fix touched after
round 1 and the review ledger, which count as explained in its
diff-against-plan audit. The finding verifier runs once per round, as in
every lane.

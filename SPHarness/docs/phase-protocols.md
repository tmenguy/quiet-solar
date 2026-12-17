# Phase protocols

Each phase's contract: where it runs, what it takes, what it changes,
what it hands to the next phase. Every lane follows this file except
`bug-product`, whose differences are in
[lanes/bug-product.md](lanes/bug-product.md). How to launch a phase is in
[harness.md](harness.md); the pipeline's shape is in
[overview.md](overview.md).

A task runs in two sessions the pipeline starts: the planner's and the
implement agent's. Setup's hand-off is one question with a button; the
plan's has no question of its own: the alignment check is the go for the
implement session. Either way `SPHarness/scripts/next_step.py --launch`
starts the next phase's session in the background, and it starts working
at once. A user who says not to start it yet gets the command without
`--launch`, which starts nothing, and the `message` that says how to
start it by hand. The finish is not a session: the implement session
runs it as a sub-agent ([harness.md](harness.md)).

---

## `setup-task` (`sph-setup-task`)

**Runs on**: the main checkout.
**Input**: free text, a plan file (`--plan <path>`), an existing issue
(`--issue N`), or `--auto` (the issue `what_next.py` picks).
**Does**: `/sph-setup-task` runs in the session that receives it, not as a
sub-agent, so that setup can ask. Before anything is created the agent
proposes the lane (from the request, or from the issue's labels) and a
short name of two or three words, in one question: "Set up as `<kind>` ·
`<target>`, sessions named "`<short name>`", and start the `<phase
word>` session?". The yes covers the setup and the launch; "Change
something" asks what to change, then goes on. Then
`python SPHarness/scripts/setup_task.py --short-name …` does the rest: files
the issue (`--new`, with the lane labels), checks its blockers, creates
and pushes the task's branch `<prefix>_<N>`, creates the worktree
`<prefix>_<N>/` in the worktrees directory of the project settings
(`<repo>-worktrees/` by default, see
[settings.md](settings.md)), fills its `SPHarness/` at the commit the
branch records when the harness is a submodule, and runs the project's
worktree step (`scripts/project/worktree.sh`,
[project-scripts.md](project-scripts.md)) in it, renders the agents, pins the next
phase and starts its session (not with `--no-worktree`).
**Refuses** (exit 2, nothing created) project settings that cannot be
used, a worktrees directory inside the repository that git does not
ignore, or a directory the task's worktree cannot be created in: the
settings directory, or the parent of a worktree git already lists for
the task, which a re-run keeps (the settings directory is then not
checked). A tracked settings file that cannot give the prefix
(`project_prefix`) or the paths (`paths`) stops every setup, a
branch-only one (`--no-worktree`) included; a bad `worktrees_dir` or a broken local file
never stops a branch-only setup.
**Fails** (exit 1) when the project's worktree step exits non-zero, or
when the submodule `SPHarness/` cannot be filled (its origin does not
answer): nothing is pushed, the worktree is removed (its branch kept),
and the next setup creates it again and runs the step again. A worktree
already set up whose submodule is not filled is filled where it is, and kept
if that fails: its setup was killed, or its branch merged the change that
replaces the directory by the submodule. The caches of Python that the
directory left are removed first; with any other file there, the setup stops,
removes nothing, and names the first files and what to do.
**Stops** (exit 3, nothing created) on an open blocker or one closed as
"not planned", unless `--despite-blockers`; or when `--auto` finds
nothing to start. See [issue-links.md](issue-links.md).
**Next phase**: from the lane — `diagnose-task` for `bug-product`,
`create-plan` for the other lanes.

The agent does not analyse the request: the user's text goes into the
issue as it is, and the planner studies it with the full context. It
commits nothing and never switches the main checkout's branch.

---

## `create-plan` (`sph-create-plan`)

**Runs on**: the worktree.
**Input**: the issue (from the task facts).
**Writes**: the story, `docs/stories/<prefix>-<N>.story.md` — written
as soon as the first discussion converges, rewritten on every change,
committed at FINALIZE; the review record,
`docs/stories/<prefix>-<N>.plan-review.md`, when a review or the
alignment check ran (findings, their state, the alignment answers). May
write explanation pages under `.sph/explain/` (gitignored). On the user's
yes: follow-up issues, and a split ([split.md](split.md)).
**Output**: a story with `Problem`, `Goal`, `Decisions`, `Contracts`,
`Design`, `Acceptance criteria` (each `AC-<n>` with a `Verified by:`;
in a product story, a criterion about a doc is a named manual check),
`Task breakdown`, and `Notes for the implementer` when a review left
any. Each `docs/product/` doc the plan makes stale gets an acceptance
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
- **REVIEW** (by itself, once the story is stable and no discussion is
  in progress; or on the user's "review") — the plan reviewers
  in parallel, the lane's roster; see
  [adversarial-review.md](adversarial-review.md). A plan review is one
  round: after it, a correction is read by the check, the delta auditor
  alone ([adversarial-review.md](adversarial-review.md), "What the
  planner does with the findings"); a second round runs only on the
  user's request.
- **TRIAGE** — the planner accepts, rejects (with a reason) or defers
  each finding itself; only the `discuss` findings that change
  behaviour, scope or a contract go to the user, in one batch (the
  filter and the two rejection reasons:
  [adversarial-review.md](adversarial-review.md)), and every breach of a
  principle that no `Principle accepted:` line covers; the findings and
  their state go to the review record.
- **FINALIZE** (by itself, after a clean round; or on the user's
  "finalize") — the alignment check (closed
  questions: the principle first, then the durable decisions and what the
  plan does in concrete cases; every question offers `Don't care, follow
  the plan`, which takes the story's choice); if no review has run, or
  critical findings are open, the planner says so and the user decides
  whether to review; file the
  split, if any; commit and push the story; start the implement session
  without asking.

The planner writes no code. Its edit scope is the story, its review
record and `.sph/explain/`.

---

## `implement-task` / `implement-setup-task` (`sph-implement-task`, `sph-implement-setup-task`)

**Runs on**: the worktree.
**Input**: the story.
**Edit scope**: `implement-task` — the product's paths, the story and
explanation pages under `.sph/explain/`;
`implement-setup-task` — the factory's paths and `docs/`, the story
included. The paths are the setting `paths` and the harness's own places
([settings.md](settings.md)). The
review ledger is written only by `review_ledger.py`.
**Output**: a PR (summary, the `Fixes #` line and the story link — no
evidence: [rules.md](rules.md) "Pull requests"), reviewed and fixed,
its follow-ups offered, and one PR comment summarising the review.
**Next phase**: none — the finish runs inside this session.

Before it starts, the agent reads the project's principles
(`docs/product/principles.md`). When the story, the code it is about to
write or a review fix goes against one that no `Principle accepted:` line
of the story covers, it stops and asks; on a yes it writes that line, in
the commit of the code concerned ([rules.md](rules.md), "Sources of
truth").

1. Read the story. When the branch already has an open PR, go straight
   to the review loop (step 5): it resumes from the ledger.
2. Task by task, every change proven by tests, test-first where the
   project's rules ask for it. Record discoveries in the story
   ([issue-links.md](issue-links.md)). When the gate reports a stale
   `docs/product/` doc the plan did not foresee, update the doc or add a
   `Doc-OK` line to the story. A story that
   turns out to hold several releases may still be split before the PR
   opens, on the user's yes ([split.md](split.md), "During
   implementation"); after that, what is left becomes discoveries.
3. `python SPHarness/scripts/verify.py --commit` until green (see
   [rules.md](rules.md) "The quality gate").
4. Commit, push, open the PR with `SPHarness/scripts/create_pr.py`, without
   asking.
5. The review loop: repeat `review_ledger.py next-round` and do its
   action, as [adversarial-review.md](adversarial-review.md) "The
   code-review loop" describes — for a factory task, round 1 and at
   most a check of its must-fix fixes ("The factory loop"). The agent conducts: it never reviews the
   code or judges a finding itself; the reviewers report, the finding
   verifier grades, the script decides, the user settles what is theirs.
   The user is asked only a choice that is still open and theirs; what the
   review settles without them is listed, and they may change it until the
   merge ([adversarial-review.md](adversarial-review.md), "The finding
   verifier grades"). The loop ends with the follow-up offer and
   `review_ledger.py finish`.
6. Ask "Finish the task? It merges the PR as soon as CI is green." On
   yes, spawn the `sph-finish-task` sub-agent; it returns the JSON of
   `finish_task.py`'s last run. On `done` print the report and, when
   `close_session` is set, run it: the session closes; on `blocked` fix
   what blocks here and ask again; on `question` ask it and spawn the
   sub-agent again with the chosen `run` command; on `error` stop.

---

## `finish-task` (`sph-finish-task`)

**Runs on**: the worktree, which it removes — as a sub-agent of the
implement session (or of a diagnosis that leaves the bug without a fix),
or by hand with `/sph-finish-task`.
**Input**: the task's PR, if any.
**Does**: a script owns the sequence. With an open PR it waits for CI,
checks that the PR is ready (every check green or skipped, not a draft,
no conflict, nothing in the worktree that is not in the PR), merges the
head it validated, updates the main checkout, its submodule `SPHarness/`
included ("When the harness is a submodule", below), re-renders its agents and
runs the project's after-merge step there; then it deletes the remote branch and
removes the worktree. Without a PR, or with a closed one, it only cleans
up. The clean-up runs in this order: the remote branch is deleted; the
sessions the pipeline started for the task, but the one it runs in, are
removed; the worktree is removed (or kept, `--keep-worktree`); their
record is deleted; then the sweep. A run that ends `done`, with the
worktree removed and nothing to act on in its report, has a
`close_session`, the command that removes that last session: the session
that holds the user runs it, without asking. When the worktree cannot be
removed the run ends `error` with the record kept: the rerun removes no
session twice and still finds its own. The sweep removes the sessions
whose worktree is gone, this task's started by hand included, and a
session an earlier finish left open (see [harness.md](harness.md) "The
record, and the sessions' end").
**Output**: what was merged and removed; after a merge, the issues it
unblocked (`what_next.py --unblocked-by <N>`) with the command to start
one, and a reminder to release when production code changed.
**Next phase**: none. `release` is a separate decision, from the main
checkout.

The user's yes to "Finish the task?", their later request to finish it,
or starting `finish-task` by hand, is the authorization to merge: the
agent does not ask again when CI is green. It stops and asks when CI is red, the PR
cannot merge, the worktree holds local work, or GitHub cannot be read;
it merges past a check only on the user's explicit words.

**When the harness is a submodule** (`SPHarness/scripts/harness_submodule.py`):

- The worktree's local work holds also the commits inside `SPHarness/`,
  stashes included, that are on no branch of its origin, and such a
  commit that the PR records. They block the merge, "merge anyway"
  included, and the removal asks first. Push them to a branch of the
  harness's origin, or move `SPHarness/` to a commit that is on one. A
  commit that the PR's base already records never counts: what the task
  did not bring does not block it. An empty `SPHarness/` cannot tell where
  the commit that the PR brings is: it blocks too, and the advice is the
  command that fills it.
- After the merge, the main checkout's `SPHarness/` is brought to the
  recorded commit, before the render. It is left as it is, with a
  `Warning:` line, when it holds work: files not committed, or commits on
  no branch of its origin that the project never recorded. Save the work first, then run
  `git submodule update --init SPHarness`, which takes an unpublished
  commit out of sight. The finish goes on either way.
- When the merge replaces the directory by the submodule
  ([install.md](install.md), "Replace the directory by the submodule"), what
  Python alone wrote in the main checkout's `SPHarness/` is removed, then it
  is filled. With any other file there, nothing is removed, and the
  `Warning:` line names the first files and what to do.
- A submodule that holds no script after the merge, for that reason or
  because git could not finish the download, has nothing to start: the same
  `Warning:` line says that the agents were not rendered and that the
  project's after-merge step did not run, with the command of the render. A
  download that stopped before any file was written is finished by the next
  finish or release.
- A merge of the base moves the recorded commit, not the files: the
  advice on a conflict, and on a worktree left so, names that command.

---

## `release` (`sph-release`)

**Runs on**: the main checkout, independent of any task.
**Does**: `python SPHarness/scripts/release.py --dry-run` prints the tag
(`vYYYY.MM.DD.N`) and the `HEAD` it would release; after the user
approves, `python SPHarness/scripts/release.py --tag <tag> --head <sha>` runs
the project's release step (`scripts/project/release.sh`), which writes
the project's version, commits what it changed, tags and pushes, and refuses if the
pull moved `HEAD`. The script refuses a branch other than the project's
base (`base_branch`), a dirty tree, and local commits `origin` does not
have. When the harness is a submodule, its files are brought to the
pulled commit, as after a merge; left as they are for their work, they
make the tree dirty. One that could not be filled does not: the release goes
on, with a warning on stderr, and the agents are not rendered. Settings that cannot give the base (exit 2) and a project with no
release step (exit 1) stop it before the pull. See
[project-scripts.md](project-scripts.md).
**Output**: the tag; what it starts (a release workflow, say) is the
project's.
**Next phase**: none.

Always dry-run first, and release only what the user approved. `/sph-release`
runs in the main session (not a sub-agent), because the push needs the
user's approval in the session that does it.

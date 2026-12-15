# Issue links, follow-ups and discoveries

Read this when you file an issue from a task, record a discovery, or need
to know what blocks an issue. Splitting a task into slices is in
`SPHarness/docs/split.md`.

## The two links

The relations between issues are GitHub's own links, never a convention
in the issue's text:

- **sub-issue** — filiation: the task an issue was born from. Every
  issue the pipeline files from a task (a follow-up, a discovery, an
  Iceberg issue, a slice) is a sub-issue of that task.
- **blocked by** — order: the issue cannot start before the other one is
  closed. A free discovery stays unblocked, startable at once.

A parent closes when its own PR merges, while its children may still be
open.

An issue is **blocked** when at least one of its blockers is open. Read
the blockers and their states; never trust the issue's dependency
summary or the `is:blocked` search, which lag after a write.

## Commands

- `python SPHarness/scripts/create_issue.py --title … --body … --labels …
  --parent <N> [--blocked-by <M>]` files an issue and links it in the same
  command. Exit 3: the issue exists but a link failed; retry with
  `issue_links.py add`.
- `python SPHarness/scripts/issue_links.py add --issue <N> [--parent <P>]
  [--blocked-by <M>]` adds links; `remove --issue <N> --blocked-by <M>`
  removes "blocked by" links. It is the only writer of links.
- `python SPHarness/scripts/context.py` reports the current task's `parent`,
  `parent_story`, `open_blockers` and `links_state` (`github`, or
  `unknown` when the links could not be read).
- `python SPHarness/scripts/issue_links.py strip-text-copy --issue <N>` prints
  the obsolete `qs-links` block an old issue may carry in its body;
  `--apply` removes it. Nothing reads that block.

## Follow-ups

- Nothing is filed without the user's yes.
- A follow-up's body opens with `Follow-up of <prefix>-<N>`, then
  `## Why this exists`, `## Scope`, `## Done when`: it must make sense on
  its own, months later.
- The implement agents offer their follow-ups at the end of the review
  loop, in one question: the late should-fix findings, the findings left
  unfixed when the user stopped the loop, the findings the user left for
  a follow-up (`review_ledger.py set --followup`), and the session's
  discoveries.
  `review_ledger.py followups` lists them; `review_ledger.py followup`
  files a group as one sub-issue (writing the opening line itself) or
  drops it with a reason, and records the outcome in the ledger. A
  finding is blocked by the task; a discovery only when it builds on the
  unmerged change.
- In a bug lane, work wider than the fix is a discovery titled
  `Iceberg: …`: filed alone, `kind:feature`, with the bug's own target.

## Discoveries

Work found during implementation, outside the story's scope and not done
now, is one line under `## Follow-ups` → `### Found during implementation`
in the story, committed with the code that revealed it:

```text
- D-<n> — <title> — <what was found, where>. <Blocked by #<N> | Free>.
```

A number is never reused. A discovery later absorbed into the story's
scope is struck through, never deleted.

## Planning on a blocked task

A planning session (`create-plan`, `diagnose-task`) stops before scoping
and asks the user when its task has an open blocker, or when its links
are `unknown`.

## Choosing what to start

- `python SPHarness/scripts/what_next.py` reads the whole graph: first the
  issues a closed blocker freed, most recently freed first, then the five
  most recent issues that never had a blocker. `/sph-what-next` prints that
  table and starts nothing.
- `setup_task.py --auto` sets up its pick: the most recently unblocked
  issue that is not in progress, has no abandoned blocker and declares
  its lane.
- `setup_task.py` stops (exit 3, before any branch or worktree) when an
  issue has an open blocker, or one closed as "not planned" (abandoned;
  "duplicate" and "completed" count as done). `--despite-blockers` sets
  it up anyway. When the links cannot be read, setup goes on with a
  warning.
- After a merge, finish-task shows what the merge unblocked
  (`what_next.py --unblocked-by <N>`) and the command to start one.

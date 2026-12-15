# Issues a planning session files or closes

Read on demand by `sph-create-plan` and `sph-diagnose-task`. Their prompts
say what to offer and when; this file holds the mechanics of three
uncommon steps.

## Filing an issue

For a follow-up (the alignment check), only on the user's yes, and for
the Iceberg issue of a bug.

The title goes in single quotes (a `'` inside it is written `'\''`) and
the body in a quoted heredoc, so that the shell expands neither
backticks, `$` nor quotes:

```bash
python SPHarness/scripts/create_issue.py --title '<title>' --labels "<labels>" --parent <N> --blocked-by <M> --body "$(cat <<'ISSUE_BODY'
<body>
ISSUE_BODY
)"
```

`--parent <N>` makes it a sub-issue of the task. Drop `--blocked-by <M>`
when the issue is free to start. Read the JSON the command prints, not
its exit code alone:

- **0** — filed and linked: write `issue_number` next to the story's
  entry.
- **3** — the issue exists (`issue_number`) but a link failed. Retry
  once with
  `python SPHarness/scripts/issue_links.py add --issue <X> --parent <N>` (plus
  `--blocked-by <M>`), and tell the user what is still missing.
- **1** — nothing was filed: say so, and keep the entry without a
  number.

When `issue_links.py add` prints `failed` links (exit 1), show them with
their `detail` and keep the issue's number: the script never re-parents
an issue that already has a parent.

### Do not file twice

A previous run may have filed the issue and stopped before writing its
number in the story. Before filing, look for it:

- **a follow-up** — an open issue with that exact title whose body opens
  with `Follow-up of <prefix>-<N>`:
  `gh issue list --state open --search "\"<title>\" in:title" --json number,title,body`
- **the Iceberg issue** — an open issue whose body holds
  `Supersedes #<N>`, with exactly that number; not by title, which a
  re-run may word differently:
  `gh issue list --state open --search "\"Supersedes #<N>\" in:body" --json number,title,body`
  Take the oldest (lowest number) when several match.

When one exists, adopt it: link it with `issue_links.py add`, as above,
instead of filing a second. Any other match — closed, another title,
another task — is ignored.

## Leaving a bug without a fix

`sph-diagnose-task` ends without a fix in two cases. Both offer the
finish ("Finish the task? It removes the worktree and the remote
branch."), run as an `sph-finish-task` sub-agent on the user's yes, which
then only cleans up.

- **Superseded** — the Iceberg issue replaces this bug. Close this issue
  with a comment that links the superseding one
  (`gh issue close <N> --comment "…"`). The superseding issue's body is
  the durable record of the diagnosis.
- **No defect, or cannot diagnose** — works as intended, a duplicate, or
  the evidence is exhausted. The user decides: close the issue, with the
  rationale as its comment, or leave it open, awaiting evidence. Either
  way, first post the diagnosis so far as an issue comment: cleanup
  removes the worktree that holds the story.

**An open fix PR.** A fix may already have been tried, the user coming
back to diagnose after its review. Run `python SPHarness/scripts/context.py`:
when `pr_number` is not null, close that PR before offering the finish —
`gh pr close <pr_number> --comment "superseded — see issue"` — because
`finish-task` merges an open PR as soon as its CI is green. If the close
fails, tell the user that the PR is still open and would be merged, and
stop before offering the finish.

**The commit.** When no story was written (an early exit), skip the
commit: the issue comment, or the superseding issue, is the record. The
line printed before the finish offer is then
`✅ Diagnosis posted to the issue (no story file).`

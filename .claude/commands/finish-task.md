---
description: Callable any time. If a PR exists, wait for CI and merge it as soon as it is green (launching it is the authorization), then clean up. Otherwise just clean up the worktree + remote branch.
---

> **Preferred entry**: open a fresh terminal in the worktree and run
> `claude --agent qs-finish-task` (interactive session — you can answer
> the questions it may ask mid-flight: after about 30 minutes of pending
> CI, and the force-delete prompts). It no longer asks "Ready to
> merge?": launching it is the merge authorization.
>
> **This slash command is the degraded fallback** — kept for Claude
> Desktop and any chat without a CLI launcher. It spawns a one-shot
> non-interactive `Agent`-tool sub-process; the persona runs to
> completion and returns a final summary, and you cannot interject. This
> is the broken-by-design UX that QS-175 mitigates — we keep the slash
> command **only as a fallback**, not as the primary flow.

Use the **qs-finish-task** subagent to handle this. The subagent
discovers PR + branch + worktree from the current branch name and
branches behavior on whether a PR exists.

Expected outcome:

- **PR exists, open** — waits for CI, merges as soon as everything is
  green, with no question, then removes the remote branch and the
  worktree; the report shows what this merge unblocked, with the command
  to start one (QS-470). It stops, touching nothing, on a red check, a
  PR that cannot be merged (draft, conflict), local work not in the PR,
  or GitHub unreadable. After about 30 minutes of pending CI it asks
  whether to keep waiting, stop, or merge anyway (this fallback cannot
  ask: it stops and reports instead).
- **PR exists, already merged** — skip merge, just clean up branch +
  worktree; asks first when the worktree holds local work. The report
  shows what this merge unblocked.
- **PR exists, closed unmerged** — user authorizes cleanup, then clean
  up.
- **No PR** — fast-path cleanup. If worktree has uncommitted/unpushed
  work, user is shown what would be lost and asked for force-delete
  authorization. Otherwise removed immediately.

Hard rules: never runs the quality gate, merges only on green CI, or
with `--admin` on your explicit words, refuses to delete
`main`/`master`, never auto-runs `/release`.

User request:
$ARGUMENTS

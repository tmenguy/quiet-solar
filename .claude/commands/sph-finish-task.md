---
description: Callable any time. If a PR exists, wait for CI and merge it as soon as it is green (asking for the finish is the authorization), then clean up and remove the task's sessions. Otherwise just clean up the worktree + remote branch.
---

This command runs the finish phase as a sub-agent in this session, in
one shot: it cannot ask you questions. When a decision is needed (CI
still pending after 30 minutes, local work that would be lost, a PR
closed unmerged), it prints the question with the command for each
answer, and stops. For an interactive session, run
`claude --agent sph-finish-task` in the worktree.

The implement session offers the finish itself ("Finish the task?") and
runs it the same way: this command is for a finish asked for by hand.

Use the **sph-finish-task** subagent to handle this. Pass the user's full
request verbatim as the task description, and print its final message as
it is. When `done` has `Worktree removed: …`, Claude Code refuses this
session's next Bash command, whatever it is, then moves its shell to the
home directory: right after printing `message`, before any other tool
call, run `true` once, expect that refusal, and say nothing about it.
When the JSON at the end of that message carries a `close_session` that
is not `null`, ask the user "Close this session?" (`Close it` ·
`Keep it open`); on `Close it`, run `close_session`. On
`Keep it open`, print one line: when `done` has `Worktree removed: …`,
"It stays listed until the next setup, hand-off or finish of any task,
which removes it."; when it has `Worktree kept, …`, "It stays listed
until you remove it: claude rm <id>.", `<id>` being the one in
`close_session`.

User request:
$ARGUMENTS

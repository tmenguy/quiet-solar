---
description: Callable any time. If a PR exists, wait for CI and merge it as soon as it is green (launching it is the authorization), then clean up. Otherwise just clean up the worktree + remote branch.
---

This command runs the finish phase as a sub-agent in this session, in
one shot: it cannot ask you questions. When a decision is needed (CI
still pending after 30 minutes, local work that would be lost, a PR
closed unmerged), it prints the question with the command for each
answer, and stops. For an interactive session, run
`claude --agent qs-finish-task` in the worktree.

Use the **qs-finish-task** subagent to handle this. Pass the user's full
request verbatim as the task description, and print its final message as
it is.

User request:
$ARGUMENTS

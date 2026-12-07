---
description: Create GitHub issue + feature branch QS_<N> + worktree, then print the launcher for the new session. `--auto` sets up the most recently unblocked issue; an open or abandoned blocker stops the setup.
---

This command runs the setup phase as a sub-agent in this session, in one
shot: it cannot ask you questions, so name the lane in your request (bug,
feature, harness bug, harness feature). For an interactive session, run
`claude --agent qs-setup-task` in the main checkout.

Use the **qs-setup-task** subagent to handle this. Pass the user's full
request verbatim as the task description, and print its final message
(the worktree and the launcher for the next phase) as it is.

User request:
$ARGUMENTS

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
request verbatim as the task description. Its answer ends with a JSON
object: never print the JSON itself, act on its `status`.

- `done`: print `message` as it is, outside any code fence. When `done`
  has `Worktree removed: …`, Claude Code refuses this session's next Bash
  command, whatever it is, then moves its shell to the home directory:
  right after printing `message`, before any other tool call, run `true`
  once, expect that refusal, and say nothing about it. Then, when
  `close_session` is `null`, stop. When the user wrote to this session
  while the finish ran, answer them, and stop: the session stays open.
  Otherwise run `close_session`, without asking.
- `question`: print `question`, with the `run` command of each of the
  `answers`, and stop.
- `blocked`: print what the sub-agent said above the block, then
  `message`, and stop.
- `error`: print `message`, and stop.

An answer with no JSON block: print it as it is, and stop.

User request:
$ARGUMENTS

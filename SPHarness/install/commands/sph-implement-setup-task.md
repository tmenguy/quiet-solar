---
description: Implement a dev-environment story (scripts/, .claude/, docs/, .github/, top-level config), proven by tests, pass the pre-commit run (verify.py --commit), open the PR, run the review loop on it.
---

Use the **sph-implement-setup-task** subagent to handle this. It finds
the task from the branch name.

It implements the story, every change proven by tests, inside the
dev-environment paths only, passes
`python SPHarness/scripts/verify.py --commit`, commits, opens the PR,
runs the adversarial review loop on that PR, and offers the finish
(`Finish the task?`), which it runs as an `sph-finish-task` sub-agent.

This command runs the phase as a sub-agent in this session, in one shot,
and the sub-agent cannot ask questions: it stops at the first one the
review loop has for you. For an interactive session, run
`claude --agent sph-implement-setup-task` in the worktree.

User request:
$ARGUMENTS

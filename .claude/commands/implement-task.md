---
description: Implement the story under custom_components/quiet_solar/ with tests first, pass the quality gate (--impacted), open the PR, run the review loop on it.
---

Use the **qs-implement-task** subagent to handle this. It finds the task
from the branch name.

It implements the story with tests first, passes
`python scripts/qs/quality_gate.py --impacted`, commits, opens the PR,
runs the adversarial review loop on that PR, and offers the finish
(`Finish the task?`), which it runs as a `qs-finish-task` sub-agent.

This command runs the phase as a sub-agent in this session, in one shot,
and the sub-agent cannot ask questions: it stops at the first one the
review loop has for you. For an interactive session, run
`claude --agent qs-implement-task` in the worktree.

User request:
$ARGUMENTS

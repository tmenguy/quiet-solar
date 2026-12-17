---
description: Drive the interactive plan-mode loop (discuss / review / finalize), persisting the story file as it converges and running the adversarial review once it is stable, then commit and push.
---

Use the **sph-create-plan** subagent to handle this. It finds the task
from the branch name (`<prefix>_<N>`) and the GitHub issue.

This command runs the phase as a sub-agent in this session, in one shot:
it cannot ask you questions. It works from the issue and from your
request below, and its answer ends where an interactive session would
have asked you something. For an interactive session, run
`claude --agent sph-create-plan` in the worktree.

The phase plans the task into the story
`docs/stories/<prefix>-<N>.story.md` (decisions, contracts, acceptance
criteria, task breakdown), has the plan reviewers attack it once it is
stable, and at finalize commits and pushes it and starts the session of the
next phase (`implement-task` or `implement-setup-task`, by the task's
target).

User request:
$ARGUMENTS

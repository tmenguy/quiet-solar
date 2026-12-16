---
description: Drive the interactive bug-diagnosis loop (diagnose / review / finalize) for the bug × product lane — evidence before hypotheses, root cause before fix plan, red-test spec — then commit the diagnosis story and route to the fix.
---

Use the **sph-diagnose-task** subagent to handle this. It finds the task
from the branch name (`<prefix>_<N>`) and the GitHub issue.

This command runs the phase as a sub-agent in this session, in one shot:
it cannot ask you questions, not even for the production data a
diagnosis usually needs. It works from the issue and from your request
below, and its answer ends where an interactive session would have
asked you something. For an interactive session, run
`claude --agent sph-diagnose-task` in the worktree.

The phase diagnoses the bug (bug × product lane) into the story
`docs/stories/<prefix>-<N>.story.md` — the root cause in one sentence
with its file and function, the fix plan, the red-test spec — has the
diagnosis reviewers attack it once it is stable, and at finalize commits and
pushes it. For the fix it starts the `implement-task` session;
when the bug is superseded or is no defect, it offers the finish
instead, run as an `sph-finish-task` sub-agent.

User request:
$ARGUMENTS

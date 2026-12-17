---
description: Propose the lane and a short name in one question, then create the GitHub issue + feature branch <prefix>_<N> + worktree and start the next phase's session. `--auto` sets up the most recently unblocked issue; an open or abandoned blocker stops the setup.
---

Set a task up from the main checkout. For a dedicated session, run
`claude --agent sph-setup-task` there instead.

Run it yourself, in this session, without the `Agent` tool: setup asks
one question before it creates anything, and a sub-agent cannot ask.
This session's model runs it, which is fine: the work is one script.

Follow the body of `.claude/agents/sph-setup-task.md`; skip its
frontmatter, task facts and reference map. If the file does not exist,
run `python SPHarness/scripts/render_agents.py` first.

User request: $ARGUMENTS

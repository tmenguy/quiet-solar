---
description: Cut a release — bump the project's version (its release step), commit, tag vYYYY.MM.DD.N, push. Runs on the project's base. Always dry-runs first.
---

Cut a release from the main checkout. For a dedicated session, run
`claude --agent sph-release` there instead.

Run it yourself, in this session, without the `Agent` tool: the push of
the project's base and of the tag needs the user's approval given in the session
that runs it, and an approval relayed to a sub-agent does not count.

Follow the body of `.claude/agents/sph-release.md` (`release.py`
re-renders it after each pull); skip its frontmatter, task facts and
reference map. If the file does not exist, run
`python SPHarness/scripts/render_agents.py` first.

User request: $ARGUMENTS

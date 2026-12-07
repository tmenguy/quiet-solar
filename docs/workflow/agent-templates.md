# Agent templates and rendering

Read this before changing an agent, its model or the renderer.

## One template per agent

Each agent is one Jinja template, `scripts/qs/agent_templates/qs-<name>.md.j2`,
that extends `_base.md.j2` and fills its `frontmatter` and `body` blocks
— except the two planners, which extend `_planner.md.j2`, and the two
implement agents, which extend `_implement.md.j2`. Shared prose lives in
macros in `_macros.md.j2`.
`scripts/qs/render_agents.py` renders every template into the gitignored
`.claude/agents/`. The template is the source: an edit to a rendered file
is lost at the next render, and a doc must never link to one (a fresh
clone does not have it).

Rendering prints the task's fixed facts (issue, branch, worktree, story
path, lane) into the orchestrators, so a session starts oriented and the
model never substitutes them itself. Values that change during the task
come from `python scripts/qs/context.py` at runtime. Outside a task branch
the facts render as placeholders (`<N>`, `QS_<N>`, `<worktree>`).

## Delimiters

The renderer uses `[[ ]]` for variables and `[% %]` for blocks, so the
prose's `{{pr_number}}`-style runtime placeholders stay inert; comments
keep `{# #}`. Never write a literal `[[` or `[%` in a template (a Markdown
reference link such as `[[x]](…)` included): it is a template syntax
error.

## When rendering runs

- at worktree birth (`setup_task.py`; a failure stops the setup);
- at every phase handoff (`next_step.py`; a failure warns and the
  handoff continues);
- on the main checkout after a merge (finish-task) and after the pull of
  a release (`release.py`);
- by hand: `python scripts/qs/render_agents.py [--work-dir <dir>]`, once
  on a fresh clone, and after editing a template to check it renders.

Claude Code picks up a re-rendered `.claude/agents/` within seconds.

## Models

Each agent's model and thinking effort come from `scripts/qs/models.py`
and are rendered into its frontmatter; no template sets a model. The
policy has four classes (`deep`, `frontier`, `light`, `fast`), each
mapped to one exact model id in `MODELS` and one effort in `CLASS_EFFORT`.
`_FLAT` gives each agent its class; only the two planning orchestrators
depend on the lane. A template without a policy row fails the render.

- Move an agent to another class: edit its `_FLAT` row.
- Change a class's model: edit its `MODELS` cell.
- Change a class's effort: edit `CLASS_EFFORT`.
- See the resolved table: `grep -h '^model:' .claude/agents/*.md`.

How the model reaches each kind of session is in
[harness.md](harness.md) "Model policy".

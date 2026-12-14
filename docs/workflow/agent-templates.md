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

## Render variables

Every template can use these variables. `build_render_context` resolves
them once per render, except the last four rows, which `render_all` sets
for each agent (its `model` replaces the context's override). A
"placeholder" is what an unbound render prints.

| Variable | Holds |
|---|---|
| `branch` | the worktree's current branch, or `None` |
| `issue`, `title`, `labels` | the bound task's issue number, title and labels, or `None` |
| `lane`, `kind`, `target` | the lane and its two axes, from the labels, or `None` |
| `worktree` | the absolute path of the worktree rendered for |
| `story_file` | the bound task's story path, or `None` |
| `facts_state` | `bound`, `unbound`, or `lookup_failed` (the issue's labels could not be read) |
| `phase_words` | the word of each phase in session titles and setup's question, by phase name |
| `task_issue` | the issue number; placeholder `<N>` |
| `task_branch` | the task branch, `QS_519`; placeholder `QS_<N>` |
| `task_worktree` | the worktree path; placeholder `<worktree>` |
| `task_story` | the story path, `docs/stories/QS-519.story.md`; placeholder with `<N>` |
| `task_ref` | the task's reference, `QS-519`, as in commit subjects and PR titles; placeholder `QS-<N>` |
| `task_ledger` | the review ledger path, `docs/stories/QS-519.review_ledger.json`; placeholder with `<N>` |
| `task_review_record` | the plan-review record path, `docs/stories/QS-519.plan-review.md`; placeholder with `<N>` |
| `project_prefix` | the project's prefix (`project_prefix` of `.qs/settings.json`, `QS` here): the name of the pipeline, and of heredoc markers (`[[ project_prefix ]]_LEDGER`) |
| `branch_form`, `ref_form` | the placeholders `<prefix>_<N>` and `<prefix>-<N>` built from the project's prefix (`QS_<N>`, `QS-<N>` here), for prose about any task |
| `parent_story_form` | `docs/stories/<prefix>-<parent>.story.md`, from the project's prefix |
| `base_branch` | the task's base branch (QS-540): the bound task's `base:<branch>` label, else the project's setting `base_branch` (`main` here); the setting when the render is unbound or the labels could not be read. A template never writes `main` itself ([project-settings.md](project-settings.md)) |
| `base_ref` | `origin/<base_branch>`, for the diffs and the reads of the base |
| `model` | per agent, the model id the policy resolves (or the caller's override) |
| `effort` | per agent, the thinking effort of its model class, or `None` |
| `stem`, `template` | the agent's name (`qs-<name>`) and its template's file name |
| `orchestrator`, `lane_aware` | whether the agent is a phase's orchestrator, and whether its protocol varies by lane |

A template never writes the project's prefix: every task name comes
from `scripts/qs/task_names.py` through these variables (the values
above are this project's). `tests/qs/test_task_names_project.py` fails on a
standalone `QS` anywhere in a template, Jinja comments included. A
past-task reference `QS-<digits>` that stands alone — after the start
of the line, a space, `(`, a quote or a backtick, and before the end of
the line, a space, `` , ; ) ' " ` ``, a `:` that a space or the end of
the line follows, a Jinja-comment close `#}`, or a dot that ends the
sentence — and `QS_SESSIONS_DIR` pass that guard, but only a Jinja
comment may hold them: the text outside one reaches the rendered
agents, which `tests/qs/test_render_agents.py` checks with no
exception. Anything else on either side of a `QS-<digits>` makes it
part of a name or a path (`review_QS-17`, `branch=QS-17`,
`QS-17:main`, `[QS-17]`, `QS-17.story.md`, `QS-17.2.md`,
`.qs/review/QS-17`), which the guard flags.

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

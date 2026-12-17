# The method's rules

The rules every phase of the pipeline follows. The project's part of
each rule, under the same heading, is in `docs/project/rules.md`.
Everything else is read on demand:

| Read | When |
|---|---|
| [overview.md](overview.md) | you need the shape of the pipeline: phases, lanes, who talks to the user |
| [phase-protocols.md](phase-protocols.md) | you need another phase's contract (inputs, outputs, hand-off) |
| [lanes/bug-product.md](lanes/bug-product.md) | the task's lane is `bug-product` |
| [lane-model.md](lane-model.md) | you must decide or question a task's `kind` or `target` |
| [adversarial-review.md](adversarial-review.md) | you spawn reviewers or run the code-review loop |
| [quality-gate.md](quality-gate.md) | a gate run fails in a way its output does not explain, or you change the gate or CI; the project's gate has its own page, `docs/project/quality-gate.md`, when the project has one: `docs/project/rules.md` "The quality gate" links it |
| [issue-links.md](issue-links.md) | you file an issue from a task, record a discovery, or read what blocks an issue |
| [explaining.md](explaining.md) | the user's free answer to a question is a doubt |
| [split.md](split.md) | a task may hold several releases, or its story has a `Split` section |
| [agent-templates.md](agent-templates.md) | you change an agent, its model or the renderer |
| [harness.md](harness.md) | you hand off to the next phase, or a session started as the wrong agent |
| [settings.md](settings.md) | you change the project's paths, where the task worktrees go, the prefix of the task names or the base branch of the tasks, or add a project setting (`.sph/settings.json`) |
| [install.md](install.md) | you put the harness in a project or move it to another version, set up a new machine, or change a file that the harness writes in a project |
| [project-scripts.md](project-scripts.md) | you write or change what the project gives the harness, its bricks in `scripts/project/`: its checks and tests, its part of a worktree's setup, of a merge and of a release |

## Sources of truth

- `AGENTS.md`, `docs/` and `SPHarness/docs/` are the only durable
  context. Never write
  Claude Code auto-memory for this project: it lives on one machine and
  nobody reviews it.
- `AGENTS.md`, at the root, is the one entry file, for every tool: what
  the project is in a few lines, and the way to
  [method.md](method.md). Claude Code reads `CLAUDE.md`, not
  `AGENTS.md`: that file holds the line `@AGENTS.md`. One line is enough.
  What else it holds is the project's: only what is specific to Claude
  Code belongs there, and the instructions for every tool in `AGENTS.md`.
- **What goes where.** What would also be true of another project is the
  harness's, and is said in `SPHarness/docs/`; what is true of this one
  only is the project's: its paths and its prefix in
  `.sph/settings.json`, the rest in its pages. The workflow — the phases,
  the reviews, the common rules — is described in `SPHarness/docs/`
  alone. A page of `docs/project/` completes it: it may make a common
  rule more precise, never change the phases or the reviews. Each thing
  is said once, at its place; another page links to it.
- The docs of a project have fixed places, the same in every project:
  `docs/product/` says what the product is and how it works,
  `docs/project/` says how work is done here, `docs/stories/` holds the
  tasks' stories. `SPHarness/scripts/targets.py` is the one script that
  holds the pages the harness names:

  | Page | | Holds |
  |---|---|---|
  | `docs/project/context.md` | required | what the project is, and its code rules |
  | `docs/project/rules.md` | required | the project's part of the method's rules |
  | `docs/product/principles.md` | required | the principles of the project: the few decisions that every task respects |
  | `docs/project/quality-gate.md` | optional | the project's gate |
  | `docs/product/index.md` | optional | the docs of the product's code, by source file |
  | `docs/product/architecture.md` | optional | the architectural decisions |

  A missing required page stops the render of the agents, and so the
  setup of a task, with an error that names it. A missing optional page
  is never named to an agent. The project organizes the rest of the two
  directories as it wants.
- The principles are the numbered list of `docs/product/principles.md`,
  each opening with its title in bold. Going against one is the user's
  decision, never an agent's: an agent that sees it stops and asks, in a
  question that names the principle. The user's yes is one line in a row
  of the story's `Decisions`, `Principle accepted: <the principle's
  title>`; a breach that a reviewer of the code found is recorded in the
  review ledger instead. Nothing else allows a breach, a decision or a
  contract of the story included. Removing, weakening or reordering a
  principle is a breach of it; adding one is not. One reviewer answers
  for the principles in each review, and the others do not report on
  them ([adversarial-review.md](adversarial-review.md), "The
  principles"). A decision on how the product works goes to that page
  only when every task must respect it, else to the page under
  `docs/product/` that describes its subject.
- A task is GitHub issue `#<N>`, branch `<prefix>_<N>`, worktree
  `<prefix>_<N>/` in the worktrees directory of the project settings —
  `<repo>-worktrees/` by default
  ([settings.md](settings.md)). Its story is
  `docs/stories/<prefix>-<N>.story.md`; its review ledger is
  `docs/stories/<prefix>-<N>.review_ledger.json`, written only by
  `SPHarness/scripts/review_ledger.py`.
- Every task name — branch, worktree directory, session name, story,
  ledger and plan-review paths, commit subject — is built by
  `SPHarness/scripts/task_names.py` from the project's prefix, the setting
  `project_prefix` of `.sph/settings.json`
  ([settings.md](settings.md)). No other script, no
  agent template and no shell script writes the prefix: they take their
  names from that module, or from the render variables
  ([agent-templates.md](agent-templates.md)). The gate enforces it on
  every line of a script under `SPHarness/scripts/`, of an agent template
  and of `SPHarness/scripts/worktree-setup.sh` — code, strings, docstrings and
  comments alike (`SPHarness/tests/test_task_names_project.py`, with the prefix of the
  tree it checks): a standalone `<prefix>`, one no ASCII letter or digit
  touches, is flagged, and so is, in a script, a read of a `.prefix`
  attribute; except for the following exemptions and the ones the
  project names:
  - `SPHarness/scripts/task_names.py`, the module that builds the names, is
    outside the check; `render_agents.py` may read `.prefix`, which it
    hands to the templates, and any script may read `sys.prefix`;
  - the harness's own session variable, the name `SESSIONS_DIR_ENV` of
    `SPHarness/scripts/launchers/sessions.py` holds, as a whole identifier.

  The source guard holds for the project's prefix.
  `SPHarness/tests/test_render_agents.py` renders the agents with another
  prefix and checks them with no exception, which proves that the
  renderer uses the names it is given. (The prefix in lower case is no
  trace: the match is case-sensitive.)
- No script under `SPHarness/scripts/` (but `project_settings.py`, its one
  home), no agent template and not `SPHarness/scripts/worktree-setup.sh` names the
  base branch:
  `main` and `master` are the constants `DEFAULT_BASE_BRANCH` and
  `ALWAYS_PROTECTED` of `project_settings.py`. A task's base is its
  issue's `base:<branch>` label, else the setting `base_branch`
  ([settings.md](settings.md)), read through
  `SPHarness/scripts/task_base.py` or the render variables `base_branch` and
  `base_ref`. The gate enforces it on every line, comments included
  (`SPHarness/tests/test_base_branch_guard.py`): no `origin/main`, no quoted
  `"main"`, no range `main..` or `...main`, no `origin main`, and in the
  shell script and the templates no line that holds `git` or `gh` and
  the word `main` ("the main checkout" stays allowed).
- No pipeline file holds a trace of the project: a term of the setting
  `project_terms` or the prefix, in the five parts that
  `SPHarness/scripts/project_traces.py` reads
  ([quality-gate.md](quality-gate.md), "The project's traces"). Any trace
  fails the gate. The project's pages, all of `docs/project/`, are the
  project's, outside those parts. The rule is the method's; only the word
  list is the project's.
- How such a file writes about a task name, from now on (no existing
  message changes): a docstring, a comment, a message or a `--help`
  text that describes the shape of a task name writes the placeholder
  `<prefix>` — `<prefix>_<N>`, `<prefix>-<N>`, and in an example
  `<prefix>_17`; a message that shows a real task's name builds it
  through `task_names.py`. Prose that names the pipeline names it without
  the prefix ("the pipeline's scripts").
- **A file of the harness says why, never a number.** It cites no task,
  and no finding, decision or criterion of one, its own future tasks
  included: the harness is read in projects that never had them. A
  comment, a docstring or a page gives the reason in words; the number is
  in the commit and the story. `SPHarness/tests/test_no_past_task.py` fails on
  a citation ([quality-gate.md](quality-gate.md), "No past task"). The rule
  holds for the harness's files: a project's own files follow the
  project's rules.
- **A page of the harness links to pages of the harness only.** It names a
  page of the project by its path, as code: `docs/project/rules.md`. The
  harness is also a repository of its own, where a link out of `SPHarness/`
  leads nowhere. `SPHarness/tests/docs/test_doc_links_resolve.py` reads every
  page with the harness alone, and fails on such a link.
- The task's fixed facts (issue, branch, worktree, story path, lane) are
  printed into your prompt. What changes during the task (PR number,
  story existence, issue links) comes from `python SPHarness/scripts/context.py`.
- Deterministic work is done by the scripts in `SPHarness/scripts/`, which print
  JSON. Run the script and act on its answer; do not redo its work by
  hand. A script's `--help` and docstring are its manual.
- Agent files in `.claude/agents/` are rendered from
  `SPHarness/scripts/agent_templates/`. Edit the template, never the rendered
  file.
- The slash commands, the harness's workflow and the harness's part of
  `.claude/settings.json` and `.gitignore` are written by
  `python SPHarness/scripts/sync_project.py` from `SPHarness/install/`.
  Change the original, then run it; never the copy
  ([install.md](install.md)).

## Lanes

Every task is in one of four lanes, {bug, feature} × {product, factory},
declared by exactly one `kind:*` and one `target:*` label on its issue.

- `target:product` is the product: the project's code and the tests and
  docs that guarantee or describe it; it is implemented by
  `implement-task`. `target:factory` is the pipeline itself; it is
  implemented by `implement-setup-task`. The project lists the paths of
  each target in its setting `paths` ([settings.md](settings.md)), which
  the harness completes with its own places;
  `SPHarness/scripts/targets.py` applies them.
- The target is declared, never inferred from the files a diff touches.
  An issue with a missing or ambiguous label stops the agent, which asks
  the user to label it.
- `bug-product` is diagnosed before it is fixed
  ([lanes/bug-product.md](lanes/bug-product.md)); the three other lanes
  follow [phase-protocols.md](phase-protocols.md).
- The gate fails on a missing lane declaration. A diff that crosses the
  declared target only warns: purpose, not path, decides the target.

## Tests

- Every change is proven by tests. A bug fix starts with a test that
  reproduces the bug.
- Fix the cause before silencing a check. The project names the
  silencings that need the user's explicit yes.

## The quality gate

The project's gate is the only way to run tests, lint, type checks and
coverage. The project may name one direct way to run a single test, to
debug it.

The gate has three runs, all through the harness's one entry point,
`SPHarness/scripts/verify.py`; no agent, script or workflow of the harness
names the project's gate:

- the quick run, on named tests, while iterating on them
  (`verify.py --quick <paths>`);
- the pre-commit run, before every commit (`verify.py --commit`). Never
  commit on a red run. The lane check, doc drift and the project's
  checks come first, and a failed one stops the run before any test;
- the full run, everything the gate checks, on the whole tree
  (`verify.py --full`). It passes before a merge. Locally, run it only
  when the user asks.

The harness owns what is common to every project: the order of the
checks, the lane check, doc drift, its own tests and the verdict. The
project gives its checks and its tests in one script,
`scripts/project/verify.sh`, which the harness calls; no file of the
project calls the harness
([project-scripts.md](project-scripts.md)). Everything behind that
script — lint, types, the project's tests and their coverage — is the
project's ([quality-gate.md](quality-gate.md), "The contract").

When a run fails, fix the code or the tests; do not run the full gate
to investigate. After two or three failed attempts on the same failure,
stop and ask the user.

## Doc maintenance

The project's code docs are short docs under `docs/product/`, tied to the
source they describe by a `covers:` frontmatter list. A page there that
does not start with a `---` frontmatter is tied to no source, and the
doc-drift check leaves it alone; a frontmatter that is opened and broken
is an error. The planner decides, for each doc the
plan makes stale: an acceptance criterion to update it, or a story line
`Doc-OK: <doc path> — <why the doc stays true>`. The implementer does
the same for a stale doc the plan did not foresee. The doc-drift check,
in the pre-commit run and in CI, fails a change that leaves one
unsettled. A doc is checked against its `covers:` entries that
`targets.py` classifies as product (the product's code and the tests
that guarantee it), outside the code-docs root (`CODE_DOCS_ROOT` of
`targets.py`); any other entry only warns.

A doc belongs to the target that `python SPHarness/scripts/targets.py <path>`
prints in its first column for its repo-relative path: `product` is the
product, anything else counts as the factory. A product task updates a
product doc in its own PR. A durable decision is recorded by a task of
its doc's target: the task that takes it when it has that target, else
a follow-up labelled with that target (`target:product` or
`target:factory`). A `bug-product` task always uses a follow-up: its
fix stays minimal.

## Issues from a task

- File nothing without the user's yes. Every issue filed from a task (a
  follow-up, a discovery, an Iceberg issue) is a sub-issue of that task,
  made with `create_issue.py --parent` or `review_ledger.py followup`.
- Work found during implementation that is outside the story's scope is
  a discovery line in the story, offered as a follow-up at the end of
  the review loop. Format and link rules: [issue-links.md](issue-links.md).
- A bug never splits. A feature too large for one PR may be split into
  slices, and a split dropped: [split.md](split.md) ("Dropping a
  split").

## Pull requests

- The PR body is the summary, the `Fixes #` line, the story link and
  what `SPHarness/scripts/create_pr.py` writes. It is not evidence: no rule,
  prompt or acceptance criterion asks it to show a check, a count, an
  output or a reason. A check is proven by the gate and CI, a reason
  lives in the story or the commit message.
- A proof missing from the PR body is never a review finding.

## Commits

Each phase commits and pushes as its protocol says (the implement phase
commits and opens the PR once the gate is green, without asking).
Outside a phase's protocol, ask the user before committing.

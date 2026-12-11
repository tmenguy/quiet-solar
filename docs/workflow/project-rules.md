# Quiet Solar — project rules

The rules every phase of the pipeline follows. Read this file and
[project-context.md](project-context.md) (what Quiet Solar is and its code
rules) at the start of a session. Everything else is read on demand:

| Read | When |
|---|---|
| [overview.md](overview.md) | you need the shape of the pipeline: phases, lanes, who talks to the user |
| [phase-protocols.md](phase-protocols.md) | you need another phase's contract (inputs, outputs, hand-off) |
| [lanes/bug-product.md](lanes/bug-product.md) | the task's lane is `bug-product` |
| [lane-model.md](lane-model.md) | you must decide or question a task's `kind` or `target` |
| [adversarial-review.md](adversarial-review.md) | you spawn reviewers or run the code-review loop |
| [quality-gate.md](quality-gate.md) | a gate run fails in a way its output does not explain, or you change the gate or CI |
| [issue-links.md](issue-links.md) | you file an issue from a task, record a discovery, or read what blocks an issue |
| [split.md](split.md) | a task may hold several releases, or its story has a `Split` section |
| [agent-templates.md](agent-templates.md) | you change an agent, its model or the renderer |
| [harness.md](harness.md) | you hand off to the next phase, or a session started as the wrong agent |
| [project-settings.md](project-settings.md) | you change where the task worktrees go, the prefix of the task names or the base branch of the tasks, or add a project setting (`.qs/settings.json`) |

## Sources of truth

- `CLAUDE.md` and `docs/` are the only durable context. Never write
  Claude Code auto-memory for this project: it lives on one machine and
  nobody reviews it.
- A task is GitHub issue `#<N>`, branch `QS_<N>`, worktree `QS_<N>/` in
  the worktrees directory of the project settings — `<repo>-worktrees/`
  as shipped ([project-settings.md](project-settings.md)). Its story is
  `docs/stories/QS-<N>.story.md`; its review ledger is
  `docs/stories/QS-<N>.review_ledger.json`, written only by
  `scripts/qs/review_ledger.py`.
- Every task name — branch, worktree directory, session name, story,
  ledger and plan-review paths, commit subject — is built by
  `scripts/qs/task_names.py` from the project's prefix, the setting
  `project_prefix` of `.qs/settings.json` (`QS`,
  [project-settings.md](project-settings.md)). No other
  script, no agent template and no shell script writes the prefix: they
  take their names from that module, or from the render variables
  ([agent-templates.md](agent-templates.md)). The gate enforces it on
  every line of a script, a template and the shell script — code,
  strings, docstrings and comments alike
  (`tests/qs/test_task_names.py`); a past-task reference `QS-<digits>`
  that stands alone — after the start of the line, a space, `(`, a
  quote or a backtick, and before the end of the line, a space,
  `` , ; ) ' " ` ``, a `:` that a space or the end of the line follows,
  a Jinja-comment close `#}`, or a dot that ends the sentence — and
  `QS_SESSIONS_DIR` stay allowed — in a template, only inside a Jinja
  comment, since the rendered agents are checked with no exception.
  Anything else on either side of a `QS-<digits>` makes it part of a
  name or a path (`review_QS-17`, `branch=QS-17`, `QS-17:main`,
  `[QS-17]`, `QS-17.story.md`, `QS-17.2.md`, `.qs/review/QS-17`),
  which the guard flags. `task_names.py` is the one file outside the
  check.
- No script under `scripts/qs/` (but `project_settings.py`, its one
  home, and `release.py`, which ships the default base), no agent
  template and not `scripts/worktree-setup.sh` names the base branch:
  `main` and `master` are the constants `DEFAULT_BASE_BRANCH` and
  `ALWAYS_PROTECTED` of `project_settings.py`. A task's base is its
  issue's `base:<branch>` label, else the setting `base_branch`
  ([project-settings.md](project-settings.md)), read through
  `scripts/qs/task_base.py` or the render variables `base_branch` and
  `base_ref`. The gate enforces it on every line, comments included
  (`tests/qs/test_base_branch_guard.py`): no `origin/main`, no quoted
  `"main"`, no range `main..` or `...main`, no `origin main`, and in the
  shell script and the templates no line that holds `git` or `gh` and
  the word `main` ("the main checkout" stays allowed).
- How such a file writes about a task name, from now on (no existing
  message changes): a docstring, a comment, a message or a `--help`
  text that describes the shape of a task name writes the placeholder
  `<prefix>` — `<prefix>_<N>`, `<prefix>-<N>`, and in an example
  `<prefix>_17`; a message that shows a real task's name builds it
  through `task_names.py`; a past task is cited in its reference form
  `QS-<digits>` (`the QS-281 dead end`), which is history. Prose that
  names the pipeline names it without the prefix ("the pipeline's
  scripts").
- The task's fixed facts (issue, branch, worktree, story path, lane) are
  printed into your prompt. What changes during the task (PR number,
  story existence, issue links) comes from `python scripts/qs/context.py`.
- Deterministic work is done by the scripts in `scripts/qs/`, which print
  JSON. Run the script and act on its answer; do not redo its work by
  hand. A script's `--help` and docstring are its manual.
- Agent files in `.claude/agents/` are rendered from
  `scripts/qs/agent_templates/`. Edit the template, never the rendered
  file.

## Lanes

Every task is in one of four lanes, {bug, feature} × {product, factory},
declared by exactly one `kind:*` and one `target:*` label on its issue.

- `target:product` is `custom_components/quiet_solar/` and the tests and
  docs that guarantee or describe it; it is implemented by
  `implement-task`. `target:factory` is the pipeline itself
  (`scripts/`, `.claude/`, `.qs/`, `docs/workflow/`, `.github/`,
  `tests/qs/`, top-level config); it is implemented by
  `implement-setup-task`.
- The target is declared, never inferred from the files a diff touches.
  An issue with a missing or ambiguous label stops the agent, which asks
  the user to label it.
- `bug-product` is diagnosed before it is fixed
  ([lanes/bug-product.md](lanes/bug-product.md)); the three other lanes
  follow [phase-protocols.md](phase-protocols.md).
- The gate fails on a missing lane declaration. A diff that crosses the
  declared target only warns: purpose, not path, decides the target.

## Test-driven development

- No production code without a failing test first: red, green, refactor.
- 100% coverage of `custom_components/quiet_solar/` is required. No
  `# pragma: no cover` without the user's explicit yes.
- Fix the cause before reaching for `# type: ignore` or `noqa`.

## The quality gate

`scripts/qs/quality_gate.py` is the only way to run tests, lint, type
checks and coverage. Use the project interpreter (`venv/bin/python`, or
`source venv/bin/activate`).

```bash
python scripts/qs/quality_gate.py --quick tests/test_solver.py   # iterate on known tests
python scripts/qs/quality_gate.py --impacted                     # before every commit
python scripts/qs/quality_gate.py                                # only when the user asks
pytest tests/test_solver.py::test_name -v                        # one test, to debug it
```

- `--quick <paths>` runs the named test files or directories, without
  coverage or lint. It is the TDD loop.
- `--impacted` is the pre-commit gate. It runs the tests the change set
  can affect, requires 100% coverage of the changed lines, and runs every
  side check the change set calls for (ruff, mypy, translations, doc
  drift, the harness tests, the lane check). Never commit on a red run.
- The no-argument run is everything CI checks, on the whole tree; it
  takes 10 to 15 minutes. CI runs it on every PR and is the authority on
  whole-repo coverage. Locally, run it only when the user asks.
- Raw `pytest` only with a `::` node id. For a file or a directory, use
  `--quick`: raw `pytest` bypasses the gate's parallelism and settings.

When `--impacted` fails, its output names the failing check and the
command that reproduces it. Fix the code or the tests; do not run the
full gate to investigate. After two or three failed attempts on the same
failure, stop and ask the user. Exit 3 means the test tooling is missing:
`pip install -r requirements_test.txt`. Details: [quality-gate.md](quality-gate.md).

## Doc maintenance

`docs/agents/` holds short docs tied to the source they describe by a
`covers:` frontmatter list. The planner decides, for each doc the plan
makes stale: an acceptance criterion to update it, or a story line
`Doc-OK: <doc path> — <why the doc stays true>`. The implementer does
the same for a stale doc the plan did not foresee. The gate's doc-drift
check, locally and in CI, fails a change that leaves one unsettled.

A doc belongs to the target that `python scripts/qs/targets.py <path>`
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

## Commits

Each phase commits and pushes as its protocol says (the implement phase
commits and opens the PR once the gate is green, without asking).
Outside a phase's protocol, ask the user before committing.

## Product rules

The architecture and code rules of Quiet Solar are in
[project-context.md](project-context.md). The ones agents break most:
`home_model/` never imports `homeassistant.*`; every config key is a
constant in `const.py`; never block the event loop; never edit
`translations/en.json` — edit `strings.json` and run
`bash scripts/generate-translations.sh`.

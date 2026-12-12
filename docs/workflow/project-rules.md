# Quiet Solar — project rules

Quiet Solar's part of the rules of [rules.md](rules.md), under the same
headings. Each part adds to the method's rule under its heading and
never relaxes it.

## Sources of truth

The method's rule: [rules.md](rules.md) "Sources of truth".

- Quiet Solar's prefix, the setting `project_prefix`, is `QS`
  ([project-settings.md](project-settings.md)): a task is branch
  `QS_<N>`, story `docs/stories/QS-<N>.story.md`.
- The prefix guard (`tests/qs/test_task_names.py`) checks the literal
  `QS`. A past-task reference `QS-<digits>` that stands alone — after
  the start of the line, a space, `(`, a quote or a backtick, and before
  the end of the line, a space, `` , ; ) ' " ` ``, a `:` that a space or
  the end of the line follows, a Jinja-comment close `#}`, or a dot that
  ends the sentence — and `QS_SESSIONS_DIR` stay allowed — in a
  template, only inside a Jinja comment, since the rendered agents are
  checked with no exception. Anything else on either side of a
  `QS-<digits>` makes it part of a name or a path (`review_QS-17`,
  `branch=QS-17`, `QS-17:main`, `[QS-17]`, `QS-17.story.md`,
  `QS-17.2.md`, `.qs/review/QS-17`), which the guard flags.
  `task_names.py` is the one file outside the check.

## Lanes

The method's rule: [rules.md](rules.md) "Lanes".

- `target:product` is `custom_components/quiet_solar/` and the tests and
  docs that guarantee or describe it.
- `target:factory` is `scripts/`, `.claude/`, `.qs/`, `docs/workflow/`,
  `.github/`, `tests/qs/` and the top-level config.

## Tests

The method's rule: [rules.md](rules.md) "Tests".

- Test-first for every change: no production code without a failing
  test first. Red, green, refactor.
- 100% coverage of `custom_components/quiet_solar/` is required. No
  `# pragma: no cover` without the user's explicit yes.
- `# type: ignore` and `noqa` only once the cause cannot be fixed.

## The quality gate

The method's rule: [rules.md](rules.md) "The quality gate".

`scripts/qs/quality_gate.py` is the gate. Use the project interpreter
(`venv/bin/python`, or `source venv/bin/activate`).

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
  drift, the harness tests, the lane check).
- The no-argument run is everything CI checks, on the whole tree; it
  takes 10 to 15 minutes. CI runs it on every PR and is the authority on
  whole-repo coverage.
- Raw `pytest` only with a `::` node id: it is the direct way to run one
  test; a `tests/qs` node id needs `--confcutdir=tests/qs`, or the product
  conftest loads. For a file or a directory, use `--quick`: raw `pytest`
  bypasses the gate's parallelism and settings. The one exception is
  `pytest tests/qs --confcutdir=tests/qs`, the harness tests by hand; a
  bare `pytest` is kept off `tests/qs` from the repository root only.

When `--impacted` fails, its output names the failing check and the
command that reproduces it. Exit 3 means the test tooling is missing:
`pip install -r requirements_test.txt`. Details: [quality-gate.md](quality-gate.md).

## Doc maintenance

The method's rule: [rules.md](rules.md) "Doc maintenance".

Quiet Solar's code docs are `docs/agents/`.

## Product rules

The architecture and code rules of Quiet Solar are in
[project-context.md](project-context.md). The ones agents break most:
`home_model/` never imports `homeassistant.*`; every config key is a
constant in `const.py`; never block the event loop; never edit
`translations/en.json` — edit `strings.json` and run
`bash scripts/generate-translations.sh`.

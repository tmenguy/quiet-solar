# Quiet Solar — project rules

Quiet Solar's part of the rules of [rules.md](rules.md), under the same
headings. Each part adds to the method's rule under its heading and
never relaxes it.

## Sources of truth

The method's rule: [rules.md](rules.md) "Sources of truth".

- Quiet Solar's prefix, the setting `project_prefix`, is `QS`
  ([project-settings.md](project-settings.md)): a task is branch
  `QS_<N>`, story `docs/stories/QS-<N>.story.md`.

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

- `--quick <paths>` runs the named test files, directories or node ids,
  without coverage or lint. It is the TDD loop. A `tests/qs` path goes to
  the harness run on its own.
- `--impacted` is the pre-commit gate. It runs the tests the change set
  can affect, requires 100% coverage of the changed lines, and runs every
  side check the change set calls for (ruff, mypy, translations, doc
  drift, the harness tests, the lane check). A failed ruff, mypy,
  translations or doc-drift check stops the run before any test.
- The no-argument run is everything CI checks, on the whole tree; it
  takes 10 to 15 minutes. CI runs it on every PR and is the authority on
  whole-repo coverage.
- Raw `pytest` only with one `::` node id, to debug that test: it shows
  the whole traceback. A `tests/qs` node id needs `--confcutdir=tests/qs`,
  or the product conftest loads. No exception: a file or a directory,
  `tests/qs` included, goes through `--quick`, which names every failing
  test; raw `pytest` on them repeats the gate's work without its
  parallelism and settings.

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

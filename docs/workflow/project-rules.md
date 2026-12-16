# Quiet Solar — project rules

Quiet Solar's part of the rules of
[SPHarness/docs/rules.md](../../SPHarness/docs/rules.md), under the same
headings. Each part adds to the method's rule under its heading and
never relaxes it.

## Sources of truth

The method's rule:
[SPHarness/docs/rules.md](../../SPHarness/docs/rules.md) "Sources of truth".

- Quiet Solar's prefix, the setting `project_prefix` of
  `.sph/settings.json`
  ([settings.md](../../SPHarness/docs/settings.md)), is `QS`: a task is
  branch `QS_<N>`, story `docs/stories/QS-<N>.story.md`.

## Lanes

The method's rule:
[SPHarness/docs/rules.md](../../SPHarness/docs/rules.md) "Lanes".

- `target:product` is `custom_components/quiet_solar/` and the tests and
  docs that guarantee or describe it.
- `target:factory` is `SPHarness/`, `.sph/`, `scripts/`, `.claude/`,
  `docs/workflow/`, `.github/`, `tests/test_quality_gate.py` and the
  top-level config.

## Tests

The method's rule:
[SPHarness/docs/rules.md](../../SPHarness/docs/rules.md) "Tests".

- Test-first for every change: no production code without a failing
  test first. Red, green, refactor.
- 100% coverage of `custom_components/quiet_solar/` is required. No
  `# pragma: no cover` without the user's explicit yes.
- `# type: ignore` and `noqa` only once the cause cannot be fixed.

## The quality gate

The method's rule:
[SPHarness/docs/rules.md](../../SPHarness/docs/rules.md) "The quality gate".

`scripts/quality_gate.py` is the gate, behind the contract: the setting
`verify` of `.sph/settings.json` names its runs, and the agents run them
through `SPHarness/scripts/verify.py`. Two environments, each built once
per machine in the main checkout, and both by `bash setenv.sh`:

- `venv`, the product's (`requirements.txt`, `requirements_test.txt`):
  the gate and its tools run on it. Use it (`venv/bin/python`, or
  `source venv/bin/activate`); a worktree gets a link to it from the
  worktree step.
- `.sph/venv`, the harness's (`SPHarness/scripts/requirements.txt`): its
  hooks, doc drift, every run of the harness tests (quick, pre-commit and
  full), the renders and the finish run on it. Build or update it with
  `python3 SPHarness/scripts/harness_env.py --setup`; a worktree gets a
  link to it ([quality-gate.md](../../SPHarness/docs/quality-gate.md),
  "The harness's environment").

```bash
python SPHarness/scripts/verify.py --quick tests/test_solver.py   # iterate on known tests (the gate's --quick)
python SPHarness/scripts/verify.py --commit                       # before every commit (the lane check, doc drift, then --impacted)
python SPHarness/scripts/verify.py --full                         # only when the user asks (the gate's no-argument run)
pytest tests/test_solver.py::test_name -v                         # one test, to debug it
```

- `--quick <paths>` runs the named test files, directories or node ids,
  without coverage or lint. It is the TDD loop. A `SPHarness/tests` path
  goes to the harness's own run, `verify.py --harness-tests <paths>`.
- `--commit` is the pre-commit run: the harness's lane check and doc
  drift, then the gate's `--impacted`. `--impacted` runs the tests the
  change set can affect, requires 100% coverage of the changed lines,
  and runs every side check the change set calls for (ruff, mypy,
  translations), then hands the change set to the harness's run of its
  tests (`verify.py --harness-tests --changed`). A failed lane check, doc-drift,
  ruff, mypy or translations check stops the run before any test.
- `--full` is everything CI checks, on the whole tree; it takes 10 to 15
  minutes. CI runs it on every PR and is the authority on whole-repo
  coverage.
- Raw `pytest` only with one `::` node id, to debug that test: it shows
  the whole traceback. A `SPHarness/tests` node id runs on the harness's
  environment, or it fails at its setup:
  `.sph/venv/bin/python -m pytest <node id> --confcutdir=SPHarness/tests`.
  No exception: a file or a directory, `SPHarness/tests`
  included, goes through `--quick`, which names every failing
  test; raw `pytest` on them repeats the gate's work without its
  parallelism and settings.

When `--commit` fails, its output names the failing check and the
command that reproduces it. Exit 3 means the test tooling is missing:
`pip install -r requirements_test.txt`. Details:
[project-quality-gate.md](project-quality-gate.md), the gate's page; the
contract and the harness's checks:
[SPHarness/docs/quality-gate.md](../../SPHarness/docs/quality-gate.md).

## Doc maintenance

The method's rule:
[SPHarness/docs/rules.md](../../SPHarness/docs/rules.md) "Doc maintenance".

Quiet Solar's code docs are `docs/agents/`. Their `covers:` entries on
the product's tests (`tests/conftest.py`, `tests/factories.py`, …) are
tracked like those on its code: a change to such a file updates its doc
or adds a `Doc-OK` line.

## Product rules

The architecture and code rules of Quiet Solar are in
[project-context.md](project-context.md). The ones agents break most:
`home_model/` never imports `homeassistant.*`; every config key is a
constant in `const.py`; never block the event loop; never edit
`translations/en.json` — edit `strings.json` and run
`bash scripts/generate-translations.sh`.

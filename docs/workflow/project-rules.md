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

`scripts/quality_gate.py` is the gate. The agents run it through
`SPHarness/scripts/verify.py`, which calls the bricks of
`scripts/project/`
([project-scripts.md](../../SPHarness/docs/project-scripts.md)):
`verify.sh` maps each verb to a mode of the gate. The gate imports and
starts nothing of the harness's. Two environments, each built once per
machine in the main checkout:

- `venv`, the product's (`requirements.txt`, `requirements_test.txt`):
  the gate and its tools run on it. `bash setenv.sh` builds it. Use it
  (`venv/bin/python`, or `source venv/bin/activate`); a worktree gets a
  link to it from `scripts/project/worktree.sh`.
- `.sph/venv`, the harness's (`SPHarness/scripts/requirements.txt`): its
  hooks, doc drift, every run of the harness tests (quick, pre-commit and
  full), the renders and the finish run on it. Build or update it with
  `python3 SPHarness/scripts/harness_env.py --setup` (the setup of a first
  task builds it when it is missing); a worktree gets a
  link to it ([quality-gate.md](../../SPHarness/docs/quality-gate.md),
  "The harness's environment").

```bash
python SPHarness/scripts/verify.py --quick tests/test_solver.py   # iterate on known tests (the gate's --quick)
python SPHarness/scripts/verify.py --commit                       # before every commit (the gate's --check, then --impacted)
python SPHarness/scripts/verify.py --full                         # only when the user asks (the gate's --check, then --test-all)
pytest tests/test_solver.py::test_name -v                         # one test, to debug it
```

- `--quick <paths>` runs the named test files, directories or node ids,
  without coverage or lint. It is the TDD loop. The harness runs the
  `SPHarness/tests` paths itself.
- `--commit` is the pre-commit run: the harness's lane check and doc
  drift, then the gate's `--check` (ruff, mypy and translations, when the
  change set calls for them). A failed one stops the run before any test.
  Then the gate's `--impacted` — the tests the change set can affect, 100%
  coverage of the changed lines — and the harness's tests for the change
  set.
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
command that reproduces it. `could not run` on its last line means a tool
is missing: `pip install -r requirements_test.txt`. Details:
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

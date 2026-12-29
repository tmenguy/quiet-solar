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
- The harness is shared: `SPHarness/` is a git submodule, and its
  repository is <https://github.com/SquarePebble/SPHarness>. A change of
  the harness is made there; this project only moves the commit that it
  records. Its files may be edited inside `SPHarness/` to try a change
  here, but the change counts once it is in that repository: the finish
  stops on a commit that its origin does not have. To move to another
  version: [install.md](../../SPHarness/docs/install.md), "The harness as
  a submodule".

## Lanes

The method's rule:
[SPHarness/docs/rules.md](../../SPHarness/docs/rules.md) "Lanes".

- Quiet Solar's paths by target are the setting `paths` of
  `.sph/settings.json`
  ([settings.md](../../SPHarness/docs/settings.md)).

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

`scripts/quality_gate.py` is the gate. The harness calls it through the
bricks of `scripts/project/`
([project-scripts.md](../../SPHarness/docs/project-scripts.md)); it
imports and starts nothing of the harness's. `verify.sh` maps each verb
to a mode of the gate:

| Verb | Mode | Checks |
|---|---|---|
| `check` | `--check` | ruff (lint and format), mypy and translations, when the change set calls for them |
| `test` | `--quick` | the named tests, without coverage or lint |
| `test-impacted` | `--impacted` | the tests the change set can affect, 100% coverage of the changed lines |
| `test-all` | `--test-all` | the whole suite, 100% coverage |

- **The environment** is `venv` (`requirements.txt`,
  `requirements_test.txt`), built once per machine in the main checkout
  by `bash setenv.sh`: the gate and its tools run on it. Use it
  (`venv/bin/python`, or `source venv/bin/activate`); a worktree gets a
  link to it from `scripts/project/worktree.sh`.
- **The whole suite** (`--test-all`) takes about 80 to 90 s on a 10-core
  Mac. CI runs everything on every PR and is the authority on whole-repo
  coverage.
- **Raw `pytest`** takes one `::` node id, to debug that test
  (`pytest tests/test_solver.py::test_name -v`): it shows the whole
  traceback. On a file or a directory it repeats the gate's work without
  its parallelism and settings.
- **A missing tool**: when a run ends on `could not run`, install it with
  `pip install -r requirements_test.txt`.

Details: [quality-gate.md](quality-gate.md), the gate's page.

## Doc maintenance

The method's rule:
[SPHarness/docs/rules.md](../../SPHarness/docs/rules.md) "Doc maintenance".

The tests that a code doc covers here: `tests/conftest.py`,
`tests/factories.py`, ….

## Product rules

The architecture and code rules of Quiet Solar are in
[context.md](context.md). The ones agents break most:
`home_model/` never imports `homeassistant.*`; every config key is a
constant in `const.py`; never block the event loop; never edit
`translations/en.json` — edit `strings.json` and run
`bash scripts/generate-translations.sh`.

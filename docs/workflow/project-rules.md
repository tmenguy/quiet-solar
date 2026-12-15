# Quiet Solar — project rules

Quiet Solar's part of the rules of [rules.md](rules.md), under the same
headings. Each part adds to the method's rule under its heading and
never relaxes it.

**Two pipelines (QS-597).** The pipeline exists twice while the new one is
tried, and these rules hold for both. A session follows the pages and runs
the scripts of the one that started it:

| | the old one | the new one |
|---|---|---|
| Started by | `/setup-task`, agents `qs-*` | `/sph-setup-task`, agents `sph-*` |
| Scripts | `scripts/qs/`, `scripts/worktree-setup.sh` | `SPHarness/scripts/` |
| Its tests | `tests/qs/` | `SPHarness/tests/` |
| The method's pages | `docs/workflow/`, but `project-*.md` | `SPHarness/docs/` |
| Settings | `.qs/` | `.sph/` |
| Its environment | `.qs/venv` | `.sph/venv` |

Where a command below names `scripts/qs/`, an `sph-*` session runs the
same script of `SPHarness/scripts/`, with the same flags.

- **The old pipeline is frozen.** A defect is fixed in the new tree only,
  even when the old one has it too. The old tree changes only as far as a
  change to a file both share requires (`.claude/settings.json`, the
  project's steps, the workflows, the path classifier), and it is removed
  after the trial.
- An issue set up with one pipeline is finished with the same one: branch,
  worktree and story have the same names in both, and nothing stops a mix.

## Sources of truth

The method's rule: [rules.md](rules.md) "Sources of truth".
For an `sph-*` session:
[SPHarness/docs/rules.md](../../SPHarness/docs/rules.md) "Sources of truth".

- Quiet Solar's prefix, the setting `project_prefix`, is `QS`
  ([settings.md](settings.md)) in both `.qs/settings.json` and
  `.sph/settings.json`, which hold the same values: a task is branch
  `QS_<N>`, story `docs/stories/QS-<N>.story.md`.

## Lanes

The method's rule: [rules.md](rules.md) "Lanes".
For an `sph-*` session:
[SPHarness/docs/rules.md](../../SPHarness/docs/rules.md) "Lanes".

- `target:product` is `custom_components/quiet_solar/` and the tests and
  docs that guarantee or describe it.
- `target:factory` is `SPHarness/`, `.sph/`, `scripts/`, `.claude/`,
  `.qs/`, `docs/workflow/`, `.github/`, `tests/qs/` and the top-level
  config.

## Tests

The method's rule: [rules.md](rules.md) "Tests".
For an `sph-*` session:
[SPHarness/docs/rules.md](../../SPHarness/docs/rules.md) "Tests".

- Test-first for every change: no production code without a failing
  test first. Red, green, refactor.
- 100% coverage of `custom_components/quiet_solar/` is required. No
  `# pragma: no cover` without the user's explicit yes.
- `# type: ignore` and `noqa` only once the cause cannot be fixed.

## The quality gate

The method's rule: [rules.md](rules.md) "The quality gate".
For an `sph-*` session:
[SPHarness/docs/rules.md](../../SPHarness/docs/rules.md) "The quality gate".

`scripts/quality_gate.py` is the gate, behind the contract: the setting
`verify` of `.qs/settings.json` and of `.sph/settings.json` names its
runs, and the agents run them through `scripts/qs/verify.py` or
`SPHarness/scripts/verify.py`. Three environments, each built once per
machine in the main checkout, and all by `bash setenv.sh`:

- `venv`, the product's (`requirements.txt`, `requirements_test.txt`):
  the gate and its tools run on it. Use it (`venv/bin/python`, or
  `source venv/bin/activate`); a worktree gets a link to it from the
  worktree step.
- `.qs/venv`, the old harness's (`scripts/qs/requirements.txt`): its hooks,
  doc drift, every run of the harness tests (quick, pre-commit and full),
  the renders and the finish run on it. Build or update it with
  `python3 scripts/qs/harness_env.py --setup`; a worktree gets a link to
  it ([quality-gate.md](quality-gate.md), "The harness's environment").
- `.sph/venv`, the new harness's (`SPHarness/scripts/requirements.txt`):
  the same, built with `python3 SPHarness/scripts/harness_env.py --setup`.
  A worktree of either pipeline gets both links: its setup script makes
  its own, the worktree step the other.

```bash
python scripts/qs/verify.py --quick tests/test_solver.py   # iterate on known tests (the gate's --quick)
python scripts/qs/verify.py --commit                       # before every commit (the lane check, doc drift, then --impacted)
python scripts/qs/verify.py --full                         # only when the user asks (the gate's no-argument run)
pytest tests/test_solver.py::test_name -v                  # one test, to debug it
```

- `--quick <paths>` runs the named test files, directories or node ids,
  without coverage or lint. It is the TDD loop. A `tests/qs` path goes to
  the old harness's run, a `SPHarness/tests` one to the new harness's:
  `verify.py --harness-tests <paths>` of each, whichever called the gate.
- `--commit` is the pre-commit run: the harness's lane check and doc
  drift, then the gate's `--impacted`. `--impacted` runs the tests the
  change set can affect, requires 100% coverage of the changed lines,
  and runs every side check the change set calls for (ruff, mypy,
  translations), then hands the change set to each harness's run of its
  tests (`verify.py --harness-tests --changed`). A failed lane check, doc-drift,
  ruff, mypy or translations check stops the run before any test.
- `--full` is everything CI checks, on the whole tree; it takes 10 to 15
  minutes. CI runs it on every PR and is the authority on whole-repo
  coverage.
- Raw `pytest` only with one `::` node id, to debug that test: it shows
  the whole traceback. A `tests/qs` node id needs `--confcutdir=tests/qs`,
  or the product conftest loads. A `SPHarness/tests` one runs on its own
  environment, or it fails at its setup:
  `.sph/venv/bin/python -m pytest <node id> --confcutdir=SPHarness/tests`.
  No exception: a file or a directory, those two
  included, goes through `--quick`, which names every failing
  test; raw `pytest` on them repeats the gate's work without its
  parallelism and settings.

When `--commit` fails, its output names the failing check and the
command that reproduces it. Exit 3 means the test tooling is missing:
`pip install -r requirements_test.txt`. Details:
[project-quality-gate.md](project-quality-gate.md), the gate's page; the
contract and the harness's checks: [quality-gate.md](quality-gate.md)
for the old harness,
[SPHarness/docs/quality-gate.md](../../SPHarness/docs/quality-gate.md)
for the new one.

## Doc maintenance

The method's rule: [rules.md](rules.md) "Doc maintenance".
For an `sph-*` session:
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

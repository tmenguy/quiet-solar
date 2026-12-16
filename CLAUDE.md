# CLAUDE.md

Quiet Solar, a Home Assistant custom component, is developed with the
pipeline of [SPHarness/docs/method.md](SPHarness/docs/method.md), which
this file imports. Its part of the rules:
[docs/workflow/project-rules.md](docs/workflow/project-rules.md); what
it is and its code rules:
[docs/workflow/project-context.md](docs/workflow/project-context.md).

@SPHarness/docs/method.md

## Quality gate

The three runs are the method's ([SPHarness/docs/rules.md](SPHarness/docs/rules.md)
"The quality gate"), run through the contract: `SPHarness/scripts/verify.py`
runs the project's commands of the setting `verify` of `.sph/settings.json`.

- `python SPHarness/scripts/verify.py --quick <test paths>` while iterating.
- `python SPHarness/scripts/verify.py --commit` before every commit: the lane
  check and doc drift, then the affected tests, 100% coverage of the
  changed lines, and the checks the change set needs.
- `python SPHarness/scripts/verify.py --full` (everything CI runs) only when the
  user asks; CI runs it on every PR.

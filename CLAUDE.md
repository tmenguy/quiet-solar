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
"The quality gate"), all run by `SPHarness/scripts/verify.py`, which calls
the project's checks and tests, `scripts/project/verify.sh`.

- `python SPHarness/scripts/verify.py --quick <test paths>` while iterating.
- `python SPHarness/scripts/verify.py --commit` before every commit: the lane
  check, doc drift and the checks the change set needs, then the affected
  tests and 100% coverage of the changed lines.
- `python SPHarness/scripts/verify.py --full` (everything CI runs) only when the
  user asks; CI runs it on every PR.

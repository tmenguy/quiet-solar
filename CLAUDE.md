# CLAUDE.md

Quiet Solar, a Home Assistant custom component, is developed with the
pipeline of [docs/workflow/method.md](docs/workflow/method.md), which
this file imports. Its part of the rules:
[docs/workflow/project-rules.md](docs/workflow/project-rules.md); what
it is and its code rules:
[docs/workflow/project-context.md](docs/workflow/project-context.md).

Two pipelines live here while the new one is tried. **In a session of an
`sph-*` agent or of a `/sph-*` command, follow
[SPHarness/docs/method.md](SPHarness/docs/method.md) instead of the page
imported below**: wherever that page says `scripts/qs/`,
`docs/workflow/<a method page>`, `.qs/`, `qs-*` or `/<phase>`, this
session uses `SPHarness/scripts/`, `SPHarness/docs/`, `.sph/`, `sph-*`
and `/sph-<phase>`. Never run a script of the other pipeline on a task:
an issue set up with one is finished with the same one.

@docs/workflow/method.md

## Quality gate

The three runs are the method's ([docs/workflow/rules.md](docs/workflow/rules.md)
"The quality gate"), run through the contract: `scripts/qs/verify.py`
runs the project's commands of the setting `verify` of `.qs/settings.json`.
In an `sph-*` session the script is `SPHarness/scripts/verify.py`, with
the same flags, and the settings `.sph/settings.json`.

- `python scripts/qs/verify.py --quick <test paths>` while iterating.
- `python scripts/qs/verify.py --commit` before every commit: the lane
  check and doc drift, then the affected tests, 100% coverage of the
  changed lines, and the checks the change set needs.
- `python scripts/qs/verify.py --full` (everything CI runs) only when the
  user asks; CI runs it on every PR.

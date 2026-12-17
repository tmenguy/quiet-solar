# SPHarness

A development harness for Claude Code: the method, the agents and the
scripts by which a task goes from its GitHub issue to its merged pull
request. Each phase is an agent — the setup, the plan, the implementation
with its adversarial review, the finish — and the scripts do the
deterministic work: branches, worktrees, checks, CI, merges, releases.

A project holds it in `SPHarness/`, at its root, as plain files or as a git
submodule.

- [docs/install.md](docs/install.md): put it in a project, set up a machine,
  move to another version.
- [docs/overview.md](docs/overview.md): the phases, and who decides what.
- [docs/method.md](docs/method.md): the page where a project's agents start.

## Check the harness alone

Its scripts name `SPHarness/` as a directory of the tree. Clone it under that
name, in a directory that is no git repository, and run the commands from
that directory, with the Python of `scripts/.python-version` or a newer one:

```bash
git clone <this repository's URL> SPHarness
python3 SPHarness/scripts/harness_env.py --setup --lint
.sph/venv/bin/python SPHarness/scripts/verify.py --harness-checks
```

The first command after the clone builds `.sph/venv/`, beside `SPHarness/`. The
second one runs ruff and mypy with the settings that are here (`ruff.toml`,
`mypy.ini`), then all the tests. CI runs the same two on every pull request
(`.github/workflows/checks.yml`).

While you work on a test, run it alone:

```bash
.sph/venv/bin/python SPHarness/scripts/verify.py --quick SPHarness/tests/<file>
```

More: [docs/quality-gate.md](docs/quality-gate.md).

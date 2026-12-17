# Installing the harness in a project

Read this to put the harness in a project, to set up a new machine, or to
move a project to another version of the harness.

The harness is the directory `SPHarness/`, at the root of the
repository: plain files of the project, or a git submodule, the harness's
own repository at the same place ("The harness as a submodule", below).
Claude Code and GitHub read some of its files in their own
places, `.claude/` and `.github/`; the project writes the rest. Two
commands do the link:

- `python SPHarness/scripts/sync_project.py` puts in the project what the
  harness needs there, and nothing else;
- `python SPHarness/scripts/check_project.py` says what the project lacks,
  with what to do for each thing. It changes nothing.

## Install

Run everything from the root of the repository, on the main checkout.

### 1. The environment

```bash
python3 SPHarness/scripts/harness_env.py --setup
```

It builds `.sph/venv`, the harness's own Python environment
([quality-gate.md](quality-gate.md), "The harness's environment"). It
says so when the Python that runs it is too old: start it again with a
newer one. The next commands need that Python too: when `python` is
another one, write `.sph/venv/bin/python` in its place.

### 2. What the harness gives

**Read this before you run the command.** It gives Claude Code rights in
this repository. They are the list `permissions.allow` of
[`SPHarness/install/claude-settings.json`](../install/claude-settings.json),
added to the project's `.claude/settings.json`, so that a task runs to its
end without a prompt:

- They hold for **every** Claude Code session in the repository, not only
  for the tasks of the harness, and for everyone who works in it once the
  file is committed.
- They let it run the harness's scripts, and the `git` and `gh` commands
  that a task uses.
- Some are broad. `git push` can overwrite or delete a branch of the
  repository. `gh api` can write to **any** repository that your `gh`
  login can reach. `git checkout`, `git stash`, `git rebase` and
  `git branch` can lose work that is not pushed.

```bash
python SPHarness/scripts/sync_project.py
git diff .claude/settings.json
```

**Read that diff before you commit it** (the whole file, when it is
new). The command also turns Claude Code's auto-memory off in the
project, and adds three hooks, which all run
`SPHarness/scripts/session_guard.py` ([harness.md](harness.md),
"The record, and the sessions' end").

It stops before it writes anything when it cannot do its work without
touching what is the project's: each cause is one `error:` line. A file
"does not bear its mark" when the project has one of the same name:
rename the project's.

### 3. What the project writes

```bash
python SPHarness/scripts/check_project.py
```

Do what each `missing:` line says and run it again, until it ends on
`nothing is missing`:

| Thing | What to write |
|---|---|
| `.sph/settings.json` | below; every key is in [settings.md](settings.md) |
| `docs/project/context.md`, `docs/project/rules.md`, `docs/product/principles.md` | what each holds is in [rules.md](rules.md), "Sources of truth" |
| the sections of `docs/project/rules.md` | "Lanes", "The quality gate" and "Doc maintenance", each opening on a link to the rule of the method it completes; `check_project.py` prints the link |
| `AGENTS.md` | what the project is, in a few lines, and the line `@SPHarness/docs/method.md` |
| `CLAUDE.md` | the line `@AGENTS.md`; a project that has one adds the line to it. When it is a link to the page of another tool, make it a file of its own first: else that page would import itself |
| `scripts/project/verify.sh` | the project's checks and tests, [project-scripts.md](project-scripts.md); the three other bricks only when the project needs them |
| the labels `kind:bug`, `kind:feature`, `target:product` and `target:factory` | on GitHub: `check_project.py` prints each command |
| the lane of each issue form | exactly one `kind:*` and one `target:*` label ([lane-model.md](lane-model.md)), in the project's own forms too |

The smallest settings, for a project whose code is in `src/` and its
tests in `tests/`:

```json
{
  "project_prefix": "AB",
  "paths": {
    "shipped": ["src/"],
    "product": ["tests/"],
    "factory": ["scripts/", ".github/", ".gitignore"],
    "neutral": ["README.md"]
  }
}
```

Keep `.github/` and `.gitignore` in `factory`: the harness writes there,
and a task that updates it commits only the paths that its settings list.

A `note:` line asks for nothing: it says what a choice of the project
means. A `skipped:` line says what could not be looked at, and why. The
labels are skipped when `gh` cannot answer.

### 4. The agents

```bash
python SPHarness/scripts/render_agents.py
```

`check_project.py` tries this render and keeps nothing of it. The agents
are never committed: each machine renders its own, and each worktree too,
by itself. Commit the rest, then start a task with `/sph-setup-task`.

## A new machine

On a clone of a project that has the harness: the environment (step 1),
then the agents (step 4). `check_project.py` says whether anything is
missing. When the harness is a submodule, clone with its files
("The harness as a submodule", below).

## Update

After `SPHarness/` has moved to another version (for a submodule, stage
it first: "The harness as a submodule", below):

```bash
python3 SPHarness/scripts/harness_env.py --setup
python SPHarness/scripts/sync_project.py
python SPHarness/scripts/check_project.py
```

Read the diff of `.claude/settings.json` again: a version can bring new
rights. Then commit all of it at once, the harness and what the two
commands changed. Nothing does it for you, so that nothing changes in a
project without a person seeing it; a forgotten `sync_project.py` fails
the project's CI, which runs `check_project.py` on every pull request
([quality-gate.md](quality-gate.md), "CI").

## The harness as a submodule

A project can hold the harness as a git submodule: it then records one
commit of the harness's repository, and no file of it. Everything above
holds, and the pipeline does the rest: the setup of a task fills
`SPHarness/` in its worktree, the finish and the release bring the main
checkout's to the commit that the project records
([phase-protocols.md](phase-protocols.md)).

**Add it**, before step 1 of the install:

```bash
git submodule add <the harness's URL> SPHarness
git config -f .gitmodules submodule.SPHarness.fetchRecurseSubmodules false
git add .gitmodules
git commit -m "Add the harness"
```

The second line keeps the project's fetches to the project. Without it,
git also fetches the harness when the project moved to another version of
it, and a harness's origin that does not answer then stops a review, a
setup or a release. `check_project.py` says when the line is missing.

**Clone** a project that has it:

```bash
git clone --recurse-submodules <the project's URL>
```

On a clone made without that option, `SPHarness/` is empty, and each
hook of Claude Code says so: run `git submodule update --init SPHarness`.

**Pull.** `git pull --recurse-submodules` brings the project and the
harness's files up to date together. After a plain `git pull`, the files
are still the old ones: run `git submodule update --init SPHarness`.
Nothing does it for you, so that nothing changes under a session that is
working.

**Move to another version**, in a task of the project:

```bash
git -C SPHarness fetch origin
git -C SPHarness checkout <commit, tag or origin/branch>
git add SPHarness
```

Then the three commands of "Update", above. `git add SPHarness` comes
before the checks: `check_project.py` compares the files with the commit
that is staged, and calls anything else an accident. Such an accident
exists: a merge of the base moves the recorded commit, not the files, and
the next `git add SPHarness` would put the old version back. Run
`git submodule update --init SPHarness` after such a merge.

**What is made inside.** A commit made in `SPHarness/` shows in the
project's `git status` as ` M SPHarness`, as an edited file does, until
the project records it; from then on, or when it is on another local
branch, nothing shows it. Nothing ever shows a stash. All of it goes away
with the worktree. The finish looks for them: it merges nothing and
removes nothing while one is on no branch of the harness's origin.

**The harness's repository changes its address.** Git keeps the first one
on each machine, whatever `.gitmodules` says since. Once the main checkout
has the new `.gitmodules`, run there `git submodule sync SPHarness`.

**The project's own workflows.** A workflow of the project that runs a
file of `SPHarness/` asks its checkout for the submodules, as
`sph-harness.yml` does:

```yaml
- uses: actions/checkout@v5
  with:
    submodules: true
```

A private harness repository is not supported: GitHub's default token of
a workflow cannot read it.

### Replace the directory by the submodule

For a project that holds the harness as plain files, in a task of the
project, in its worktree:

```bash
git rm -r -q SPHarness
rm -rf SPHarness
```

The second line matters: git leaves there what it does not track, the caches
of Python first, and adds no submodule over a directory that holds something.
Then "Add it", above, whose commit records the two changes at once, and the
three commands of "Update".

Each other checkout meets the same leftovers when it takes the move in:

- **The main checkout** is brought by the finish of the task. It removes
  what Python alone wrote there, the `.pyc` files of the `__pycache__/`
  directories and the directories then empty, and fills the submodule. With
  any other file there, ignored by git or not, it removes nothing: a
  `Warning:` line names the first files, what to do, and what did not run.
- **The worktree of another task**, once it has merged the base, and
  **another clone**, after its `git pull`: move out what you want to keep,
  then run there:

  ```bash
  rm -rf SPHarness && git submodule update --init SPHarness
  python SPHarness/scripts/render_agents.py
  ```

  Until then each hook of Claude Code says it. For the worktree of a task,
  the setup of the task, run again, fills it too, as the finish does.

## What `sync_project.py` owns

The originals are in `SPHarness/install/`. To change what the harness
gives, change the original, then run the command again.

| In the project | What is the harness's | What it never touches |
|---|---|---|
| `.claude/commands/sph-*.md`, `.github/workflows/sph-harness.yml` | the whole file, known by its mark, the line "Generated by …". Written again when it differs; removed when the harness no longer has it | every other command and workflow. A file of the same name with no mark stops the run |
| `.github/ISSUE_TEMPLATE/`: a form for each lane, and `config.yml`, which turns blank issues off | nothing, once written: the form of a project asks its own questions | any form that exists. An improvement of the harness's forms does not reach it |
| `.claude/settings.json` | `autoMemoryEnabled`, and each permission and hook that names a file of `SPHarness/scripts/`: added, replaced and removed as the original says. The general permissions (`git …`, `gh …`): added when missing | every other key and entry, and their order. A general permission that the harness no longer needs stays: remove it by hand |
| `.gitignore` | the block between `# >>> SPHarness` and `# <<< SPHarness` | every other line |

The file `.claude/settings.json` keeps its indentation, but a list that
was written on one line is spread over several when the file changes.

`sync_project.py --check` writes nothing: exit 0 when nothing differs, 1
with one line for each difference, 2 when a file cannot be used.

## Why no right for these two commands

Claude Code asks before it runs them, and it must: no permission of the
harness names them. With a right for `sync_project.py`, an agent could
change the original of the permissions, run the command, and widen its
own rights with no question asked.

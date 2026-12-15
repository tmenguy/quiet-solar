# Project settings

What is specific to this project, as opposed to the generic pipeline,
is read from a settings file (QS-514). Read this when you change where
the task worktrees go, the prefix of the task names, the base branch of
the tasks, the project's verification commands, the project's own
steps of the worktree setup and of the release, or add a setting.
The one reader is `SPHarness/scripts/project_settings.py`.

## The two files

- **`.sph/settings.json`** is tracked: the project's settings, changed
  by a task and a PR like any file.
- **`.sph/settings.local.json`** is ignored by git: one machine's
  override, changed at once, without a commit.

Both are optional. Each is a JSON object, read as UTF-8 (a byte order
mark is accepted). A key of the local file replaces the same key of the
tracked file — `worktrees_dir`, not `project_prefix`, `base_branch`,
`project_terms`, `verify`, `worktree_step` nor `release_step`, which the
local file may not hold (below); a key the pipeline does not know is
ignored.

Where a setting is read depends on what the read is for. A check of a
tree's own files against the setting — the ratchet on the project's
traces (`project_terms`, `project_prefix`, the baseline), the prefix
guard (`project_prefix`) and the verification of a tree (`verify`,
which says how to verify it) — reads the files of the tree it checks: a
PR that changes the setting is checked with its own value, locally as
in CI. Every other read — naming a task, finding
its story, its base, where its worktree goes, the gate's lane check and
its diff base, the doc-drift check, the setup and the finish — reads
**the main checkout**, never a worktree's copy: a worktree may be at an
older commit, and the project's settings are the main checkout's. For
these reads, to try a new value, edit the files of the main checkout;
the ratchet and the guard take the value of the tree they check.

A file that cannot be read or decoded, is not JSON or not an object, or
holds a `worktrees_dir` that is not a valid value (below; `null`
included), stops every setup that needs a worktree, before anything is
created: `setup_task.py` exits 2 with `"error": "bad project settings"`
and a `detail` that names the file to fix. A tracked file that cannot
give the prefix (`project_prefix`, below) stops **every** setup, a
branch-only one (`--no-worktree`) included. A bad `worktrees_dir`, or a
broken local file, still does not stop a branch-only setup: it does not
check the worktrees directory, and its sweep of ghost sessions falls
back on the default directory.

## `project_prefix`

The prefix of every task name (QS-521): the branch and worktree
directory `<prefix>_<N>`, the story `docs/stories/<prefix>-<N>.story.md`,
the ledger, the commit subjects, the session names and records. The names
are built by `SPHarness/scripts/task_names.py` from this value.

- **The value**: 1 to 16 ASCII letters and digits, starting with a
  letter (`[A-Za-z][A-Za-z0-9]{0,15}`, matched in full: a trailing
  newline is refused). Case is kept: `zz9` gives `zz9_7`. A project
  names its prefix in the key `project_prefix` of its tracked file.
- **Absent**: with no key, or no tracked file, the prefix is the
  harness's default prefix, `PROJECT_PREFIX` of
  `SPHarness/scripts/task_names.py`. A worktree that merged main may run
  against a main checkout that is not pulled yet.
- **Where it is read**: in the tracked `.sph/settings.json`, by the rule
  above. Every read that names a task reads the main checkout's — its
  copy in the main checkout's working tree, committed or not; never a
  worktree's copy. The ratchet and the prefix guard
  (`SPHarness/tests/test_task_names_project.py`) read the copy of the tree they check.
  The key is **refused in `.sph/settings.local.json`**: the prefix is a
  fact of the project, not of a machine. Every script that needs a task name stops on it, with
  an error that names the local file.
- **A file that cannot give it** — the tracked file cannot be read, is
  not a JSON object, or holds a value that is not valid; or the key in
  the local file — stops every script that needs a task name, before
  its first side effect (an issue filed, a file written, a git command
  that changes something): exit 2,
  `{"error": "bad project settings", "detail": "<the file and what is wrong>"}`
  on stdout and its line on stderr; the prefix guard's test module
  fails at collection, with the error that names the file. No script
  guesses the prefix. The setup stops before an issue, a branch or a
  worktree is created, with or without `--no-worktree`. `finish_task.py`
  ends `error` with the same `error` and `detail` keys in its object, and
  touches nothing. A
  directory a script works on that no longer exists — a `--work-dir` or
  `--root` that is gone, or a current directory that was removed — stops
  it the same way with `"error": "directory not found"`, whose detail
  names the directory. Two scripts check their `--work-dir` first and
  keep their own message: `cleanup_worktree.py` ("Worktree directory
  does not exist", exit 0) and `finish_task.py` ("… is not a git work
  tree"); the finish stops with `directory not found` for a current
  directory that is gone.
- **The main checkout** is the first worktree `git worktree list`
  gives, for every script, from any of the repository's directories. In
  a `--separate-git-dir` layout git lists the git directory there, not
  the working tree: the settings are then looked for in the git
  directory, and such a layout is not supported.
- **The exceptions**:
  - the archive guard (`session_guard.py`) reads the settings only in a
    directory named like a task worktree, and with a file that cannot
    give the prefix does nothing (exit 0): a session stays able to
    repair the file, and an archived session is not removed until it is
    fixed;
  - the quality gate fails its lane check (exit 1), with a text that
    starts `lane check FAILED: bad project settings` and names the file,
    only on a branch shaped like a task branch; on another branch it
    reads no settings and skips the lane check, as before. The doc-drift
    check reads them only to find a story.

  The sweep of ghost sessions is no exception: `sweep_sessions.py`
  stops like every script, and the setup, the hand-off and the finish
  stop before they sweep.
- **CI** has one checkout, which is its own main checkout: it reads the
  settings of the PR itself. **A PR that changes the prefix** is accepted
  as it is: its CI reads the new prefix, does not see the old-prefix
  branch as a task's, and skips the lane check. Its finish reads the
  prefix before it updates main, so a first run merges and cleans up as
  usual; but once main holds the new prefix, a **rerun** after a failed
  worktree removal no longer sees the old-prefix branch as a task's and
  stops ("not on a task branch"). Then remove the worktree
  (`git worktree remove`), its session record
  (`<git common dir>/sph-sessions/<old branch>.json`) and the task's
  sessions (`claude rm <id>`) by hand.
- **Changing it** does not rename the tasks of a project that has some:
  their branches, worktrees, stories and sessions keep their old names,
  and the scripts no longer see them as tasks. Choose the prefix once,
  before the first task.

## `base_branch`

The branch every task starts from and goes back to, by default
(QS-540). The setup cuts a task's branch and worktree from
`origin/<base>`, its PR targets `<base>`, the finish fast-forwards the
main checkout to it, the agents diff against `origin/<base>`, and the
quality gate measures the change set against it.

- **The value**: a branch name of at most 45 characters (GitHub's
  50-character label limit, minus `base:`), holding no `,` (a label
  list separator), not `@` nor `HEAD` in any case (git's names for the current commit) nor a name ending in `_HEAD` (git's own pseudo-refs, `FETCH_HEAD`…), that `git check-ref-format --branch`
  accepts and prints back as it is (so `@{-1}` is refused), and that is
  not one of this project's task branches (`AB_12`; `release_2` is
  accepted): a task's finish deletes its own branch, which must never
  be a base. The shipped file holds `"base_branch": "main"`.
- **Absent**: with no key, or no tracked file, the base is `main`.
- **Where it is read**: in the tracked `.sph/settings.json` of the main
  checkout only, as every read that names a task — its copy in the main checkout's
  working tree, whatever branch the main checkout is on. The key is
  **refused in `.sph/settings.local.json`**, with an error that names
  that file.
- **A file that cannot give it** stops every script that reads it before
  its first side effect, as for `project_prefix` (exit 2, `bad project
  settings`, the detail naming the file): the setup (with or without
  `--no-worktree`, before an issue, a branch or a worktree), `create_pr.py`
  (before the push), the finish (`error`, nothing touched), the review
  ledger, `render_agents.py` and `release.py` (before the pull). The
  render called by `next_step.py`
  fails with its usual warning. The quality gate warns and uses `main`.

### A task's base: the `base:<branch>` label

Every task carries its base as the label `base:<branch>` of its issue,
the default base included (`base:main`). Every phase reads it, in any
session and any clone: the render (`base_branch`, `base_ref`),
`create_pr.py` (`gh pr create --base`) and the local quality gate. An
issue with no `base:` label — a task set up before QS-540 — has the
setting's base.

`/sph-setup-task --base <branch>` gives a task another base than the
setting (App fixes a bug on `integration`). The setup creates the label
in the repository when it is missing (green, "The task's base branch"),
and refuses a label that differs from `base:<branch>` only in case.

- **A new issue** (`--new`): the base is `--base`, else the setting; its
  label joins the issue's labels at creation.
- **An existing issue whose task branch exists** (locally or on
  origin): its base is its issue's one `base:` label, else the setting.
  A `--base` that differs is refused, and so are two `base:` labels or an
  invalid one. An issue with no label gets `base:<its base>`.
- **An existing issue with no task branch yet**: the base is `--base`,
  else the one `base:` label, else the setting; every other `base:`
  label is replaced (a label left by a setup that failed before cutting
  the branch does not block the corrected re-run). Without `--base`, two
  `base:` labels or an invalid one are refused.

Every setup checks that the base exists on `origin` — and, for an
existing issue, whether the task branch exists — before an issue is
filed or labelled and before `git fetch`. A refusal is exit 2 with
`"error": "bad base branch"`; origin that cannot be read is exit 1,
`"could not read origin"`; a label that cannot be made or set is exit 1,
`"Failed to label the task's base"`. The setup's message gains a
`Base:` line when the base is not the setting's. `create_pr.py` stops
(exit 2, `the task's base is unknown`, nothing pushed) when the issue's
labels cannot be read, or hold two `base:` labels or an invalid one.

A split's slices and a task's dependents take no base from their parent
or blockers: their own setup takes the setting, or a `--base`.

**A base must already hold the change QS-540 made.** The worktree runs
the base's own scripts and templates: on a base that predates this
change they ignore the label and `--base`, and the setup's render (the
main checkout's renderer on the base's templates) may fail.

### After the merge

The finish follows the merged PR's own base (`baseRefName`), even after a
retarget on GitHub. It fast-forwards the main checkout to `origin/<base>`
only when the main checkout is on that branch, and otherwise warns and
leaves it. It makes the issue's base label `base:<base>` (creating the
label, replacing another `base:` label). When the base is not the
repository's default branch (`gh repo view --json defaultBranchRef`) —
where GitHub's `Fixes #N` does not close the issue — it closes the
issue, if it is still open, with the comment `Merged into <base> by
#<pr>.`: the issue closes before the fix reaches production, and its
label says where it went. A failure of any of these calls is a
`Warning:` line that names the command to run by hand. The release
suggestion is printed only for a merge into the setting's base, the
branch `release.py` ships, whose diff holds a path `targets.py` classifies
`product` (QS-579 D3). It does not depend on a `release_step` being set:
a project with none that follows it gets the release's refusal, which
says what to set.

### The protected branches

`main`, `master` and the setting's base — plus, in the finish once a PR
exists, the PR's base — are never taken for a task branch (the finish,
the review loop) and never deleted on origin (the finish).

### Changing it

Changing the setting of a project with tasks in flight is not
supported, nor changing a task's base once its branch exists: a task
set up before the change keeps its `base:` label, and one with no label
takes the new setting.

## `project_terms`

The words that name the project in the pipeline's files (QS-545): its
names, its package path, its platform, its domain words. The ratchet
`SPHarness/scripts/project_traces.py` counts them, with the prefix of the task
names, in the pipeline's files, against the baseline
`.sph/traces-baseline.json`
([quality-gate.md](quality-gate.md), "The ratchet on the project's
traces"). The list itself is the project's: read it in
`.sph/settings.json`.

- **The value**: a JSON array of strings. Each is printable ASCII
  words (`!` to `~`) separated by single spaces, the first character an
  ASCII letter (`[A-Za-z][!-~]*(?: [!-~]+)*`, matched in full): the
  only terms the ratchet counts as written — it folds ASCII case only, a
  space in a term matches any run of ASCII whitespace but another
  whitespace character matches only itself, and a term of digits, or one that
  starts with digits, would count inside past-task references. A term
  outside this rule is refused with an error that names the term,
  escaped as JSON writes it (`"Big\tCorp"`, `"\u00e9nergie"`), and the
  file. Each also does not hold the prefix of the task names, in any case,
  where no ASCII letter or digit touches it (the ratchet counts the
  prefix already, past-task references set apart: such a term would
  count it twice; a word that only contains its letters is fine); no
  two are equal ignoring case. The error names the term, the prefix it
  holds and the file.
- **How a term matches**: in any ASCII case, where no ASCII letter or
  digit touches it on either side — `_`, `-`, `.` and `/` delimit it, so
  a term counts in a path or an identifier, not inside a longer word nor
  in its plural. A space inside a term matches any run of ASCII
  whitespace, line breaks included; a non-breaking space or another
  Unicode space in the text does not match it. An inflected form that should count is a term of
  its own.
- **Absent**: with no key, or no tracked file, there is no term: only
  the prefix is counted.
- **Where it is read**: in the tracked `.sph/settings.json` only; the key
  is **refused in `.sph/settings.local.json`**, with an error that names
  that file. The ratchet, a check of a tree's own files, reads it — with
  `project_prefix` and the baseline — **from the tree it checks**
  (`--root`, by default the repository of the script), by the rule of
  [the two files](#the-two-files): a PR that adds a term or lowers the
  baseline is checked with its own files, locally as in CI.
- **A file that cannot give it** stops the ratchet: exit 2,
  `"error": "bad project settings"`, the detail naming the file. No
  other script reads the key.
- **Changing it** changes the counts: rewrite the baseline in the same
  PR (delete `.sph/traces-baseline.json`, then run
  `python SPHarness/scripts/project_traces.py --lower`), and name in the commit
  message the files whose count rose.

## `verify`

The project's verification commands (QS-580): the contract between the
harness and the project's own gate. The agents, the harness's scripts
and CI call one entry point, `SPHarness/scripts/verify.py`, which runs these
commands ([quality-gate.md](quality-gate.md), "The contract").

- **The value**: a JSON object; its known keys each hold a command, a
  non-empty JSON array of non-empty strings (an argv, not a shell line);
  other keys are ignored:
  - `quick` — the quick run; `verify.py --quick <paths>` appends the
    test paths;
  - `commit` — the pre-commit run, which `verify.py --commit` runs after
    the harness's lane check and doc drift;
  - `full` — the full run, `verify.py --full`;
  - `after_merge` — optional: run in the main checkout after a merge,
    `verify.py --after-merge <worktree>` appending the merged task's
    worktree; the finish reports its last output line. Absent, the step
    prints nothing and does nothing.
- **`python`**: a command whose first element is exactly `python` runs
  under the interpreter that runs `verify.py`; any other runs as given.
  Commands run from the root of the tree, with the directory of the
  `verify.py` that runs them in `HARNESS_GATE_DIR`
  ([quality-gate.md](quality-gate.md), "The contract"); their exit code
  is `verify.py`'s.
- **Where it is read**: in the tracked `.sph/settings.json` only — the
  key is **refused in `.sph/settings.local.json`**, with an error that
  names that file — of **the tree `verify.py` checks**, the repository
  of its own checkout (a worktree, the main checkout, CI's checkout),
  not the main checkout: it says how to verify this tree, so a PR that
  changes its commands is checked with its own.
- **Errors**: a run whose key is absent, or a value that is not such an
  array, stops `verify.py` with exit 2 and a message that names the file
  and the key (`verify.quick`).

This installation's value names its gate, `scripts/quality_gate.py`
(`--quick`, `--impacted`, no argument, `--after-merge`): read it in
`.sph/settings.json`, and the gate's part of the rules in
[project-rules.md](../../docs/workflow/project-rules.md) "The quality gate".

## `worktrees_dir`

The directory in which the worktree of issue `<N>` is `<prefix>_<N>`: a
non-empty string that a path can hold — no NUL character, no lone
surrogate (a JSON `\ud800` escape alone).

- Every `{project}` in the value is replaced by **the project's name**:
  the name of the directory that holds `.sph/`, in the main checkout — the
  main checkout's directory name (`my-project`). `{project}` is
  optional, and no other brace form is special.
- Then the value is an absolute path; a path that starts with `~`,
  expanded to the home directory; or a path relative to the main
  checkout. The result is normalized (`..` removed); symlinks are not
  resolved.
- Absent from both files, it is `../{project}-worktrees`.

The shipped `.sph/settings.json` holds that same value, today's
location: `<main checkout>/../<repo>-worktrees/<prefix>_<N>`. Examples,
for a project `my-project` whose prefix is `AB`:

| Value | Worktree of issue 7, main checkout `~/dev/my-project` |
|---|---|
| `../{project}-worktrees` (shipped) | `~/dev/my-project-worktrees/AB_7` |
| `../worktrees/{project}` | `~/dev/worktrees/my-project/AB_7` |
| `~/worktrees/{project}` | `~/worktrees/my-project/AB_7` |
| `/Volumes/fast/wt` | `/Volumes/fast/wt/AB_7` |

A directory that does not exist is created, with its parents, by
`SPHarness/scripts/worktree-setup.sh`, which receives the resolved directory from
`setup_task.py` (the script does not read the settings). The directory
the task's worktree is in, or will be created in, is checked first: one
that cannot be created — a volume that is not mounted, a read-only
parent, a file on the way, a name too long for the filesystem — stops
the setup before anything is created: exit 2,
`"error": "worktrees directory not usable"`. That directory is the one
the settings give, or the parent of a worktree git already lists for the
task (below), where the script may have to rebuild it.

### Changing it

The new value applies to the worktrees created afterwards. **A worktree
that exists stays where it is** until its task is finished: nothing
moves it, and a session running in it is tied to its directory. A
setup re-run on a task whose worktree git already lists, under the name
`<prefix>_<N>`, keeps that worktree wherever it is — **while it holds its
`.git`**; whether the settings directory can be created is then not
checked (QS-518), since the re-run does not use it.

A worktree whose directory was deleted by hand (`rm -rf`, no
`git worktree prune`) is still listed by git. A setup re-run of its
task removes that registration (`git worktree remove --force`, for the
task's branch only) and rebuilds the worktree in the directory the
settings give now; no manual git command is needed. A directory
recreated since without its `.git` is removed first when it holds only
`.DS_Store` and caches (`__pycache__`, `.pytest_cache`, `.mypy_cache`,
`.ruff_cache`, `.tox`); holding anything else (a `.envrc` included), it
stops the setup, which names the files to move out. An unreadable one
stops it on its permissions. A worktree moved by hand into the
directory the settings give is relinked (`git worktree repair`), not
rebuilt. The local branch and its unpushed commits are kept. A
**locked** worktree is never removed: the setup stops and says how to
get out — mount its volume and re-run, or `git worktree unlock <path>`
and re-run, which then drops it and rebuilds it.

**A worktree directory that still exists elsewhere is cross-linked.**
When the setup drops a registration whose directory is only out of
sight — a worktree moved by hand anywhere but the directory the
settings give, or one on an unmounted volume that is not locked — the
rebuilt worktree takes the same administrative entry in git. The old
directory's `.git` file then points at the new worktree: `git status`,
`git add` or `git commit` run there read and change the new worktree's
index and HEAD. Copy the uncommitted files out of the old directory,
then delete it; do not run git in it. To avoid it, move a worktree only
into the directory the settings give, and lock a worktree that lives on
a removable volume (`git worktree lock <path>`).

The finish, the cleanup
and the hand-offs start from the worktree's own path or from git, so
they work wherever the worktree is.

The sweep of ghost sessions (`harness.md`) looks in two directories:
the default one, `../{project}-worktrees`, and the one the settings give
now. **After a change from one non-default directory to another**, the
sessions of a task whose worktree was in the previous one and was
removed by hand, rather than by the finish, are not swept: remove them
with `claude rm <id>`. The finish removes its own task's sessions
wherever the worktree is.

### A directory shared by several projects

Write `{project}` in the value — `../worktrees/{project}` — so that each
project has its own folder. **Without it**, projects whose prefix is
the same mix their `<prefix>_<N>` folders — two projects with no
`project_prefix` share the default; on a case-insensitive volume, so do
prefixes that differ only in case — and nothing guards against it: the
setup of issue `<N>` in one project takes the other project's
`<prefix>_<N>`, which this
repository does not list as a worktree, for a stale directory, and
removes it when it is clean (its cleanliness check runs against the
other repository). The other project's commits stay in its repository;
its working directory, its caches and the directory of its running
session are lost.

### A directory inside the repository

Accepted once git ignores it. The directories are compared by
identity, not by spelling: on a case-insensitive volume (macOS),
`.GIT/wt` is inside `.git`. The setup checks it with `git
check-ignore`, so any ignore source git reads counts: `.gitignore`,
`.git/info/exclude`, the user's global excludes. When git does not
ignore it, the setup exits 2 with `"error": "worktrees directory not
usable"` and the line to add, `/<path from the repository root>/`, to
`.gitignore` or `.git/info/exclude`; it never writes an ignore rule
itself. The main checkout itself and a directory inside its `.git` are
refused.

Checked for that layout (2026-12-09, Claude Code 2.1.335, throwaway
repositories):

- a session started in a nested worktree loads that worktree's own
  `CLAUDE.md`, hooks and agents, as a sibling worktree does; it also
  loads the main checkout's `CLAUDE.local.md`, which a sibling does not;
- on main, with the ignore line: `git status` is clean, `git clean -fdx`
  skips the worktree (`-ff` removes it), ruff and ripgrep skip it;
  without the line, ruff descends into it;
- inside the nested worktree, git, ruff and ripgrep see its files;
- the quality gate passes explicit paths to pytest, ruff and mypy.

Not checked: how an IDE indexes a nested directory (PyCharm excludes
nothing in this project), and the Floorplan tool.

**`.claude/worktrees/` is a poor choice.** Claude Code's periodic
cleanup removes the worktrees it created for subagents and background
sessions there once older than `cleanupPeriodDays` (30 days by
default), and exempts hand-made worktrees only outside
`.claude/worktrees/` (<https://code.claude.com/docs/en/worktrees>);
its changelog (2.1.246) fixed that sweep removing hand-made worktrees
there that a background-session record pointed at — and the pipeline
runs each phase as a background session in its worktree. Not probed:
reported from the documentation and the changelog.

A directory on a volume that is not mounted makes every worktree under
it look gone to the sweep, which then removes their sessions.

## The project's steps

The pipeline runs the generic part of two jobs; the project gives its
own part as an executable file, its *step*, named in its settings
(QS-579). With no step, the pipeline's part runs alone.

- **The keys**: `worktree_step` (the worktree setup) and `release_step`
  (the release). Each is a path relative to the repository root that
  stays inside it once normalized, naming a regular, executable file of
  the main checkout; the harness names no interpreter, so the file may be
  in any language. A key is a fact of the project: it is read from the
  tracked `.sph/settings.json` of the main checkout only, and **refused
  in `.sph/settings.local.json`**. A bad value, or the key in the local
  file, is `bad project settings`, the detail naming the file and the
  problem. This installation's steps are `scripts/worktree-step.sh` and
  `scripts/release-step.py`.
- **The worktree step** runs as `<step> <main checkout> <worktree>`,
  both absolute, from the worktree, once, right after `git worktree add`
  on a new or rebuilt worktree, before the HEAD check and the push;
  not on a worktree already set up. `setup_task.py` reads the key (a bad
  value stops a setup that needs a worktree before anything is created,
  exit 2; a branch-only setup does not read it) and hands the step's
  absolute path to `SPHarness/scripts/worktree-setup.sh` as its fourth argument.
  The step's output goes to the script's stderr. A step that exits
  non-zero fails the setup (`Worktree setup failed`, the detail holding
  `Error: the project's worktree step failed (exit <code>): <step>`):
  nothing is pushed, the worktree is removed with whatever the step left
  in it, its branch kept, and the next setup creates the worktree again
  and runs the step again. A worktree that cannot be removed is said on
  stderr, with the command to remove it. Before the step, with or
  without one, the script links the worktree's `.sph/venv` to the main
  checkout's, the harness's environment
  ([quality-gate.md](quality-gate.md), "The harness's environment"), and
  says so on stderr; when the main checkout has none, it says the
  environment is missing, with the setup command, and goes on. Without a
  step, nothing else of the main checkout is linked or copied into the
  worktree.
- **The release step** runs as `<step> <version>` (`YYYY.MM.DD.N`, the
  tag without its `v`) from the main checkout, in the real run only, on
  a clean tree; it leaves the project's version change in the working
  tree. `release.py` captures its output, stages everything it changed
  (`git add --all`) and commits it when there is something, then pushes
  the base and the tag. A step that exits non-zero, or cannot start, is
  `{"error": "the release step failed", "detail", "tag", "state"}`,
  exit 1, with no commit and no tag. A project with no `release_step`
  cannot release: both runs stop before the pull with
  `{"error": "no release step", "detail"}`, exit 1, the detail naming
  the key and the file. Settings that cannot give the prefix, the base
  or the step stop both runs there too, as every script stops (exit 2,
  `bad project settings`).

## Adding a setting

Add the key to `project_settings.py` with its own check, so that the
error names the file — `worktrees_dir` is checked in `load`,
`project_prefix` in `project_prefix()`, `base_branch` in
`base_branch()`, `project_terms` in `project_terms()`, `verify` in
`verify_command()`, `worktree_step` and `release_step` in `step()` — and
say which file may hold it: both by default, the tracked one only for a
fact of the project (`project_prefix`, `base_branch`, `project_terms`,
`verify`, `worktree_step`, `release_step`). Add it to this doc, and to the shipped file when it
has a value to ship. A key every reader ignores today is ignored, not
refused: a newer key in a file does not break an older checkout.

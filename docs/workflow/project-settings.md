# Project settings

What is specific to this project, as opposed to the generic pipeline,
is read from a settings file (QS-514). Read this when you change where
the task worktrees go, the prefix of the task names, or add a setting.
The one reader is `scripts/qs/project_settings.py`.

## The two files

- **`.qs/settings.json`** is tracked: the project's settings, changed
  by a task and a PR like any file.
- **`.qs/settings.local.json`** is ignored by git: one machine's
  override, changed at once, without a commit.

Both are optional. Each is a JSON object, read as UTF-8 (a byte order
mark is accepted). A key of the local file replaces the same key of the
tracked file — `worktrees_dir`, not `project_prefix`, which the local
file may not hold (below); a key the pipeline does not know is ignored.

Both are read **in the main checkout** only, never in a worktree's copy:
a worktree may be at an older commit, and the settings of the project
are the main checkout's. To try a new value, edit the files of the main
checkout.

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
directory `QS_<N>`, the story `docs/stories/QS-<N>.story.md`, the
ledger, the commit subjects, the session names and records. The names
are built by `scripts/qs/task_names.py` from this value.

- **The value**: 1 to 16 ASCII letters and digits, starting with a
  letter (`[A-Za-z][A-Za-z0-9]{0,15}`, matched in full: a trailing
  newline is refused). Case is kept: `zz9` gives `zz9_7`. The shipped
  file holds `"project_prefix": "QS"`.
- **Absent**: with no key, or no tracked file, the prefix is `QS`. A
  worktree that merged main may run against a main checkout that is not
  pulled yet.
- **Where it is read**: in the tracked `.qs/settings.json` of the main
  checkout only — its copy in the main checkout's working tree,
  committed or not; never a worktree's copy. The key is **refused in
  `.qs/settings.local.json`**: the prefix is a fact of the project, not
  of a machine. Every script that needs a task name stops on it, with
  an error that names the local file.
- **A file that cannot give it** — the tracked file cannot be read, is
  not a JSON object, or holds a value that is not valid; or the key in
  the local file — stops every script that needs a task name, before
  its first side effect (an issue filed, a file written, a git command
  that changes something): exit 2,
  `{"error": "bad project settings", "detail": "<the file and what is wrong>"}`
  on stdout and its line on stderr. No script guesses `QS`. The setup
  stops before an issue, a branch or a worktree is created, with or
  without `--no-worktree`. `finish_task.py` ends `error` with the same
  `error` and `detail` keys in its object, and touches nothing. A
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
  - the release goes on: its agent render fails with its usual warning,
    which names the file;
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
  (`<git common dir>/qs-sessions/<old branch>.json`) and the task's
  sessions (`claude rm <id>`) by hand.
- **Changing it** does not rename the tasks of a project that has some:
  their branches, worktrees, stories and sessions keep their old names,
  and the scripts no longer see them as tasks. Choose the prefix once,
  before the first task.

## `worktrees_dir`

The directory in which the worktree of issue `<N>` is `QS_<N>`: a
non-empty string that a path can hold — no NUL character, no lone
surrogate (a JSON `\ud800` escape alone).

- Every `{project}` in the value is replaced by **the project's name**:
  the name of the directory that holds `.qs/`, in the main checkout — the
  main checkout's directory name (`quiet-solar`). `{project}` is
  optional, and no other brace form is special.
- Then the value is an absolute path; a path that starts with `~`,
  expanded to the home directory; or a path relative to the main
  checkout. The result is normalized (`..` removed); symlinks are not
  resolved.
- Absent from both files, it is `../{project}-worktrees`.

The shipped `.qs/settings.json` holds that same value, today's
location: `<main checkout>/../<repo>-worktrees/QS_<N>`. Examples:

| Value | Worktree of issue 7, main checkout `~/dev/quiet-solar` |
|---|---|
| `../{project}-worktrees` (shipped) | `~/dev/quiet-solar-worktrees/QS_7` |
| `../worktrees/{project}` | `~/dev/worktrees/quiet-solar/QS_7` |
| `~/worktrees/{project}` | `~/worktrees/quiet-solar/QS_7` |
| `/Volumes/fast/wt` | `/Volumes/fast/wt/QS_7` |

A directory that does not exist is created, with its parents, by
`scripts/worktree-setup.sh`, which receives the resolved directory from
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
`QS_<N>`, keeps that worktree wherever it is — **while it holds its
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
project has its own folder. **Without it**, the projects mix their
`QS_<N>` folders, and nothing guards against it: the setup of issue
`<N>` in one project takes the other project's `QS_<N>`, which this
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

## Adding a setting

Add the key to `project_settings.py` with its own check, so that the
error names the file — `worktrees_dir` is checked in `load`,
`project_prefix` in `project_prefix()` — and say which file may hold
it: both by default, the tracked one only for a fact of the project
(`project_prefix`). Add it to this doc, and to the shipped file when it
has a value to ship. A key every reader ignores today is ignored, not
refused: a newer key in a file does not break an older checkout.

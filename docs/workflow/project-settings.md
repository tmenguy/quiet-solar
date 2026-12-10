# Project settings

What is specific to this project, as opposed to the generic pipeline,
is read from a settings file (QS-514). Read this when you change where
the task worktrees go, or add a setting. The one reader is
`scripts/qs/project_settings.py`.

## The two files

- **`.qs/settings.json`** is tracked: the project's settings, changed
  by a task and a PR like any file.
- **`.qs/settings.local.json`** is ignored by git: one machine's
  override, changed at once, without a commit.

Both are optional. Each is a JSON object, read as UTF-8 (a byte order
mark is accepted). A key of the local file replaces the same key of the
tracked file; a key the pipeline does not know is ignored.

Both are read **in the main checkout** only, never in a worktree's copy:
a worktree may be at an older commit, and the settings of the project
are the main checkout's. To try a new value, edit the files of the main
checkout.

A file that cannot be read or decoded, is not JSON or not an object, or
holds a `worktrees_dir` that is not a valid value (below; `null`
included), stops every setup that needs a worktree, before anything is
created: `setup_task.py` exits 2 with `"error": "bad project settings"`
and a `detail` that names the file to fix. Bad settings never stop a
branch-only setup (`--no-worktree`): it does not check them, and its
sweep of ghost sessions falls back on the default directory.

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

Add the key to `project_settings.py` (its check in `load`, so that the
error names the file), to this doc, and to the shipped file when it has
a value to ship. A key every reader ignores today is ignored, not
refused: a newer key in a file does not break an older checkout.

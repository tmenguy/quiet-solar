# The project's bricks

Read this to write what a project provides to the harness, or to change
it. The harness calls the project, never the other way: the project
gives what only it knows in up to four shell scripts, its *bricks*, in
`scripts/project/`. The harness runs them, and owns everything around
them: the order of the checks, its own tests, the verdict. What is behind
a brick is the project's: another environment, another language.

| Brick | Does | Run by | Without it |
|---|---|---|---|
| `verify.sh check` | lint, format, types: no test | `verify.py --commit`, `--full` | exit 2, the message names the file |
| `verify.sh test <paths>` | the named test files, directories or node ids | `verify.py --quick` | the same |
| `verify.sh test-impacted` | the tests the change set can affect; more is allowed, less is not | `verify.py --commit` | the same |
| `verify.sh test-all` | the whole suite, with the project's coverage rule | `verify.py --full` | the same |
| `worktree.sh <main checkout> <worktree>` | what a fresh worktree takes from the main checkout | the setup | nothing to do |
| `after_merge.sh <worktree>` | what the main checkout does after a merge | `verify.py --after-merge`, by the finish | nothing to do, nothing printed |
| `release.sh <version>` | writes the version (`YYYY.MM.DD.N`) in the project's files | `release.py` | the release is refused |

## What every brick can count on

- **How it starts**: `bash <brick> <arguments>`. No executable bit and no
  first line are needed. It starts what it wants.
- **Its directory** is the root of the tree: the checked tree for
  `verify.sh`, the new worktree for `worktree.sh`, the main checkout for
  the two others. `verify.sh` is the checked tree's own, so that a change
  of it is checked by itself; the three others are the main checkout's.
- **Its environment** is the caller's, without the harness's: the `bin`
  of `.sph/venv` is not on `PATH`, `VIRTUAL_ENV` is not `.sph/venv`, and
  no entry of `PYTHONPATH` is inside `SPHarness/` or `.sph/venv`. A brick
  takes its own interpreter and its own packages.

## What every brick must do

- **Exit** 0 when it passed, 1 when it failed, 2 when it could not run.
  Any other code counts as failed. A test or a check that fails is
  always 1, whatever the tool's own code: 2 is for a missing tool or a
  wrong call.
- **Refuse an unknown verb** (`verify.sh`): exit 2, with nothing done. A
  later version of the harness may bring one, and `check_project.py`
  ([install.md](install.md)) starts `verify.sh` with a verb that does not
  exist: one that runs its tests then would run them all.
- **Say how to rerun** what failed. Its output is shown as it is, with
  two exceptions below.
- **Leave the harness's tests out**: `test` and `test-all` never run
  `SPHarness/tests`, even when given a directory that holds it.
- **Never** choose the order of the checks, commit, push, call GitHub or
  start a file of the harness. Reading git is allowed.

## What changed: `SPH_BASE` and `SPH_CHANGED_FILES`

`check` and `test-impacted` get two variables from `verify.py --commit`:

- `SPH_BASE`: the full id of the commit to compare with, the merge-base
  of `HEAD` and the task's base;
- `SPH_CHANGED_FILES`: the path of a UTF-8 file, one path per line,
  relative to the root, sorted: the committed, staged, unstaged and
  untracked changes, deleted files and both sides of a move included. It
  is empty when nothing changed, and deleted after the run.

Both are set, or neither. Without them, treat everything as changed: the
harness cannot tell (no base can be reached, or a changed path holds a
newline), or the run is another one (`--quick`, `--full`). A project that
does not want to choose ignores them.

A test may start the project's own gate: take the two variables out of
the environment once read.

## What the harness does around them

- **`verify.py --commit`** fetches the base (a fetch is remembered for ten
  minutes) and computes the change set, once; then runs the lane check,
  doc drift, `check`, `test-impacted`, and the harness's tests that the
  change set calls for.
- **`verify.py --full`** runs `check`, `test-all`, then all the harness's
  tests.
- **`verify.py --quick <paths>`** gives `test` the project's paths, then
  runs the harness's tests on its own. A side with no path starts nothing.
- In the two first, a lane check, doc drift or `check` that fails, or
  could not run, stops the run before any test. From the tests on,
  nothing stops the rest. The last line gives the verdict
  ([quality-gate.md](quality-gate.md), "The verdict").
- **The setup** runs `worktree.sh` once, in a new or rebuilt worktree,
  after it has linked `.sph/venv` and before it pushes the branch; not in
  a worktree already set up. Its output goes to the setup's stderr. When
  it fails, nothing is pushed, the worktree is removed with whatever the
  brick left in it, its branch is kept, and the next setup starts again.
- **The finish** reports the last line of `after_merge.sh`'s output; a
  failure is a warning. The brick prints one line that stands alone, and
  starts anything long in the background.
- **The release** runs `release.sh` on a clean tree, then commits whatever
  it changed, pushes and tags. Its output is shown only when it fails, in
  the `detail` of the release's JSON; nothing is then committed or tagged.

The module that starts the bricks is `SPHarness/scripts/bricks.py`; the
setup's is `SPHarness/scripts/worktree-setup.sh`.

## An example

A project in Go, whose tests are fast enough to always run whole:

```sh
# scripts/project/verify.sh
verb="$1"
shift
case "$verb" in
    check)
        command -v golangci-lint >/dev/null || { echo "install golangci-lint"; exit 2; }
        golangci-lint run || { echo "rerun: golangci-lint run"; exit 1; }
        ;;
    test) go test "$@" || { echo "rerun: go test $*"; exit 1; } ;;
    test-impacted | test-all) go test -cover ./... || { echo "rerun: go test ./..."; exit 1; } ;;
    *) exit 2 ;;
esac
```

```sh
# scripts/project/release.sh
echo "$1" >VERSION
```

It has no `worktree.sh` and no `after_merge.sh`: there is nothing to do.

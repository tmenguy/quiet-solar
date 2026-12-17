#!/bin/bash
# Creates a git worktree for parallel story/bugfix development.
#
# Usage: bash SPHarness/scripts/worktree-setup.sh <branch> <worktrees_dir> <base>
# Result: <worktrees_dir>/<branch>/ on the branch <branch>, ready for development
#
# <branch> is the task branch, built by the caller (setup_task.py, from
# SPHarness/scripts/task_names.py): the script does not know how a task is named.
#
# <worktrees_dir> is an absolute path, created with its parents when missing:
# the directory the project settings give. The script does not read
# the settings — it does not parse JSON — so its caller (setup_task.py)
# resolves them; see SPHarness/docs/settings.md.
#
# <base> is the task's base branch: a new branch starts from
# origin/<base>. The caller (setup_task.py) has checked that it exists on
# origin; the script only checks that it is a branch name.
#
# In a new or rebuilt worktree whose branch records SPHarness as a git submodule,
# the script first fills it at the recorded commit: git leaves it empty. On a
# failure, the worktree is removed and its branch kept, as after a failed step of
# the project. A worktree already set up whose SPHarness is not filled is filled
# too, and kept whatever happens: a setup was killed, or its branch merged the
# commit that replaces a plain directory by the submodule. The caches of Python
# that this directory left are removed first; anything else there stops the
# setup, with nothing removed. Then the script links the worktree's .sph/venv to
# the main checkout's when that exists (SPHarness/scripts/harness_env.py holds
# the rule), then runs the project's brick, the main checkout's
# scripts/project/worktree.sh, when there is one
# (SPHarness/docs/project-scripts.md): what else a worktree takes from the main
# checkout is the project's. The brick gets this script's environment, which
# setup_task.py gives without the harness's.

set -euo pipefail

# Consolidate temp-file cleanup into a single EXIT trap. Each
# task below that needs a stderr-capture file pushes its mktemp result
# into TMPFILES; the trap rms them all on any exit path. This avoids the
# per-task-trap-overwrites-previous-trap foot-gun (bash only keeps one
# trap per signal).
TMPFILES=()
# shellcheck disable=SC2317  # invoked via trap, not directly
_sph_cleanup_tmpfiles() {
    if [ "${#TMPFILES[@]}" -gt 0 ]; then
        rm -f "${TMPFILES[@]}"
    fi
}
trap _sph_cleanup_tmpfiles EXIT

# The visible content of a directory, the first
# few offending names, one per line (empty when there is none).
# Exclusions:
#   - `.git` (exact): the tracked worktree's git dir/file.
#   - `.DS_Store` and the caches `__pycache__`, `.pytest_cache`,
#     `.mypy_cache`, `.ruff_cache`, `.tox`: transient files
#     a stale worktree dir is full of; they would otherwise false-positive
#     the content check and block recovery.
#   - Unless the second argument is `strict`: the tool dotfiles `.idea`,
#     `.vscode`, `.envrc`, `.python-version`, and `.venv`, `node_modules`.
#     A directory recreated without `.git` is checked
#     `strict` — a hand-written `.envrc` there is the user's, not clutter.
# Do NOT exclude `.gitignore`, `.gitattributes`, `.gitmodules` —
# if those are loose in a stale directory, the operator probably
# wants to know before we wipe them.
# Under pipefail, `head` closing the pipe early makes `find`
# die of SIGPIPE (status 141), which is not a failure here. Any other `find`
# failure fails the function: the check fails closed before an rm -rf.
_sph_visible_content() {
    local skip=(.git .DS_Store __pycache__ .pytest_cache .mypy_cache .ruff_cache .tox)
    if [ "${2:-}" != "strict" ]; then
        skip+=(.idea .vscode .envrc .python-version .venv node_modules)
    fi
    local args=() name
    for name in "${skip[@]}"; do
        args+=(! -name "$name")
    done
    { find "$1" -mindepth 1 -maxdepth 1 "${args[@]}" -print 2>/dev/null || [ $? -eq 141 ]; } | head -5
}

# Whether the output of `git ls-files -s` or `git ls-tree` read on stdin records
# SPHarness as a submodule; the same question as SPHarness/scripts/harness_submodule.py
# asks. The whole input is read: an early exit would kill git by SIGPIPE.
_sph_records_submodule() {
    awk '$1 == "160000" && $NF == "SPHarness" { found = 1 } END { exit !found }'
}

# Remove the worktree that this run created, whatever it holds; its branch is kept.
_sph_drop_worktree() {
    if ! git -C "$MAIN_DIR" worktree remove --force "$WORKTREE_DIR" >&2; then
        {
            echo "Warning: could not remove the worktree ${WORKTREE_DIR}; remove it before the next setup:"
            echo "  git worktree remove --force --force ${WORKTREE_DIR}"
        } >&2
    fi
}

# The harness's files in the worktree, when it is a submodule: its own copy, at
# the commit the index records, downloaded from its origin. On a failure, the
# worktree that this run created is removed: it is of no use. With `keep`, it is
# left: another run created it, and it may hold work. What follows `keep` goes
# to git.
# The address of a submodule is kept in the repository's configuration, which no
# update changes; the script does not either, since the user may have set it.
_sph_fill_harness() {
    if ! git -C "$WORKTREE_DIR" ls-files -s -- SPHarness | _sph_records_submodule; then
        return 0
    fi
    if ! git -C "$WORKTREE_DIR" submodule update --init "${@:2}" SPHarness >&2; then
        [ "${1:-}" = "keep" ] || _sph_drop_worktree
        echo "Error: SPHarness/ could not be filled in ${WORKTREE_DIR} (git submodule update --init SPHarness): fix what git says above (when the address of the harness changed in .gitmodules: git submodule sync SPHarness, in the main checkout), then run the setup again" >&2
        exit 1
    fi
}

# The same in a worktree already set up, when its submodule is not filled.
# Without a `.git` there, it may hold what the plain directory left, and git fills
# no directory that holds something. What Python alone wrote goes, the `.pyc` files
# of the `__pycache__` directories and the directories then empty, as in
# SPHarness/scripts/harness_submodule.py; with anything else, nothing is removed.
_sph_refill_harness() {
    local harness="${WORKTREE_DIR}/SPHarness" caches='.*/__pycache__/[^/]*\.pyc' others
    if ! git -C "$WORKTREE_DIR" ls-files -s -- SPHarness | _sph_records_submodule; then
        return 0
    fi
    if [ -e "${harness}/.git" ]; then
        # Only an interrupted fill leaves no script there. Its HEAD may already be
        # at the recorded commit, and git then writes no file unless it is forced.
        [ -e "${harness}/scripts" ] || _sph_fill_harness keep --force
        return 0
    fi
    if [ -d "$harness" ]; then
        # 141: `head` closed the pipe early, as in _sph_visible_content.
        if ! others="$({ (cd "$harness" && find . ! -type d ! -regex "$caches" -print) || [ $? -eq 141 ]; } | head -6)"; then
            echo "Error: could not list the content of ${harness}: nothing was removed." >&2
            exit 1
        fi
        if [ -n "$others" ]; then
            {
                echo "Error: SPHarness/ is now a submodule, and git cannot fill it in ${WORKTREE_DIR}, where it holds:"
                # Five are named; the sixth says that they are not all.
                echo "$others" | sed -e '6s|.*|  and more|' -e 's|^\./|  |'
                echo "Nothing was removed: move out what you want to keep, then run in ${WORKTREE_DIR}:"
                echo "  rm -rf SPHarness && git submodule update --init SPHarness"
            } >&2
            exit 1
        fi
        # What cannot be removed is said by find, then stops git below.
        find "$harness" -mindepth 1 \( -type d -o -regex "$caches" \) -delete || true
    fi
    _sph_fill_harness keep
}

USAGE="Usage: $0 <branch> <worktrees_dir> <base>"
if [ $# -ne 3 ]; then
    echo "$USAGE"
    exit 1
fi

# The branch is a task branch: a prefix (a letter, then letters and
# digits), an underscore and the issue number. Anything else is refused.
if ! [[ "$1" =~ ^[A-Za-z][A-Za-z0-9]*_[0-9]+$ ]]; then
    echo "$USAGE"
    exit 1
fi
BRANCH="$1"

# The base is a branch name, printed back by git as it is given.
if [ -z "$3" ] || [ "$(git check-ref-format --branch "$3" 2>/dev/null || true)" != "$3" ]; then
    echo "$USAGE"
    echo "Error: '$3' is not a valid base branch name"
    exit 1
fi
BASE="$3"

# The directory is resolved by the caller; trailing slashes removed.
case "$2" in
    /*) ;;
    *)
        echo "Error: the worktrees directory must be an absolute path, got '$2'"
        exit 1
        ;;
esac
WORKTREES_DIR="$2"
while [ "${#WORKTREES_DIR}" -gt 1 ] && [ "${WORKTREES_DIR%/}" != "$WORKTREES_DIR" ]; do
    WORKTREES_DIR="${WORKTREES_DIR%/}"
done

# Resolve main worktree reliably (works even if run from inside a worktree)
MAIN_DIR="$(git worktree list --porcelain | head -1 | sed 's/^worktree //')"

mkdir -p "$WORKTREES_DIR"
# Use the verbatim form for `git worktree add` — git records this exact
# path in `worktree list --porcelain`. Also compute the canonical form
# (`pwd -P` resolves symlinks like macOS's /var → /private/var). The
# membership check below accepts either representation, because git's
# own canonicalization rules vary across versions and platforms — and
# `pwd -P` alone diverges from `git worktree add`'s recorded path on
# macOS, breaking the membership match and triggering an unsafe
# `rm -rf` against a live tracked worktree.
WORKTREES_DIR_CANON="$(cd "$WORKTREES_DIR" && pwd -P)"
# `%/`: a worktrees directory of "/" gives "/<prefix>_<N>", not "//<prefix>_<N>".
WORKTREE_DIR="${WORKTREES_DIR%/}/${BRANCH}"
WORKTREE_DIR_CANON="${WORKTREES_DIR_CANON%/}/${BRANCH}"

# Track whether this run rebuilt the worktree directory.
# If we rebuilt it (either `worktree remove --force` or `rm -rf`), the
# divergence check at the end of the script must not refuse-and-loop
# against a pre-existing diverged origin/${BRANCH}: there is no operator
# work to preserve in a worktree we just threw away. Default "no" so
# the divergence check still fires on the no-rebuild path (e.g. a fresh
# `git worktree add` followed by an out-of-band manual push from another
# checkout).
WORKTREE_RECOVERED="no"

# The worktree of <branch> moved by hand into the directory given.
# Its `.git` file still points at its registration in this repository, which
# git lists at the old place: `git worktree repair` relinks it, so the block
# below finds it set up instead of wiping it as a stale directory. Only when
# the registration is this repository's, holds <branch>, and its old place
# is gone (a copy, not a move, is left to the block below).
# Both paths may be relative (`worktree.useRelativePaths`, git 2.48+):
# the `gitdir:` line to the worktree, the registration's `gitdir` to itself.
# Written relative to the old place, the `gitdir:` line no longer
# resolves after a move to another depth; the registration is then found by
# its name under this repository's worktrees, as `git worktree repair` does.
if [ -f "${WORKTREE_DIR}/.git" ]; then
    COMMON_DIR="$(git -C "$MAIN_DIR" rev-parse --path-format=absolute --git-common-dir)"
    MOVED_FROM="$(sed -n 's/^gitdir: //p' "${WORKTREE_DIR}/.git" | head -1)"
    case "$MOVED_FROM" in
        /* | "") ;;
        *)
            if [ -d "${WORKTREE_DIR}/${MOVED_FROM}" ]; then
                MOVED_FROM="${WORKTREE_DIR}/${MOVED_FROM}"
            else
                MOVED_FROM="${COMMON_DIR}/worktrees/$(basename "$MOVED_FROM")"
            fi
            ;;
    esac
    OLD_PLACE=""
    if [ -f "${MOVED_FROM}/gitdir" ]; then
        OLD_PLACE="$(cat "${MOVED_FROM}/gitdir")"
        case "$OLD_PLACE" in
            /* | "") ;;
            *) OLD_PLACE="${MOVED_FROM}/${OLD_PLACE}" ;;
        esac
    fi
    if [ -n "$MOVED_FROM" ] && [ -d "$MOVED_FROM" ] \
        && [ "$(cd "${MOVED_FROM}/../.." && pwd -P)" = "$(cd "$COMMON_DIR" && pwd -P)" ] \
        && [ "$(cat "${MOVED_FROM}/HEAD" 2>/dev/null)" = "ref: refs/heads/${BRANCH}" ] \
        && [ -n "$OLD_PLACE" ] && [ ! -e "$OLD_PLACE" ]; then
        # Git manages no moved worktree that holds a submodule: the repair
        # relinks the worktree alone, and git then fails inside.
        if git -C "$MAIN_DIR" ls-tree "refs/heads/${BRANCH}" -- SPHarness | _sph_records_submodule; then
            {
                echo "Error: worktree ${WORKTREE_DIR} was moved here by hand, and git cannot manage a moved worktree that holds a submodule (SPHarness/)."
                echo "Nothing was changed. Move it back, and re-run the setup with the directory it was in:"
                echo "  mv ${WORKTREE_DIR} ${OLD_PLACE%/.git}"
            } >&2
            exit 1
        fi
        echo "Worktree ${WORKTREE_DIR} was moved here by hand: repairing its registration..."
        git -C "$MAIN_DIR" worktree repair "$WORKTREE_DIR"
    fi
fi

# A worktree git lists on refs/heads/<branch> that lost its `.git` —
# its directory deleted by hand (no prune), or recreated since — makes
# `git worktree add` refuse the branch, here or in any other directory. Each
# such registration of this branch is removed, with its path exactly as the
# porcelain prints it, so the worktree is rebuilt in the directory given.
# A recreated directory goes first, when it holds nothing but `.DS_Store` and
# caches (`git worktree remove` refuses a directory without `.git`); one
# holding anything else stops the setup, as does an unreadable one. A locked registration is never touched: its volume
# may only be unmounted — `git worktree remove --force` refuses it, and so
# does the script before it empties a recreated directory. The awk reads the
# porcelain in paragraph mode, one block per worktree, matches a whole
# `branch` line (a branch X_17 never matches X_173), and prints `L <path>`
# for a locked one, `- <path>` otherwise.
REGISTRATION_CLEARED="no"
_sph_unlock_hint() {
    {
        echo "Error: could not remove the registration of worktree $1."
        echo "If it is locked because its volume is not mounted, mount it and re-run the setup."
        echo "Otherwise unlock it, and the re-run will drop it and rebuild the worktree:"
        echo "  git worktree unlock $1"
    } >&2
    exit 1
}
BRANCH_WORKTREES="$(git -C "$MAIN_DIR" worktree list --porcelain | awk -v b="branch refs/heads/${BRANCH}" '
    BEGIN { RS = ""; FS = "\n" }
    {
        hit = 0; locked = "-"
        for (i = 2; i <= NF; i++) {
            if ($i == b) hit = 1
            if ($i == "locked" || $i ~ /^locked /) locked = "L"
        }
        if (hit) { sub(/^worktree /, "", $1); print locked " " $1 }
    }')"
while IFS= read -r entry; do
    [ -n "$entry" ] || continue
    listed="${entry#? }"
    # An unreadable directory cannot tell whether it holds its `.git`.
    if [ -d "$listed" ] && ! { [ -r "$listed" ] && [ -x "$listed" ]; }; then
        {
            echo "Error: worktree ${listed} is listed by git but cannot be read."
            echo "Permission issue (possibly sudo-owned from a prior run). Resolve manually:"
            echo "  ls -la ${listed}"
            echo "  sudo chown -R \$(whoami) ${listed}   # if appropriate"
        } >&2
        exit 1
    fi
    [ -e "${listed}/.git" ] && continue
    if [ ! -e "$listed" ]; then
        echo "Worktree ${listed} is listed by git but its directory is gone."
    else
        echo "Worktree ${listed} is listed by git but its .git is gone."
        # Emptied below before the remove: a locked one is refused first.
        [ "${entry%% *}" = "L" ] && _sph_unlock_hint "$listed"
        if [ ! -d "$listed" ]; then
            CONTENT="(not a readable directory)"
        elif ! CONTENT="$(_sph_visible_content "$listed" strict)"; then
            echo "Error: could not list the content of ${listed}." >&2
            exit 1
        fi
        if [ -n "$CONTENT" ]; then
            {
                echo "Error: worktree ${listed} is listed by git but its .git is gone, and it holds:"
                echo "$CONTENT" | sed 's/^/  /'
                echo "Move these files out of ${listed}, remove the directory, and re-run the setup."
            } >&2
            exit 1
        fi
        rm -rf "$listed"
    fi
    echo "Removing its registration to recover..."
    git -C "$MAIN_DIR" worktree remove --force "$listed" || _sph_unlock_hint "$listed"
    REGISTRATION_CLEARED="yes"
done <<EOF_WORKTREES
${BRANCH_WORKTREES}
EOF_WORKTREES

# Worktree directory present? Distinguish fully-set-up (idempotent no-op)
# from partially-set-up (recover by removing and continuing). The previous
# unconditional `exit 1` here was a partial-state trap: any failure later
# in the script (e.g. a non-fast-forward `push -u`, network blip, or
# missing remote) left the worktree directory on disk and blocked all
# subsequent retries.
if [ -d "$WORKTREE_DIR" ]; then
    # Treat as fully set up only if git agrees this is a tracked worktree
    # whose HEAD is on $BRANCH AND whose upstream is origin/$BRANCH.
    # `grep -qxF` requires a full-line match (porcelain emits one entry per
    # line with the exact path) so a sibling prefix collision — e.g.
    # checking <prefix>_17 while <prefix>_173 also exists — cannot false-positive.
    IS_TRACKED_WORKTREE="no"
    # Accept either the verbatim or canonical form: `git worktree add`'s
    # recorded path may match either, depending on git version and
    # platform symlink layout (macOS /var → /private/var). Multiple `-e`
    # patterns to `grep -F` are portable on macOS bash 3.2 and Linux.
    if git -C "$MAIN_DIR" worktree list --porcelain \
        | grep -E "^worktree " \
        | sed 's/^worktree //' \
        | grep -qxF -e "$WORKTREE_DIR" -e "$WORKTREE_DIR_CANON"; then
        IS_TRACKED_WORKTREE="yes"
    fi
    # The cleanliness gate must run only on the destructive
    # arms, NOT before the happy-path no-op detection. A developer with
    # uncommitted edits in a healthy <prefix>_<N> worktree re-running setup
    # (re-symlink, re-verify upstream) was previously blocked by the
    # cleanliness check before reaching the "already set up" early-return.
    # Resolve happy path / detached-HEAD first; only then gate destructive
    # recovery on cleanliness.
    if [ "$IS_TRACKED_WORKTREE" = "yes" ]; then
        # Previously `|| echo ""` silently swallowed
        # rev-parse failure, which `git status` below catches in *most*
        # cases — but not when `.git` is a *file* with a bad gitdir
        # pointer (rev-parse fails first, status path never runs because
        # its `.git` guard sees `.git` as present). Capture stderr
        # and surface it; the operator gets a real remediation hint.
        RP_STDERR="$(mktemp -t worktree-setup.XXXXXX)"
        TMPFILES+=("$RP_STDERR")
        if ! ACTUAL_HEAD="$(git -C "$WORKTREE_DIR" rev-parse --abbrev-ref HEAD 2>"$RP_STDERR")"; then
            echo "Error: 'git rev-parse --abbrev-ref HEAD' failed in ${WORKTREE_DIR}."
            echo "  Stderr: $(cat "$RP_STDERR")"
            echo "The worktree's git metadata may be corrupted or the main checkout's"
            echo "worktree entry for it may have been removed. Resolve manually:"
            echo "  cd ${WORKTREE_DIR} && cat .git   # inspect gitdir pointer"
            echo "  ls -la ${MAIN_DIR}/.git/worktrees/"
            exit 1
        fi
        # `rev-parse --abbrev-ref HEAD` returns the literal string 'HEAD'
        # in detached state — the equality check below would silently
        # fail and fall through to destructive recovery, but detached
        # HEAD is often intentional inspection. Refuse and ask the
        # operator to resolve.
        if [ "$ACTUAL_HEAD" = "HEAD" ]; then
            echo "Error: worktree ${WORKTREE_DIR} is in detached-HEAD state."
            echo "Refusing to recover automatically — this may be intentional inspection."
            echo "Resolve manually:"
            echo "  cd ${WORKTREE_DIR} && git checkout ${BRANCH}   # or git switch -"
            echo "…then re-run this script."
            exit 1
        fi
        ACTUAL_UPSTREAM="$(git -C "$WORKTREE_DIR" rev-parse --abbrev-ref --symbolic-full-name '@{u}' 2>/dev/null || echo "")"
        if [ "$ACTUAL_HEAD" = "$BRANCH" ] && [ "$ACTUAL_UPSTREAM" = "origin/${BRANCH}" ]; then
            _sph_refill_harness
            # setup_task.py (_worktree_kept) reads this line: keep its wording in step.
            echo "Worktree ${WORKTREE_DIR} already set up on ${BRANCH} tracking origin/${BRANCH}."
            exit 0
        fi
    fi
    # Refuse to proceed when $WORKTREE_DIR is unreadable.
    # Otherwise `find` emits nothing, HAS_NONGIT_CONTENT stays empty, and
    # recovery falls through to `rm -rf` which then fails messily.
    if ! { [ -r "$WORKTREE_DIR" ] && [ -x "$WORKTREE_DIR" ]; }; then
        echo "Error: ${WORKTREE_DIR} exists but is not readable/executable."
        echo "Permission issue (possibly sudo-owned from a prior run). Resolve manually:"
        echo "  ls -la ${WORKTREE_DIR}"
        echo "  sudo chown -R \$(whoami) ${WORKTREE_DIR}   # if appropriate"
        exit 1
    fi
    # Refuse to silently destroy uncommitted work, stashes, or stray
    # user-created files. Both destructive recovery arms below
    # (`worktree remove --force` and `rm -rf`) drop content without
    # warning — guard with an explicit cleanliness check before touching
    # disk. The check has to cope with both a real tracked worktree
    # (`.git` present, `git status`/`git stash list` work) and an
    # untracked stale directory (may have no `.git`, may just contain
    # user-created files).
    DIRTY=""
    STASHES=""
    HAS_NONGIT_CONTENT=""
    if [ -d "${WORKTREE_DIR}/.git" ] || [ -f "${WORKTREE_DIR}/.git" ]; then
        # `if ! ...` rather than `2>/dev/null || true`: a real `git
        # status` failure (corrupt index, broken .git file) must surface
        # — not be swallowed and mistaken for "clean".
        if ! DIRTY="$(git -C "$WORKTREE_DIR" status --porcelain 2>/dev/null)"; then
            echo "Error: 'git status' failed in ${WORKTREE_DIR}."
            echo "The worktree's git metadata may be corrupted. Resolve manually:"
            echo "  cd ${WORKTREE_DIR} && git status   # inspect error"
            exit 1
        fi
        if ! STASHES="$(git -C "$WORKTREE_DIR" stash list 2>/dev/null)"; then
            # stash list is repo-wide; a failure here means the git command
            # itself broke. Leave STASHES empty rather than abort — the
            # status check above already gates real metadata corruption.
            STASHES=""
        fi
    fi
    if [ -d "$WORKTREE_DIR" ]; then
        OFFENDING="$(_sph_visible_content "$WORKTREE_DIR")"
        if [ -n "$OFFENDING" ]; then
            HAS_NONGIT_CONTENT="$OFFENDING"
        fi
    fi
    # When the worktree is tracked by porcelain but `.git`
    # has been manually removed, DIRTY/STASHES are empty (the
    # `.git`-present guard above short-circuits) and the prior
    # HAS_NONGIT_CONTENT clause was gated on `IS_TRACKED_WORKTREE="no"`.
    # Recovery would then `worktree remove --force` and wipe user
    # content. Gate destructive recovery on HAS_NONGIT_CONTENT whenever
    # `.git` is absent, regardless of tracked-status — DIRTY/STASHES are
    # unknowable in that state so they can't speak for cleanliness.
    NO_GIT_PRESENT="no"
    if [ ! -d "${WORKTREE_DIR}/.git" ] && [ ! -f "${WORKTREE_DIR}/.git" ]; then
        NO_GIT_PRESENT="yes"
    fi
    if [ -n "$DIRTY" ] || [ -n "$STASHES" ] || \
       { [ "$NO_GIT_PRESENT" = "yes" ] && [ -n "$HAS_NONGIT_CONTENT" ]; }; then
        echo "Error: ${WORKTREE_DIR} has uncommitted changes, stashes, or non-git content."
        echo "  Status:  ${DIRTY:-(none)}"
        echo "  Stashes: ${STASHES:-(none)}"
        echo "  Other:   ${HAS_NONGIT_CONTENT:-(none)}"
        echo "Refusing to destructively recover. Resolve manually:"
        echo "  ls -la ${WORKTREE_DIR}"
        exit 1
    fi
    if [ "$IS_TRACKED_WORKTREE" = "yes" ]; then
        echo "Worktree ${WORKTREE_DIR} exists but is in a partial state"
        echo "  (HEAD='${ACTUAL_HEAD}', upstream='${ACTUAL_UPSTREAM}')."
        # setup_task.py (_worktree_rebuilt) reads this line: keep its wording in step.
        echo "Removing tracked worktree to recover..."
        # Surface a clear remediation message if `worktree remove --force`
        # fails (locked worktree, corrupted .git file, permission). Without
        # this, `set -e` aborts with no actionable hint.
        if ! git -C "$MAIN_DIR" worktree remove --force "$WORKTREE_DIR"; then
            # setup_task.py (_worktree_rebuilt) reads this line: keep its wording in step.
            echo "Error: 'git worktree remove --force' failed on ${WORKTREE_DIR}."
            echo "The worktree may be locked. Try:"
            echo "  git worktree unlock ${WORKTREE_DIR}"
            echo "  git worktree remove --force ${WORKTREE_DIR}"
            echo "…then re-run this script."
            exit 1
        fi
        WORKTREE_RECOVERED="yes"
    else
        echo "Directory ${WORKTREE_DIR} exists but is not a tracked git worktree."
        # setup_task.py (_worktree_rebuilt) reads this line: keep its wording in step.
        echo "Removing stale directory to recover..."
        rm -rf "$WORKTREE_DIR"
        WORKTREE_RECOVERED="yes"
    fi
fi

# A registration cleared above proves the local branch is the one
# the deleted worktree held, and it may hold unpushed commits: no reset to
# origin/<branch>, even when a stale directory was removed above.
if [ "$REGISTRATION_CLEARED" = "yes" ]; then
    WORKTREE_RECOVERED="no"
fi

# Fetch latest so origin/<base> is up to date (safe whatever branch the main checkout is on)
echo "Fetching latest from origin..."
git -C "$MAIN_DIR" fetch origin

# When this run rebuilds the worktree, the local ${BRANCH}
# may have been recreated from origin/<base> (if refs/heads/${BRANCH} was
# also deleted before the rerun). If origin/${BRANCH} has commits not in
# origin/<base>, the divergence check below would refuse-and-loop forever:
# every rerun re-recreates the same fresh branch, the same divergence
# reappears, the push refuses, the partial-state arm fires next time,
# and the cycle repeats. Since the rebuild path threw away local state
# deliberately, resetting local to origin/${BRANCH} loses no work and
# turns `push -u` below into a no-op upload + upstream-set.
# Before the worktree exists: whatever fails after it, its removal leaves a
# branch that the next setup can push, and the files are filled once.
if [ "$WORKTREE_RECOVERED" = "yes" ]; then
    REBUILT_TIP="$(git -C "$MAIN_DIR" ls-remote --heads origin "refs/heads/${BRANCH}" | awk '{print $1}')"
    if [ -n "$REBUILT_TIP" ]; then
        echo "Worktree was rebuilt; resetting local ${BRANCH} to match origin/${BRANCH}..."
        if ! git -C "$MAIN_DIR" branch --force --no-track "$BRANCH" "$REBUILT_TIP"; then
            echo "Error: failed to reset local ${BRANCH} to origin/${BRANCH}."
            echo "Resolve manually:"
            echo "  cd ${MAIN_DIR} && git fetch origin ${BRANCH} && git branch --force ${BRANCH} origin/${BRANCH}"
            exit 1
        fi
    fi
fi

# Create worktrees parent directory if needed
mkdir -p "$WORKTREES_DIR"

# Create worktree — reuse existing branch or create new one
if git -C "$MAIN_DIR" show-ref --verify --quiet "refs/heads/${BRANCH}" 2>/dev/null; then
    # Warn if existing branch has diverged from its base: the base moved on since the branch left it
    # (origin/<base>, which a local branch of that name may not exist for; the
    # base must be an ancestor of the branch, not the reverse — a branch holding its own work is fine).
    if ! git -C "$MAIN_DIR" merge-base --is-ancestor "origin/${BASE}" "$BRANCH" 2>/dev/null; then
        echo "Warning: Branch ${BRANCH} has diverged from origin/${BASE}. Consider rebasing."
    fi
    echo "Creating worktree at ${WORKTREE_DIR} using existing branch ${BRANCH}..."
    git -C "$MAIN_DIR" worktree add "$WORKTREE_DIR" "$BRANCH"
else
    echo "Creating worktree at ${WORKTREE_DIR} on new branch ${BRANCH}..."
    git -C "$MAIN_DIR" worktree add "$WORKTREE_DIR" -b "$BRANCH" "origin/${BASE}"
fi

_sph_fill_harness

# One harness environment per repository, the main checkout's
# .sph/venv; a new or rebuilt worktree gets a link to it, before the project's
# brick. Without it, the setup says so (the hooks would say it at every call)
# and goes on.
HARNESS_VENV="${MAIN_DIR}/.sph/venv"
if [ -d "$HARNESS_VENV" ]; then
    if [ ! -e "${WORKTREE_DIR}/.sph/venv" ] && [ ! -L "${WORKTREE_DIR}/.sph/venv" ]; then
        mkdir -p "${WORKTREE_DIR}/.sph"
        ln -s "$HARNESS_VENV" "${WORKTREE_DIR}/.sph/venv"
        echo "Linked the harness's environment: ${WORKTREE_DIR}/.sph/venv -> ${HARNESS_VENV}" >&2
    fi
else
    echo "the harness's environment is missing: ${HARNESS_VENV}/bin/python — run: python3 SPHarness/scripts/harness_env.py --setup" >&2
fi

# The project's own brick, when the main checkout has one. It runs
# once, in the worktree, on a new or rebuilt worktree only (the early return
# above keeps one already set up), before the HEAD check and the push. Its
# output goes to stderr, which setup_task.py shows on a failure, and keeps the
# lines it parses on stdout. A failure removes the worktree this run created,
# whatever the brick left in it, and keeps its branch: the
# early return would keep a worktree whose branch already tracks
# origin/<branch>, and the cleanliness check would refuse one holding a file
# the brick wrote; the next setup creates it again and runs the brick again.
BRICK="${MAIN_DIR}/scripts/project/worktree.sh"
if [ -e "$BRICK" ] || [ -L "$BRICK" ]; then
    echo "Running the project's worktree step: ${BRICK}"
    set +e
    (cd "$WORKTREE_DIR" && bash "$BRICK" "$MAIN_DIR" "$WORKTREE_DIR") 1>&2
    BRICK_RC=$?
    set -e
    if [ "$BRICK_RC" -ne 0 ]; then
        _sph_drop_worktree
        echo "Error: the project's worktree step failed (exit ${BRICK_RC}): ${BRICK}" >&2
        exit 1
    fi
fi

# Verify the worktree's HEAD landed on the expected branch. A downstream
# session (e.g. Claude Desktop auto-isolation) that creates its own
# worktree on top of this one inherits HEAD — if HEAD is wrong here, the
# user ends up needing to "change the branch" manually after opening.
ACTUAL_BRANCH="$(git -C "$WORKTREE_DIR" rev-parse --abbrev-ref HEAD)"
if [ "$ACTUAL_BRANCH" != "$BRANCH" ]; then
    echo "Error: worktree HEAD is on '${ACTUAL_BRANCH}', expected '${BRANCH}'"
    echo "Attempting recovery with explicit checkout..."
    if ! git -C "$WORKTREE_DIR" checkout "$BRANCH"; then
        echo "Recovery failed. Worktree at ${WORKTREE_DIR} is in an inconsistent state."
        exit 1
    fi
    ACTUAL_BRANCH="$(git -C "$WORKTREE_DIR" rev-parse --abbrev-ref HEAD)"
    if [ "$ACTUAL_BRANCH" != "$BRANCH" ]; then
        echo "Recovery still failed. HEAD is on '${ACTUAL_BRANCH}'."
        exit 1
    fi
fi

# Detect non-fast-forward divergence BEFORE attempting `push -u`. Without
# this, a relaxed re-run after a failed push against a diverged
# origin/${BRANCH} always re-attempts the push and re-hits the same
# failure ad infinitum until the operator intervenes manually. Use
# `ls-remote` rather than a full `fetch` — cheaper and avoids mutating
# local refs in a setup script.
# Previously `2>/dev/null` suppressed network/auth errors,
# leaving REMOTE_TIP empty and silently turning the divergence guard
# into a no-op. Capture stderr alongside stdout and check the exit code
# explicitly so a genuine ls-remote failure is surfaced. An empty
# REMOTE_TIP now unambiguously means "branch doesn't exist on origin"
# rather than "we couldn't tell".
# The previous `2>&1` capture mixed SSH banners / MOTD /
# known_hosts warnings / X11-forwarding warnings into REMOTE_TIP_OUTPUT
# on *successful* ls-remote runs. `awk '{print $1}'` then emitted the
# first column of every line → REMOTE_TIP became multi-line garbage,
# downstream `cat-file -e`, fetch retry, and `merge-base --is-ancestor`
# misbehaved, and the operator saw a bogus non-fast-forward error.
# Route stdout (the SHA line — authoritative) and stderr (banners +
# error messages) to separate channels; report stderr only on failure.
LS_REMOTE_STDERR="$(mktemp -t worktree-setup.XXXXXX)"
TMPFILES+=("$LS_REMOTE_STDERR")
if ! REMOTE_TIP_OUTPUT="$(git -C "$WORKTREE_DIR" ls-remote --heads origin "$BRANCH" 2>"$LS_REMOTE_STDERR")"; then
    echo "Error: 'git ls-remote --heads origin ${BRANCH}' failed."
    echo "  Stderr: $(cat "$LS_REMOTE_STDERR")"
    echo "Cannot verify divergence before push. Resolve manually:"
    echo "  cd ${WORKTREE_DIR} && git ls-remote --heads origin ${BRANCH}"
    exit 1
fi
REMOTE_TIP="$(echo "$REMOTE_TIP_OUTPUT" | awk '{print $1}')"
# Empty REMOTE_TIP now genuinely means "branch doesn't exist on origin",
# not "ls-remote failed" and not "stderr contaminated the SHA pipeline".

if [ -n "$REMOTE_TIP" ]; then
    LOCAL_TIP="$(git -C "$WORKTREE_DIR" rev-parse "$BRANCH")"
    if [ "$REMOTE_TIP" != "$LOCAL_TIP" ]; then
        # `merge-base --is-ancestor` errors (not "false") if REMOTE_TIP
        # isn't reachable locally. The outer `!` inversion would then
        # misclassify "unfetched" as "divergence". Guarantee reachability
        # by fetching the branch once if needed.
        # The `cat-file -e` probe stays with `2>/dev/null` — non-zero
        # there just means "not in local objects" (i.e. need to fetch),
        # not a real error worth surfacing.
        if ! git -C "$WORKTREE_DIR" cat-file -e "${REMOTE_TIP}^{commit}" 2>/dev/null; then
            echo "Fetching origin/${BRANCH} to compare ancestry..."
            # Previously `2>/dev/null` swallowed the
            # `fatal: …` line the same way. Capture stderr and surface
            # it on failure.
            FETCH_STDERR="$(mktemp -t worktree-setup.XXXXXX)"
            TMPFILES+=("$FETCH_STDERR")
            if ! git -C "$WORKTREE_DIR" fetch origin "$BRANCH" 2>"$FETCH_STDERR"; then
                echo "Error: failed to fetch origin/${BRANCH} for divergence check."
                echo "  Stderr: $(cat "$FETCH_STDERR")"
                echo "Network or remote-access issue. Resolve manually:"
                echo "  cd ${WORKTREE_DIR} && git fetch origin ${BRANCH}"
                exit 1
            fi
        fi
        # Previously a boolean `if ! merge-base …` and
        # `2>/dev/null` collapsed rc=1 ("not ancestor", i.e. genuine
        # non-fast-forward) with rc>1 ("real git error": bad ref, broken
        # repo, etc.) into the same misleading "rebase manually"
        # message. Capture rc and stderr explicitly so each path gets
        # the right diagnostic. `set +e … set -e` around the bare call
        # is safest — pipefail / -e interactions in command-sub form are
        # subtle.
        MB_STDERR="$(mktemp -t worktree-setup.XXXXXX)"
        TMPFILES+=("$MB_STDERR")
        set +e
        git -C "$WORKTREE_DIR" merge-base --is-ancestor "$REMOTE_TIP" "$LOCAL_TIP" 2>"$MB_STDERR"
        MB_RC=$?
        set -e
        if [ "$MB_RC" -eq 0 ]; then
            : # remote tip is ancestor of local → fast-forward push is safe
        elif [ "$MB_RC" -eq 1 ]; then
            # genuine non-fast-forward
            echo "Error: origin/${BRANCH} has commits not in local ${BRANCH}."
            echo "  Remote tip: ${REMOTE_TIP}"
            echo "  Local tip:  ${LOCAL_TIP}"
            echo "Refusing to push (would be non-fast-forward)."
            echo "Resolve manually:"
            echo "  cd ${WORKTREE_DIR} && git fetch && git rebase origin/${BRANCH}"
            echo "…then re-run this script (or just 'git push')."
            exit 1
        else
            # rc > 1 → genuine git error (bad ref, broken repo, etc.)
            echo "Error: 'git merge-base --is-ancestor' failed (rc=${MB_RC})."
            echo "  Stderr: $(cat "$MB_STDERR")"
            echo "  Remote tip: ${REMOTE_TIP}"
            echo "  Local tip:  ${LOCAL_TIP}"
            echo "Cannot verify divergence. Resolve manually:"
            echo "  cd ${WORKTREE_DIR} && git log --oneline ${LOCAL_TIP} ${REMOTE_TIP}"
            exit 1
        fi
    fi
fi

# Publish the branch to origin and set upstream → origin/${BRANCH}.
# This makes `git push` / `git pull` Just Work without flags and guarantees
# the upstream is the feature branch, never origin/<base> (regardless of
# git's branch.autoSetupMerge default). Idempotent: if origin/${BRANCH}
# already exists and matches the local tip, push is a no-op but still
# (re)sets the upstream — repairing any pre-existing branch that was
# created with the old buggy origin/<base> upstream.
# Positioned AFTER the HEAD verification block so we never publish content
# from an unexpected HEAD to origin/${BRANCH}.
echo "Publishing ${BRANCH} to origin and setting upstream..."
# Wrap the push with explicit failure handling: under bare `set -e` the
# script aborts with no actionable hint on auth expiry, network drop,
# pre-push hook reject, or credential prompt hang.
# The previous wording said "Worktree IS fully set up locally
# — only the publish step failed", which misled operators into thinking
# a re-run would skip straight past setup. In fact the partial-state
# recovery arm rebuilds the worktree from scratch on the next run.
# Point at the manual retry as the primary remediation; note re-running
# as a slower-but-safe alternative.
if ! git -C "$WORKTREE_DIR" push -u origin "${BRANCH}"; then
    echo "Error: 'git push -u origin ${BRANCH}' failed."
    echo "Common causes: auth expired, network drop, pre-push hook reject."
    echo "The worktree is built locally and the failure is just in the"
    echo "publish step. The simplest fix is to retry the push directly:"
    echo "  cd ${WORKTREE_DIR} && git push -u origin ${BRANCH}"
    echo "Re-running this script would rebuild the worktree from scratch"
    echo "(slower, but harmless if you prefer that)."
    exit 1
fi

echo ""
echo "Worktree ready: ${WORKTREE_DIR}"
echo "Branch: ${BRANCH} (HEAD verified)"
echo "To start working: cd ${WORKTREE_DIR}"

#!/bin/bash
# Quiet Solar's worktree step (QS-579): what a fresh task worktree takes from
# the main checkout. Each pipeline's setup script (scripts/worktree-setup.sh,
# SPHarness/scripts/worktree-setup.sh) runs it, named by the setting
# worktree_step of its settings (.qs/settings.json, .sph/settings.json),
# right after `git worktree add`:
#
# Usage: scripts/worktree-step.sh <main checkout> <worktree>
#
# Both are absolute; the current directory is the worktree. Its output goes to
# the setup script's stderr; a non-zero exit fails the setup.

set -euo pipefail

if [ $# -ne 2 ] || [ ! -d "$1" ] || [ ! -d "$2" ]; then
    echo "Usage: $0 <main checkout> <worktree>" >&2
    exit 1
fi
MAIN_DIR="$1"
WORKTREE_DIR="$2"

# The links are absolute (QS-514): the worktree may be at any depth.
if [ -d "${MAIN_DIR}/venv" ]; then
    ln -s "${MAIN_DIR}/venv" "${WORKTREE_DIR}/venv"
    echo "Symlinked venv"
fi

# The environments of the two pipelines (QS-597). The setup script that runs
# this step has linked its own; without the other one, that pipeline's hooks
# would print an error at every shell command of the worktree, and the gate,
# which runs both pipelines' tests, could not run its suite.
for env in .qs/venv .sph/venv; do
    if [ -d "${MAIN_DIR}/${env}" ] && [ ! -e "${WORKTREE_DIR}/${env}" ] && [ ! -L "${WORKTREE_DIR}/${env}" ]; then
        mkdir -p "$(dirname "${WORKTREE_DIR}/${env}")"
        ln -s "${MAIN_DIR}/${env}" "${WORKTREE_DIR}/${env}"
        echo "Symlinked ${env}"
    fi
done

# Symlink config contents
# config/ may already exist as a directory (git creates it for tracked files like configuration.yaml).
# Symlink each non-git item inside config/ individually, same pattern as custom_components/.
if [ -d "${MAIN_DIR}/config" ]; then
    mkdir -p "${WORKTREE_DIR}/config"
    TRACKED_CONFIG="$(git -C "$MAIN_DIR" ls-files -- config/)"
    # F4: Enable dotglob so hidden files (.storage, .HA_VERSION, etc.) are included
    shopt -s dotglob
    for item in "${MAIN_DIR}/config"/*; do
        [ -e "$item" ] || continue
        name="$(basename "$item")"
        target="${WORKTREE_DIR}/config/${name}"
        # F15: Use fixed-string match instead of regex to avoid . metacharacter issues
        if echo "$TRACKED_CONFIG" | grep -qF "config/${name}"; then
            continue
        fi
        if [ ! -e "$target" ]; then
            ln -s "${MAIN_DIR}/config/${name}" "$target"
            echo "Symlinked config/${name}"
        fi
    done
    shopt -u dotglob
fi

# Symlink non-git custom_components
# quiet_solar is in git and already present in the worktree — skip it
if [ -d "${MAIN_DIR}/custom_components" ]; then
    for dir in "${MAIN_DIR}/custom_components"/*/; do
        [ -d "$dir" ] || continue
        name="$(basename "$dir")"
        target="${WORKTREE_DIR}/custom_components/${name}"
        if [ "$name" != "quiet_solar" ] && [ "$name" != "__pycache__" ] && [ ! -e "$target" ]; then
            # With no tracked package, the checkout has no such directory yet.
            mkdir -p "$(dirname "$target")"
            ln -s "${MAIN_DIR}/custom_components/${name}" "$target"
            echo "Symlinked custom_components/${name}"
        fi
    done
fi

# Copy the caches that make a fresh worktree's first gate fast. A copy, never
# a symlink: both are written during runs, and concurrent worktrees would
# corrupt a shared one.
#   - .mypy_cache spares the first mypy run its cold start (about 16 s);
#   - .testmondata gives `--impacted` a baseline to select tests against.
# A copied baseline can select too many tests, never too few: testmon keys on
# paths relative to the checkout and on content checksums, so a file whose
# content differs from the baseline has its tests selected again
# (tests/test_quality_gate.py::TestTestmonRelocationInvariant proves it with
# real testmon). The same property lets finish-task copy a worktree's
# baseline back to main after a merge. A seed on main never empties the
# baseline: it builds the next one aside and replaces it at the end, so a
# worktree created meanwhile gets the previous one.
# A missing cache only makes the first run slower. `cp -R` serves both the
# directory and the single file.
for cache in .mypy_cache .testmondata; do
    src="${MAIN_DIR}/${cache}"
    dst="${WORKTREE_DIR}/${cache}"
    case "$cache" in
        # The pre-commit run on a main checkout with no baseline selects every
        # test and builds one.
        .testmondata) populate="python scripts/qs/verify.py --commit" ;;
        *)            populate="python scripts/qs/verify.py --full" ;;
    esac
    if [ -e "$src" ]; then
        # A destination left by an interrupted setup may be truncated: start
        # from a clean copy. For the baseline that includes its SQLite
        # sidecars, which would otherwise be replayed over the new file.
        if [ -e "$dst" ]; then
            echo "Note: ${cache} already present in worktree — refreshing from main"
        fi
        rm -rf "$dst" "${dst}-wal" "${dst}-shm"
        # A partial copy (disk full, permissions) is removed: a broken cache
        # is worse than none.
        if cp -R "$src" "$dst"; then
            echo "Seeded ${cache} from main worktree"
        else
            rm -rf "$dst"
            echo "Warning: failed to copy ${cache} from main worktree — first inner-loop run will be slower"
            echo "  (run '${populate}' in ${MAIN_DIR}, then re-run setup, to populate it)"
        fi
    else
        echo "Warning: ${cache} absent in main worktree — first inner-loop run will be slower"
        echo "  (run '${populate}' in ${MAIN_DIR} to populate it)"
    fi
done

echo "To activate the venv: source venv/bin/activate"

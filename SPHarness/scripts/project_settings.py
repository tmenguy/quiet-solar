"""The project's settings: ``.sph/settings.json`` and its per-machine override (QS-514, QS-521, QS-540, QS-545).

Two files, both optional. Where they are read depends on what the read
is for: a check of a tree's own files against a setting (the ratchet,
``project_traces.py``, and the prefix guard) reads those of the tree it
checks; every other read, those of the **main checkout**, never a
worktree's copy (which may be at an older commit):

- ``.sph/settings.json``, tracked;
- ``.sph/settings.local.json``, ignored by git: a key it holds replaces
  the same key of the tracked file — but ``project_prefix``, which it
  may not hold, nor ``base_branch``, nor ``project_terms``, nor
  ``verify``, nor the steps.

Each is a JSON object, read as UTF-8 (a byte order mark is accepted). A
key the pipeline does not know is ignored. Seven keys are read:

- ``worktrees_dir``: the directory in which the worktree of issue
  ``<N>`` is the task's branch name. Every ``{project}`` in it is
  replaced by the project's name, the name of the main checkout's
  directory. Then ``~`` is expanded and a relative path is resolved
  against the main checkout; the result is normalized, symlinks left as
  they are. Absent from both files, it is :data:`DEFAULT_WORKTREES_DIR`.
- ``project_prefix``: the prefix of the task names, read by
  :func:`project_prefix` from the tracked file only. This module returns
  ``None`` for "no value": the default prefix lives in ``task_names.py``.
- ``base_branch``: the project's default base branch, read by
  :func:`base_branch` from the tracked file only;
  :data:`DEFAULT_BASE_BRANCH` when absent. This module is the one home of
  the literals of the base and protected branches
  (:data:`DEFAULT_BASE_BRANCH`, :data:`ALWAYS_PROTECTED`): the guard of
  ``SPHarness/tests/test_base_branch_guard.py`` keeps it so.
- ``project_terms``: the words that name the project, whose traces the
  ratchet ``project_traces.py`` counts in the pipeline's files; read by
  :func:`project_terms` from the tracked file only, ``[]`` when absent.
- ``verify``: the project's verification commands, which
  ``SPHarness/scripts/verify.py`` runs: an object whose keys ``quick``,
  ``commit``, ``full`` and ``after_merge`` each hold a command, a
  non-empty list of non-empty strings; read by :func:`verify_command`
  from the tracked file only, of the tree that ``verify.py`` checks (its
  own checkout), like the ratchet.
- ``worktree_step`` and ``release_step``: the project's own steps of the
  worktree setup and of the release (QS-579), each the path, relative to
  the repository root, of an executable file of the main checkout; read
  by :func:`worktree_step` and :func:`release_step` from the tracked file
  only, ``None`` when absent.

The lookup of a directory's main checkout (:func:`main_checkout_of`)
lives here too; ``utils.py`` re-exports it. The user's doc is
``SPHarness/docs/settings.md``.

Standard library only, and no sibling import: ``task_names.py`` imports
this module.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

DEFAULT_WORKTREES_DIR = "../{project}-worktrees"

# The base branch of a project whose settings name none, and the branches never taken for a task branch (QS-540).
DEFAULT_BASE_BRANCH = "main"
ALWAYS_PROTECTED = ("main", "master")

# 50, GitHub's limit on a label's name, minus the "base:" of the task's base label.
_BASE_MAX = 45

SETTINGS_FILES = (".sph/settings.json", ".sph/settings.local.json")


# What project_prefix may hold: ASCII letters and digits, a letter first, 16 at most. task_names.is_task_dir_shape
# accepts the same prefixes, followed by "_<N>": a test keeps the two in step.
_PREFIX = re.compile(r"[A-Za-z][A-Za-z0-9]{0,15}")

# What a project term may be: printable ASCII words separated by single spaces, a letter first — the terms
# project_traces.term_pattern counts as written (QS-553 D1).
_TERM = re.compile(r"[A-Za-z][!-~]*(?: [!-~]+)*")


class SettingsError(Exception):
    """A settings file cannot be used; the message names the file and what is wrong with it."""


class DirectoryNotFound(SettingsError):
    """A directory whose project is asked for does not exist (QS-521 D14); the message names it."""


def load(main: str | Path) -> dict[str, Any]:
    """The merged settings of the main checkout ``main``: the local file's keys over the tracked file's.

    Raises :class:`SettingsError`, naming the file, on a file that cannot
    be read or decoded, is not JSON, is not a JSON object, or whose
    ``worktrees_dir`` is not a non-empty string.
    """
    root = Path(os.path.abspath(main))
    merged: dict[str, Any] = {}
    for name in SETTINGS_FILES:
        merged.update(_read(root / name))
    return merged


def project_prefix(main: str | Path) -> str | None:
    """The prefix the settings of the tree ``main`` give, ``None`` when they give none; runs no git command.

    ``main`` is the main checkout for every read that names a task, the
    tree it checks for the ratchet and the prefix guard.

    ``None`` when ``.sph/settings.json`` does not exist or holds no
    ``project_prefix``. Raises :class:`SettingsError`, whose message starts
    with the file's path, when that file cannot be read, decoded or parsed,
    is not a JSON object, or holds a ``project_prefix`` that is not 1 to 16
    ASCII letters and digits starting with a letter (its ``worktrees_dir``
    is not looked at); else when ``.sph/settings.local.json`` is a JSON
    object that holds the key, whatever its value. A local file that cannot
    be used otherwise is ignored here.
    """
    return _tracked_only(main, "project_prefix", _prefix_problem)


def project_terms(main: str | Path, prefix_in: Callable[[str], str | None] | None = None) -> list[str]:
    """The terms of the project the tracked file of the main checkout ``main`` lists, in file order; ``[]`` when
    it lists none. Runs no git command.

    Each term is printable ASCII words (``!`` to ``~``) separated by
    single spaces, the first character an ASCII letter: the terms the
    ratchet counts as written; no two are equal ignoring case; and,
    ``prefix_in`` given, it answers ``None`` for each: it gives the prefix
    of the task names a term holds, which this module does not know
    (``TaskNames.prefix_in``). Raises :class:`SettingsError` as
    :func:`project_prefix` does, starting with the tracked file's path on
    a bad value, with the local file's path when it holds the key.
    """
    terms = _tracked_only(main, "project_terms", lambda value: _terms_problem(value, prefix_in))
    return [] if terms is None else list(terms)


VERIFY_KEYS = ("quick", "commit", "full", "after_merge")


def verify_command(root: str | Path, key: str) -> list[str] | None:
    """The command of the run ``key`` (one of :data:`VERIFY_KEYS`) in the setting ``verify`` of the tracked file
    of the tree ``root``; ``None`` when the setting or the key is absent. Runs no git command.

    Raises :class:`SettingsError` as :func:`project_prefix` does: starting
    with the tracked file's path then the key (``verify`` or
    ``verify.<key>``) when ``verify`` is not a JSON object or one of its
    known keys is not a non-empty list of non-empty strings — the other keys
    are ignored; with the local file's path when it holds ``verify``.
    """
    value = _tracked_only(root, "verify", _verify_problem)
    if value is None or value.get(key) is None:
        return None
    return list(value[key])


def _verify_problem(value: object) -> str | None:
    if not isinstance(value, dict):
        return f"verify must be a JSON object, not {json.dumps(value)}"
    for key in VERIFY_KEYS:
        if key not in value:
            continue
        command = value[key]
        if not (isinstance(command, list) and command and all(isinstance(a, str) and a for a in command)):
            return f"verify.{key} must be a command, a non-empty list of non-empty strings, not {json.dumps(command)}"
    return None


def _terms_problem(value: object, prefix_in: Callable[[str], str | None] | None) -> str | None:
    if not isinstance(value, list):
        return f"project_terms must be a list of strings, not {json.dumps(value)}"
    seen: set[str] = set()
    for term in value:
        if not isinstance(term, str):
            return f"project_terms must be a list of strings, not one holding {json.dumps(term)}"
        if (found := _term_problem(term)) is not None:
            return f"project_terms: {json.dumps(term)} {found}"
        if term.lower() in seen:
            return f"project_terms: {json.dumps(term)} is listed twice, ignoring case"
        seen.add(term.lower())
        held = None if prefix_in is None else prefix_in(term)
        if held is not None:
            return (
                f"project_terms: {json.dumps(term)} holds {held}, the prefix of the task names, which is counted "
                "already: the term would count it twice"
            )
    return None


def _term_problem(term: str) -> str | None:
    """What is wrong with the one term ``term`` (review F-012, F-017, F-020, F-021, F-022 of QS-545), ``None`` when
    nothing is."""
    if _TERM.fullmatch(term):
        return None
    return "must be printable ASCII, start with a letter and separate its words with single spaces"


def _prefix_problem(value: object) -> str | None:
    if isinstance(value, str) and _PREFIX.fullmatch(value):
        return None
    return f"project_prefix must be 1 to 16 ASCII letters and digits, starting with a letter, not {json.dumps(value)}"


def _tracked_only(main: str | Path, key: str, problem: Callable[[Any], str | None]) -> Any:
    """The value of ``key`` in the tracked file of the main checkout ``main``, ``None`` when absent; a key that
    only the tracked file may hold.

    Raises :class:`SettingsError` starting with the tracked file's path when
    that file cannot be read, decoded or parsed, is not a JSON object, or
    holds a value ``problem`` answers a text for (the text follows the
    path); else starting with the local file's path when
    ``.sph/settings.local.json`` is a JSON object that holds the key. A local
    file that cannot be used otherwise is ignored here.
    """
    root = Path(os.path.abspath(main))
    tracked, local = (root / name for name in SETTINGS_FILES)
    data = _read_object(tracked)
    if key in data and (found := problem(data[key])) is not None:
        raise SettingsError(f"{tracked}: {found}")
    try:
        overrides = _read_object(local)
    except SettingsError:
        overrides = {}
    if key in overrides:
        raise SettingsError(
            f"{local}: {key} cannot be set here; it belongs in {SETTINGS_FILES[0]}, the project's tracked file"
        )
    return data.get(key)


def base_problem(value: object) -> str | None:
    """``None`` when ``value`` may name a base branch, else one line saying what is wrong (QS-540 D2).

    A string of 45 characters at most, holding no ``,``, not ``@`` nor ``HEAD``
    in any case nor a name ending in ``_HEAD`` (git's pseudo-refs),
    that ``git check-ref-format --branch`` accepts and prints back as it
    is (which refuses ``@{-1}``). Whether it is a task branch is
    ``task_base``'s check. Git runs only for a string that passes the
    other checks.
    """
    if not isinstance(value, str) or not value:
        return f"a base branch must be a non-empty string, not {json.dumps(value)}"
    if value == "@" or value.upper() == "HEAD":
        # "@" is git's shorthand for HEAD (review F-022); a case-insensitive filesystem opens .git/HEAD for "head".
        return f"{value} is not a branch name: git reads it as the current commit"
    if value.upper().endswith("_HEAD"):  # FETCH_HEAD, ORIG_HEAD, MERGE_HEAD…: git's pseudo-refs (review F-030)
        return f"{value} is not a branch name: git reads it as one of its own pseudo-refs"
    if "," in value:
        return f"a base branch cannot hold a comma: {value}"
    if len(value) > _BASE_MAX:
        return f"a base branch has at most {_BASE_MAX} characters: {value}"
    if not _is_path(value):  # a NUL or a lone surrogate, which no git argument can hold
        return f"a base branch cannot hold a NUL or a lone surrogate: {json.dumps(value)}"
    try:
        result = subprocess.run(
            ["git", "check-ref-format", "--branch", value], capture_output=True, text=True, check=False
        )
    except OSError as exc:
        return f"could not check the branch name {value}: {exc}"
    if result.returncode != 0 or result.stdout.strip() != value:
        return f"not a valid branch name: {value}"
    return None


def base_branch(main: str | Path, also: Callable[[str], str | None] | None = None) -> str:
    """The base branch the settings of the main checkout ``main`` give; :data:`DEFAULT_BASE_BRANCH` when none.

    No git command runs when ``.sph/settings.json`` does not exist or holds
    no ``base_branch``. Raises :class:`SettingsError`, whose message starts
    with the file's path, when that file cannot be read, decoded or parsed,
    is not a JSON object, or holds a value with a :func:`base_problem` or,
    given, an ``also`` problem (the caller's own check); else when
    ``.sph/settings.local.json`` is a JSON object that holds the key,
    whatever its value. A local file that cannot be used otherwise is
    ignored here.
    """

    def problem(value: object) -> str | None:
        found = base_problem(value) or (also(value) if also is not None and isinstance(value, str) else None)
        return None if found is None else f"base_branch: {found}"

    value = _tracked_only(main, "base_branch", problem)
    return DEFAULT_BASE_BRANCH if value is None else value


def worktree_step(main: str | Path) -> Path | None:
    """The absolute path of the project's worktree step under the main checkout ``main``, ``None`` when the
    tracked file names none (QS-579); raises :class:`SettingsError` as :func:`step` does."""
    return step(main, "worktree_step")


def release_step(main: str | Path) -> Path | None:
    """The absolute path of the project's release step under the main checkout ``main``, ``None`` when the
    tracked file names none (QS-579); raises :class:`SettingsError` as :func:`step` does."""
    return step(main, "release_step")


def step(main: str | Path, key: str) -> Path | None:
    """The project's step ``key`` of the tracked file of the main checkout ``main``: its absolute path, ``None``
    when absent. Runs no git command.

    The value is a path relative to ``main`` that stays inside it once
    normalized, naming a regular file that is executable. Raises
    :class:`SettingsError` as :func:`project_prefix` does, starting with
    the tracked file's path on a bad value, with the local file's path
    when it holds the key.
    """
    root = Path(os.path.abspath(main))
    value = _tracked_only(root, key, lambda found: _step_problem(root, key, found))
    return None if value is None else Path(os.path.normpath(root / value))


def _step_problem(root: Path, key: str, value: object) -> str | None:
    if not _is_path(value):
        return f"{key} must be a non-empty string that a path can hold, not {json.dumps(value)}"
    assert isinstance(value, str)  # _is_path checked it
    if os.path.isabs(value):
        return f"{key} must be relative to the repository root, not {value}"
    normalized = os.path.normpath(value)
    if normalized == ".." or normalized.startswith(".." + os.sep):
        return f"{key}: {value} leaves the repository"
    path = root / normalized
    if normalized == "." or not path.is_file():
        return f"{key}: {value} is not a regular file of the main checkout"
    if not os.access(path, os.X_OK):
        return f"{key}: {value} is not executable"
    return None


def _read(path: Path) -> dict[str, Any]:
    data = _read_object(path)
    if "worktrees_dir" in data and not _is_path(data["worktrees_dir"]):
        raise SettingsError(
            f"{path}: worktrees_dir must be a non-empty string that a path can hold (no NUL, no lone surrogate), "
            f"not {json.dumps(data['worktrees_dir'])}"
        )
    return data


def _read_object(path: Path) -> dict[str, Any]:
    """The JSON object of ``path``; ``{}`` when it does not exist; :class:`SettingsError` when it is no JSON object."""
    found = read_object(path)
    return {} if found is None else found


def read_object(
    path: Path, object_pairs_hook: Callable[[list[tuple[str, Any]]], dict[str, Any]] | None = None
) -> dict[str, Any] | None:
    """The JSON object of the file ``path``, read as UTF-8 (a byte order mark accepted); ``None`` when it does not
    exist. :class:`SettingsError`, whose message starts with the path, when it cannot be read or decoded, is not
    JSON — a ``ValueError`` of ``object_pairs_hook`` included — or is no JSON object."""
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise SettingsError(f"{path}: cannot be read ({exc})") from None
    except ValueError as exc:
        raise SettingsError(f"{path}: cannot be decoded as UTF-8 ({exc})") from None
    try:
        data = json.loads(text, object_pairs_hook=object_pairs_hook)
    except (ValueError, RecursionError) as exc:
        raise SettingsError(f"{path}: not valid JSON ({exc})") from None
    if not isinstance(data, dict):
        raise SettingsError(f"{path}: not a JSON object")
    return data


def _is_path(value: Any) -> bool:
    """A non-empty string the filesystem calls accept: no NUL, and strict UTF-8 (no lone surrogate, which a
    JSON ``\\ud800`` or ``\\udc80`` escape gives; ``os.fsencode`` would let the second through)."""
    if not isinstance(value, str) or not value or "\0" in value:
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def worktrees_dir(main: str | Path) -> Path:
    """The directory of the worktrees, as the settings of ``main`` give it; raises what :func:`load` raises."""
    return _resolve(main, load(main).get("worktrees_dir", DEFAULT_WORKTREES_DIR))


def default_worktrees_dir(main: str | Path) -> Path:
    """:data:`DEFAULT_WORKTREES_DIR`, resolved for ``main``, whatever the files say; reads no file, never raises."""
    return _resolve(main, DEFAULT_WORKTREES_DIR)


def _resolve(main: str | Path, value: str) -> Path:
    root = os.path.abspath(main)
    path = os.path.expanduser(value.replace("{project}", os.path.basename(root)))
    return Path(os.path.normpath(os.path.join(root, path)))


def git_common_dir(path: Path) -> Path | None:
    """The git common dir of the repository ``path`` is in (``<main>/.git``), or ``None``.

    ``None`` when git fails or cannot be run — a ``path`` that does not exist
    or is outside any repository included. ``git -C`` names the directory, so
    no ``cwd=``: the caller's own directory may already be gone. Calls
    :func:`subprocess.run` directly.
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if result.returncode != 0 or not result.stdout.strip():
        return None
    common = Path(result.stdout.strip())
    if not common.is_absolute():
        common = path / common
    return Path(os.path.realpath(common))


def main_checkout_of(path: str | Path) -> Path | None:
    """The main checkout of the repository ``path`` is in, resolved; else ``None`` (git fails or cannot run).

    The first worktree ``git worktree list --porcelain`` gives, as the setup
    and the finish find it: in a ``--separate-git-dir`` layout the parent of
    the git common dir is not the main checkout (review F-003 of QS-521).
    ``git -C`` names the directory, so no ``cwd=``.
    """
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "worktree", "list", "--porcelain"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    for line in result.stdout.splitlines():
        if line.startswith("worktree "):
            return Path(os.path.realpath(line.removeprefix("worktree ")))
    return None


def unignored_problem(main: str | Path, directory: Path, probe: str) -> str | None:
    """``None`` when ``directory`` may hold the worktrees of the main checkout ``main``, else the text to show.

    Both paths are resolved, and the directories compared by identity
    (``os.path.samefile`` on the existing ancestors of ``directory``), not
    by spelling: on a case-insensitive volume ``.GIT`` is ``.git``. A
    directory outside the main checkout is fine, with no git call. The
    main checkout itself and its ``.git`` are refused. Elsewhere inside the
    main checkout, git must ignore the worktree paths under the directory:
    ``git check-ignore``, which reads every ignore source git reads, tests
    ``<directory>/<probe>``, ``probe`` being the name of a worktree
    directory (the caller builds it); otherwise the text gives the line to
    add.
    """
    root = os.path.realpath(main)
    where = os.path.realpath(directory)
    git_dir = os.path.join(root, ".git")
    inside = None
    for ancestor in _ancestors(where):
        if _same(ancestor, git_dir):
            return (
                f"the worktrees directory {directory} is inside the main checkout's .git: choose another worktrees_dir"
            )
        if _same(ancestor, root):
            inside = ancestor
            break
    if inside is None:
        return None
    if inside == where:
        return f"the worktrees directory {directory} is the main checkout itself: choose another worktrees_dir"
    relative = Path(os.path.relpath(where, inside)).as_posix()
    try:
        result = subprocess.run(
            # "./": a leading ":" would be read as pathspec magic, even after "--".
            ["git", "-C", root, "check-ignore", "-q", "--", f"./{relative}/{probe}"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return f"could not check that git ignores the worktrees directory {directory}: {exc}"
    if result.returncode == 0:
        return None
    if result.returncode == 1:
        return (
            f"the worktrees directory {directory} is inside the main checkout and git does not ignore it: "
            f"add the line /{relative}/ to .gitignore or to .git/info/exclude, then run the setup again"
        )
    reason = (result.stderr or "").strip() or f"git check-ignore exited {result.returncode}"
    return f"could not check that git ignores the worktrees directory {directory}: {reason}"


# The lstat errors that say a path is missing: its parent is looked at instead.
_MISSING = (FileNotFoundError, NotADirectoryError)


def uncreatable_problem(directory: Path) -> str | None:
    """``None`` when ``directory`` exists or can be created, else the text to show (review F-023).

    Its deepest ancestor that is not missing must be a directory this
    process can write into: an unmounted volume, a read-only parent or a
    regular file on the way fails here, before anything is created. A path
    that cannot be looked at (a name too long for the filesystem, QS-518)
    fails too: it is reported, not taken as missing. So does a name below
    that ancestor longer than its filesystem allows (``PC_NAME_MAX``).
    """
    # lstat: a dangling link (an unmounted volume) is the ancestor, and not a directory. Any error but "missing"
    # stops the walk, else a name too long would pass on its writable parent. The root always answers, so there
    # is always one.
    where = os.path.abspath(directory)
    looked = ((path, _lstat_error(path)) for path in _ancestors(where))
    ancestor, error = next(item for item in looked if not isinstance(item[1], _MISSING))
    prefix = f"the worktrees directory {directory} cannot be created:"
    if error is not None:
        return f"{prefix} {ancestor} cannot be looked at ({error.strerror or error})"
    if not (os.path.isdir(ancestor) and os.access(ancestor, os.W_OK | os.X_OK)):
        return f"{prefix} {ancestor} is not a directory this user can write into"
    # lstat stops at the first missing directory, so it never sees a too-long name below it (review F-001).
    limit = _name_max(ancestor)
    missing = Path(os.path.relpath(where, ancestor)).parts
    too_long = next((name for name in missing if 0 < limit < len(os.fsencode(name))), None)
    if too_long is not None:
        return f"{prefix} the name {too_long} is longer than the {limit} bytes the filesystem allows"
    return None


def _name_max(directory: str) -> int:
    """The longest name, in bytes, the filesystem of ``directory`` allows; ``0`` when it does not say."""
    try:
        return os.pathconf(directory, "PC_NAME_MAX")
    except OSError:
        return 0


def _lstat_error(path: str) -> OSError | None:
    """The error ``os.lstat`` raises on ``path``; ``None`` when it answers."""
    try:
        os.lstat(path)
    except OSError as exc:
        return exc
    return None


def _ancestors(path: str) -> list[str]:
    """``path``, then each of its parents up to the root."""
    found = [path]
    while (parent := os.path.dirname(found[-1])) != found[-1]:
        found.append(parent)
    return found


def _same(path: str, other: str) -> bool:
    """``path`` and ``other`` are the same existing directory; ``False`` when either cannot be looked at."""
    try:
        return os.path.samefile(path, other)
    except OSError:
        return False

#!/usr/bin/env python3
"""What a task branch changes, against which base: the harness's one answer.

The lane check, the doc-drift check, the selection of the harness's tests
and the pre-commit run (``verify.py --commit``, which hands the answer to
the project's bricks) all ask the same two questions — which branch is this
task diffed against, and which paths does it change — and read the answers
here:

- :func:`gate_base`: ``$GITHUB_BASE_REF`` (CI on a PR), else the ``base:``
  label of the task's issue, else the project's setting ``base_branch``;
  resolved once per process.
- :func:`base_ladder`: ``origin/<base>``, then ``<base>``, then the
  upstream's merge-base — the first that shares history with ``HEAD``. No
  fetch.
- :func:`fetched_base`: the ladder after a fetch of ``origin/<base>``, which
  is remembered for ten minutes.
- :func:`paths`: every path the branch changes against its merge-base with
  the base, or ``None`` when git cannot say.
- :func:`fetched_changes`: the merge-base and the paths together, after the
  fetch: what the pre-commit run reads, once.
- :func:`task_issue` and :func:`issue_labels`: the task's issue, from its
  branch, and its labels — read once per process, and kept for ten minutes
  in ``.lane_check_cache`` when they hold a complete lane declaration
  (never in CI).

No project file imports this module, and it imports none. Standard library only, with its siblings
``project_settings``, ``task_base``, ``task_names`` and ``targets``: CI
runs it on a bare interpreter.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

import project_settings  # type: ignore[import-not-found]
import targets  # type: ignore[import-not-found]
import task_base  # type: ignore[import-not-found]
import task_names  # type: ignore[import-not-found]

REPO_ROOT = Path(__file__).resolve().parents[2]

# The labels' file cache: keyed on (issue, branch), ten minutes, never read nor written in CI. A network call in the
# pre-commit loop is the cost it saves.
LABEL_CACHE_FILE = REPO_ROOT / ".lane_check_cache"
LABEL_CACHE_TTL_S = 600.0

# Bound on the `gh issue view` label read: on a half-dead network and a cold cache an unbounded call would hang the
# pre-commit run. A timeout is exit 124, read as "the labels could not be read".
GH_TIMEOUT_S = 10.0

# Bound on the fetch of the base: a dead or slow remote leaves a stale base and a warning, never a run that hangs.
FETCH_TIMEOUT_S = 15.0
# How long a fetch of the base is remembered. Safe: a stale base is older, so the change set is a superset of the
# fresh one. A failed fetch is not remembered.
FETCH_TTL_S = 600.0

# The truthy spellings CI providers use for `CI`, and GitHub Actions' own `GITHUB_ACTIONS`.
_CI_TRUTHY = ("1", "true", "yes", "on", "y", "t")

# The base, resolved once per process (`gate_base`); the labels of each (issue, branch), read once per process and
# shared by the base and the lane check (`issue_labels`).
_GATE_BASE: str | None = None
_LABELS: dict[tuple[int, str], list[str] | None] = {}


def run(cmd: list[str], timeout: float | None = None, cwd: str | None = None) -> subprocess.CompletedProcess[str]:
    """Run ``cmd`` from ``cwd`` (the repository root by default), its output captured as UTF-8 (undecodable bytes
    replaced).

    A timeout is exit 124 (its partial output kept, the stderr naming the
    timeout), a missing executable exit 127: callers read return codes,
    never exceptions.
    """
    try:
        return subprocess.run(
            cmd, capture_output=True, encoding="utf-8", errors="replace", cwd=cwd or str(REPO_ROOT), timeout=timeout
        )
    except subprocess.TimeoutExpired as exc:
        out, err = (_decode(value) for value in (exc.stdout, exc.stderr))
        note = f"timed out after {timeout}s"
        return subprocess.CompletedProcess(
            cmd, 124, stdout=out, stderr=f"{err}\n{note}".strip() if err.strip() else note
        )
    except FileNotFoundError as exc:
        return subprocess.CompletedProcess(cmd, 127, stdout="", stderr=str(exc))


def _decode(value: bytes | str | None) -> str:
    if value is None:
        return ""
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else value


def emit(name: str, line: str) -> None:
    """Write ``[name] line`` to stderr."""
    print(f"[{name}] {line.rstrip()}", file=sys.stderr)


def is_ci() -> bool:
    """True under CI: a truthy ``CI`` (``1``/``true``/``yes``/``on``/``y``/``t``, any case), or ``GITHUB_ACTIONS``."""
    if os.environ.get("CI", "").strip().lower() in _CI_TRUTHY:
        return True
    return os.environ.get("GITHUB_ACTIONS", "").strip().lower() in _CI_TRUTHY


# ---------------------------------------------------------------------------
# The task's issue and its labels
# ---------------------------------------------------------------------------


def task_issue(branch_override: str | None = None) -> tuple[int, str] | None:
    """``(issue, branch)`` of the task branch ``<prefix>_<N>`` checked out, or ``None``.

    On CI's detached checkout of a pull request, ``git branch
    --show-current`` is empty: the branch is then ``branch_override`` (the
    workflow passes ``${{ github.head_ref }}``); locally the override is
    ignored. A branch that has not the shape of a task branch under some
    prefix gives ``None`` before any settings file is read; else the prefix
    is the one the settings of :data:`REPO_ROOT` give, and
    ``project_settings.SettingsError`` is raised to the caller. The issue is
    ASCII digits matched in full: ``<prefix>_332_2`` names no issue.
    """
    result = run(["git", "branch", "--show-current"])
    branch = result.stdout.strip() if result.returncode == 0 else ""
    if not branch and is_ci() and branch_override:
        branch = branch_override.strip()
    if not task_names.is_task_dir_shape(branch):
        return None
    issue = task_names.names(REPO_ROOT).issue_from_branch(branch)
    return None if issue is None else (issue, branch)


def issue_labels(issue: int, branch: str) -> list[str] | None:
    """The label names of ``issue``; ``None`` when ``gh`` cannot give them. Read once per process.

    Only a complete lane declaration is written to the file cache, so a
    label fixed after a failed check is read again on the next run.
    """
    key = (issue, branch)
    if key not in _LABELS:
        _LABELS[key] = _read_labels(issue, branch)
    return _LABELS[key]


def _read_label_cache(issue: int, branch: str) -> list[str] | None:
    if is_ci():
        return None
    try:
        data = json.loads(LABEL_CACHE_FILE.read_text(encoding="utf-8"))
    except OSError, json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or data.get("issue") != issue or data.get("branch") != branch:
        return None
    stamp = data.get("time")
    now = time.time()
    # A stored time in the future (clock skew) or past the TTL both mean "read again".
    if not isinstance(stamp, (int, float)) or stamp > now or now - stamp > LABEL_CACHE_TTL_S:
        return None
    labels = data.get("labels")
    if not isinstance(labels, list) or not all(isinstance(label, str) for label in labels):
        return None
    return labels


def _read_labels(issue: int, branch: str) -> list[str] | None:
    """:func:`issue_labels` without the process's memo."""
    cached = _read_label_cache(issue, branch)
    if cached is not None:
        return cached
    try:
        result = run(["gh", "issue", "view", str(issue), "--json", "labels"], timeout=GH_TIMEOUT_S)
    except OSError:
        return None
    if result.returncode != 0:
        return None
    try:
        # `"labels": null` is readable: no labels, which the declaration check fails on its own merits. A value
        # that is no object, or an entry with no name, cannot be read.
        labels = [label["name"] for label in json.loads(result.stdout).get("labels") or []]
    except json.JSONDecodeError, TypeError, KeyError, AttributeError:
        return None
    ok, _missing, _message = targets.validate_declaration(labels)
    if ok and not is_ci():
        try:
            LABEL_CACHE_FILE.write_text(
                json.dumps({"issue": issue, "branch": branch, "labels": labels, "time": time.time()}),
                encoding="utf-8",
            )
        except OSError:
            pass
    return labels


# ---------------------------------------------------------------------------
# The base and the change set
# ---------------------------------------------------------------------------


def gate_base() -> str:
    """The branch the task is diffed against, resolved once per process (:func:`resolve_gate_base`)."""
    global _GATE_BASE  # noqa: PLW0603 - one base per process
    if _GATE_BASE is None:
        _GATE_BASE = resolve_gate_base()
    return _GATE_BASE


def resolve_gate_base() -> str:
    """``$GITHUB_BASE_REF`` when set and not empty (CI on a PR); else the ``base:`` label of the issue of a task
    branch; else the project's setting ``base_branch`` — on a branch that is no task's, with no ``base:`` label,
    or, with a warning, when the task's names or labels cannot be read or hold two or an invalid ``base:`` label;
    else, with a warning, when the setting cannot be read or :data:`REPO_ROOT` is in no repository, the default
    base."""
    pr_base = os.environ.get("GITHUB_BASE_REF", "").strip()
    if pr_base:
        return pr_base
    labelled, problem = None, None
    main = project_settings.main_checkout_of(REPO_ROOT)
    try:
        names = task_names.names(REPO_ROOT)
        resolved = task_issue()
    except project_settings.SettingsError as exc:
        names, resolved, problem = None, None, f"the task's names cannot be read ({exc})"
    if names is not None and resolved is not None:
        issue, branch = resolved
        labels = issue_labels(issue, branch)
        if labels is None:
            problem = f"the labels of issue #{issue} could not be read"
        else:
            try:
                labelled = task_base.from_labels(labels, names)
            except task_base.TaskBaseError as exc:
                problem = f"the labels of issue #{issue} give no base ({exc})"
    if labelled is not None:
        return labelled
    try:
        # Names that cannot be read leave the task-branch check out: the same file, when there is one, gives the
        # setting.
        if names is not None:
            base = task_base.setting(main, names)
        elif main is not None:
            base = project_settings.base_branch(main)
        else:
            base = project_settings.DEFAULT_BASE_BRANCH
    except project_settings.SettingsError as exc:
        base = project_settings.DEFAULT_BASE_BRANCH
        problem = f"the project's setting base_branch cannot be read ({exc})"
    if problem is not None:
        emit("base", f"warning: {problem} — diffing against origin/{base}")
    return base


def base_ladder(warn: bool = True) -> str | None:
    """Walk ``origin/<base>`` → ``<base>`` → the upstream's merge-base, ``<base>`` being :func:`gate_base`; no fetch.

    A candidate ref is taken only when it shares a merge-base with
    ``HEAD``: a shallow clone can resolve ``origin/<base>`` to a commit with
    no common ancestor. ``warn=False`` silences the warning about such a
    ref. ``None`` when nothing resolves (offline, or a fresh clone with no
    upstream).
    """
    base = gate_base()
    for ref in (f"origin/{base}", base):
        if run(["git", "rev-parse", "--verify", ref]).returncode != 0:
            continue
        if run(["git", "merge-base", ref, "HEAD"]).returncode == 0:
            return ref
        if warn:
            emit("base", f"warning: {ref} has no merge-base with HEAD (shallow clone?) — skipping")
    upstream = run(["git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}"])
    tracked = upstream.stdout.strip()
    if upstream.returncode == 0 and tracked:
        found = run(["git", "merge-base", "HEAD", tracked])
        sha = found.stdout.strip()
        if found.returncode == 0 and sha:
            return sha
    return None


def _fetch_head_field(base: str) -> str:
    """How ``FETCH_HEAD``'s last field starts for a fetched branch: ``branch '<name>' of <remote url>``, after the
    sha and an optional ``not-for-merge`` flag, tab-separated."""
    return f"branch '{base}' of "


def _normalize_remote_url(url: str) -> str:
    """``url`` as ``FETCH_HEAD`` spells it: git drops the user (``git@host:…``, ``https://user:password@host/…``)
    and a trailing ``.git`` there, ``git remote get-url`` keeps them."""
    trimmed = re.sub(r"^([a-z0-9+.-]+://)?[^/@]*@", r"\1", url.strip().rstrip("/"))
    return trimmed[: -len(".git")] if trimmed.endswith(".git") else trimmed


def _fetch_head_records_origin_base(marker: Path) -> bool:
    """True when ``FETCH_HEAD`` records a fetch that brought **origin's** base down.

    It records the last fetch of *anything*: ``gh pr checkout <n>``, ``git
    fetch origin <other>``, an editor fetching tags. And of any remote: in a
    fork's clone, ``git fetch upstream <base>`` leaves ``origin/<base>`` as
    stale as it was, so the URL is compared too. The base flagged
    ``not-for-merge`` counts: the ref came down. Any failure is ``False``,
    which fetches.

    (The base ref's own file says nothing: after a clone it is packed, and
    git does not rewrite it when a fetch finds no new commit.)
    """
    remote = run(["git", "remote", "get-url", "origin"])
    if remote.returncode != 0:
        return False
    origin_url = _normalize_remote_url(remote.stdout)
    if not origin_url:
        return False
    wanted = _fetch_head_field(gate_base())
    try:
        content = marker.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    for line in content.splitlines():
        field = line.split("\t")[-1].strip()
        if field.startswith(wanted) and _normalize_remote_url(field[len(wanted) :]) == origin_url:
            return True
    return False


def _fetch_head_age() -> float | None:
    """The seconds since ``origin/<base>`` was last fetched; ``None``, which fetches, when unknown.

    Git names the marker: a linked worktree has its own. Unknown too: an
    empty marker (a failed fetch bumps its time and truncates it: taken for
    fresh, it would silence the warning for ten minutes), a marker of
    another fetch (:func:`_fetch_head_records_origin_base`), and a time in
    the future (a clock that moved).
    """
    probe = run(["git", "rev-parse", "--git-path", "FETCH_HEAD"])
    raw = probe.stdout.strip()
    if probe.returncode != 0 or not raw:
        return None
    marker = REPO_ROOT / raw
    try:
        stat = marker.stat()
    except OSError:
        return None
    if stat.st_size == 0 or not _fetch_head_records_origin_base(marker):
        return None
    age = time.time() - stat.st_mtime
    return age if age >= 0 else None


def _fetch() -> None:
    """``git fetch origin <base>``, bounded; a failure warns: the base may be stale, and the next run tries again."""
    base = gate_base()
    if run(["git", "fetch", "origin", base], timeout=FETCH_TIMEOUT_S).returncode != 0:
        emit("base", f"warning: `git fetch origin {base}` failed/timed out — diff base may be stale vs CI")


def fetched_base() -> str | None:
    """:func:`base_ladder` after a fetch of ``origin/<base>``, so that the local change set is CI's.

    A fetch less than :data:`FETCH_TTL_S` old is not made again, unless
    nothing resolves: a skipped fetch is never the reason to give up.
    """
    age = _fetch_head_age()
    skipped = age is not None and age < FETCH_TTL_S
    if skipped:
        assert age is not None
        ago = f"{int(age)}s" if age < 60 else f"{int(age // 60)}m"
        emit("base", f"fetch skipped (origin/{gate_base()} fetched {ago} ago)")
    else:
        _fetch()
    base = base_ladder()
    if base is None and skipped:
        _fetch()
        base = base_ladder(warn=False)  # the first walk said what it skips
    if base is not None:
        emit("base", f"diff base: {base}")
    return base


class Changes(NamedTuple):
    """What the branch changes: ``base``, the full id of the merge-base of ``HEAD`` and the task's base, and
    ``paths``, sorted (:func:`paths`)."""

    base: str
    paths: list[str]


def fetched_changes() -> Changes | None:
    """The change set of the pre-commit run, untracked files included, after the fetch (:func:`fetched_base`);
    ``None`` when no base resolves or git fails."""
    base = fetched_base()
    return None if base is None else _changes_since(base, untracked=True)


def paths() -> list[str] | None:
    """Every tracked path this branch changes against its merge-base with the base (:func:`base_ladder`), sorted;
    ``None`` when git cannot say. The listings are :func:`_changes_since`'s.

    For the lane check and CI's doc-drift check: a local scratch file must
    not earn a verdict CI, which sees tracked files only, would not give.
    The pre-commit run, which judges what the next commit may hold, adds the
    untracked files (:func:`fetched_changes`).
    """
    base = base_ladder(warn=False)
    changes = None if base is None else _changes_since(base, untracked=False)
    return None if changes is None else changes.paths


def _changes_since(base: str, *, untracked: bool) -> Changes | None:
    """The merge-base of ``HEAD`` and the ref ``base``, and every path changed since; ``None`` when git cannot say.

    **A union of listings, all scoped to the merge-base**, as no single git
    diff covers the committed range and the working state:

    1. ``git diff <merge-base>`` — the working tree: the unstaged edits;
    2. ``git diff <merge-base> HEAD`` — the committed range (``base...HEAD``):
       a file changed in a commit and restored in the working tree stays;
    3. ``git diff --cached <merge-base>`` — the index: a file staged then
       restored in the working tree is what the next commit lands;
    4. ``git ls-files --others --exclude-standard`` — the untracked files, when
       ``untracked``.

    Scoped to the merge-base, not to the base's tip: the base's own commits
    since the fork stay out.

    **NUL-delimited** (``-z``): ``core.quotePath`` would C-quote a non-ASCII
    path, and a path may hold a newline. Fields are not stripped.
    **``--no-renames``**: a moved file lists both its sides.
    **Fail-closed**: any git failure gives ``None``, never a shorter list.
    """
    found = run(["git", "merge-base", base, "HEAD"])
    merge_base = found.stdout.strip()
    if found.returncode != 0 or not merge_base:
        return None
    listings = [
        ["git", "diff", "--name-only", "-z", "--no-renames", merge_base],
        ["git", "diff", "--name-only", "-z", "--no-renames", merge_base, "HEAD"],
        ["git", "diff", "--name-only", "-z", "--no-renames", "--cached", merge_base],
    ]
    if untracked:
        listings.append(["git", "ls-files", "--others", "--exclude-standard", "-z"])
    changed: set[str] = set()
    for cmd in listings:
        listing = run(cmd)
        if listing.returncode != 0:
            return None
        changed.update(field for field in listing.stdout.split("\0") if field)
    return Changes(merge_base, sorted(changed))

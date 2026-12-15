#!/usr/bin/env python3
"""What a task branch changes, against which base: the harness's one answer.

The lane check, the doc-drift check and the project's gate all ask the
same two questions — which branch is this task diffed against, and which
paths does it change — and read the answers here:

- :func:`gate_base`: ``$GITHUB_BASE_REF`` (CI on a PR), else the base
  ``verify.py --commit`` hands to its command (:data:`BASE_ENV`), else the
  ``base:`` label of the task's issue, else the project's setting
  ``base_branch``; resolved once per process.
- :func:`base_ladder`: ``origin/<base>``, then ``<base>``, then the
  upstream's merge-base — the first that shares history with ``HEAD``. No
  fetch: a caller that wants a fresh ``origin/<base>`` fetches first.
- :func:`paths`: every path the branch changes against its merge-base with
  the base, or ``None`` when git cannot say.
- :func:`task_issue` and :func:`issue_labels`: the task's issue, from its
  branch, and its labels — read once per process, and kept for ten minutes
  in ``.lane_check_cache`` when they hold a complete lane declaration
  (never in CI).

A project's own gate may import this module; this module never imports the
project's gate. Standard library only, with its siblings
``project_settings``, ``task_base``, ``task_names`` and ``targets``: CI
runs it on a bare interpreter.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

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

# The base `verify.py --commit` resolved, handed to the project's command it runs: that process takes it rather
# than reading the issue's labels a second time.
BASE_ENV = "HARNESS_GATE_BASE"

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
    never exceptions. The project's gate runs its commands through it too.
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
    """``$GITHUB_BASE_REF`` when set and not empty (CI on a PR); else :data:`BASE_ENV` when set and not empty
    (the base of the ``verify.py --commit`` that runs this process); else the ``base:`` label of the issue of a task
    branch; else the project's setting ``base_branch`` — on a branch that is no task's, with no ``base:`` label,
    or, with a warning, when the task's names or labels cannot be read or hold two or an invalid ``base:`` label;
    else, with a warning, when the setting cannot be read, the default base."""
    for variable in ("GITHUB_BASE_REF", BASE_ENV):
        handed = os.environ.get(variable, "").strip()
        if handed:
            return handed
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
        # Names that cannot be read leave the task-branch check out: the same file gives the setting.
        base = project_settings.base_branch(main) if names is None else task_base.setting(main, names)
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


def paths(*, untracked: bool) -> list[str] | None:
    """Every path this branch changes against its merge-base with the base, sorted; ``None`` when git cannot say.

    ``untracked=True`` adds the untracked files: the pre-commit run judges
    what the next commit may hold. The lane check and CI's doc-drift check
    ask without them: a local scratch file must not earn a verdict CI, which
    sees tracked files only, would not give.

    **A union of listings, all scoped to the merge-base**, as no single git
    diff covers the committed range and the working state:

    1. ``git diff <merge-base>`` — the working tree: the unstaged edits;
    2. ``git diff <merge-base> HEAD`` — the committed range (``base...HEAD``):
       a file changed in a commit and restored in the working tree stays;
    3. ``git diff --cached <merge-base>`` — the index: a file staged then
       restored in the working tree is what the next commit lands;
    4. ``git ls-files --others --exclude-standard`` — the untracked files, on
       request.

    Scoped to the merge-base, not to the base's tip: the base's own commits
    since the fork stay out.

    **NUL-delimited** (``-z``): ``core.quotePath`` would C-quote a non-ASCII
    path, and a path may hold a newline. Fields are not stripped.
    **``--no-renames``**: a moved file lists both its sides.
    **Fail-closed**: any git failure, or no base, gives ``None``, never a
    shorter list.
    """
    base = base_ladder(warn=False)
    if base is None:
        return None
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
    return sorted(changed)

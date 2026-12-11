"""A task's base branch: the setting, the issue's ``base:<branch>`` label, the protected branches (QS-540).

Every task starts from a base branch and its PR goes back to it. The
project's default is the setting ``base_branch`` of the tracked
``.qs/settings.json`` (:func:`project_settings.base_branch`); a task set up
with ``--base <branch>`` has another. The setup writes the base of every
task as the label ``base:<branch>`` of its issue, which every phase reads
(:func:`of_task`); an issue with no such label has the setting's base.

A base name passes :func:`project_settings.base_problem` and is not one of
the project's task branches (:func:`problem`): a task's finish deletes its
own branch, which must never be a base.

:func:`setting` raises ``project_settings.SettingsError`` and never exits;
only a script's ``main`` calls :func:`require_setting`, which stops the
script with exit 2 (the guard ``test_only_a_main_stops`` keeps it so).

The git and ``gh`` calls go through ``utils.run_git`` / ``utils.run_gh``.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import project_settings  # type: ignore[import-not-found]
import task_names  # type: ignore[import-not-found]

import utils  # type: ignore[import-not-found]

LABEL_PREFIX = "base:"
LABEL_COLOR = "0E8A16"
LABEL_DESCRIPTION = "The task's base branch"


class TaskBaseError(Exception):
    """An issue's ``base:`` labels give no usable base; the message names the labels."""


def label(base: str) -> str:
    """The label that records ``base`` as a task's base: ``base:<base>``."""
    return f"{LABEL_PREFIX}{base}"


def problem(value: object, names: task_names.TaskNames) -> str | None:
    """``None`` when ``value`` may be a task's base, else one line saying what is wrong (D2)."""
    found = project_settings.base_problem(value)
    if found is None and isinstance(value, str) and names.issue_from_branch(value) is not None:
        found = f"{value} is shaped like a task branch of this project"
    return found


def setting(main: str | Path | None, names: task_names.TaskNames) -> str:
    """The project's default base: the setting of the main checkout ``main``.

    :data:`project_settings.DEFAULT_BASE_BRANCH` when ``main`` is ``None``
    (no repository). Raises ``project_settings.SettingsError`` as
    :func:`project_settings.base_branch` does, and, naming the tracked
    file, for a value shaped like one of the project's task branches.
    """
    if main is None:
        return project_settings.DEFAULT_BASE_BRANCH
    value = project_settings.base_branch(main)
    if names.issue_from_branch(value) is not None:
        tracked = Path(os.path.abspath(main)) / project_settings.SETTINGS_FILES[0]
        raise project_settings.SettingsError(
            f"{tracked}: base_branch: {value} is shaped like a task branch of this project"
        )
    return value


def require_setting(main: str | Path | None, names: task_names.TaskNames) -> str:
    """:func:`setting`; on a ``SettingsError``, print the stop and exit 2. Only a script's ``main`` calls it.

    The stop is ``{"error": "bad project settings", "detail": <message>}``
    on stdout and ``error: bad project settings: <message>`` on stderr, as
    ``task_names.require_names`` prints them.
    """
    try:
        return setting(main, names)
    except project_settings.SettingsError as exc:
        import sys  # noqa: PLC0415

        fields = task_names.stop_fields(exc)
        print(json.dumps(fields, indent=2))
        print(f"error: {fields['error']}: {fields['detail']}", file=sys.stderr)
        raise SystemExit(2) from None


def from_labels(labels: list[str], names: task_names.TaskNames) -> str | None:
    """The base of the issue's one ``base:`` label; ``None`` when it has none.

    Raises :class:`TaskBaseError` naming the labels when there are two or
    more, or naming the label when its base has a :func:`problem`.
    """
    found = [name for name in labels if name.startswith(LABEL_PREFIX)]
    if not found:
        return None
    if len(found) > 1:
        raise TaskBaseError(f"the issue has {len(found)} base labels ({', '.join(found)}): it may have one only")
    base = found[0].removeprefix(LABEL_PREFIX)
    reason = problem(base, names)
    if reason is not None:
        raise TaskBaseError(f"the label {found[0]} names no usable base: {reason}")
    return base


def of_task(labels: list[str] | None, setting: str, names: task_names.TaskNames) -> str:
    """The task's base: its issue's ``base:`` label, else ``setting`` (``labels`` ``None``: not read)."""
    if labels is None:
        return setting
    return from_labels(labels, names) or setting


def ensure_label(base: str) -> str | None:
    """Make sure the repository has the label ``base:<base>``; ``None``, or the error text.

    An existing label whose name differs only in case is an error: GitHub
    label names ignore case, so it would be the one put on the issue.
    """
    name = label(base)
    try:
        listed = utils.run_gh(["label", "list", "--search", name, "--json", "name", "--limit", "100"], check=False)
    except OSError as exc:
        return f"gh label list failed: {exc}"
    if listed.returncode != 0:
        return f"gh label list failed: {utils.last_line(listed)}"
    try:
        existing = [entry["name"] for entry in json.loads(listed.stdout or "[]")]
    except (ValueError, TypeError, KeyError) as exc:
        return f"gh label list gave an answer that cannot be read ({exc})"
    if name in existing:
        return None
    clash = next((other for other in existing if other.lower() == name.lower()), None)
    if clash is not None:
        return f"the repository has the label {clash}, which differs from {name} only in case: rename it to {name}"
    try:
        created = utils.run_gh(
            ["label", "create", name, "--color", LABEL_COLOR, "--description", LABEL_DESCRIPTION], check=False
        )
    except OSError as exc:
        return f"gh label create failed: {exc}"
    if created.returncode == 0 or "already exists" in (created.stderr or ""):
        return None
    return f"gh label create failed: {utils.last_line(created)}"


def set_label(where: str | Path | None, issue: int, base: str, labels: list[str]) -> str | None:
    """Make ``base:<base>`` the one ``base:`` label of ``issue``, whose labels are ``labels``; ``None``, or the error.

    One ``gh issue edit``, run in ``where``; none when ``base:<base>`` is
    already the only ``base:`` label.
    """
    wanted = label(base)
    others = [name for name in labels if name.startswith(LABEL_PREFIX) and name != wanted]
    if wanted in labels and not others:
        return None
    args = ["issue", "edit", str(issue), "--add-label", wanted]
    for other in others:
        args += ["--remove-label", other]
    try:
        result = utils.run_gh(args, check=False, cwd=None if where is None else str(where))
    except OSError as exc:
        return f"gh issue edit failed: {exc}"
    if result.returncode != 0:
        return f"gh issue edit failed: {utils.last_line(result)}"
    return None


def _git(where: str | Path, args: list[str]) -> subprocess.CompletedProcess[str] | str:
    """``git -C <where> <args>``, or the error text when git cannot be run."""
    try:
        return utils.run_git(["-C", str(where), *args], check=False)
    except OSError as exc:
        return f"git cannot be run: {exc}"


def on_origin(where: str | Path, base: str) -> str | None:
    """``None`` when ``base`` is a branch of ``origin``; else ``"<base> does not exist on origin"`` or git's error."""
    result = _git(where, ["ls-remote", "--exit-code", "--heads", "origin", f"refs/heads/{base}"])
    if isinstance(result, str):
        return result
    if result.returncode == 0:
        return None
    if result.returncode == 2:
        return f"{base} does not exist on origin"
    return f"git ls-remote origin failed: {utils.last_line(result)}"


def branch_exists(where: str | Path, branch: str) -> bool | str:
    """Whether ``branch`` exists locally or on ``origin``: ``True``, ``False``, or git's error text."""
    local = _git(where, ["show-ref", "--verify", "--quiet", f"refs/heads/{branch}"])
    if isinstance(local, str):
        return local
    if local.returncode == 0:
        return True
    if local.returncode != 1:
        return f"git show-ref failed: {utils.last_line(local)}"
    remote = _git(where, ["ls-remote", "--exit-code", "--heads", "origin", f"refs/heads/{branch}"])
    if isinstance(remote, str):
        return remote
    if remote.returncode == 0:
        return True
    if remote.returncode == 2:
        return False
    return f"git ls-remote origin failed: {utils.last_line(remote)}"


def protected(setting: str, pr_base: str | None = None) -> frozenset[str]:
    """The branches never taken for a task branch nor deleted: ``main``, ``master``, ``setting``, ``pr_base``."""
    found = {*project_settings.ALWAYS_PROTECTED, setting}
    if pr_base:
        found.add(pr_base)
    return frozenset(found)

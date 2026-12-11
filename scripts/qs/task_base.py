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

    def task_branch(value: str) -> str | None:
        return f"{value} is shaped like a task branch of this project" if names.issue_from_branch(value) else None

    return project_settings.base_branch(main, task_branch)


def require_setting(main: str | Path | None, names: task_names.TaskNames) -> str:
    """:func:`setting`; on a ``SettingsError``, print the stop and exit 2. Only a script's ``main`` calls it.

    The stop is ``{"error": "bad project settings", "detail": <message>}``
    on stdout and ``error: bad project settings: <message>`` on stderr, as
    ``task_names.require_names`` prints them.
    """
    try:
        return setting(main, names)
    except project_settings.SettingsError as exc:
        raise task_names.stop(exc) from None


def _is_base_label(name: str) -> bool:
    """``name`` is a ``base:`` label, its prefix in any case: GitHub label names ignore case (review F-012)."""
    return name[: len(LABEL_PREFIX)].lower() == LABEL_PREFIX


def from_labels(labels: list[str], names: task_names.TaskNames) -> str | None:
    """The base of the issue's one ``base:`` label; ``None`` when it has none.

    Raises :class:`TaskBaseError` naming the labels when there are two or
    more, or naming the label when its prefix is not written ``base:`` or its
    base has a :func:`problem`.
    """
    found = [name for name in labels if _is_base_label(name)]
    if not found:
        return None
    if len(found) > 1:
        raise TaskBaseError(f"the issue has {len(found)} base labels ({', '.join(found)}): it may have one only")
    if not found[0].startswith(LABEL_PREFIX):
        raise TaskBaseError(f"the label {found[0]} must be written {LABEL_PREFIX}{found[0][len(LABEL_PREFIX) :]}")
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


def unchanged(labels: list[str], base: str) -> bool:
    """``base:<base>`` is already the one ``base:`` label of ``labels``."""
    return [name for name in labels if _is_base_label(name)] == [label(base)]


def edited(labels: list[str], base: str) -> list[str]:
    """``labels`` once :func:`set_label` has run: every ``base:`` label replaced by ``base:<base>``."""
    return [name for name in labels if not _is_base_label(name)] + [label(base)]


def set_label(where: str | Path | None, issue: int, base: str, labels: list[str]) -> str | None:
    """Make ``base:<base>`` the one ``base:`` label of ``issue``, whose labels are ``labels``; ``None``, or the error.

    Nothing runs when the label is already the only ``base:`` one
    (:func:`unchanged`). Else the label is made in the repository
    (:func:`ensure_label`), then one ``gh issue edit``, run in ``where``,
    adds it and removes the other ``base:`` labels. A ``base:`` label that
    holds a comma, which ``gh`` would split, is refused before any change.
    An error names the command to run by hand.
    """
    if unchanged(labels, base):
        return None
    wanted = label(base)
    others = [name for name in labels if _is_base_label(name) and name != wanted]
    comma = next((name for name in others if "," in name), None)
    if comma is not None:
        return (
            f"the label {comma} of issue #{issue} holds a comma, which gh cannot remove: remove it from the issue "
            "on GitHub, then run again"
        )
    args = ["issue", "edit", str(issue), "--add-label", wanted]
    for other in others:
        args += ["--remove-label", other]
    by_hand = " ".join(["gh", *args])
    error = ensure_label(base)
    if error is not None:
        return f"the label {wanted} could not be made ({error}): run gh label create {wanted} --color {LABEL_COLOR}, then {by_hand}"
    try:
        result = utils.run_gh(args, check=False, cwd=None if where is None else str(where))
    except OSError as exc:
        return f"issue #{issue} could not be labelled {wanted} (gh issue edit failed: {exc}): run {by_hand}"
    if result.returncode != 0:
        return f"issue #{issue} could not be labelled {wanted} ({utils.last_line(result)}): run {by_hand}"
    return None


def _git(where: str | Path, args: list[str]) -> subprocess.CompletedProcess[str] | str:
    """``git -C <where> <args>``, or the error text when git cannot be run."""
    try:
        return utils.run_git(["-C", str(where), *args], check=False)
    except OSError as exc:
        return f"git cannot be run: {exc}"


def remote_heads(where: str | Path, branches: list[str]) -> set[str] | str:
    """Which of ``branches`` exist on ``origin``, in one ``git ls-remote`` (review F-009); or git's error text."""
    result = _git(where, ["ls-remote", "--heads", "origin", *(f"refs/heads/{branch}" for branch in branches)])
    if isinstance(result, str):
        return result
    if result.returncode != 0:
        return f"git ls-remote origin failed: {utils.last_line(result)}"
    heads = {line.split("\t", 1)[-1].strip() for line in result.stdout.splitlines() if "\t" in line}
    return {branch for branch in branches if f"refs/heads/{branch}" in heads}


def on_origin(where: str | Path, base: str) -> str | None:
    """``None`` when ``base`` is a branch of ``origin``; else ``"<base> does not exist on origin"`` or git's error."""
    heads = remote_heads(where, [base])
    if isinstance(heads, str):
        return heads
    return None if base in heads else f"{base} does not exist on origin"


def local_branch(where: str | Path, branch: str) -> bool | str:
    """Whether ``branch`` exists in the repository of ``where``, no network: ``True``, ``False``, or git's error."""
    local = _git(where, ["show-ref", "--verify", "--quiet", f"refs/heads/{branch}"])
    if isinstance(local, str):
        return local
    if local.returncode in (0, 1):
        return local.returncode == 0
    return f"git show-ref failed: {utils.last_line(local)}"


def protected(setting: str, pr_base: str | None = None) -> frozenset[str]:
    """The branches never taken for a task branch nor deleted: ``main``, ``master``, ``setting``, ``pr_base``."""
    found = {*project_settings.ALWAYS_PROTECTED, setting}
    if pr_base:
        found.add(pr_base)
    return frozenset(found)

#!/usr/bin/env python3
"""The lane check: the task's issue declares its lane, and the change set is told what it crosses.

Every task is born in exactly one lane, declared by one ``kind:*`` and one
``target:*`` label on its issue (``targets.validate_declaration``). On a
task branch, the check:

0. classifies every tracked changed path (``change_set.paths``) with the
   setting ``paths`` of the checked tree, failing when it cannot be used;
   an unclassified path is listed as an FYI, fail-open by design;
1. reads the issue's labels (``change_set.issue_labels``);
2. when ``gh`` or git cannot answer: skips with a warning locally, fails in
   CI (which has a token and a network);
3. fails on a missing or incomplete declaration, printing the commands that
   fix it;
4. warns, never fails, when the change set touches files of the other
   target: purpose, not path, decides the target.

On a branch that is no task's it does nothing. ``SPHarness/scripts/verify.py``
runs it in the pre-commit run and as ``--lane-check`` in CI. Standard
library only, with its siblings.
"""

from __future__ import annotations

import os
import sys
from typing import NamedTuple

import change_set  # type: ignore[import-not-found]
import project_settings  # type: ignore[import-not-found]
import targets  # type: ignore[import-not-found]


class LaneCheckResult(NamedTuple):
    """The check's verdict; :func:`check` never prints, :func:`emit_result` maps it.

    ``declaration_missing`` is what fails: a missing or inconsistent
    declaration, bad project settings, or in CI an unreadable input.
    ``warning`` is the cross-target text, or the local skip notice. ``fyi``
    lists the unclassified paths.
    """

    declaration_missing: str | None = None
    warning: str | None = None
    fyi: str | None = None


def _unavailable(reason: str, fyi: str | None) -> LaneCheckResult:
    """An input that cannot be read: a local warning and a skip (offline must not block); in CI, a failure."""
    if change_set.is_ci():
        return LaneCheckResult(declaration_missing=f"lane check: {reason} — failing closed in CI", fyi=fyi)
    return LaneCheckResult(warning=f"lane check: {reason} — skipping (local)", fyi=fyi)


def _bad_settings(exc: project_settings.SettingsError) -> LaneCheckResult:
    return LaneCheckResult(declaration_missing=f"lane check FAILED: bad project settings — {exc}")


def check(branch_override: str | None = None) -> LaneCheckResult:
    """Steps 0-4 of the module's docstring. Never exits, never prints.

    The issue is resolved first, so a branch that is no task's runs no
    other git command. ``branch_override`` names the task branch on CI's
    detached checkout (``change_set.task_issue``).
    """
    try:
        resolved = change_set.task_issue(branch_override)
    except project_settings.SettingsError as exc:
        return _bad_settings(exc)
    if resolved is None:
        return LaneCheckResult()
    issue, branch = resolved

    changed = change_set.paths()
    if changed is None:
        return _unavailable("the change set could not be computed (git failure)", None)

    try:
        classes = targets.Classes(change_set.REPO_ROOT)
    except project_settings.SettingsError as exc:
        return _bad_settings(exc)
    classified = [(path, classes.classify(path)) for path in changed]
    unknown = [path for path, cls in classified if cls == "unknown"]
    fyi = None
    if unknown:
        fyi = (
            "lane check FYI: unclassified path(s) — fail-open by design; a "
            "recurring path deserves an entry in the setting `paths` (.sph/settings.json):\n"
            + "\n".join(f"  - {path}" for path in unknown)
        )

    labels = change_set.issue_labels(issue, branch)
    if labels is None:
        return _unavailable(f"could not fetch labels for issue #{issue}", fyi)

    ok, _missing, message = targets.validate_declaration(labels)
    if not ok:
        text = (
            f"lane check FAILED: issue #{issue} has no complete lane declaration "
            "(every task is born in exactly one lane).\n" + message.replace("<N>", str(issue))
        )
        return LaneCheckResult(declaration_missing=text, fyi=fyi)

    declared = targets.parse_axes(labels)["target"]
    opposite = "product" if declared == "factory" else "factory"
    crossing = [path for path, cls in classified if cls == opposite]
    warning = None
    if crossing:
        # Loud, on every run, with no waiver: a path that keeps warning wrongly earns an entry in `paths`.
        warning = (
            "=" * 66
            + "\nLANE WARNING: this task declares target:"
            + declared
            + f" but the diff\ntouches {opposite}-classified files:\n"
            + "\n".join(f"  - {path}" for path in crossing)
            + f"\nVerify these serve the declared {declared} purpose (purpose, not"
            "\npath, is the classifier). If the " + opposite + "-side portion is substantial,"
            "\nthe recommended remedy is to split the issue: file a separate "
            + opposite
            + "\ntask and move those changes there (see SPHarness/docs/lane-model.md)."
            "\nThis warning never fails the gate; a path that KEEPS warning"
            "\nwrongly earns an entry in the setting `paths`.\n" + "=" * 66
        )
    return LaneCheckResult(warning=warning, fyi=fyi)


def emit_result(result: LaneCheckResult) -> int:
    """Print ``fyi`` and ``warning`` to stderr (never stdout), then ``declaration_missing``, which returns 1."""
    for text in (result.fyi, result.warning):
        if text:
            print(text, file=sys.stderr)
    if result.declaration_missing:
        print(result.declaration_missing, file=sys.stderr)
        return 1
    return 0


def run(branch_override: str | None = None) -> int:
    """The check, printed; in CI a warning also goes to the job's step summary (``GITHUB_STEP_SUMMARY``)."""
    result = check(branch_override)
    rc = emit_result(result)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if result.warning and summary_path:
        try:
            with open(summary_path, "a", encoding="utf-8") as fh:
                fh.write("## Lane note\n\n```\n" + result.warning + "\n```\n")
        except OSError:
            pass
    return rc

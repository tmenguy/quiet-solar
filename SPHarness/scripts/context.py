#!/usr/bin/env python3
"""Discover task context for the current worktree.

Static agents call this once on startup to learn everything they need
about the current task: issue, title, branch, story file, PR number
and worktree path.

Usage::

    python SPHarness/scripts/context.py            # JSON to stdout

Source of truth:

- ``issue``: parsed from ``git branch --show-current`` (``<prefix>_<N>``)
- ``title``, ``labels``, ``kind``/``target``/``lane``, ``parent``,
  ``open_blockers``, ``links_state``: from one GraphQL call,
  :func:`issue_links.read_links` (the axis parsing lives in
  :mod:`targets`). When that answer is unusable, ``gh issue view`` still
  gives the title and the labels (see :func:`fetch_issue_fields`)
- ``story_file``: ``docs/stories/<prefix>-<N>.story.md`` (if it exists)
- ``parent``: the native parent issue's number, or ``null``
- ``parent_story``: ``docs/stories/<prefix>-<parent>.story.md`` (if it exists
  in this worktree, else ``""``)
- ``open_blockers``: the blockers still open, ascending; ``[]`` when
  none or when the branch carries no issue; ``null`` when unknown —
  never reported as "not blocked"
- ``links_state``: ``github`` (``parent`` and ``open_blockers`` are
  GitHub's links), ``unknown`` (the links could not be read), ``""`` (no
  issue)
- ``pr_number``: from ``gh pr list --head <branch>`` (if open)
- ``worktree``: current working directory

The two ``gh`` calls behind the issue fields and ``pr_number`` are the
only network work here and dominate startup latency, so they are fetched
**concurrently** — do not re-serialize them.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import issue_links  # type: ignore[import-not-found]
import targets  # type: ignore[import-not-found]
import task_names  # type: ignore[import-not-found]

from utils import (  # type: ignore[import-not-found]
    IssueReadError,
    find_pr_for_branch,
    find_story_file,
    get_current_branch,
    get_issue_from_branch,
    get_repo_root,
    output_json,
    read_issue,
)


def _empty_issue_fields() -> dict:
    """The issue-fields shape with no issue — also the ``_settle`` default.

    A fresh dict every call so no caller can mutate a shared default.
    With no issue, nothing is blocked (``open_blockers: []``) and nothing
    is unknown (``links_state: ""``).
    """
    return {"title": "", "labels": [], "body": "", "parent": None, "open_blockers": [], "links_state": ""}


def fetch_issue_fields(issue: int) -> dict:
    """Fetch the issue's fields and links in ONE GraphQL call.

    Returns ``title``, ``labels`` (names), ``body``, ``parent`` (number or
    ``None``), ``open_blockers`` (ascending list, or ``None`` when
    unknown) and ``links_state`` (see the module docstring).

    When the GraphQL answer is unusable (:class:`issue_links.LinkError`),
    the links are unknown — ``parent: None``, ``open_blockers: None``,
    ``links_state: "unknown"`` — and ``gh issue view <N> --json
    title,labels,body`` is run so that the title and the lane survive;
    when that call fails too, those fields are empty.

    An exception raised by a subprocess call propagates.

    Public: :mod:`render_agents` imports it to resolve a bound task's
    facts at render time.
    """
    try:
        # Concurrent with the PR lookup — see ``utils.run``'s ``stdin``.
        links = issue_links.read_links(issue, stdin=subprocess.DEVNULL)
    except issue_links.LinkError:
        unknown = {**_empty_issue_fields(), "open_blockers": None, "links_state": "unknown"}
        try:
            return {**unknown, **read_issue(issue, "title,labels,body", stdin=subprocess.DEVNULL)}
        except IssueReadError:
            return unknown
    return {
        "title": links["title"],
        "labels": links["labels"],
        "body": links["body"],
        "parent": links["parent"]["number"] if links["parent"] else None,
        "open_blockers": [ref["number"] for ref in links["blocked_by"] if ref["state"] != "closed"],
        "links_state": "github",
    }


def _settle(future: Future | None, default: Any) -> tuple[Any, BaseException | None]:
    """Retrieve a future's outcome as ``(value, exception)`` without raising.

    Draining *both* futures before anything propagates is the point:
    ``concurrent.futures`` does not log an unretrieved future exception, so
    a sibling failure would otherwise be discarded without a trace
    (review fix #01 S1). Prior art: the project's gate runs its cheap checks
    in parallel the same way, catching ``Exception``; this catches ``BaseException`` deliberately, because a
    worker's ``BaseException`` would otherwise skip the drain and reopen
    that exact hole on a narrow path (review fix #02 R1). The caller
    re-raises, so nothing is swallowed.

    The ``done()``/``exception()`` guard separates the two things a
    ``BaseException`` here can mean: the *worker's* outcome (settle it) or
    an interrupt landing in *our own* ``result()`` wait (propagate it). The
    latter must not be settled — doing so swallowed the interrupt,
    discarded the worker's real failure, and mislabelled the interrupt as a
    concurrent ``gh`` failure (review fix #03 A). ``exception(timeout=0)``
    does not block on a done future and returns ``None`` for a successful
    one.
    """
    if future is None:
        return default, None
    try:
        return future.result(), None
    except BaseException as exc:
        if not future.done() or future.exception(timeout=0) is not exc:
            raise
        return default, exc


def _note_sibling(exc: BaseException, sibling: BaseException | None) -> None:
    """Attach ``sibling`` to ``exc`` so a concurrent failure stays visible."""
    if sibling is not None:
        exc.add_note(f"concurrent gh call also failed: {sibling!r}")


def build_context() -> dict:
    """Assemble the context dictionary for the current task.

    The ``title`` and ``pr_number`` lookups are issued concurrently; both
    outcomes are always retrieved before either can propagate, and a hard
    failure surfaces deterministically (title first) carrying any sibling
    failure as a note.
    """
    branch = get_current_branch()
    issue = get_issue_from_branch(branch)
    # ``0`` is reported faithfully but is not a usable issue number, so
    # guard explicitly instead of relying on truthiness — which conflates
    # ``<prefix>_0`` with "no issue".
    has_issue = issue is not None and issue > 0

    # The two ``gh`` calls are independent (one needs only ``issue``, the
    # other only ``branch``) and dominate startup, so they overlap.
    # ``subprocess.run`` blocks in ``os.waitpid`` with the GIL released, so
    # the two children genuinely run at once. ``shutdown(wait=True)`` on
    # ``with``-exit is deliberate: it joins the other future rather than
    # abandoning a live subprocess — do not "fix" it with
    # ``cancel_futures=True``.
    #
    # Thread-pool exhaustion (low ``ulimit -u`` / pids cgroup) is an
    # accepted risk: ``submit`` queues the work item *before* the thread
    # start that raises, so an "inline fallback" cannot un-queue it and
    # double-executes the call (review fix #02 M1). Do not add one.
    with ThreadPoolExecutor(max_workers=2) as pool:
        title_future = pool.submit(fetch_issue_fields, issue) if has_issue else None
        pr_future: Future | None = None
        try:
            # Inside the ``try`` so the drain below covers it: if this
            # ``submit`` raises (thread exhaustion), ``title_future`` is
            # already in flight and would otherwise never be settled
            # (review fix #03 C). The window *before* the ``try`` — the
            # title submit itself — is not covered.
            pr_future = pool.submit(find_pr_for_branch, branch, stdin=subprocess.DEVNULL) if branch else None
            # Local git work runs while both gh calls are in flight.
            story_path: Path | None = find_story_file(issue) if has_issue else None
        except BaseException as local_exc:
            # The local work failed with both children still running: drain
            # them so neither exception is discarded, then let the local
            # error propagate as the primary one (review fix #01 S1).
            for _value, exc in (
                _settle(title_future, _empty_issue_fields()),
                _settle(pr_future, None),
            ):
                _note_sibling(local_exc, exc)
            raise
        fields, title_exc = _settle(title_future, _empty_issue_fields())
        pr_info, pr_exc = _settle(pr_future, None)

    # Raised outside the ``with`` so the pool has already joined both
    # children. A hard ``gh`` failure still propagates unchanged in type
    # and exit code (behavioural delta 1).
    if title_exc is not None:
        _note_sibling(title_exc, pr_exc)
        raise title_exc
    if pr_exc is not None:
        raise pr_exc

    # QS-332: the lane axes are APPENDED after the existing keys, in this
    # order — labels, kind, target, lane, then parent, parent_story,
    # open_blockers and links_state (QS-467). That order is the emission
    # contract `SPHarness/tests/test_context.py`'s byte-identity pin is written
    # against; do not reorder.
    axes = targets.parse_axes(fields["labels"])
    repo_root = get_repo_root()
    # QS-467: the native links, appended after `lane` in this order.
    parent = fields["parent"]
    parent_story = find_story_file(parent) if parent is not None else None
    return {
        "branch": branch,
        "issue": issue,
        "title": fields["title"],
        "story_file": str(story_path) if story_path else "",
        "story_exists": bool(story_path),
        "pr_number": pr_info["pr_number"] if pr_info else None,
        "pr_url": pr_info["url"] if pr_info else "",
        "worktree": str(repo_root),
        "labels": fields["labels"],
        "kind": axes["kind"],
        "target": axes["target"],
        "lane": axes["lane"],
        "parent": parent,
        "parent_story": str(parent_story) if parent_story else "",
        "open_blockers": fields["open_blockers"],
        "links_state": fields["links_state"],
    }


def main() -> None:
    argparse.ArgumentParser(description="Discover the current task's context.").parse_args()
    task_names.require_names()
    output_json(build_context())
    sys.exit(0)


if __name__ == "__main__":
    main()

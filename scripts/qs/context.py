#!/usr/bin/env python3
"""Discover task context for the current worktree.

Static agents call this once on startup to learn everything they need
about the current task: issue, title, branch, story file, PR number,
worktree path, and harness.

Usage::

    python scripts/qs/context.py            # JSON to stdout
    python scripts/qs/context.py --issue 42 # force a specific issue

Source of truth:

- ``issue``: parsed from ``git branch --show-current`` (``QS_<N>``)
- ``title``, ``labels``, ``kind``/``target``/``scale``/``lane``,
  ``parent_epic``, ``parent``, ``open_blockers``, ``links_state``: from
  one GraphQL call, :func:`issue_links.read_links` (QS-467; QS-332 — the
  axis parsing lives in :mod:`targets`). When that answer is unusable,
  the former ``gh issue view <N> --json title,labels,body`` call is run
  and the links are taken from the issue's text copy (see
  :func:`fetch_issue_fields`)
- ``story_file``: ``docs/stories/QS-<N>.story.md`` (if it exists)
- ``parent_epic_doc``: ``docs/epics/QS-<parent_epic>.md`` (if a parent
  epic is declared and its document exists in this worktree — QS-340;
  it may be older than ``main``)
- ``parent``: the native parent issue's number, or ``null``
- ``parent_story``: ``docs/stories/QS-<parent>.story.md`` (if it exists
  in this worktree, else ``""``)
- ``open_blockers``: the blockers still open, ascending; ``[]`` when
  none or when the branch carries no issue; ``null`` when unknown —
  never reported as "not blocked"
- ``links_state``: where those three come from — ``github`` (GitHub's
  links, and the issue's text copy says the same), ``github-text-stale``
  (GitHub's links; the text copy is missing, different or broken: the
  story planners repair it with ``issue_links.py sync``), ``text`` (the
  text copy, GitHub's links being unreadable — wholly, or for a link
  GitHub answered null with an error; no copy = no known link),
  ``unknown`` (nothing to trust), ``""`` (no issue). ``context.py``
  never writes.
- ``pr_number``: from ``gh pr list --head <branch>`` (if open)
- ``worktree``: current working directory
- ``harness``: from :mod:`scripts.qs.harness`

The two ``gh`` calls behind the issue fields and ``pr_number`` are the
only network work here and dominate startup latency, so they are fetched
**concurrently** — do not re-serialize them.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import issue_links  # type: ignore[import-not-found]
import targets  # type: ignore[import-not-found]
from harness import detect as detect_harness  # type: ignore[import-not-found]

from utils import (  # type: ignore[import-not-found]
    find_pr_for_branch,
    find_story_file,
    get_current_branch,
    get_issue_from_branch,
    get_repo_root,
    output_json,
    run_gh,
)


def _empty_issue_fields() -> dict:
    """The issue-fields shape with no issue — also the ``_settle`` default
    at both settle call sites (QS-332 review I1). A fresh dict every call
    so no caller can mutate a shared default.

    QS-467: with no issue, nothing is blocked (``open_blockers: []``) and
    nothing is unknown (``links_state: ""``); the failure paths of
    :func:`fetch_issue_fields` set ``None`` / ``"unknown"`` themselves.
    """
    return {"title": "", "labels": [], "body": "", "parent": None, "open_blockers": [], "links_state": ""}


def fetch_issue_fields(issue: int) -> dict:
    """Fetch the issue's fields and links in ONE GraphQL call (QS-467).

    Returns ``title``, ``labels`` (names), ``body``, ``parent`` (number or
    ``None``), ``open_blockers`` (ascending list, or ``None`` when
    unknown) and ``links_state`` (see the module docstring).

    On the normal path the issue's text copy of its links is compared
    with GitHub's links, with no extra call: same links, or no link and
    no block → ``"github"``; anything else, a broken block included →
    ``"github-text-stale"``.

    What degrades: when the GraphQL answer is unusable
    (:class:`issue_links.LinkError` — and only then), the former call
    ``gh issue view <N> --json title,labels,body`` is run and the text
    copy is followed (D18): see :func:`_fields_from_text`. When that call
    fails too (non-zero exit, unusable JSON), the fields degrade to empty
    ones with ``parent: None``, ``open_blockers: None`` and
    ``links_state: "unknown"``.

    What propagates: an exception raised by a subprocess call — the
    GraphQL read, the fallback, or a blocker's state call — exactly as
    before QS-467.

    Public (QS-357): :mod:`render_agents` imports it to resolve a bound
    task's facts at render time. Ruff's ``PLC2701`` forbids importing an
    underscore-prefixed name across modules, so the rename to a public
    name is the mechanism, not cosmetics.
    """
    try:
        # Concurrent with the PR lookup — see ``utils.run``'s ``stdin``.
        links = issue_links.read_links(issue, stdin=subprocess.DEVNULL)
    except issue_links.LinkError:
        return _fields_from_text(issue)
    parent = links["parent"]["number"] if links["parent"] else None
    native_blockers = sorted({ref["number"] for ref in links["blocked_by"]})
    status = issue_links.links_block_status(links["body"])
    if status == "none":
        in_line = parent is None and not native_blockers
    else:
        copy = issue_links.parse_links_block(links["body"])
        in_line = copy == {"parent": parent, "blocked_by": native_blockers}
    # A link GitHub answered null with an error on it was taken from the
    # text copy, state "unknown" (review round 4 F-039 / F-041): a doubt
    # keeps the blocker, and the links are reported as followed from text.
    refs = [*links["blocked_by"], *([links["parent"]] if links["parent"] else [])]
    from_text = any(ref["state"] == "unknown" for ref in refs)
    return {
        "title": links["title"],
        "labels": links["labels"],
        "body": links["body"],
        "parent": parent,
        "open_blockers": sorted({ref["number"] for ref in links["blocked_by"] if ref["state"] != "closed"}),
        "links_state": "text" if from_text else ("github" if in_line else "github-text-stale"),
    }


def _blocker_is_closed(number: int) -> bool:
    """``True`` only when the blocker's state reads ``CLOSED`` — a doubt keeps it."""
    result = run_gh(["issue", "view", str(number), "--json", "state"], check=False, stdin=subprocess.DEVNULL)
    if result.returncode != 0:
        return False
    try:
        return json.loads(result.stdout).get("state") == "CLOSED"
    except (json.JSONDecodeError, AttributeError):
        return False


def _fields_from_text(issue: int) -> dict:
    """The fallback (QS-467 D10, D18): the former call, then the text copy.

    A block → ``parent`` and the blockers come from it, each blocker's
    state from ``gh issue view <M> --json state``; a blocker whose state
    is not ``CLOSED`` — open, or unreadable — is listed. No block → no
    known link. A broken block → ``open_blockers: None``, ``"unknown"``.
    """
    fields = _former_issue_fields(issue)
    if fields is None:
        return {**_empty_issue_fields(), "open_blockers": None, "links_state": "unknown"}
    status = issue_links.links_block_status(fields["body"])
    if status == "broken":
        return {**fields, "parent": None, "open_blockers": None, "links_state": "unknown"}
    if status == "none":
        return {**fields, "parent": None, "open_blockers": [], "links_state": "text"}
    copy = issue_links.parse_links_block(fields["body"])
    open_blockers = sorted({n for n in copy["blocked_by"] if not _blocker_is_closed(n)})
    return {**fields, "parent": copy["parent"], "open_blockers": open_blockers, "links_state": "text"}


def _former_issue_fields(issue: int) -> dict | None:
    """``gh issue view <N> --json title,labels,body`` — ``None`` when unusable."""
    result = run_gh(
        ["issue", "view", str(issue), "--json", "title,labels,body"],
        check=False,
        # Concurrent with the PR lookup — see ``utils.run``'s ``stdin``.
        stdin=subprocess.DEVNULL,
    )
    if result.returncode != 0:
        return None
    try:
        data = json.loads(result.stdout)
        # `or ""` / `or []` (QS-332 review-fix #01): the API can return a
        # present-but-null field (`"body": null`), and a bare `.get`
        # default doesn't catch that — `parse_parent_epic(None)` raises.
        # Mirrors `create_pr.py`'s guard.
        return {
            "title": data.get("title") or "",
            "labels": [lb["name"] for lb in data.get("labels") or []],
            "body": data.get("body") or "",
        }
    except (json.JSONDecodeError, TypeError, KeyError, AttributeError):
        # `AttributeError` (QS-332 review-fix #04): a non-dict top-level
        # value (`null`, `[]`, `42`) makes `.get` raise. Kept uniform with
        # the sibling consumers even though this one degrades silently.
        return None


def _settle(future: Future | None, default: Any) -> tuple[Any, BaseException | None]:
    """Retrieve a future's outcome as ``(value, exception)`` without raising.

    Draining *both* futures before anything propagates is the point:
    ``concurrent.futures`` does not log an unretrieved future exception, so
    a sibling failure would otherwise be discarded without a trace
    (review fix #01 S1). Prior art:
    ``quality_gate.py::_run_cheap_gates_parallel`` — which catches
    ``Exception``; this catches ``BaseException`` deliberately, because a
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


def build_context(issue_override: int | None = None) -> dict:
    """Assemble the context dictionary for the current task.

    The ``title`` and ``pr_number`` lookups are issued concurrently; both
    outcomes are always retrieved before either can propagate, and a hard
    failure surfaces deterministically (title first) carrying any sibling
    failure as a note.
    """
    branch = get_current_branch()
    issue = issue_override if issue_override is not None else get_issue_from_branch(branch)
    # ``0`` is reported faithfully but is not a usable issue number, so
    # guard explicitly instead of relying on truthiness — which conflates
    # ``QS_0`` with "no issue" and silently discarded ``--issue 0``
    # (review fix #01 N1; ``main()`` rejects non-positive overrides).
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
            pr_future = (
                pool.submit(find_pr_for_branch, branch, stdin=subprocess.DEVNULL)
                if branch
                else None
            )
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
    # order — labels, kind, target, scale, lane, parent_epic, then
    # parent_epic_doc (QS-340), then parent, parent_story, open_blockers
    # and links_state (QS-467). That order is the emission contract
    # `tests/qs/test_context.py`'s byte-identity pin is written against; do
    # not reorder.
    axes = targets.parse_axes(fields["labels"])
    parent_epic = targets.parse_parent_epic(fields["body"])
    repo_root = get_repo_root()
    parent_doc = repo_root / "docs" / "epics" / f"QS-{parent_epic}.md" if parent_epic else None
    # QS-467: the native links, appended after `parent_epic_doc` in this order.
    parent = fields["parent"]
    parent_story = find_story_file(parent) if parent is not None else None
    return {
        "harness": detect_harness(),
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
        "scale": axes["scale"],
        "lane": axes["lane"],
        "parent_epic": parent_epic,
        # Same shape as ``story_file``: absolute path when it exists, else "".
        "parent_epic_doc": str(parent_doc) if parent_doc and parent_doc.is_file() else "",
        "parent": parent,
        "parent_story": str(parent_story) if parent_story else "",
        "open_blockers": fields["open_blockers"],
        "links_state": fields["links_state"],
    }


def _issue_number(raw: str) -> int:
    """argparse ``type`` for ``--issue``: reject non-positive numbers.

    ``--issue 0`` used to be silently discarded in favour of the
    branch-derived issue, and ``--issue -1`` was truthy enough to issue a
    doomed ``gh issue view -1`` and then degrade to an empty title with
    exit 0. Failing at the boundary beats a useless context
    (review fix #01 N1).
    """
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError(f"issue number must be positive, got {value}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover the current task's context.")
    parser.add_argument(
        "--issue", type=_issue_number, default=None, help="Force a specific issue number."
    )
    args = parser.parse_args()

    ctx = build_context(issue_override=args.issue)
    output_json(ctx)
    sys.exit(0)


if __name__ == "__main__":
    main()

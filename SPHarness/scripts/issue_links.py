#!/usr/bin/env python3
"""Read and write an issue's native GitHub links.

Two relations, both GitHub's own:

- **sub-issue** — the filiation: which task an issue was born from;
- **blocked by** — the order: what an issue must wait for.

This module is the only place that reads or writes them, for the CLI and
for :mod:`context` alike.

Usage::

    python SPHarness/scripts/issue_links.py add --issue N [--parent P] [--blocked-by M[,M…]]
    python SPHarness/scripts/issue_links.py remove --issue N --blocked-by M[,M…]
    python SPHarness/scripts/issue_links.py strip-text-copy --issue N [--apply]

``add`` posts the missing links; ``remove`` deletes "blocked by" links —
the cleanup of a split the user regrets. Both print ``{"issue",
"links"}``. :func:`read_open_issues` reads every open issue with its
links in one paginated query, for ``what_next.py``.

``strip-text-copy`` cleans an issue filed when the pipeline also copied
the links into the issue's body, between two ``qs-links`` marker lines:
it prints the blocks it would remove, and removes them with ``--apply``.

Exit codes: 0 = done; 1 = a link failed; 2 = bad arguments, or GitHub
could not be read or written (an ``{"error", "detail"}`` object).

Never decide "blocked" from the issue's ``issue_dependencies_summary`` or
from the ``is:blocked`` search: both lag after a write. An issue is
blocked when at least one of its blockers is open.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Sequence
from typing import Any

from utils import output_json, run_gh  # type: ignore[import-not-found]

QUERY = (
    "query($owner:String!,$name:String!,$number:Int!){repository(owner:$owner,name:$name)"
    "{issue(number:$number){number title body repository{nameWithOwner} labels(first:100){nodes{name}} "
    "parent{number state repository{nameWithOwner}} "
    "blockedBy(first:100){nodes{number title state stateReason closedAt repository{nameWithOwner}}}}}}"
)
# Every open issue, newest first, 100 per page.
OPEN_QUERY = (
    "query($owner:String!,$name:String!,$cursor:String){repository(owner:$owner,name:$name)"
    "{issues(states:OPEN,first:100,after:$cursor,orderBy:{field:CREATED_AT,direction:DESC})"
    "{pageInfo{hasNextPage endCursor} nodes{number title createdAt repository{nameWithOwner} "
    "labels(first:100){nodes{name}} parent{number title repository{nameWithOwner}} "
    "blockedBy(first:100){nodes{number title state stateReason closedAt repository{nameWithOwner}}}}}}}"
)
ISSUES = "repos/{owner}/{repo}/issues/"

# A CommonMark fence: up to 3 spaces, then 3+ backticks or tildes, then an
# info string (which, for a backtick fence, holds no backtick).
_FENCE_RE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
# A list item's first line: its marker, then the item's content.
_LIST_RE = re.compile(r"^( *)([-*+]|\d{1,9}[.)])( +)(.*)$")
# Where GitHub may null a linked issue of the bulk read, with an ``errors``
# entry pointing at it: under one open issue, its parent or one node of its
# blocker list.
_OPEN_NODES_PATH = ["repository", "issues", "nodes"]
_RUN_ERRORS = (OSError, subprocess.SubprocessError)


class LinkError(Exception):
    """``gh`` answered, and the answer is unusable.

    Raised only for a non-zero exit, unparseable JSON, a GraphQL
    ``errors`` field, a null issue, a missing key or a value of the wrong
    shape. An exception raised by the subprocess call itself (``OSError``
    when ``gh`` is missing) propagates unchanged.
    """


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"expected an integer, got {value!r}")
    return value


def _str(value: Any) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise TypeError(f"expected a string, got {value!r}")
    return value


def _ref(node: Any) -> dict[str, Any]:
    """An issue reference reduced to its number and lower-case state."""
    state = node["state"]
    if not isinstance(state, str):
        raise TypeError(f"expected a state, got {state!r}")
    return {"number": _int(node["number"]), "state": state.lower()}


def _blocker_ref(node: Any) -> dict[str, Any]:
    """A blocker reference: number, title, lower-case state, close reason and time.

    ``state_reason`` is GitHub's ``stateReason`` in lower case for a closed
    blocker (``completed``, ``not_planned``, ``duplicate``), ``""`` when
    GitHub sends ``null`` for a closed one (an old issue — it counts as
    done), and ``""`` for an open one whatever GitHub sends. ``closed_at``
    is GitHub's ``closedAt`` (``None`` when null). Every key is read
    strictly.
    """
    ref = _ref(node)
    reason = node["stateReason"]
    if reason is not None and not isinstance(reason, str):
        raise TypeError(f"expected a state reason, got {reason!r}")
    closed_at = node["closedAt"]
    return {
        "number": ref["number"],
        "title": _str(node["title"]),
        "state": ref["state"],
        "state_reason": (reason or "").lower() if ref["state"] == "closed" else "",
        "closed_at": None if closed_at is None else _str(closed_at),
    }


def _repo(node: Any) -> str:
    return _str(node["repository"]["nameWithOwner"]).lower()


def _error_path(error: Any) -> list[Any]:
    path = error.get("path") if isinstance(error, dict) else None
    return path if isinstance(path, list) else []


def _on_an_open_issue_parent(error: Any) -> bool:
    path = _error_path(error)
    return path[:3] == _OPEN_NODES_PATH and len(path) >= 5 and path[4] == "parent"


def _on_an_open_issue_blocker(error: Any) -> bool:
    path = _error_path(error)
    return path[:3] == _OPEN_NODES_PATH and len(path) >= 7 and path[4:6] == ["blockedBy", "nodes"]


def _nodes(connection: Any) -> list[Any]:
    if connection is None:
        return []
    nodes = connection["nodes"]
    if nodes is None:
        return []
    if not isinstance(nodes, list):
        raise TypeError(f"expected a list, got {nodes!r}")
    return nodes


def _graphql(args: list[str], *, stdin: int | None = None) -> Any:
    """Run ``gh api graphql`` and parse its answer; :class:`LinkError` when unusable."""
    result = run_gh(["api", "graphql", *args], check=False, stdin=stdin)
    if result.returncode != 0:
        raise LinkError(result.stderr.strip() or f"gh api graphql exited {result.returncode}")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise LinkError(f"unparseable answer: {exc}") from exc


def read_links(issue: int, *, stdin: int | None = None) -> dict[str, Any]:
    """Read an issue's title, labels, body and links in ONE GraphQL call.

    Returns ``{"issue", "title", "labels", "parent", "blocked_by",
    "body"}``: ``parent`` is ``{"number", "state"}`` or ``None``;
    ``blocked_by`` lists every blocker, open or closed, ascending, each
    ``{"number", "title", "state", "state_reason", "closed_at"}`` (see
    :func:`_blocker_ref`) with a lower-case state; ``labels`` is a list
    of names. A null title or body becomes ``""``, a null list ``[]``.

    Only links inside the issue's own repository are this pipeline's
    links: a parent or blocker in another repository is left out — its
    number would otherwise be read as a local issue.

    Raises :class:`LinkError` when the answer is unusable. Any ``errors``
    entry makes it so, and so does a blocker GitHub answers as null (an
    issue the token cannot see, or a failure on that node): a link that
    cannot be read is never read as "no link". Lets an exception of the
    subprocess call propagate.
    """
    data = _graphql(
        ["-f", f"query={QUERY}", "-F", "owner={owner}", "-F", "name={repo}", "-F", f"number={issue}"],
        stdin=stdin,
    )
    try:
        if data.get("errors"):
            raise LinkError(f"GraphQL errors: {json.dumps(data['errors'])}")
        node = data["data"]["repository"]["issue"]
        if node is None:
            raise LinkError(f"issue #{issue} not found")
        own = _repo(node)
        parent = node["parent"]
        nodes = _nodes(node["blockedBy"])
        if None in nodes:
            raise LinkError(f"issue #{issue} has a blocker GitHub does not show")
        blockers = [_blocker_ref(n) for n in nodes if _repo(n) == own]
        blockers.sort(key=lambda ref: ref["number"])
        return {
            "issue": _int(node["number"]),
            "title": _str(node["title"]),
            "labels": [_str(label["name"]) for label in _nodes(node["labels"])],
            "parent": _ref(parent) if parent is not None and _repo(parent) == own else None,
            "blocked_by": blockers,
            "body": _str(node["body"]),
        }
    except (KeyError, TypeError, AttributeError) as exc:
        raise LinkError(f"unexpected answer shape: {exc!r}") from exc


def _open_issue(node: Any) -> dict[str, Any]:
    """One open issue of the bulk read (see :func:`read_open_issues`)."""
    own = _repo(node)
    parent = node["parent"]
    parent_ref = None
    if parent is not None and _repo(parent) == own:
        parent_ref = {"number": _int(parent["number"]), "title": _str(parent["title"])}
    nodes = _nodes(node["blockedBy"])
    blockers = [_blocker_ref(n) for n in nodes if n is not None and _repo(n) == own]
    blockers.sort(key=lambda ref: ref["number"])
    return {
        "number": _int(node["number"]),
        "title": _str(node["title"]),
        "created_at": _str(node["createdAt"]),
        "labels": [_str(label["name"]) for label in _nodes(node["labels"])],
        "parent": parent_ref,
        "blocked_by": blockers,
        "hidden_blockers": sum(1 for n in nodes if n is None),
    }


def read_open_issues() -> list[dict[str, Any]]:
    """Every open issue of the repository with its links.

    One paginated GraphQL query (:data:`OPEN_QUERY`), 100 per page, newest
    first: page 1 without a cursor, then ``-f cursor=<endCursor>`` until
    ``hasNextPage`` is false. Each item is ``{"number", "title",
    "created_at", "labels", "parent", "blocked_by", "hidden_blockers"}``:
    ``parent`` is ``{"number", "title"}`` or ``None``; ``blocked_by`` lists
    blocker refs ascending, each ``{"number", "title", "state",
    "state_reason", "closed_at"}`` (see :func:`_blocker_ref`).

    Same-repository rule as :func:`read_links`. A linked issue the token
    cannot see (a null node, with an ``errors`` entry on it) is not fatal
    here — one issue must not hide the whole list: a hidden parent gives
    ``parent: None``; a hidden blocker is counted in ``hidden_blockers``
    and left out of ``blocked_by``. Any other ``errors`` entry is fatal.

    Raises :class:`LinkError` when an answer is unusable; lets an exception
    of the subprocess call propagate.
    """
    issues: list[dict[str, Any]] = []
    cursor: str | None = None
    while True:
        args = ["-f", f"query={OPEN_QUERY}", "-F", "owner={owner}", "-F", "name={repo}"]
        if cursor is not None:
            # `-f`: a cursor is an opaque string, never a number.
            args += ["-f", f"cursor={cursor}"]
        data = _graphql(args)
        try:
            errors = data.get("errors") or []
            if not isinstance(errors, list):
                raise LinkError(f"GraphQL errors: {json.dumps(errors)}")
            fatal = [e for e in errors if not (_on_an_open_issue_parent(e) or _on_an_open_issue_blocker(e))]
            if fatal:
                raise LinkError(f"GraphQL errors: {json.dumps(fatal)}")
            connection = data["data"]["repository"]["issues"]
            issues += [_open_issue(node) for node in _nodes(connection)]
            page = connection["pageInfo"]
            if not page["hasNextPage"]:
                return issues
            cursor = _str(page["endCursor"])
            if not cursor:
                raise LinkError("a next page without a cursor")
        except (KeyError, TypeError, AttributeError) as exc:
            raise LinkError(f"unexpected answer shape: {exc!r}") from exc


def filed_already(
    open_issues: list[dict[str, Any]], title: str, opening: str, parent: int
) -> tuple[list[int], list[tuple[int, Exception]]]:
    """The open issues an earlier run filed as ``title`` under ``parent``, lowest first.

    The adoption rule of every script that files a linked issue: the exact
    title, no other parent than ``parent``, and a body whose first line is
    ``opening``. The caller adopts the lowest number and reports the others
    as duplicates. A body that cannot be read is returned in the second
    list with its error, so the caller decides whether that stops it.
    """
    found: list[int] = []
    failed: list[tuple[int, Exception]] = []
    for other in open_issues:
        if other["number"] == parent or other["title"] != title:
            continue
        if other["parent"] is not None and other["parent"]["number"] != parent:
            continue
        try:
            body = read_links(other["number"])["body"]
        except (LinkError, *_RUN_ERRORS) as exc:
            failed.append((other["number"], exc))
            continue
        if body.split("\n", 1)[0].strip() == opening:
            found.append(other["number"])
    return sorted(found), failed


# ---------------------------------------------------------------------------
# Writing the links
# ---------------------------------------------------------------------------


def _rest_id(number: int) -> tuple[int | None, str]:
    """The REST ``id`` of an issue (not its number), or ``(None, gh's error line)``."""
    result = run_gh(["api", f"{ISSUES}{number}", "--jq", ".id"], check=False)
    if result.returncode != 0:
        return None, result.stderr.strip()
    try:
        return int(result.stdout.strip()), ""
    except ValueError:
        return None, f"unexpected id answer: {result.stdout.strip()!r}"


def _link(kind: str, target: int, status: str, detail: str = "") -> dict[str, Any]:
    return {"type": kind, "target": target, "status": status, "detail": detail}


def _has_link(links: dict[str, Any], kind: str, target: int) -> bool:
    if kind == "parent":
        return links["parent"] is not None and links["parent"]["number"] == target
    return any(ref["number"] == target for ref in links["blocked_by"])


def _post(issue: int, kind: str, target: int) -> dict[str, Any]:
    """Post one missing link; on a refusal, read once more to classify it."""
    rest_id, error = _rest_id(issue if kind == "parent" else target)
    if rest_id is None:
        return _link(kind, target, "failed", error)
    if kind == "parent":
        cmd = ["api", "-X", "POST", f"{ISSUES}{target}/sub_issues", "-F", f"sub_issue_id={rest_id}"]
    else:
        cmd = ["api", "-X", "POST", f"{ISSUES}{issue}/dependencies/blocked_by", "-F", f"issue_id={rest_id}"]
    result = run_gh(cmd, check=False)
    if result.returncode == 0:
        return _link(kind, target, "added")
    error = result.stderr.strip()
    # A 422 does not say whether the link exists (a duplicate, or a stale
    # first read) or was refused: the links themselves say.
    try:
        if _has_link(read_links(issue), kind, target):
            return _link(kind, target, "already")
    except (LinkError, *_RUN_ERRORS):
        pass
    return _link(kind, target, "failed", error)


def _try_post(issue: int, kind: str, target: int) -> dict[str, Any]:
    """:func:`_post`, with ``gh`` vanishing mid-run failing this link only."""
    try:
        return _post(issue, kind, target)
    except _RUN_ERRORS as exc:
        return _link(kind, target, "failed", str(exc) or repr(exc))


def add_links(issue: int, parent: int | None = None, blocked_by: Sequence[int] = ()) -> list[dict[str, Any]]:
    """Add the missing links of ``issue``; return one status per requested link.

    Each entry is ``{"type": "parent"|"blocked_by", "target", "status":
    "added"|"already"|"failed", "detail"}``. A link that exists is
    ``already`` and is not posted; an issue that has another parent is
    never re-parented; a repeated blocker is linked once; one failed link
    — ``gh`` vanishing in the middle of the run included — never stops
    the others. Raises :class:`LinkError` when the current links cannot
    be read (and lets the subprocess error of that first read propagate).
    """
    current = read_links(issue)
    links: list[dict[str, Any]] = []
    if parent is not None:
        existing = current["parent"]
        if existing is not None and existing["number"] == parent:
            links.append(_link("parent", parent, "already"))
        elif existing is not None:
            links.append(_link("parent", parent, "failed", f"already a sub-issue of #{existing['number']}"))
        else:
            links.append(_try_post(issue, "parent", parent))
    for blocker in dict.fromkeys(blocked_by):
        if _has_link(current, "blocked_by", blocker):
            links.append(_link("blocked_by", blocker, "already"))
        else:
            links.append(_try_post(issue, "blocked_by", blocker))
    return links


# ---------------------------------------------------------------------------
# Issue bodies
# ---------------------------------------------------------------------------


def fenced_lines(lines: list[str]) -> list[bool]:
    """One flag per line: true inside a code fence, its delimiter lines included.

    Each line may carry its line ending or not. Fences follow CommonMark:
    a closing fence uses the opening one's character, is at least as long
    and carries no info string; a backtick fence's info string holds no
    backtick (```` ```x``` ```` is inline code, not a fence); a fence may
    open on a list item's first line (``- ```` ``, ``1. ```` ``) or inside
    the item, and then ends with the item — at the first non-blank line
    indented less than the item's content; a top-level fence left open
    runs to the end.
    """
    flags: list[bool] = []
    fence = ""
    fence_col = 0
    items: list[int] = []
    for line in lines:
        text = line.rstrip("\r\n")
        indent = len(text) - len(text.lstrip(" "))
        blank = not text.strip()
        if fence and not (fence_col and not blank and indent < fence_col):
            match = _FENCE_RE.match(text[fence_col:])
            run, info = (match.group(2), match.group(3)) if match else ("", "x")
            if run[:1] == fence[0] and len(run) >= len(fence) and not info.strip():
                fence = ""
            flags.append(True)
            continue
        fence = ""  # a list item's fence ends with the item
        if not blank:
            while items and indent < items[-1]:
                items.pop()
        item = _LIST_RE.match(text)
        if item:
            items.append(len(item.group(1)) + len(item.group(2)) + len(item.group(3)))
            content = item.group(4)
        else:
            content = text[items[-1] :] if items else text
        match = _FENCE_RE.match(content)
        if match and not (match.group(2)[0] == "`" and "`" in match.group(3)):
            fence, fence_col = match.group(2), (items[-1] if items else 0)
            flags.append(True)
            continue
        flags.append(False)
    return flags


def _rest_body(issue: int) -> str | None:
    """The issue's body as GitHub holds it now, or ``None`` when unreadable."""
    result = run_gh(["api", f"{ISSUES}{issue}"], check=False)
    if result.returncode != 0:
        return None
    try:
        return _str(json.loads(result.stdout).get("body"))
    except json.JSONDecodeError, AttributeError, TypeError:
        return None


def _normalized(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").split("\n")).strip()


def _body_unchanged(issue: int, body: str) -> str | None:
    """``None`` when the issue's body is still ``body``; else why it cannot be written.

    Read once more right before writing a body whole: an edit made in the
    meantime (the web UI) wins. The reason is ``"could not be read
    again"`` or ``"was edited meanwhile"``.
    """
    current = _rest_body(issue)
    if current is None:
        return "could not be read again"
    if _normalized(current) != _normalized(body):
        return "was edited meanwhile"
    return None


def retitle_and_mark(issue: int, title: str, marker: str, *, known_title: str, known_body: str) -> dict[str, Any]:
    """Set the title of ``issue`` and put ``marker`` as its body's first line.

    ``known_title`` and ``known_body`` are the values the caller read.
    Returns ``{"retitled", "marked", "status", "detail"}``: ``status`` is
    ``"unchanged"`` (the title is ``title`` and the body's first line is
    the marker — no call is made), ``"updated"`` or ``"failed"``;
    ``retitled`` and ``marked`` say what this call wrote. The one PATCH
    always sends both ``title=`` and ``body=``. The marked body is the
    marker, a blank line, then the body as read, in the body's own line
    ending; an empty body becomes the marker alone. A body edited since it
    was read is never overwritten (``failed``). Never raises the errors it
    expects: ``gh`` vanishing in the middle is ``failed`` too.
    """
    retitle = known_title != title
    mark = known_body.split("\n", 1)[0].rstrip("\r") != marker
    if not retitle and not mark:
        return {"retitled": False, "marked": False, "status": "unchanged", "detail": ""}
    body = known_body
    if mark:
        eol = "\r\n" if "\r\n" in known_body else "\n"
        body = marker + eol + eol + known_body if known_body else marker
    try:
        reason = _body_unchanged(issue, known_body)
        if reason is not None:
            return {"retitled": False, "marked": False, "status": "failed", "detail": f"its body {reason}"}
        result = run_gh(
            ["api", "-X", "PATCH", f"{ISSUES}{issue}", "-f", f"title={title}", "-f", f"body={body}"], check=False
        )
    except _RUN_ERRORS as exc:
        return {"retitled": False, "marked": False, "status": "failed", "detail": str(exc) or repr(exc)}
    if result.returncode != 0:
        detail = result.stderr.strip() or f"gh api exited {result.returncode}"
        return {"retitled": False, "marked": False, "status": "failed", "detail": detail}
    return {"retitled": retitle, "marked": mark, "status": "updated", "detail": ""}


# ---------------------------------------------------------------------------
# Removing a link
# ---------------------------------------------------------------------------


def _delete(issue: int, blocker: int) -> dict[str, Any]:
    rest_id, error = _rest_id(blocker)
    if rest_id is None:
        return _link("blocked_by", blocker, "failed", error)
    result = run_gh(["api", "-X", "DELETE", f"{ISSUES}{issue}/dependencies/blocked_by/{rest_id}"], check=False)
    if result.returncode != 0:
        return _link("blocked_by", blocker, "failed", result.stderr.strip() or f"gh api exited {result.returncode}")
    return _link("blocked_by", blocker, "removed")


def remove_links(issue: int, blocked_by: Sequence[int]) -> list[dict[str, Any]]:
    """Delete the "blocked by" links of ``issue`` toward ``blocked_by``.

    Returns one entry per requested blocker, shaped as in
    :func:`add_links`, with the status ``"removed"``, ``"absent"`` (no
    such link — nothing is written) or ``"failed"``. One failed link —
    ``gh`` vanishing in the middle included — never stops the others.
    Raises :class:`LinkError` when the current links cannot be read (and
    lets the subprocess error of that first read propagate).
    """
    current = read_links(issue)
    links: list[dict[str, Any]] = []
    for blocker in dict.fromkeys(blocked_by):
        if not _has_link(current, "blocked_by", blocker):
            links.append(_link("blocked_by", blocker, "absent"))
            continue
        try:
            links.append(_delete(issue, blocker))
        except _RUN_ERRORS as exc:
            links.append(_link("blocked_by", blocker, "failed", str(exc) or repr(exc)))
    return links


# ---------------------------------------------------------------------------
# The former text copy
# ---------------------------------------------------------------------------

START = "<!-- qs-links:start -->"
END = "<!-- qs-links:end -->"


def _is_marker(line: str, marker: str) -> bool:
    """A whole marker line, indented by 3 spaces at most (4 make it indented code)."""
    text = line.rstrip("\r\n")
    stripped = text.lstrip(" ")
    return len(text) - len(stripped) <= 3 and stripped.rstrip() == marker


def strip_text_copy(body: str) -> tuple[str, list[str]]:
    """``body`` without the ``qs-links`` blocks older runs wrote, and the blocks removed.

    A block runs from a start marker line to the next end marker line; a
    marker inside a code fence is not one, and a start marker without an
    end after it is left alone. The text outside the blocks is kept as
    read, except the blank lines a removed block leaves behind.
    """
    # Split on ``\n`` only: `str.splitlines` also ends a line at U+2028 and
    # the like, which the join would then drop.
    pieces = body.split("\n")
    lines = [piece + "\n" for piece in pieces[:-1]] + ([pieces[-1]] if pieces[-1] else [])
    flags = fenced_lines(lines)
    kept: list[str] = []
    removed: list[str] = []
    start: int | None = None
    trailing = False
    for index, line in enumerate(lines):
        if start is None and not flags[index] and _is_marker(line, START):
            start = index
        elif start is not None and not flags[index] and _is_marker(line, END):
            removed.append("".join(lines[start : index + 1]).rstrip("\r\n"))
            start, trailing = None, True
        elif start is None:
            if trailing and not line.strip() and not (kept and kept[-1].strip()):
                continue
            trailing = False
            kept.append(line)
    if start is not None:
        kept += lines[start:]
        trailing = False
    text = "".join(kept)
    return (text.rstrip() if trailing else text), removed


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def positive(raw: str) -> int:
    """argparse ``type``: a positive issue number."""
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an issue number: {raw!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"issue number must be positive, got {value}")
    return value


def positive_list(raw: str) -> list[int]:
    """argparse ``type`` for ``--blocked-by``: comma-separated positive integers."""
    return [positive(part.strip()) for part in raw.split(",")]


def _cmd_links(args: argparse.Namespace) -> int:
    try:
        if args.command == "remove":
            links = remove_links(args.issue, args.blocked_by)
        else:
            links = add_links(args.issue, parent=args.parent, blocked_by=args.blocked_by or [])
    except (LinkError, *_RUN_ERRORS) as exc:
        output_json({"error": "issue links could not be read", "detail": str(exc) or repr(exc)})
        return 2
    output_json({"issue": args.issue, "links": links})
    return 1 if any(link["status"] == "failed" for link in links) else 0


def _cmd_strip(args: argparse.Namespace) -> int:
    try:
        body = _rest_body(args.issue)
    except _RUN_ERRORS:
        body = None
    if body is None:
        output_json({"error": f"issue #{args.issue} could not be read", "detail": "gh api failed"})
        return 2
    new_body, removed = strip_text_copy(body)
    applied = False
    if args.apply and removed:
        try:
            result = run_gh(["api", "-X", "PATCH", f"{ISSUES}{args.issue}", "-f", f"body={new_body}"], check=False)
            detail = result.stderr.strip() if result.returncode != 0 else ""
        except _RUN_ERRORS as exc:
            detail = str(exc) or repr(exc)
        if detail:
            output_json({"error": f"the body of issue #{args.issue} could not be written", "detail": detail})
            return 2
        applied = True
    output_json({"issue": args.issue, "removed": removed, "applied": applied})
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read and write an issue's native GitHub links.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("add", "remove", "strip-text-copy"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--issue", type=positive, required=True)
        if name == "add":
            cmd.add_argument("--parent", type=positive, default=None)
        if name == "strip-text-copy":
            cmd.add_argument("--apply", action="store_true", help="edit the body; without it, only print")
        else:
            # `extend`: a repeated flag adds its values.
            cmd.add_argument(
                "--blocked-by", type=positive_list, action="extend", default=None, required=name == "remove"
            )
    args = parser.parse_args(argv)
    if args.command == "strip-text-copy":
        return _cmd_strip(args)
    if args.command == "add" and args.parent is None and not args.blocked_by:
        parser.error("add needs --parent or --blocked-by")
    if getattr(args, "parent", None) == args.issue or args.issue in (args.blocked_by or []):
        parser.error(f"issue #{args.issue} cannot be its own parent or blocker")
    return _cmd_links(args)


if __name__ == "__main__":
    sys.exit(main())

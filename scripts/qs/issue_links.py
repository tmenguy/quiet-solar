#!/usr/bin/env python3
"""Read and write an issue's native GitHub links, and keep their text copy (QS-467).

Two relations, both GitHub's own (story QS-467, D1):

- **sub-issue** — the filiation: which task an issue was born from;
- **blocked by** — the order: what an issue must wait for.

This module is the only place that reads or writes them, for the CLI and
for :mod:`context` alike. Every link it writes is also copied into the
issue's body, in a block it keeps up to date (D17)::

    <!-- qs-links:start -->
    **Links** — kept by the pipeline; GitHub's own links are the truth.
    - Born from: #467
    - Blocked by: #470, #471
    <!-- qs-links:end -->

GitHub's links stay the truth; the copy is for a reader of the issue and
for :mod:`context` when the links cannot be read (D18).

Usage::

    python scripts/qs/issue_links.py show --issue N
    python scripts/qs/issue_links.py add --issue N [--parent P] [--blocked-by M[,M…]]
    python scripts/qs/issue_links.py sync --issue N
    python scripts/qs/issue_links.py remove --issue N --blocked-by M[,M…]

:func:`read_open_issues` (QS-470) reads every open issue with its links in
one paginated query, for ``what_next.py``.

``show`` prints the issue's links; ``add`` posts the missing ones and
refreshes the text copy; ``sync`` rewrites the text copy from the native
links (a link changed by hand); ``remove`` (QS-472) deletes "blocked by"
links and refreshes the text copy — the cleanup of a split the user
regrets. Exit codes: 0 = done; 1 = a link or the
text copy failed, or the links could not be read (an ``{"error",
"detail"}`` object); 2 = bad arguments, nothing run.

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
# QS-470: every open issue, newest first, 100 per page.
OPEN_QUERY = (
    "query($owner:String!,$name:String!,$cursor:String){repository(owner:$owner,name:$name)"
    "{issues(states:OPEN,first:100,after:$cursor,orderBy:{field:CREATED_AT,direction:DESC})"
    "{pageInfo{hasNextPage endCursor} nodes{number title createdAt repository{nameWithOwner} "
    "labels(first:100){nodes{name}} parent{number title repository{nameWithOwner}} "
    "blockedBy(first:100){nodes{number title state stateReason closedAt repository{nameWithOwner}}}}}}}"
)
ISSUES = "repos/{owner}/{repo}/issues/"

START = "<!-- qs-links:start -->"
END = "<!-- qs-links:end -->"
HEADER = "**Links** — kept by the pipeline; GitHub's own links are the truth."
BORN_FROM = "Born from"
BLOCKED_BY = "Blocked by"
_BORN_FROM_RE = re.compile(r"born\s+from", re.IGNORECASE)
_BLOCKED_BY_RE = re.compile(r"blocked\s+by", re.IGNORECASE)
_NUMBER_RE = re.compile(r"#(\d+)")
# A CommonMark fence: up to 3 spaces, then 3+ backticks or tildes, then an
# info string (which, for a backtick fence, holds no backtick).
_FENCE_RE = re.compile(r"^( {0,3})(`{3,}|~{3,})(.*)$")
# A list item's first line: its marker, then the item's content.
_LIST_RE = re.compile(r"^( *)([-*+]|\d{1,9}[.)])( +)(.*)$")
# Where GitHub may null a linked issue, with an ``errors`` entry pointing at
# it (review round 2 F-022): the parent, or ONE node of the blocker list —
# an error on the list itself is fatal (review round 3 F-032).
_PARENT_PATH = ["repository", "issue", "parent"]
_BLOCKER_NODES_PATH = ["repository", "issue", "blockedBy", "nodes"]
# The same two places in the bulk read, under one open issue (QS-470 W15).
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
    """A blocker reference: number, title, lower-case state, close reason and time (QS-470).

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


def _on_the_parent(error: Any) -> bool:
    return _error_path(error)[:3] == _PARENT_PATH


def _on_a_blocker(error: Any) -> bool:
    path = _error_path(error)
    return path[:4] == _BLOCKER_NODES_PATH and len(path) >= 5


def _on_an_open_issue_parent(error: Any) -> bool:
    path = _error_path(error)
    return path[:3] == _OPEN_NODES_PATH and len(path) >= 5 and path[4] == "parent"


def _on_an_open_issue_blocker(error: Any) -> bool:
    path = _error_path(error)
    return path[:3] == _OPEN_NODES_PATH and len(path) >= 7 and path[4:6] == ["blockedBy", "nodes"]


def _on_a_link(error: Any) -> bool:
    """An ``errors`` entry about one linked issue — its node is null.

    The parent, or one node of the blocker list (the path goes on to its
    index). An error on the blocker list as a whole is not one: it would
    read as "no blockers".
    """
    return _on_the_parent(error) or _on_a_blocker(error)


def _parent_from_text(body: str) -> dict[str, Any] | None:
    """The parent of the issue's own text copy, state ``"unknown"`` — or ``None``.

    Used when GitHub answers the parent as null with an error on it
    (review round 3 F-033): a transient failure, or an issue the token
    cannot see. The pipeline only writes links it can see, so the copy
    tells them apart: it names the parent in the first case only.
    """
    copy = parse_links_block(body)
    if copy is None or copy["parent"] is None:
        return None
    return {"number": copy["parent"], "state": "unknown"}


def _blockers_from_text(body: str) -> list[dict[str, Any]]:
    """The blockers of the issue's own text copy, state ``"unknown"`` (review round 4 F-039).

    Used when GitHub answers a blocker node as null with an error on it:
    as for the parent (:func:`_parent_from_text`), the copy names the
    blocker after a transient failure, never a hidden issue.
    """
    copy = parse_links_block(body)
    if copy is None:
        return []
    return [text_blocker(n) for n in copy["blocked_by"]]


def text_blocker(number: int) -> dict[str, Any]:
    """A blocker known from the text copy only: state ``"unknown"``, nothing else known."""
    return {"number": number, "title": "", "state": "unknown", "state_reason": "", "closed_at": None}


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
    links: a parent or blocker in another repository, or a ``null`` node
    (an issue the token cannot see), is left out — its number would
    otherwise be read as a local issue. The ``errors`` entries GitHub
    sends with such a null node (their ``path`` points at the parent, or
    at one node of the blocker list) are not fatal; any other ``errors``
    entry is — one on the blocker list as a whole included. A parent, or
    a blocker node, answered null with an error on it is taken from the
    issue's own text copy, with the state ``"unknown"`` (see
    :func:`_parent_from_text`, :func:`_blockers_from_text`); such a
    blocker has ``title`` and ``state_reason`` ``""`` and ``closed_at``
    ``None`` (:func:`text_blocker`).

    Raises :class:`LinkError` when the answer is unusable; lets an
    exception of the subprocess call propagate.
    """
    data = _graphql(
        ["-f", f"query={QUERY}", "-F", "owner={owner}", "-F", "name={repo}", "-F", f"number={issue}"],
        stdin=stdin,
    )
    try:
        errors = data.get("errors") or []
        fatal = errors if not isinstance(errors, list) else [e for e in errors if not _on_a_link(e)]
        if fatal:
            raise LinkError(f"GraphQL errors: {json.dumps(fatal)}")
        node = data["data"]["repository"]["issue"]
        if node is None:
            raise LinkError(f"issue #{issue} not found")
        own = _repo(node)
        body = _str(node["body"])
        parent = node["parent"]
        if parent is not None:
            parent_ref = _ref(parent) if _repo(parent) == own else None
        elif isinstance(errors, list) and any(_on_the_parent(e) for e in errors):
            parent_ref = _parent_from_text(body)
        else:
            parent_ref = None
        nodes = _nodes(node["blockedBy"])
        local = [n for n in nodes if n is not None and _repo(n) == own]
        blockers = [_blocker_ref(n) for n in local]
        if None in nodes and isinstance(errors, list) and any(_on_a_blocker(e) for e in errors):
            known = {ref["number"] for ref in blockers}
            blockers += [ref for ref in _blockers_from_text(body) if ref["number"] not in known]
        blockers.sort(key=lambda ref: ref["number"])
        return {
            "issue": _int(node["number"]),
            "title": _str(node["title"]),
            "labels": [_str(label["name"]) for label in _nodes(node["labels"])],
            "parent": parent_ref,
            "blocked_by": blockers,
            "body": body,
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
    """Every open issue of the repository with its links (QS-470).

    One paginated GraphQL query (:data:`OPEN_QUERY`), 100 per page, newest
    first: page 1 without a cursor, then ``-f cursor=<endCursor>`` until
    ``hasNextPage`` is false. Each item is ``{"number", "title",
    "created_at", "labels", "parent", "blocked_by", "hidden_blockers"}``:
    ``parent`` is ``{"number", "title"}`` or ``None``; ``blocked_by`` lists
    blocker refs ascending, each ``{"number", "title", "state",
    "state_reason", "closed_at"}`` (see :func:`_blocker_ref`).

    Same-repository rule as :func:`read_links`. A linked issue the token
    cannot see (a null node, with an ``errors`` entry on it) is not fatal
    (story QS-470 W15): a hidden parent gives ``parent: None``; a hidden
    blocker is counted in ``hidden_blockers`` and left out of
    ``blocked_by``. Any other ``errors`` entry is fatal. There is no
    text-copy fallback: no body is read.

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
    be read (and lets the subprocess error of that first read propagate). The text copy is not refreshed here: callers
    run :func:`sync_text` once, after.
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
# The text copy
# ---------------------------------------------------------------------------


def _lines(body: str) -> list[str]:
    """Split on ``\n`` only, each line keeping its ending: ``"".join`` gives ``body`` back.

    Not :meth:`str.splitlines`, which also ends a line at ``\x0c``,
    ``\x85``, U+2028 … — characters a rewrite would then drop.
    """
    pieces = body.split("\n")
    return [piece + "\n" for piece in pieces[:-1]] + ([pieces[-1]] if pieces[-1] else [])


def _is_marker(line: str, marker: str) -> bool:
    """A whole marker line, indented by 3 spaces at most (4 make it indented code)."""
    text = line.rstrip("\r\n")
    stripped = text.lstrip(" ")
    return len(text) - len(stripped) <= 3 and stripped.rstrip() == marker


def _fence_walk(lines: list[str]) -> tuple[list[bool], str]:
    """Which of ``lines`` are inside a code fence, and the fence left open.

    Returns ``(flags, open_fence)``: ``flags[i]`` is true when line ``i``
    is fenced — the opening and closing delimiter lines included — and
    ``open_fence`` is the top-level fence still open at the end (``""``
    when none). Each line may carry its line ending or not. Fences follow
    CommonMark: a closing fence uses the opening one's character, is at
    least as long and carries no info string; a backtick fence's info
    string holds no backtick (```` ```x``` ```` is inline code, not a
    fence); a fence may open on a list item's first line (``- ```` ``,
    ``1. ```` ``) or inside the item, and then ends with the item — at the
    first non-blank line indented less than the item's content; a
    top-level fence left open runs to the end.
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
    return flags, (fence if not fence_col else "")


def fenced_lines(lines: list[str]) -> list[bool]:
    """One flag per line: true inside a code fence, its delimiter lines included (QS-472).

    The one definition of "which lines are fenced", shared with
    ``split_task.py`` (see :func:`_fence_walk`).
    """
    return _fence_walk(lines)[0]


def _scan(lines: list[str]) -> tuple[str, int, int, str]:
    """Locate the block in ``lines`` (each with its own line ending).

    Returns ``(status, start, end, open_fence)``: ``status`` is
    ``"none"``, ``"broken"`` or ``"ok"`` — with the indexes of the two
    marker lines when ``"ok"`` — and ``open_fence`` is the top-level fence
    still open at the end of the body (``""`` when none). A marker is a
    whole line, ignored inside a code block (see :func:`_fence_walk` for
    the fence rules). The block is the last start marker followed by an
    end marker; a start with no end after it, or an end with no start
    before it, makes the block broken.
    """
    flags, open_fence = _fence_walk(lines)
    starts: list[int] = []
    ends: list[int] = []
    for index, line in enumerate(lines):
        if flags[index]:
            continue
        if _is_marker(line, START):
            starts.append(index)
        elif _is_marker(line, END):
            ends.append(index)
    if not starts and not ends:
        return "none", -1, -1, open_fence
    if not starts or not ends or ends[0] < starts[0]:
        return "broken", -1, -1, open_fence
    start = starts[-1]
    after = [end for end in ends if end > start]
    if not after:
        return "broken", -1, -1, open_fence
    return "ok", start, after[0], open_fence


def _read_block(lines: list[str], start: int, end: int) -> dict[str, Any] | None:
    parent: int | None = None
    blockers: set[int] = set()
    for line in lines[start + 1 : end]:
        numbers = [int(n) for n in _NUMBER_RE.findall(line)]
        if _BORN_FROM_RE.search(line):
            if not numbers:
                return None
            parent = numbers[0]
        elif _BLOCKED_BY_RE.search(line):
            if not numbers:
                return None
            blockers.update(numbers)
    return {"parent": parent, "blocked_by": sorted(blockers)}


def links_block_status(body: str) -> str:
    """``"none"`` (no block), ``"broken"`` (not to be trusted) or ``"ok"``."""
    lines = _lines(body)
    status, start, end, _fence = _scan(lines)
    if status == "ok" and _read_block(lines, start, end) is None:
        return "broken"
    return status


def parse_links_block(body: str) -> dict[str, Any] | None:
    """Read the text copy: ``{"parent": int | None, "blocked_by": [int, …]}``.

    ``None`` when the body has no block **or a broken one** — a block that
    cannot be trusted is never read as "no blocker".
    """
    lines = _lines(body)
    status, start, end, _fence = _scan(lines)
    if status != "ok":
        return None
    return _read_block(lines, start, end)


def _render(parent: int | None, blockers: Sequence[int], eol: str) -> str:
    """The block for these links, without a final line ending; ``""`` without any link."""
    if parent is None and not blockers:
        return ""
    lines = [START, HEADER]
    if parent is not None:
        lines.append(f"- {BORN_FROM}: #{parent}")
    if blockers:
        lines.append(f"- {BLOCKED_BY}: " + ", ".join(f"#{n}" for n in sorted(set(blockers))))
    lines.append(END)
    return eol.join(lines)


def _ending(line: str) -> str:
    return line[len(line.rstrip("\r\n")) :]


def _with_block(body: str, parent: int | None, blockers: Sequence[int]) -> str | None:
    """``body`` with its block set to these links; ``None`` when the block is broken.

    The block is rewritten where it stands, in the body's own line ending;
    the text outside it is kept as read. A body without a block gets it
    appended after one blank line — after closing a fence the body leaves
    open, so that the block never lands inside a code block; an empty body
    gets the block alone; a block left without any link is removed.
    """
    eol = "\r\n" if "\r\n" in body else "\n"
    block = _render(parent, blockers, eol)
    lines = _lines(body)
    status, start, end, fence = _scan(lines)
    if status == "broken" or (status == "ok" and _read_block(lines, start, end) is None):
        return None
    if status == "ok":
        before, after = "".join(lines[:start]), "".join(lines[end + 1 :])
        if block:
            return before + block + _ending(lines[end]) + after
        if after.strip():
            return before + after
        return before.rstrip()
    if not block:
        return body
    if not body.strip():
        return block
    if fence:
        return body + ("" if body.endswith("\n") else eol) + fence + eol + eol + block
    if body.endswith(eol + eol):
        return body + block
    if body.endswith(eol):
        return body + eol + block
    return body + eol + eol + block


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


def sync_text(issue: int, known: Sequence[dict[str, Any]] = ()) -> str:
    """Refresh the text copy of ``issue`` from its native links.

    The links of ``known`` (a list from :func:`add_links`) whose status is
    ``added`` or ``already`` are merged in, so that a read lagging behind
    a write cannot leave them out; a blocker of ``known`` whose status is
    ``removed`` or ``absent`` (:func:`remove_links`) is left out for the
    same reason. Returns ``"updated"``, ``"unchanged"``
    or ``"failed"`` (a refused write, a broken block, or a body edited
    since it was read — the reason goes to stderr). Raises
    :class:`LinkError` when the links cannot be read.
    """
    links = read_links(issue)
    parent = links["parent"]["number"] if links["parent"] else None
    blockers = {ref["number"] for ref in links["blocked_by"]}
    for link in known:
        if link["type"] == "blocked_by" and link["status"] in ("removed", "absent"):
            blockers.discard(link["target"])
        if link["status"] not in ("added", "already"):
            continue
        if link["type"] == "parent" and parent is None:
            parent = link["target"]
        elif link["type"] == "blocked_by":
            blockers.add(link["target"])
    body = links["body"]
    new_body = _with_block(body, parent, sorted(blockers))
    if new_body is None:
        print(f"issue #{issue}: the links block of its body is broken; fix it by hand", file=sys.stderr)
        return "failed"
    if _normalized(new_body) == _normalized(body):
        return "unchanged"
    reason = _body_unchanged(issue, body)
    if reason is not None:
        print(f"issue #{issue}: its body {reason}; the text copy is not written", file=sys.stderr)
        return "failed"
    result = run_gh(["api", "-X", "PATCH", f"{ISSUES}{issue}", "-f", f"body={new_body}"], check=False)
    if result.returncode != 0:
        print(f"issue #{issue}: body write refused: {result.stderr.strip()}", file=sys.stderr)
        return "failed"
    return "updated"


def retitle_and_mark(issue: int, title: str, marker: str, *, known_title: str, known_body: str) -> dict[str, Any]:
    """Set the title of ``issue`` and put ``marker`` as its body's first line (QS-472, D11).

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
    """Delete the "blocked by" links of ``issue`` toward ``blocked_by`` (QS-472, D15).

    Returns one entry per requested blocker, shaped as in
    :func:`add_links`, with the status ``"removed"``, ``"absent"`` (no
    such link — nothing is written) or ``"failed"``. One failed link —
    ``gh`` vanishing in the middle included — never stops the others.
    Raises :class:`LinkError` when the current links cannot be read (and
    lets the subprocess error of that first read propagate). The text copy
    is not refreshed here: callers run :func:`sync_text` once, after.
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


def _error(exc: BaseException) -> int:
    output_json({"error": "issue links could not be read", "detail": str(exc) or repr(exc)})
    return 1


def _cmd_show(args: argparse.Namespace) -> int:
    try:
        links = read_links(args.issue)
    except (LinkError, OSError) as exc:
        return _error(exc)
    links.pop("body")
    output_json(links)
    return 0


def _cmd_add(args: argparse.Namespace) -> int:
    try:
        if args.command == "remove":
            links = remove_links(args.issue, args.blocked_by)
        else:
            links = add_links(args.issue, parent=args.parent, blocked_by=args.blocked_by or [])
    except (LinkError, OSError) as exc:
        return _error(exc)
    try:
        text = sync_text(args.issue, known=links)
    except (LinkError, OSError) as exc:
        print(f"issue #{args.issue}: the links could not be read for the text copy: {exc}", file=sys.stderr)
        text = "failed"
    output_json({"issue": args.issue, "links": links, "text": text})
    return 1 if text == "failed" or any(link["status"] == "failed" for link in links) else 0


def _cmd_sync(args: argparse.Namespace) -> int:
    try:
        text = sync_text(args.issue)
    except (LinkError, OSError) as exc:
        return _error(exc)
    output_json({"issue": args.issue, "links": [], "text": text})
    return 1 if text == "failed" else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read and write an issue's native GitHub links.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("show", "add", "sync", "remove"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--issue", type=positive, required=True)
        if name == "add":
            cmd.add_argument("--parent", type=positive, default=None)
        if name in ("add", "remove"):
            # `extend`: a repeated flag adds its values (review round 2 F-023).
            cmd.add_argument(
                "--blocked-by", type=positive_list, action="extend", default=None, required=name == "remove"
            )
    args = parser.parse_args(argv)
    if args.command == "add" and args.parent is None and not args.blocked_by:
        parser.error("add needs --parent or --blocked-by")
    if args.command in ("add", "remove"):
        if getattr(args, "parent", None) == args.issue or args.issue in (args.blocked_by or []):
            parser.error(f"issue #{args.issue} cannot be its own parent or blocker")
    handler = {"show": _cmd_show, "add": _cmd_add, "sync": _cmd_sync, "remove": _cmd_add}[args.command]
    return handler(args)


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Split a task into linked issues, from its story's ``## Split`` section (QS-472).

The agent writes the story — a narrowed slice 1, and a ``## Split``
section holding one table row and one brief per later slice. This script
does the GitHub side, and never writes the story::

    python scripts/qs/split_task.py --issue N [--story PATH] [--check | --handover]

- ``--check`` parses the section and prints the plan; no ``gh`` call.
- ``--handover`` previews which open issues blocked by the task would
  wait for the chain's last slice; it reads GitHub and writes nothing.
- A real run files the later slices along the declared chain (adopting
  the ones already filed), **then** retitles the task and marks its body,
  and **last** hands over the issues the task blocks.

The section (story QS-472, contract C2)::

    ## Split

    <prose> The issue was opened as "<original title>".

    Follow-ups handed over: none | #F, #G            (optional)

    | Slice | Issue | Delivers | Blocked by |
    |---|---|---|---|
    | 1 — <title> | #<N> | <one line> | — |
    | 2 — <title> | (to file) | <one line> | #<N> |
    | 3 — <title> | #<X> | <one line> | slice 2 |

    ### Brief of slice 2 — <title>

    Labels: `kind:feature,target:factory,scale:task`

    #### Why this exists
    #### Scope
    #### Done when

``k`` is an id, not a position: the order is the ``Blocked by`` chain. A
slice's issue body is ``Slice <k> of QS-<N>``, a blank line, then its
brief with the three headings written ``##``. A filed brief is frozen:
adoption never rewrites a slice's title, body or labels. A closed issue
stays in the chain, but is never adopted as its last slice: the issues
handed over to it would wait for nothing.

Exit codes: 0 = done; 1 = something failed and nothing was written in
this run; 2 = bad arguments, a missing or malformed section, or a
``kind:bug`` task — nothing written; 3 = something was written in this
run and something failed — a re-run is safe. An argument error is
argparse's: exit 2, usage on stderr, no JSON.

Every real-run output carries ``started``: ``true`` when the split exists
on GitHub (a ``#X`` in a later row of the story, a slice found or created
by this run, or the marker on the task), ``false`` only when all of those
were checked and are absent, ``null`` when unknown. A regretted split may
be dropped freely only on ``false``; see ``docs/workflow/project-rules.md``
→ "Issue links" for the manual cleanup procedure.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import create_issue  # type: ignore[import-not-found]
import issue_links  # type: ignore[import-not-found]
import targets  # type: ignore[import-not-found]

from utils import find_story_file, output_json  # type: ignore[import-not-found]

_ERRORS = (issue_links.LinkError, OSError, subprocess.SubprocessError)
SECTION = "## Split"
TABLE_HEADER = ["Slice", "Issue", "Delivers", "Blocked by"]
TO_FILE = "(to file)"
NOT_BLOCKED = "—"
LABELS = "Labels:"
FOLLOW_UPS = "Follow-ups handed over:"
BRIEF_HEADINGS = ["Why this exists", "Scope", "Done when"]
MARKER_START = "> Narrowed to slice 1 — "

_TITLED_RE = re.compile(r"(\d+) — (\S.*)")
_BRIEF_RE = re.compile(r"### Brief of slice (\d+) — (\S.*)")
_ISSUE_RE = re.compile(r"#(\d+)")
_SLICE_RE = re.compile(r"slice (\d+)")
_SEPARATOR_RE = re.compile(r":?-+:?")
_PIPE_RE = re.compile(r"(?<!\\)\|")


class SplitError(Exception):
    """The story's ``## Split`` section cannot be used; ``missing`` when there is none."""

    def __init__(self, detail: str, *, missing: bool = False) -> None:
        super().__init__(detail)
        self.missing = missing


def marker(issue: int) -> str:
    """The line put on top of the body of a task narrowed to its slice 1 (D11)."""
    return f"{MARKER_START}the later slices are its sub-issues (story QS-{issue}, section Split)."


# ---------------------------------------------------------------------------
# Parsing the section
# ---------------------------------------------------------------------------


def _section(text: str) -> tuple[list[str], list[bool]]:
    """The lines of the ``## Split`` section, heading included, with their fenced flags."""
    lines = [line.rstrip("\r") for line in text.split("\n")]
    flags = issue_links.fenced_lines(lines)
    starts = [i for i, line in enumerate(lines) if not flags[i] and line.rstrip() == SECTION]
    if not starts:
        raise SplitError(f"the story has no `{SECTION}` section", missing=True)
    if len(starts) > 1:
        raise SplitError(f"the story has {len(starts)} `{SECTION}` sections; keep one")
    start = starts[0]
    end = next((i for i in range(start + 1, len(lines)) if not flags[i] and lines[i].startswith("## ")), len(lines))
    # A fence opened in the section and never closed runs to the end of the
    # story: it would hide the next `## ` heading and pour the story's later
    # sections into the last brief. One more line tells an open fence from
    # a closed one that ends the file.
    if end == len(lines) and issue_links.fenced_lines([*lines, "."])[-1]:
        raise SplitError(f"a code fence opened in the `{SECTION}` section is never closed")
    return lines[start:end], flags[start:end]


def _cells(line: str) -> list[str] | None:
    """The cells of a table line, or ``None`` when the line is not one."""
    text = line.strip()
    if len(text) < 2 or not text.startswith("|") or not text.endswith("|"):
        return None
    return [cell.strip() for cell in _PIPE_RE.split(text)[1:-1]]


def _table(lines: list[str], flags: list[bool], stop: int) -> list[dict[str, Any]]:
    """The raw rows of the slices table, found before the first brief."""
    headers = [i for i in range(1, stop) if not flags[i] and _cells(lines[i]) == TABLE_HEADER]
    if len(headers) != 1:
        raise SplitError(f"the section needs exactly one `| {' | '.join(TABLE_HEADER)} |` table before the briefs")
    index = headers[0] + 1
    separator = _cells(lines[index]) if index < stop and not flags[index] else None
    if separator is None or len(separator) != 4 or not all(_SEPARATOR_RE.fullmatch(cell) for cell in separator):
        raise SplitError("the slices table has no `|---|---|---|---|` row under its header")
    rows: list[dict[str, Any]] = []
    index += 1
    while index < stop and not flags[index]:
        cells = _cells(lines[index])
        if cells is None:
            break
        if len(cells) != 4:
            raise SplitError(f"the table row {lines[index].strip()!r} does not have 4 cells")
        titled = _TITLED_RE.fullmatch(cells[0])
        if titled is None:
            raise SplitError(f"the slice cell {cells[0]!r} is not `<k> — <title>`")
        rows.append(
            {
                "slice": int(titled.group(1)),
                "title": titled.group(2).strip(),
                "issue_cell": cells[1],
                "blocked_cell": cells[3],
                "line": index,
            }
        )
        index += 1
    return rows


def _slices(rows: list[dict[str, Any]], issue: int) -> tuple[str, list[dict[str, Any]]]:
    """Check the rows; return slice 1's title and the later slices, in table order."""
    ids = [row["slice"] for row in rows]
    if len(set(ids)) != len(ids):
        raise SplitError("a slice id appears in two rows of the table")
    first = next((row for row in rows if row["slice"] == 1), None)
    if first is None:
        raise SplitError("the table has no row for slice 1 (`| 1 — <title> | …`)")
    if first["issue_cell"] != f"#{issue}":
        raise SplitError(f"the `Issue` cell of slice 1 is {first['issue_cell']!r}, not `#{issue}`")
    if first["blocked_cell"] != NOT_BLOCKED:
        raise SplitError(f"the `Blocked by` cell of slice 1 is {first['blocked_cell']!r}, not `{NOT_BLOCKED}`")
    later = [row for row in rows if row["slice"] != 1]
    if not later:
        raise SplitError("the table has no later slice: a split needs at least a slice 2")
    slices: list[dict[str, Any]] = []
    for row in later:
        k = row["slice"]
        if k < 2:
            raise SplitError(f"slice id {k} is not an integer ≥ 2")
        filed = _ISSUE_RE.fullmatch(row["issue_cell"])
        if filed is None and row["issue_cell"] != TO_FILE:
            raise SplitError(f"the `Issue` cell of slice {k} is {row['issue_cell']!r}, not `#<X>` or `{TO_FILE}`")
        if filed is not None and int(filed.group(1)) == issue:
            raise SplitError(f"the `Issue` cell of slice {k} is the task itself")
        if filed is not None and any(entry["issue"] == int(filed.group(1)) for entry in slices):
            raise SplitError(f"`#{filed.group(1)}` is the `Issue` cell of two rows: one issue is one slice")
        blocked_by: str | int
        on_task = _ISSUE_RE.fullmatch(row["blocked_cell"])
        on_slice = _SLICE_RE.fullmatch(row["blocked_cell"])
        if on_task is not None and int(on_task.group(1)) == issue:
            blocked_by = f"#{issue}"
        elif on_slice is not None and int(on_slice.group(1)) in ids and int(on_slice.group(1)) not in (1, k):
            blocked_by = int(on_slice.group(1))
        else:
            raise SplitError(
                f"the `Blocked by` cell of slice {k} is {row['blocked_cell']!r}, "
                f"not `#{issue}` or `slice <j>` (another later slice of the table)"
            )
        slices.append(
            {
                "slice": k,
                "title": row["title"],
                "blocked_by": blocked_by,
                "issue": int(filed.group(1)) if filed is not None else None,
            }
        )
    return first["title"], slices


def _order(slices: list[dict[str, Any]], issue: int) -> list[int]:
    """The slice ids in chain order; the rows must form one chain."""
    heads = [entry["slice"] for entry in slices if entry["blocked_by"] == f"#{issue}"]
    if len(heads) != 1:
        raise SplitError(f"exactly one row must be blocked by `#{issue}`; {len(heads)} are")
    next_of: dict[int, int] = {}
    for entry in slices:
        blocker = entry["blocked_by"]
        if isinstance(blocker, int):
            if blocker in next_of:
                raise SplitError(f"slice {blocker} blocks more than one row: the slices form one chain")
            next_of[blocker] = entry["slice"]
    order = heads
    while order[-1] in next_of:
        order.append(next_of[order[-1]])
    unreached = sorted({entry["slice"] for entry in slices} - set(order))
    if unreached:
        raise SplitError(f"the chain from `#{issue}` does not reach slice(s) {unreached} (a cycle?)")
    return order


def _follow_ups(lines: list[str], flags: list[bool], stop: int) -> list[int]:
    """The ``Follow-ups handed over:`` pick of the prose; ``[]`` for ``none`` or no line.

    The line starts at column 0 with these exact words. A line that holds
    them in any other form — bold, a list item, indented, another letter
    case, inside a sentence — is refused: skipping it would lose the
    user's pick without a word.
    """
    values: list[str] = []
    for index in range(1, stop):
        line = lines[index]
        if flags[index] or FOLLOW_UPS.rstrip(":").lower() not in line.lower():
            continue
        if not line.startswith(FOLLOW_UPS):
            raise SplitError(
                f"the line {line.strip()!r} must start with `{FOLLOW_UPS}` at column 0, "
                "with no bold, list marker or indent"
            )
        values.append(line[len(FOLLOW_UPS) :].strip())
    if not values:
        return []
    if len(values) > 1:
        raise SplitError(f"the section has {len(values)} `{FOLLOW_UPS}` lines; keep one")
    if values[0] == "none":
        return []
    parts = [part.strip() for part in values[0].split(",")]
    if not all(_ISSUE_RE.fullmatch(part) for part in parts):
        raise SplitError(f"`{FOLLOW_UPS}` must be `none` or a comma list of `#F`, not {values[0]!r}")
    return list(dict.fromkeys(int(part[1:]) for part in parts))


def _brief(lines: list[str], flags: list[bool], k: int, issue: int) -> tuple[list[str], str]:
    """The labels and the issue body of one brief (its lines after the heading)."""
    where = f"the brief of slice {k}"
    index = 1 if lines and not lines[0].strip() else 0
    if index >= len(lines) or flags[index] or not lines[index].startswith(LABELS):
        raise SplitError(f"{where}: `{LABELS}` must come right after the heading, or after one blank line")
    labels = [part.strip() for part in lines[index][len(LABELS) :].replace("`", "").split(",")]
    ok, _missing, message = targets.validate_declaration(labels)
    if not ok:
        raise SplitError(f"{where}: {message.splitlines()[0]}")
    if "kind:feature" not in labels or "scale:task" not in labels:
        raise SplitError(f"{where}: its labels must hold `kind:feature` and `scale:task`")
    index += 1
    while index < len(lines) and not lines[index].strip():
        index += 1
    wanted = [f"#### {heading}" for heading in BRIEF_HEADINGS]
    if index >= len(lines) or flags[index] or lines[index].rstrip() != wanted[0]:
        raise SplitError(f"{where}: only blank lines may come between `{LABELS}` and `{wanted[0]}`")
    found = [lines[i].rstrip() for i in range(index, len(lines)) if not flags[i] and lines[i].startswith("#### ")]
    if found != wanted:
        raise SplitError(f"{where}: it must hold exactly {', '.join(f'`{h}`' for h in wanted)}, in that order")
    text = "\n".join(
        line[2:] if not flags[i] and line.startswith("#### ") else line for i, line in enumerate(lines) if i >= index
    )
    body = f"Slice {k} of QS-{issue}\n\n{text.strip()}"
    if targets.parse_parent_epic(body) is not None:
        raise SplitError(f"{where}: it declares a parent epic (`Refs #…` or a `Parent epic` section); remove it")
    return labels, body


def _briefs(lines: list[str], flags: list[bool], heads: list[int], issue: int) -> dict[int, dict[str, Any]]:
    briefs: dict[int, dict[str, Any]] = {}
    for position, start in enumerate(heads):
        match = _BRIEF_RE.fullmatch(lines[start].rstrip())
        if match is None:
            raise SplitError(f"the heading {lines[start].rstrip()!r} is not `### Brief of slice <k> — <title>`")
        k = int(match.group(1))
        if k in briefs:
            raise SplitError(f"slice {k} has two briefs")
        end = heads[position + 1] if position + 1 < len(heads) else len(lines)
        labels, body = _brief(lines[start + 1 : end], flags[start + 1 : end], k, issue)
        briefs[k] = {"title": match.group(2).strip(), "labels": labels, "body": body}
    return briefs


def _hash(lines: list[str], row_lines: list[int]) -> str:
    """The section's hash, every later ``Issue`` cell read as ``(to file)``."""
    text = list(lines)
    for index in row_lines:
        cells = _PIPE_RE.split(text[index])
        cells[2] = f" {TO_FILE} "
        text[index] = "|".join(cells)
    normalised = "\n".join(line.rstrip() for line in text).strip()
    return hashlib.sha256(normalised.encode("utf-8")).hexdigest()[:12]


def parse_split(text: str, issue: int) -> dict[str, Any]:
    """Parse the ``## Split`` section of a story; :class:`SplitError` when it cannot be used.

    Returns ``{"title", "split_hash", "follow_ups", "slices", "order"}``:
    ``title`` is slice 1's; ``slices`` holds the later slices in table
    order, each ``{"slice", "title", "labels", "body", "blocked_by",
    "issue"}`` (``blocked_by`` is ``"#<N>"`` or a slice id, ``issue`` a
    number or ``None``); ``order`` lists their ids along the chain.
    """
    lines, flags = _section(text)
    heads = [i for i in range(1, len(lines)) if not flags[i] and lines[i].startswith("### ")]
    stop = heads[0] if heads else len(lines)
    rows = _table(lines, flags, stop)
    title, slices = _slices(rows, issue)
    order = _order(slices, issue)
    follow_ups = _follow_ups(lines, flags, stop)
    briefs = _briefs(lines, flags, heads, issue)
    for entry in slices:
        brief = briefs.pop(entry["slice"], None)
        if brief is None:
            raise SplitError(f"slice {entry['slice']} has a row and no `### Brief of slice {entry['slice']} — …`")
        if brief["title"] != entry["title"]:
            raise SplitError(
                f"slice {entry['slice']} is titled {entry['title']!r} in the table and {brief['title']!r} in its brief"
            )
        entry["labels"] = brief["labels"]
        entry["body"] = brief["body"]
    if briefs:
        raise SplitError(f"the brief(s) of slice(s) {sorted(briefs)} have no row in the table")
    keys = ("slice", "title", "labels", "body", "blocked_by", "issue")
    return {
        "title": title,
        "split_hash": _hash(lines, [row["line"] for row in rows if row["slice"] != 1]),
        "follow_ups": follow_ups,
        "slices": [{key: entry[key] for key in keys} for entry in slices],
        "order": order,
    }


def has_filed_slice(text: str) -> bool:
    """Whether a later row of a ``## Split`` section holds a ``#X``, read leniently.

    For a section :func:`parse_split` refuses: every ``## Split`` section
    of the story is read — two of them, or one that a fence left open
    runs through, included — so that ``started`` never says "unknown"
    when the story shows a filed slice.
    """
    lines = [line.rstrip("\r") for line in text.split("\n")]
    flags = issue_links.fenced_lines(lines)
    inside = False
    for index, line in enumerate(lines):
        if flags[index]:
            continue
        if line.startswith("## "):
            inside = line.rstrip() == SECTION
            continue
        cells = _cells(line) if inside else None
        if cells is None or len(cells) < 2:
            continue
        titled = _TITLED_RE.fullmatch(cells[0])
        if titled is not None and int(titled.group(1)) >= 2 and _ISSUE_RE.fullmatch(cells[1]):
            return True
    return False


# ---------------------------------------------------------------------------
# The real run
# ---------------------------------------------------------------------------


def _detail(exc: BaseException) -> str:
    return str(exc) or repr(exc)


def _opening(body: str) -> tuple[str, str]:
    """The first line of ``body``, and its first line after a leading D11 marker.

    A slice that was itself split later starts with its own marker line,
    then a blank line, then the line it was filed with.
    """
    lines = [line.rstrip("\r") for line in body.split("\n")]
    if not lines[0].startswith(MARKER_START):
        return lines[0], lines[0]
    rest = lines[2:] if len(lines) > 1 and not lines[1].strip() else lines[1:]
    return lines[0], rest[0] if rest else ""


def _blocked_by(entry: dict[str, Any], number: int) -> bool:
    return any(ref["number"] == number for ref in entry["blocked_by"])


def _child_of(entry: dict[str, Any], number: int) -> bool:
    return entry["parent"] is not None and entry["parent"]["number"] == number


def _add_and_sync(number: int, *, parent: int | None, blocker: int) -> tuple[list[dict[str, Any]], str, str]:
    """Add the missing links of ``number`` and refresh its text copy; never raises the errors it expects.

    Returns ``(links, text, text_detail)``. Links are only added, and the
    text copy is written only when it is out of line.
    """
    try:
        links = issue_links.add_links(number, parent=parent, blocked_by=[blocker])
    except _ERRORS as exc:
        requested = ([("parent", parent)] if parent is not None else []) + [("blocked_by", blocker)]
        failed = [
            {"type": kind, "target": target, "status": "failed", "detail": _detail(exc)} for kind, target in requested
        ]
        return failed, "failed", "the links could not be read"
    try:
        text = issue_links.sync_text(number, known=links)
    except _ERRORS as exc:
        return links, "failed", _detail(exc)
    return links, text, "the text copy of the links could not be written (the reason is on stderr)"


class _Run:
    """The state of one real run, and its output."""

    def __init__(self, issue: int, plan: dict[str, Any]) -> None:
        self.issue = issue
        self.plan = plan
        self.slices: list[dict[str, Any]] = []
        self.handed_over: list[dict[str, Any]] = []
        self.failed: list[dict[str, Any]] = []
        self.retitle = "not-reached"
        self.retitled = False
        self.marked = False
        self.wrote = False
        # What `started` is made of (D15).
        self.in_story = any(entry["issue"] is not None for entry in plan["slices"])
        self.marker: bool | None = None
        self.scanned = False
        self.found = False

    def fail(self, step: str, detail: str, *, k: int | None = None, issue: int | None = None) -> None:
        self.failed.append({"step": step, "slice": k, "issue": issue, "detail": detail})

    def started(self) -> bool | None:
        if self.in_story or self.found or self.marker:
            return True
        if self.scanned and self.marker is False:
            return False
        return None

    def record(self, links: list[dict[str, Any]], text: str, text_detail: str, **where: Any) -> None:
        """Count the writes of one issue's links and text copy, and record their failures."""
        link_step, text_step = where.pop("steps")
        for link in links:
            if link["status"] == "added":
                self.wrote = True
            elif link["status"] == "failed":
                self.fail(link_step, link["detail"], **where)
        if text == "updated":
            self.wrote = True
        elif text == "failed":
            self.fail(text_step, text_detail, **where)

    def result(self) -> tuple[dict[str, Any], int]:
        out = {
            "issue": self.issue,
            "title": self.plan["title"],
            "started": self.started(),
            "retitle": self.retitle,
            "retitled": self.retitled,
            "marked": self.marked,
            "slices": self.slices,
            "handed_over": self.handed_over,
            "failed": self.failed,
        }
        if not self.failed:
            return out, 0
        return out, 3 if self.wrote else 1


def _not_the_slice(links: dict[str, Any], entry: dict[str, Any], issue: int) -> str:
    """Why the issue of a ``#X`` cell is not slice k of the task; ``""`` when it is."""
    parent = links["parent"]
    if parent is not None and parent["number"] != issue:
        return f"#{links['issue']} is a sub-issue of #{parent['number']}, not of #{issue}"
    wanted = f"Slice {entry['slice']} of QS-{issue}"
    if links["title"] != entry["title"] and _opening(links["body"])[1].rstrip() != wanted:
        return f"#{links['issue']} has neither the title of slice {entry['slice']} nor the first line `{wanted}`"
    return ""


def _resolve(run: _Run, open_issues: list[dict[str, Any]]) -> tuple[dict[int, int], dict[int, list[int]]]:
    """Step 1, for the slices: which issue each one already is — reads only."""
    issue = run.issue
    by_id = {entry["slice"]: entry for entry in run.plan["slices"]}
    numbers: dict[int, int] = {}
    duplicates: dict[int, list[int]] = {}
    complete = True
    for k in run.plan["order"]:
        entry = by_id[k]
        if entry["issue"] is not None:
            try:
                links = issue_links.read_links(entry["issue"])
            except _ERRORS as exc:
                run.fail("read", _detail(exc), k=k, issue=entry["issue"])
                complete = False
                continue
            reason = _not_the_slice(links, entry, issue)
            if reason:
                run.fail("adopt", reason, k=k, issue=entry["issue"])
            else:
                numbers[k] = entry["issue"]
            continue
        qualifying: list[int] = []
        for other in open_issues:
            if other["number"] == issue or other["title"] != entry["title"]:
                continue
            if other["parent"] is not None and not _child_of(other, issue):
                continue
            try:
                links = issue_links.read_links(other["number"])
            except _ERRORS as exc:
                run.fail("read", _detail(exc), k=k, issue=other["number"])
                complete = False
                continue
            if _opening(links["body"])[0].rstrip() == f"Slice {k} of QS-{issue}":
                qualifying.append(other["number"])
        if qualifying:
            numbers[k] = min(qualifying)
            duplicates[k] = sorted(qualifying)[1:]
            run.found = True
    run.scanned = complete
    return numbers, duplicates


def run_split(issue: int, plan: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """File the split ``plan`` of ``issue``; return ``(output, exit code)``."""
    run = _Run(issue, plan)

    # 1. Reads and checks, before any write.
    try:
        task = issue_links.read_links(issue)
    except _ERRORS as exc:
        run.fail("read", _detail(exc), issue=issue)
        return run.result()
    run.marker = _opening(task["body"])[0] == marker(issue)
    if "kind:bug" in task["labels"]:
        error = {
            "error": "a bug never splits",
            "detail": f"issue #{issue} is labelled kind:bug: its wider work leaves as an `Iceberg:` issue",
            "started": run.started(),
        }
        return error, 2
    try:
        open_issues = issue_links.read_open_issues()
    except _ERRORS as exc:
        run.fail("read", _detail(exc))
        return run.result()
    numbers, duplicates = _resolve(run, open_issues)
    by_number = {entry["number"]: entry for entry in open_issues}
    tail = plan["order"][-1]
    if tail in numbers and numbers[tail] not in by_number:
        # A closed slice stays in the chain, but never as its last one: the
        # issues handed over to it would wait for nothing.
        closed = f"#{numbers[tail]} is closed: the chain's last slice must be an open issue"
        run.fail("adopt", closed, k=tail, issue=numbers[tail])
    for follow_up in plan["follow_ups"]:
        entry = by_number.get(follow_up)
        if follow_up in numbers.values():
            run.fail("hand-over", f"#{follow_up} is a slice of the chain, never handed over", issue=follow_up)
        elif entry is None or not _child_of(entry, issue) or not _blocked_by(entry, issue):
            run.fail("hand-over", f"#{follow_up} is not an open sub-issue of #{issue} blocked by it", issue=follow_up)
    if run.failed:
        return run.result()

    # 2. The slices, in chain order.
    by_id = {entry["slice"]: entry for entry in plan["slices"]}
    for k in plan["order"]:
        entry = by_id[k]
        blocker = issue if isinstance(entry["blocked_by"], str) else numbers[entry["blocked_by"]]
        if k in numbers:
            status = "adopted"
            links, text, text_detail = _add_and_sync(numbers[k], parent=issue, blocker=blocker)
        else:
            status = "created"
            try:
                created = create_issue.create_linked(entry["title"], entry["body"], entry["labels"], issue, [blocker])
            except ValueError as exc:
                # `gh` created the issue; only its number is unknown.
                run.wrote = run.found = True
                run.fail("create", f"the new issue's URL could not be read: {_detail(exc)}", k=k)
                return run.result()
            except _ERRORS as exc:
                run.fail("create", _detail(exc), k=k)
                return run.result()
            if "error" in created:
                run.fail("create", created.get("detail") or created["error"], k=k)
                return run.result()
            numbers[k] = created["issue_number"]
            run.wrote = run.found = True
            links, text = created["links"], created["text"]
            text_detail = "the text copy of the links could not be written (the reason is on stderr)"
        run.slices.append(
            {
                "slice": k,
                "issue": numbers[k],
                "title": entry["title"],
                "status": status,
                "duplicates": duplicates.get(k, []),
                "links": links,
                "text": text,
            }
        )
        run.record(links, text, text_detail, steps=("link", "text"), k=k, issue=numbers[k])

    # 3. Retitle and mark the task, once its slices exist.
    done = issue_links.retitle_and_mark(
        issue, plan["title"], marker(issue), known_title=task["title"], known_body=task["body"]
    )
    run.retitle, run.retitled, run.marked = done["status"], done["retitled"], done["marked"]
    if done["status"] == "failed":
        run.fail("retitle", done["detail"], issue=issue)
        return run.result()
    if done["status"] == "updated":
        run.wrote = run.marker = True

    # 4. Hand over what the task blocks to the chain's last slice.
    chain = set(numbers.values())
    last = numbers[plan["order"][-1]]
    waiting = {
        entry["number"]
        for entry in open_issues
        if _blocked_by(entry, issue) and not _child_of(entry, issue) and entry["number"] not in chain
    }
    for number in sorted(waiting | set(plan["follow_ups"])):
        links, text, text_detail = _add_and_sync(number, parent=None, blocker=last)
        run.handed_over.append({"issue": number, "links": links, "text": text})
        run.record(links, text, text_detail, steps=("hand-over", "hand-over"), issue=number)
    return run.result()


# ---------------------------------------------------------------------------
# The hand-over preview
# ---------------------------------------------------------------------------


def handover(issue: int, story: Path | None) -> tuple[dict[str, Any], int]:
    """Preview the hand-over of ``issue`` (D6); read-only.

    Works without a story, and with a story that has no ``## Split``
    section: no slice is left out then.
    """
    slices: set[int] = set()
    if story is not None and story.is_file():
        try:
            plan = parse_split(story.read_text(encoding="utf-8"), issue)
        except SplitError as exc:
            if not exc.missing:
                return {"error": f"the `{SECTION}` section cannot be used", "detail": str(exc)}, 2
        else:
            slices = {entry["issue"] for entry in plan["slices"] if entry["issue"] is not None}
    try:
        open_issues = issue_links.read_open_issues()
    except _ERRORS as exc:
        return {"error": "the open issues could not be read", "detail": _detail(exc)}, 1
    waiting = sorted(
        (entry for entry in open_issues if _blocked_by(entry, issue) and entry["number"] not in slices),
        key=lambda entry: entry["number"],
    )

    def listed(children: bool) -> list[dict[str, Any]]:
        return [
            {"issue": entry["number"], "title": entry["title"]}
            for entry in waiting
            if _child_of(entry, issue) is children
        ]

    return {"issue": issue, "handed_over": listed(False), "follow_ups": listed(True)}, 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Split a task into linked issues from its story's Split section.")
    parser.add_argument("--issue", type=issue_links.positive, required=True, help="The task being split")
    parser.add_argument("--story", type=Path, default=None, help="Story file (default: the task's own)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Parse the section and print the plan; no gh call")
    mode.add_argument("--handover", action="store_true", help="Preview the hand-over; reads GitHub, writes nothing")
    args = parser.parse_args(argv)

    story = args.story if args.story is not None else find_story_file(args.issue)
    if args.handover:
        out, code = handover(args.issue, story)
        output_json(out)
        return code

    text: str | None = story.read_text(encoding="utf-8") if story is not None and story.is_file() else None
    try:
        if text is None:
            raise SplitError(f"no story file for issue #{args.issue}" if story is None else f"{story} is not a file")
        plan = parse_split(text, args.issue)
    except SplitError as exc:
        error: dict[str, Any] = {
            "error": "the story file was not found" if text is None else f"the `{SECTION}` section cannot be used",
            "detail": str(exc),
        }
        if not args.check:
            error["started"] = True if text is not None and has_filed_slice(text) else None
        output_json(error)
        return 2
    if args.check:
        output_json({"issue": args.issue, **plan})
        return 0
    out, code = run_split(args.issue, plan)
    output_json(out)
    return code


if __name__ == "__main__":
    sys.exit(main())

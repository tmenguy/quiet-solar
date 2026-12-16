#!/usr/bin/env python3
"""The check that no file of the pipeline holds a trace of the project (QS-545).

The pipeline holds nothing that is true of one project only. A
*trace* of the project is an occurrence, in one of the pipeline's files,
of a term of the setting ``project_terms`` or of the prefix of the task
names. This script looks for them, file by file: any trace fails.

What a trace is:

- a term, in any ASCII case, where no ASCII letter or digit touches it
  on either side; a space inside a term matches any run of ASCII
  whitespace, line breaks included, and the match counts on the line
  where it starts;
- the prefix, case-sensitive, that no ASCII letter or digit touches, once
  the past-task references ``<prefix>-<digits>`` (counted apart, not
  traces) are taken out of the line (``TaskNames.past_task_reference``).

The pipeline's files are the five parts of :data:`PARTS`, found on disk
under the checked tree, untracked files included; below a part's
directory, a name that starts with ``.`` is skipped. The settings are read
from that tree (``--root``, by default the repository this script is in),
not from the main checkout: a change that adds a term is checked with its
own files.

Exit 0: no file holds a trace. Exit 1: one does; each such file is printed
with its count and its lines. Exit 2: the settings or ``--root`` cannot be
used, or a pipeline file or directory cannot be read;
``{"error", "detail"}`` on stdout and ``error: <error>: <detail>`` on
stderr.

Usage::

    python SPHarness/scripts/project_traces.py [--root DIR] [--json]

Standard library only, with ``project_settings`` and ``task_names``.
"""

from __future__ import annotations

import argparse
import bisect
import fnmatch
import json
import os
import re
import stat
import sys
from collections import Counter
from pathlib import Path
from typing import Any, NamedTuple

import project_settings  # type: ignore[import-not-found]
import task_names  # type: ignore[import-not-found]

CUT = 100
REPO_ROOT = Path(__file__).resolve().parents[2]


class Part(NamedTuple):
    """A part of the pipeline: the files whose name matches ``name`` in ``directory``, at any depth below it
    when ``deep``."""

    label: str
    directory: str
    name: str
    deep: bool = False

    def holds(self, path: str) -> bool:
        """``path``, relative and POSIX, is one of this part's files, whether it exists or not."""
        if "\\" in path:
            return False
        fixed = self.directory.split("/")
        segments = path.split("/")
        below = segments[len(fixed) :]
        return (
            segments[: len(fixed)] == fixed
            and bool(below)
            and (self.deep or len(below) == 1)
            and all(segment and not segment.startswith(".") for segment in below)
            and fnmatch.fnmatchcase(below[-1], self.name)
        )


PARTS = (
    Part("SPHarness/**/*.py", "SPHarness", "*.py", deep=True),
    Part("SPHarness/**/*.j2", "SPHarness", "*.j2", deep=True),
    Part("SPHarness/**/*.sh", "SPHarness", "*.sh", deep=True),
    Part("SPHarness/**/*.md", "SPHarness", "*.md", deep=True),
    Part(".claude/commands/sph-*.md", ".claude/commands", "sph-*.md"),
)


class FileTraces(NamedTuple):
    """The traces of one file: ``(line, rank)`` in line order, then rank order — the rank of a term in
    ``project_terms``, the number of terms for the prefix —; its past-task references and its lines."""

    traces: list[tuple[int, int]]
    references: int
    lines: list[str]


def part_of(path: str) -> Part | None:
    """The part ``path`` belongs to, ``None`` when it is no pipeline file."""
    return next((part for part in PARTS if part.holds(path)), None)


def _raise(error: OSError) -> None:
    raise error


def pipeline_files(root: Path) -> list[tuple[str, Part]]:
    """Every pipeline file on disk under ``root``, as ``(relative POSIX path, part)``, sorted by path.

    A part whose directory does not exist, or is no directory, has no
    file; a directory that cannot be looked at or listed raises its
    ``OSError`` (review F-011): its files are not taken for gone. The names
    are not looked at: the caller does, when it reads them.
    """
    found: dict[str, Part] = {}
    for part in PARTS:
        base = root / part.directory
        try:
            if not stat.S_ISDIR(base.stat().st_mode):
                continue
        except FileNotFoundError, NotADirectoryError:
            continue
        for directory, subdirectories, files in os.walk(base, onerror=_raise):
            subdirectories[:] = [name for name in subdirectories if not name.startswith(".")]
            if not part.deep:
                subdirectories[:] = []
            for name in files:
                path = (Path(directory) / name).relative_to(root).as_posix()
                if part.holds(path):
                    found.setdefault(path, part)
    return sorted(found.items())


def term_pattern(term: str) -> re.Pattern[str]:
    """``term`` in any ASCII case, not touched by an ASCII letter or digit, each run of spaces as ASCII whitespace."""
    words = r"\s+".join(re.escape(word) for word in re.split(" +", term))
    return re.compile(rf"(?<![A-Za-z0-9]){words}(?![A-Za-z0-9])", re.IGNORECASE | re.ASCII)


def count_text(text: str, names: Any, terms: list[tuple[str, re.Pattern[str]]]) -> FileTraces:
    """The traces of ``text`` (lines split on ``\\n``) for the task names ``names`` and the compiled ``terms``."""
    lines = text.split("\n")
    reference = names.past_task_reference()
    standalone = names.standalone_prefix()
    found: list[tuple[int, int]] = []
    references = 0
    for number, line in enumerate(lines, 1):
        references += len(reference.findall(line))
        found += [(number, len(terms))] * len(standalone.findall(reference.sub(" ", line)))
    starts = [match.start() for match in re.finditer("\n", text)] if terms else []
    for rank, (_, pattern) in enumerate(terms):
        found += [(bisect.bisect_left(starts, match.start()) + 1, rank) for match in pattern.finditer(text)]
    return FileTraces(sorted(found), references, lines)


def read_text(path: Path) -> str:
    """The text of ``path``: UTF-8 with replacement, a byte order mark dropped, universal newlines."""
    with path.open(encoding="utf-8-sig", errors="replace") as handle:
        return handle.read()


def _ranks(traces: list[tuple[int, int]]) -> dict[int, list[int]]:
    """The ranks of ``traces``, by line."""
    by_line: dict[int, list[int]] = {}
    for number, rank in traces:
        by_line.setdefault(number, []).append(rank)
    return by_line


def _shown(ranks: list[int], labels: list[str]) -> str:
    counted = Counter(ranks)
    return ", ".join(
        labels[rank] if counted[rank] == 1 else f"{labels[rank]} ×{counted[rank]}" for rank in dict.fromkeys(ranks)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail when a file of the pipeline holds a trace of the project.")
    parser.add_argument("--root", help="the tree to check (default: the repository this script is in)")
    parser.add_argument("--json", action="store_true", help="print the verdict as one JSON object")
    args = parser.parse_args(argv)
    root = Path(args.root) if args.root is not None else REPO_ROOT
    try:
        if not root.is_dir():
            raise project_settings.DirectoryNotFound(f"{root}: directory not found")
        names = task_names.names(main=root)
        terms = [(term, term_pattern(term)) for term in project_settings.project_terms(root, names.prefix_in)]
    except project_settings.SettingsError as exc:
        return task_names.stop(exc).code

    labels = [term for term, _ in terms] + ["prefix"]
    traced: dict[str, FileTraces] = {}
    parts = {part.label: {"files": 0, "files_with_traces": 0, "traces": 0, "past_task_references": 0} for part in PARTS}
    totals = [0] * len(labels)
    try:
        files = pipeline_files(root)
    except OSError as exc:
        return task_names.stop_with("unreadable directory", f"{exc.filename}: cannot be listed ({exc})").code
    for path, part in files:
        try:
            if not stat.S_ISREG((root / path).stat().st_mode):
                continue  # a named pipe or a device is no pipeline file
            text = read_text(root / path)
        except OSError as exc:
            return task_names.stop_with("unreadable file", f"{root / path}: cannot be read ({exc})").code
        result = count_text(text, names, terms)
        summary = parts[part.label]
        summary["files"] += 1
        summary["traces"] += len(result.traces)
        summary["past_task_references"] += result.references
        if result.traces:
            summary["files_with_traces"] += 1
            traced[path] = result
        for _, rank in result.traces:
            totals[rank] += 1
    prefix_total = totals[-1]
    term_totals = {term: totals[rank] for rank, (term, _) in enumerate(terms)}
    if args.json:
        print(
            json.dumps(
                {
                    "ok": not traced,
                    "total": sum(part["traces"] for part in parts.values()),
                    "past_task_references": sum(part["past_task_references"] for part in parts.values()),
                    "prefix": prefix_total,
                    "terms": term_totals,
                    "parts": parts,
                    "files": [_traced(path, result, labels) for path, result in traced.items()],
                },
                indent=2,
            )
        )
        return 1 if traced else 0

    for path, result in traced.items():
        print(f"{path}: {len(result.traces)} traces")
        for number, ranks in _ranks(result.traces).items():
            print(f"  {path}:{number}: [{_shown(ranks, labels)}] {result.lines[number - 1].strip()[:CUT]}")
    for label, part in parts.items():
        print(
            f"{label}: {part['files']} files, {part['traces']} traces in {part['files_with_traces']} files, "
            f"{part['past_task_references']} past-task references"
        )
    print(f"prefix: {prefix_total} traces")
    for term, total in term_totals.items():
        print(f"term {term}: {total} traces")
    print(
        f"total: {sum(part['traces'] for part in parts.values())} traces, "
        f"{sum(part['past_task_references'] for part in parts.values())} past-task references"
    )
    return 1 if traced else 0


def _traced(path: str, result: FileTraces, labels: list[str]) -> dict[str, Any]:
    """A file with traces, for ``--json``."""
    lines = [
        {"line": number, "labels": [labels[rank] for rank in ranks]} for number, ranks in _ranks(result.traces).items()
    ]
    return {"path": path, "count": len(result.traces), "lines": lines}


if __name__ == "__main__":
    sys.exit(main())

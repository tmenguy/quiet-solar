#!/usr/bin/env python3
"""The ratchet on the project's traces in the pipeline's files (QS-545).

The pipeline is being separated from the project it was built in. A
*trace* of the project is an occurrence, in one of the pipeline's files,
of a term of the setting ``project_terms`` or of the prefix of the task
names. This script counts them, file by file, against the tracked
baseline ``.sph/traces-baseline.json``: a file's count may go down, never
up, and no file outside the baseline may hold a trace.

What counts:

- a term, in any ASCII case, where no ASCII letter or digit touches it
  on either side; a space inside a term matches any run of ASCII
  whitespace, line breaks included, and the match counts on the line
  where it starts;
- the prefix, case-sensitive, that no ASCII letter or digit touches, once
  the past-task references ``<prefix>-<digits>`` (counted apart, not
  traces) are taken out of the line (``TaskNames.past_task_reference``).

The pipeline's files are the six parts of :data:`PARTS`, found on disk
under the checked tree, untracked files included; below a part's
directory, a name that starts with ``.`` is skipped. The settings and the
baseline are read from that tree (``--root``, by default the repository
this script is in), not from the main checkout: a change that adds a term
or lowers the baseline is checked with its own files.

Exit 0: every file is within its baseline (a count below it gives a note
asking for ``--lower``). Exit 1: a count rose, a file outside the
baseline has a trace, there is no baseline file (even with nothing
traced: the output says to run ``--lower``), or ``--lower`` refused.
Exit 2: the settings, the baseline or ``--root`` cannot be used, a
pipeline file or directory cannot be read, or the baseline cannot be
written;
``{"error", "detail"}`` on stdout and ``error: <error>: <detail>`` on
stderr.

``--lower`` rewrites the baseline with today's counts (the files at 0
drop out), unless a count would rise or a file outside the baseline has
a trace — the refusal names which, and invites no ``--lower`` again;
with no baseline file, it writes one from today's counts. A raise is a
hand edit of the baseline, visible in its PR.

Usage::

    python SPHarness/scripts/project_traces.py [--root DIR] [--lower] [--json]

Standard library only, with ``project_settings``, ``task_names`` and ``utils``.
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

import utils  # type: ignore[import-not-found]

BASELINE = ".sph/traces-baseline.json"
LOWER = "python SPHarness/scripts/project_traces.py --lower"
CUT = 100
RISE = "counts would rise"
NEW_TRACED = "files outside the baseline have traces"
REPO_ROOT = Path(__file__).resolve().parents[2]


class Part(NamedTuple):
    """A part of the pipeline: the files whose name matches ``name`` in ``directory`` — at any depth below it
    when ``deep`` — but the files directly in ``directory`` whose name matches ``excluded``, when it is set."""

    label: str
    directory: str
    name: str
    deep: bool = False
    excluded: str = ""

    def holds(self, path: str) -> bool:
        """``path``, relative and POSIX, is one of this part's files, whether it exists or not."""
        if "\\" in path:
            return False
        fixed = self.directory.split("/")
        segments = path.split("/")
        below = segments[len(fixed) :]
        if self.excluded and len(below) == 1 and fnmatch.fnmatchcase(below[0], self.excluded):
            return False
        return (
            segments[: len(fixed)] == fixed
            and bool(below)
            and (self.deep or len(below) == 1)
            and all(segment and not segment.startswith(".") for segment in below)
            and fnmatch.fnmatchcase(below[-1], self.name)
        )


PARTS = (
    Part("SPHarness/scripts/**/*.py", "SPHarness/scripts", "*.py", deep=True),
    Part("SPHarness/scripts/agent_templates/*.j2", "SPHarness/scripts/agent_templates", "*.j2"),
    Part("SPHarness/scripts/worktree-setup.sh", "scripts", "worktree-setup.sh"),
    Part("SPHarness/tests/**/*.py", "SPHarness/tests", "*.py", deep=True),
    Part(
        "SPHarness/docs/**/*.md",
        "SPHarness/docs",
        "*.md",
        deep=True,
        # The project's pages (QS-582 D6, D8): `project-rules.md`, `project-context.md` and any other it adds.
        excluded="project-*.md",
    ),
    Part(".claude/commands/*.md", ".claude/commands", "*.md"),
)


class BadBaseline(Exception):
    """The baseline cannot be used; the message names its file and what is wrong."""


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


def _no_duplicate(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for key, value in pairs:
        if key in found:
            raise ValueError(f"the key {json.dumps(key)} is written twice")
        found[key] = value
    return found


def read_baseline(root: Path) -> dict[str, int] | None:
    """The baseline of ``root``, ``None`` when its file does not exist; :class:`BadBaseline` when it is unusable."""
    path = root / BASELINE
    try:
        data = project_settings.read_object(path, object_pairs_hook=_no_duplicate)
    except project_settings.SettingsError as exc:
        raise BadBaseline(str(exc)) from None
    if data is None:
        return None
    for key, value in data.items():
        if part_of(key) is None:
            raise BadBaseline(f"{path}: {json.dumps(key)} is no pipeline file")
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise BadBaseline(f"{path}: the count of {key} must be an integer of 1 or more, not {json.dumps(value)}")
    return data


def write_baseline(root: Path, counts: dict[str, int]) -> None:
    """Write ``counts`` as the baseline of ``root``, keys sorted, at once (``.sph`` created when missing); raises
    ``OSError``."""
    utils.atomic_write(root / BASELINE, json.dumps(dict(sorted(counts.items())), indent=2) + "\n")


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
    parser = argparse.ArgumentParser(
        description="Count the project's traces in the pipeline's files against .sph/traces-baseline.json."
    )
    parser.add_argument("--root", help="the tree to check (default: the repository this script is in)")
    parser.add_argument("--lower", action="store_true", help="rewrite the baseline with today's lower counts")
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
    try:
        baseline = read_baseline(root)
    except BadBaseline as exc:
        return task_names.stop_with("bad baseline", str(exc)).code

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
    counts = {path: len(result.traces) for path, result in traced.items()}

    found = baseline is not None
    lowered: str | None = None
    against = baseline or {}
    rises, new_files, lowerable = _compare(counts, against)
    changed = len(lowerable)  # with no rise and no new file, the entries --lower changes or drops
    if args.lower:
        if found and (rises or new_files):
            lowered = "refused"
        else:
            lowered = "unchanged" if found and counts == against else ("lowered" if found else "written")
            if lowered != "unchanged":
                try:
                    write_baseline(root, counts)
                except OSError as exc:
                    return task_names.stop_with(
                        "baseline not written", f"{root / BASELINE}: cannot be written ({exc})"
                    ).code
            against = counts
            rises, new_files, lowerable = _compare(counts, against)
    ok = not rises and not new_files and (found or lowered is not None)  # an absent baseline never passes

    failing = sorted(rises + new_files)
    if args.json:
        print(
            json.dumps(
                {
                    "ok": ok,
                    "total": sum(part["traces"] for part in parts.values()),
                    "past_task_references": sum(part["past_task_references"] for part in parts.values()),
                    "prefix": prefix_total,
                    "terms": term_totals,
                    "parts": parts,
                    "baseline_found": found,
                    "rises": [_failing(path, counts, against, traced[path], labels) for path in rises],
                    "new_files": [_failing(path, counts, None, traced[path], labels) for path in new_files],
                    "lowerable": [
                        {"path": path, "count": counts.get(path, 0), "baseline": against[path]} for path in lowerable
                    ],
                    "lowered": lowered,
                },
                indent=2,
            )
        )
        return 0 if ok else 1

    for path in failing:
        known = f"baseline {against[path]}" if path in against else "not in the baseline"
        print(f"{path}: {counts[path]} traces, {known}")
        result = traced[path]
        for number, ranks in _ranks(result.traces).items():
            print(f"  {path}:{number}: [{_shown(ranks, labels)}] {result.lines[number - 1].strip()[:CUT]}")
    if not found and lowered is None:
        print(f"no baseline: run {LOWER} to create {BASELINE}")
    if lowered != "refused":  # a refused --lower never invites --lower again (review F-014)
        for path in lowerable:
            print(f"note: {path}: {counts.get(path, 0)} traces, baseline {against[path]}; run {LOWER}")
    if lowered == "written":
        print(f"baseline written: {len(counts)} files")
    elif lowered == "lowered":
        print(f"baseline lowered: {changed} files changed")
    elif lowered == "unchanged":
        print("baseline up to date")
    elif lowered == "refused":
        causes = [cause for listed, cause in ((rises, RISE), (new_files, NEW_TRACED)) if listed]
        print(f"baseline not lowered: {' and '.join(causes)}")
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
    return 0 if ok else 1


def _compare(counts: dict[str, int], baseline: dict[str, int]) -> tuple[list[str], list[str], list[str]]:
    """The rising, the new and the lowerable files of ``counts`` against ``baseline``, each sorted by path."""
    rises = sorted(path for path, count in counts.items() if path in baseline and count > baseline[path])
    new_files = sorted(path for path in counts if path not in baseline)
    lowerable = sorted(path for path, count in baseline.items() if counts.get(path, 0) < count)
    return rises, new_files, lowerable


def _failing(
    path: str, counts: dict[str, int], baseline: dict[str, int] | None, result: FileTraces, labels: list[str]
) -> dict[str, Any]:
    item: dict[str, Any] = {"path": path, "count": counts[path]}
    if baseline is not None:
        item["baseline"] = baseline[path]
    item["lines"] = [
        {"line": number, "labels": [labels[rank] for rank in ranks]} for number, ranks in _ranks(result.traces).items()
    ]
    return item


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Check that the product's code docs stay in sync with their ``covers:`` source.

A code doc, under the code-docs root ``targets.CODE_DOCS_ROOT``
(``docs/product/``), declares a ``covers:`` list in its YAML frontmatter —
the source files it summarizes. A page there whose first line is not
``---`` has no frontmatter: it is tied to no source, and skipped. This
script:

1. Walks every ``*.md`` under the code-docs root, parses the frontmatter,
   and builds the inverse index ``source -> [docs]`` of the tracked
   entries: those ``targets.Classes`` gives ``product`` with the setting
   ``paths`` of the checked tree (the product's
   code, and the tests that guarantee it), outside the code-docs root.
2. Validates that every ``covers:`` path actually exists on disk
   (a renamed / deleted source produces exit 2 because the doc still
   claims to describe it).
3. Reads a list of modified paths — ``--paths`` (what the quality gate
   passes: the branch's change set), or by default the staged diff
   (``git diff --cached --diff-filter=ACMRD --name-only``).
4. Flags as stale every doc that covers a modified source, unless the
   doc is satisfied one of two ways: it is itself in the modified paths,
   or the task's story declares it not concerned with one line, anywhere
   in the file::

       Doc-OK: <doc path> — <reason>

The story is ``--story``, or ``docs/stories/<prefix>-<N>.story.md`` found from
the ``<prefix>_<N>`` branch (``--branch``, default the current branch), the
prefix being the project's (``task_names.py``). With no story, only a
modified doc satisfies.

This is a correspondence table, not a reading: it says which docs
describe the touched files, not whether a doc must really change. That
judgment is the planner's and the implementer's; the pre-commit run
(``verify.py --commit``) and CI (``verify.py --doc-drift``) verify it was
made.

Exit codes:
    0 — clean
    1 — drift detected (covered source changed, covering doc neither
        modified nor declared ``Doc-OK``)
    2 — malformed frontmatter, missing ``covers:`` path, non-existent
        ``--repo-root`` or ``--story``; or project settings that cannot
        be used (the JSON stop ``bad project settings`` on stdout, its
        line on stderr): the setting ``paths`` of the checked tree, read
        first; or, when a doc drifted, no ``--story`` was given and the
        branch is shaped like a task's, the prefix

When both stale docs and malformed/missing covers are present, **exit 2
wins**: drift is reported only when the doc tree is internally
consistent.

Output is human-readable lines on stdout. ``--json`` switches to the
machine-readable schema:

.. code-block:: json

    {
      "stale_docs": [
        {"doc": "docs/product/concepts/X.md",
         "stale_sources": ["src/pkg/X.py"],
         "last_verified": "YYYY-MM-DD"}
      ],
      "doc_ok": [
        {"doc": "docs/product/concepts/V.md", "reason": "..."}
      ],
      "story": "docs/stories/<prefix>-123.story.md",
      "missing_covers": ["docs/product/concepts/Y.md::src/pkg/Z.py"],
      "malformed_frontmatter": ["docs/product/concepts/W.md"]
    }

``story`` is the story that was read: empty when none was found, and when
no doc drifted (the story is then not looked up).

A ``covers:`` entry that is not tracked is ignored (a warning on stderr
only).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import harness_env  # type: ignore[import-not-found]
import targets  # type: ignore[import-not-found]
import task_names  # type: ignore[import-not-found]

# QS-589 D5: run as a script on an interpreter without PyYAML, re-run on the tree's harness interpreter, before the
# import. Imported as a module, the caller handles the ImportError.
if __name__ == "__main__":
    harness_env.require("yaml")

import yaml  # noqa: E402 - after the re-run above, which must come first

# Resolve paths relative to repo root (parent of SPHarness/scripts/).
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_REPO_ROOT = SCRIPT_DIR.parent.parent

# Subprocess hard timeout. Long enough that a healthy ``git diff
# --cached`` returns; short enough that an index-lock-contention hang
# can't stall the caller indefinitely.
GIT_TIMEOUT_S = 30

# The line by which a task's story declares a doc not
# concerned by the change. The separator is an em dash; a plain dash is
# accepted too. A reason is required: a line without one declares nothing.
DOC_OK_RE = re.compile(r"^\s*(?:[-*]\s+)?Doc-OK:\s*`?(?P<doc>[^\s`]+)`?\s+(?:—|–|--?)\s+(?P<reason>\S.*)$")


# ---------------------------------------------------------------------------
# Frontmatter parsing


def _parse_frontmatter(path: Path) -> dict[str, Any] | None:
    """Return the YAML frontmatter of ``path`` as a dict, or ``None`` when its first line is not ``---``.

    Raises ``ValueError`` (or ``yaml.YAMLError``) if the frontmatter
    can't be parsed — main()'s scan loop turns those into the
    ``malformed_frontmatter`` bucket.

    Robust to:
    - UTF-8 BOM (``utf-8-sig`` — review-fix #01 S6).
    - CRLF and bare ``\\r`` (legacy macOS / corrupted) line endings
      (review-fix #01 S5).
    - Closing ``---`` at end of file with no trailing newline
      (review-fix #01 S5).
    """
    # ``utf-8-sig`` transparently strips a UTF-8 BOM if present.
    text = path.read_text(encoding="utf-8-sig")
    # Normalize all common line-ending variants. Replace CRLF before
    # bare CR so we don't double-replace the LF.
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    first, _, rest = text.partition("\n")
    if first.rstrip() != "---":
        return None

    end = rest.find("\n---\n")
    if end == -1:
        # Fall back to ``\n---`` at end-of-file (no trailing newline).
        stripped = rest.rstrip()
        if stripped.endswith("\n---"):
            end = len(stripped) - len("\n---")
        else:
            raise ValueError(f"{path}: missing closing '---' delimiter")

    data = yaml.safe_load(rest[:end])
    if not isinstance(data, dict):
        raise ValueError(f"{path}: frontmatter is not a mapping")
    return data


def _stringify_last_verified(value: Any) -> str:
    """Coerce a frontmatter ``last_verified`` value to an ISO string.

    PyYAML auto-parses ``YYYY-MM-DD`` as ``datetime.date``; we want
    the JSON output to be the original string form.
    """
    if isinstance(value, _dt.date):
        return value.isoformat()
    if value is None:
        return ""
    return str(value)


# ---------------------------------------------------------------------------
# Path normalization


def _normalize_path(raw: str, repo_root: Path) -> str:
    """Normalize a path string for comparison with ``source_to_docs`` keys.

    Review-fix #01 M2: covers a list of malformations that agents and
    automation realistically produce — Windows backslashes, leading
    ``./``, absolute paths from ``$PWD`` expansion, trailing slashes,
    stray whitespace.

    - Backslashes → forward slashes.
    - Strip leading ``./`` (any number of times).
    - If absolute, attempt to relativize against ``repo_root``; if the
      path lives outside the repo, leave it absolute (the caller will
      then see no match in ``source_to_docs``, which is correct —
      drift detection only fires for in-tree paths).
    - Strip trailing ``/``.
    """
    s = raw.strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]

    # Detect absolute paths. POSIX: leading ``/``. Windows-style drive
    # letters (``C:/...``) are not used in this repo but we tolerate
    # them for forward compatibility.
    is_absolute = s.startswith("/") or (len(s) >= 2 and s[1] == ":")
    if is_absolute:
        try:
            s = Path(s).resolve().relative_to(repo_root).as_posix()
        except ValueError, OSError:
            # Outside ``repo_root`` (or unresolvable): leave the
            # absolute string alone. No tracked source could ever match.
            pass

    while s.endswith("/") and len(s) > 1:
        s = s[:-1]
    return s


# ---------------------------------------------------------------------------
# Doc-tree scan


def _tracked(entry: str, classes: targets.Classes) -> bool:
    """A ``covers:`` entry is drift-tracked when ``classes`` gives it ``product``, outside the code docs."""
    return classes.classify(entry) == "product" and not entry.startswith(targets.CODE_DOCS_ROOT)


def _scan_docs(
    repo_root: Path,
    classes: targets.Classes,
) -> tuple[
    dict[str, list[Path]],  # source-path -> [doc paths]
    list[Path],  # malformed docs
    list[tuple[Path, str]],  # missing covers: (doc, source_path)
    dict[Path, str],  # doc -> last_verified
]:
    """Walk the code-docs root and return the index + malformed/missing buckets."""
    docs_root = repo_root / targets.CODE_DOCS_ROOT
    source_to_docs: dict[str, list[Path]] = {}
    malformed: list[Path] = []
    missing: list[tuple[Path, str]] = []
    last_verified: dict[Path, str] = {}

    if not docs_root.exists():
        return source_to_docs, malformed, missing, last_verified

    for doc_path in sorted(docs_root.rglob("*.md")):
        # Skip symlinks. ``rglob`` follows them by default; a self-
        # referential symlink would hang the scan, and a symlink into
        # another tree would duplicate reports (review-fix #01 N9).
        if doc_path.is_symlink():
            continue
        try:
            fm = _parse_frontmatter(doc_path)
        except (ValueError, yaml.YAMLError) as exc:
            print(f"warning: {doc_path}: {exc}", file=sys.stderr)
            malformed.append(doc_path)
            continue

        if fm is None:
            continue

        last_verified[doc_path] = _stringify_last_verified(fm.get("last_verified"))

        if "covers" not in fm:
            # Index / glossary / persona docs that don't anchor to a
            # specific source file. They live happily inside the
            # code-docs tree without being drift-tracked.
            continue

        covers = fm["covers"]
        # Review-fix #01 N10: surface a clearer message when the
        # ``covers:`` key parses to ``None`` (the author wrote
        # ``covers:`` with no value).
        if covers is None:
            print(
                f"warning: {doc_path}: 'covers:' has no value — either omit the key or write 'covers: []'.",
                file=sys.stderr,
            )
            malformed.append(doc_path)
            continue
        if not isinstance(covers, list):
            print(
                f"warning: {doc_path}: 'covers' must be a list, got {type(covers).__name__}",
                file=sys.stderr,
            )
            malformed.append(doc_path)
            continue

        # De-duplicate while preserving first-occurrence order
        # (review-fix #01 S7). A typo / paste error in a ``covers:``
        # list shouldn't double-report drift in the JSON output.
        deduped: list[Any] = list(dict.fromkeys(covers))
        for entry in deduped:
            if not isinstance(entry, str):
                print(
                    f"warning: {doc_path}: 'covers' entry must be a string, got {type(entry).__name__}",
                    file=sys.stderr,
                )
                malformed.append(doc_path)
                break

            # Review-fix #01 N7: strip stray whitespace so a YAML
            # quoted-string indent doesn't silently demote a
            # ``covers:`` entry to "off-tree".
            entry = entry.strip()

            if not _tracked(entry, classes):
                # An entry outside the product, or another code doc: warn,
                # don't flag as an error nor add it to the drift index, so a
                # doc may name an out-of-scope path (a workflow doc).
                print(
                    f"warning: {doc_path}: covers entry {entry!r} is not a product file outside "
                    f"'{targets.CODE_DOCS_ROOT}'; ignored (not drift-tracked)",
                    file=sys.stderr,
                )
                continue

            full = repo_root / entry
            if not full.exists():
                missing.append((doc_path, entry))
                continue

            # Review-fix #01 N8: directory entries don't cascade.
            # Reject them explicitly so the author writes a file
            # path (or a glob, when we support that).
            if full.is_dir():
                print(
                    f"warning: {doc_path}: covers entry {entry!r} is a directory; "
                    "use a file path (directory entries don't cascade).",
                    file=sys.stderr,
                )
                malformed.append(doc_path)
                break

            source_to_docs.setdefault(entry, []).append(doc_path)

    return source_to_docs, malformed, missing, last_verified


# ---------------------------------------------------------------------------
# Modified-path source (staged diff or --paths override)


def _git_staged_paths(repo_root: Path) -> list[str]:
    """Return the staged file paths via ``git diff --cached``.

    On non-zero exit (e.g., not a git repo), missing ``git`` binary
    (review-fix #01 M1), or hung index lock (review-fix #01 S4), log
    to stderr and return an empty list. The caller treats "no
    modifications" as a clean gate, which is the right behaviour for
    a non-git environment.

    ``-c core.quotepath=false`` (review-fix #01 S8) disables git's
    default C-style escaping of non-ASCII paths so the returned
    strings match ``source_to_docs`` keys directly.
    """
    cmd = [
        "git",
        "-c",
        "core.quotepath=false",
        "diff",
        "--cached",
        "--diff-filter=ACMRD",
        "--name-only",
    ]
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=str(repo_root),
            check=False,
            timeout=GIT_TIMEOUT_S,
        )
    except FileNotFoundError:
        print(
            "warning: git binary not found on PATH; treating as no staged changes",
            file=sys.stderr,
        )
        return []
    except subprocess.TimeoutExpired:
        print(
            f"warning: git diff timeout exceeded ({GIT_TIMEOUT_S}s); treating as no staged changes",
            file=sys.stderr,
        )
        return []

    if result.returncode != 0:
        print(
            f"warning: git diff failed (exit {result.returncode}): {result.stderr.strip()}",
            file=sys.stderr,
        )
        return []
    return [line for line in result.stdout.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# The task's story and its Doc-OK lines


def _current_branch(repo_root: Path) -> str:
    """The checked-out branch, or ``""`` (detached HEAD, no git, git failure)."""
    try:
        result = subprocess.run(
            ["git", "branch", "--show-current"],
            capture_output=True,
            text=True,
            cwd=str(repo_root),
            check=False,
            timeout=GIT_TIMEOUT_S,
        )
    except FileNotFoundError, subprocess.TimeoutExpired:
        return ""
    return result.stdout.strip() if result.returncode == 0 else ""


def _find_story(repo_root: Path, branch: str) -> Path | None:
    """The story of the task branch ``<prefix>_<N>``, or None: not a task branch, or no story yet."""
    names = task_names.names()
    issue = names.issue_from_branch(branch.strip())
    if issue is None:
        return None
    story = repo_root / names.story_path(issue)
    return story if story.is_file() else None


def _doc_ok_lines(story: Path, repo_root: Path) -> dict[str, str]:
    """Return ``doc path -> reason`` for every ``Doc-OK`` line of the story."""
    declared: dict[str, str] = {}
    for line in story.read_text(encoding="utf-8-sig").splitlines():
        match = DOC_OK_RE.match(line)
        if match:
            declared[_normalize_path(match.group("doc"), repo_root)] = match.group("reason").strip()
    return declared


# ---------------------------------------------------------------------------
# Drift detection


def _detect_drift(
    source_to_docs: dict[str, list[Path]],
    modified: set[str],
    repo_root: Path,
) -> dict[Path, list[str]]:
    """Return ``doc -> [stale sources]`` for every uncovered modification."""
    # Resolve modified doc paths against ``repo_root`` so we can
    # compare with the absolute paths returned by ``_scan_docs``.
    modified_docs: set[Path] = set()
    for entry in modified:
        if not entry.endswith(".md"):
            continue
        candidate = Path(entry)
        if not candidate.is_absolute():
            candidate = repo_root / candidate
        modified_docs.add(candidate.resolve())

    # Pre-resolve every doc once so the inner loop is a hash lookup
    # rather than an O(N) resolve per source (review-fix #01 S9).
    # On Windows / network filesystems, ``Path.resolve()`` is non-
    # trivial; hoisting the call here turns O(N×M) into O(N+M).
    all_docs = {doc for docs in source_to_docs.values() for doc in docs}
    resolved: dict[Path, Path] = {doc: doc.resolve() for doc in all_docs}

    stale: dict[Path, list[str]] = {}
    for source, docs in source_to_docs.items():
        if source not in modified:
            continue
        for doc in docs:
            if resolved[doc] in modified_docs:
                continue
            stale.setdefault(doc, []).append(source)
    return stale


# ---------------------------------------------------------------------------
# CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="check_doc_drift.py",
        description="Verify the code docs are in sync with their covers: source files.",
    )
    parser.add_argument(
        "--repo-root",
        default=str(DEFAULT_REPO_ROOT),
        help="Repository root (default: this script's grand-parent directory).",
    )
    parser.add_argument(
        "--paths",
        nargs="*",
        default=None,
        help=(
            "Override the staged-diff source. ``--paths`` with no "
            "arguments explicitly means 'no modifications' (clean "
            "gate). Omit the flag entirely to read modifications from "
            "``git diff --cached``. Path forms are normalized: "
            "backslashes → forward slashes, leading ``./`` stripped, "
            "absolute paths inside ``--repo-root`` relativized."
        ),
    )
    parser.add_argument(
        "--story",
        default=None,
        help=(
            "The task's story file, read for ``Doc-OK: <doc path> — <reason>`` "
            "lines. Default: the story of the task whose branch is --branch (<prefix>_<N>)."
        ),
    )
    parser.add_argument(
        "--branch",
        default=None,
        help="The branch to find the story from (default: the current branch).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit a machine-readable JSON report instead of text.",
    )
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()

    # A typo in ``--repo-root`` would otherwise scan nothing and pass.
    if not repo_root.is_dir():
        print(
            f"error: --repo-root does not exist or is not a directory: {repo_root}",
            file=sys.stderr,
        )
        return 2

    classes = targets.require_classes(repo_root)

    story: Path | None = None
    if args.story is not None:
        story = Path(args.story)
        if not story.is_absolute():
            story = repo_root / story
        story = story.resolve()
        if not story.is_file():
            print(f"error: --story does not exist: {story}", file=sys.stderr)
            return 2

    source_to_docs, malformed, missing, last_verified = _scan_docs(repo_root, classes)

    if args.paths is not None:
        modified = {_normalize_path(p, repo_root) for p in args.paths}
    else:
        modified = {_normalize_path(p, repo_root) for p in _git_staged_paths(repo_root)}

    def _rel(p: Path) -> str:
        # ``_scan_docs`` walks the code-docs root, so every
        # path in the report is guaranteed to be a descendant of
        # ``repo_root``. No fallback branch needed.
        return str(p.relative_to(repo_root))

    drifted = _detect_drift(source_to_docs, modified, repo_root)
    # The story only matters when a doc drifted: a clean run asks git nothing.
    if drifted and story is None:
        branch = args.branch if args.branch is not None else _current_branch(repo_root)
        # QS-521: only a branch shaped like a task's needs the project's names.
        if task_names.is_task_dir_shape(branch.strip()):
            task_names.require_names(repo_root)
            story = _find_story(repo_root, branch)
    declared_ok = _doc_ok_lines(story, repo_root) if story is not None else {}
    stale = {doc: sources for doc, sources in drifted.items() if _rel(doc) not in declared_ok}
    story_rel = _rel(story) if story is not None and story.is_relative_to(repo_root) else str(story or "")

    report: dict[str, Any] = {
        "stale_docs": [
            {
                "doc": _rel(doc),
                # Two ``covers:`` entries can differ by whitespace and
                # resolve to the same path: dedup for the report.
                "stale_sources": sorted(set(sources)),
                "last_verified": last_verified.get(doc, ""),
            }
            for doc, sources in sorted(stale.items(), key=lambda kv: _rel(kv[0]))
        ],
        "doc_ok": [
            {"doc": doc, "reason": declared_ok[doc]} for doc in sorted(_rel(d) for d in drifted) if doc in declared_ok
        ],
        "story": story_rel,
        "missing_covers": sorted(f"{_rel(doc)}::{src}" for doc, src in missing),
        "malformed_frontmatter": sorted(_rel(p) for p in malformed),
    }

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for path in report["malformed_frontmatter"]:
            print(f"malformed: {path}")
        for entry in report["missing_covers"]:
            print(f"missing covers path: {entry}")
        for item in report["doc_ok"]:
            print(f"doc-ok: {item['doc']} — {item['reason']}")
        for item in report["stale_docs"]:
            print(
                f"stale: {item['doc']} "
                f"(sources: {', '.join(item['stale_sources'])}; "
                f"last_verified={item['last_verified']})"
            )
            where = story_rel or "the task's story (found from a <prefix>_<N> task branch)"
            print(f"  either update {item['doc']} in this change set,")
            print(f"  or declare it not concerned with one line in {where}:")
            print(f"    Doc-OK: {item['doc']} — <why the doc stays true>")

    if report["malformed_frontmatter"] or report["missing_covers"]:
        return 2
    if report["stale_docs"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

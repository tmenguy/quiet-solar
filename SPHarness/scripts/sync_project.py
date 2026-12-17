#!/usr/bin/env python3
"""Put in the project what the harness needs there, and nothing else.

Claude Code reads commands and hooks in a project's ``.claude/``, GitHub
reads workflows and issue forms in its ``.github/``. Their originals are in
``SPHarness/install/``; this script copies them into the tree that holds it,
and commits nothing. Each kind has its rule (the user's page is
``SPHarness/docs/install.md``):

- **Generated files**, the slash commands and the workflow: written when
  missing or different, each with a mark that names its original. One that
  bears its mark and has no original any more is removed. A file of the same
  name without the mark is the project's: it stops the run.
- **The issue forms**: written when missing, then the project's.
- **.claude/settings.json**: the harness's part only. In ``permissions.allow``
  and ``hooks``, what names a file of ``SPHarness/scripts/`` is the harness's:
  it goes when the original has it no more. The rest of the original is added
  when missing, and never removed.
- **.gitignore**: one block, between two marker lines.

Exit 0 when done, one line for each path changed. Exit 2 on a stop, one
``error:`` line on stderr for each cause, and nothing is written. With
``--check`` nothing is ever written: exit 0 when nothing differs, 1 with one
line for each difference, 2 when a file cannot be read or used.

Usage::

    python SPHarness/scripts/sync_project.py [--check]

Standard library only, with its sibling ``utils``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

from utils import atomic_write  # type: ignore[import-not-found]

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL = REPO_ROOT / "SPHarness" / "install"
COMMAND = "python SPHarness/scripts/sync_project.py"

# The generated files and the issue forms: the directory of their originals, the names taken there, where they go.
GENERATED = (("commands", "sph-*.md", ".claude/commands"), ("workflows", "sph-*.yml", ".github/workflows"))
FORMS = ("issue-forms", "*.yml", ".github/ISSUE_TEMPLATE")
SETTINGS = ".claude/settings.json"
IGNORE = ".gitignore"
BLOCK_START, BLOCK_END = "# >>> SPHarness", "# <<< SPHarness"

# A file of the harness's scripts, which makes a permission or a hook the harness's. A pattern
# (`SPHarness/scripts/**`) names none.
_SCRIPT = re.compile(r"(?<![\w-])SPHarness/scripts/(?:[\w-]+/)*[\w-]+\.\w+")
# The indentation of a JSON object: that of its first key.
_INDENT = re.compile(r"\s*\{[ \t]*\r?\n([ \t]+)\"")

MISSING, DIFFERS, LEFT_OVER = "missing", "differs", "left over"
_DONE = {MISSING: "written", DIFFERS: "updated", LEFT_OVER: "removed"}


class Change(NamedTuple):
    """A path of the project to change, and its new text: it is :data:`MISSING`, it :data:`DIFFERS` from its original,
    or it is :data:`LEFT_OVER` by the harness, and goes."""

    state: str
    path: str
    text: str = ""


class Problem(Exception):
    """``path`` cannot be used as it is: it cannot be read, or is in no shape that can be changed."""

    def __init__(self, path: str, reason: str) -> None:
        super().__init__(f"{path}: {reason}")
        self.path = path
        self.reason = reason


class NotOurs(Problem):
    """A file of the project has the name of a generated one."""


class Plan:
    """What a run would do, and what stops it."""

    def __init__(self) -> None:
        self.changes: list[Change] = []
        self.problems: list[Problem] = []

    def add(self, step: Callable[..., Change | None], *args: Any) -> None:
        """What ``step`` finds for one path."""
        try:
            change = step(*args)
        except Problem as problem:
            self.problems.append(problem)
            return
        if change is not None:
            self.changes.append(change)


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #


def _read(root: Path, path: str, errors: str = "strict") -> str | None:
    """The text of ``path``, its line ends as they are; ``None`` when nothing is there. A link that leads nowhere is
    there, and cannot be read."""
    target = root / path
    try:
        return target.read_bytes().decode("utf-8", errors)
    except OSError as exc:
        if isinstance(exc, FileNotFoundError) and not target.is_symlink():
            return None
        raise Problem(path, f"cannot be read ({exc.strerror})") from None
    except ValueError as exc:
        raise Problem(path, f"cannot be decoded as UTF-8 ({exc})") from None


def _lines(text: str) -> str:
    """``text`` with one kind of line end: a checkout may have changed them."""
    return text.replace("\r\n", "\n")


def _original(install: Path, source: str) -> str:
    return _lines((install / source).read_text(encoding="utf-8"))


def _names(install: Path, directory: str, pattern: str) -> list[str]:
    return sorted(path.name for path in (install / directory).glob(pattern))


def written_paths(install: Path) -> list[str]:
    """Every path the harness writes in a project, relative to it."""
    copies = [
        f"{where}/{name}" for source, pattern, where in (*GENERATED, FORMS) for name in _names(install, source, pattern)
    ]
    return [*copies, SETTINGS, IGNORE]


# --------------------------------------------------------------------------- #
# The generated files and the issue forms
# --------------------------------------------------------------------------- #


def _mark(source: str) -> str:
    return f"Generated by SPHarness/scripts/sync_project.py from SPHarness/install/{source}."


_ADVICE = "Do not edit: change the original, then run it again."


def _split(text: str) -> tuple[str, str]:
    """``text`` at the place of the mark: after the frontmatter, when it opens on one, else before everything."""
    end = text.find("\n---\n", 3) if text.startswith("---\n") else -1
    return ("", text) if end == -1 else (text[: end + 5], text[end + 5 :])


def _with_mark(text: str, source: str) -> str:
    mark = f"{_mark(source)} {_ADVICE}"
    before, after = _split(text)
    return f"{before}{f'<!-- {mark} -->' if source.endswith('.md') else f'# {mark}'}\n{after}"


def _bears_mark(text: str, source: str) -> bool:
    """Whether ``text`` is a copy of ``source``: it bears that original's mark, at its place."""
    return _split(_lines(text))[1].startswith((f"<!-- {_mark(source)}", f"# {_mark(source)}"))


def _generated(root: Path, install: Path, source: str, path: str) -> Change | None:
    wanted = _with_mark(_original(install, source), source)
    text = _read(root, path)
    if text is None:
        return Change(MISSING, path, wanted)
    if not _bears_mark(text, source):
        raise NotOurs(
            path, "the harness writes a file of this name, and this one does not bear its mark: move it or delete it"
        )
    return None if _lines(text) == wanted else Change(DIFFERS, path, wanted)


def _others(root: Path, where: str, current: list[str]) -> list[str]:
    """The files of ``where`` that no original of today gives."""
    directory = root / where
    return sorted(path.name for path in directory.glob("*") if path.name not in current and path.is_file())


def _left_over(root: Path, source: str, path: str) -> Change | None:
    # A file of the project may have any encoding: it is no copy then.
    text = _read(root, path, errors="replace")
    return Change(LEFT_OVER, path) if text is not None and _bears_mark(text, source) else None


def _form(root: Path, install: Path, source: str, path: str) -> Change | None:
    """A form that is there is the project's, whatever it is."""
    return None if os.path.lexists(root / path) else Change(MISSING, path, _original(install, source))


# --------------------------------------------------------------------------- #
# .claude/settings.json
# --------------------------------------------------------------------------- #


def _object(value: Any, what: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise Problem(SETTINGS, f"{what} is not a JSON object")
    return value


def _list(value: Any, what: str) -> list[Any]:
    if not isinstance(value, list):
        raise Problem(SETTINGS, f"{what} is not a list")
    return value


def _merged_allow(current: list[Any], original: list[str]) -> list[str]:
    """The rules that are there, in their order, without the harness's old ones; then the original's missing ones."""
    if not all(isinstance(rule, str) for rule in current):
        raise Problem(SETTINGS, "permissions.allow holds an entry that is not a string")
    kept = [rule for rule in current if rule in original or not _SCRIPT.search(rule)]
    return kept + [rule for rule in original if rule not in kept]


def _checked_groups(groups: Any, event: str) -> list[dict[str, Any]]:
    """The groups of hooks of ``event``, their shape checked."""
    for group in _list(groups, f"hooks.{event}"):
        for entry in _list(
            _object(group, f"a group of hooks.{event}").get("hooks"), f"a group's hooks of hooks.{event}"
        ):
            _object(entry, f"a hook of hooks.{event}")
    return groups


def _identities(groups: list[dict[str, Any]]) -> list[tuple[Any, dict[str, Any]]]:
    """What tells the hooks of one event apart: the matcher of the group, and the whole entry."""
    return [(group.get("matcher"), entry) for group in groups for entry in group["hooks"]]


def _merged_hooks(current: dict[str, Any], original: dict[str, Any]) -> dict[str, Any]:
    """The hooks that are there without the harness's old ones, then the original's missing ones, each in a group of
    its own at the end of its event. A group or an event that a removal empties goes with it."""
    merged: dict[str, Any] = {}
    for event, groups in current.items():
        wanted = _identities(original.get(event, []))
        left = []
        for group in _checked_groups(groups, event):
            entries = [
                entry
                for entry in group["hooks"]
                if (group.get("matcher"), entry) in wanted or not _SCRIPT.search(str(entry.get("command")))
            ]
            if entries or not group["hooks"]:
                left.append({**group, "hooks": entries})
        if left or not groups:
            merged[event] = left
    for event, groups in original.items():
        there = _identities(merged.get(event, []))
        for group in groups:
            missing = [entry for entry in group["hooks"] if (group.get("matcher"), entry) not in there]
            if missing:
                merged.setdefault(event, []).append({**group, "hooks": missing})
    return merged


def _settings(root: Path, install: Path) -> Change | None:
    """The harness's part of the settings; every other key, value and entry keeps its place."""
    original = json.loads(_original(install, "claude-settings.json"))
    text = _read(root, SETTINGS)
    try:
        data = {} if text is None else json.loads(text.removeprefix("\ufeff"))
    except (ValueError, RecursionError) as exc:
        raise Problem(SETTINGS, f"not valid JSON ({exc})") from None
    current = _object(data, "the file")
    permissions = _object(current.get("permissions", {}), "permissions")
    allow = _list(permissions.get("allow", []), "permissions.allow")
    merged = {
        **current,
        "permissions": {**permissions, "allow": _merged_allow(allow, original["permissions"]["allow"])},
        "autoMemoryEnabled": original["autoMemoryEnabled"],
        "hooks": _merged_hooks(_object(current.get("hooks", {}), "hooks"), original["hooks"]),
    }
    if merged == current:
        return None
    indent = _INDENT.match(text or "")
    wanted = json.dumps(merged, indent=indent.group(1) if indent else 2, ensure_ascii=False) + "\n"
    return Change(MISSING if text is None else DIFFERS, SETTINGS, wanted)


# --------------------------------------------------------------------------- #
# .gitignore
# --------------------------------------------------------------------------- #


def _ignore(root: Path, install: Path) -> Change | None:
    """The harness's block, replaced where it is or added at the end; every other line stays as it is."""
    text = _read(root, IGNORE)
    lines = (text or "").splitlines(keepends=True)
    end_of_line = "\r\n" if "\r\n" in (text or "") else "\n"
    block = [f"{BLOCK_START}: {_mark('gitignore')} {_ADVICE}", *_original(install, "gitignore").splitlines(), BLOCK_END]
    wanted = [line + end_of_line for line in block]
    starts = [number for number, line in enumerate(lines) if line.startswith(BLOCK_START)]
    ends = [number for number, line in enumerate(lines) if line.startswith(BLOCK_END)]
    if not starts and not ends:
        if lines and not lines[-1].endswith("\n"):
            lines[-1] += end_of_line
        if lines and lines[-1].strip():
            lines.append(end_of_line)
        lines += wanted
    elif len(starts) == len(ends) == 1 and starts < ends:
        lines[starts[0] : ends[0] + 1] = wanted
    else:
        raise Problem(
            IGNORE,
            f"the harness's block must be there once, from {BLOCK_START} to {BLOCK_END}: delete what is left of it",
        )
    new = "".join(lines)
    return None if new == text else Change(MISSING if text is None else DIFFERS, IGNORE, new)


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #


def plan(root: Path, install: Path) -> Plan:
    """What to change in ``root`` for it to hold what ``install`` gives. Writes nothing."""
    found = Plan()
    for source, pattern, where in GENERATED:
        current = _names(install, source, pattern)
        for name in current:
            found.add(_generated, root, install, f"{source}/{name}", f"{where}/{name}")
        for name in _others(root, where, current):
            found.add(_left_over, root, f"{source}/{name}", f"{where}/{name}")
    source, pattern, where = FORMS
    for name in _names(install, source, pattern):
        found.add(_form, root, install, f"{source}/{name}", f"{where}/{name}")
    found.add(_settings, root, install)
    found.add(_ignore, root, install)
    return found


def _apply(root: Path, change: Change) -> None:
    """Write or remove one path; raises :class:`Problem` when the disk refuses."""
    target = root / change.path
    try:
        if change.state == LEFT_OVER:
            target.unlink()
        else:
            # A link stays: the file it leads to is written.
            atomic_write(Path(os.path.realpath(target)), change.text)
    except (OSError, ValueError) as exc:
        raise Problem(change.path, f"cannot be {_DONE[change.state]} ({exc})") from None


def _check(found: Plan) -> int:
    """``--check``: the differences, a file of the project in the place of a generated one included."""
    not_ours = [problem for problem in found.problems if isinstance(problem, NotOurs)]
    for line in [*(f"{change.state}: {change.path}" for change in found.changes), *map(str, not_ours)]:
        print(line)
    unusable = [problem for problem in found.problems if problem not in not_ours]
    for problem in unusable:
        print(f"error: {problem}", file=sys.stderr)
    if unusable:
        return 2
    if found.changes or not_ours:
        return 1
    print("nothing to change")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sync_project.py", description="Put in this project what the harness needs there, from SPHarness/install/."
    )
    parser.add_argument("--check", action="store_true", help="write nothing; exit 1 when something differs")
    args = parser.parse_args(argv)
    found = plan(REPO_ROOT, INSTALL)
    if args.check:
        return _check(found)
    for problem in found.problems:
        print(f"error: {problem}", file=sys.stderr)
    if found.problems:
        return 2
    for change in found.changes:
        try:
            _apply(REPO_ROOT, change)
        except Problem as problem:
            print(f"error: {problem}", file=sys.stderr)
            return 2
        print(f"{_DONE[change.state]}: {change.path}")
    if not found.changes:
        print("nothing to change")
    return 0


if __name__ == "__main__":
    sys.exit(main())

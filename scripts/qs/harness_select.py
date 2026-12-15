#!/usr/bin/env python3
"""The harness tests a change set calls for: nothing, all of ``tests/qs``, or some of its modules.

``verify.py --harness-tests --changed`` runs what :func:`select` returns for
the change set (``change_set.paths(untracked=True)``). The selection is
static: it reads the tree's ``scripts/qs`` and ``tests/qs`` with ``ast`` and
runs nothing.

- **Nothing** — a known change set that holds no factory or ``unknown``
  path (``targets.classify``), no code doc (``targets.CODE_DOCS_ROOT``) and
  no ``tests/__init__.py``; and a change set whose selection is empty (a
  factory Python file outside ``scripts/qs`` and ``tests/qs`` selects no
  module).
- **All of ``tests/qs``** — an unknown change set; a non-Python factory path
  or a code doc (the tests read them as text); a changed
  ``tests/__init__.py``, which every harness run imports; a selection that
  holds at least half of the ``test_*.py`` modules under ``tests/qs``.
- **Else the modules**, the union of:

  - for a changed ``scripts/qs`` module: the guards that read every script
    as text (:data:`SCRIPT_GUARD_TESTS`) and the closure
    (:func:`_closure_tests`): the scripts the module reaches, then the
    test modules that run one, or import one;
  - for a changed ``tests/qs`` module: itself when it is a test module; the
    test modules that import it, through the helpers that do, when it is a
    helper; the test modules below its directory when it is a
    ``conftest.py`` or a package's ``__init__.py``; and the guards that read
    every test module as text (:data:`HARNESS_GUARD_TESTS`);
  - for any changed ``.py`` of ``scripts/qs`` or ``tests/qs``: the ratchet
    (:data:`TRACES_TESTS`), which counts the project's traces in them as
    text.

A script loaded by a name built at run time, or by ``python -m``, is not
seen: CI runs every harness test on every PR.

Standard library only, with its siblings ``targets`` and ``gate_helpers``.
"""

from __future__ import annotations

import ast
import functools
import re
from pathlib import Path
from typing import NamedTuple

import gate_helpers  # type: ignore[import-not-found]
import targets  # type: ignore[import-not-found]

HARNESS_TESTS = gate_helpers.HARNESS_TESTS
_SCRIPTS = "scripts/qs"

# The guard that no script names the project's gate and no harness test imports it (QS-580 AC-5, AC-6): it reads
# the scripts and the harness tests as text.
_CALLER_GUARD_TESTS = f"{HARNESS_TESTS}/test_verify_project.py"
# The modules that read every script as text: the base guard, the prefix guard's scans, the main guard
# (`test_only_a_main_stops`, review F-032) and the caller guard.
SCRIPT_GUARD_TESTS = (
    f"{HARNESS_TESTS}/test_base_branch_guard.py",
    f"{HARNESS_TESTS}/test_task_names.py",
    f"{HARNESS_TESTS}/test_task_names_project.py",
    _CALLER_GUARD_TESTS,
)
# The modules that read every harness test module as text: the project-check guard, the literal guard (QS-574)
# and the caller guard.
HARNESS_GUARD_TESTS = (
    f"{HARNESS_TESTS}/test_project_check_guard.py",
    f"{HARNESS_TESTS}/test_literal_guard.py",
    _CALLER_GUARD_TESTS,
)
# The ratchet that counts the project's traces in the harness's files.
TRACES_TESTS = f"{HARNESS_TESTS}/test_project_traces_project.py"
# Every harness run imports the `tests` package, though `targets` classifies it as product.
PACKAGE_INIT = "tests/__init__.py"

NONE = "none"
ALL = "all"
MODULES = "modules"


class Selection(NamedTuple):
    """What to run: ``kind`` is :data:`NONE`, :data:`ALL` or :data:`MODULES`; ``modules`` the repository-relative
    test modules of :data:`MODULES`, sorted; ``reason`` why, one phrase."""

    kind: str
    modules: list[str]
    reason: str


def select(paths: list[str] | None, root: Path) -> Selection:
    """The harness tests the change set ``paths`` (``None``: unknown) calls for, in the tree ``root``."""
    if paths is None:
        return Selection(ALL, [], "the change set could not be computed")
    for path in paths:
        if not path.endswith(".py") and (
            targets.classify(path) == "factory" or path.startswith(targets.CODE_DOCS_ROOT)
        ):
            return Selection(ALL, [], f"{path} changed: the harness tests read it as text")
    if PACKAGE_INIT in paths:
        return Selection(ALL, [], f"{PACKAGE_INIT} changed: every harness run imports it")
    scripts = [p for p in paths if p.startswith(_SCRIPTS + "/") and p.endswith(".py")]
    tests = [p for p in paths if p.startswith(HARNESS_TESTS + "/") and p.endswith(".py")]
    candidates: list[str] = []
    if scripts:
        candidates += SCRIPT_GUARD_TESTS
        candidates += _closure_tests(scripts, root)
    if tests:
        candidates += HARNESS_GUARD_TESTS
        candidates += _changed_tests(tests, root)
    if scripts or tests:
        candidates.append(TRACES_TESTS)
    selected = sorted({c for c in candidates if (root / c).is_file()})
    if not selected:
        return Selection(NONE, [], "the change set touches nothing the harness tests read")
    directory = root / HARNESS_TESTS
    total = len(list(directory.rglob("test_*.py")))
    if 2 * len(selected) >= total:
        return Selection(ALL, [], f"{len(selected)} of {total} test modules selected: half or more")
    return Selection(MODULES, selected, "the tests of the changed harness files")


# --------------------------------------------------------------------------- #
# The modules' texts and imports
# --------------------------------------------------------------------------- #

_WORD_EDGE = r"[A-Za-z0-9_]"


def _string_constants(tree: ast.AST) -> list[str]:
    """Every string constant of ``tree`` but the docstrings (f-string pieces included)."""
    docstrings: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docstrings.add(id(first.value))
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings
    ]


def _parse(path: Path) -> ast.Module | None:
    try:
        return ast.parse(path.read_text(encoding="utf-8"))
    except OSError, SyntaxError, ValueError:
        return None


@functools.cache
def _name_pattern(name: str) -> re.Pattern[str]:
    """``name`` where no letter, digit or ``_`` touches it on either side."""
    return re.compile(rf"(?<!{_WORD_EDGE}){re.escape(name)}(?!{_WORD_EDGE})")


class _Texts(NamedTuple):
    """A module's string constants (docstrings left out), joined once, and as stripped pieces."""

    joined: str
    pieces: frozenset[str]


def _texts(tree: ast.AST) -> _Texts:
    constants = _string_constants(tree)
    return _Texts("\n".join(constants), frozenset(text.strip("/") for text in constants))


@functools.cache
def _import_pattern(rel: str) -> re.Pattern[str]:
    """The script ``rel`` (relative to ``scripts/qs``) imported by name in code held by a string (review F-002).

    ``import <module>`` and ``from <module> import …``, and for a module in a
    package, ``from <package> import …, <name>, …``. An ``__init__.py`` is its
    package.
    """
    dotted = rel.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
    forms = [rf"\bimport\s+{re.escape(dotted)}(?!\w)", rf"\bfrom\s+{re.escape(dotted)}\s+import\b"]
    if "." in dotted:
        package, name = dotted.rsplit(".", 1)
        forms.append(rf"\bfrom\s+{re.escape(package)}\s+import\s+[^\n;]*?(?<![\w.]){re.escape(name)}(?!\w)")
    return re.compile("|".join(forms))


def _names_script(texts: _Texts, rel: str, unique: bool) -> bool:
    """Whether ``texts`` name the script ``rel`` (relative to ``scripts/qs``), to run or to import it.

    By its relative path; by its basename when that basename is unique under
    ``scripts/qs``; else by its basename together with its directory's name as
    another piece (``HARNESS_SCRIPTS / "launchers" / "sessions.py"``); each at
    a word boundary. An ``__init__.py`` never matches by basename. Or by an
    import of it written in a string, which a child process runs.
    """

    def holds(name: str) -> bool:
        return name in texts.joined and _name_pattern(name).search(texts.joined) is not None

    if "import" in texts.joined and _import_pattern(rel).search(texts.joined):
        return True
    if "/" in rel and holds(rel):
        return True
    base = rel.rsplit("/", 1)[-1]
    if base == "__init__.py" or not holds(base):
        return False
    if unique or "/" not in rel:
        return True
    directory = rel.rsplit("/", 1)[0].rsplit("/", 1)[-1]
    return any(piece == directory or piece.endswith("/" + directory) for piece in texts.pieces)


def _import_targets(root: Path, module: Path, tree: ast.Module, package: str = "") -> set[Path]:
    """The files under ``root`` that ``module`` imports, at top level and in functions.

    ``package`` is the dotted name of ``root`` (``""`` for ``scripts/qs``, whose
    modules are imported by bare name; ``tests.qs`` for the tests). ``from a
    import x`` also names ``a/x.py`` when it exists, and ``a.b`` names the
    package ``a/__init__.py`` as well, which Python runs first. A relative
    import counts from ``module``'s directory, wherever that is.
    """
    found: set[Path] = set()
    prefix = package.split(".") if package else []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names = alias.name.split(".")
                if names[: len(prefix)] == prefix:
                    parts = names[len(prefix) :]
                    # `import a.b` runs `a/__init__.py` too (review F-021).
                    for depth in range(1, len(parts) + 1):
                        found.update(gate_helpers.module_files(root, parts[:depth]))
        elif isinstance(node, ast.ImportFrom):
            where = gate_helpers.import_base(node, module, root, package)
            if where is None:
                continue
            base, parts = where
            for depth in range(1, len(parts) + 1):
                found.update(gate_helpers.module_files(base, parts[:depth]))
            if not parts:
                found.update(gate_helpers.module_files(base, parts))
            for alias in node.names:
                found.update(gate_helpers.module_files(base, [*parts, alias.name]))
    return found


# --------------------------------------------------------------------------- #
# The test modules a change reaches
# --------------------------------------------------------------------------- #


class _Tests(NamedTuple):
    """The ``tests/qs`` of a tree: its Python files, and the ones that parse, with their trees."""

    directory: Path
    files: list[Path]
    trees: dict[Path, ast.Module]


def _read_tests(root: Path) -> _Tests:
    directory = root / HARNESS_TESTS
    files = sorted(directory.rglob("*.py"))
    return _Tests(directory, files, {f: tree for f in files if (tree := _parse(f)) is not None})


def _is_test(path: Path) -> bool:
    return path.name.startswith("test_")


def _carry(tests: _Tests, reached: set[Path]) -> set[Path]:
    """The test modules that ``reached`` (files of ``tests``) select.

    A test module selects itself. A ``conftest.py`` or a package's
    ``__init__.py`` selects the test modules below its directory. Any other
    helper selects the modules that import it, and passes the selection on
    through the helpers that do.
    """
    selected = {f for f in reached if _is_test(f)}
    carriers = [f for f in reached if not _is_test(f)]
    seen = set(carriers)
    imports: dict[Path, set[Path]] = {}
    if carriers:
        imports = {f: _import_targets(tests.directory, f, tree, "tests.qs") for f, tree in tests.trees.items()}
    while carriers:
        helper = carriers.pop()
        if helper.name in ("conftest.py", "__init__.py"):
            users = {f for f in tests.files if f.is_relative_to(helper.parent) and f != helper}
        else:
            users = {f for f, targets_of in imports.items() if helper in targets_of}
        for user in users:
            if _is_test(user):
                selected.add(user)
            elif user not in seen:
                seen.add(user)
                carriers.append(user)
    return selected


def _relative(root: Path, files: set[Path]) -> list[str]:
    return sorted(f.relative_to(root).as_posix() for f in files if _is_test(f))


def _changed_tests(changed: list[str], root: Path) -> list[str]:
    """The test modules that the changed ``tests/qs`` files ``changed`` select (:func:`_carry`)."""
    tests = _read_tests(root)
    return _relative(root, _carry(tests, {root / p for p in changed}))


def _closure_tests(changed: list[str], root: Path) -> list[str]:
    """The ``tests/qs`` modules that run or import a script whose closure holds a changed ``scripts/qs`` module.

    A changed module reaches itself and every script that imports it (an
    ``import`` anywhere in the file) or runs it (a string constant, not a
    docstring, that names ``<script>.py`` at a word boundary), directly or
    not. A file of ``tests/qs`` takes part when one of its string constants
    names one of those scripts, when it imports one in code a child process
    runs (a string), or when it imports one in its own code (QS-590 D2, in
    place of testmon); :func:`_carry` turns those files into test modules.
    Pure: it reads the tree under ``root``, and returns repository-relative
    paths, sorted.
    """
    scripts = root / _SCRIPTS
    prefix = _SCRIPTS + "/"
    changed_rels = sorted({p[len(prefix) :] for p in changed if p.startswith(prefix) and p.endswith(".py")})
    if not changed_rels:
        return []
    files = sorted(scripts.rglob("*.py"))
    rels = {f: f.relative_to(scripts).as_posix() for f in files}
    every_rel = {*rels.values(), *changed_rels}
    basenames: dict[str, int] = {}
    for rel in every_rel:
        base = rel.rsplit("/", 1)[-1]
        basenames[base] = basenames.get(base, 0) + 1

    def unique(rel: str) -> bool:
        return basenames.get(rel.rsplit("/", 1)[-1], 0) <= 1

    # affected_by[x] = the scripts that change when x changes
    affected_by: dict[str, set[str]] = {}
    for module, rel in rels.items():
        tree = _parse(module)
        if tree is None:
            continue
        for target in _import_targets(scripts, module, tree):
            affected_by.setdefault(rels[target], set()).add(rel)
        texts = _texts(tree)
        for other in every_rel:
            if other != rel and _names_script(texts, other, unique(other)):
                affected_by.setdefault(other, set()).add(rel)
    reached = set(changed_rels)
    todo = list(changed_rels)
    while todo:
        for nxt in affected_by.get(todo.pop(), set()) - reached:
            reached.add(nxt)
            todo.append(nxt)

    tests = _read_tests(root)
    naming: set[Path] = set()
    for f, tree in tests.trees.items():
        texts = _texts(tree)
        imported = {
            target.relative_to(scripts).as_posix()
            for target in _import_targets(scripts, f, tree)
            if target.is_relative_to(scripts)
        }
        if imported & reached or any(_names_script(texts, r, unique(r)) for r in reached):
            naming.add(f)
    return _relative(root, _carry(tests, naming))

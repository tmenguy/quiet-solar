#!/usr/bin/env python3
"""The harness tests a change set calls for: nothing, all of ``SPHarness/tests``, or some of its modules.

``verify.py --commit`` runs what :func:`select` returns for its change set
(``change_set.fetched_changes``). The selection is
static: it reads the tree's ``SPHarness/scripts`` and ``SPHarness/tests`` with ``ast`` and
runs nothing.

- **Nothing** — a known change set that holds no factory or ``unknown``
  path (``targets.Classes``), no code doc (``targets.CODE_DOCS_ROOT``) and
  no ``SPHarness/__init__.py``; and a change set whose selection is empty (a
  factory Python file outside ``SPHarness/scripts`` and ``SPHarness/tests``, or an
  ``unknown`` non-Python path, selects no module).
- **All of ``SPHarness/tests``** — an unknown change set; a non-Python factory path
  (the tests read them as text); a changed
  ``SPHarness/__init__.py``, which every harness run imports; a selection that
  holds at least half of the ``test_*.py`` modules under ``SPHarness/tests``.
- **Else the modules**, the union of:

  - for a changed code doc (a non-Python path): the modules that read the
    code docs (:data:`CODE_DOC_TESTS`);
  - for a changed ``SPHarness/scripts`` module: the guards that read every script
    as text (:data:`SCRIPT_GUARD_TESTS`) and the closure
    (:func:`_closure_tests`): the scripts the module reaches, then the
    test modules that run one, or import one;
  - for a changed ``SPHarness/tests`` module: itself when it is a test module,
    and the guards that read every test module as text
    (:data:`HARNESS_GUARD_TESTS`);
  - for any changed ``.py`` of ``SPHarness/scripts`` or ``SPHarness/tests``: the
    check of the project's traces (:data:`TRACES_TESTS`), which reads them
    as text.

  Each ``SPHarness/tests`` module so reached passes the selection on
  (:func:`_carry`): a ``conftest.py`` or a package's ``__init__.py`` to the
  test modules below its directory, any other module to the test modules
  that import it, and on through them. A module the change set deletes
  counts as imported by the modules that still import it.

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
_SCRIPTS = gate_helpers.HARNESS_CODE

# The guard that no module of the harness imports one of the project: it reads the scripts and the harness
# tests as text.
_CALLER_GUARD_TESTS = f"{HARNESS_TESTS}/test_verify_project.py"
# The check that no file of the harness cites a past task: it reads every file as text.
_CITATION_TESTS = f"{HARNESS_TESTS}/test_no_past_task.py"
# The modules that read every script as text: the base guard, the bricks' place, the prefix guard's scans, the main
# guard (`test_only_a_main_stops`), the caller guard and the check of the citations.
SCRIPT_GUARD_TESTS = (
    f"{HARNESS_TESTS}/test_base_branch_guard.py",
    f"{HARNESS_TESTS}/test_bricks.py",
    f"{HARNESS_TESTS}/test_task_names.py",
    f"{HARNESS_TESTS}/test_task_names_project.py",
    _CALLER_GUARD_TESTS,
    _CITATION_TESTS,
)
# The modules that read every harness test module as text: the project-check guard, the caller guard and the
# check of the citations.
HARNESS_GUARD_TESTS = (
    f"{HARNESS_TESTS}/test_project_check_guard.py",
    _CALLER_GUARD_TESTS,
    _CITATION_TESTS,
)
# The modules that read the project's code docs, measured by recording every file access under their root in
# a run of the harness tests. `test_project_check_guard.py` fails when a marked module that names the root, or one
# that imports it, is missing; the prompts' module names no root, and is here by hand.
CODE_DOC_TESTS = (
    f"{HARNESS_TESTS}/agents/test_prompts_match_code_project.py",
    f"{HARNESS_TESTS}/docs/test_agent_dir_links.py",
    f"{HARNESS_TESTS}/docs/test_doc_links_resolve_project.py",
)
# The check that the harness's files hold no trace of the project.
TRACES_TESTS = f"{HARNESS_TESTS}/test_project_traces_project.py"
# Every harness run imports the package that holds `SPHarness.tests`.
PACKAGE_INIT = "SPHarness/__init__.py"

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
    """The harness tests the change set ``paths`` (``None``: unknown) calls for, in the tree ``root``, whose setting
    ``paths`` classifies them: ``project_settings.SettingsError`` when it cannot be used."""
    if paths is None:
        return Selection(ALL, [], "the change set could not be computed")
    classes = targets.Classes(root)
    for path in paths:
        if not path.endswith(".py") and classes.classify(path) == "factory":
            return Selection(ALL, [], f"{path} changed: the harness tests read it as text")
    if PACKAGE_INIT in paths:
        return Selection(ALL, [], f"{PACKAGE_INIT} changed: every harness run imports it")
    scripts = [p for p in paths if p.startswith(_SCRIPTS + "/") and p.endswith(".py")]
    tests = [p for p in paths if p.startswith(HARNESS_TESTS + "/") and p.endswith(".py")]
    code_docs = any(p.startswith(targets.CODE_DOCS_ROOT) and not p.endswith(".py") for p in paths)
    candidates: list[str] = []
    reasons: list[str] = []
    if scripts:
        candidates += SCRIPT_GUARD_TESTS
        candidates += _closure_tests(scripts, root)
    if tests:
        candidates += HARNESS_GUARD_TESTS
        candidates += _changed_tests(tests, root)
    if scripts or tests:
        candidates.append(TRACES_TESTS)
        reasons.append("the tests of the changed harness files")
    if code_docs:
        candidates += CODE_DOC_TESTS
        reasons.append("the tests that read the code docs")
    selected = sorted({c for c in candidates if (root / c).is_file()})
    if not selected:
        return Selection(NONE, [], "the change set touches nothing the harness tests read")
    directory = root / HARNESS_TESTS
    total = len(list(directory.rglob("test_*.py")))
    if 2 * len(selected) >= total:
        return Selection(ALL, [], f"{len(selected)} of {total} test modules selected: half or more")
    return Selection(MODULES, selected, " and ".join(reasons))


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
    """The script ``rel`` (relative to ``SPHarness/scripts``) imported by name in code held by a string.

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
    """Whether ``texts`` name the script ``rel`` (relative to ``SPHarness/scripts``), to run or to import it.

    By its relative path; by its basename when that basename is unique under
    ``SPHarness/scripts``; else by its basename together with its directory's name as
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


def _module_files(base: Path, parts: list[str], gone: frozenset[Path]) -> list[Path]:
    """``gate_helpers.module_files``, the files of ``gone`` (deleted by the change set) counted as present."""
    found = gate_helpers.module_files(base, parts)
    if gone:
        target = base.joinpath(*parts)
        candidates = [target / "__init__.py"] if not parts else [target.with_suffix(".py"), target / "__init__.py"]
        found += [candidate for candidate in candidates if candidate in gone]
    return found


def _import_targets(
    root: Path, module: Path, tree: ast.Module, package: str = "", gone: frozenset[Path] = frozenset()
) -> set[Path]:
    """The files under ``root`` that ``module`` imports, at top level and in functions.

    ``package`` is the dotted name of ``root`` (``""`` for ``SPHarness/scripts``, whose
    modules are imported by bare name; ``SPHarness.tests`` for the tests). ``from a
    import x`` also names ``a/x.py`` when it exists, and ``a.b`` names the
    package ``a/__init__.py`` as well, which Python runs first. A relative
    import counts from ``module``'s directory, wherever that is. A file of
    ``gone``, which the change set deletes, counts as present: a module
    that still imports it is broken by the change.
    """
    found: set[Path] = set()
    prefix = package.split(".") if package else []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names = alias.name.split(".")
                if names[: len(prefix)] == prefix:
                    parts = names[len(prefix) :]
                    # `import a.b` runs `a/__init__.py` too.
                    for depth in range(1, len(parts) + 1):
                        found.update(_module_files(root, parts[:depth], gone))
        elif isinstance(node, ast.ImportFrom):
            where = gate_helpers.import_base(node, module, root, package)
            if where is None:
                continue
            base, parts = where
            for depth in range(1, len(parts) + 1):
                found.update(_module_files(base, parts[:depth], gone))
            if not parts:
                found.update(_module_files(base, parts, gone))
            for alias in node.names:
                found.update(_module_files(base, [*parts, alias.name], gone))
    return found


# --------------------------------------------------------------------------- #
# The test modules a change reaches
# --------------------------------------------------------------------------- #


class _Tests(NamedTuple):
    """The ``SPHarness/tests`` of a tree: its Python files, and the ones that parse, with their trees."""

    directory: Path
    files: list[Path]
    trees: dict[Path, ast.Module]


def _read_tests(root: Path) -> _Tests:
    directory = root / HARNESS_TESTS
    files = sorted(directory.rglob("*.py"))
    return _Tests(directory, files, {f: tree for f in files if (tree := _parse(f)) is not None})


def _is_test(path: Path) -> bool:
    return path.name.startswith("test_")


def _gone(root: Path, changed: list[str]) -> frozenset[Path]:
    """The Python files of the change set that no longer exist: the change deletes them."""
    return frozenset(root / p for p in changed if p.endswith(".py") and not (root / p).exists())


def _carry(tests: _Tests, reached: set[Path], gone: frozenset[Path] = frozenset()) -> set[Path]:
    """The test modules that ``reached`` (files of ``tests``, or of ``gone``) select.

    A test module selects itself. Each reached file passes the selection on:
    a ``conftest.py`` or a package's ``__init__.py`` to every module below
    its directory; any other file, test modules included, to
    the modules that import it, and so on through them.
    """
    selected: set[Path] = set()
    carriers = list(reached)
    seen = set(carriers)
    imports = {f: _import_targets(tests.directory, f, tree, "SPHarness.tests", gone) for f, tree in tests.trees.items()}
    while carriers:
        carrier = carriers.pop()
        if _is_test(carrier):
            selected.add(carrier)
        if carrier.name in ("conftest.py", "__init__.py"):
            users = {f for f in tests.files if f.is_relative_to(carrier.parent) and f != carrier}
        else:
            users = {f for f, targets_of in imports.items() if carrier in targets_of}
        for user in users - seen:
            seen.add(user)
            carriers.append(user)
    return selected


def _relative(root: Path, files: set[Path]) -> list[str]:
    return sorted(f.relative_to(root).as_posix() for f in files if _is_test(f))


def _changed_tests(changed: list[str], root: Path) -> list[str]:
    """The test modules that the changed ``SPHarness/tests`` files ``changed`` select (:func:`_carry`)."""
    tests = _read_tests(root)
    return _relative(root, _carry(tests, {root / p for p in changed}, _gone(root, changed)))


def _closure_tests(changed: list[str], root: Path) -> list[str]:
    """The ``SPHarness/tests`` modules that run or import a script whose closure holds a changed ``SPHarness/scripts`` module.

    A changed module reaches itself and every script that imports it (an
    ``import`` anywhere in the file) or runs it (a string constant, not a
    docstring, that names ``<script>.py`` at a word boundary), directly or
    not. A file of ``SPHarness/tests`` takes part when one of its string constants
    names one of those scripts, when it imports one in code a child process
    runs (a string), or when it imports one in its own code; :func:`_carry`
    turns those files into test modules. Pure: it reads the tree under
    ``root``, and returns repository-relative paths, sorted.
    """
    scripts = root / _SCRIPTS
    prefix = _SCRIPTS + "/"
    changed_rels = sorted({p[len(prefix) :] for p in changed if p.startswith(prefix) and p.endswith(".py")})
    if not changed_rels:
        return []
    files = sorted(scripts.rglob("*.py"))
    rels = {f: f.relative_to(scripts).as_posix() for f in files}
    gone = _gone(root, changed)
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
        for target in _import_targets(scripts, module, tree, gone=gone):
            affected_by.setdefault(target.relative_to(scripts).as_posix(), set()).add(rel)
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
            for target in _import_targets(scripts, f, tree, gone=gone)
            if target.is_relative_to(scripts)
        }
        if imported & reached or any(_names_script(texts, r, unique(r)) for r in reached):
            naming.add(f)
    return _relative(root, _carry(tests, naming, gone))

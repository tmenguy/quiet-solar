"""The guard of ``project_check``: no unmarked harness test reaches the project by a path (QS-547 D8).

A test marked ``project_check`` checks the project the harness is installed
in: the files around ``SPHarness/``. With no project there (no
``.sph/settings.json`` at the root of the tree) it is skipped. Every file of
``SPHarness/``, its docs and its ``pytest.ini`` included, is the harness's
own: a test that reads only those is not a project check.
``SPHarness/tests/_paths.py`` is the one module that computes the repository
root. Every other module under ``SPHarness/tests`` is parsed with ``ast`` and
fails on:

1. a bare ``__file__`` (an ``ast.Name``; ``mod.__file__`` and strings do not count);
2. an import of ``_paths`` in any other form than
   ``from SPHarness.tests._paths import <names>`` (a ``*`` included);
3. ``PROJECT_ROOT`` imported (under any alias) by a helper (``_*.py``,
   ``conftest.py``) or by a module not marked ``project_check``; and
   ``project_check`` set anywhere but as the module-level ``pytestmark`` of
   a test module (a helper is unmarked whatever it declares);
4. in an unmarked module, a ``_paths`` name in the subtree of a call's ``cwd=``
   or of the element after ``"-C"`` in a list or tuple literal;
5. in an unmarked module, on a ``_paths`` name itself: ``.parent`` or
   ``.parents``, ``/`` with a string literal holding ``..``,
   ``os.path.dirname(…)``, or ``Path(…)`` followed by ``.parent`` or ``.parents``;
6. in an unmarked module, the attribute ``rootpath``, ``rootdir``,
   ``invocation_params``, ``inipath`` or ``invocation_dir``, or ``.path`` /
   ``.fspath`` read on ``request``, ``node`` or ``item`` (``request.node.path``
   included): the test's own file;
7. a name imported from a ``SPHarness.tests`` module that took it from ``_paths``
   or bound it at module level to an expression using a ``_paths`` name
   (every module imports ``_paths`` directly); and an unmarked module
   importing from a marked one (imports go from a marked ``_project.py``
   sibling to its unmarked twin, never back). Imports count in their
   absolute (``SPHarness.tests.…``, ``import SPHarness.tests.<x>`` included) and relative
   (``from .x import``) forms.

The guard sees paths, not the working directory: the autouse fixture
``_working_directory_is_temporary`` of ``SPHarness/tests/conftest.py`` closes that
route (QS-557). Every test runs in a fresh empty directory from
``tmp_path_factory``, in no git repository, so a test with no explicit ``cwd``
(a subprocess, ``git`` without ``-C``) reads no checkout. The fixture has
function scope: module code, collection, and fixtures of a wider scope run in
the invocation's working directory: the root of the tree, or the copy of
``SPHarness/`` alone in the first run of ``verify.py --harness-tests``.

What it does not cover, and is written down in ``SPHarness/docs/quality-gate.md``:

- A script run as a subprocess may find the repository from its own location.
- A longer expression built from a ``_paths`` name
  (``HARNESS_SCRIPTS.resolve().parent``, ``(HARNESS_SCRIPTS / "x").parent.parent``,
  ``HARNESS_SCRIPTS / "a" / ".."``), a reassignment (``root = HARNESS_SCRIPTS``),
  ``joinpath("..")``, ``os.path.join(X, "..")``, ``Path(X, "..")``, a relative
  path read through the working directory in module code or in a fixture wider
  than a function, a ``"-C"`` passed as plain arguments to a wrapper, a root
  taken from a harness module's ``__file__`` (``Path(task_names.__file__).parents[2]``)
  or a root exported by a script (``verify.REPO_ROOT``).
"""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from SPHarness.tests._paths import (
    AGENT_TEMPLATES,
    HARNESS_PYTEST_INI,
    HARNESS_SCRIPTS,
    HARNESS_TESTS,
    WORKTREE_SETUP,
    harness_relative,
)

# The import resolver of gate_helpers serves the guard too (review F-011); it is imported at collection, before the
# autouse fixture of conftest.py puts SPHarness/scripts on sys.path (idempotent with the fixture).
sys.path.insert(0, str(HARNESS_SCRIPTS))

import gate_helpers  # type: ignore[import-not-found]  # noqa: E402
from gate_helpers import import_base as _import_base  # type: ignore[import-not-found]  # noqa: E402
from gate_helpers import module_files as _module_files  # type: ignore[import-not-found]  # noqa: E402

_PATHS_MODULE = "SPHarness.tests._paths"
_PACKAGE = "SPHarness.tests"
_ROOT_ATTRS = frozenset({"rootpath", "rootdir", "invocation_params", "inipath", "invocation_dir"})
# A test item's own file: the equivalent of `__file__` (review F-004).
_ITEM_PATH_ATTRS = frozenset({"path", "fspath"})
_ITEM_OWNERS = frozenset({"request", "node", "item"})
_PARENT_ATTRS = frozenset({"parent", "parents"})
_MARK = "project_check"


def _is_helper(path: Path) -> bool:
    return path.name.startswith("_") or path.name == "conftest.py"


def _is_mark(node: ast.AST) -> bool:
    """``pytest.mark.project_check`` (or ``mark.project_check``)."""
    return isinstance(node, ast.Attribute) and node.attr == _MARK


def _declares_mark(tree: ast.Module) -> bool:
    """The module-level ``pytestmark`` is ``project_check``, or a list or tuple that holds it."""
    for stmt in tree.body:
        targets: list[ast.expr] = []
        if isinstance(stmt, ast.Assign):
            targets, value = stmt.targets, stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets, value = [stmt.target], stmt.value
        if not any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in targets):
            continue
        if _is_mark(value) or (isinstance(value, ast.List | ast.Tuple) and any(_is_mark(e) for e in value.elts)):
            return True
    return False


def _module_pytestmark_values(tree: ast.Module) -> set[int]:
    """The ids of the nodes of a module-level ``pytestmark`` value: the one place the mark may be set."""
    found: set[int] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign | ast.AnnAssign) and stmt.value is not None:
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            if any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in targets):
                found |= {id(node) for node in ast.walk(stmt.value)}
    return found


class _Module:
    """One parsed module under the root, with what the rules read from it."""

    def __init__(self, root: Path, path: Path) -> None:
        self.path = path
        self.rel = path.relative_to(root).as_posix()
        self.tree = ast.parse(path.read_text(encoding="utf-8"))
        self.helper = _is_helper(path)
        self.marked = not self.helper and _declares_mark(self.tree)
        # local name -> the _paths name it is bound to
        self.paths_names: dict[str, str] = {}
        for node in ast.walk(self.tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module == _PATHS_MODULE:
                for alias in node.names:
                    self.paths_names[alias.asname or alias.name] = alias.name

    def exported_paths_names(self) -> set[str]:
        """The names a module importing from this one must not take: ``_paths`` names, and module-level
        names bound to an expression that uses one."""
        exported = set(self.paths_names)
        for stmt in self.tree.body:
            if isinstance(stmt, ast.Assign | ast.AnnAssign) and stmt.value is not None:
                uses = any(isinstance(n, ast.Name) and n.id in self.paths_names for n in ast.walk(stmt.value))
                if not uses:
                    continue
                targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
                for target in targets:
                    exported |= {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
        return exported


def _resolve(root: Path, module: _Module, node: ast.ImportFrom) -> Path | None:
    """The file under ``root`` that ``node`` imports from: absolute ``SPHarness.tests.<x>`` or relative."""
    where = _import_base(node, module.path, root, _PACKAGE)
    if where is None or not where[1]:
        return None
    files = _module_files(*where)
    return files[0] if files else None


def _imported_submodules(root: Path, module: _Module, node: ast.ImportFrom) -> list[Path]:
    """``from SPHarness.tests.x import y`` where ``y`` is itself a module: the files it names."""
    where = _import_base(node, module.path, root, _PACKAGE)
    if where is None:
        return []
    base, parts = where
    return [path for alias in node.names for path in _module_files(base, [*parts, alias.name])]


def _parents(tree: ast.AST) -> dict[int, ast.AST]:
    return {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}


def _is_dirname(func: ast.expr) -> bool:
    """``os.path.dirname`` or a bare ``dirname``."""
    if isinstance(func, ast.Name):
        return func.id == "dirname"
    return isinstance(func, ast.Attribute) and func.attr == "dirname"


def _is_path_call(func: ast.expr) -> bool:
    if isinstance(func, ast.Name):
        return func.id in ("Path", "PurePath")
    return isinstance(func, ast.Attribute) and func.attr in ("Path", "PurePath")


def _module_offences(root: Path, module: _Module, modules: dict[Path, _Module]) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    tree = module.tree
    names = module.paths_names
    parents = _parents(tree)
    allowed_marks = _module_pytestmark_values(tree) if not module.helper else set()

    for node in ast.walk(tree):
        # Rule 1.
        if isinstance(node, ast.Name) and node.id == "__file__":
            found.append((node.lineno, "rule 1: __file__ (import a name from SPHarness.tests._paths)"))
        # Rule 2.
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[-1] == "_paths":
                    found.append(
                        (node.lineno, "rule 2: import _paths only as from SPHarness.tests._paths import <names>")
                    )
        if isinstance(node, ast.ImportFrom):
            last = (node.module or "").split(".")[-1]
            direct = node.level == 0 and node.module == _PATHS_MODULE
            star = direct and any(alias.name == "*" for alias in node.names)
            if (last == "_paths" and not direct) or star or any(alias.name == "_paths" for alias in node.names):
                found.append((node.lineno, "rule 2: import _paths only as from SPHarness.tests._paths import <names>"))
            # Rule 3: PROJECT_ROOT.
            if direct and any(alias.name == "PROJECT_ROOT" for alias in node.names):
                if module.helper:
                    found.append((node.lineno, "rule 3: a helper imports PROJECT_ROOT"))
                elif not module.marked:
                    found.append((node.lineno, "rule 3: PROJECT_ROOT in a module not marked project_check"))
        # Rule 3: the mark only as a module-level pytestmark of a test module.
        if _is_mark(node) and id(node) not in allowed_marks:
            where = "a helper" if module.helper else "anything but the module-level pytestmark"
            found.append((node.lineno, f"rule 3: project_check set in {where}"))

        if module.marked:
            continue
        # Rule 4: cwd= and the element after "-C".
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg == "cwd" and any(
                    isinstance(n, ast.Name) and n.id in names for n in ast.walk(keyword.value)
                ):
                    found.append((keyword.value.lineno, "rule 4: a SPHarness.tests._paths name as a working directory"))
        if isinstance(node, ast.List | ast.Tuple):
            for before, after in zip(node.elts, node.elts[1:], strict=False):
                if (
                    isinstance(before, ast.Constant)
                    and before.value == "-C"
                    and any(isinstance(n, ast.Name) and n.id in names for n in ast.walk(after))
                ):
                    found.append((after.lineno, "rule 4: a SPHarness.tests._paths name after -C"))
        # Rule 5: climbing out of a _paths name.
        if isinstance(node, ast.Name) and node.id in names:
            parent = parents.get(id(node))
            climbs = False
            if isinstance(parent, ast.Attribute) and parent.attr in _PARENT_ATTRS:
                climbs = True
            elif (
                isinstance(parent, ast.BinOp)
                and isinstance(parent.op, ast.Div)
                and parent.left is node
                and isinstance(parent.right, ast.Constant)
                and isinstance(parent.right.value, str)
                and ".." in parent.right.value
            ):
                climbs = True
            elif isinstance(parent, ast.Call) and node in parent.args:
                if _is_dirname(parent.func):
                    climbs = True
                elif _is_path_call(parent.func):
                    grand = parents.get(id(parent))
                    climbs = isinstance(grand, ast.Attribute) and grand.attr in _PARENT_ATTRS
            if climbs:
                found.append((node.lineno, "rule 5: climbs out of a SPHarness.tests._paths name"))
        # Rule 6.
        if isinstance(node, ast.Attribute) and node.attr in _ROOT_ATTRS:
            found.append((node.lineno, f"rule 6: reads {node.attr}"))
        if isinstance(node, ast.Attribute) and node.attr in _ITEM_PATH_ATTRS:
            owner = node.value
            owner_name = (
                owner.id if isinstance(owner, ast.Name) else owner.attr if isinstance(owner, ast.Attribute) else ""
            )
            if owner_name in _ITEM_OWNERS:
                found.append((node.lineno, f"rule 6: reads the test's own {node.attr}"))

    # Rule 7.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            # `import SPHarness.tests.<x>`: the module itself, in its absolute form (review F-037).
            for alias in node.names:
                names = alias.name.split(".")
                if names[:2] != _PACKAGE.split(".") or names[-1] == "_paths":
                    continue
                for path in _module_files(root, names[2:]):
                    other = modules.get(path)
                    if other is not None and other is not module and other.marked and not module.marked:
                        found.append((node.lineno, f"rule 7: an unmarked module imports from {other.rel}, marked"))
            continue
        if not isinstance(node, ast.ImportFrom) or (node.level == 0 and node.module == _PATHS_MODULE):
            continue
        source = _resolve(root, module, node)
        sources = [source] if source else []
        sources += _imported_submodules(root, module, node)
        for path in sources:
            other = modules.get(path)
            if other is None or other is module or path.name == "_paths.py":
                continue
            if other.marked and not module.marked:
                found.append((node.lineno, f"rule 7: an unmarked module imports from {other.rel}, marked"))
            if path == source:
                taken = {alias.name for alias in node.names} & other.exported_paths_names()
                for name in sorted(taken):
                    found.append(
                        (
                            node.lineno,
                            f"rule 7: {name} comes from SPHarness.tests._paths through {other.rel}: import it there",
                        )
                    )
    return found


def _modules(root: Path) -> dict[Path, _Module]:
    """Every module under ``root``, parsed (``_paths.py`` excepted)."""
    paths = sorted(p for p in root.rglob("*.py") if p.name != "_paths.py" or p.parent != root)
    return {path: _Module(root, path) for path in paths}


def check(root: Path) -> list[str]:
    """Every offence of the modules under ``root`` (``_paths.py`` excepted), as ``<path>:<line>: <rule>``."""
    modules = _modules(root)
    found = []
    for path, module in modules.items():
        for line, rule in sorted(set(_module_offences(root, module, modules))):
            found.append(f"{module.rel}:{line}: {rule}")
    return found


# --------------------------------------------------------------------------- #
# AC-1 — the product conftest is not loaded
# --------------------------------------------------------------------------- #


def test_the_product_conftest_is_not_loaded(request: pytest.FixtureRequest) -> None:
    """Every conftest plugin of this run has its file under ``SPHarness/tests``: run with ``--confcutdir=SPHarness/tests``."""
    conftests = [
        Path(plugin.__file__).resolve()
        for plugin in request.config.pluginmanager.get_plugins()
        if getattr(plugin, "__file__", None) and Path(plugin.__file__).name == "conftest.py"
    ]
    assert conftests, "no conftest found: the scan is broken"
    outside = [str(path) for path in conftests if not path.is_relative_to(HARNESS_TESTS)]
    assert outside == [], (
        "the harness tests run without the product conftest: run them with "
        "python SPHarness/scripts/verify.py --quick <paths>, or one with .sph/venv/bin/python -m pytest <node id> --confcutdir=SPHarness/tests"
    )


# --------------------------------------------------------------------------- #
# AC-8 — the guard passes on the tree, and sees what it must
# --------------------------------------------------------------------------- #


def test_the_tree_passes_the_guard() -> None:
    assert check(HARNESS_TESTS) == []


def test_the_guard_reads_every_module() -> None:
    """The scan is not empty, and it reads the helpers and the subpackages."""
    rels = {path.relative_to(HARNESS_TESTS).as_posix() for path in HARNESS_TESTS.rglob("*.py")}
    assert {"conftest.py", "agents/_rendered.py", "launchers/conftest.py", "test_project_check_guard.py"} <= rels


def test_harness_relative() -> None:
    assert harness_relative(HARNESS_SCRIPTS / "x.py") == "SPHarness/scripts/x.py"
    assert harness_relative(AGENT_TEMPLATES / "a.md.j2") == "SPHarness/scripts/agent_templates/a.md.j2"
    assert harness_relative(HARNESS_TESTS / "y.py") == "SPHarness/tests/y.py"
    assert harness_relative(WORKTREE_SETUP) == "SPHarness/scripts/worktree-setup.sh"
    for outside in (Path("/elsewhere/worktree-setup.sh"), Path(f"{HARNESS_TESTS}x") / "test_x.py"):
        with pytest.raises(ValueError, match="not part of the harness"):
            harness_relative(outside)


# --------------------------------------------------------------------------- #
# A project check with no project is skipped
# --------------------------------------------------------------------------- #


@pytest.fixture
def small_harness(tmp_path: Path) -> Path:
    """The harness's scripts, pytest settings and conftest, with two test modules: one a project check."""
    root = tmp_path / "small"
    tests = root / "SPHarness" / "tests"
    shutil.copytree(HARNESS_SCRIPTS, root / "SPHarness" / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    tests.mkdir()
    (root / "SPHarness" / "__init__.py").touch()
    shutil.copy(HARNESS_PYTEST_INI, root / "SPHarness")
    for name in ("__init__.py", "_paths.py", "_sample.py", "conftest.py"):
        shutil.copy(HARNESS_TESTS / name, tests)
    (tests / "test_a_project.py").write_text(_MARKED + "def test_checked():\n    pass\n", encoding="utf-8")
    (tests / "test_a.py").write_text("def test_own():\n    pass\n", encoding="utf-8")
    return root


def _outcomes(root: Path) -> list[str]:
    """How each of the harness's tests of ``root`` ended, then the reason of each skip."""
    command = [sys.executable, "-m", "pytest", *gate_helpers.HARNESS_SETTINGS, gate_helpers.HARNESS_CONFCUTDIR, "-v"]
    result = subprocess.run(
        [*command, "-p", "no:cacheprovider", gate_helpers.HARNESS_TESTS],
        cwd=root,
        env={**os.environ, "COLUMNS": "500"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    lines = result.stdout.splitlines()
    ended = [" ".join(line.split()[:2]) for line in lines if "::" in line]
    return ended + [line.split(": ", 1)[1] for line in lines if line.startswith("SKIPPED [")]


def test_a_project_check_is_skipped_with_no_project(small_harness: Path) -> None:
    settings = small_harness.resolve() / ".sph" / "settings.json"
    assert _outcomes(small_harness) == [
        "SPHarness/tests/test_a.py::test_own PASSED",
        "SPHarness/tests/test_a_project.py::test_checked SKIPPED",
        f"no project here: {settings} does not exist",
    ]


def test_a_project_check_runs_with_a_project(small_harness: Path) -> None:
    (small_harness / ".sph").mkdir()
    (small_harness / ".sph" / "settings.json").write_text("{}\n", encoding="utf-8")
    assert _outcomes(small_harness) == [
        "SPHarness/tests/test_a.py::test_own PASSED",
        "SPHarness/tests/test_a_project.py::test_checked PASSED",
    ]


# --------------------------------------------------------------------------- #
# QS-612 — the modules that read the code docs are the ones a changed code doc selects
# --------------------------------------------------------------------------- #


def _code_doc_readers(root: Path) -> set[str]:
    """The test modules under ``root`` (a ``SPHarness/tests``) that read the code docs, repository-relative.

    Each module marked ``project_check`` that names the code-docs root in a
    string (docstrings left out), and the test modules that import it. A
    module that reaches the code docs without naming their root is not seen.
    """
    import harness_select  # type: ignore[import-not-found]
    import targets  # type: ignore[import-not-found]

    code_docs = targets.CODE_DOCS_ROOT.rstrip("/")
    modules = _modules(root)
    naming = {
        path
        for path, module in modules.items()
        if module.marked and any(code_docs in text for text in harness_select._string_constants(module.tree))
    }
    tests = harness_select._Tests(root, list(modules), {path: module.tree for path, module in modules.items()})
    readers = harness_select._carry(tests, naming)
    return {f"{harness_select.HARNESS_TESTS}/{path.relative_to(root).as_posix()}" for path in readers}


def _missing_code_doc_tests(root: Path, listed: tuple[str, ...]) -> list[str]:
    return sorted(_code_doc_readers(root) - set(listed))


def test_the_code_doc_list_holds_every_module_that_reads_them() -> None:
    """QS-612 AC-4: ``harness_select.CODE_DOC_TESTS`` is what a changed code doc runs before a commit."""
    import harness_select  # type: ignore[import-not-found]

    listed = harness_select.CODE_DOC_TESTS
    present = {harness_relative(path) for path in HARNESS_TESTS.rglob("test_*.py")}
    assert sorted(set(listed) - present) == [], "harness_select.CODE_DOC_TESTS names modules that do not exist"
    assert _code_doc_readers(HARNESS_TESTS), "no module reads the code docs: the scan is broken"
    missing = _missing_code_doc_tests(HARNESS_TESTS, listed)
    assert missing == [], f"these modules read the code docs: add them to harness_select.CODE_DOC_TESTS: {missing}"


def test_the_code_doc_rule_names_a_module_left_out(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {
            "docs/test_links.py": _MARKED + "ROOTS = ('docs/product',)\n",
            "docs/test_pages.py": _MARKED + "from SPHarness.tests.docs.test_links import ROOTS\n",
            "test_page.py": _MARKED + "PAGE = 'docs/product/index.md'\n",
            # Not readers: an unmarked module, a docstring, another directory.
            "test_sample.py": "DOC = 'docs/product/x.md'\n",
            "test_docstring.py": '"""Reads docs/product."""\n' + _MARKED,
            "test_other.py": _MARKED + "ROOT = 'docs/project'\n",
        },
    )
    readers = [f"SPHarness/tests/{name}" for name in ("docs/test_links.py", "docs/test_pages.py", "test_page.py")]
    assert _missing_code_doc_tests(root, ()) == readers
    for left_out in readers:
        listed = tuple(reader for reader in readers if reader != left_out)
        assert _missing_code_doc_tests(root, listed) == [left_out]
    assert _missing_code_doc_tests(root, tuple(readers)) == []


_MARKED = "import pytest\npytestmark = pytest.mark.project_check\n"
_IMPORTS = "from SPHarness.tests._paths import HARNESS_SCRIPTS, PROJECT_ROOT\n"
_SCRIPTS = "from SPHarness.tests._paths import HARNESS_SCRIPTS\n"

_OFFENDING = {
    "bare __file__": ("test_a.py", "x = __file__\n", "rule 1"),
    "aliased PROJECT_ROOT": ("test_a.py", "from SPHarness.tests._paths import PROJECT_ROOT as R\n", "rule 3"),
    "PROJECT_ROOT in a helper": ("_helper.py", "from SPHarness.tests._paths import PROJECT_ROOT\n", "rule 3"),
    "PROJECT_ROOT in a marked conftest": ("conftest.py", _MARKED + _IMPORTS, "rule 3"),
    "the mark as a decorator": (
        "test_a.py",
        "import pytest\n@pytest.mark.project_check\ndef test_x():\n    pass\n",
        "rule 3",
    ),
    "the mark on a class": (
        "test_a.py",
        "import pytest\n@pytest.mark.project_check\nclass TestX:\n    pass\n",
        "rule 3",
    ),
    "import SPHarness.tests._paths": ("test_a.py", "import SPHarness.tests._paths\n", "rule 2"),
    "from ._paths": ("test_a.py", "from ._paths import HARNESS_SCRIPTS\n", "rule 2"),
    "from _paths": ("test_a.py", "from _paths import HARNESS_SCRIPTS\n", "rule 2"),
    "from SPHarness.tests import _paths": ("test_a.py", "from SPHarness.tests import _paths\n", "rule 2"),
    "cwd from a _paths name": (
        "test_a.py",
        _SCRIPTS + "import subprocess\ndef f(cwd=None):\n    subprocess.run(['x'], cwd=cwd or str(HARNESS_SCRIPTS))\n",
        "rule 4",
    ),
    "-C and a _paths name": (
        "test_a.py",
        _SCRIPTS + "import subprocess\nsubprocess.run(['git', '-C', str(HARNESS_SCRIPTS), 'status'])\n",
        "rule 4",
    ),
    "parents": ("test_a.py", _SCRIPTS + "x = HARNESS_SCRIPTS.parents[1]\n", "rule 5"),
    "parent": ("test_a.py", _SCRIPTS + "x = HARNESS_SCRIPTS.parent\n", "rule 5"),
    "slash ..": ("test_a.py", _SCRIPTS + "x = HARNESS_SCRIPTS / '..'\n", "rule 5"),
    "os.path.dirname": ("test_a.py", _SCRIPTS + "import os\nx = os.path.dirname(HARNESS_SCRIPTS)\n", "rule 5"),
    "Path(...).parent": (
        "test_a.py",
        _SCRIPTS + "from pathlib import Path\nx = Path(HARNESS_SCRIPTS).parent\n",
        "rule 5",
    ),
    "a star import": ("test_a.py", "from SPHarness.tests._paths import *\nx = PROJECT_ROOT\n", "rule 2"),
    "request.path": ("test_a.py", "def test_x(request):\n    return request.path.parents[2]\n", "rule 6"),
    "request.node.path": ("test_a.py", "def test_x(request):\n    return request.node.path\n", "rule 6"),
    "request.fspath": ("test_a.py", "def test_x(request):\n    return request.fspath\n", "rule 6"),
    "inipath": ("test_a.py", "def test_x(pytestconfig):\n    return pytestconfig.inipath.parent\n", "rule 6"),
    "invocation_dir": ("test_a.py", "def test_x(request):\n    return request.config.invocation_dir\n", "rule 6"),
    "rootpath": ("test_a.py", "def test_x(request):\n    return request.config.rootpath\n", "rule 6"),
    "rootdir": ("test_a.py", "def test_x(pytestconfig):\n    return pytestconfig.rootdir\n", "rule 6"),
    "invocation_params": (
        "test_a.py",
        "def test_x(request):\n    return request.config.invocation_params.dir\n",
        "rule 6",
    ),
}


@pytest.mark.parametrize(("name", "source", "rule"), list(_OFFENDING.values()), ids=list(_OFFENDING))
def test_the_guard_sees_what_it_must(tmp_path: Path, name: str, source: str, rule: str) -> None:
    (tmp_path / name).write_text(source, encoding="utf-8")
    found = check(tmp_path)
    assert found, source
    assert all(line.startswith(f"{name}:") for line in found), found
    assert any(f": {rule}:" in line for line in found), found


def _tree(tmp_path: Path, files: dict[str, str]) -> Path:
    """A ``SPHarness/tests``-like root: ``files`` by relative path, each package with its ``__init__.py``."""
    for rel, source in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        for package in [path.parent, *path.parent.parents]:
            if package == tmp_path.parent:
                break
            (package / "__init__.py").touch()
        path.write_text(textwrap.dedent(source), encoding="utf-8")
    return tmp_path


def test_rule_7_sees_an_absolute_import_of_a_reexported_name(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {
            "agents/_rendered.py": _SCRIPTS + "X = HARNESS_SCRIPTS / 'x'\n",
            "agents/test_a.py": "from SPHarness.tests.agents._rendered import HARNESS_SCRIPTS, X\n",
        },
    )
    found = check(root)
    assert found == [
        "agents/test_a.py:1: rule 7: HARNESS_SCRIPTS comes from SPHarness.tests._paths through agents/_rendered.py: import it there",
        "agents/test_a.py:1: rule 7: X comes from SPHarness.tests._paths through agents/_rendered.py: import it there",
    ]


def test_rule_7_sees_a_relative_import_of_a_reexported_name(tmp_path: Path) -> None:
    root = _tree(
        tmp_path, {"docs/test_b.py": _SCRIPTS + "R = HARNESS_SCRIPTS\n", "docs/test_c.py": "from .test_b import R\n"}
    )
    assert check(root) == [
        "docs/test_c.py:1: rule 7: R comes from SPHarness.tests._paths through docs/test_b.py: import it there"
    ]


def test_rule_7_sees_an_unmarked_module_importing_from_a_marked_one(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {
            "test_x_project.py": _MARKED
            + "from SPHarness.tests._paths import PROJECT_ROOT\ndef read():\n    return PROJECT_ROOT\n",
            "test_x.py": "from SPHarness.tests.test_x_project import read\n",
        },
    )
    assert check(root) == ["test_x.py:1: rule 7: an unmarked module imports from test_x_project.py, marked"]


def test_rule_7_sees_a_plain_import_of_a_marked_module(tmp_path: Path) -> None:
    """Review F-037: `import SPHarness.tests.<x>` is the absolute form too."""
    root = _tree(
        tmp_path,
        {
            "test_x_project.py": _MARKED
            + "from SPHarness.tests._paths import PROJECT_ROOT\ndef read():\n    return PROJECT_ROOT\n",
            "test_x.py": "import SPHarness.tests.test_x_project as p\nx = p.read()\n",
            "agents/test_y.py": "import SPHarness.tests.test_x_project\n",
        },
    )
    assert check(root) == [
        "agents/test_y.py:1: rule 7: an unmarked module imports from test_x_project.py, marked",
        "test_x.py:1: rule 7: an unmarked module imports from test_x_project.py, marked",
    ]


def test_a_plain_import_of_an_unmarked_module_passes(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"test_a.py": "X = 1\n", "test_b.py": "import SPHarness.tests.test_a\n"})
    assert check(root) == []


def test_rule_7_sees_a_module_imported_from_its_package(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"test_x_project.py": _MARKED, "test_x.py": "from SPHarness.tests import test_x_project\n"})
    assert check(root) == ["test_x.py:1: rule 7: an unmarked module imports from test_x_project.py, marked"]


_PASSING = {
    "getattr __file__": ("test_a.py", "x = getattr(object(), '__file__', None)\n"),
    "an attribute __file__": ("test_a.py", "import os\nfrom pathlib import Path\nx = Path(os.__file__)\n"),
    "__file__ in a string": ("test_a.py", "x = '__file__'\n"),
    "a script read": ("test_a.py", _SCRIPTS + "x = (HARNESS_SCRIPTS / 'x.py').read_text()\n"),
    "a script run in tmp_path": (
        "test_a.py",
        _SCRIPTS
        + "import subprocess, sys\n"
        + "def test_x(tmp_path):\n"
        + "    subprocess.run([sys.executable, str(HARNESS_SCRIPTS / 'x.py')], cwd=tmp_path)\n",
    ),
    "a longer expression's parent": ("test_a.py", _SCRIPTS + "x = (HARNESS_SCRIPTS / 'launchers' / 'x.py').parent\n"),
    "a marked module reads the installation": (
        "test_a.py",
        _MARKED + _IMPORTS + "import subprocess\nsubprocess.run(['git', '-C', str(PROJECT_ROOT)], cwd=PROJECT_ROOT)\n",
    ),
    "the mark in a list": (
        "test_a.py",
        "import pytest\nfrom SPHarness.tests._paths import PROJECT_ROOT\n"
        + "pytestmark = [pytest.mark.real_task_names, pytest.mark.project_check]\n",
    ),
    "a path attribute of something else": (
        "test_a.py",
        "import os\ndef test_x(tmp_path):\n    return [entry.path for entry in os.scandir(tmp_path)]\n",
    ),
    "a helper using a _paths name for itself": (
        "_helper.py",
        _SCRIPTS + "import sys\nsys.path.insert(0, str(HARNESS_SCRIPTS))\n",
    ),
}


@pytest.mark.parametrize(("name", "source"), list(_PASSING.values()), ids=list(_PASSING))
def test_the_guard_lets_through_what_it_must(tmp_path: Path, name: str, source: str) -> None:
    (tmp_path / name).write_text(source, encoding="utf-8")
    assert check(tmp_path) == []


def test_a_marked_sibling_may_import_from_its_unmarked_twin(tmp_path: Path) -> None:
    root = _tree(
        tmp_path,
        {
            "test_x.py": "import re\nPATTERN = re.compile('x')\ndef helper():\n    return 1\n",
            "test_x_project.py": _MARKED + "from SPHarness.tests.test_x import PATTERN, helper\n",
            "_helper.py": _SCRIPTS + "Y = HARNESS_SCRIPTS\n",
        },
    )
    assert check(root) == []

"""The literal guard: no unmarked harness test writes the default prefix or a product term (QS-557, slice 3).

Every ``*.py`` module under ``tests/qs`` (a directory whose name starts with
``.`` or is ``__pycache__`` skipped) is read line by line. A physical line
outside an exempt region fails when it writes:

- the default prefix ``task_names.PROJECT_PREFIX`` where no ASCII letter or
  digit touches it (``TaskNames.standalone_prefix``, case-sensitive), once
  the past-task references (``TaskNames.past_task_reference``) and the
  harness's environment variables (the prefix, ``_``, an uppercase ASCII
  letter, then uppercase letters, digits or ``_``, as a whole identifier)
  are taken out of the line;
- one of the product terms of :data:`_TERMS`, as ``project_traces.term_pattern``
  matches it (any ASCII case, not touched by an ASCII letter or digit).

The exempt regions are found with ``ast``, in a test module (``test_*.py``)
only: a helper (``_*.py``, ``conftest.py``, ``__init__.py``) serves marked
and unmarked tests alike, so nothing it declares exempts it. In a test
module: the whole module when its module-level ``pytestmark`` holds
``default_prefix_values`` or ``project_check``; a function decorated with
``default_prefix_values``, from its first decorator to its last line; a
``pytest.param(…)`` whose ``marks=`` holds that mark, from its first line to
its last.

This module is marked ``default_prefix_values``: its subject is the
harness's hard-coded values, and it writes each product term once, in
:data:`_TERMS`. The default prefix is read, never written.
"""

from __future__ import annotations

import ast
import re
import textwrap
from pathlib import Path

import project_traces  # type: ignore[import-not-found]
import pytest
import task_names  # type: ignore[import-not-found]

from tests.qs._paths import HARNESS_TESTS

pytestmark = pytest.mark.default_prefix_values

# The product terms the guard flags, written once (D6): every case below is built from them.
_TERMS = ("custom_components", "quiet_solar", "homeassistant")
_MARK = "default_prefix_values"
_MODULE_MARKS = frozenset({_MARK, "project_check"})


def _is_helper(path: Path) -> bool:
    return not path.name.startswith("test_")


def _holds_mark(node: ast.expr | None, marks: frozenset[str]) -> bool:
    """``node`` is one of ``marks`` (``pytest.mark.<name>``, called or not), or a list or tuple holding one."""
    if isinstance(node, ast.List | ast.Tuple):
        return any(_holds_mark(element, marks) for element in node.elts)
    if isinstance(node, ast.Call):
        node = node.func
    return isinstance(node, ast.Attribute) and node.attr in marks


def _module_marked(tree: ast.Module) -> bool:
    """The module-level ``pytestmark`` holds ``default_prefix_values`` or ``project_check``."""
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            targets, value = stmt.targets, stmt.value
        elif isinstance(stmt, ast.AnnAssign):
            targets, value = [stmt.target], stmt.value
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in targets) and _holds_mark(value, _MODULE_MARKS):
            return True
    return False


def _is_param(func: ast.expr) -> bool:
    """``pytest.param`` (or a bare ``param``)."""
    return (isinstance(func, ast.Attribute) and func.attr == "param") or (
        isinstance(func, ast.Name) and func.id == "param"
    )


def _exempt_lines(tree: ast.Module) -> set[int]:
    """The lines of the marked functions (decorators included) and of the marked ``pytest.param`` cases."""
    marks = frozenset({_MARK})
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and any(
            _holds_mark(d, marks) for d in node.decorator_list
        ):
            first = min(d.lineno for d in node.decorator_list)
            lines.update(range(first, (node.end_lineno or node.lineno) + 1))
        elif (
            isinstance(node, ast.Call)
            and _is_param(node.func)
            and any(k.arg == "marks" and _holds_mark(k.value, marks) for k in node.keywords)
        ):
            lines.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    return lines


class _Literals:
    """The forms the guard flags in a line, for the default prefix and the product terms."""

    def __init__(self) -> None:
        names = task_names.TaskNames(task_names.PROJECT_PREFIX)
        prefix = re.escape(names.prefix)
        self.reference = names.past_task_reference()
        self.variable = re.compile(rf"(?<![A-Za-z0-9_]){prefix}_[A-Z][A-Z0-9_]*(?![A-Za-z0-9_])")
        self.standalone = names.standalone_prefix()
        self.terms = [project_traces.term_pattern(term) for term in _TERMS]

    def written(self, line: str) -> bool:
        """``line`` writes the default prefix or a product term."""
        if any(pattern.search(line) for pattern in self.terms):
            return True
        rest = self.variable.sub(" ", self.reference.sub(" ", line))
        return self.standalone.search(rest) is not None


def module_offences(source: str, *, helper: bool, literals: _Literals | None = None) -> list[tuple[int, str]]:
    """``(line, text)`` of each line of ``source`` that writes a flagged form outside an exempt region."""
    literals = literals or _Literals()
    exempt: set[int] = set()
    if not helper:
        tree = ast.parse(source)
        if _module_marked(tree):
            return []
        exempt = _exempt_lines(tree)
    return [
        (number, line.strip())
        for number, line in enumerate(source.splitlines(), 1)
        if number not in exempt and literals.written(line)
    ]


def check(root: Path) -> list[str]:
    """Every offence of the modules under ``root``, as ``<path>:<line>: <text>``."""
    literals = _Literals()
    found: list[str] = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if any(part.startswith(".") or part == "__pycache__" for part in rel.parts[:-1]):
            continue
        source = path.read_text(encoding="utf-8")
        for number, text in module_offences(source, helper=_is_helper(path), literals=literals):
            found.append(f"{rel.as_posix()}:{number}: {text}")
    return found


# --------------------------------------------------------------------------- #
# AC-2 — the tree passes the guard
# --------------------------------------------------------------------------- #


def test_the_harness_tests_write_no_default_prefix_and_no_product_term() -> None:
    assert check(HARNESS_TESTS) == []


def test_the_scan_reads_the_helpers_and_the_subpackages() -> None:
    rels = {path.relative_to(HARNESS_TESTS).as_posix() for path in HARNESS_TESTS.rglob("*.py")}
    assert {"conftest.py", "_sample.py", "launchers/conftest.py", "test_literal_guard.py"} <= rels


# --------------------------------------------------------------------------- #
# AC-1 — the forms
# --------------------------------------------------------------------------- #

_P = task_names.PROJECT_PREFIX

_FLAGGED_PREFIX = {
    "a branch": f"x = '{_P}_17'",
    "a story path": f"x = 'docs/stories/{_P}-17.story.md'",
    "a review directory": f"x = 'review_{_P}-17'",
    "an assignment": f"x = 'branch={_P}-17'",
    "the prefix quoted": f'x = "{_P}"',
    "a branch glob": f"x = '{_P}_*'",
    "a git identity": f"x = '{_P} Test'",
    "a variable the prefix does not start": f"x = 'MY_{_P}_SESSIONS_DIR'",
    "a reference in brackets": f"x = '[{_P}-17]'",
    "a variable in mixed case": f"x = '{_P}_Sessions'",
}

_ALLOWED_PREFIX = {
    "a reference at the start": f"{_P}-17 is done",
    "a reference after a space": f"x = 1  # see {_P}-17",
    "a reference after (": f"x = 1  # ({_P}-17)",
    "a reference after a quote": f"x = '{_P}-17'",
    "a reference after a backtick": f"x = 1  # `{_P}-17`",
    "a reference at the end": f"x = 1  # after {_P}-17",
    "a reference before a space": f"x = 1  # {_P}-17 did it",
    "a reference before ,": f"x = 1  # {_P}-17, then",
    "a reference before ;": f"x = 1  # {_P}-17; then",
    "a reference before )": f"x = 1  # ({_P}-17)",
    "a reference before a quote": f'x = "see {_P}-17"',
    "a reference before a backtick": f"x = 1  # `{_P}-17`",
    "a reference before : ": f"x = 1  # {_P}-17: done",
    "a reference before a dot and a space": f"x = 1  # in {_P}-17. Then",
    "a reference before a dot at the end": f"x = 1  # in {_P}-17.",
    "the sessions variable": f"x = '{_P}_SESSIONS_DIR'",
    "a fake variable": f"x = '{_P}_FAKE_GH_LOG'",
    "a class the prefix starts": f"x = {_P}DataHandler",
    "the lowercase prefix": f"x = '{_P.lower()}'",
    "the sample's branch": "x = 'SMP_17'",
}

_FLAGGED_TERMS = {
    f"{term} ({case})": text for term in _TERMS for case, text in (("lower", term), ("upper", term.upper()))
}
_ALLOWED_TERMS = {f"a word holding {term}": f"x{term}" for term in _TERMS}


@pytest.mark.parametrize(
    "line", [*_FLAGGED_PREFIX.values(), *_FLAGGED_TERMS.values()], ids=[*_FLAGGED_PREFIX, *_FLAGGED_TERMS]
)
def test_a_flagged_form_fails(line: str) -> None:
    assert module_offences(line + "\n", helper=False) == [(1, line)]


@pytest.mark.parametrize(
    "line", [*_ALLOWED_PREFIX.values(), *_ALLOWED_TERMS.values()], ids=[*_ALLOWED_PREFIX, *_ALLOWED_TERMS]
)
def test_an_allowed_form_passes(line: str) -> None:
    assert module_offences(line + "\n", helper=False) == []


# --------------------------------------------------------------------------- #
# AC-1 — the regions
# --------------------------------------------------------------------------- #

_LEAK = f"'{_P}_17'"


def _tree(tmp_path: Path, files: dict[str, str]) -> Path:
    for rel, source in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(source), encoding="utf-8")
    return tmp_path


def test_an_unmarked_function_fails(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"test_a.py": f"def test_x():\n    assert {_LEAK}\n"})
    assert check(root) == [f"test_a.py:2: assert {_LEAK}"]


def test_a_marked_function_passes_decorators_included(tmp_path: Path) -> None:
    source = f"""\
        import pytest

        @pytest.mark.parametrize("x", [{_LEAK}])
        @pytest.mark.{_MARK}
        def test_x(x):
            assert x == {_LEAK}

        def test_y():
            assert {_LEAK}
        """
    root = _tree(tmp_path, {"test_a.py": source})
    assert check(root) == [f"test_a.py:9: assert {_LEAK}"]


def test_a_marked_case_passes_and_an_unmarked_case_of_the_same_parametrize_fails(tmp_path: Path) -> None:
    source = f"""\
        import pytest

        @pytest.mark.parametrize(
            "x",
            [
                pytest.param(
                    {_LEAK},
                    marks=pytest.mark.{_MARK},
                ),
                pytest.param({_LEAK}, marks=[pytest.mark.slow, pytest.mark.{_MARK}]),
                pytest.param({_LEAK}, marks=(pytest.mark.{_MARK},)),
                pytest.param({_LEAK}, marks=pytest.mark.slow),
                {_LEAK},
            ],
        )
        def test_x(x):
            pass
        """
    root = _tree(tmp_path, {"test_a.py": source})
    assert check(root) == [
        f"test_a.py:12: pytest.param({_LEAK}, marks=pytest.mark.slow),",
        f"test_a.py:13: {_LEAK},",
    ]


@pytest.mark.parametrize(
    "value",
    [
        f"pytest.mark.{_MARK}",
        f"[pytest.mark.slow, pytest.mark.{_MARK}]",
        "pytest.mark.project_check",
        "(pytest.mark.project_check,)",
    ],
)
def test_a_marked_module_passes(tmp_path: Path, value: str) -> None:
    root = _tree(tmp_path, {"test_a.py": f"import pytest\npytestmark = {value}\nX = {_LEAK}\n"})
    assert check(root) == []


def test_a_module_marked_otherwise_fails(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"test_a.py": f"import pytest\npytestmark = pytest.mark.slow\nX = {_LEAK}\n"})
    assert check(root) == [f"test_a.py:3: X = {_LEAK}"]


@pytest.mark.parametrize("name", ["_helper.py", "conftest.py", "__init__.py", "agents/_rendered.py"])
def test_a_helper_that_declares_the_mark_is_not_exempt(tmp_path: Path, name: str) -> None:
    source = f"""\
        import pytest
        pytestmark = pytest.mark.{_MARK}

        @pytest.mark.{_MARK}
        def helper():
            return {_LEAK}
        """
    root = _tree(tmp_path, {name: source})
    assert check(root) == [f"{name}:6: return {_LEAK}"]


def test_a_helper_may_write_a_past_task_and_a_variable(tmp_path: Path) -> None:
    root = _tree(tmp_path, {"_helper.py": f"# after {_P}-17\nX = '{_P}_SESSIONS_DIR'\n"})
    assert check(root) == []


def test_hidden_and_cache_directories_are_skipped(tmp_path: Path) -> None:
    root = _tree(tmp_path, {".hidden/test_a.py": f"X = {_LEAK}\n", "__pycache__/test_b.py": f"X = {_LEAK}\n"})
    assert check(root) == []


def test_each_term_is_flagged_once_per_line(tmp_path: Path) -> None:
    """A line is one offence, whatever it holds."""
    root = _tree(tmp_path, {"test_a.py": f"X = '{_TERMS[0]}/{_TERMS[1]}', {_LEAK}\n"})
    assert check(root) == [f"test_a.py:1: X = '{_TERMS[0]}/{_TERMS[1]}', {_LEAK}"]

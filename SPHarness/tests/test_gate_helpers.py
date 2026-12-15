"""``gate_helpers``: the import resolver and pytest's failing ids, shared by a project's gate and these tests."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest


@pytest.fixture
def helpers() -> Any:
    import gate_helpers  # type: ignore[import-not-found]

    return gate_helpers


def _from(source: str) -> ast.ImportFrom:
    node = ast.parse(source).body[0]
    assert isinstance(node, ast.ImportFrom)
    return node


def test_failed_id_lines_reads_the_short_summary_only(helpers: Any) -> None:
    out = [
        "ERROR    module:file.py:12 a log record\n",
        "FAILED before the summary\n",
        "=========== short test summary info ===========\n",
        "FAILED SPHarness/tests/test_a.py::test_x - assert 1 == 2\n",
        "something else\n",
        "ERROR SPHarness/tests/test_b.py - ImportError\n",
    ]
    assert helpers.failed_id_lines(out) == [
        "FAILED SPHarness/tests/test_a.py::test_x - assert 1 == 2",
        "ERROR SPHarness/tests/test_b.py - ImportError",
    ]
    assert helpers.failed_id_lines(["FAILED x\n"]) == []


def test_import_base_of_an_absolute_import(helpers: Any, tmp_path: Path) -> None:
    module = tmp_path / "SPHarness" / "tests" / "test_x.py"
    assert helpers.import_base(_from("from SPHarness.tests.a import b"), module, tmp_path, "SPHarness.tests") == (
        tmp_path,
        ["a"],
    )
    assert helpers.import_base(_from("from other import b"), module, tmp_path, "SPHarness.tests") is None
    assert helpers.import_base(_from("from a import b"), module, tmp_path, "") == (tmp_path, ["a"])


def test_import_base_of_a_relative_import(helpers: Any, tmp_path: Path) -> None:
    module = tmp_path / "pkg" / "sub" / "mod.py"
    assert helpers.import_base(_from("from . import x"), module, tmp_path, "") == (module.parent, [])
    assert helpers.import_base(_from("from ..a.b import x"), module, tmp_path, "") == (tmp_path / "pkg", ["a", "b"])


def test_import_base_of_a_relative_import_without_a_module_outside_a_package(helpers: Any, tmp_path: Path) -> None:
    node = ast.ImportFrom(module=None, names=[ast.alias(name="x")], level=0)
    assert helpers.import_base(node, tmp_path / "m.py", tmp_path, "") is None


def test_module_files(helpers: Any, tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    (tmp_path / "mod.py").write_text("")
    assert helpers.module_files(tmp_path, ["mod"]) == [tmp_path / "mod.py"]
    assert helpers.module_files(tmp_path, ["pkg"]) == [tmp_path / "pkg" / "__init__.py"]
    assert helpers.module_files(tmp_path / "pkg", []) == [tmp_path / "pkg" / "__init__.py"]
    assert helpers.module_files(tmp_path, ["missing"]) == []

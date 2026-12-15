"""This installation's ``pytest.ini`` keeps a bare ``pytest`` off ``SPHarness/tests``, and lets the harness run through.

QS-547 D16, AC-12: ``addopts`` holds ``--ignore=SPHarness/tests``, so a bare
``pytest`` or ``pytest tests/`` from the repository root never collects the
harness tests under the product conftest. ``--ignore`` does not apply to a path
named on the command line: the gate's harness invocation, which names
``SPHarness/tests`` with ``--confcutdir=SPHarness/tests``, still collects them. Each run happens in a
scratch tree that holds a copy of this installation's ``pytest.ini`` and two
stub tests, so the harness run never collects the product suite.
"""

from __future__ import annotations

import configparser
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from SPHarness.tests._paths import PROJECT_ROOT

pytestmark = pytest.mark.project_check

_IGNORE = "--ignore=SPHarness/tests"


def _addopts() -> list[str]:
    parser = configparser.ConfigParser(inline_comment_prefixes=None, comment_prefixes=("#", ";"))
    parser.read(PROJECT_ROOT / "pytest.ini", encoding="utf-8")
    return parser["pytest"]["addopts"].split()


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    shutil.copyfile(PROJECT_ROOT / "pytest.ini", tmp_path / "pytest.ini")
    (tmp_path / "SPHarness" / "tests").mkdir(parents=True)
    (tmp_path / "tests" / "test_b.py").write_text("def test_b():\n    pass\n", encoding="utf-8")
    (tmp_path / "SPHarness" / "tests" / "test_a.py").write_text("def test_a():\n    pass\n", encoding="utf-8")
    return tmp_path


def _collect(root: Path, *args: str) -> list[str]:
    env = {key: value for key, value in os.environ.items() if key != "PYTEST_ADDOPTS"}
    result = subprocess.run(
        [sys.executable, "-m", "pytest", *args, "--collect-only", "-q", "-p", "no:cacheprovider"],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return sorted(line for line in result.stdout.splitlines() if "::" in line)


def test_the_ini_ignores_the_harness_tests() -> None:
    assert _IGNORE in _addopts()


def test_the_explicit_harness_run_collects_as_without_the_ignore(scratch: Path) -> None:
    without = " ".join(option for option in _addopts() if option != _IGNORE)
    expected = ["SPHarness/tests/test_a.py::test_a"]
    assert _collect(scratch, "SPHarness/tests", "--confcutdir=SPHarness/tests") == expected
    assert _collect(scratch, "SPHarness/tests", "--confcutdir=SPHarness/tests", "-o", f"addopts={without}") == expected


def test_a_bare_run_of_tests_collects_no_harness_test(scratch: Path) -> None:
    assert _collect(scratch, "tests/") == ["tests/test_b.py::test_b"]

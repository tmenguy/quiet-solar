"""An unmarked harness test runs in a fresh, empty, temporary working directory (QS-557 AC-1, AC-2).

The autouse fixture of ``SPHarness/tests/conftest.py`` moves every test that is not
marked ``project_check`` into its own directory from ``tmp_path_factory``,
outside any repository, so code that finds its repository from the process's
working directory reads no checkout. Module code runs before it: ``_IMPORT_CWD``
keeps the invocation's directory. The marked twin is
``SPHarness/tests/test_working_directory_project.py``.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS, harness_relative

_IMPORT_CWD = Path.cwd()


def test_the_working_directory_is_temporary_and_outside_any_repository(
    tmp_path: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
    cwd = Path.cwd().resolve()
    assert cwd.is_relative_to(tmp_path_factory.getbasetemp().resolve())
    assert cwd != tmp_path.resolve()
    assert cwd != tmp_path.resolve().parent
    assert cwd != tmp_path_factory.mktemp("another").resolve()
    assert cwd != _IMPORT_CWD.resolve()
    probe = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=False)
    assert probe.returncode != 0, probe.stdout


@pytest.mark.parametrize("case", ["first", "second"])
def test_each_test_gets_a_fresh_empty_directory(case: str) -> None:
    assert list(Path.cwd().iterdir()) == []
    Path(f"{case}.txt").write_text(case, encoding="utf-8")
    assert [p.name for p in Path.cwd().iterdir()] == [f"{case}.txt"]


def test_a_repository_relative_path_does_not_reach_the_harness() -> None:
    script = HARNESS_SCRIPTS / "task_names.py"
    assert script.is_file()
    assert not Path(harness_relative(script)).exists()

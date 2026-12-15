"""A bare ``pytest`` collects the project's tests alone, and the harness's run takes the harness's own settings.

The project's ``pytest.ini`` names ``tests`` in ``testpaths``: a bare
``pytest`` from the repository root never collects the harness's tests under
the project's settings. The harness's run names ``SPHarness/pytest.ini`` and
keeps the repository's root as pytest's root directory (QS-597 D7), so its
node ids start with ``SPHarness/tests/`` and no option of the project's
``pytest.ini`` applies. Each run happens in a scratch tree that holds a copy
of both files and two stub tests.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import gate_helpers  # type: ignore[import-not-found]
import pytest

from SPHarness.tests._paths import PROJECT_ROOT

pytestmark = pytest.mark.project_check

_HARNESS_RUN = [gate_helpers.HARNESS_TESTS, *gate_helpers.HARNESS_SETTINGS, gate_helpers.HARNESS_CONFCUTDIR]


@pytest.fixture
def scratch(tmp_path: Path) -> Path:
    for name in ("tests", "SPHarness/tests"):
        (tmp_path / name).mkdir(parents=True)
    for name in ("pytest.ini", "SPHarness/pytest.ini"):
        shutil.copyfile(PROJECT_ROOT / name, tmp_path / name)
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


def test_a_bare_run_collects_no_harness_test(scratch: Path) -> None:
    assert _collect(scratch) == ["tests/test_b.py::test_b"]


def test_the_harness_run_collects_its_tests_from_the_root(scratch: Path) -> None:
    assert _collect(scratch, *_HARNESS_RUN) == ["SPHarness/tests/test_a.py::test_a"]


def test_the_debug_command_reads_the_harness_settings(scratch: Path) -> None:
    """``<.sph/venv's python> -m pytest <node id> --confcutdir=…``, the form the hint gives: with no ``-c``, pytest
    takes ``SPHarness/pytest.ini``, the closest one — so on the project's environment, whose plugins need the
    project's options, the harness's tests do not run."""
    (scratch / "pytest.ini").write_text("[pytest]\naddopts = --no-such-option\n", encoding="utf-8")
    assert ".sph/venv/bin/python -m pytest <node id>" in gate_helpers.HARNESS_RERUN_HINT
    node = "SPHarness/tests/test_a.py::test_a"
    assert _collect(scratch, node, gate_helpers.HARNESS_CONFCUTDIR) == ["tests/test_a.py::test_a"]


def test_the_harness_run_reads_no_option_of_the_projects(scratch: Path) -> None:
    """The project's ``pytest.ini`` may name options the harness's environment does not know."""
    (scratch / "pytest.ini").write_text("[pytest]\naddopts = --no-such-option\n", encoding="utf-8")
    assert _collect(scratch, *_HARNESS_RUN) == ["SPHarness/tests/test_a.py::test_a"]

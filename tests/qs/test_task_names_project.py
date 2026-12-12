"""The prefix guard's module collects on its own, under this installation's ``pytest.ini``.

Split from ``test_task_names.py`` (QS-547 D6, D19): the nested run starts in
this installation's root and reads its ``pytest.ini``.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from tests.qs._paths import HARNESS_TESTS, PROJECT_ROOT

pytestmark = pytest.mark.project_check


def test_the_guard_module_collects_on_its_own() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "--confcutdir=tests/qs",
            str(HARNESS_TESTS / "test_task_names.py"),
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr

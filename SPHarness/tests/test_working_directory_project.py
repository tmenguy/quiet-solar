"""A harness test marked ``project_check`` keeps the invocation's working directory (QS-557 AC-1, AC-2).

The twin of ``SPHarness/tests/test_working_directory.py``: the fixture of
``SPHarness/tests/conftest.py`` leaves a marked test where pytest was started.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS, harness_relative

pytestmark = pytest.mark.project_check


def test_a_marked_test_keeps_the_invocation_directory(request: pytest.FixtureRequest) -> None:
    assert Path.cwd() == request.config.invocation_params.dir


def test_a_repository_relative_path_reaches_the_harness_from_the_root() -> None:
    assert Path(harness_relative(HARNESS_SCRIPTS / "task_names.py")).is_file()

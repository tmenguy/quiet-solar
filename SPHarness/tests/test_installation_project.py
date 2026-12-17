"""The harness is installed in the project: ``check_project.py`` finds nothing missing in its tree.

The labels are left out: they are on GitHub, which a test does not reach.
"""

from __future__ import annotations

import pytest

from SPHarness.tests._paths import PROJECT_ROOT

pytestmark = [
    pytest.mark.project_check,
    pytest.mark.real_task_names,
    pytest.mark.real_task_base,
    pytest.mark.real_paths,
]


def test_the_project_lacks_nothing() -> None:
    import check_project  # type: ignore[import-not-found]

    lines = list(check_project.installation(PROJECT_ROOT))
    assert lines
    assert [str(line) for line in lines if line.state in (check_project.MISSING, check_project.SKIPPED)] == []

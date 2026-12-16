"""No file of the pipeline holds a trace of the project.

It keeps the mark of ``test_project_traces.py``, ``real_task_names``: the check
reads the project's settings.
"""

from __future__ import annotations

import pytest

from SPHarness.tests._paths import PROJECT_ROOT
from SPHarness.tests.test_project_traces import _pt

pytestmark = [pytest.mark.real_task_names, pytest.mark.project_check]


def test_the_pipeline_holds_no_trace_of_the_project(capsys: pytest.CaptureFixture[str]) -> None:
    code = _pt().main(["--root", str(PROJECT_ROOT)])
    out, _ = capsys.readouterr()
    assert code == 0, out

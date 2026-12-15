"""The ratchet on this installation's own tree: the pipeline is within its baseline.

Split from ``test_project_traces.py`` (QS-547 D19): it checks the real
tree against ``.sph/traces-baseline.json``. It keeps that module's mark,
``real_task_names``: the check reads the real settings.
"""

from __future__ import annotations

import json

import pytest

from SPHarness.tests._paths import PROJECT_ROOT
from SPHarness.tests.test_project_traces import BASELINE, _pt

pytestmark = [pytest.mark.real_task_names, pytest.mark.project_check]


# --------------------------------------------------------------------------- #
# AC-1 — the repository is within its baseline
# --------------------------------------------------------------------------- #


def test_the_pipeline_is_within_its_baseline(capsys: pytest.CaptureFixture[str]) -> None:
    code = _pt().main([])
    out, _ = capsys.readouterr()
    assert code == 0, out
    baseline = json.loads((PROJECT_ROOT / BASELINE).read_text(encoding="utf-8"))
    assert "SPHarness/scripts/project_traces.py" not in baseline
    assert "SPHarness/tests/test_project_traces.py" not in baseline
    assert "SPHarness/tests/test_project_traces_project.py" not in baseline

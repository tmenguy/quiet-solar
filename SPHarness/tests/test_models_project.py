"""This installation's lane files match the lanes of ``models.py``.

Split by body from ``test_models.py``'s ``test_lanes_derivation_and_lane_files``
(QS-547 D21): it lists ``SPHarness/docs/lanes``.
"""

from __future__ import annotations

import pytest

from SPHarness.tests._paths import PROJECT_ROOT
from SPHarness.tests.test_models import models

pytestmark = pytest.mark.project_check


def test_only_the_diverging_lane_has_its_own_file() -> None:
    lane_files = {p.stem for p in (PROJECT_ROOT / "SPHarness" / "docs" / "lanes").glob("*.md")}
    assert lane_files == {"bug-product"}
    assert lane_files <= set(models.LANES)

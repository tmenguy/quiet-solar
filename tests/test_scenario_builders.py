"""Tests for the shared scenario builders of `tests/utils/scenario_builders.py`."""

from __future__ import annotations

import pytest

from tests.utils.scenario_builders import create_test_battery


def test_create_test_battery_applies_soc_limits() -> None:
    """The SOC limits given to the builder are the ones the battery works within (QS-595)."""
    battery = create_test_battery(capacity_wh=10000.0, min_soc_percent=20.0, max_soc_percent=90.0)

    assert battery.get_value_empty() == pytest.approx(2000.0)
    assert battery.get_value_full() == pytest.approx(9000.0)

"""Tests for home_model/battery.py."""

from __future__ import annotations

import pytest

from custom_components.quiet_solar.const import (
    BATTERY_DEFAULT_EFFICIENCY_PERCENT,
    BATTERY_GRID_CHARGE_POWER_QUANTUM_W,
    CONF_BATTERY_CAPACITY,
    CONF_BATTERY_IS_DC_COUPLED,
    CONF_BATTERY_MAX_CHARGE_PERCENT,
    CONF_BATTERY_MAX_CHARGE_POWER_VALUE,
    CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE,
    CONF_BATTERY_MIN_CHARGE_PERCENT,
    CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE,
    CONF_DEVICE_EFFICIENCY,
    CONF_IS_3P,
    CONF_MONO_PHASE,
    MAX_POWER_INFINITE,
)
from custom_components.quiet_solar.home_model.battery import Battery, coerce_finite_float


def _make_battery(**overrides):
    """Build a Battery with sensible defaults, allowing per-test overrides."""
    kwargs = {
        CONF_BATTERY_CAPACITY: 10000,
        CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 5000,
        CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
    }
    kwargs.update(overrides)
    return Battery(name="bat", **kwargs)


def test_min_discharging_power_defaults_to_zero_when_unset():
    """A battery configured without the floor key keeps floor = 0 (opt-in)."""
    battery = _make_battery()
    assert battery.min_discharging_power == 0.0


def test_min_discharging_power_from_config_key():
    """The configured floor reaches Battery.min_discharging_power."""
    battery = _make_battery(**{CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE: 300})
    assert battery.min_discharging_power == 300.0


def test_min_discharging_power_clamped_above_max():
    """A floor above max_discharging_power is capped to the max at init."""
    battery = _make_battery(
        **{
            CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 2000,
            CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE: 3000,
        }
    )
    assert battery.min_discharging_power == 2000.0


def test_min_discharging_power_negative_clamped_to_zero():
    """A negative floor (YAML/import path) is clamped to 0."""
    battery = _make_battery(**{CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE: -500})
    assert battery.min_discharging_power == 0.0


def test_min_discharging_power_integer_normalized_rounds():
    """A non-integer floor is rounded to an integer at init (probe consistency)."""
    battery = _make_battery(**{CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE: 300.7})
    assert battery.min_discharging_power == 301.0
    battery_down = _make_battery(**{CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE: 299.4})
    assert battery_down.min_discharging_power == 299.0


def test_min_discharging_power_none_tolerated():
    """A null floor (corrupt/hand-edited entry) is treated as 0, not a crash."""
    battery = _make_battery(**{CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE: None})
    assert battery.min_discharging_power == 0.0


def test_min_discharging_power_string_tolerated():
    """R6: a string floor (corrupt entry) is coerced to float, not a crash."""
    battery = _make_battery(**{CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE: "300"})
    assert battery.min_discharging_power == 300.0
    garbage = _make_battery(**{CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE: "not-a-number"})
    assert garbage.min_discharging_power == 0.0


def test_max_discharging_power_null_tolerated():
    """R6: a null max discharge power (corrupt entry) falls back to the default."""
    battery = _make_battery(**{CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: None})
    assert battery.max_discharging_power == 1500.0
    # the floor still clamps against the fallback max
    floored = _make_battery(
        **{CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: None, CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE: 5000}
    )
    assert floored.min_discharging_power == 1500.0


def test_negative_max_discharge_does_not_produce_negative_floor():
    """T6(a): a corrupt negative max discharge is clamped to 0, so the floor is not negative."""
    battery = _make_battery(**{CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: -100})
    assert battery.max_discharging_power == 0.0
    assert battery.min_discharging_power == 0.0


def test_nan_floor_rejected():
    """T6(b): a 'nan' floor coerces but is non-finite → rejected to the default 0 (no NaN poison)."""
    battery = _make_battery(**{CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE: "nan"})
    assert battery.min_discharging_power == 0.0
    inf_max = _make_battery(**{CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: "inf"})
    assert inf_max.max_discharging_power == 1500.0


def test_corrupt_charge_max_coerced():
    """T6(c): a null / non-numeric max charging power falls back to the default, no crash."""
    battery = _make_battery(**{CONF_BATTERY_MAX_CHARGE_POWER_VALUE: None})
    assert battery.max_charging_power == 1500.0
    garbage = _make_battery(**{CONF_BATTERY_MAX_CHARGE_POWER_VALUE: "oops"})
    assert garbage.max_charging_power == 1500.0


def test_boolean_entry_rejected():
    """X7: a boolean is float()-able (True == 1.0) but is corrupt config — it
    must fall back to the default, not silently become 1 W / 1 %."""
    assert coerce_finite_float(True, 5.0) == 5.0
    assert coerce_finite_float(False, None) is None
    battery = _make_battery(**{CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: True})
    assert battery.max_discharging_power == 1500.0


def test_corrupt_capacity_coerced():
    """U8: a null / 'nan' capacity falls back to the default (no TypeError / NaN poison)."""
    null_cap = _make_battery(**{CONF_BATTERY_CAPACITY: None})
    assert null_cap.capacity == 7000.0
    assert null_cap.get_value_full() == 7000.0  # no crash downstream
    nan_cap = _make_battery(**{CONF_BATTERY_CAPACITY: "nan"})
    assert nan_cap.capacity == 7000.0


def test_corrupt_soc_percents_coerced():
    """U8: null / non-numeric SOC percents fall back to their defaults."""
    battery = _make_battery(**{CONF_BATTERY_MIN_CHARGE_PERCENT: None, CONF_BATTERY_MAX_CHARGE_PERCENT: "bad"})
    assert battery.min_charge_SOC_percent == 0.0
    assert battery.max_charge_SOC_percent == 100.0
    assert battery.min_soc == 0.0
    assert battery.max_soc == 1.0


def test_negative_capacity_clamped_to_zero():
    """V3: a finite-but-negative capacity is clamped to 0 (no inverted trajectories)."""
    battery = _make_battery(**{CONF_BATTERY_CAPACITY: -7000})
    assert battery.capacity == 0.0
    assert battery.get_value_full() == 0.0
    assert battery.get_value_empty() == 0.0


def test_out_of_range_soc_percents_clamped():
    """V3: SOC percents are clamped to [0, 100] and min <= max is enforced."""
    over = _make_battery(**{CONF_BATTERY_MAX_CHARGE_PERCENT: 150})
    assert over.max_charge_SOC_percent == 100.0
    inverted = _make_battery(**{CONF_BATTERY_MIN_CHARGE_PERCENT: 80, CONF_BATTERY_MAX_CHARGE_PERCENT: 40})
    assert inverted.min_charge_SOC_percent <= inverted.max_charge_SOC_percent
    assert inverted.min_soc <= inverted.max_soc


def test_floor_reclamped_after_round_with_fractional_max():
    """V4: rounding a floor==max never pushes min_discharging_power above a fractional max."""
    battery = _make_battery(
        **{CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 1499.5, CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE: 2000}
    )
    # floor clamped to 1499.5, round -> 1500, re-clamped back to 1499.5 (<= max)
    assert battery.min_discharging_power <= battery.max_discharging_power
    assert battery.min_discharging_power == pytest.approx(1499.5)


def test_charge_from_grid_base_property():
    """Base Battery.charge_from_grid always returns False."""
    battery = Battery(
        name="bat",
        **{
            CONF_BATTERY_CAPACITY: 10000,
            CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 5000,
            CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
        },
    )
    assert battery.charge_from_grid is False


def test_get_charger_power_charge_from_excess_solar_and_soc_clamp():
    """Test charging from excess solar; SOC clamp limits near-full battery."""
    battery = Battery(
        name="Battery",
        device_type="battery",
        **{
            CONF_BATTERY_CAPACITY: 10000,
            CONF_DEVICE_EFFICIENCY: 100,
            CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 3000,
            CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 3000,
        },
    )
    battery._current_charge_value = 9000

    # available_power=-1000 means 1000 W excess solar; only 1000 Wh room left
    charging_power, ac_flow, possible_discharge = battery.get_charger_power(
        available_power=-1000.0,
        clamped_over_dc_power=0.0,
        max_inverter_dc_to_ac_power=None,
        duration_s=3600,
        current_charge=battery.current_charge,
    )

    assert charging_power == 1000.0
    assert ac_flow == 1000.0  # all AC in, no AC out
    assert possible_discharge == 3000.0  # plenty of energy to discharge

    # Full battery: no more charging possible
    battery._current_charge_value = battery.get_value_full()
    charging_power, ac_flow, _ = battery.get_charger_power(
        available_power=-2000.0,
        clamped_over_dc_power=0.0,
        max_inverter_dc_to_ac_power=None,
        duration_s=3600,
        current_charge=battery.current_charge,
    )
    assert charging_power == 0.0
    assert ac_flow == 0.0


def test_get_charger_power_discharge_clamps_to_inverter():
    """Test discharge power clamped by inverter AC limit."""
    battery = Battery(
        name="Battery",
        device_type="battery",
        **{
            CONF_BATTERY_CAPACITY: 10000,
            CONF_DEVICE_EFFICIENCY: 100,
            CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 4000,
            CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 4000,
        },
    )
    battery._current_charge_value = 8000

    # available_power=3000 means 3000 W deficit; inverter caps AC output at 2000
    charging_power, ac_flow, possible_discharge = battery.get_charger_power(
        available_power=3000.0,
        clamped_over_dc_power=0.0,
        max_inverter_dc_to_ac_power=2000.0,
        duration_s=3600,
        current_charge=battery.current_charge,
    )

    assert charging_power == -2000.0  # negative = discharging
    assert ac_flow == -2000.0  # AC out
    assert possible_discharge == 4000.0


def test_battery_current_possible_max_discharge_power():
    """Test max discharge power with missing and empty charge values."""
    battery = Battery(
        name="Battery",
        device_type="battery",
        **{
            CONF_BATTERY_CAPACITY: 10000,
            CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 4000,
            CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 4000,
        },
    )

    battery._current_charge_value = None
    assert battery.battery_get_current_possible_max_discharge_power() == 4000

    battery._current_charge_value = battery.get_value_empty()
    assert battery.battery_get_current_possible_max_discharge_power() == 0.0


def test_get_charger_power_inverter_limit_and_dc_clamp():
    """Test inverter AC limit caps charging; DC-coupled path adds clamped power."""
    battery = Battery(
        name="Battery",
        device_type="battery",
        **{
            CONF_BATTERY_CAPACITY: 10000,
            CONF_DEVICE_EFFICIENCY: 100,
            CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 3000,
            CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 3000,
        },
    )

    # Inverter limit caps AC charging to 1200 W
    charging_power, ac_flow, possible_discharge = battery.get_charger_power(
        available_power=-5000.0,
        clamped_over_dc_power=0.0,
        max_inverter_dc_to_ac_power=1200.0,
        duration_s=3600,
        current_charge=None,  # defaults to 0.0
    )
    assert charging_power == 1200.0
    assert ac_flow == 1200.0
    assert possible_discharge == 0.0  # empty battery can't discharge

    # DC-coupled path: clamped_over_dc_power adds direct DC charging
    battery._current_charge_value = 5000.0
    charging_power, ac_flow, possible_discharge = battery.get_charger_power(
        available_power=0.0,  # balanced load
        clamped_over_dc_power=2000.0,
        max_inverter_dc_to_ac_power=None,
        duration_s=3600,
        current_charge=battery.current_charge,
    )
    assert charging_power == 2000.0  # all from DC path
    assert ac_flow == 0.0  # no AC flow
    assert possible_discharge == 3000.0  # mid-charge battery

    # None max_inverter uses float("inf") — no AC capping
    charging_power_uncapped, _, _ = battery.get_charger_power(
        available_power=-5000.0,
        clamped_over_dc_power=0.0,
        max_inverter_dc_to_ac_power=None,
        duration_s=3600,
        current_charge=battery.current_charge,
    )
    assert charging_power_uncapped == 3000.0  # limited by max_charging_power, not inverter


def test_charge_discharge_helpers_and_availability():
    """Test helper methods for full/empty and available energy."""
    battery = Battery(
        name="Battery",
        device_type="battery",
        **{
            CONF_BATTERY_CAPACITY: 10000,
            CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 3000,
            CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 3000,
        },
    )

    assert battery.is_value_full(None) is False
    assert battery.is_value_empty(None) is True

    battery._current_charge_value = None
    assert battery.get_available_energy() == 0.0

    battery._current_charge_value = battery.get_value_empty() + 100.0
    assert battery.get_available_energy() == 100.0


def test_get_charger_power_discharge_soc_clamp_and_unknown_charge():
    """Test discharge: empty battery blocked, unknown charge defaults to 0, full battery discharges."""
    battery = Battery(
        name="Battery",
        device_type="battery",
        **{
            CONF_BATTERY_CAPACITY: 10000,
            CONF_DEVICE_EFFICIENCY: 100,
            CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 4000,
            CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 4000,
        },
    )

    # Unknown charge (None) defaults to 0.0 => empty => can't discharge
    charging_power, ac_flow, possible_discharge = battery.get_charger_power(
        available_power=2000.0,
        clamped_over_dc_power=0.0,
        max_inverter_dc_to_ac_power=None,
        duration_s=3600,
        current_charge=None,
    )
    assert charging_power == 0.0
    assert ac_flow == 0.0
    assert possible_discharge == 0.0

    # Full battery can discharge
    charging_power, ac_flow, possible_discharge = battery.get_charger_power(
        available_power=2000.0,
        clamped_over_dc_power=0.0,
        max_inverter_dc_to_ac_power=None,
        duration_s=3600,
        current_charge=battery.get_value_full(),
    )
    assert charging_power == -2000.0  # negative = discharging
    assert ac_flow == -2000.0
    assert possible_discharge == 4000.0  # full battery, max discharge available


def test_battery_max_discharge_infinite():
    """Test max discharge power when unlimited."""
    battery = Battery(
        name="Battery",
        device_type="battery",
        **{
            CONF_BATTERY_CAPACITY: 10000,
            CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 4000,
            CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: MAX_POWER_INFINITE,
        },
    )
    battery._current_charge_value = battery.get_value_full()
    assert battery.get_max_discharging_power() is None
    assert battery.battery_get_current_possible_max_discharge_power() == MAX_POWER_INFINITE


def test_get_charger_power_dc_coupled_discharge_clamped_by_pv():
    """DC-coupled: battery discharge limited by remaining inverter capacity after PV."""
    battery = Battery(
        name="Battery",
        device_type="battery",
        **{
            CONF_BATTERY_CAPACITY: 10000,
            CONF_DEVICE_EFFICIENCY: 100,
            CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 5000,
            CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
            CONF_BATTERY_IS_DC_COUPLED: True,
        },
    )
    battery._current_charge_value = 8000

    # PV=5900, inverter=6000 → only 100W inverter headroom for battery discharge
    charging_power, ac_flow, possible_discharge = battery.get_charger_power(
        available_power=1100.0,  # ua=7000, pv=5900 → 1100 deficit
        clamped_over_dc_power=0.0,
        max_inverter_dc_to_ac_power=6000.0,
        duration_s=3600,
        current_charge=battery.current_charge,
        solar_production=5900.0,
    )
    # discharge_inverter_limit = max(0, 6000 - 5900) = 100
    # battery_ac_out = min(5000, min(1100, 100)) = 100
    assert ac_flow == -100.0
    assert charging_power == -100.0

    # AC-coupled battery: same scenario but no PV-inverter sharing
    battery_ac = Battery(
        name="Battery_AC",
        device_type="battery",
        **{
            CONF_BATTERY_CAPACITY: 10000,
            CONF_DEVICE_EFFICIENCY: 100,
            CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 5000,
            CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
            CONF_BATTERY_IS_DC_COUPLED: False,
        },
    )
    battery_ac._current_charge_value = 8000

    _, ac_flow_ac, _ = battery_ac.get_charger_power(
        available_power=1100.0,
        clamped_over_dc_power=0.0,
        max_inverter_dc_to_ac_power=6000.0,
        duration_s=3600,
        current_charge=battery_ac.current_charge,
        solar_production=5900.0,
    )
    # AC-coupled: discharge_inverter_limit = inverter_ac_limit = 6000 (no PV sharing)
    assert ac_flow_ac == -1100.0  # full 1100W discharge (limited by demand, not inverter)


def test_get_charger_power_dc_coupled_pv_saturates_inverter():
    """DC-coupled: PV exceeds inverter → zero discharge headroom."""
    battery = Battery(
        name="Battery",
        device_type="battery",
        **{
            CONF_BATTERY_CAPACITY: 10000,
            CONF_DEVICE_EFFICIENCY: 100,
            CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 5000,
            CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
            CONF_BATTERY_IS_DC_COUPLED: True,
        },
    )
    battery._current_charge_value = 8000

    # PV=15000 > inverter=12000 → discharge_inverter_limit = 0
    charging_power, ac_flow, possible_discharge = battery.get_charger_power(
        available_power=500.0,
        clamped_over_dc_power=3000.0,  # excess PV beyond inverter
        max_inverter_dc_to_ac_power=12000.0,
        duration_s=3600,
        current_charge=battery.current_charge,
        solar_production=15000.0,
    )
    # discharge_inverter_limit = max(0, 12000 - 15000) = 0
    # battery_ac_out = min(5000, min(500, 0)) = 0
    assert ac_flow >= 0.0  # no discharge, only charging from clamped DC


# ---------------------------------------------------------------------------
# QS-463 — one-way efficiency on every lossy flow of get_charger_power
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dc", "available", "clamp", "inv", "pv", "max_charge", "position", "expected"),
    [
        # surplus AC solar is stored with e; DC solar as is (D1)
        (False, -2000, 0, None, 0, 6000, None, (1900.0, 2000.0, 6000.0)),
        (True, -2000, 0, None, 0, 6000, None, (2000.0, 2000.0, 6000.0)),
        # the DC clamp is stored as is, the AC intake too on a DC battery
        (True, -500, 1000, 5000, 0, 6000, None, (1500.0, 500.0, None)),
        # delivering 950 W costs 1000 W of stored power
        (False, 950, 0, None, 0, 6000, None, (-1000.0, -950.0, 6000.0)),
        # near empty: 400 Wh left deliver 380 Wh (D3, D4)
        (False, 1000, 0, None, 0, 6000, ("empty", 400.0), (-400.0, -380.0, 380.0)),
        # near full: 760 Wh of room take 800 W external (D3 back-solve)
        (False, -2000, 0, None, 0, 6000, ("full", 760.0), (760.0, 800.0, None)),
        # max_charging_power bounds the external intake (D3)
        (False, -3000, 0, None, 0, 1500, None, (1425.0, 1500.0, None)),
        # DC discharge limited to inverter - pv, stored cost / e
        (True, 3000, 0, 5000, 4000, 6000, None, (-1000.0 / 0.95, -1000.0, None)),
        # DC near full: the room bounds stored and external alike
        (True, -2000, 0, None, 0, 6000, ("full", 300.0), (300.0, 300.0, None)),
    ],
)
def test_get_charger_power_one_way_efficiency(dc, available, clamp, inv, pv, max_charge, position, expected):
    """AC-1: losses of D1, bounds of D3 and deliverable possible discharge of D4 at e = 0.95."""
    battery = _make_battery(
        **{
            CONF_BATTERY_CAPACITY: 100000,
            CONF_BATTERY_MAX_CHARGE_POWER_VALUE: max_charge,
            CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 6000,
            CONF_BATTERY_IS_DC_COUPLED: dc,
            CONF_DEVICE_EFFICIENCY: 95,
        }
    )
    if position is None:
        current_charge = battery.get_value_full() / 2.0
    elif position[0] == "empty":
        current_charge = battery.get_value_empty() + position[1]
    else:
        current_charge = battery.get_value_full() - position[1]

    stored, consumption, possible_discharge = battery.get_charger_power(
        available_power=float(available),
        clamped_over_dc_power=float(clamp),
        max_inverter_dc_to_ac_power=inv,
        duration_s=3600.0,
        current_charge=current_charge,
        solar_production=float(pv),
    )

    expected_stored, expected_consumption, expected_possible = expected
    assert stored == pytest.approx(expected_stored)
    assert consumption == pytest.approx(expected_consumption)
    if expected_possible is not None:
        assert possible_discharge == pytest.approx(expected_possible)


@pytest.mark.parametrize(("dc", "expected_solar"), [(False, 0.9), (True, 1.0)])
def test_one_way_and_solar_charge_efficiency(dc, expected_solar):
    """QS-463: e is the one-way efficiency as a fraction; e_c is 1 on a DC battery, e on an AC one."""
    battery = _make_battery(**{CONF_BATTERY_IS_DC_COUPLED: dc, CONF_DEVICE_EFFICIENCY: 90})
    assert battery.one_way_efficiency == pytest.approx(0.9)
    assert battery.solar_charge_efficiency == pytest.approx(expected_solar)


def test_get_charger_power_room_back_solve_with_dc_clamp():
    """A clamp beyond the room fills it alone: no external intake, stored = room."""
    battery = _make_battery(
        **{
            CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 6000,
            CONF_BATTERY_IS_DC_COUPLED: True,
            CONF_DEVICE_EFFICIENCY: 95,
        }
    )
    stored, consumption, _ = battery.get_charger_power(
        available_power=-1000.0,
        clamped_over_dc_power=2000.0,
        max_inverter_dc_to_ac_power=5000.0,
        duration_s=3600.0,
        current_charge=battery.get_value_full() - 500.0,
        solar_production=7000.0,
    )
    assert stored == pytest.approx(500.0)
    assert consumption == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# QS-457 — forced charge physics, efficiency default, phase fallback
# ---------------------------------------------------------------------------


class _PhaseHome:
    """Minimal home double for the D10 phase fallback (configured flag + phase)."""

    def __init__(self, configured_3p: bool, mono_phase_index: int = 0, voltage: float = 230.0):
        self.configured_3p = configured_3p
        self.mono_phase_index = mono_phase_index
        self.voltage = voltage


_HOUSE_W = 500.0


@pytest.mark.parametrize(
    ("dc", "power", "pv", "clamp", "inv", "room_w", "expected_stored", "expected_ext", "expected_import"),
    [
        (False, 2000, 3500, 0, None, None, 1900.0, 2000.0, None),
        (False, 2000, 0, 0, None, None, 1900.0, 2000.0, None),
        (False, 6000, 8000, 0, 5000, None, 5700.0, 6000.0, None),
        (True, 2000, 3000, 0, 5000, None, 2000.0, 3000.0, _HOUSE_W),
        (True, 5000, 3000, 0, 5000, None, 4900.0, 5000.0, None),
        (True, 5000, 3000, 0, 1500, None, 4425.0, 4500.0, None),
        (True, 6000, 6000, 1000, 5000, None, 6000.0, 5000.0, _HOUSE_W),
        (False, 2000, 0, 0, None, 1000.0, 1000.0, 1000.0 / 0.95, None),
        (False, 2000, 3500, 0, None, 1000.0, 1000.0, 1000.0 / 0.95, None),
        (True, 2000, 3000, 0, 5000, 1000.0, 1000.0, 3000.0, _HOUSE_W),
    ],
)
def test_forced_charger_power(dc, power, pv, clamp, inv, room_w, expected_stored, expected_ext, expected_import):
    """CMD_FORCE_CHARGE physics for AC-coupled and DC-coupled hybrid batteries.

    QS-463 AC-2: the PV leg of an AC-coupled battery is stored with e (D1).
    """
    battery = _make_battery(
        **{
            CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 6000,
            CONF_BATTERY_IS_DC_COUPLED: dc,
            CONF_DEVICE_EFFICIENCY: 95,
        }
    )
    available = _HOUSE_W - pv + clamp
    if inv is not None:
        available = max(available, -float(inv))
    duration_s = 3600.0
    if room_w is None:
        current_charge = 0.0
    else:
        current_charge = battery.get_value_full() - room_w * duration_s / 3600.0

    stored, ext, possible_discharge = battery.get_forced_charger_power(
        power_consign=power,
        available_power=available,
        solar_production=pv,
        clamped_over_dc_power=clamp,
        max_inverter_dc_to_ac_power=inv,
        duration_s=duration_s,
        current_charge=current_charge,
    )

    assert stored == pytest.approx(expected_stored)
    assert ext == pytest.approx(expected_ext, abs=0.1)
    assert possible_discharge == 0.0
    if expected_import is not None:
        assert available + ext == pytest.approx(expected_import)


def test_forced_charger_power_unknown_charge_uses_current_charge():
    """current_charge=None falls back to the battery's own charge (0 when unknown)."""
    battery = _make_battery(**{CONF_DEVICE_EFFICIENCY: 100})
    stored, ext, _ = battery.get_forced_charger_power(
        power_consign=1000,
        available_power=500.0,
        solar_production=0.0,
        clamped_over_dc_power=0.0,
        max_inverter_dc_to_ac_power=None,
        duration_s=3600.0,
        current_charge=None,
    )
    assert stored == pytest.approx(1000.0)
    assert ext == pytest.approx(1000.0)


def test_forced_charger_power_full_battery_stores_nothing():
    """A full battery stores nothing and draws nothing on a forced slot."""
    battery = _make_battery()
    stored, ext, _ = battery.get_forced_charger_power(
        power_consign=2000,
        available_power=500.0,
        solar_production=0.0,
        clamped_over_dc_power=0.0,
        max_inverter_dc_to_ac_power=None,
        duration_s=900.0,
        current_charge=battery.get_value_full(),
    )
    assert stored == 0.0
    assert ext == 0.0


def test_default_efficiency_95():
    """AC-13: a battery configured without efficiency gets the one-way 95 % default."""
    assert _make_battery().efficiency == BATTERY_DEFAULT_EFFICIENCY_PERCENT
    assert _make_battery(**{CONF_DEVICE_EFFICIENCY: 90}).efficiency == 90.0


def test_grid_charge_quantum_default():
    """D15: the domain quantum is the grid-charge power quantum constant."""
    assert _make_battery().grid_charge_quantum_w == BATTERY_GRID_CHARGE_POWER_QUANTUM_W


@pytest.mark.parametrize(
    ("home_3p", "home_phase", "conf", "expected_3p", "expected_phase_idx"),
    [
        (True, 1, {}, True, None),
        (False, 2, {}, False, 2),
        (True, 0, {CONF_IS_3P: False, CONF_MONO_PHASE: 2}, False, 1),
        (False, 1, {CONF_IS_3P: True}, True, None),
        # F-014: single-phase battery, no phase, home now 3-phase → deterministic phase 1
        (True, 2, {CONF_IS_3P: False}, False, 0),
        # an explicit None phase is treated as absent
        (False, 2, {CONF_IS_3P: None, CONF_MONO_PHASE: None}, False, 2),
    ],
)
def test_battery_phase_runtime_fallback(home_3p, home_phase, conf, expected_3p, expected_phase_idx):
    """AC-18 / D10: missing phase keys fall back to the home; configured values win."""
    home = _PhaseHome(configured_3p=home_3p, mono_phase_index=home_phase)
    battery = _make_battery(home=home, **conf)
    assert battery.physical_3p is expected_3p
    assert battery.configured_3p is expected_3p
    if expected_phase_idx is not None:
        assert battery.mono_phase_index == expected_phase_idx


def test_battery_phase_fallback_warns_on_unset_phase_of_3p_home(caplog):
    """F-014: a single-phase battery without a phase on a 3-phase home warns and uses phase 1."""
    home = _PhaseHome(configured_3p=True, mono_phase_index=2)
    with caplog.at_level("WARNING"):
        battery = _make_battery(home=home, **{CONF_IS_3P: False})
    assert battery.mono_phase_index == 0
    assert "phase" in caplog.text


def test_battery_phase_fallback_without_home():
    """No home → the AbstractDevice defaults (single-phase) apply."""
    assert _make_battery().physical_3p is False


def test_single_phase_battery_budget():
    """AC-18: single-phase battery on phase 2 (1-based) of a 3-phase home budgets on that phase only."""
    home = _PhaseHome(configured_3p=True, mono_phase_index=0, voltage=230.0)
    battery = _make_battery(home=home, **{CONF_IS_3P: False, CONF_MONO_PHASE: 2})
    amps = battery.get_phase_amps_from_power_for_budgeting(9000.0)
    assert amps[1] == pytest.approx(39.13, abs=0.01)
    assert amps[0] == 0.0
    assert amps[2] == 0.0

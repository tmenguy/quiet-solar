"""QS-457 — off-peak grid charge of the battery (`PeriodSolver._plan_grid_charge`)."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import datetime, timedelta

import pytest
import pytz

from custom_components.quiet_solar.const import (
    CONF_BATTERY_CAPACITY,
    CONF_BATTERY_IS_DC_COUPLED,
    CONF_BATTERY_MAX_CHARGE_POWER_VALUE,
    CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE,
    CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE,
    CONF_DEVICE_EFFICIENCY,
    CONF_IS_3P,
    CONF_MONO_PHASE,
    CONSTRAINT_TYPE_FILLER_AUTO,
    CONSTRAINT_TYPE_MANDATORY_END_TIME,
    MAX_AMP_INFINITE,
)
from custom_components.quiet_solar.home_model.battery import Battery
from custom_components.quiet_solar.home_model.commands import (
    CMD_FORCE_CHARGE,
    CMD_GREEN_CHARGE_AND_DISCHARGE,
    CMD_GREEN_CHARGE_ONLY,
    LoadCommand,
    copy_command,
)
from custom_components.quiet_solar.home_model.constraints import TimeBasedSimplePowerLoadConstraint
from custom_components.quiet_solar.home_model.home_utils import add_amps, diff_amps
from custom_components.quiet_solar.home_model.load import TestLoad
from custom_components.quiet_solar.home_model.solver import PeriodSolver

HP = 0.2231 / 1000.0
HC = 0.1650 / 1000.0
Q = 50.0
E = 0.95
START = datetime(2024, 1, 15, 22, 0, tzinfo=pytz.UTC)
STEP = timedelta(minutes=15)


class _GridChargeBattery(Battery):
    """Domain battery with a settable `charge_from_grid` (the HA layer decides it in production)."""

    def __init__(self, charge_from_grid: bool = True, **kwargs):
        self._grid_charge_on = charge_from_grid
        super().__init__(**kwargs)

    @property
    def charge_from_grid(self) -> bool:
        return self._grid_charge_on


class _BudgetHome:
    """Home double owning a real per-slot amps budget (pattern: MockHome / TestDynamicGroupDouble)."""

    def __init__(self, max_amps: float = 32.0, is_3p: bool = False, voltage: float = 230.0):
        self.name = "budget_home"
        self.voltage = voltage
        self._is_3p = is_3p
        self.max_amps = [max_amps, max_amps, max_amps] if is_3p else [max_amps, 0.0, 0.0]
        self.available_amps_for_group: list[list[float]] | None = None
        self.father_device = None
        self.home = self
        self.prepare_calls = 0

    @property
    def physical_num_phases(self) -> int:
        return 3 if self._is_3p else 1

    @property
    def physical_3p(self) -> bool:
        return self._is_3p

    @property
    def configured_3p(self) -> bool:
        return self._is_3p

    @property
    def mono_phase_index(self) -> int:
        return 0

    def is_off_grid(self) -> bool:
        return False

    def get_phase_amps_from_power_for_budgeting(self, power: float) -> list[float]:
        if power == 0.0:
            return [0.0, 0.0, 0.0]
        if self._is_3p:
            p = power / 3.0 / self.voltage
            return [p, p, p]
        return [power / self.voltage, 0.0, 0.0]

    def prepare_slots_for_amps_budget(self, time: datetime, num_slots: int, from_father_budget=None) -> None:
        self.prepare_calls += 1
        self.available_amps_for_group = [list(self.max_amps) for _ in range(num_slots)]

    def prepare_slots_for_piloted_device_budget(self, num_slots: int) -> None:
        return None

    def update_available_amps_for_group(self, idx: int, amps: list[float], add: bool) -> None:
        if self.available_amps_for_group is not None and idx < len(self.available_amps_for_group):
            op = add_amps if add else diff_amps
            self.available_amps_for_group[idx] = op(self.available_amps_for_group[idx], amps)


def _battery(
    *,
    capacity: float = 20000.0,
    charge: float | None = 2000.0,
    max_charge: float = 5000.0,
    max_discharge: float = 5000.0,
    floor: float = 0.0,
    dc: bool = False,
    charge_from_grid: bool = True,
    efficiency: float = 95.0,
) -> _GridChargeBattery:
    battery = _GridChargeBattery(
        charge_from_grid=charge_from_grid,
        name="bat",
        **{
            CONF_BATTERY_CAPACITY: capacity,
            CONF_BATTERY_MAX_CHARGE_POWER_VALUE: max_charge,
            CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: max_discharge,
            CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE: floor,
            CONF_BATTERY_IS_DC_COUPLED: dc,
            CONF_DEVICE_EFFICIENCY: efficiency,
            CONF_IS_3P: False,
            CONF_MONO_PHASE: 1,
        },
    )
    battery._current_charge_value = charge
    return battery


def _series(start: datetime, hours: float, fn: Callable[[datetime], float]) -> list[tuple[datetime, float]]:
    """Step series: two points per 15-min slot so the slot average is the step value."""
    out = []
    for i in range(round(hours * 4) + 1):
        t = start + i * STEP
        v = float(fn(t))
        out.append((t, v))
        out.append((t + STEP - timedelta(seconds=1), v))
    return out


def _hc_tariffs(start: datetime, windows: list[tuple[int, int]], hours: int = 24) -> list[tuple[datetime, float]]:
    """Tariff list from (start_hour_offset, end_hour_offset) off-peak windows (offsets from start)."""
    out = []
    cursor = 0
    for w0, w1 in windows:
        if w0 > cursor:
            out.append((start + timedelta(hours=cursor), HP))
        out.append((start + timedelta(hours=w0), HC))
        cursor = w1
    if cursor < hours:
        out.append((start + timedelta(hours=cursor), HP))
    return out


def _solver(
    battery: Battery,
    *,
    house: Callable[[datetime], float] | float = 500.0,
    pv: Callable[[datetime], float] | float = 0.0,
    tariffs=None,
    hours: float = 24,
    start: datetime = START,
    loads: list | None = None,
    inverter: float | None = None,
) -> PeriodSolver:
    house_fn = house if callable(house) else (lambda _t, _v=house: _v)
    pv_fn = pv if callable(pv) else (lambda _t, _v=pv: _v)
    if tariffs is None:
        tariffs = _hc_tariffs(start, [(0, 8)], hours)
    return PeriodSolver(
        start_time=start,
        end_time=start + timedelta(hours=hours),
        tariffs=tariffs,
        actionable_loads=loads or [],
        battery=battery,
        pv_forecast=_series(start, hours, pv_fn),
        unavoidable_consumption_forecast=_series(start, hours, house_fn),
        max_inverter_dc_to_ac_power=inverter,
    )


def _is_hc(solver: PeriodSolver, i: int) -> bool:
    return abs(float(solver._prices[i]) - solver._prices_ordered_values[0]) < 1e-12


def _forced(solver: PeriodSolver) -> dict[int, float]:
    return {i: c.power_consign for i, c in enumerate(solver._final_battery_commands) if c.is_like(CMD_FORCE_CHARGE)}


def _peak_import_lossy(solver: PeriodSolver, commands=None) -> float:
    """Peak-price grid import (Wh) when the plan is simulated with a lossy discharge."""
    cmds = [copy_command(c) for c in (commands or solver._final_battery_commands)]
    res = solver._battery_get_charging_power(existing_battery_commands=cmds)
    total = 0.0
    for i in range(len(cmds)):
        if not _is_hc(solver, i):
            grid = float(solver._available_power_no_battery[i]) + float(res.battery_ext_consumption_power[i])
            total += max(0.0, grid) * float(solver._durations_s[i]) / 3600.0
    return total


def _window_hours(solver: PeriodSolver) -> float:
    return sum(float(solver._durations_s[i]) for i in range(len(solver._prices)) if _is_hc(solver, i)) / 3600.0


def _tol_wh(solver: PeriodSolver) -> float:
    return Q / 2.0 * _window_hours(solver)


def _planned_grid_wh(solver: PeriodSolver, base: dict[int, float] | None = None) -> float:
    base = base or {}
    return sum((p - base.get(i, 0.0)) * float(solver._durations_s[i]) / 3600.0 for i, p in _forced(solver).items())


# ---------------------------------------------------------------------------
# AC-2 — cloudy day
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("floor", [0.0, 500.0])
def test_cloudy_day_charges_offpeak_constant_power(floor):
    """AC-2: force charge only off-peak, one constant quantised level, no peak import."""
    battery = _battery(charge=6000.0, floor=floor)
    solver = _solver(battery, house=500.0)
    solver.solve()

    forced = _forced(solver)
    assert forced, "a cloudy day with a peak deficit must plan a grid charge"
    assert all(_is_hc(solver, i) for i in forced)
    levels = set(forced.values())
    assert len(levels) == 1
    level = levels.pop()
    assert level % Q == 0
    # every off-peak slot is forced (constant level over the window)
    assert len(forced) == sum(1 for i in range(len(solver._prices)) if _is_hc(solver, i))

    tol = _tol_wh(solver)
    assert _peak_import_lossy(solver) <= tol

    # need: 16 h x 500 W delivered at peak, minus what the initial charge delivers
    need_stored = (16 * 500.0) / E - 6000.0
    assert _planned_grid_wh(solver) <= need_stored / E + tol
    # AC-2: the held floor F is credited (stopping the window discharge is
    # free), so the F variant buys the same grid energy as F = 0
    assert _planned_grid_wh(solver) == pytest.approx(need_stored / E, abs=tol)


# ---------------------------------------------------------------------------
# AC-3 — solar refill
# ---------------------------------------------------------------------------


def test_sunny_day_no_grid_charge():
    """AC-3: solar fills the battery before the peak → no force charge."""
    battery = _battery(capacity=10000.0, charge=3000.0)

    def pv(t: datetime) -> float:
        return 4000.0 if 8 <= t.hour < 16 else 0.0

    solver = _solver(battery, house=500.0, pv=pv, tariffs=_hc_tariffs(START, [(0, 10)]))
    solver.solve()
    assert _forced(solver) == {}


def test_partial_solar_refill_reduces_grid_charge():
    """AC-3: the grid charge is capped by the room solar leaves before the peak."""
    battery = _battery(capacity=10000.0, charge=0.0)

    def pv(t: datetime) -> float:
        return 1500.0 if 8 <= t.hour < 16 else 0.0

    def house(t: datetime) -> float:
        return 2500.0 if 17 <= t.hour < 22 else 500.0

    # off-peak 22:00 -> 08:00, peak 08:00 -> 22:00
    solver = _solver(battery, house=house, pv=pv, tariffs=_hc_tariffs(START, [(0, 10)]))
    solver.solve()

    # hold baseline: the 1000 W AC surplus stores 8 h x 1000 x E = 7600 Wh by
    # 16:00 (QS-463 D1) → room 2400 Wh; the evening deficit (> 5 kWh stored) is
    # far above it
    expected_grid = (10000.0 - 8 * 1000.0 * E) / E
    assert _forced(solver)
    assert _planned_grid_wh(solver) == pytest.approx(expected_grid, abs=_tol_wh(solver))


# ---------------------------------------------------------------------------
# AC-4 — guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "case",
    ["switch_off", "off_grid", "single_tariff", "at_threshold", "rounds_to_zero", "displacement_regime_ac"],
)
def test_no_grid_charge_guards(case):
    """AC-4: no force charge under each guard."""
    charge = 6000.0
    tariffs = _hc_tariffs(START, [(0, 8)])
    off_grid = False
    house: float = 500.0
    battery_kw = {}
    if case == "switch_off":
        battery_kw["charge_from_grid"] = False
    elif case == "off_grid":
        off_grid = True
    elif case == "single_tariff":
        tariffs = HP
    elif case == "at_threshold":
        tariffs = [(START, E * HP), (START + timedelta(hours=8), HP)]
    elif case == "rounds_to_zero":
        # deficit of a few Wh: the level rounds below one quantum
        charge = 16 * 500.0 / E - 40.0
    else:
        # e² x p <= p_low < e x p: displacement only, impossible on an AC battery
        tariffs = [(START, 0.92 * HP), (START + timedelta(hours=8), HP)]

    battery = _battery(charge=charge, **battery_kw)
    solver = _solver(battery, house=house, tariffs=tariffs)
    solver.solve(is_off_grid=off_grid)
    assert _forced(solver) == {}


# ---------------------------------------------------------------------------
# AC-5 — caps
# ---------------------------------------------------------------------------


def _car(start: datetime, hours: int, power: float) -> TestLoad:
    car = TestLoad(name="car", **{CONF_MONO_PHASE: 1})
    constraint = TimeBasedSimplePowerLoadConstraint(
        time=start,
        load=car,
        type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
        end_of_constraint=start + timedelta(hours=hours),
        initial_value=0,
        target_value=hours * 3600,
        power=power,
    )
    car.push_live_constraint(start, constraint)
    return car


@pytest.mark.parametrize("variant", ["car", "car_with_pv", "no_budget"])
def test_force_charge_capped_by_amps_budget(variant):
    """AC-5: total consign <= max charge power and <= the amps cap left after the loads."""
    battery = _battery(capacity=60000.0, charge=0.0, max_charge=5000.0)
    # a 780 W cap left after house + car: nearest rounding would give 800, the floor clamp 750
    home = _BudgetHome(max_amps=(2000.0 + 4600.0 + 780.0) / 230.0)
    if variant == "car_with_pv":
        battery = _battery(capacity=60000.0, charge=0.0, max_charge=8000.0)
        home = _BudgetHome(max_amps=40.0)
    loads = []
    if variant != "no_budget":
        car = _car(START, 4, 4600.0)
        car.home = car.father_device = home
        loads.append(car)
        battery.home = battery.father_device = home

    # with PV: a 1000 W surplus over house + car in the capped slots, so the AC base is non-zero there
    pv: float = 7600.0 if variant == "car_with_pv" else 0.0
    solver = _solver(battery, house=2000.0, pv=lambda t: pv if t < START + timedelta(hours=4) else 0.0, loads=loads)
    solver.solve()

    forced = _forced(solver)
    assert forced
    for i, p in forced.items():
        assert p <= battery.max_charging_power
        if variant != "no_budget":
            # the budget left after house + car (single-phase, 230 V)
            car_w = 4600.0 if i < 16 else 0.0
            house_w = float(solver._ua_consumption[i])
            amps_cap_w = home.max_amps[0] * 230.0 - house_w - car_w
            assert p <= amps_cap_w + 1e-6
    if variant == "no_budget":
        # nothing capped: one level over the whole window
        assert len(set(forced.values())) == 1
    else:
        # the capped slots carry a quantised value below the non-multiple-of-q cap
        capped = [p for i, p in forced.items() if i < 16]
        assert capped and all(p % Q == 0 for p in capped)
        assert max(capped) < home.max_amps[0] * 230.0 - 2000.0 - 4600.0 + 1e-6
        if variant == "car_with_pv":
            # the 1000 W solar surplus is the base, the grid part rides on top, under the cap
            assert all(p > 1000.0 for p in capped)


def test_battery_only_solve_prepares_budget():
    """AC-5: with no load, the solve still prepares a fresh budget from the battery's home."""
    battery = _battery(capacity=60000.0, charge=0.0)
    home = _BudgetHome(max_amps=10.0)
    home.available_amps_for_group = [[0.0, 0.0, 0.0]]  # stale budget from a previous solve
    battery.home = battery.father_device = home

    solver = _solver(battery, house=lambda t: 500.0 if t < START + timedelta(hours=8) else 1500.0)
    solver.solve()

    assert home.prepare_calls == 1
    forced = _forced(solver)
    assert forced
    cap_w = 10.0 * 230.0 - 500.0
    assert all(p <= cap_w for p in forced.values())
    assert max(forced.values()) == math.floor(cap_w / Q) * Q


def test_amps_cap_ignores_missing_slot_budget():
    """A budget list shorter than the horizon (or a None slot) leaves those slots uncapped."""
    battery = _battery(capacity=60000.0, charge=0.0)
    home = _BudgetHome(max_amps=10.0)
    battery.home = battery.father_device = home
    solver = _solver(battery, house=500.0)
    home.available_amps_for_group = [None, [5.0, 0.0, 0.0]]
    caps = solver._grid_charge_amps_caps()
    assert caps[0] == math.inf
    assert caps[1] == pytest.approx(5.0 * 230.0)
    assert caps[2] == math.inf


# ---------------------------------------------------------------------------
# AC-6 — deficit headroom
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["not_empty", "not_default_command", "dc_limit_zero", "no_inverter", "slow_discharge"])
def test_headroom_limited_deficit(case):
    """AC-6: deficits only on empty, default-command slots, bounded by the discharge headroom."""
    if case == "not_empty":
        battery = _battery(charge=19000.0)
        solver = _solver(battery, house=500.0)
        solver.solve()
        assert _forced(solver) == {}
    elif case == "not_default_command":
        battery = _battery(charge=0.0)
        solver = _solver(battery, house=500.0)
        cmds = [copy_command(CMD_GREEN_CHARGE_ONLY) for _ in range(len(solver._prices))]
        out = solver._plan_grid_charge(cmds)
        assert not any(c.is_like(CMD_FORCE_CHARGE) for c in out)
    elif case == "dc_limit_zero":
        battery = _battery(charge=0.0, dc=True)

        def pv(t: datetime) -> float:
            # PV at the inverter limit (no DC clamp to charge the battery): dc_limit = 0
            return 0.0 if t < START + timedelta(hours=8) else 3000.0

        solver = _solver(battery, house=4000.0, pv=pv, inverter=3000.0)
        cmds = [copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE) for _ in range(len(solver._prices))]
        out = solver._plan_grid_charge(cmds)
        assert not any(c.is_like(CMD_FORCE_CHARGE) for c in out)
    elif case == "no_inverter":
        battery = _battery(charge=0.0, dc=True)
        solver = _solver(battery, house=500.0, inverter=None)
        solver.solve()
        assert _forced(solver)
        assert _peak_import_lossy(solver) <= _tol_wh(solver)
    else:
        # house 3000 W, discharge capped at 1000 W: each peak slot only covers 1000 W
        battery = _battery(capacity=60000.0, charge=0.0, max_discharge=1000.0)
        solver = _solver(battery, house=3000.0)
        solver.solve()
        expected_stored = 16 * 1000.0 / E
        assert _planned_grid_wh(solver) == pytest.approx(expected_stored / E, abs=_tol_wh(solver))


def test_headroom_subtracts_discharge_in_emptying_slot():
    """AC-6: the delivery already done in the emptying slot is subtracted, never negative."""
    # 1 h window (TOL 25 Wh) then 3 h of peak; 100 Wh left empties in the first peak slot
    start = datetime(2024, 1, 15, 21, 0, tzinfo=pytz.UTC)
    battery = _battery(capacity=60000.0, charge=100.0, max_discharge=1000.0, max_charge=6000.0)
    solver = _solver(
        battery, house=3000.0, start=start, hours=4, tariffs=[(start, HC), (start + timedelta(hours=1), HP)]
    )
    solver.solve()
    slot_headroom_wh = 1000.0 * 0.25
    # first peak slot: 250 Wh of headroom minus the e x 100 Wh already delivered; then 11 full slots
    delivered = (slot_headroom_wh - E * 100.0) + 11 * slot_headroom_wh
    assert _planned_grid_wh(solver) == pytest.approx(delivered / E / E, abs=_tol_wh(solver))


def test_deficit_requires_empty_battery(monkeypatch):
    """AC-6: grid import while the battery is not empty is not a deficit (discharge not limited by charge)."""
    from custom_components.quiet_solar.home_model.solver import BatteryChargingPower

    battery = _battery(charge=5000.0)
    solver = _solver(battery, house=500.0)
    n = len(solver._prices)
    real = solver._battery_get_charging_power

    def baseline(**kwargs):
        res = real(**kwargs)
        # a held battery that never discharges: grid import on every peak slot, charge stays 5 kWh
        return BatteryChargingPower(
            battery_ext_consumption_power=res.battery_ext_consumption_power * 0.0,
            battery_charge=res.battery_charge * 0.0 + 5000.0,
            battery_commands=res.battery_commands,
            prices_discharged_energy_buckets={},
            prices_remaining_grid_energy_buckets={},
            excess_solar_energy=0.0,
            remaining_grid_energy=0.0,
            battery_possible_discharge=res.battery_possible_discharge,
            prices_leak_energy_buckets={},
        )

    monkeypatch.setattr(solver, "_battery_get_charging_power", baseline)
    cmds = [copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE) for _ in range(n)]
    out = solver._plan_grid_charge(cmds)
    assert not any(c.is_like(CMD_FORCE_CHARGE) for c in out)


# ---------------------------------------------------------------------------
# AC-7 — pre-discharge and mid-window re-solves
# ---------------------------------------------------------------------------


def test_grid_charge_with_pre_discharge(caplog):
    """AC-7: pre-discharge active, a real evening deficit, but the battery hits full before it: no grid charge."""
    battery = _battery(capacity=10000.0, charge=4000.0)
    boiler = TestLoad(name="boiler")
    boiler.push_live_constraint(
        START,
        TimeBasedSimplePowerLoadConstraint(
            time=START,
            load=boiler,
            type=CONSTRAINT_TYPE_FILLER_AUTO,
            end_of_constraint=START + timedelta(hours=20),
            initial_value=0,
            target_value=3 * 3600,
            power=2000,
        ),
    )

    def pv(t: datetime) -> float:
        return 9000.0 if 8 <= t.hour < 17 else 0.0

    def house(t: datetime) -> float:
        # an evening far above the battery: a deficit the night grid charge could not reach
        return 4000.0 if 18 <= t.hour < 22 else 500.0

    solver = _solver(battery, house=house, pv=pv, loads=[boiler], tariffs=_hc_tariffs(START, [(0, 10)]))
    with caplog.at_level("INFO"):
        solver.solve()
    assert "surplus pre-discharge envelope" in caplog.text
    # the evening deficit is real ...
    assert _peak_import_lossy(solver) > 1000.0
    # ... but the battery is full at midday, so a night grid charge would only be wasted
    assert _forced(solver) == {}


def test_mid_window_resolve_stable_power():
    """AC-7: a re-solve inside the window keeps the level within one quantum and no peak import."""
    battery = _battery(charge=6000.0)
    first = _solver(battery, house=500.0)
    first.solve()
    level_1 = set(_forced(first).values())
    assert len(level_1) == 1
    level_1 = level_1.pop()

    sim = first._battery_get_charging_power(
        existing_battery_commands=[copy_command(c) for c in first._final_battery_commands]
    )
    for slot in (8, 20):
        battery._current_charge_value = float(sim.battery_charge[slot - 1])
        start = START + slot * STEP
        again = _solver(
            battery,
            house=500.0,
            start=start,
            tariffs=[(start, HC), (START + timedelta(hours=8), HP)],
            hours=24 - slot / 4,
        )
        again.solve()
        forced = _forced(again)
        assert forced
        for p in forced.values():
            assert abs(p - level_1) <= Q
        assert _peak_import_lossy(again) <= _tol_wh(again)


# ---------------------------------------------------------------------------
# AC-8 — several windows
# ---------------------------------------------------------------------------


def test_two_windows_nearest_only():
    """AC-8: each deficit is served by its nearest preceding window only."""
    battery = _battery(capacity=60000.0, charge=0.0)
    # off-peak 22-06, peak 06-12, off-peak 12-14, peak 14-22
    tariffs = _hc_tariffs(START, [(0, 8), (14, 16)])
    solver = _solver(battery, house=500.0, tariffs=tariffs)
    solver.solve()
    forced = _forced(solver)
    first = {p for i, p in forced.items() if i < 32}
    second = {p for i, p in forced.items() if i >= 32}
    assert first and second
    # window 1 covers 6 h x 500 W, window 2 (2 h) covers 8 h x 500 W
    level_1 = 6 * 500.0 / E / E / 8.0
    level_2 = 8 * 500.0 / E / E / 2.0
    assert all(abs(p - level_1) <= Q for p in first)
    assert all(abs(p - level_2) <= Q for p in second)
    assert _peak_import_lossy(solver) <= Q / 2.0 * 10.0


def test_second_window_baseline_includes_first_plan():
    """AC-8: window 2 is sized on top of window 1's plan (its rounding residue reaches window 2)."""
    battery = _battery(capacity=60000.0, charge=0.0)
    tariffs = _hc_tariffs(START, [(0, 8), (14, 16)])
    peak_1 = 512.6  # makes window 1's level 426 W, rounded UP to 450 W: a residue at 12:00

    def house(t: datetime) -> float:
        return peak_1 if START + timedelta(hours=8) <= t < START + timedelta(hours=14) else 500.0

    solver = _solver(battery, house=house, tariffs=tariffs)
    solver.solve()
    forced = _forced(solver)
    first = {p for i, p in forced.items() if i < 32}
    second = {p for i, p in forced.items() if i >= 32}
    assert first == {450.0}
    residue = 450.0 * 8.0 * E - 6 * peak_1 / E  # stored Wh left at 12:00
    with_residue = (8 * 500.0 / E - residue) / E / 2.0
    without_residue = 8 * 500.0 / E / E / 2.0
    assert without_residue - with_residue > Q  # the two readings are distinguishable
    assert all(abs(p - with_residue) <= Q / 2.0 + 1e-6 for p in second)


def test_window_without_energy_keeps_commands():
    """AC-8: a window with nothing to allocate keeps its original commands."""
    battery = _battery(charge=19000.0)
    solver = _solver(battery, house=500.0)
    cmds = [LoadCommand(command=CMD_GREEN_CHARGE_AND_DISCHARGE.command, power_consign=123.0) for _ in solver._prices]
    out = solver._plan_grid_charge(cmds)
    assert out == cmds
    assert out is not cmds


def test_unknown_initial_charge():
    """AC-8 (review F-018): an unknown battery charge plans no grid charge at all."""
    battery = _battery(charge=None)
    solver = _solver(battery, house=500.0)
    solver.solve()
    assert _forced(solver) == {}


def test_hold_baseline_sizes_the_window():
    """AC-2 / D1c: the window is sized against the HELD battery (room = full - held charge)."""
    battery = _battery(capacity=10000.0, charge=9000.0)

    def house(t: datetime) -> float:
        return 500.0 if t < START + timedelta(hours=8) else 1000.0

    solver = _solver(battery, house=house)
    # window commands left free to discharge: only the pass's own hold keeps the 9 kWh
    cmds = [copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE) for _ in solver._prices]
    out = solver._plan_grid_charge(cmds)
    forced = {i: c.power_consign for i, c in enumerate(out) if c.is_like(CMD_FORCE_CHARGE)}
    assert forced
    # held at 9 kWh, the battery has exactly 1 kWh of room: 1 kWh stored = 1 / e kWh bought
    planned = sum(p * float(solver._durations_s[i]) / 3600.0 for i, p in forced.items())
    assert planned == pytest.approx(1000.0 / E, abs=_tol_wh(solver))


def test_plan_grid_charge_unknown_charge_starts_from_empty():
    """Called directly (solve() skips it, F-018), the pass sizes an unknown charge from empty."""
    battery = _battery(charge=None)
    solver = _solver(battery, house=500.0)
    cmds = [copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE) for _ in solver._prices]
    out = solver._plan_grid_charge(cmds)
    forced = {i: c.power_consign for i, c in enumerate(out) if c.is_like(CMD_FORCE_CHARGE)}
    assert forced
    planned = sum(p * float(solver._durations_s[i]) / 3600.0 for i, p in forced.items())
    # from empty: the whole 16 h x 500 W peak is bought off-peak
    assert planned == pytest.approx(16 * 500.0 / E / E, abs=_tol_wh(solver))


def test_floor_credit_only_counted_for_forced_slots():
    """F-016: when the held floor alone covers the need, enough slots are still forced to realise it."""
    # F 500 W against a 500 W night load: the hold baseline discharges 4.2 kWh in the window,
    # more than the stored need of the peak, so the free credit alone "covers" it
    battery = _battery(capacity=20000.0, charge=9000.0, floor=500.0)
    solver = _solver(battery, house=500.0)
    cmds = [copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE) for _ in solver._prices]
    out = solver._plan_grid_charge(cmds)
    forced = [c.power_consign for c in out if c.is_like(CMD_FORCE_CHARGE)]
    assert forced, "the free credit must be realised by forcing slots"
    assert all(p >= Q for p in forced)
    assert _peak_import_lossy(solver, out) <= _tol_wh(solver)


def test_window_without_peak_after_is_skipped():
    """A trailing off-peak window with no peak slot after it plans nothing."""
    battery = _battery(charge=0.0)
    tariffs = [(START, HP), (START + timedelta(hours=20), HC)]
    solver = _solver(battery, house=500.0, tariffs=tariffs)
    cmds = [copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE) for _ in solver._prices]
    out = solver._plan_grid_charge(cmds)
    assert not any(c.is_like(CMD_FORCE_CHARGE) for c in out)


# ---------------------------------------------------------------------------
# AC-9 — off-peak window with solar
# ---------------------------------------------------------------------------


def _signed_hold_power(solver: PeriodSolver) -> list[float]:
    """Signed hold-baseline charging power per slot (window held, lossy discharge)."""
    cmds = [copy_command(c) for c in solver._final_battery_commands]
    for i in range(len(cmds)):
        if _is_hc(solver, i):
            cmds[i] = copy_command(CMD_GREEN_CHARGE_ONLY)
    res = solver._battery_get_charging_power(existing_battery_commands=cmds)
    out = []
    prev = solver._battery.current_charge
    for i in range(len(cmds)):
        out.append((float(res.battery_charge[i]) - prev) * 3600.0 / float(solver._durations_s[i]))
        prev = float(res.battery_charge[i])
    return out


def test_window_with_solar_ac_consign_includes_baseline_charge():
    """AC-9: AC forced slots carry ceil_q(max(0, s_i) / e) + one common grid part (QS-463 D6)."""
    battery = _battery(charge=2000.0)
    # solar (537 W surplus, not a multiple of q) only in the first half of the window
    solver = _solver(battery, house=500.0, pv=lambda t: 1037.0 if t < START + timedelta(hours=4) else 0.0)
    solver.solve()
    forced = _forced(solver)
    assert forced
    signed = _signed_hold_power(solver)
    grid_parts = set()
    for i, p in forced.items():
        # the hold stores s_i = e x its external intake: the base is that intake
        base = math.ceil(max(0.0, signed[i]) / E / Q - 1e-9) * Q
        assert E * p >= signed[i]
        grid_parts.add(p - base)
    assert len(grid_parts) == 1
    assert grid_parts.pop() >= Q
    sunny_slots = [p for i, p in forced.items() if i < 16]
    dark_slots = [p for i, p in forced.items() if i >= 16]
    assert sunny_slots and dark_slots
    # the solar slots carry exactly ceil_q(537) = 550 W more than the dark ones
    assert {p - dark_slots[0] for p in sunny_slots} == {550.0}


def _published_charge(solver: PeriodSolver) -> list[float]:
    """Stored charge per slot of the published trajectory (solve()'s final recompute)."""
    cmds = [copy_command(c) for c in solver._final_battery_commands]
    return [float(c) for c in solver._battery_get_charging_power(existing_battery_commands=cmds).battery_charge]


@pytest.mark.parametrize("floor", [0.0, 500.0])
def test_published_trajectory_matches_plan(floor):
    """QS-463 AC-5: the published trajectory empties the battery at the end of the peak, no shortfall."""
    battery = _battery(charge=6000.0, floor=floor)
    solver = _solver(battery, house=500.0)
    solver.solve()
    assert _forced(solver)

    tol = _tol_wh(solver)
    charge = _published_charge(solver)
    # no leftover charge after the peak it was sized for
    assert charge[-1] <= battery.get_value_empty() + tol
    # no shortfall during the peak
    assert _peak_import_lossy(solver) <= tol


def test_ac_forced_slot_stores_at_least_hold():
    """QS-463 AC-5 / D6: on an AC battery with solar in the window, a forced slot stores at least its hold."""
    # the hold stores ~1950 W of solar: the stored-power base ceil_q(1950) = 1950
    # plus one quantum of grid would store only 0.95 x 2000 = 1900 W
    battery = _battery(charge=0.0)
    solver = _solver(battery, house=500.0, pv=lambda t: 2552.7 if t < START + timedelta(hours=4) else 0.0)
    solver.solve()
    forced = _forced(solver)
    assert forced
    signed = _signed_hold_power(solver)
    charge = _published_charge(solver)
    sunny = [i for i in forced if signed[i] > 0.0]
    assert sunny, "the scenario must force slots that store solar in their hold"
    for i in forced:
        prev = charge[i - 1] if i > 0 else battery.current_charge
        stored_power = (charge[i] - prev) * 3600.0 / float(solver._durations_s[i])
        assert stored_power >= signed[i] - 1e-6


def _dc_solver(
    battery: Battery,
    *,
    pv_window: Callable[[int], float],
    loads: list | None = None,
    inverter: float = 5000.0,
    tariffs=None,
) -> PeriodSolver:
    """DC hybrid: off-peak window 10:00-14:00 with PV, then a cloudy peak until 10:00 next day."""
    start = datetime(2024, 6, 1, 10, 0, tzinfo=pytz.UTC)

    def pv(t: datetime) -> float:
        slot = int((t - start).total_seconds() // 900)
        return pv_window(slot) if slot < 16 else 0.0

    return _solver(
        battery,
        house=500.0,
        pv=pv,
        start=start,
        tariffs=tariffs or _hc_tariffs(start, [(0, 4)]),
        loads=loads,
        inverter=inverter,
    )


def _ceil_q(x: float) -> float:
    return math.ceil(x / Q - 1e-9) * Q


def test_dc_hybrid_displacement_only():
    """AC-9 / AC-4: a small need forces the latest sunny slots at ceil_q(pv x 1.1), no grid level."""
    # battery nearly covers the peak: a small deficit only
    battery = _battery(capacity=20000.0, charge=20 * 500.0 / E - 16 * 375.0 - 400.0, dc=True)
    solver = _dc_solver(battery, pv_window=lambda _s: 2000.0)
    solver.solve()
    forced = _forced(solver)
    assert forced
    assert len(forced) < 16
    assert max(forced) == 15  # latest-first
    for i, p in forced.items():
        assert p == _ceil_q(float(solver._solar_production[i]) * 1.1)


@pytest.mark.parametrize("hc_ratio", [0.92])
def test_dc_hybrid_displacement_regime_only(hc_ratio):
    """AC-4: with e² x p <= p_low < e x p a DC hybrid gets displacement only (margin as the only grid leg)."""
    battery = _battery(capacity=20000.0, charge=0.0, dc=True)
    start = datetime(2024, 6, 1, 10, 0, tzinfo=pytz.UTC)
    tariffs = [(start, hc_ratio * HP), (start + timedelta(hours=4), HP)]
    solver = _dc_solver(battery, pv_window=lambda _s: 2000.0, tariffs=tariffs)
    solver.solve()
    forced = _forced(solver)
    assert forced
    for i, p in forced.items():
        assert p == _ceil_q(float(solver._solar_production[i]) * 1.1)


def test_dc_hybrid_displacement_skips_slot_beyond_headroom():
    """AC-9: a sunny slot whose gain exceeds the remaining headroom is skipped."""

    def pv_window(slot: int) -> float:
        return 3000.0 if slot == 15 else 1000.0

    # hold baseline: slots 0-14 store 500 W, slot 15 stores 2500 W → 2500 Wh in the window;
    # end the window 180 Wh below full
    battery = _battery(capacity=10000.0, charge=10000.0 - 180.0 - 2500.0, dc=True)
    solver = _dc_solver(battery, pv_window=pv_window)
    solver.solve()
    forced = _forced(solver)
    assert 15 not in forced
    assert 14 in forced
    assert forced[14] == _ceil_q(float(solver._solar_production[14]) * 1.1)


def test_dc_hybrid_displacement_then_grid():
    """AC-9: a large need forces every sunny slot at base + a water-filled grid level."""
    battery = _battery(capacity=40000.0, charge=0.0, dc=True, max_charge=6000.0)
    solver = _dc_solver(battery, pv_window=lambda _s: 2000.0, inverter=3000.0)
    solver.solve()
    forced = _forced(solver)
    assert len(forced) == 16
    for i, p in forced.items():
        pv_i = float(solver._solar_production[i])
        base = _ceil_q(pv_i * 1.1)
        assert p > base
        # grid level capped by pv + inverter - base, total by max charge
        assert p - base <= pv_i + 3000.0 - base + 1e-6
        assert p <= 6000.0


def test_dc_hybrid_grid_level_capped_by_inverter():
    """AC-9: DC grid level <= pv + inv - base (sunny) and <= inv (dark), both binding here."""
    battery = _battery(capacity=60000.0, charge=0.0, dc=True, max_charge=8000.0)

    def pv_window(slot: int) -> float:
        return 0.0 if slot < 4 else 2000.0

    inverter = 500.0
    solver = _dc_solver(battery, pv_window=pv_window, inverter=inverter)
    solver.solve()
    forced = _forced(solver)
    assert len(forced) == 16
    for i, p in forced.items():
        pv_i = float(solver._solar_production[i])
        if i < 4:
            assert pv_i < Q
            assert p == inverter
        else:
            base = _ceil_q(pv_i * 1.1)
            assert p - base == math.floor((pv_i + inverter - base) / Q + 1e-9) * Q


@pytest.mark.parametrize("pv_low", [False, True])
def test_dc_hybrid_never_curtails(pv_low):
    """AC-9: every forced DC slot is at least ceil_q(pv x 1.1); pv < q is not sunny."""

    def pv_window(slot: int) -> float:
        if pv_low and slot < 4:
            return 30.0
        return 2500.0

    battery = _battery(capacity=40000.0, charge=0.0, dc=True)
    solver = _dc_solver(battery, pv_window=pv_window)
    solver.solve()
    forced = _forced(solver)
    assert forced
    grid_parts = set()
    for i, p in forced.items():
        pv_i = float(solver._solar_production[i])
        if pv_i >= Q:
            assert p >= _ceil_q(pv_i * 1.1)
            grid_parts.add(p - _ceil_q(pv_i * 1.1))
        else:
            # not sunny: grid only, no base
            grid_parts.add(p)
    if pv_low:
        assert all(i in forced for i in range(4))
    # one common grid part: a "sunny" 30 W slot would carry a 50 W base on top
    assert len(grid_parts) == 1


@pytest.mark.parametrize("case", ["placed_load", "base_over_cap"])
def test_dc_hybrid_slot_with_placed_load_holds(case):
    """AC-9: a sunny slot hosting a placed load, or whose base exceeds the total cap, holds."""
    start = datetime(2024, 6, 1, 10, 0, tzinfo=pytz.UTC)
    loads = []
    if case == "placed_load":
        battery = _battery(capacity=40000.0, charge=0.0, dc=True)
        heater = _car(start, 1, 1000.0)
        loads.append(heater)
        pv_window = lambda _s: 2000.0  # noqa: E731
    else:
        battery = _battery(capacity=40000.0, charge=0.0, dc=True, max_charge=3000.0)

        def pv_window(slot: int) -> float:
            return 2900.0 if slot < 4 else 2000.0

    solver = _dc_solver(battery, pv_window=pv_window, loads=loads)
    solver.solve()
    forced = _forced(solver)
    assert forced
    for i in range(4):
        assert i not in forced
        assert solver._final_battery_commands[i].is_like(CMD_GREEN_CHARGE_ONLY)


# ---------------------------------------------------------------------------
# AC-10 — water-fill
# ---------------------------------------------------------------------------


def test_water_fill_around_capped_slot():
    """AC-10: a slot capped at 0 holds, the others carry the same higher level, energy kept."""
    battery = _battery(capacity=60000.0, charge=0.0)
    home = _BudgetHome(max_amps=40.0)
    battery.home = battery.father_device = home
    blocker = _car(START, 1, 40.0 * 230.0 - 500.0)  # uses the whole budget for 1 h
    blocker.home = blocker.father_device = home

    reference = _battery(capacity=60000.0, charge=0.0)
    ref_solver = _solver(reference, house=500.0)
    ref_solver.solve()

    solver = _solver(battery, house=500.0, loads=[blocker])
    solver.solve()
    forced = _forced(solver)
    for i in range(4):
        assert i not in forced
        assert solver._final_battery_commands[i].is_like(CMD_GREEN_CHARGE_ONLY)
    levels = set(forced.values())
    assert len(levels) == 1
    assert levels.pop() > max(_forced(ref_solver).values())
    assert _planned_grid_wh(solver) == pytest.approx(_planned_grid_wh(ref_solver), abs=_tol_wh(solver))


def test_water_fill_level_unreachable_returns_max_cap():
    """The water-fill level saturates at the largest cap when the energy exceeds the capacity."""
    assert PeriodSolver._water_fill_level([100.0, 200.0], [3600.0, 3600.0], 1000.0) == 200.0
    assert PeriodSolver._water_fill_level([100.0, 200.0], [3600.0, 3600.0], 150.0) == pytest.approx(75.0)
    assert PeriodSolver._water_fill_level([0.0, 200.0], [3600.0, 3600.0], 150.0) == pytest.approx(150.0)


def test_amps_budget_unlimited_constant():
    """Sanity: MAX_AMP_INFINITE budgets give an effectively unlimited cap."""
    battery = _battery()
    home = _BudgetHome()
    home.max_amps = [MAX_AMP_INFINITE, MAX_AMP_INFINITE, MAX_AMP_INFINITE]
    battery.home = battery.father_device = home
    solver = _solver(battery)
    home.prepare_slots_for_amps_budget(START, len(solver._prices))
    assert min(solver._grid_charge_amps_caps()) > 1e9

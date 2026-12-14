"""QS-564: an idle charger of a dynamic group gets another charger's energy as SOC growth.

Story `docs/stories/QS-564.story.md`. Three chargers share one group power sensor;
wallboxes 2 and 3 have no accurate power sensor of their own, only the charger
integration's charging power (their secondary sensor, 0 W while idle). The group
sensor was credited to wallbox 3 whenever no other charger of the group was
charge-enabled for the *whole* window: the Zoe, which charged on wallbox 1 during
only part of the window, did not count, and its energy became the Twingo's SOC growth.

Fixtures follow the 14 Dec 2026 incident: the Zoe starts charging on wallbox 1 at
03:01:18 local (02:01:18 UTC), about 12 kW; the Twingo (22 kWh) sits idle on
wallbox 3 at 87 %.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytz

from custom_components.quiet_solar.const import CONF_CHARGER_STATUS_SENSOR
from custom_components.quiet_solar.ha_model.charger import CHARGER_CHECK_REAL_POWER_WINDOW_S
from custom_components.quiet_solar.home_model.commands import CMD_AUTO_GREEN_ONLY, copy_command
from tests.factories import (
    create_charge_percent_constraint,
    create_charger,
    make_charger_group,
    make_hass,
    make_home,
    make_real_car,
)
from tests.utils.charger_harness import init_charger_states

ZOE_START = datetime(2026, 12, 14, 2, 1, 18, tzinfo=pytz.UTC)  # 03:01:18 local
HISTORY_START = ZOE_START - timedelta(hours=3)
PROBE_WINDOW_S = 1800
GROUP_POWER_W = 12000.0
CHARGING = "Charging"
IDLE = "Ready"
TWINGO_CAPACITY_WH = 22000


def _at(minutes: float) -> datetime:
    return ZOE_START + timedelta(minutes=minutes)


class Site:
    """Three real chargers in one real charger group, the HA readings faked."""

    def __init__(self, w1_status_sensor: bool = True) -> None:
        self.hass = make_hass()
        self.home = make_home()
        self.live_status: dict[str, SimpleNamespace] = {}
        self.hass.states.get = MagicMock(side_effect=self.live_status.get)

        w1_extra = {} if w1_status_sensor else {CONF_CHARGER_STATUS_SENSOR: None}
        self.w1 = create_charger(self.hass, self.home, name="wallbox_1_maison", is_3p=True, **w1_extra)
        self.w2 = create_charger(self.hass, self.home, name="wallbox_2_parking", is_3p=True)
        self.w3 = create_charger(self.hass, self.home, name="wallbox_3_portail", is_3p=True)
        self.chargers = [self.w1, self.w2, self.w3]

        self.group = make_charger_group(self.home, self.chargers)
        self.dg = self.group.dynamic_group
        self.dg.charger_group = self.group
        self.group._chargers = self.chargers
        self.group.dync_group_chargers_only = True
        for c in self.chargers:
            c.father_device = self.dg
            c.is_optimistic_plugged = MagicMock(return_value=True)
            # The Wallbox / OCPP chargers have charge-enabled status values; the generic one has none.
            c.get_car_charge_enabled_status_vals = MagicMock(return_value=[CHARGING])

        # Wallboxes 2 and 3: no accurate power sensor, a secondary (charging power) one.
        for c in (self.w2, self.w3):
            sensor = f"sensor.{c.name}_charging_power"
            c.attach_power_to_probe(sensor, transform_fn=c._secondary_power_transform)
            c.secondary_power_sensor = sensor
            self.set_own_power(c, 0.0)

        self.set_status(self.w2, [(HISTORY_START, IDLE)])
        self.set_status(self.w3, [(HISTORY_START, IDLE)])

        self.twingo = make_real_car(self.hass, self.home, name="Twingo", battery_capacity=TWINGO_CAPACITY_WH)
        self.w3.car = self.twingo

        self.zoe_start = ZOE_START
        self.zoe_stop: datetime | None = None
        self.dg.get_device_real_energy = MagicMock(side_effect=self._group_energy)
        self.dg.get_average_power = MagicMock(side_effect=self._group_average_power)

    def set_status(self, charger, history: list[tuple[datetime, str | None]]) -> None:
        """The charger's status history; its last value is also the live HA state."""
        if charger.charger_status_sensor is None:
            return
        charger._entity_probed_state[charger.charger_status_sensor] = [(ts, val, {}) for ts, val in history]
        last_ts, last_val = history[-1]
        self.live_status[charger.charger_status_sensor] = SimpleNamespace(
            entity_id=charger.charger_status_sensor,
            state="unavailable" if last_val is None else last_val,
            attributes={},
            last_updated=last_ts,
            last_changed=last_ts,
        )

    def set_own_power(self, charger, power_w: float) -> None:
        """The charger's own (secondary) power: one reading a minute for five hours."""
        charger._entity_probed_state[charger.secondary_power_sensor] = [
            (HISTORY_START + timedelta(minutes=m), power_w, {}) for m in range(5 * 60)
        ]

    def zoe_charges(self, stop: datetime | None = None) -> None:
        """The Zoe charges on wallbox 1 from 03:01:18, until `stop` (unplugged then)."""
        self.zoe_stop = stop
        history = [(HISTORY_START, IDLE), (ZOE_START, CHARGING)]
        if stop is not None:
            history.append((stop, IDLE))
            self.w1.is_optimistic_plugged = MagicMock(return_value=False)
        self.set_status(self.w1, history)

    def _group_seconds(self, start: datetime, end: datetime) -> float:
        if self.zoe_start is None:
            return (end - start).total_seconds()
        stop = end if self.zoe_stop is None else min(end, self.zoe_stop)
        return max(0.0, (stop - max(start, self.zoe_start)).total_seconds())

    def _group_energy(self, start_time, end_time, clip_to_zero_under_power=None):
        return GROUP_POWER_W * self._group_seconds(start_time, end_time) / 3600.0

    def _group_average_power(self, num_seconds, time, use_fallback_command=True):
        return GROUP_POWER_W * self._group_seconds(time - timedelta(seconds=num_seconds), time) / num_seconds

    def group_percent(self, start: datetime, end: datetime) -> float:
        nrj = self._group_energy(start, end) / self.w3.efficiency_factor
        return 100.0 * nrj / TWINGO_CAPACITY_WH


# --------------------------------------------------------------------------------------
# Red tests — each failed before the fix, for the diagnosed reason
# --------------------------------------------------------------------------------------


def test_ac1_other_charger_started_partway_gives_own_energy():
    """AC-1: the Zoe started 6.8 min before the end of the 30-min window."""
    site = Site()
    site.zoe_charges()
    end = _at(6.8)  # 03:08:05

    added = site.w3._compute_added_charge_update(end - timedelta(seconds=PROBE_WINDOW_S), end)

    assert added == 0.0


def test_ac2_other_charger_stopped_partway_gives_own_energy():
    """AC-2: the Zoe charged from 03:01:18 to 03:21:18, then stopped and was unplugged."""
    site = Site()
    site.zoe_charges(stop=_at(20))
    end = _at(30)

    added = site.w3._compute_added_charge_update(end - timedelta(seconds=PROBE_WINDOW_S), end)

    assert added == 0.0


async def test_ac3_idle_twingo_keeps_its_sensor_soc():
    """AC-3: the incident end to end — the Twingo stays at its sensor's 87 %."""
    site = Site()
    site.zoe_charges()
    w3, twingo = site.w3, site.twingo
    now = _at(6.8)  # 03:08:05

    init_charger_states(w3, charge_state=False, amperage=w3.min_charge, num_phases=1)
    w3.current_command = copy_command(CMD_AUTO_GREEN_ONLY)
    w3._do_update_charger_state = AsyncMock()
    w3.is_not_plugged = MagicMock(return_value=False)
    w3.charger_group.dyn_handle = AsyncMock()
    twingo.get_car_charge_percent_raw_sensor = MagicMock(return_value=87.0)
    twingo.is_in_soc_estimation_mode = MagicMock(return_value=False)
    twingo.is_soc_sensor_distrusted = MagicMock(return_value=False)
    twingo.is_car_charge_growing = MagicMock(return_value=False)
    twingo.setup_car_charge_target_if_needed = AsyncMock()

    ct = create_charge_percent_constraint(time=ZOE_START - timedelta(hours=1), initial_value=87, target_value=100)
    ct.current_value = 87
    ct.first_value_update = ZOE_START - timedelta(hours=1)
    ct.last_value_change_update = ZOE_START - timedelta(minutes=40)
    ct.last_value_update = now - timedelta(seconds=7)  # 03:07:58

    result, _ = await w3.constraint_update_value_callback_percent_soc(ct, now)

    assert result == 87


def test_ac4_zero_power_check_reads_own_power_after_partial_overlap():
    """AC-4: the Zoe charge-enabled only from the middle of the window."""
    site = Site()
    site.zoe_charges()
    window = CHARGER_CHECK_REAL_POWER_WINDOW_S
    time = ZOE_START + timedelta(seconds=window / 2)
    assert site._group_average_power(window, time) > 0

    assert site.w3.is_charging_power_zero(time=time, for_duration=window) is True


def test_wallbox3_charging_gets_its_own_secondary_energy_after_partial_overlap():
    """R2-1: wallbox 3 charging, the Zoe charged during part of the window → its own energy."""
    site = Site()
    site.zoe_charges()
    site.set_own_power(site.w3, 7000.0)
    end = _at(6.8)
    start = end - timedelta(seconds=PROBE_WINDOW_S)

    added = site.w3._compute_added_charge_update(start, end)

    own_nrj = 7000.0 * PROBE_WINDOW_S / 3600.0 / site.w3.efficiency_factor
    assert added == pytest.approx(100.0 * own_nrj / TWINGO_CAPACITY_WH)


# --------------------------------------------------------------------------------------
# Non-regression tests — green before and after the fix
# --------------------------------------------------------------------------------------


def _assert_group_fallback(site: Site) -> None:
    end = _at(60)
    start = end - timedelta(seconds=PROBE_WINDOW_S)

    added = site.w3._compute_added_charge_update(start, end)

    assert added == pytest.approx(site.group_percent(start, end))
    assert added > 0
    assert site.w3.is_charging_power_zero(time=end, for_duration=CHARGER_CHECK_REAL_POWER_WINDOW_S) is False


def test_ac5_no_other_charger_charging_uses_group_energy():
    """AC-5: only wallbox 3 charges; the group sensor is its energy."""
    site = Site()
    site.zoe_start = HISTORY_START  # the group's power is wallbox 3's, all along
    site.set_status(site.w1, [(HISTORY_START, IDLE)])
    site.set_status(site.w3, [(HISTORY_START, CHARGING)])
    site.set_own_power(site.w3, 11000.0)

    _assert_group_fallback(site)


def test_ac6_other_charger_status_unknown_does_not_block_group_fallback():
    """AC-6: wallbox 1's status is unknown over the whole window (D2)."""
    site = Site()
    site.zoe_start = HISTORY_START
    site.set_status(site.w1, [(HISTORY_START, None)])
    site.set_status(site.w3, [(HISTORY_START, CHARGING)])
    site.set_own_power(site.w3, 11000.0)

    _assert_group_fallback(site)


@pytest.mark.parametrize(
    ("plugged", "charging_now", "blocks"),
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
    ],
)
def test_ac7_other_charger_without_status_sensor_reads_now(plugged: bool, charging_now: bool, blocks: bool):
    """AC-7: wallbox 1 has no status sensor (D4): its instantaneous reading at `end` decides."""
    site = Site(w1_status_sensor=False)
    site.zoe_start = HISTORY_START
    site.set_own_power(site.w3, 0.0)
    site.w1.is_optimistic_plugged = MagicMock(return_value=plugged)
    site.w1.low_level_charge_check_now = MagicMock(return_value=charging_now)
    end = _at(60)
    start = end - timedelta(seconds=PROBE_WINDOW_S)

    added = site.w3._compute_added_charge_update(start, end)

    if blocks:
        assert added == 0.0
    else:
        assert added == pytest.approx(site.group_percent(start, end))


def test_other_charger_without_charge_enabled_values_reads_now():
    """D4: a charger whose status sensor has no charge-enabled values reads its state at `end`."""
    site = Site()
    site.zoe_charges()
    site.w1.get_car_charge_enabled_status_vals = MagicMock(return_value=[])
    site.w1.low_level_charge_check_now = MagicMock(return_value=False)
    end = _at(60)
    start = end - timedelta(seconds=PROBE_WINDOW_S)

    added = site.w3._compute_added_charge_update(start, end)

    assert added == pytest.approx(site.group_percent(start, end))


# --------------------------------------------------------------------------------------
# Review round 1 (F-001) — the window scan reads the history in place, from its end
# --------------------------------------------------------------------------------------


class _CountingHistory(list):
    """A status history that counts the entries read, one per index, a slice's length for a slice."""

    reads = 0

    def __getitem__(self, item):
        if isinstance(item, slice):
            type(self).reads += len(range(*item.indices(len(self))))
        else:
            type(self).reads += 1
        return super().__getitem__(item)


def _day_of_status(charger, last_state: str) -> tuple[datetime, datetime]:
    """One day of 4 s status polls, idle but for the last entry; returns the window."""
    n = 24 * 3600 // 4
    history = _CountingHistory(
        [(HISTORY_START + timedelta(seconds=4 * i), IDLE if i < n - 1 else last_state, {}) for i in range(n)]
    )
    charger._entity_probed_state[charger.charger_status_sensor] = history
    end = history[-1][0] + timedelta(seconds=2)
    _CountingHistory.reads = 0
    return end - timedelta(days=1), end


def test_charging_charger_answers_without_reading_the_whole_window():
    """After the first read, a call reads only the entries added since: the window is not read again."""
    site = Site()
    start, end = _day_of_status(site.w1, IDLE)
    assert site.w1.was_charge_enabled_in_window(start, end) is False

    site.w1._entity_probed_state[site.w1.charger_status_sensor].append((end, CHARGING, {}))
    _CountingHistory.reads = 0
    later = end + timedelta(seconds=2)

    assert site.w1.was_charge_enabled_in_window(later - timedelta(days=1), later) is True
    assert _CountingHistory.reads < 100


def test_window_bounds():
    """A state lasts until the next entry: in force at the window start counts; one starting at `end` does not."""
    site = Site()
    w1 = site.w1
    site.set_status(w1, [(HISTORY_START, CHARGING), (_at(0), IDLE)])
    assert w1.was_charge_enabled_in_window(_at(-1), _at(10)) is True
    assert w1.was_charge_enabled_in_window(_at(0), _at(10)) is False

    site.set_status(w1, [(HISTORY_START, IDLE), (_at(10), CHARGING)])
    assert w1.was_charge_enabled_in_window(_at(0), _at(10)) is False
    assert w1.was_charge_enabled_in_window(_at(10), _at(10)) is False
    assert w1.was_charge_enabled_in_window(_at(0), _at(10.1)) is True
    assert w1.was_charge_enabled_in_window(HISTORY_START - timedelta(hours=1), _at(-1)) is False


# --------------------------------------------------------------------------------------
# D-1 (absorbed at the user's request) — an idle charger answers without a scan
# --------------------------------------------------------------------------------------


def test_idle_charger_answers_without_reading_the_whole_window():
    """Once read, the history is not read again: new entries only."""
    site = Site()
    start, end = _day_of_status(site.w1, IDLE)
    assert site.w1.was_charge_enabled_in_window(start, end) is False

    history = site.w1._entity_probed_state[site.w1.charger_status_sensor]
    history.append((end, IDLE, {}))
    _CountingHistory.reads = 0
    later = end + timedelta(seconds=2)

    assert site.w1.was_charge_enabled_in_window(later - timedelta(days=1), later) is False
    assert _CountingHistory.reads < 100


def _scan_reference(history, start: datetime, end: datetime) -> bool:
    """The rule, read entry by entry: an entry lasts until the next one; nothing before the first."""
    for i, (ts, state, _attr) in enumerate(history):
        next_ts = history[i + 1][0] if i + 1 < len(history) else None
        if state == CHARGING and ts < end and (next_ts is None or next_ts > start):
            return True
    return False


def test_runs_follow_appends_pruning_and_out_of_order_inserts():
    """The kept charge runs answer as a full read of the history would, whatever the writes."""
    import random

    rng = random.Random(564)
    site = Site()
    w1 = site.w1
    sensor = w1.charger_status_sensor
    site.set_status(w1, [(HISTORY_START, IDLE)])
    history = w1._entity_probed_state[sensor]
    t = HISTORY_START

    for step in range(600):
        draw = rng.random()
        state = rng.choice([CHARGING, IDLE, IDLE, None])
        if draw < 0.75:
            t = t + timedelta(seconds=rng.choice([1, 4, 4, 60]))
            w1._add_state_history(sensor, state, t, None, {})
        elif draw < 0.85:
            # an event older than the last poll lands inside the history
            w1._add_state_history(sensor, state, t - timedelta(seconds=rng.uniform(0.1, 30)), None, {})
        elif draw < 0.9:
            # the same time again replaces the last entry
            w1._add_state_history(sensor, state, t, None, {})
        elif draw < 0.93:
            # a write far in the past
            w1._add_state_history(sensor, state, t - timedelta(seconds=rng.uniform(61, 900)), None, {})
        elif len(history) > 2:
            history.pop(0)  # what the 3-day limit does

        for _ in range(3):
            a = HISTORY_START + timedelta(seconds=rng.uniform(-60, (t - HISTORY_START).total_seconds() + 60))
            b = a + timedelta(seconds=rng.choice([0, 3, 30, 600, 3600]))
            assert w1.was_charge_enabled_in_window(a, b) is _scan_reference(history, a, b), (step, a, b)


def test_runs_rebuilt_when_the_last_settled_entry_was_replaced_directly():
    """A write that skips `_add_state_history` (the last settled entry replaced in place) is caught: the runs are rebuilt."""
    site = Site()
    w1 = site.w1
    # `_at(0)` is settled (more than 60 s before the last entry); `_at(10)` is the recent tail
    site.set_status(w1, [(HISTORY_START, IDLE), (_at(0), IDLE), (_at(10), IDLE)])
    assert w1.was_charge_enabled_in_window(_at(-10), _at(5)) is False

    w1._entity_probed_state[w1.charger_status_sensor][1] = (_at(0), CHARGING, {})

    assert w1.was_charge_enabled_in_window(_at(-10), _at(5)) is True


@pytest.mark.parametrize("state", [IDLE, CHARGING])
def test_a_cycle_rewrites_do_not_rebuild_the_runs(state: str):
    """A cycle writes the status at its time, again at the same time, and at a time a little before (F-001, round 4)."""
    site = Site()
    w1 = site.w1
    sensor = w1.charger_status_sensor
    start, t = _day_of_status(w1, state)
    assert w1.was_charge_enabled_in_window(start, t) is (state == CHARGING)

    for _cycle in range(5):
        t = t + timedelta(seconds=4)
        w1._add_state_history(sensor, state, t, None, {})  # update_states
        w1._add_state_history(sensor, state, t, None, {})  # is_charger_faulted, is_charge_enabled(for_duration)
        w1._add_state_history(sensor, state, t - timedelta(seconds=1), None, {})  # an older cycle time
        _CountingHistory.reads = 0

        assert w1.was_charge_enabled_in_window(t - timedelta(minutes=30), t) is (state == CHARGING)
        assert _CountingHistory.reads < 100

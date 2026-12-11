"""QS-538: a 100 % target charges until the car itself stops asking for current.

Two holes closed (story `docs/stories/QS-538.story.md`):

- the fast path of a >= 100 % target closed on a Quiet Solar pause (zero power alone),
  or on the energy calculus;
- the "zero power" fallback of `is_car_stopped_asking_current` read the pause switch
  *now*: right after a resume following a Quiet Solar pause it saw "switch on + zero
  average power" and concluded "the car stopped", for every target.

The scenarios run real chargers (generic without status, OCPP, Wallbox) and a real car;
only the Home Assistant readings (status, pause switch, power, SOC sensor) come from a
small fake `World`, and the service calls are mocked.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytz

from custom_components.quiet_solar.const import (
    CHARGER_OFFER_MAX_UNKNOWN_STATE_S,
    CONF_CHARGER_PAUSE_RESUME_SWITCH,
    CONF_CHARGER_STATUS_SENSOR,
)
from custom_components.quiet_solar.ha_model.charger import (
    CHARGER_CHECK_REAL_POWER_WINDOW_S,
    CHARGER_START_RETRY_REARM_S,
    CHARGER_STOP_CAR_ASKING_FOR_CURRENT_TO_STOP_S,
    STATE_CMD_RETRY_NUMBER,
    QSChargerStatus,
    QSOCPPv16v201ChargePointStatus,
    WallboxChargerStatus,
)
from custom_components.quiet_solar.home_model.commands import CMD_AUTO_GREEN_ONLY, CMD_IDLE, copy_command
from tests.factories import (
    create_charge_percent_constraint,
    create_charger,
    create_ocpp_charger,
    make_charger_group,
    make_hass,
    make_home,
    make_real_car,
)
from tests.test_charger_coverage_deep import _create_wallbox_charger
from tests.utils.charger_harness import init_charger_states

T = datetime(2026, 12, 11, 12, 0, tzinfo=pytz.UTC)
TEN_MIN = CHARGER_CHECK_REAL_POWER_WINDOW_S
TWENTY_MIN = CHARGER_STOP_CAR_ASKING_FOR_CURRENT_TO_STOP_S
BUDGET_AMPS = 16

SUSPENDED_EV = QSOCPPv16v201ChargePointStatus.suspended_ev
SUSPENDED_EVSE = QSOCPPv16v201ChargePointStatus.suspended_evse
CHARGING = QSOCPPv16v201ChargePointStatus.charging


def _minutes(n: float) -> timedelta:
    return timedelta(minutes=n)


class World:
    """The Home Assistant readings of one charger and its car, at any time.

    `status` holds since `status_since` (`None`: the charger has no status reading);
    `status_history_known=False` makes the status *duration* unknown while the latest
    status stays readable (an OCPP charger without status history). Power is zero from
    `power_zero_since` on (`None`: the car draws power).
    """

    def __init__(self, hass, charger, car) -> None:
        self.charger = charger
        self.car = car
        self.status: str | None = None
        self.status_since: datetime = T - timedelta(hours=2)
        self.status_history_known = True
        self.switch_on: bool | None = True
        self.power_zero_since: datetime | None = None
        self.amps: float = BUDGET_AMPS
        self.soc: float | None = 100.0
        hass.states.get = MagicMock(side_effect=self._state)
        charger.get_last_state_value_duration = MagicMock(side_effect=self._status_duration)
        charger.get_sensor_latest_possible_valid_value = MagicMock(side_effect=self._latest_status)
        charger.get_average_power = MagicMock(side_effect=self._average_power)
        charger._can_use_group_power_sensor = MagicMock(return_value=False)
        charger.is_plugged = MagicMock(return_value=True)
        charger.is_not_plugged = MagicMock(return_value=False)
        charger.is_charger_unavailable = MagicMock(return_value=False)
        charger.is_charger_faulted = MagicMock(return_value=False)
        charger.get_charging_current = MagicMock(side_effect=lambda: self.amps)
        charger._do_update_charger_state = AsyncMock()
        charger.update_data_request = AsyncMock()
        charger.set_charging_current = AsyncMock()
        charger.set_charging_num_phases = AsyncMock(return_value=False)
        charger.start_charge = AsyncMock()
        charger.stop_charge = AsyncMock()
        charger.on_device_state_change = AsyncMock()
        charger.running_command = None
        charger.current_command = copy_command(CMD_AUTO_GREEN_ONLY)
        charger.qs_enable_device = True
        if car is not None:
            car.get_car_charge_percent_raw_sensor = MagicMock(side_effect=lambda time, tolerance_seconds=None: self.soc)
            car.is_soc_sensor_distrusted = MagicMock(return_value=False)
            car.is_in_soc_estimation_mode = MagicMock(return_value=False)
            car.is_car_charge_growing = MagicMock(return_value=False)
            car.setup_car_charge_target_if_needed = AsyncMock()

    def _state(self, entity_id):
        if entity_id == self.charger.charger_pause_resume_switch and self.switch_on is not None:
            return SimpleNamespace(
                entity_id=entity_id, state="on" if self.switch_on else "off", last_updated=T, attributes={}
            )
        if entity_id == self.charger.charger_status_sensor and self.status is not None:
            return SimpleNamespace(
                entity_id=entity_id, state=self.status, last_updated=self.status_since, attributes={}
            )
        return None

    def _status_duration(self, entity_id, states_vals, num_seconds_before, time, invert_val_probe=False, **_kw):
        if entity_id != self.charger.charger_status_sensor or self.status is None or not self.status_history_known:
            return None, []
        if (self.status in set(states_vals)) != invert_val_probe:
            return (time - self.status_since).total_seconds(), []
        return 0.0, []

    def _latest_status(self, entity_id, tolerance_seconds=None, time=None):
        if entity_id == self.charger.charger_status_sensor:
            return self.status
        return None

    def _average_power(self, num_seconds, time, use_fallback_command=True):
        if self.power_zero_since is not None and (time - self.power_zero_since).total_seconds() >= num_seconds:
            return 0.0
        return 3000.0


def _no_status_charger(hass, home, name: str = "nostatus"):
    return create_charger(
        hass,
        home,
        name=name,
        **{CONF_CHARGER_STATUS_SENSOR: None, CONF_CHARGER_PAUSE_RESUME_SWITCH: f"switch.{name}_pause_resume"},
    )


def _setup(kind: str = "generic", *, with_car: bool = True, hass=None, home=None, name: str | None = None):
    hass = hass if hass is not None else make_hass()
    home = home if home is not None else make_home()
    if kind == "generic":
        charger = _no_status_charger(hass, home, name=name or "nostatus")
    elif kind == "ocpp":
        charger = create_ocpp_charger(hass, home, name=name or "ocpp")
    else:
        charger = _create_wallbox_charger(hass, home, name=name or "wallbox")
    car = None
    if with_car:
        car = make_real_car(hass, home, name=f"car_{charger.name}")
        charger.attach_car(car, T - timedelta(hours=3))
    init_charger_states(charger, charge_state=False, amperage=charger.charger_default_idle_charge, num_phases=1)
    world = World(hass, charger, car)
    return charger, car, world


async def _qs_budget(charger, on: bool, time: datetime) -> None:
    """Quiet Solar's budget: give the charger current (`on`) or pause it (amps below minimum)."""
    cs = QSChargerStatus(charger)
    cs.budgeted_amp = BUDGET_AMPS if on else 0
    cs.budgeted_num_phases = 1
    cs.current_real_max_charging_amp = charger._expected_amperage.value
    cs.current_active_phase_number = 1
    await charger.charger_group.apply_budgets([cs], [cs], time)


async def _offer_charge(charger, world: World, since: datetime) -> None:
    """Quiet Solar offers current from `since`: budget on, then the charger confirms it."""
    world.switch_on = True
    await _qs_budget(charger, True, since)
    assert charger._charge_offered_since == since


async def _qs_pause(charger, world: World, at: datetime) -> None:
    """Quiet Solar pauses the charge (not enough surplus): the switch goes off, 0 W."""
    await _qs_budget(charger, False, at)
    world.switch_on = False
    world.power_zero_since = at
    if world.status is not None:
        world.status = SUSPENDED_EVSE
        world.status_since = at
    await charger._ensure_correct_state(at)


def _SocConstraint(current_value: float, target_value: float):
    """A real SOC constraint (met at 99.5 % for 100) with a short history.

    The short history keeps the callback on its plain "use the sensor" path.
    """
    ct = create_charge_percent_constraint(time=T - _minutes(5), initial_value=current_value, target_value=target_value)
    ct.first_value_update = T - _minutes(5)
    ct.last_value_update = T - _minutes(1)
    ct.last_value_change_update = T - _minutes(5)
    return ct


def _setup_soc_callback(charger, delta_added: float = 0.0) -> None:
    charger._compute_added_charge_update = MagicMock(return_value=delta_added)
    charger.charger_group.dyn_handle = AsyncMock()


# --------------------------------------------------------------------------------------
# AC-1 — a Quiet Solar pause at 100 % read does not complete a 100 % target
# --------------------------------------------------------------------------------------


async def test_qs_pause_at_100_percent_does_not_complete():
    charger, _car, world = _setup("ocpp")
    world.status, world.status_since = CHARGING, T - _minutes(90)
    await _offer_charge(charger, world, T - _minutes(90))
    await _qs_pause(charger, world, T - _minutes(15))

    assert charger.is_car_charged(T, 100, 100, True, strict_full_target=True) == (False, 99)


async def test_qs_pause_ocpp_other_status_does_not_complete():
    """OCPP without status history: the status test gives no answer, the fallback decides."""
    charger, _car, world = _setup("ocpp")
    world.status, world.status_since = CHARGING, T - _minutes(90)
    await _offer_charge(charger, world, T - _minutes(90))
    await _qs_pause(charger, world, T - _minutes(15))
    world.status_history_known = False
    # SuspendedEVSE counts as "charge enabled" in OCPP: only the offer tracker stops the fallback
    assert charger.is_charge_enabled(T) is True

    assert charger.is_car_charged(T, 100, 100, True, strict_full_target=True) == (False, 99)


async def test_soc_callback_qs_pause_keeps_constraint():
    charger, _car, world = _setup("ocpp")
    world.status, world.status_since = CHARGING, T - _minutes(90)
    await _offer_charge(charger, world, T - _minutes(90))
    await _qs_pause(charger, world, T - _minutes(15))
    _setup_soc_callback(charger)
    ct = _SocConstraint(current_value=99, target_value=100)

    result, do_continue_constraint = await charger.constraint_update_value_callback_percent_soc(ct, T)

    assert result == 99
    assert do_continue_constraint is True


# --------------------------------------------------------------------------------------
# AC-2 — a resume after a Quiet Solar pause is not a car stop (charger without status)
# --------------------------------------------------------------------------------------


async def _pause_then_resume(charger, world: World) -> datetime:
    """Offer for an hour, a 25 min Quiet Solar pause, then a confirmed resume 8 min ago."""
    await _offer_charge(charger, world, T - _minutes(95))
    await _qs_pause(charger, world, T - _minutes(33))
    resume = T - _minutes(8)
    await _qs_budget(charger, True, resume)  # switch still off: start_charge is launched
    assert charger._charge_offered_since is None
    world.switch_on = True  # the charger follows; the car does not draw (power still 0)
    await charger._ensure_correct_state(resume)
    assert charger._charge_offered_since == resume
    return resume


async def test_resume_after_pause_is_not_a_car_stop():
    charger, _car, world = _setup("generic")
    resume = await _pause_then_resume(charger, world)

    assert charger.is_car_stopped_asking_current(T) is not True
    assert charger.is_car_stopped_asking_current(T, for_duration=TEN_MIN) is not True

    # the stop probe, run by ensure_correct_state, does not cut the charger
    await charger.ensure_correct_state(T)
    assert charger._expected_charge_state.value is True
    assert charger._charge_offered_since == resume

    world.soc = 100
    assert charger.is_car_charged(T, 100, 100, True, strict_full_target=True) == (False, 99)


async def test_resume_after_pause_below_100_not_completed():
    charger, _car, world = _setup("generic")
    await _pause_then_resume(charger, world)
    world.soc = 78

    assert charger.is_car_charged(T, 78, 80, True, strict_full_target=True) == (False, 78)
    assert charger.is_car_charged(T, 78, 80, True) == (False, 78)


async def test_full_car_after_pause_completes_once_offered_10_min():
    charger, _car, world = _setup("generic")
    resume = await _pause_then_resume(charger, world)
    later = resume + _minutes(10)
    await charger.ensure_correct_state(later)

    assert charger.is_car_stopped_asking_current(later, for_duration=TEN_MIN) is True
    assert charger.is_car_charged(later, 100, 100, True, strict_full_target=True) == (True, 100)


# --------------------------------------------------------------------------------------
# AC-3 — the car refuses while Quiet Solar offers: the fast path closes after 10 min
# --------------------------------------------------------------------------------------


async def test_ocpp_suspended_ev_10_min_completes():
    charger, _car, world = _setup("ocpp")
    world.status, world.status_since = CHARGING, T - _minutes(60)
    await _offer_charge(charger, world, T - _minutes(60))
    world.status, world.status_since = SUSPENDED_EV, T - _minutes(10)
    world.power_zero_since = T - _minutes(10)

    assert charger.is_car_charged(T, 99, 100, True, strict_full_target=True) == (True, 100)


async def test_wallbox_waiting_for_car_10_min_completes():
    charger, _car, world = _setup("wallbox")
    world.status, world.status_since = WallboxChargerStatus.CHARGING.value, T - _minutes(60)
    await _offer_charge(charger, world, T - _minutes(60))
    world.status, world.status_since = WallboxChargerStatus.WAITING_FOR_CAR.value, T - _minutes(10)
    world.power_zero_since = T - _minutes(10)

    assert charger.is_car_charged(T, 99, 100, True, strict_full_target=True) == (True, 100)


async def test_generic_zero_power_10_min_completes():
    charger, _car, world = _setup("generic")
    await _offer_charge(charger, world, T - _minutes(15))
    world.power_zero_since = T - _minutes(10)

    assert charger.is_car_charged(T, 99, 100, True, strict_full_target=True) == (True, 100)


@pytest.mark.parametrize(
    ("kind", "charging", "refusing"),
    [
        ("ocpp", CHARGING, SUSPENDED_EV),
        ("wallbox", WallboxChargerStatus.CHARGING.value, WallboxChargerStatus.WAITING_FOR_CAR.value),
        ("generic", None, None),
    ],
)
async def test_car_stopped_less_than_10_min_stays_open(kind, charging, refusing):
    charger, _car, world = _setup(kind)
    world.status, world.status_since = charging, T - _minutes(60)
    await _offer_charge(charger, world, T - _minutes(60))
    if refusing is not None:
        world.status, world.status_since = refusing, T - _minutes(9)
    world.power_zero_since = T - _minutes(9)

    assert charger.is_car_charged(T, 99, 100, True, strict_full_target=True) == (False, 99)


# --------------------------------------------------------------------------------------
# AC-4 — a reading below 100 % only closes on the 20 min path
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("reading", [98, 99])
async def test_reading_below_100_needs_the_20_min_path(reading):
    charger, _car, world = _setup("ocpp")
    world.status, world.status_since = CHARGING, T - _minutes(90)
    await _offer_charge(charger, world, T - _minutes(90))
    world.soc = reading
    world.status, world.status_since = SUSPENDED_EV, T - _minutes(10)

    assert charger.is_car_charged(T, reading, 100, True, strict_full_target=True) == (False, reading)

    world.status_since = T - _minutes(20)
    assert charger.is_car_charged(T, reading, 100, True, strict_full_target=True) == (True, 100)


# --------------------------------------------------------------------------------------
# AC-5 — at the SOC callback level
# --------------------------------------------------------------------------------------


async def _car_refusing_since(charger, world: World, minutes: float) -> None:
    world.status, world.status_since = CHARGING, T - _minutes(90)
    await _offer_charge(charger, world, T - _minutes(90))
    world.status, world.status_since = SUSPENDED_EV, T - _minutes(minutes)
    world.power_zero_since = T - _minutes(minutes)


async def test_soc_callback_raw_100_completes_despite_capped_value():
    charger, _car, world = _setup("ocpp")
    await _car_refusing_since(charger, world, 10)
    _setup_soc_callback(charger, delta_added=0.3)
    ct = _SocConstraint(current_value=99, target_value=100)

    result, do_continue_constraint = await charger.constraint_update_value_callback_percent_soc(ct, T)

    assert (result, do_continue_constraint) == (100, False)


@pytest.mark.parametrize("raw_soc", [None, 97])
async def test_soc_callback_high_calculus_does_not_complete(raw_soc):
    charger, _car, world = _setup("ocpp")
    await _car_refusing_since(charger, world, 10)
    world.soc = raw_soc
    _setup_soc_callback(charger, delta_added=2)  # result_calculus = 99 + 2 = 101
    ct = _SocConstraint(current_value=99, target_value=100)

    result, do_continue_constraint = await charger.constraint_update_value_callback_percent_soc(ct, T)

    assert result == (99 if raw_soc is None else 97)
    assert do_continue_constraint is True


@pytest.mark.parametrize("untrusted", ["estimation", "distrusted"])
@pytest.mark.parametrize(("stopped_minutes", "expected"), [(10, (99, True)), (20, (100, False))])
async def test_untrusted_soc_uses_path1_only(untrusted, stopped_minutes, expected):
    charger, car, world = _setup("ocpp")
    await _car_refusing_since(charger, world, stopped_minutes)
    if untrusted == "estimation":
        car.is_in_soc_estimation_mode = MagicMock(return_value=True)
        car.accumulate_soc_delta = MagicMock(return_value=99.0)
    else:
        car.is_soc_sensor_distrusted = MagicMock(return_value=True)
    _setup_soc_callback(charger)
    ct = _SocConstraint(current_value=99, target_value=100)

    assert await charger.constraint_update_value_callback_percent_soc(ct, T) == expected


async def test_no_car_has_no_fast_path():
    charger, _car, world = _setup("ocpp", with_car=False)
    world.status, world.status_since = SUSPENDED_EV, T - _minutes(10)
    charger._charge_offered_since = T - _minutes(60)

    assert charger.is_car_stopped_asking_current(T, for_duration=TEN_MIN) is True
    assert charger.is_car_charged(T, 100, 100, True, strict_full_target=True) == (False, 99)
    with pytest.raises(TypeError):
        charger.is_car_charged(T, 100, 100, True, result_calculus=101.0)


# --------------------------------------------------------------------------------------
# AC-6 — `for_duration`, the offer-gated fallback, the offer tracker's lifecycle
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["ocpp", "generic"])
async def test_stopped_asking_current_for_duration_is_honoured(kind):
    charger, _car, world = _setup(kind)
    if kind == "ocpp":
        world.status, world.status_since = CHARGING, T - _minutes(60)
    await _offer_charge(charger, world, T - _minutes(60))
    if kind == "ocpp":
        world.status, world.status_since = SUSPENDED_EV, T - _minutes(15)
    world.power_zero_since = T - _minutes(15)

    assert charger.is_car_stopped_asking_current(T, for_duration=TEN_MIN) is True
    assert charger.is_car_stopped_asking_current(T) is False
    assert charger.is_car_stopped_asking_current(T, for_duration=TWENTY_MIN) is False

    later = T + _minutes(5)
    assert charger.is_car_stopped_asking_current(later) is True


async def test_zero_power_fallback_requires_offer():
    charger, _car, world = _setup("generic")
    world.power_zero_since = T - _minutes(60)
    world.switch_on = True

    charger._charge_offered_since = None
    assert charger.is_car_stopped_asking_current(T) is None
    assert charger.is_car_stopped_asking_current(T, for_duration=TEN_MIN) is None

    charger._charge_offered_since = T - _minutes(15)
    assert charger.is_car_stopped_asking_current(T) is None
    assert charger.is_car_stopped_asking_current(T, for_duration=TEN_MIN) is True

    charger._charge_offered_since = T - _minutes(20)
    assert charger.is_car_stopped_asking_current(T) is True


async def test_status_path_does_not_read_the_offer():
    charger, _car, world = _setup("ocpp")
    world.status, world.status_since = SUSPENDED_EV, T - _minutes(25)
    charger._charge_offered_since = None

    assert charger.is_car_stopped_asking_current(T) is True
    assert charger.is_car_stopped_asking_current(T, for_duration=TEN_MIN) is True


async def test_charge_offered_since_lifecycle():
    charger, _car, world = _setup("generic")
    assert charger._charge_offered_since is None

    # posed by the steady "allowed and wanted" branch, kept on the next cycles
    await _offer_charge(charger, world, T - _minutes(60))
    await charger._ensure_correct_state(T - _minutes(50), probe_only=True)
    assert charger._charge_offered_since == T - _minutes(60)

    # a budget pause clears it, a budget resume clears it again (the charger state is
    # unknown here, so that only the budget change can clear it)
    await _qs_budget(charger, False, T - _minutes(40))
    assert charger._charge_offered_since is None
    world.switch_on = None
    charger._charge_offered_since = T - _minutes(40)
    await _qs_budget(charger, True, T - _minutes(30))
    assert charger._charge_offered_since is None


async def test_offer_posed_when_the_car_refuses_from_the_start():
    charger, _car, world = _setup("ocpp")
    world.status, world.status_since = SUSPENDED_EV, T - _minutes(5)
    world.power_zero_since = T - _minutes(5)

    await _offer_charge(charger, world, T - _minutes(5))

    assert charger._charge_offered_since == T - _minutes(5)


async def _offered(kind: str = "generic"):
    charger, car, world = _setup(kind)
    await _offer_charge(charger, world, T - _minutes(60))
    return charger, car, world


async def test_offer_cleared_by_qs376_rearm():
    charger, _car, world = await _offered()
    world.switch_on = None  # the charger state is unknown: only the re-arm may clear
    state = charger._expected_charge_state
    state._num_launched = STATE_CMD_RETRY_NUMBER + 1
    state.last_time_set = T - timedelta(seconds=CHARGER_START_RETRY_REARM_S)

    await charger._ensure_correct_state(T)

    assert charger._expected_charge_state.value is False
    assert charger._charge_offered_since is None


@pytest.mark.parametrize("cause", ["idle_command", "state_reset"])
async def test_offer_cleared_by_probe_without_car_stop(cause):
    charger, _car, _world = await _offered()
    if cause == "idle_command":
        charger.current_command = copy_command(CMD_IDLE)
    else:
        charger._inner_amperage = None

    charger._probe_and_enforce_stopped_charge_command_state(T, command=charger.current_command)

    assert charger._expected_charge_state.value is False
    assert charger._charge_offered_since is None


async def test_offer_cleared_by_reset_and_state_machine_reset():
    charger, _car, _world = await _offered()
    charger._reset_state_machine()
    assert charger._charge_offered_since is None

    charger._charge_offered_since = T
    charger.reset()
    assert charger._charge_offered_since is None


async def test_offer_cleared_at_unplug_without_car():
    """The car was taken by another charger: no `reset()` runs at this charger's unplug."""
    charger, car, _world = await _offered()
    charger.detach_car()
    assert charger._charge_offered_since is not None
    charger._seen_plugged = True
    charger.is_not_plugged = MagicMock(return_value=True)
    charger.is_plugged = MagicMock(return_value=False)
    charger.probe_for_possible_needed_reboot = MagicMock(return_value=False)
    charger.set_max_charging_current = AsyncMock(return_value=True)
    charger.reboot = AsyncMock()
    car.get_car_charge_percent = lambda time=None, *a, **kw: 40.0

    await charger.check_load_activity_and_constraints(T)

    assert charger._charge_offered_since is None


@pytest.mark.parametrize(("switch_on", "cleared"), [(False, True), (None, False)])
async def test_offer_cleared_when_charge_is_disabled_but_wanted(switch_on, cleared):
    charger, _car, world = await _offered()
    world.switch_on = switch_on  # switched off by hand (False) or unknown (None)

    await charger._ensure_correct_state(T, probe_only=True)

    assert charger._expected_charge_state.value is True
    assert (charger._charge_offered_since is None) is cleared


async def test_offer_kept_when_probe_cuts_a_stopped_car():
    charger, _car, world = await _offered()
    world.power_zero_since = T - _minutes(25)
    world.amps = charger.charger_default_idle_charge  # stop_charge follows in the same call

    res, handled, _ = await charger.ensure_correct_state(T)

    assert handled is True
    assert charger._expected_charge_state.value is False
    charger.stop_charge.assert_awaited()
    assert charger._charge_offered_since == T - _minutes(60)
    # the next resume clears the kept offer
    world.switch_on = None
    await _qs_budget(charger, True, T + _minutes(1))
    assert charger._charge_offered_since is None


async def test_offer_cleared_when_charger_unavailable():
    charger, _car, _world = await _offered()
    charger.is_charger_unavailable = MagicMock(return_value=True)

    assert await charger.ensure_correct_state(T) == (None, False, None)

    assert charger._charge_offered_since is None


@pytest.mark.parametrize("cause", ["faulted", "disabled"])
async def test_offer_cleared_when_group_skips_the_charger(cause):
    charger, _car, _world = await _offered()
    if cause == "faulted":
        charger.is_charger_faulted = MagicMock(return_value=True)
    else:
        charger.qs_enable_device = False

    actionable, _ = await charger.charger_group.ensure_correct_state(T)

    assert actionable == []
    assert charger._charge_offered_since is None


async def test_offer_cleared_while_waiting_for_a_reboot():
    charger, _car, _world = await _offered()
    charger._asked_for_reboot_at_time = T - _minutes(2)
    charger.check_if_reboot_happened = AsyncMock(return_value=False)

    assert await charger._ensure_correct_state(T) is False

    assert charger._charge_offered_since is None


CYCLE = timedelta(seconds=7)


async def _cycles(charger, start: datetime, end: datetime) -> None:
    """Run `_ensure_correct_state` every load-management cycle from `start` to `end` included."""
    t = start
    while t <= end:
        await charger._ensure_correct_state(t, probe_only=True)
        t += CYCLE


async def test_offer_cleared_when_charge_state_stays_unknown():
    charger, _car, world = await _offered()
    offered_since = charger._charge_offered_since
    world.switch_on = None
    unknown_from = T - _minutes(5)
    limit = timedelta(seconds=CHARGER_OFFER_MAX_UNKNOWN_STATE_S)

    await _cycles(charger, unknown_from, unknown_from + limit - CYCLE)
    assert charger._charge_offered_since == offered_since  # a blip keeps the offer

    # known again: the unknown clock restarts
    world.switch_on = True
    known = unknown_from + limit
    await charger._ensure_correct_state(known, probe_only=True)
    assert charger._charge_state_unknown_since is None
    world.switch_on = None
    await _cycles(charger, known + CYCLE, known + limit)
    assert charger._charge_offered_since == offered_since

    # unknown for the whole limit: an outage, the offer is interrupted
    await charger._ensure_correct_state(known + CYCLE + limit, probe_only=True)
    assert charger._charge_offered_since is None


async def test_two_separate_unknown_blips_keep_the_offer():
    """F-010: cycles that never read the charge state do not count as unknown time."""
    charger, _car, world = await _offered()
    offered_since = charger._charge_offered_since
    world.switch_on = None
    await charger._ensure_correct_state(T - _minutes(4), probe_only=True)
    # three minutes without any state read (a command in progress, a short unplug...)
    await charger._ensure_correct_state(T - _minutes(1), probe_only=True)

    assert charger._charge_offered_since == offered_since


async def test_unknown_state_during_a_phase_mismatch_ends_the_offer():
    """F-011: an outage that also blanks the phase switch still interrupts the offer."""
    charger, _car, world = await _offered()
    charger._expected_num_active_phases.set(3, T - _minutes(10))  # the charger reads 1 phase
    assert charger.current_num_phases != charger._expected_num_active_phases.value
    world.switch_on = None
    start = T - _minutes(2)

    limit = start + timedelta(seconds=CHARGER_OFFER_MAX_UNKNOWN_STATE_S)
    await _cycles(charger, start, limit - CYCLE)
    assert charger._charge_offered_since is not None  # under the limit: a blip
    await charger._ensure_correct_state(limit, probe_only=True)

    assert charger._charge_offered_since is None


@pytest.mark.parametrize("refusing_minutes", [10, 15, 25])
async def test_qs403_guard_wins_over_the_fast_path(refusing_minutes):
    """F-012: a trusted reading far below target (QS-403) keeps the 100 % target open.

    From the 10th minute of refusal on, before the 20 min path (where the guard itself
    runs) is reached: the SOC callback asks every cycle.
    """
    charger, _car, world = _setup("ocpp")
    world.status, world.status_since = CHARGING, T - _minutes(90)
    await _offer_charge(charger, world, T - _minutes(90))
    world.status, world.status_since = SUSPENDED_EV, T - _minutes(refusing_minutes)
    world.soc = 100  # the raw sensor reads 100, the constraint's value lags at 90

    assert charger.is_car_stopped_asking_current(T, for_duration=TEN_MIN) is True
    assert charger.is_car_charged(T, 90, 100, True, strict_full_target=True) == (False, 90)
    # within the guard's margin, a raw 100 % closes it
    assert charger.is_car_charged(T, 96, 100, True, strict_full_target=True) == (True, 100)


async def test_offer_survives_reattach():
    charger, car, _world = await _offered()

    charger.detach_car()
    charger.attach_car(car, T - _minutes(1))

    assert charger._charge_offered_since == T - _minutes(60)


# --------------------------------------------------------------------------------------
# AC-7 — the callers that are not the running charge keep today's >= 100 % rule
# --------------------------------------------------------------------------------------


async def test_non_strict_callers_keep_todays_rule():
    charger, _car, world = _setup("ocpp")
    charger.is_car_stopped_asking_current = MagicMock(return_value=False)
    world.power_zero_since = T - _minutes(10)
    world.soc = 98

    # the agenda-removal caller: >= 98 % and zero power for 10 min closes
    assert charger.is_car_charged(T, 98, 100, True) == (True, 100)
    assert charger.is_car_charged(T, 97, 100, True) == (False, 97)
    world.power_zero_since = None
    assert charger.is_car_charged(T, 99, 100, True) == (False, 99)

    # the person caller: tolerance of 1.2 %
    assert charger.is_car_charged(T, 99, 100, True, accept_bigger_tolerance=True) == (True, 100)
    assert charger.is_car_charged(T, 98, 100, True, accept_bigger_tolerance=True) == (False, 98)


# --------------------------------------------------------------------------------------
# AC-8 — a group: another charger's dyn_handle probes B before B's own SOC callback
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(("target", "reading"), [(80, 78), (100, 98)])
async def test_group_probe_before_callback_still_completes(target, reading):
    hass = make_hass()
    home = make_home()
    a, _car_a, world_a = _setup("generic", hass=hass, home=home, name="charger_a")
    b, _car_b, world_b = _setup("generic", hass=hass, home=home, name="charger_b")
    states = {}
    for world in (world_a, world_b):
        states[world.charger.charger_pause_resume_switch] = world
    hass.states.get = MagicMock(side_effect=lambda eid: states[eid]._state(eid) if eid in states else None)
    group = make_charger_group(home, [a, b])
    for charger in (a, b):
        charger.father_device.charger_group = group
    assert group._chargers == [a, b]

    await _offer_charge(b, world_b, T - _minutes(20))
    world_b.power_zero_since = T - _minutes(20)
    world_b.amps = b.charger_default_idle_charge  # stop_charge leaves in the same call
    world_b.soc = reading
    await _offer_charge(a, world_a, T - _minutes(20))

    # A's SOC callback ends with the group's dyn_handle, which probes B first
    await group.dyn_handle(T)
    assert b._expected_charge_state.value is False
    b.stop_charge.assert_awaited()
    assert b._charge_offered_since == T - _minutes(20)

    # B's own callback in the same cycle: its switch is still on (non-blocking stop)
    _setup_soc_callback(b)
    ct = _SocConstraint(current_value=reading, target_value=target)
    result, do_continue_constraint = await b.constraint_update_value_callback_percent_soc(ct, T)

    assert (result, do_continue_constraint) == (target, False)

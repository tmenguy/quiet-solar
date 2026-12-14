import bisect
import copy
import logging
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from datetime import time as dt_time
from enum import StrEnum
from typing import Any, TypeIs

import pytz
from haversine import Unit, haversine
from homeassistant.components import homeassistant, number
from homeassistant.components.button import SERVICE_PRESS

try:
    from homeassistant.components.wallbox.const import ChargerStatus as WallboxChargerStatus
except ImportError, ModuleNotFoundError:

    class WallboxChargerStatus(StrEnum):  # type: ignore[no-redef]
        """Charger status description (fallback when wallbox package is not installed)."""

        CHARGING = "Charging"
        DISCHARGING = "Discharging"
        PAUSED = "Paused"
        SCHEDULED = "Scheduled"
        WAITING_FOR_CAR = "Waiting for car demand"
        WAITING = "Waiting"
        DISCONNECTED = "Disconnected"
        ERROR = "Error"
        READY = "Ready"
        LOCKED = "Locked"
        LOCKED_CAR_CONNECTED = "Locked, car connected"
        UPDATING = "Updating"
        WAITING_IN_QUEUE_POWER_SHARING = "Waiting in queue by Power Sharing"
        WAITING_IN_QUEUE_POWER_BOOST = "Waiting in queue by Power Boost"
        WAITING_MID_FAILED = "Waiting MID failed"
        WAITING_MID_SAFETY = "Waiting MID safety margin exceeded"
        WAITING_IN_QUEUE_ECO_SMART = "Waiting in queue by Eco-Smart"
        UNKNOWN = "Unknown"


from homeassistant.const import (
    ATTR_ENTITY_ID,
    SERVICE_TURN_OFF,
    SERVICE_TURN_ON,
    STATE_OFF,
    STATE_ON,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
    Platform,
)
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry, entity_registry
from homeassistant.util import slugify

from .dynamic_group import QSDynamicGroup


class QSOCPPv16v201ChargePointStatus(StrEnum):
    """
    Status reported in StatusNotification.req. A status can be reported for
    the Charge Point main controller (connectorId = 0) or for a specific
    connector. Status for the Charge Point main controller is a subset of the
    enumeration: Available, Unavailable or Faulted.

    States considered Operative are: Available, Preparing, Charging,
    SuspendedEVSE, SuspendedEV, Finishing, Reserved.
    States considered Inoperative are: Unavailable, Faulted.
    """

    # v1.6
    available = "Available"
    preparing = "Preparing"
    charging = "Charging"
    suspended_evse = "SuspendedEVSE"
    suspended_ev = "SuspendedEV"
    finishing = "Finishing"
    reserved = "Reserved"
    unavailable = "Unavailable"
    faulted = "Faulted"

    # v2.0.1
    ev_connected = "EVConnected"
    idle = "Idle"  # seems like a synonym of Available

    """
    Status reported in StatusNotification.req. A status can be reported for
    the Charge Point main controller (connectorId = 0) or for a specific
    connector. Status for the Charge Point main controller is a subset of the
    enumeration Available, Unavailable or Faulted.

    States considered Operative are Available, Preparing, Charging,
    SuspendedEVSE, SuspendedEV, Finishing, Reserved.
    States considered Inoperative are Unavailable, Faulted.
    """

    occupied = "Occupied"


from ..const import (
    CAR_CHARGE_NO_POWER_ERROR,
    CAR_CHARGE_TYPE_AS_FAST_AS_POSSIBLE,
    CAR_CHARGE_TYPE_CALENDAR,
    CAR_CHARGE_TYPE_FAULTED,
    CAR_CHARGE_TYPE_MANUAL,
    CAR_CHARGE_TYPE_MANUAL_AS_FAST_AS_POSSIBLE,
    CAR_CHARGE_TYPE_NOT_CHARGING,
    CAR_CHARGE_TYPE_NOT_PLUGGED,
    CAR_CHARGE_TYPE_PERSON_AUTOMATED,
    CAR_CHARGE_TYPE_SOLAR_AFTER_BATTERY,
    CAR_CHARGE_TYPE_SOLAR_PRIORITY_BEFORE_BATTERY,
    CAR_CHARGE_TYPE_TARGET_MET,
    CAR_HARD_WIRED_CHARGER,
    CHARGE_TIME_CONSTRAINTS_CLEARED,
    CHARGER_NO_CAR_CONNECTED,
    CHARGER_OFFER_MAX_UNKNOWN_STATE_S,
    CHARGER_RAW_SOC_TOLERANCE_S,
    CONF_CALENDAR,
    CONF_CAR_CHARGER_MAX_CHARGE,
    CONF_CAR_CHARGER_MIN_CHARGE,
    CONF_CAR_IS_INVITED,
    CONF_CHARGER_CHARGING_CURRENT_SENSOR,
    CONF_CHARGER_CONSUMPTION,
    CONF_CHARGER_DEVICE_OCPP,
    CONF_CHARGER_DEVICE_WALLBOX,
    CONF_CHARGER_LATITUDE,
    CONF_CHARGER_LONGITUDE,
    CONF_CHARGER_MAX_CHARGE,
    CONF_CHARGER_MAX_CHARGING_CURRENT_NUMBER,
    CONF_CHARGER_MIN_CHARGE,
    CONF_CHARGER_PAUSE_RESUME_SWITCH,
    CONF_CHARGER_PLUGGED,
    CONF_CHARGER_REBOOT_BUTTON,
    CONF_CHARGER_STATUS_SENSOR,
    CONF_CHARGER_THREE_TO_ONE_PHASE_SWITCH,
    CONF_DEVICE_EFFICIENCY,
    CONSTRAINT_FORECASTED_PERSON_KEY,
    CONSTRAINT_ORIGINATOR_AGENDA,
    CONSTRAINT_ORIGINATOR_FILLER,
    CONSTRAINT_ORIGINATOR_KEY,
    CONSTRAINT_ORIGINATOR_MANUAL,
    CONSTRAINT_ORIGINATOR_PERSON,
    CONSTRAINT_ORIGINATOR_USER_OVERRIDE,
    CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
    CONSTRAINT_TYPE_FILLER,
    CONSTRAINT_TYPE_MANDATORY_AS_FAST_AS_POSSIBLE,
    CONSTRAINT_TYPE_MANDATORY_END_TIME,
    DEVICE_STATUS_CHANGE_ERROR,
    FORCE_CAR_NO_CHARGER_CONNECTED,
    PERSON_NOTIFY_REASON_DAILY_CHARGER_CONSTRAINTS,
    SENSOR_CONSTRAINT_SENSOR_CHARGE,
    STORAGE_KEY_ATTACHED_CAR_BEST_SCORE,
    STORAGE_KEY_ATTACHED_CAR_BEST_SCORE_CAR_NAME,
    STORAGE_KEY_ATTACHED_CAR_BEST_SCORE_PLUG_STATE,
    STORAGE_KEY_ATTACHED_CAR_BEST_SCORE_SAVED_AT,
    STORAGE_KEY_USER_PIN_PLUG_STATE,
    STORAGE_KEY_USER_PIN_SAVED_AT,
    USER_ORIGINATED_CAR_NAME,
    USER_ORIGINATED_CHARGE_TIME,
    USER_ORIGINATED_CHARGER_NAME,
    CONF_TYPE_NAME_QSChargerGeneric,
    CONF_TYPE_NAME_QSChargerOCPP,
    CONF_TYPE_NAME_QSChargerWallbox,
)
from ..ha_model.car import QSCar
from ..ha_model.device import HADeviceMixin, get_median_sensor
from ..home_model.commands import (
    CMD_AUTO_FROM_CONSIGN,
    CMD_AUTO_GREEN_CAP,
    CMD_AUTO_GREEN_CONSIGN,
    CMD_AUTO_GREEN_ONLY,
    CMD_AUTO_PRICE,
    CMD_ON,
    LoadCommand,
    copy_command,
    copy_command_and_change_type,
)
from ..home_model.constraints import (
    DATETIME_MAX_UTC,
    LoadConstraint,
    MultiStepsPowerLoadConstraint,
    MultiStepsPowerLoadConstraintChargePercent,
)
from ..home_model.home_utils import add_amps, are_amps_equal, diff_amps, get_average_time_series
from ..home_model.load import AbstractLoad

_LOGGER = logging.getLogger(__name__)


CHARGER_MAX_POWER_AMPS_PRECISION_W = 100  # 100W precision for power
CHARGER_MIN_REBOOT_DURATION_S = 120


CHARGER_SOC_TARGET_TOLERANCE_PERCENT = 1.2
CHARGER_SOC_TARGET_TOLERANCE_WH = 1100.0


CHARGER_STATE_REFRESH_INTERVAL_S = 14
CHARGER_ADAPTATION_WINDOW_S = 45
CHARGER_CHECK_STATE_WINDOW_S = 15
CHARGER_BOOT_TIME_DATA_EXPIRATION_S = 120
# QS-564: status entries older than this before the last one are frozen into the kept charge runs;
# the cycle's own writes (same time again, a time a little older) land after them.
CHARGER_STATUS_RUNS_SETTLE_S = 60


CHARGER_STOP_CAR_ASKING_FOR_CURRENT_TO_STOP_S = 20 * 60  # to be sure the car is not asking for current anymore

CHARGER_CHECK_REAL_POWER_WINDOW_S = (
    CHARGER_STOP_CAR_ASKING_FOR_CURRENT_TO_STOP_S // 2
)  # to check for a window below the stop asking for current time
CHARGER_CHECK_REAL_POWER_MIN_SOC_DIFF_PERCENT = 5.0


# QS-416: no longer an attach lock — only the denominator of the plug-sync score
# (`plug_time_bump`) in `get_car_score`. Kept under its historical name.
CAR_CHARGER_LONG_RELATIONSHIP_S = 60 * 60
CHARGER_LONG_CONNECTION_S = 60 * 20
# QS-416: a car with GPS within this radius of the charger gets the top score tier.
CAR_CHARGER_PROXIMITY_RADIUS_M = 10.0
# QS-416: a car within this radius is assumed plugged even if its sensor is not "on"
# (replacement plug bonus, never added to a real "on").
CAR_CHARGER_PLUG_PROXY_RADIUS_M = 3.0
# QS-416: `get_car_score` tier spans. Each sub-score must stay strictly below its
# span, so no tier overflows into the next one (see `get_car_score`).
CAR_SCORE_PLUG_SPAN = 10.0
CAR_SCORE_PLUG_TIME_SPAN = 10000.0
CAR_SCORE_DIST_SPAN = 1000.0
CAR_SCORE_SYNC_OK_SPAN = 10.0
CAR_SCORE_PROXIMITY_SPAN = 10.0
# the manual car selection score; also the upper bound of a persisted floor
CAR_SCORE_MAX = (
    CAR_SCORE_PLUG_TIME_SPAN
    * CAR_SCORE_DIST_SPAN
    * CAR_SCORE_SYNC_OK_SPAN
    * CAR_SCORE_PLUG_SPAN
    * CAR_SCORE_PROXIMITY_SPAN
)


STATE_CMD_RETRY_NUMBER = 3
STATE_CMD_TIME_BETWEEN_RETRY_S = CHARGER_STATE_REFRESH_INTERVAL_S * 3

CHARGER_TIME_BETWEEN_DATA_REQUEST_S = CHARGER_STATE_REFRESH_INTERVAL_S + CHARGER_STATE_REFRESH_INTERVAL_S // 2

# QS-346: how long `is_charger_faulted` must hold continuously before the household is
# alerted. `_unknown_state_vals` also bundles STATE_UNKNOWN / STATE_UNAVAILABLE, which
# blip on every integration reload or brief connection loss; a genuine fault does not
# flap, so the debounce costs two minutes on a real fault but suppresses noise alerts.
CHARGER_FAULT_NOTIFY_DEBOUNCE_S = 120


TIME_OK_BETWEEN_CHANGING_CHARGER_STATE_FROM_OFF_TO_ON_S = 60 * 10
TIME_OK_BETWEEN_CHANGING_CHARGER_STATE_FROM_ON_TO_OFF_S = 60 * 20
TIME_OK_BETWEEN_BUDGET_RESET_S = (
    20 * 60
)  # to check if a car is now really more important than others and is not charging
TIME_OK_SHOULD_BUDGET_RESET_S = min(
    TIME_OK_BETWEEN_CHANGING_CHARGER_STATE_FROM_OFF_TO_ON_S, TIME_OK_BETWEEN_CHANGING_CHARGER_STATE_FROM_ON_TO_OFF_S
)


TIME_OK_BETWEEN_CHANGING_CHARGER_PHASES = 60 * 30
CHARGER_START_STOP_RETRY_S = 90
# QS-376: once a charger has exhausted its start retries (`QSStateCmd.can_launch`),
# wait this long before re-arming it through the budgeting group (target reset to
# idle; the group decides when to start again, with a fresh retry counter).
CHARGER_START_RETRY_REARM_S = 15 * 60
# QS-381: longest wait for a requested reboot. A reboot that never happens must not keep
# the charger (and its budgeting group) waiting forever.
CHARGER_REBOOT_WAIT_TIMEOUT_S = 10 * 60
# QS-376: minimum spacing of the OCPP StatusNotification nudge sent while an OCPP
# charger holds `charge_control` unavailable on a plugged, not-charging connector.
CHARGER_OCPP_STATUS_NUDGE_S = 5 * 60

# QS-379 S1: a zero-power episode ends once QS has not wanted charge (target not
# True) continuously for this long — the latch (`possible_charge_error_start_time`)
# is then dropped so the car card recovers and a genuine later stuck start in the
# same plug session can notify again. It must exceed the realistic F2 re-arm gap:
# after a start-stuck charger is re-armed through the group (`set(False)` +
# `success()`), the soonest the group may re-set the target `True` is one off->on
# spacing (TIME_OK_BETWEEN_CHANGING_CHARGER_STATE_FROM_OFF_TO_ON_S, 600 s) — see
# `test_stuck_start_rearms_through_the_group`, which asserts exactly that spacing
# gate. Reusing the plain 600 s re-check window would let the latch clear right as
# the group re-starts; we add one full re-check window of margin above the spacing
# so the latch survives a normal re-arm and is only dropped when the charger is
# left genuinely idle (budget keeps it off, constraint ends, next morning).
CHARGER_NO_POWER_EPISODE_END_S = (
    TIME_OK_BETWEEN_CHANGING_CHARGER_STATE_FROM_OFF_TO_ON_S + CHARGER_CHECK_REAL_POWER_WINDOW_S
)


# Log-tuning values. Module-private: not operator configuration, and deliberately
# NOT sourced from SOLVER_STEP_S despite the numeric coincidence.
# Per-value dedup TTL, and the length of the per-key budget window.
_RELOG_UNCHANGED_AFTER_S = 900
_POWER_LOG_DEADBAND_W = 100.0  # ignore sub-100W jitter on the available-power line
# Per-key emissions per window. Dedup alone bounds oscillation but not drift (a value
# creeping one quantum per cycle is a new value every cycle), so the budget is what
# makes the bound data-independent: <= budget + 1 lines per key per window.
_LOG_VALUES_PER_WINDOW = 4
# Telemetry sites (available power, SoC) advance monotonically in normal operation,
# so the default budget would keep them permanently in overflow.
_LOG_TELEMETRY_VALUES_PER_WINDOW = 12
# Strictly greater than the budget, so the budget binds first.
_LOG_MAX_REMEMBERED_VALUES = 8
_LOG_MAX_REMEMBERED_TELEMETRY_VALUES = _LOG_TELEMETRY_VALUES_PER_WINDOW * 2


class QSChargerStates(StrEnum):
    PLUGGED = "plugged"
    UN_PLUGGED = "unplugged"


class QSStateCmd:
    def __init__(
        self, initial_num_in_out_immediate: int = 0, command_retries_s: float = STATE_CMD_TIME_BETWEEN_RETRY_S
    ):
        self.reset()
        self.initial_num_in_out_immediate = initial_num_in_out_immediate
        self.command_retries_s = command_retries_s

    def reset(self):
        self.value = None
        self._num_launched = 0
        self._num_set = 0
        self.last_time_set = None
        self.last_change_asked = None
        self.on_success_action_cb: Callable[[datetime, dict], Awaitable] | None = None
        self.on_success_action_cb_kwargs: dict | None = None
        self.first_time_success = None
        self.last_ping_time_success = None

    def register_success_cb(
        self, on_success_action_cb: Callable[[datetime, dict], Awaitable], on_success_action_cb_kwargs: dict | None
    ):
        self.on_success_action_cb = on_success_action_cb
        if on_success_action_cb_kwargs is None:
            on_success_action_cb_kwargs = {}
        self.on_success_action_cb_kwargs = on_success_action_cb_kwargs

    def set(self, value, time: datetime | None):
        if time is None:
            self.last_change_asked = None

        if self.value != value:
            _LOGGER.info("QSStateCmd set with change from %s to %s at %s", self.value, value, time)
            num_set = self._num_set
            self.reset()
            self.value = value
            self.last_change_asked = time
            self._num_set = num_set + 1
            return True

        return False

    def is_ok_to_set(self, time: datetime, min_change_time: float):

        if self.last_change_asked is None or time is None:
            return True

        # for initial in/out!
        if self._num_set <= self.initial_num_in_out_immediate:
            return True

        if (time - self.last_change_asked).total_seconds() > min_change_time:
            return True

        return False

    async def success(self, time):
        self._num_launched = 0
        self.last_time_set = None

        if self.first_time_success is None:
            self.first_time_success = time
            self.last_ping_time_success = time

        # launch only on first success call
        if self.on_success_action_cb is not None:
            await self.on_success_action_cb(time=time, **self.on_success_action_cb_kwargs)

        self.on_success_action_cb = None
        self.on_success_action_cb_kwargs = None

    @property
    def num_launched(self) -> int:
        """Public read accessor for the launch count (QS-381, used in WARNING logs)."""
        return self._num_launched

    def can_launch(self) -> bool:
        """Whether retries are not yet exhausted."""
        return self._num_launched <= STATE_CMD_RETRY_NUMBER

    def is_ok_to_launch(self, value, time: datetime):

        self.set(value, time)

        if not self.can_launch():
            return False

        if self._num_launched == 0:
            return True

        if self.last_time_set is None:
            return True

        if self.last_time_set is not None and (time - self.last_time_set).total_seconds() > self.command_retries_s:
            return True

        return False

    def register_launch(self, value, time: datetime):
        self.set(value, time)
        self._num_launched += 1
        self.last_time_set = time
        # QS-379: arm the zero-power alert from the first launch, so a start that
        # never succeeds still gets checked; the first success() overwrites it.
        # This arms *every* QSStateCmd on *every* launch value, which is deliberate
        # and safe (N7): the only reader of `last_ping_time_success` before a
        # success() is the zero-power check, and that check requires
        # `_expected_charge_state.value is True`; the amperage reader only fires
        # right after `self._expected_amperage.success()` (which overwrites an armed
        # value), and the phases command has no reader at all. Narrowing to
        # `value is True` would break AC1(c) (a `register_launch(False, ...)` must
        # still arm the reference so a later retarget re-arms cleanly).
        if self.last_ping_time_success is None:
            self.last_ping_time_success = time


class QSChargerStatus:
    def __init__(self, charger):
        self.charger: QSChargerGeneric = charger
        self.accurate_current_power = None
        self.secondary_current_power = None
        self.command = None
        self.current_real_max_charging_amp = None
        self.current_active_phase_number = None
        self.possible_amps = None
        self.possible_num_phases = None
        self.budgeted_amp = None
        self.budgeted_num_phases = None
        self.charge_score = 0
        self.can_be_started_and_stopped = False
        self.is_before_battery = False
        self.bump_solar = False
        # QS-381 fix #05: when this snapshot was built, used for TIME-based staleness in
        # is_phase_snapshot_stale (a snapshot taken before the latest observation-side phase
        # change is stale). Stamped in get_stable_dynamic_charge_status; carried by duplicate().
        # Invariant: `None` means "never stale" (is_phase_snapshot_stale returns False); every
        # stored snapshot comes from get_stable_dynamic_charge_status, which always stamps it.
        self.snapshot_time: datetime | None = None

    def duplicate(self):
        d = QSChargerStatus(self.charger)
        d.accurate_current_power = self.accurate_current_power
        d.secondary_current_power = self.secondary_current_power
        d.command = self.command
        d.current_real_max_charging_amp = self.current_real_max_charging_amp
        d.current_active_phase_number = self.current_active_phase_number
        d.possible_amps = copy.copy(self.possible_amps)
        d.possible_num_phases = copy.copy(self.possible_num_phases)
        d.budgeted_amp = self.budgeted_amp
        d.budgeted_num_phases = self.budgeted_num_phases
        d.charge_score = self.charge_score
        d.can_be_started_and_stopped = self.can_be_started_and_stopped
        d.is_before_battery = self.is_before_battery
        d.bump_solar = self.bump_solar
        d.snapshot_time = self.snapshot_time
        return d

    @property
    def name(self) -> str:
        car_name = "NO CAR"
        if self.charger.car:
            car_name = self.charger.car.name

        return f"{self.charger.name}/{car_name}"

    def get_amps_from_values(self, amp: float | int, num_phases: int) -> list[float | int]:

        if num_phases == 1:
            ret = [0.0, 0.0, 0.0]
            ret[self.charger.mono_phase_index] = amp
        else:
            ret = [amp, amp, amp]

        return ret

    def get_current_charging_amps(self) -> list[float | int]:
        if self.current_real_max_charging_amp is None or self.current_active_phase_number is None:
            return [0.0, 0.0, 0.0]
        return self.get_amps_from_values(self.current_real_max_charging_amp, self.current_active_phase_number)

    def get_budget_amps(self) -> list[float | int]:
        if self.budgeted_amp is None or self.budgeted_num_phases is None:
            return [0.0, 0.0, 0.0]
        return self.get_amps_from_values(self.budgeted_amp, self.budgeted_num_phases)

    def update_amps_with_delta(
        self, from_amps: list[float | int], num_phases: int, delta: int | float
    ) -> list[float | int]:
        return self.charger.update_amps_with_delta(from_amps=from_amps, delta=delta, is_3p=num_phases == 3)

    def get_diff_power(self, old_amp, old_num_phases, new_amp, new_num_phases) -> float | None:

        diff_power = self.charger.get_delta_dampened_power(old_amp, old_num_phases, new_amp, new_num_phases)

        if diff_power is None:
            _LOGGER.error(
                f"get_diff_power: diff_power is None for {self.name} old_amp {old_amp} old_num_phases {old_num_phases} new_amp {new_amp} new_num_phases {new_num_phases}"
            )

        return diff_power

    def get_amps_phase_switch(
        self, from_amp: int | float, from_num_phase: int, delta_for_borders=0
    ) -> tuple[float | int, int, list[float | int]]:

        if from_num_phase == 1:
            try_amps = from_amp // 3
            to_phase = 3
        else:
            try_amps = from_amp * 3
            to_phase = 1

        if not self.possible_amps:
            return 0, to_phase, self.get_amps_from_values(0, to_phase)

        try_amps = min(try_amps, self.possible_amps[-1] + delta_for_borders)
        if from_amp > 0:
            if self.possible_amps[0] == 0:
                if len(self.possible_amps) > 1:
                    try_amps = max(
                        try_amps, self.possible_amps[1] + delta_for_borders
                    )  # will be decreased/increased later
                # else: only [0] available, keep try_amps as-is (charger can only stay off)
            else:
                try_amps = max(try_amps, self.possible_amps[0] + delta_for_borders)  # will be decreased/increased later

        return try_amps, to_phase, self.get_amps_from_values(try_amps, to_phase)

    # it will try to get to the smallest consumption increase possible, in number of amps in the circuit
    # by juggling between phase switch if needed
    def can_change_budget(
        self, allow_state_change=True, allow_phase_change=False, increase=True
    ) -> tuple[float | None, int]:

        if self.budgeted_amp is None or not self.possible_amps or not self.possible_num_phases:
            default_num_phases = 3 if self.charger.physical_3p else 1
            return None, self.possible_num_phases[-1] if self.possible_num_phases else default_num_phases

        def _try_amp_decrease(self, amp, allow_state_change):
            next_amp = None
            if self.possible_amps[0] == 0:
                if len(self.possible_amps) > 1:
                    if amp > self.possible_amps[1]:
                        next_amp = amp - 1
                    else:
                        if amp != 0 and allow_state_change:
                            next_amp = 0
            else:
                if amp > self.possible_amps[0]:
                    next_amp = amp - 1
            return next_amp

        def _try_amp_increase(self, amp, allow_state_change):
            next_amp = None
            if self.possible_amps[-1] > 0:
                if amp == 0:
                    if allow_state_change:
                        if self.possible_amps[0] == 0:
                            if len(self.possible_amps) > 1:
                                next_amp = self.possible_amps[1]
                        else:
                            next_amp = self.possible_amps[0]
                elif amp < self.possible_amps[-1]:
                    next_amp = amp + 1
            return next_amp

        if increase:
            probe_amp_cb = _try_amp_increase
            delta_first_adaptive_amp = -1
        else:
            probe_amp_cb = _try_amp_decrease
            delta_first_adaptive_amp = 1

        next_amp = probe_amp_cb(self, self.budgeted_amp, allow_state_change)
        next_num_phases = self.budgeted_num_phases

        current_all_amps = self.budgeted_amp * self.budgeted_num_phases

        # double check it is a real increase/decrease
        if next_amp is not None and (
            (increase and next_amp * next_num_phases <= current_all_amps)
            or (increase is False and next_amp * next_num_phases >= current_all_amps)
        ):
            next_amp = None

        if allow_phase_change and len(self.possible_num_phases) > 1:
            # we can go up or down in phase change to get the minimum increment/decrease

            next_amp_with_phase_change, next_num_phases_with_phase_change, _ = self.get_amps_phase_switch(
                from_amp=self.budgeted_amp,
                from_num_phase=self.budgeted_num_phases,
                delta_for_borders=delta_first_adaptive_amp,
            )

            all_amps_with_change = next_amp_with_phase_change * next_num_phases_with_phase_change

            if (increase and all_amps_with_change > current_all_amps) or (
                increase is False and all_amps_with_change < current_all_amps
            ):  # it is a real decrease/increase
                # we never know with the rounding to 3 phases, we may have actually a true increase or decrease
                pass
            else:
                next_amp_with_phase_change = probe_amp_cb(self, next_amp_with_phase_change, allow_state_change)
                if next_amp_with_phase_change is not None:
                    all_amps_with_change = next_amp_with_phase_change * next_num_phases_with_phase_change

                    if (increase and all_amps_with_change > current_all_amps) or (
                        increase is False and all_amps_with_change < current_all_amps
                    ):  # it is a real decrease/increase
                        pass
                    else:
                        next_amp_with_phase_change = None

            if next_amp_with_phase_change is not None and (
                next_amp is None
                or abs(current_all_amps - all_amps_with_change) < abs(current_all_amps - (next_amp * next_num_phases))
            ):
                # we can phase switch as the amps change will be globally smaller
                next_amp = next_amp_with_phase_change
                next_num_phases = next_num_phases_with_phase_change

        return next_amp, next_num_phases

    def get_consign_amps_values(
        self, consign_is_minimum=True, add_tolerance=0.0
    ) -> tuple[list[int] | None, int | float]:

        possible_num_phases = None

        if consign_is_minimum:
            consign_amp = self.charger.min_charge
        else:
            consign_amp = self.charger.max_charge

        if self.command.power_consign is not None and self.command.power_consign > 0:
            power = self.command.power_consign

            if consign_is_minimum:
                power = power * (1.0 - add_tolerance)
            else:
                power = power * (1.0 + add_tolerance)

            if self.charger.can_do_3_to_1_phase_switch():
                # avoid phase switch if not needed
                possible_num_phases = [self.current_active_phase_number]

                # if we can have "both" 1 and 3 phases, we will try to see if the current phase setup is compatible, if so
                # no need to phase switch and we keep the current need
                current_steps = self.charger.car.get_charge_power_per_phase_A(self.current_active_phase_number == 3)[0]

                res_current = self.charger._get_amps_from_power_steps(current_steps, power, safe_border=False)

                if res_current is not None:
                    # we can keep the current phase setup
                    consign_amp = res_current
                elif not self.charger._has_real_phase_reading():
                    # QS-381 fix #05: the switch has no real reading (missing/unknown/unavailable).
                    # A phantom switch can never succeed, so never offer the other phase count for a
                    # consign either (the get_stable phase offer is already gated the same way in
                    # fix #04). Keep the current count and clamp the amps to the current-phase steps
                    # (safe_border returns min/max, never None) instead of asking for a switch.
                    # fix #06: set the current count explicitly here rather than relying on the
                    # default above, so this branch is self-contained.
                    possible_num_phases = [self.current_active_phase_number]
                    consign_amp = self.charger._get_amps_from_power_steps(current_steps, power, safe_border=True)
                else:
                    # need to phase switch to get the minimum asked power (either up or down)
                    switch_steps = self.charger.car.get_charge_power_per_phase_A(self.current_active_phase_number != 3)[
                        0
                    ]
                    res_switch = self.charger._get_amps_from_power_steps(switch_steps, power, safe_border=True)

                    # we can switch to the other phase setup
                    consign_amp = res_switch
                    if self.current_active_phase_number == 3:
                        possible_num_phases = [1]
                    else:
                        possible_num_phases = [3]

            else:
                native_power_steps = self.charger.car.get_charge_power_per_phase_A(self.charger.physical_3p)[0]
                consign_amp = self.charger._get_amps_from_power_steps(native_power_steps, power, safe_border=True)

        consign_amp = int(max(consign_amp, self.charger.min_charge))
        consign_amp = int(min(consign_amp, self.charger.max_charge))

        return possible_num_phases, consign_amp


def _is_number(x: object) -> TypeIs[int | float]:
    """Return True for a real number. `bool` is excluded: it passes isinstance(int).

    `TypeIs` rather than `TypeGuard[float]`: an `int` input stays an `int` at runtime,
    and `_element_unchanged` relies on this narrowing for its arithmetic.
    """
    return isinstance(x, int | float) and not isinstance(x, bool)


def _element_unchanged(prev: object, current: object, deadband: float) -> bool:
    """Return True when one deadband-compared element is indistinguishable."""
    if not _is_number(prev) or not _is_number(current):
        # Fail open: anything non-numeric (including a test double) counts as
        # changed, so we log rather than crash.
        return False
    if prev == current:
        # Covers a stuck-at-inf sensor, where `inf - inf` would be NaN below.
        return True
    if math.isnan(prev) and math.isnan(current):
        # `abs(NaN - NaN) < deadband` is False, so without this a persistently-NaN
        # sensor would report "changed" every cycle and re-inflate the log to the
        # full cycle rate — silently recreating the volume this throttle removes.
        return True
    if (prev > 0) != (current > 0) and max(abs(prev), abs(current)) >= deadband:
        # A sign flip is the operationally meaningful boundary (exporting vs
        # importing), so it beats the deadband — but ONLY above a magnitude floor.
        # An unbounded flip term makes near-zero dither (+20W / -20W on alternating
        # cycles, the steady state of a well-regulated home) log every cycle, which
        # is the same full-cycle-rate re-inflation the NaN guard above prevents.
        # A real export/import transition necessarily clears the floor on one side.
        # The floor also makes the `> 0` test's asymmetry about zero unreachable for
        # small values, so 0 -> +50 and 0 -> -50 behave identically.
        return False
    return abs(current - prev) < deadband


def _is_unchanged(prev: object, current: object, deadband: float | None) -> bool:
    """Return True when `current` is indistinguishable from `prev`."""
    if deadband is None:
        return bool(prev == current)
    # Only the available-power site passes a deadband, always a fixed-arity numeric
    # tuple. Anything else (including a test double) counts as changed: log rather
    # than crash.
    if not isinstance(prev, tuple) or not isinstance(current, tuple) or len(prev) != len(current):
        return False
    return all(_element_unchanged(p, c, deadband) for p, c in zip(prev, current, strict=True))


@dataclass
class _LogOnChangeRecord:
    """Recently-observed values for one key, plus this window's accounting.

    `seen` is a bounded list scanned linearly with `_is_unchanged` rather than a
    dict: the deadband comparison is not an equality relation and cannot be a hash
    key, and the soc site's value nests a tuple.

    `was_emitted` distinguishes "shown, hold it for the TTL" from "seen but dropped,
    show it as soon as budget allows". Values are recorded either way, so `dropped`
    counts distinct values rather than calls.
    """

    seen: list[tuple[object, datetime, bool]]
    window_start: datetime
    emitted: int = 0
    dropped: int = 0
    suppressed: int = 0


class LogOnChangeMixin:
    """Emit INFO once per distinct value per window, within a per-key budget.

    NOTE: this deliberately closes over THIS module's `_LOGGER`, so every host emits
    on the `ha_model.charger` logger. Both current hosts live here, and the tests pin
    that logger name on purpose (a move would change the operator's `logger:` config).
    A future non-charger host — the `home_model/load.py` sites are the candidates —
    must take the logger as a class attribute rather than inherit this one.
    """

    # Annotation WITH an immutable default. Never give this a `{}` default: a mutable
    # class attribute is shared across instances, and the per-charger sites use keys
    # that are not instance-qualified, so every charger would silence the others.
    _log_on_change_state: dict[str, _LogOnChangeRecord] | None = None

    def log_info_on_change(
        self,
        key: str,
        value: object,
        time: datetime,
        msg: str,
        *args: object,
        deadband: float | None = None,
        budget: int = _LOG_VALUES_PER_WINDOW,
        max_values: int = _LOG_MAX_REMEMBERED_VALUES,
    ) -> None:
        """Log `msg` at INFO the first time `value` is seen for `key` in a window.

        Per key: remember observed values, emit each distinct one once, suppress it
        while still remembered (`_RELOG_UNCHANGED_AFTER_S`, which doubles as the TTL),
        and cap emissions at `budget` per window. Overflow and dedup-suppressed
        repeats are reported by one static disclosure line when the window rolls, so
        a key pinned at the cycle rate stays distinguishable from a calm one.

        `time` may be naive; it is normalised to UTC. `|elapsed|` is used so a
        backwards clock jump cannot silence a key.

        `max_values=1` restores single-`prev` semantics, which the deadband site
        needs: with a value set, transitive drift (0 -> 99 -> 198, each step inside
        the deadband of a remembered neighbour) would be suppressed forever.

        The disclosure is flushed by the next call on the same key, so a key that
        goes quiet for good loses its final window's counts.
        """
        # Before any arithmetic: mixing naive and aware datetimes would raise, and a
        # logging helper must never be load-bearing.
        if time.tzinfo is None:
            time = time.replace(tzinfo=pytz.UTC)

        state = self._log_on_change_state
        if state is None:
            state = self._log_on_change_state = {}
        st = state.get(key)
        if st is None:
            st = state[key] = _LogOnChangeRecord([], time)

        if abs((time - st.window_start).total_seconds()) >= _RELOG_UNCHANGED_AFTER_S:
            if st.dropped or st.suppressed:
                # Static text keyed by `key`: the caller's `*args` describe the
                # current value, not the dropped ones.
                _LOGGER.info(
                    "log throttle [%s]: %s distinct change(s) not shown, %s repeat(s) suppressed in the last %ss",
                    key,
                    st.dropped,
                    st.suppressed,
                    int(_RELOG_UNCHANGED_AFTER_S),
                )
            st.window_start = time
            st.emitted = 0
            st.dropped = 0
            st.suppressed = 0

        hit = next(
            (index for index, (seen_value, _t, _e) in enumerate(st.seen) if _is_unchanged(seen_value, value, deadband)),
            None,
        )
        if hit is not None:
            _seen_value, seen_time, was_emitted = st.seen[hit]
            if was_emitted and abs((time - seen_time).total_seconds()) < _RELOG_UNCHANGED_AFTER_S:
                # Suppress WITHOUT restamping, so the TTL bounds the gap between
                # emissions rather than being pushed forward by an unchanging value.
                st.suppressed += 1
                return
            if not was_emitted and st.emitted >= budget:
                # Already counted this window; counting again would make `dropped` a
                # call counter.
                st.suppressed += 1
                return

        will_emit = st.emitted < budget
        entry = (value, time, will_emit)
        if hit is not None:
            st.seen[hit] = entry
        else:
            st.seen.append(entry)
            if len(st.seen) > max_values:
                # Insertion-ordered, not LRU: a refreshed entry is rewritten in place,
                # so this can evict a more recently seen value. Harmless because the
                # budget binds before eviction does.
                del st.seen[0]

        if not will_emit:
            st.dropped += 1
            return

        st.emitted += 1
        _LOGGER.info(msg, *args)


class QSChargerGroup(LogOnChangeMixin):
    def __init__(self, dynamic_group: QSDynamicGroup):
        self.dynamic_group: QSDynamicGroup = dynamic_group
        self._chargers: list[QSChargerGeneric] = []
        self.home = dynamic_group.home
        self.name = dynamic_group.name
        self.remaining_budget_to_apply = []
        self.know_reduced_state = None
        self.know_reduced_state_real_power = None
        self._last_time_reset_budget_done: datetime | None = None
        self._last_time_should_reset_budget_received: datetime | None = None
        # QS-376: amps still reserved for members isolated because their start is stuck
        # (recomputed on every `ensure_correct_state`), added to every group current check.
        self._isolated_reserved_amps: list[float | int] = [0.0, 0.0, 0.0]

        self.charger_consumption_W = 0.0
        for device in dynamic_group._childrens:
            if isinstance(device, QSChargerGeneric):
                self._chargers.append(device)
                self.charger_consumption_W += device.charger_consumption_W

        self.dync_group_chargers_only = False
        if len(self._chargers) == len(dynamic_group._childrens):
            self.dync_group_chargers_only = True

    def dampening_power_value_for_car_consumption(self, value: float | None) -> float | None:
        if value is None:
            return None

        if abs(value) < self.charger_consumption_W:
            return 0.0
        else:
            return value

    def _with_isolated_reserved_amps(self, amps: list[float | int] | None) -> list[float | int] | None:
        if amps is None or self._isolated_reserved_amps == [0.0, 0.0, 0.0]:
            return amps
        return add_amps(amps, self._isolated_reserved_amps)

    def _is_current_acceptable_and_diff(
        self, new_amps: list[float | int], estimated_current_amps: list[float | int] | None, time: datetime
    ) -> tuple[bool, list[float | int]]:
        # QS-376: an isolated (start-stuck) member may still draw its expected amps if its
        # latched start takes effect late: keep them reserved in every group current check.
        return self.dynamic_group.is_current_acceptable_and_diff(
            new_amps=self._with_isolated_reserved_amps(new_amps),
            estimated_current_amps=self._with_isolated_reserved_amps(estimated_current_amps),
            time=time,
        )

    def _is_current_acceptable(
        self, new_amps: list[float | int], estimated_current_amps: list[float | int] | None, time: datetime
    ) -> bool:
        return self.dynamic_group.is_current_acceptable(
            new_amps=self._with_isolated_reserved_amps(new_amps),
            estimated_current_amps=self._with_isolated_reserved_amps(estimated_current_amps),
            time=time,
        )

    def _evict_start_stuck_log(self, charger: QSChargerGeneric) -> None:
        if self._log_on_change_state is not None:
            self._log_on_change_state.pop(f"start_stuck:{charger.name}", None)

    async def ensure_correct_state(
        self, time: datetime, probe_only=False
    ) -> tuple[list[QSChargerStatus], datetime | None]:

        verified_correct_state_time = None
        actionable_chargers = []
        self._isolated_reserved_amps = [0.0, 0.0, 0.0]
        for charger in self._chargers:
            # QS-346: a faulted charger drops out of the budgeting group entirely, so it
            # is never handed an amp budget while a human has to go unplug/replug it.
            if charger.qs_enable_device is False or charger.is_charger_faulted(time):
                # QS-538: a disabled or faulted charger interrupts the offer of current
                charger._charge_offered_since = None
                # QS-306: evict rather than leave a stale entry, so the first status
                # line after a re-enable inside the 900 s window is not suppressed —
                # the log needs a marker that the charger is back under management.
                if self._log_on_change_state is not None:
                    self._log_on_change_state.pop(f"ensure_correct_state:{charger.name}", None)
                self._evict_start_stuck_log(charger)
                continue

            res, handled_static, vcst = await charger.ensure_correct_state(time, probe_only=probe_only)

            if probe_only:
                # Defensive: no production caller probes at the group level, but a
                # probe performs no action, so it must not claim an INFO line.
                _LOGGER.debug(
                    "ensure_correct_state dyn group: %s  correct_state: %s handled_static: %s",
                    charger.name,
                    res,
                    handled_static,
                )
            else:
                self.log_info_on_change(
                    f"ensure_correct_state:{charger.name}",
                    (res, handled_static),
                    time,
                    "ensure_correct_state dyn group: %s  correct_state: %s handled_static: %s",
                    charger.name,
                    res,
                    handled_static,
                )

            if handled_static is False and res is False and charger.is_start_stuck(time):
                # QS-376: a charger whose start retries are exhausted without the charge
                # ever being enabled must not block the whole group: isolate it (its
                # target is re-armed through the group later, see `_ensure_correct_state`)
                # and keep its expected amps reserved for the other members' budget.
                if probe_only:
                    _LOGGER.debug("ensure_correct_state dyn group: %s start is stuck, isolated", charger.name)
                else:
                    self.log_info_on_change(
                        f"start_stuck:{charger.name}",
                        True,
                        time,
                        "ensure_correct_state dyn group: %s start is stuck, isolated from the group budget",
                        charger.name,
                    )
                reserved = QSChargerStatus(charger).get_amps_from_values(
                    charger._expected_amperage.value, charger._expected_num_active_phases.value
                )
                self._isolated_reserved_amps = add_amps(self._isolated_reserved_amps, reserved)
                continue

            self._evict_start_stuck_log(charger)

            if handled_static:
                continue

            if res is None:
                _LOGGER.warning(
                    f"ensure_correct_state dyn group: {charger.name} res is None, so not available, ignore it"
                )
                continue

            if res is False:
                return [], None

            # if vcst is None it means the charger is probably unplugged for a long enough time: it is not a problem
            if vcst is not None:
                if verified_correct_state_time is None:
                    verified_correct_state_time = vcst
                elif vcst > verified_correct_state_time:
                    verified_correct_state_time = vcst

            cs = charger.get_stable_dynamic_charge_status(time)
            if cs is not None:
                actionable_chargers.append(cs)

        actionable_chargers = sorted(actionable_chargers, key=lambda cs: cs.charge_score, reverse=True)

        return actionable_chargers, verified_correct_state_time

    def get_budget_diffs(self, actionable_chargers: list[QSChargerStatus]):

        new_sum_amps = [0.0, 0.0, 0.0]
        current_amps = [0.0, 0.0, 0.0]
        diff_power = 0
        for cs in actionable_chargers:
            current_amps = add_amps(current_amps, cs.get_current_charging_amps())
            new_sum_amps = add_amps(new_sum_amps, cs.get_budget_amps())
            diff_power += cs.get_diff_power(
                cs.current_real_max_charging_amp,
                cs.current_active_phase_number,
                cs.budgeted_amp,
                cs.budgeted_num_phases,
            )

        return diff_power, new_sum_amps, current_amps

    def _extracts_power_value_from_data(self, power_values, time: datetime):
        last_p_mean = get_average_time_series(power_values[-len(power_values) // 2 :], last_timing=time)
        all_p_mean = get_average_time_series(power_values, last_timing=time)
        last_p_median = get_median_sensor(power_values[-len(power_values) // 2 :], last_timing=time)
        all_p_median = get_median_sensor(power_values, last_timing=time)

        return min(
            last_p_mean, all_p_mean, last_p_median, all_p_median
        )  # if positive we are exporting solar and/or to battery , negative we are importing from the grid

    async def dyn_handle(self, time: datetime):

        # here we check all the chargers and they all need to be in a good state
        # could be plugged, unplugged whatever but in a good state
        _LOGGER.debug("dyn_handle: START")

        actionable_chargers, verified_correct_state_time = await self.ensure_correct_state(time)

        if len(actionable_chargers) == 0:
            _LOGGER.debug("dyn_handle: no actionable chargers, do nothing")
        else:
            if self.remaining_budget_to_apply:
                # in case we would have had increases that could go above the limits because done before the decrease
                _LOGGER.info("dyn_handle: handling increasing budgets in a second phase")
                await self.apply_budgets(
                    self.remaining_budget_to_apply, actionable_chargers, time, check_charger_state=True
                )
                self.remaining_budget_to_apply = []
            # only take decision if the state is "good" for a while CHARGER_ADAPTATION_WINDOW, for all active chargers
            elif (
                verified_correct_state_time is not None
                and (time - verified_correct_state_time).total_seconds() > CHARGER_ADAPTATION_WINDOW_S
            ):
                # all chargers are now in a correct state, stable enough to do a computation

                # let's compute the current power consummed by all the chargers : we may have it on the group itself ... if it is made of the
                # chargers only ... or we will have to compute it by asking each chargers
                current_real_cars_power = self.dynamic_group.get_median_sensor(
                    self.dynamic_group.accurate_power_sensor, CHARGER_ADAPTATION_WINDOW_S, time
                )

                available_power = self.home.get_available_power_values(CHARGER_ADAPTATION_WINDOW_S, time)
                # the battery is normally adapting itself to the solar production, so if it is charging ...
                # we will say that this power is available to the car if it is before battery ... else the budgeting with let the battery charge

                grid_available_power = self.home.get_grid_consumption_power_values(CHARGER_ADAPTATION_WINDOW_S, time)

                full_available_home_power = None
                grid_available_home_power = None

                if grid_available_power:
                    grid_available_home_power = self._extracts_power_value_from_data(
                        grid_available_power, time
                    )  # if positive we are exporting solar , negative we are importing from the grid

                if available_power:
                    full_available_home_power = self._extracts_power_value_from_data(
                        available_power, time
                    )  # if positive we are exporting solar and/or to battery , negative we are importing from the grid

                if full_available_home_power is None:
                    full_available_home_power = grid_available_home_power
                if grid_available_home_power is None:
                    grid_available_home_power = full_available_home_power

                if full_available_home_power is None or grid_available_home_power is None:
                    _LOGGER.info("dyn_handle: full_available_home_power or grid_available_home_power None !!! set to 0")
                    full_available_home_power = 0.0
                    grid_available_home_power = 0.0

                battery_asked_charge = 0.0

                # battery_current_charge = full_available_home_power - grid_available_home_power
                # not exactly true : as there can be clamping by the inverter in the available power we need to reserve for the battery
                # use get_battery_charge_values for real battery charge value
                if self.home.battery is not None:
                    battery_asked_charge = (
                        self.home.battery.get_current_battery_asked_change_for_outside_production_system()
                    )
                    # battery_asked_charge > 0 : the battery needs to charge
                    # battery_asked_charge < 0 : the battery needs to discharge: it means if a charger is "post battery" we don't charge the car ?

                self.log_info_on_change(
                    "dyn_handle_available_power",
                    (full_available_home_power, grid_available_home_power, battery_asked_charge),
                    time,
                    "dyn_handle: full_available_home_power %sW, grid_available_home_power %sW battery_asked_charge %sW",
                    full_available_home_power,
                    grid_available_home_power,
                    battery_asked_charge,
                    deadband=_POWER_LOG_DEADBAND_W,
                    # Telemetry, not churn: import/export crossings are real events.
                    budget=_LOG_TELEMETRY_VALUES_PER_WINDOW,
                    # Single-`prev` semantics: with a deadband, a value SET would
                    # suppress transitive drift (0 -> 99 -> 198, each step inside the
                    # deadband of some remembered neighbour) forever.
                    max_values=1,
                )

                dampened_chargers = {}

                for cs in actionable_chargers:
                    charger = cs.charger

                    if (
                        charger._expected_charge_state.value is True
                        and cs.current_real_max_charging_amp >= charger.min_charge
                        and cs.accurate_current_power is not None
                    ):
                        charger.update_car_dampening_value(
                            time=time,
                            amperage=(cs.current_real_max_charging_amp, cs.current_active_phase_number),
                            amperage_transition=None,
                            power_value_or_delta=cs.accurate_current_power,
                            can_be_saved=(
                                (time - verified_correct_state_time).total_seconds() > 2 * CHARGER_ADAPTATION_WINDOW_S
                            ),
                        )
                        dampened_chargers[charger] = cs

                a_charging_cs = None
                num_charging_cs = 0

                current_reduced_states = {}
                for cs in actionable_chargers:
                    # get all the minimums
                    current_reduced_states[cs.charger] = (
                        cs.current_real_max_charging_amp,
                        cs.current_active_phase_number,
                    )

                    if (
                        cs.charger._expected_charge_state.value is True
                        and cs.current_real_max_charging_amp >= cs.charger.min_charge
                    ):
                        a_charging_cs = cs
                        num_charging_cs += 1

                # we can update a bit the dampening for the only one charging if we do have a global counter for the group
                num_true_charging_cs = 0
                charging = []
                reason = ""
                for c in self._chargers:
                    if c.qs_enable_device is False:
                        num_true_charging_cs = 0
                        # can't dampen if the charger is not enabled
                        reason = f"{c.name} qs disabled"
                        break

                    is_charger_zero = c.is_charging_power_zero(time=time, for_duration=CHARGER_ADAPTATION_WINDOW_S)
                    if is_charger_zero is None:
                        num_true_charging_cs = 0
                        # can't dampen if the charger is not enabled
                        reason = f"{c.name} is_charger_zero None"
                        break
                    elif is_charger_zero is False:
                        num_true_charging_cs += 1
                        charging.append(c.name)

                if (
                    num_true_charging_cs <= 1
                    and num_charging_cs == 1
                    and current_real_cars_power is not None
                    and a_charging_cs.charger not in dampened_chargers
                ):
                    charger = a_charging_cs.charger
                    # num_true_charging_cs <= because the power could be 0 for the charger, so we can dampen it to change the min_charge of the car ...
                    car_name = "NO_CAR"
                    if charger.car is not None:
                        car_name = charger.car.name
                    _LOGGER.info(
                        f"dyn_handle: dampening simple case {charger.name}/{car_name} {current_real_cars_power}W for {a_charging_cs.current_real_max_charging_amp}A #phases{a_charging_cs.current_active_phase_number}"
                    )
                    a_charging_cs.charger.update_car_dampening_value(
                        time=time,
                        amperage=(
                            a_charging_cs.current_real_max_charging_amp,
                            a_charging_cs.current_active_phase_number,
                        ),
                        amperage_transition=None,
                        power_value_or_delta=current_real_cars_power,
                        can_be_saved=(
                            (time - verified_correct_state_time).total_seconds() > 2 * CHARGER_ADAPTATION_WINDOW_S
                        ),
                    )
                    dampened_chargers[charger] = a_charging_cs
                else:
                    _LOGGER.debug(
                        "dyn_handle: can't dampen simple case %s %s %s", num_true_charging_cs, charging, reason
                    )

                # check the current state of the chargers to see if we can try to map the delta power properly
                if (
                    current_real_cars_power is not None
                    and self.know_reduced_state is not None
                    and len(self.know_reduced_state) == len(current_reduced_states)
                ):
                    num_changes = 0
                    last_changed_charger = None
                    for c in self.know_reduced_state:
                        if c not in current_reduced_states:
                            last_changed_charger = None
                            break
                        else:
                            if self.know_reduced_state[c] != current_reduced_states[c]:
                                num_changes += 1
                                last_changed_charger = c

                    if last_changed_charger and num_changes == 1:
                        # great we do have a single change in the chargers, and we do have the previous cars power
                        # we can save the transition from self.know_reduced_state[c] to current_reduced_states[c]
                        delta_power = current_real_cars_power - self.know_reduced_state_real_power

                        do_dampen_transition = True
                        if (
                            last_changed_charger.dampening_power_value_for_car_consumption(current_real_cars_power) == 0
                            and current_reduced_states[last_changed_charger][0] >= last_changed_charger.min_charge
                        ):
                            # this is a transition to a 0 dampening
                            do_dampen_transition = False
                        elif (
                            last_changed_charger.dampening_power_value_for_car_consumption(
                                self.know_reduced_state_real_power
                            )
                            == 0
                            and self.know_reduced_state[last_changed_charger][0] >= last_changed_charger.min_charge
                        ):
                            # this is a transition from a 0 dampening
                            do_dampen_transition = False

                        if do_dampen_transition:
                            _LOGGER.info(
                                f"dyn_handle: dampening transition case {last_changed_charger.name} from {self.know_reduced_state[last_changed_charger]} to {current_reduced_states[last_changed_charger]} delta {delta_power}W ({current_real_cars_power} - {self.know_reduced_state_real_power})"
                            )
                            last_changed_charger.update_car_dampening_value(
                                time=time,
                                amperage=None,
                                amperage_transition=(
                                    self.know_reduced_state[last_changed_charger],
                                    current_reduced_states[last_changed_charger],
                                ),
                                power_value_or_delta=delta_power,
                                can_be_saved=(
                                    (time - verified_correct_state_time).total_seconds()
                                    > 2 * CHARGER_ADAPTATION_WINDOW_S
                                ),
                            )
                        else:
                            _LOGGER.info(
                                f"dyn_handle: can't dampening {last_changed_charger.name} current_real_cars_power {current_real_cars_power}W, know_reduced_state_real_power {self.know_reduced_state_real_power}W, from {self.know_reduced_state[last_changed_charger]} to {current_reduced_states[last_changed_charger]} so no transition"
                            )

                allow_budget_reset = False
                if (
                    self._last_time_reset_budget_done is None
                    or (time - self._last_time_reset_budget_done).total_seconds() > TIME_OK_BETWEEN_BUDGET_RESET_S
                ):
                    allow_budget_reset = True

                if (
                    self._last_time_should_reset_budget_received is not None
                    and (time - self._last_time_should_reset_budget_received).total_seconds()
                    > TIME_OK_SHOULD_BUDGET_RESET_S
                ):
                    allow_budget_reset = True

                # Fix D: filter out chargers in amp-change cooldown period
                budget_chargers = []
                for cs in actionable_chargers:
                    if (
                        cs.charger._last_amp_change_time is not None
                        and (time - cs.charger._last_amp_change_time).total_seconds() < CHARGER_ADAPTATION_WINDOW_S
                    ):
                        # Keep current amp as budget so apply_budget_strategy won't crash
                        cs.budgeted_amp = cs.current_real_max_charging_amp or 0
                        cs.budgeted_num_phases = cs.current_active_phase_number or (3 if cs.charger.physical_3p else 1)
                        _LOGGER.debug(
                            "dyn_handle: skipping %s for budgeting, amp change cooldown (%ss since last change)",
                            cs.name,
                            (time - cs.charger._last_amp_change_time).total_seconds(),
                        )
                    else:
                        budget_chargers.append(cs)

                if len(budget_chargers) == 0:
                    _LOGGER.debug("dyn_handle: all chargers in cooldown, skipping budgeting")
                    success = False
                    should_do_reset_allocation = False
                    done_reset_budget = False
                else:
                    (
                        success,
                        should_do_reset_allocation,
                        done_reset_budget,
                    ) = await self.budgeting_algorithm_minimize_diffs(
                        budget_chargers,
                        full_available_home_power,
                        grid_available_home_power,
                        allow_budget_reset,
                        time,
                        current_real_cars_power=current_real_cars_power,
                    )
                if done_reset_budget:
                    self._last_time_reset_budget_done = time
                    self._last_time_should_reset_budget_received = None
                elif should_do_reset_allocation:
                    if self._last_time_should_reset_budget_received is None:
                        self._last_time_should_reset_budget_received = time
                else:
                    self._last_time_should_reset_budget_received = None

                if success:
                    await self.apply_budget_strategy(actionable_chargers, current_real_cars_power, time)

    def _update_and_prob_for_amps_reduction(
        self, old_amps, new_amps, estimated_current_amps, time
    ) -> tuple[bool, bool]:

        old_res, prev_diff_amps = self._is_current_acceptable_and_diff(
            new_amps=old_amps, estimated_current_amps=estimated_current_amps, time=time
        )

        if old_res:
            return True, False

        new_res, diff_amps = self._is_current_acceptable_and_diff(
            new_amps=new_amps, estimated_current_amps=estimated_current_amps, time=time
        )
        # if the reduction went in the right direction
        if max(diff_amps) < max(prev_diff_amps) or new_res:
            return new_res, True
        else:
            return False, False

    def _compute_phantom_surplus(
        self,
        actionable_chargers,
        current_real_cars_power: float | None,
    ) -> float:
        """Compute phantom surplus: expected charger power minus actual measured power.

        Uses tiered detection:
        - Tier 1: per-charger accurate_current_power vs expected power from stored amps
        - Tier 2: group current_real_cars_power vs sum of expected powers
        - Tier 3: no data, returns 0
        """
        total_expected = 0.0
        tier1_actual = 0.0
        tier1_available = True

        for cs in actionable_chargers:
            if cs.current_real_max_charging_amp is None or cs.current_real_max_charging_amp <= 0:
                continue

            num_phases = 3 if cs.charger.physical_3p else 1
            current_phases = cs.current_active_phase_number or num_phases
            expected = cs.get_diff_power(0, num_phases, cs.current_real_max_charging_amp, current_phases)
            if expected is None or expected <= 0:
                continue
            total_expected += expected

            if cs.accurate_current_power is not None:
                tier1_actual += cs.accurate_current_power
            else:
                tier1_available = False

        if total_expected <= 0:
            return 0.0

        # Minimum threshold: 1 amp increment on a 3-phase system or 10% of expected
        min_threshold = max(3 * self.home.voltage, 0.1 * total_expected)

        # Tier 1: per-charger sensors
        if tier1_available:
            phantom = max(0.0, total_expected - tier1_actual)
            if phantom < min_threshold:
                return 0.0
            _LOGGER.debug(
                "phantom surplus tier 1: expected %sW, actual %sW, phantom %sW",
                total_expected,
                tier1_actual,
                phantom,
            )
            return phantom

        # Tier 2: group-level sensor
        if current_real_cars_power is not None:
            phantom = max(0.0, total_expected - current_real_cars_power)
            if phantom < min_threshold:
                return 0.0
            _LOGGER.debug(
                "phantom surplus tier 2: expected %sW, group actual %sW, phantom %sW",
                total_expected,
                current_real_cars_power,
                phantom,
            )
            return phantom

        # Tier 3: no sensors available
        _LOGGER.debug("phantom surplus tier 3: no sensors available, returning 0")
        return 0.0

    async def budgeting_algorithm_minimize_diffs(
        self,
        actionable_chargers,
        full_available_home_power,
        grid_available_home_power,
        allow_budget_reset,
        time: datetime,
        current_real_cars_power: float | None = None,
    ) -> tuple[bool, bool, bool]:

        actionable_chargers = sorted(actionable_chargers, key=lambda cs: cs.charge_score, reverse=True)

        do_reset_allocation = False
        should_do_reset_allocation = False

        # try to check if the "best" charger is in fact not charging when another one is charging
        # allow to stop another one to allow the best one to charge, do that only every hour or so or less
        if len(actionable_chargers) > 1:
            cs_to_stop_can_now = None
            cs_to_stop_by_forcing_it = None

            do_try_to_stop_other_chargers = False
            # the best one is not charging
            # if actionable_chargers[0].possible_amps[0] is not 0: ... it will be started by nature right after in the normal _do_prepare_budgets_for_algo
            if actionable_chargers[0].current_real_max_charging_amp == 0 and (
                actionable_chargers[0].possible_amps
                and actionable_chargers[0].possible_amps[0] == 0
                and len(actionable_chargers[0].possible_amps) > 1
            ):
                do_try_to_stop_other_chargers = True
                _LOGGER.debug(
                    f"budgeting_algorithm_minimize_diffs: DO TRY RESET ALLOCATION for not charging best charger {actionable_chargers[0].name}"
                )

            elif (
                actionable_chargers[0].current_real_max_charging_amp > 0
                and actionable_chargers[0].charger.qs_bump_solar_charge_priority
            ):
                # if there is a bump solar charge priority, we may want to stop all the other chargers to allow the best one to charge
                do_try_to_stop_other_chargers = True
                _LOGGER.debug(
                    f"budgeting_algorithm_minimize_diffs: DO TRY RESET ALLOCATION for bump solar best charger {actionable_chargers[0].name}"
                )

            if do_try_to_stop_other_chargers:
                for i in range(1, len(actionable_chargers)):
                    if (
                        actionable_chargers[i].current_real_max_charging_amp > 0
                        and actionable_chargers[i].can_be_started_and_stopped
                    ):
                        # pick the last possible ones
                        if actionable_chargers[i].possible_amps and actionable_chargers[i].possible_amps[0] == 0:
                            # we can stop it now
                            cs_to_stop_can_now = actionable_chargers[i]
                        else:
                            cs_to_stop_by_forcing_it = actionable_chargers[i]

            if cs_to_stop_can_now is not None or cs_to_stop_by_forcing_it is not None:
                # ok we may have an opportunity to stop a charger to allow the best one to charge
                # check that the last time we did check that was more than an hour ago or so
                should_do_reset_allocation = True
                if allow_budget_reset:
                    if cs_to_stop_can_now is None and cs_to_stop_by_forcing_it is not None:
                        min_s = min(
                            TIME_OK_BETWEEN_CHANGING_CHARGER_STATE_FROM_OFF_TO_ON_S,
                            TIME_OK_BETWEEN_CHANGING_CHARGER_STATE_FROM_ON_TO_OFF_S,
                        )

                        time_to_check = min_s

                        can_change_state = cs_to_stop_by_forcing_it.charger._expected_charge_state.is_ok_to_set(
                            time, time_to_check
                        )

                        if can_change_state:
                            _LOGGER.info(
                                f"budgeting_algorithm_minimize_diffs: DO RESET ALLOCATION, light forcing {cs_to_stop_by_forcing_it.name} to be allowed to stop"
                            )
                            cs_to_stop_can_now = cs_to_stop_by_forcing_it
                            cs_to_stop_by_forcing_it.possible_amps.insert(0, 0)
                        else:
                            _LOGGER.info(
                                f"budgeting_algorithm_minimize_diffs: DO RESET ALLOCATION FAILED FOR NOW, best charger {actionable_chargers[0].name} is not charging, while {cs_to_stop_by_forcing_it.name} is charging, but we cannot stop it now"
                            )

                    if cs_to_stop_can_now:
                        _LOGGER.info(
                            f"budgeting_algorithm_minimize_diffs: DO RESET ALLOCATION, best charger {actionable_chargers[0].name} is not charging, while {cs_to_stop_can_now.name} is"
                        )
                        do_reset_allocation = True

        # we should also take inot account IF NEEDED the fact that with the new need we go grid for nothing:
        # check self.home.get_home_max_available_production_power() : we cannot go over that one,
        # except obviously when we have to (for big charges, etc), to really take from the grid if needed
        # otherwise we will consume from the grid instead of the battery,
        # See below on how we try to enforce that if the budget is already above this and we have room to go down.

        _, current_ok, has_phase_changes = await self._do_prepare_and_shave_budgets(
            actionable_chargers, do_reset_allocation, time
        )

        if current_ok is False and do_reset_allocation is False:
            # we will try to do a reset allocation to see if it can solve the problem
            _LOGGER.info(
                "budgeting_algorithm_minimize_diffs: CAN'T SHAVE CURRENT BUDGETS, TRYING A RESET ALLOCATION !!!!"
            )

            do_reset_allocation = True
            should_do_reset_allocation = True

            _, current_ok, has_phase_changes = await self._do_prepare_and_shave_budgets(
                actionable_chargers, do_reset_allocation, time
            )
        if current_ok is False:
            _LOGGER.error("budgeting_algorithm_minimize_diffs: CAN'T SHAVE BUDGETS !!!!")
            return False, should_do_reset_allocation, False

        # ok we do have the "best" possible base for the chargers
        diff_power_budget, allotted_amps, current_amps = self.get_budget_diffs(actionable_chargers)

        battery_asked_charge = 0.0
        battery_can_discharge = True

        # battery_current_charge = full_available_home_power - grid_available_home_power
        # not exactly true : as there can be clamping by the inverter in the available power
        # use get_battery_charge_values for real battery charge value
        if self.home.battery is not None:
            battery_asked_charge = self.home.battery.get_current_battery_asked_change_for_outside_production_system()
            battery_can_discharge = self.home.battery_can_discharge()
            # battery_asked_charge > 0 : the battery needs to charge
            # battery_asked_charge < 0 : the battery needs to discharge: it means if a charger is "post battery" we don't charge the car ?

        # in case of "no reset" allocation, we will try to minimize the diffs
        # this algorithm will only try to move "a bit" the chargers to reach the power budget
        # if power_budget is negative : we need to go down and find the best charger to go down
        # if power_budget is positive : we need to go up to consume extra solar and find the best charger to go up
        # else:
        # try to get as close as possible to the power budget, without going over it

        initial_power_budget = full_available_home_power - diff_power_budget

        # if all are after battery WE MUST respect battery asked charge
        all_after = True
        for charger_idx, cs in enumerate(actionable_chargers):
            if battery_asked_charge > 0 and cs.is_before_battery is False:
                # if we are AFTER battery : we shouldn't consume what the solver computed for the battery
                initial_power_budget = full_available_home_power - battery_asked_charge - diff_power_budget
            else:
                initial_power_budget = full_available_home_power - diff_power_budget
                all_after = False
                break

        if all_after is False:
            # check if in fact we need to consume more because the battery need extra discharging
            for charger_idx, cs in enumerate(actionable_chargers):
                if (
                    battery_asked_charge < 0
                    and cs.is_before_battery
                    and battery_can_discharge
                    and cs.command.is_like(CMD_AUTO_GREEN_CONSIGN)
                    and cs.command.power_consign > 0
                ):
                    # case where solver asked to overconsume battery power, battery_asked_charge negative so we add that to budget
                    # the issue is that in that case if we go over the inverter clamping (because of this budget) we will consume from
                    # the grid instead of the battery, so we need to take that into account in the budget to try to avoid that
                    initial_power_budget = full_available_home_power - battery_asked_charge - diff_power_budget
                    break

        # check if we are already over power budget (for the inverter and battery capabilities)
        has_green_charger = any(cs.command.is_green() for cs in actionable_chargers)

        # Phantom surplus: detect expected-but-not-yet-drawn charger power
        phantom_surplus = 0.0
        if has_green_charger:
            phantom_surplus = self._compute_phantom_surplus(
                actionable_chargers,
                current_real_cars_power,
            )
            if phantom_surplus > 0:
                initial_power_budget -= phantom_surplus
                _LOGGER.info(
                    "budgeting: subtracting phantom surplus %sW from green budget, adjusted budget %sW",
                    phantom_surplus,
                    initial_power_budget,
                )

        home_load_power_value = None
        home_max_available_production_power = None

        home_load_powers = self.home.get_device_power_values(
            CHARGER_ADAPTATION_WINDOW_S, time, use_fallback_command=False
        )

        if home_load_powers is not None and len(home_load_powers) > 0:
            home_load_power_value = self._extracts_power_value_from_data(home_load_powers, time)

        # Compute robust production cap: min(dynamic, static) for the tightest bound
        if has_green_charger or self.home.is_off_grid():
            dynamic_cap = self.home.get_home_max_available_production_power()
            if dynamic_cap is None or dynamic_cap <= 0:
                dynamic_cap = None
            static_cap = self.home.get_current_maximum_production_output_power()
            if static_cap is None or static_cap <= 0:
                static_cap = None

            if dynamic_cap is not None and static_cap is not None:
                home_max_available_production_power = min(dynamic_cap, static_cap)
            elif dynamic_cap is not None:
                home_max_available_production_power = dynamic_cap
            elif static_cap is not None:
                home_max_available_production_power = static_cap
            elif self.home.solar_plant is not None:
                # Conservative fallback: solar inverter max only
                fallback = self.home.solar_plant.solar_max_output_power_value
                if fallback is not None and fallback > 0:
                    home_max_available_production_power = fallback

            # When home_load_power_value is None, use conservative fallback
            if home_load_power_value is None and home_max_available_production_power is not None:
                # Cap budget to production capacity directly (conservative)
                initial_power_budget = min(initial_power_budget, home_max_available_production_power)
                _LOGGER.debug(
                    "budgeting: green mode with no home load sensor, capping budget to production cap %sW",
                    home_max_available_production_power,
                )

        # Fix C: correct home_load for transient charger power dips before production cap checks
        if home_load_power_value is not None and phantom_surplus > 0:
            home_load_power_value += phantom_surplus
            _LOGGER.debug(
                "budgeting: adjusted home_load by phantom surplus %sW, corrected home_load %sW",
                phantom_surplus,
                home_load_power_value,
            )

        # Fix A: cap battery-discharge portion of budget by actual inverter headroom
        if home_load_power_value is not None and home_max_available_production_power is not None:
            inverter_headroom = max(0, home_max_available_production_power - home_load_power_value)
            if initial_power_budget > inverter_headroom:
                _LOGGER.info(
                    "budgeting: capping battery-discharge budget %sW to inverter headroom %sW "
                    "(production_cap %sW, home_load %sW)",
                    initial_power_budget,
                    inverter_headroom,
                    home_max_available_production_power,
                    home_load_power_value,
                )
                initial_power_budget = inverter_headroom

        if home_load_power_value is not None and home_max_available_production_power is not None:
            # For green mode chargers, ensure total home consumption stays within production limits

            new_home_power_consumption = home_load_power_value + diff_power_budget + initial_power_budget

            if new_home_power_consumption >= home_max_available_production_power:
                initial_effective_available_budget_with_no_diff_budget = initial_power_budget + diff_power_budget

                if do_reset_allocation is False and allow_budget_reset is True:
                    _LOGGER.info(
                        "budgeting: over production cap with green chargers, try budget reset, "
                        "home_load %sW, production_cap %sW, diff %sW, total %sW",
                        home_load_power_value,
                        home_max_available_production_power,
                        diff_power_budget,
                        new_home_power_consumption,
                    )

                    do_reset_allocation = True
                    should_do_reset_allocation = True

                    _, current_ok, has_phase_changes = await self._do_prepare_and_shave_budgets(
                        actionable_chargers, do_reset_allocation, time
                    )
                    # ok we do have the "best" possible base for the chargers

                    diff_power_budget, allotted_amps, current_amps = self.get_budget_diffs(actionable_chargers)
                    initial_power_budget = initial_effective_available_budget_with_no_diff_budget - diff_power_budget
                    new_home_power_consumption = home_load_power_value + diff_power_budget + initial_power_budget

                    if new_home_power_consumption >= home_max_available_production_power:
                        _LOGGER.info(
                            "budgeting: still over production cap after reset, "
                            "home_load %sW, production_cap %sW, diff %sW, total %sW",
                            home_load_power_value,
                            home_max_available_production_power,
                            diff_power_budget,
                            new_home_power_consumption,
                        )

                if new_home_power_consumption >= home_max_available_production_power:
                    _LOGGER.warning(
                        "budgeting: capping budget to production limit for green chargers, "
                        "home_load %sW, production_cap %sW, diff %sW, total %sW",
                        home_load_power_value,
                        home_max_available_production_power,
                        diff_power_budget,
                        new_home_power_consumption,
                    )

                    initial_power_budget = min(
                        initial_power_budget,
                        home_max_available_production_power - home_load_power_value - diff_power_budget,
                    )

        if do_reset_allocation:
            do_more_important_charger_first = True
        else:
            do_more_important_charger_first = initial_power_budget >= 0

        initial_increase = initial_power_budget >= 0

        # sort the charger according to their score, if increase put the most important to finish the charge first
        # if decrease: remove charging from less important first (lower score)
        actionable_chargers = sorted(
            actionable_chargers, key=lambda cs: cs.charge_score, reverse=do_more_important_charger_first
        )

        if do_reset_allocation:
            allow_state_changes = [True]
        else:
            allow_state_changes = [False, True]

        if has_phase_changes:
            if do_reset_allocation:
                check_phase_change = [True, False]
            else:
                check_phase_change = [False, True]
        else:
            check_phase_change = [False]

        _LOGGER.info(
            f"budgeting_algorithm_minimize_diffs: {[cs.name for cs in actionable_chargers]} full_available_home_power {full_available_home_power} grid_available_home_power {grid_available_home_power} diff_power_budget {diff_power_budget} power_budget {initial_power_budget} battery_asked_charge {battery_asked_charge}, increase {initial_increase}, budget_allotted_amps {allotted_amps} do_reset_allocation {do_reset_allocation}"
        )

        do_stop = False
        global_diff_power = 0

        for allow_state_change in allow_state_changes:
            for allow_phase_change in check_phase_change:
                for charger_idx, cs in enumerate(actionable_chargers):
                    power_budget = initial_power_budget

                    if power_budget < 0:
                        increase = False
                        stop_on_first_change = False
                    else:
                        increase = True
                        stop_on_first_change = True

                    if do_reset_allocation or cs.command.is_like_one_of_cmds([CMD_AUTO_PRICE, CMD_AUTO_FROM_CONSIGN]):
                        stop_on_first_change = False

                    if (increase is False and power_budget - global_diff_power >= 0) or (
                        increase is True and power_budget - global_diff_power <= 0
                    ):
                        # we are back on track for solar or we reduced/increased enough
                        continue

                    num_changes = 0

                    while True:
                        next_possible_budgeted_amp, next_possible_num_phases = cs.can_change_budget(
                            allow_state_change=allow_state_change,
                            allow_phase_change=allow_phase_change,
                            increase=increase,
                        )
                        if next_possible_budgeted_amp is None:
                            _LOGGER.info(
                                f"budgeting_algorithm_minimize_diffs ({cs.name} {cs.command}): forbid change because of can_change_budget possible_amps {cs.possible_amps} current_amps {cs.get_current_charging_amps()} budgeted_amp {cs.get_budget_amps()} increase {increase}"
                            )
                        else:
                            diff_power = cs.get_diff_power(
                                cs.budgeted_amp,
                                cs.budgeted_num_phases,
                                next_possible_budgeted_amp,
                                next_possible_num_phases,
                            )

                            if diff_power is None:
                                next_possible_budgeted_amp = None
                                _LOGGER.info(
                                    f"budgeting_algorithm_minimize_diffs ({cs.name} {cs.command}): forbid change because of diff_power None power_budget {power_budget - global_diff_power} diff_power {diff_power} increase {increase} from {cs.get_budget_amps()} to next_possible_budgeted_amp {next_possible_budgeted_amp} next_possible_num_phases {next_possible_num_phases}"
                                )
                            else:
                                new_alloted_amps = diff_amps(allotted_amps, cs.get_budget_amps())
                                new_alloted_amps = add_amps(
                                    new_alloted_amps,
                                    cs.get_amps_from_values(next_possible_budgeted_amp, next_possible_num_phases),
                                )

                                if increase:
                                    if power_budget - global_diff_power - diff_power >= 0:
                                        # ok good change, we still have some power to give
                                        pass
                                    else:
                                        # no we exhausted too far the available solar budget
                                        _LOGGER.info(
                                            f"budgeting_algorithm_minimize_diffs ({cs.name} {cs.command}): forbid change because of power_budget {power_budget - global_diff_power} diff_power {diff_power} battery_asked_charge {battery_asked_charge} increase {increase} from {cs.get_budget_amps()} to next_possible_budgeted_amp {next_possible_budgeted_amp} next_possible_num_phases {next_possible_num_phases}"
                                        )
                                        next_possible_budgeted_amp = None

                                    if (
                                        next_possible_budgeted_amp is not None
                                        and battery_asked_charge > 0
                                        and all_after is False
                                        and cs.is_before_battery is False
                                        and power_budget - global_diff_power - diff_power - battery_asked_charge < 0
                                    ):
                                        # the budget of a mixed group includes the battery's share, only a
                                        # before-battery charger is allowed to use it
                                        _LOGGER.info(
                                            "budgeting_algorithm_minimize_diffs (%s %s): forbid change because of battery reservation for after-battery charger, power_budget %s diff_power %s battery_asked_charge %s from %s to next_possible_budgeted_amp %s",
                                            cs.name,
                                            cs.command,
                                            power_budget - global_diff_power,
                                            diff_power,
                                            battery_asked_charge,
                                            cs.get_budget_amps(),
                                            next_possible_budgeted_amp,
                                        )
                                        next_possible_budgeted_amp = None

                                    if (
                                        next_possible_budgeted_amp is not None
                                        and cs.is_before_battery is False
                                        # a reset first drops a running car's budget to 0: only prevent real starts
                                        and cs.current_real_max_charging_amp == 0
                                        and cs.budgeted_amp == 0
                                        and any(
                                            other.bump_solar
                                            and other.possible_amps == [0]
                                            and other.charge_score > cs.charge_score
                                            for other in actionable_chargers
                                        )
                                    ):
                                        # started now, it would hold its own lockout against the bump car, whose
                                        # OFF->ON lockout is about to end
                                        _LOGGER.info(
                                            "budgeting_algorithm_minimize_diffs (%s %s): forbid start of after-battery charger while a higher score bump solar charger is locked off",
                                            cs.name,
                                            cs.command,
                                        )
                                        next_possible_budgeted_amp = None

                                if next_possible_budgeted_amp is not None:
                                    if (
                                        self._is_current_acceptable(
                                            new_amps=new_alloted_amps, estimated_current_amps=current_amps, time=time
                                        )
                                        is False
                                    ):
                                        next_possible_budgeted_amp = None
                                        _LOGGER.info(
                                            f"budgeting_algorithm_minimize_diffs ({cs.name} {cs.command}): forbid change because of dynamic_group new_amps {new_alloted_amps} estimated_current_amps {current_amps}"
                                        )

                                if next_possible_budgeted_amp is not None:
                                    global_diff_power += diff_power
                                    allotted_amps = new_alloted_amps

                                    _LOGGER.info(
                                        f"budgeting_algorithm_minimize_diffs ({cs.name} {cs.command}): allowing change from {cs.budgeted_amp}A to {next_possible_budgeted_amp}A, new power_budget {power_budget - global_diff_power}, diff_power {diff_power} battery_asked_charge {battery_asked_charge}, increase {increase}, new allotted_amps {allotted_amps}"
                                    )
                                    cs.budgeted_amp = next_possible_budgeted_amp
                                    cs.budgeted_num_phases = next_possible_num_phases

                                    num_changes += 1

                                    if increase is False and power_budget - global_diff_power >= 0:
                                        # we are back on track for solar or we reduced enough
                                        next_possible_budgeted_amp = None  # to break while the loop
                                    elif increase is True and power_budget - global_diff_power <= 0:
                                        # we are back on track for solar or we increased enough
                                        next_possible_budgeted_amp = None

                                    if initial_increase is False and initial_power_budget - global_diff_power >= 0:
                                        # we reached the initial goal of reduction
                                        next_possible_budgeted_amp = None  # to break while the loop
                                        do_stop = True
                                    elif initial_increase is True and initial_power_budget - global_diff_power <= 0:
                                        # we reached the initial goal of increase
                                        next_possible_budgeted_amp = None  # to break while the loop
                                        do_stop = True

                        if do_stop or next_possible_budgeted_amp is None or (num_changes > 0 and stop_on_first_change):
                            # we can't change this charger anymore ... just stop here
                            break

                    if stop_on_first_change and num_changes > 0:
                        do_stop = True

                    if do_stop:
                        break

                if do_stop:
                    break

            if do_stop:
                break

        # optimize cost usage in case battery won't be used
        if max(grid_available_home_power, full_available_home_power) > 0:
            do_price_check = False
            for cs in actionable_chargers:
                if cs.command.is_like_one_of_cmds([CMD_AUTO_PRICE, CMD_AUTO_FROM_CONSIGN]):
                    do_price_check = True
                    break

            if do_price_check and self.home.battery_can_discharge() is False:
                diff_power_budget, allotted_amps, current_amps = self.get_budget_diffs(actionable_chargers)

                # we will compute here if the price to take "more" power is better than the best
                # electricity rate we may have

                # check we have room to expand, and allocate amps
                if self._is_current_acceptable(
                    new_amps=add_amps(allotted_amps, [1, 1, 1]), estimated_current_amps=current_amps, time=time
                ):
                    _LOGGER.info("dyn_handle: auto-price case")

                    best_price = self.home.get_best_tariff(time)
                    durations_eval_s = 2 * CHARGER_ADAPTATION_WINDOW_S
                    current_price = self.home.get_tariff(time, time + timedelta(seconds=durations_eval_s))

                    # find the smallest possible increment in power
                    smallest_power_increment = None
                    cs_to_update = None
                    new_amp_budget = None
                    next_num_phases_budget = None

                    # try to augment first the most important ones
                    actionable_chargers = sorted(actionable_chargers, key=lambda cs: cs.charge_score, reverse=True)

                    for cs in actionable_chargers:
                        if cs.command.is_like_one_of_cmds([CMD_AUTO_GREEN_ONLY, CMD_AUTO_GREEN_CAP]):
                            # no need to try to augment on the green only: reserve it to the price ones
                            continue

                        next_budgeted_amp, next_budgeted_num_phases = cs.can_change_budget(
                            allow_state_change=True, allow_phase_change=True, increase=True
                        )

                        if next_budgeted_amp is not None:
                            diff_power = cs.get_diff_power(
                                cs.budgeted_amp, cs.budgeted_num_phases, next_budgeted_amp, next_budgeted_num_phases
                            )

                            new_alloted_amps = diff_amps(allotted_amps, cs.get_budget_amps())
                            new_alloted_amps = add_amps(
                                new_alloted_amps, cs.get_amps_from_values(next_budgeted_amp, next_budgeted_num_phases)
                            )

                            if (
                                self._is_current_acceptable(
                                    new_amps=new_alloted_amps, estimated_current_amps=current_amps, time=time
                                )
                                and diff_power > 0
                            ):
                                if smallest_power_increment is None or diff_power < smallest_power_increment:
                                    smallest_power_increment = diff_power
                                    cs_to_update = cs
                                    new_amp_budget = next_budgeted_amp
                                    next_num_phases_budget = next_budgeted_num_phases

                    if smallest_power_increment is not None:
                        _LOGGER.info("dyn_handle: auto-price extended charge %s", smallest_power_increment)
                        additional_added_energy = (smallest_power_increment * durations_eval_s) / 3600.0
                        cost = (
                            (
                                (
                                    diff_power_budget
                                    + smallest_power_increment
                                    - max(grid_available_home_power, full_available_home_power)
                                )
                                * durations_eval_s
                            )
                            / 3600.0
                        ) * current_price
                        cost_per_watt_h = cost / additional_added_energy

                        if cost_per_watt_h < best_price:
                            cs_to_update.budgeted_amp = new_amp_budget
                            cs_to_update.budgeted_num_phases = next_num_phases_budget

        return True, should_do_reset_allocation, do_reset_allocation

    async def _do_prepare_and_shave_budgets(
        self, actionable_chargers: list[Any], do_reset_allocation: bool, time: datetime
    ) -> tuple[list[Any] | Any, bool, bool]:
        current_amps, has_phase_changes, mandatory_amps = await self._do_prepare_budgets_for_algo(
            actionable_chargers, do_reset_allocation
        )

        if (
            self._isolated_reserved_amps != [0.0, 0.0, 0.0]
            and self._is_current_acceptable(new_amps=mandatory_amps, estimated_current_amps=current_amps, time=time)
            is False
        ):
            # QS-376: the amps reserved for isolated (start-stuck) members only limit the
            # growth of the others; they must never force a member below its minimum. Release
            # them for this cycle before anything is shaved.
            self.log_info_on_change(
                f"reservation_release:{self.name}",
                True,
                time,
                "_do_prepare_and_shave_budgets: %s releasing %s A reserved for isolated chargers (minimums do not fit)",
                self.name,
                self._isolated_reserved_amps,
            )
            self._isolated_reserved_amps = [0.0, 0.0, 0.0]

        # first bad case of amps overly booked by the solver for example...
        new_mandatory_amps = await self._shave_mandatory_budgets(
            actionable_chargers, current_amps, mandatory_amps, time
        )

        # ok in case of change redo the budgets allocations
        if are_amps_equal(new_mandatory_amps, mandatory_amps) is False:
            current_amps, has_phase_changes, mandatory_amps = await self._do_prepare_budgets_for_algo(
                actionable_chargers, do_reset_allocation
            )

        as_list, current_ok = await self._shave_current_budgets(actionable_chargers, time)
        return as_list, current_ok, has_phase_changes

    async def _do_prepare_budgets_for_algo(self, actionable_chargers, do_reset_allocation):
        current_amps = [0.0, 0.0, 0.0]
        mandatory_amps = [0.0, 0.0, 0.0]
        has_phase_changes = False
        for cs in actionable_chargers:
            if not cs.possible_amps or not cs.possible_num_phases:
                _LOGGER.warning(
                    "_do_prepare_budgets_for_algo: %s has empty possible_amps or possible_num_phases, defaulting to off",
                    cs.name,
                )
                default_num_phases = 3 if cs.charger.physical_3p else 1
                cs.budgeted_amp = 0
                cs.budgeted_num_phases = default_num_phases
                continue

            if do_reset_allocation:
                # put the minimum values for the amps
                cs.budgeted_amp = cs.possible_amps[0]
                cs.budgeted_num_phases = min(cs.possible_num_phases)
            else:
                # keep the current values as much as we can to minimize the diffs
                cs.budgeted_amp = max(cs.current_real_max_charging_amp, cs.possible_amps[0])
                if cs.current_active_phase_number in cs.possible_num_phases:
                    cs.budgeted_num_phases = cs.current_active_phase_number
                else:
                    cs.budgeted_num_phases = min(cs.possible_num_phases)  # get to one phase if unknown

            if len(cs.possible_num_phases) > 1:
                has_phase_changes = True

            current_amps = add_amps(current_amps, cs.get_current_charging_amps())
            mandatory_amps = add_amps(
                mandatory_amps, cs.get_amps_from_values(cs.possible_amps[0], cs.budgeted_num_phases)
            )
        return current_amps, has_phase_changes, mandatory_amps

    async def _shave_current_budgets(self, actionable_chargers, time):

        current_ok = True
        diff_power_budget, alloted_amps, current_amps = self.get_budget_diffs(actionable_chargers)
        # check first if we are not already in a bad amps situation with the current amps
        if self._is_current_acceptable(new_amps=alloted_amps, estimated_current_amps=current_amps, time=time) is False:
            # ok we know it is possible to shave to reach the max phase current, due to the preparation before
            _LOGGER.info(
                f"_shave_current_budgets: group too much {self.name} {alloted_amps} > {self.dynamic_group.dyn_group_max_phase_current}"
            )
            # start decrease the lower scores
            actionable_chargers = sorted(actionable_chargers, key=lambda cs: cs.charge_score)
            current_ok = False

            # Try to switch phase if possible to reach budget
            for cs in actionable_chargers:
                if cs.budgeted_num_phases == 1 and len(cs.possible_num_phases) > 1:
                    # we can lower the circuit amps by going 3 phases
                    # but we need to check if the phase of the current charger is at problem or not : else we will lower the wrong phase and increases the others

                    budget = cs.get_budget_amps()
                    new_alloted_amps = diff_amps(alloted_amps, budget)
                    try_amp, _, try_amps = cs.get_amps_phase_switch(from_amp=cs.budgeted_amp, from_num_phase=1)
                    new_alloted_amps = add_amps(new_alloted_amps, try_amps)

                    res_probe, do_update = self._update_and_prob_for_amps_reduction(
                        old_amps=alloted_amps, new_amps=new_alloted_amps, estimated_current_amps=current_amps, time=time
                    )
                    if do_update:
                        alloted_amps = new_alloted_amps
                        cs.budgeted_amp = try_amp
                        cs.budgeted_num_phases = 3

                    if res_probe:
                        current_ok = True
                        break

            if current_ok is False:
                for allow_state_change in [False, True]:
                    while True:
                        has_shaved = False
                        for cs in actionable_chargers:
                            next_amp, next_num_phases = cs.can_change_budget(
                                allow_state_change=allow_state_change, allow_phase_change=False, increase=False
                            )
                            if next_amp is not None:
                                _LOGGER.info(
                                    f"_shave_current_budgets:  shaving {cs.name} from {cs.budgeted_amp} to {next_amp}"
                                )
                                alloted_amps = diff_amps(alloted_amps, cs.get_budget_amps())
                                cs.budgeted_amp = next_amp
                                cs.budgeted_num_phases = next_num_phases
                                alloted_amps = add_amps(alloted_amps, cs.get_budget_amps())
                                has_shaved = True

                            if self._is_current_acceptable(
                                new_amps=alloted_amps, estimated_current_amps=current_amps, time=time
                            ):
                                current_ok = True
                                break
                        if current_ok:
                            break

                        if has_shaved is False:
                            # nothing to be removed ....
                            break
                    if current_ok:
                        break
        return actionable_chargers, current_ok

    async def _shave_mandatory_budgets(self, actionable_chargers, current_amps, mandatory_amps, time):

        if (
            self._is_current_acceptable(new_amps=mandatory_amps, estimated_current_amps=current_amps, time=time)
            is False
        ):
            # ouch ... we have to lower the charge of some cars
            _LOGGER.warning("_shave_mandatory_budgets: need to shave some auto consign")

            # first try to stop auto only
            possible_allotment_reached = False

            # first shave amps as much as we can to get to a proper level, starting with
            # less important chargers
            actionable_chargers = sorted(actionable_chargers, key=lambda cs: cs.charge_score)

            really_stoppable_shave_cs = [cs for cs in actionable_chargers if cs.can_be_started_and_stopped]
            first_stoppable_shave_cs = [
                cs
                for cs in actionable_chargers
                if (cs.command.is_like_one_of_cmds([CMD_AUTO_GREEN_ONLY, CMD_AUTO_GREEN_CAP, CMD_AUTO_PRICE]))
            ]
            shave_only_amps_cs = [
                cs for cs in actionable_chargers if cs.possible_amps and cs.possible_amps[0] > cs.charger.min_charge
            ]

            for cs_s in [really_stoppable_shave_cs, first_stoppable_shave_cs, shave_only_amps_cs, actionable_chargers]:
                if possible_allotment_reached:
                    break

                while possible_allotment_reached is False:
                    has_shaved = False
                    for cs in cs_s:
                        if not cs.possible_amps:
                            continue
                        if cs.possible_amps[0] > 0:
                            # we can lower the charge by stopping it if needed

                            if cs.possible_amps[0] == cs.charger.min_charge:
                                insert_front = 0
                                delta_remove = cs.possible_amps[0]
                            else:
                                insert_front = cs.possible_amps[0] - 1
                                delta_remove = 1

                            updated_amps = cs.update_amps_with_delta(
                                mandatory_amps, num_phases=cs.budgeted_num_phases, delta=-delta_remove
                            )

                            res_probe, do_update = self._update_and_prob_for_amps_reduction(
                                old_amps=mandatory_amps,
                                new_amps=updated_amps,
                                estimated_current_amps=current_amps,
                                time=time,
                            )
                            if do_update:
                                cs.possible_amps.insert(0, insert_front)
                                has_shaved = True
                                mandatory_amps = updated_amps

                            if res_probe is True:
                                possible_allotment_reached = True
                                break

                    if has_shaved is False:
                        # no more possibilities ...
                        break

                    if possible_allotment_reached:
                        break

        return mandatory_amps

    async def apply_budget_strategy(self, actionable_chargers, current_real_cars_power, time):

        if len(actionable_chargers) == 0:
            return

        if current_real_cars_power is None:
            self.know_reduced_state = None
            self.know_reduced_state_real_power = None
        else:
            if len(actionable_chargers) > 0:
                self.know_reduced_state = {}
                for cs in actionable_chargers:
                    self.know_reduced_state[cs.charger] = (
                        cs.current_real_max_charging_amp,
                        cs.current_active_phase_number,
                    )
                self.know_reduced_state_real_power = current_real_cars_power

        max_amps_in_worst_case_scenario = [0.0, 0.0, 0.0]
        current_amps = [0.0, 0.0, 0.0]

        for cs in actionable_chargers:
            curr_amps = cs.get_current_charging_amps()
            budget_amps = cs.get_budget_amps()
            current_amps = add_amps(current_amps, curr_amps)
            # it is really pessimistic here: was the worse of the worse when switching phase, it may add up
            max_curr_amps = [max(curr_amps[i], budget_amps[i]) for i in range(3)]
            max_amps_in_worst_case_scenario = add_amps(max_amps_in_worst_case_scenario, max_curr_amps)

        if (
            self._is_current_acceptable(
                new_amps=max_amps_in_worst_case_scenario, estimated_current_amps=current_amps, time=time
            )
            is False
        ):
            # even if the sum of amps is ok, we may have the sum of charger amps during the change that is too high
            # we will split the chargers in 2 groups, the one that are decreasing in amps and the one that are increasing

            increasing_cs = []
            decreasing_cs = []
            remaining_cs = []

            # with phase switch beware, not so easy to know which of the charger will really decrease stuff
            # the easy case is if amps are decreasing while remaining on the same phase
            for cs in actionable_chargers:
                if (
                    cs.budgeted_amp == cs.current_real_max_charging_amp
                    and cs.budgeted_num_phases == cs.current_active_phase_number
                ):
                    decreasing_cs.append(cs)
                elif cs.budgeted_amp == 0 and cs.current_real_max_charging_amp > 0:
                    decreasing_cs.append(cs)
                elif (
                    cs.budgeted_amp < cs.current_real_max_charging_amp
                    and cs.budgeted_num_phases == cs.current_active_phase_number
                ):
                    decreasing_cs.append(cs)
                elif cs.budgeted_amp < cs.current_real_max_charging_amp and cs.budgeted_num_phases == 1:
                    decreasing_cs.append(cs)
                elif cs.budgeted_amp > 0 and cs.current_real_max_charging_amp == 0:
                    increasing_cs.append(cs)
                elif (
                    cs.budgeted_amp > cs.current_real_max_charging_amp
                    and cs.budgeted_num_phases == cs.current_active_phase_number
                ):
                    increasing_cs.append(cs)
                elif cs.budgeted_amp > cs.current_real_max_charging_amp and cs.budgeted_num_phases == 3:
                    increasing_cs.append(cs)
                else:
                    # the one to be allocated for first or second phase
                    remaining_cs.append(cs)

            # in remaining we have phase changes that may lead to an overcharge of one circuit ex : a budget one phase on phase 1 with 32
            # and we have another one that was on phase 2 with 27 ... that is going 3 phases to will add 9 to the phase 1 that is already in 32,
            # so this phase change couldn't happen in the first one... do the one in remaining in the first phase ONLY

            # by construction the budgeted_num_phases and current_active_phase_number are different
            # start by adding the "reduction" part of a phase switch first, then do the increase partso we are sure all is well
            if len(remaining_cs) > 1:
                for cs in remaining_cs:
                    cs_copy = cs.duplicate()
                    if cs.budgeted_num_phases == 1 and cs.current_active_phase_number == 3:
                        cs_copy.budget_amp = min(cs.budgeted_amp, cs.current_real_max_charging_amp)
                        decreasing_cs.append(cs_copy)
                        increasing_cs.append(cs)
                    elif cs.budgeted_num_phases == 3 and cs.current_active_phase_number == 1:
                        cs_copy.budget_amp = min(cs.budgeted_amp, cs.current_real_max_charging_amp)
                        cs_copy.budgeted_num_phases = 1
                        decreasing_cs.append(cs_copy)
                        increasing_cs.append(cs)
                    else:
                        _LOGGER.error(
                            f"apply_budget_strategy: can't add remaining budget/current: {cs.budgeted_amp}/{cs.current_real_max_charging_amp} {cs.budgeted_num_phases}/{cs.current_active_phase_number}"
                        )
                        increasing_cs.append(cs)

            for cs in actionable_chargers:
                if cs.budgeted_amp > cs.current_real_max_charging_amp:
                    increasing_cs.append(cs)
                elif cs.budgeted_amp < cs.current_real_max_charging_amp:
                    decreasing_cs.append(cs)

            cs_to_apply = decreasing_cs
            self.remaining_budget_to_apply = increasing_cs

            _LOGGER.info("apply_budget_strategy: need to split updates %s/%s", len(decreasing_cs), len(increasing_cs))
        else:
            cs_to_apply = actionable_chargers
            self.remaining_budget_to_apply = []

        if cs_to_apply:
            await self.apply_budgets(cs_to_apply, actionable_chargers, time, check_charger_state=False)

    async def apply_budgets(self, cs_to_apply, actionable_chargers, time: datetime, check_charger_state=False):

        if check_charger_state:
            # we need to check again if the charger are still active !!!
            chargers = {}
            do_apply = False
            for cs in cs_to_apply:
                chargers[cs.charger] = cs

            # QS-381: a split budget keeps QSChargerStatus snapshots in remaining_budget_to_apply
            # across cycles. If a phase adoption is live and an observation-side change (the D1
            # adoption or a follow) moved the charger's expected phase count AFTER the snapshot was
            # taken, replaying that stale snapshot would look like a fresh phase request (it would
            # clear _phases_adopted_at and re-drive the switch). fix #05: staleness is TIME-based
            # (snapshot taken before _phases_observed_change_at), so a FRESH post-adoption budget
            # is NOT dropped. Drop only the genuinely stale replay.
            for cs in cs_to_apply:
                if cs.charger.is_phase_snapshot_stale(cs):
                    _LOGGER.debug(
                        "apply_budgets: dropping stale phase snapshot replay for %s "
                        "(snapshot current %s / budgeted %s phases, adopted/expected %s)",
                        cs.name,
                        cs.current_active_phase_number,
                        cs.budgeted_num_phases,
                        cs.charger.expected_num_active_phases,
                    )
                    self.remaining_budget_to_apply = None
                    self.know_reduced_state = None
                    return

            num_ok = 0
            current_amps = [0.0, 0.0, 0.0]
            new_amps = [0.0, 0.0, 0.0]
            for cs in actionable_chargers:
                curr_amps = cs.get_current_charging_amps()
                current_amps = add_amps(current_amps, curr_amps)

                if cs.charger in chargers:
                    new_amps = add_amps(new_amps, chargers[cs.charger].get_current_charging_amps())
                    num_ok += 1
                    do_apply = True
                else:
                    new_amps = add_amps(new_amps, curr_amps)

            if num_ok != len(cs_to_apply):
                do_apply = False

            # check now that the new power won't be higher than the amp limit
            if self._is_current_acceptable(new_amps=new_amps, estimated_current_amps=current_amps, time=time) is False:
                do_apply = False

            if do_apply is False:
                self.remaining_budget_to_apply = None
                self.know_reduced_state = None
                return

        for cs in cs_to_apply:
            init_state = cs.charger._expected_charge_state.value
            init_amp = cs.current_real_max_charging_amp
            init_phase_num = cs.current_active_phase_number

            new_amp = cs.budgeted_amp
            if new_amp < cs.charger.min_charge:
                new_amp = (
                    cs.charger.charger_default_idle_charge
                )  # do not use charger min charge so next time we plug ...it may work
                new_state = False
            elif new_amp > cs.charger.max_charge:
                new_amp = cs.charger.max_charge
                new_state = True
            else:
                new_state = True

            new_num_phases = cs.budgeted_num_phases

            if init_state != new_state or (new_amp != init_amp and new_state) or new_num_phases != init_phase_num:
                _LOGGER.info(
                    f"{cs.name} new_amp {new_amp} / init_amp {init_amp} new_state {new_state} / init_state {init_state} new_num_phases {new_num_phases} / init_phase_num {init_phase_num}"
                )
                _LOGGER.info("%s min charge %s max charge %s", cs.name, cs.charger.min_charge, cs.charger.max_charge)

            if init_state != new_state:
                # normally the state change has been checked already to allow or not a change of state in the
                # get_stable_current_charge_status , and the allowed amps
                # if it is done anyway it is because of too high amps for exp...
                cs.charger._set_expected_charge_state(new_state, time)
                cs.charger.num_on_off += 1
                cs.charger.last_state_change_time = time

                if cs.charger._expected_charge_state.last_change_asked is None:
                    _LOGGER.info("Change State: new_state %s delta None", new_state)
                else:
                    _LOGGER.info(
                        f"Change State: new_state {new_state} delta {(time - cs.charger._expected_charge_state.last_change_asked).total_seconds()}s"
                    )

            if new_amp is not None:
                # the idle amps re-applied to a stopped charger are bookkeeping, and a charger being stopped
                # can't overshoot: only a real current change on a charging charger arms the Fix D cooldown
                if new_amp != init_amp and new_state:
                    cs.charger._last_amp_change_time = time
                cs.charger._expected_amperage.set(int(new_amp), time)

            if (
                new_num_phases is not None
                and new_num_phases != cs.charger.expected_num_active_phases
                # a car that stays stopped draws nothing: a reset's minimum phases must not switch it
                and (new_state or init_state is True)
            ):
                # QS-381 fix #03: gate the phase request on the LIVE expected count (the public
                # expected_num_active_phases accessor), not the frozen snapshot init_phase_num. If
                # the expected count changed underneath since the snapshot (e.g. the idle probe
                # adopted the observed count), a budget whose phase count differs from the live
                # expected must still be applied — otherwise the charger gets amps budgeted for the
                # wrong phase count. The stale-replay drop above (is_phase_snapshot_stale, TIME-based
                # since fix #05) is what protects the live-adoption case from a revert; this
                # comparison must not be widened to drop a legitimate 3->1 split replay.
                cs.charger.set_expected_num_active_phases(new_num_phases, time)

            await cs.charger._ensure_correct_state(time)


@dataclass
class _ChargeEnabledRuns:
    """The charge-enabled runs of one charger-status history, kept as the history grows (QS-564).

    A run is `[start, end]`: from a charge-enabled entry to the next entry that is not
    (`end` is None while the run lasts). Only the settled entries, more than
    `CHARGER_STATUS_RUNS_SETTLE_S` before the last one, are read into `runs`;
    `last_settled` is the last of them.
    """

    history: list
    enabled_vals: frozenset[str]
    last_settled: tuple | None
    runs: list[list]


class QSChargerGeneric(LogOnChangeMixin, HADeviceMixin, AbstractLoad):
    conf_type_name = CONF_TYPE_NAME_QSChargerGeneric

    def __init__(self, **kwargs):
        self.charger_plugged = kwargs.pop(CONF_CHARGER_PLUGGED, None)

        self.charger_max_charging_current_number = kwargs.pop(CONF_CHARGER_MAX_CHARGING_CURRENT_NUMBER, None)
        self.charger_charging_current_sensor = kwargs.pop(CONF_CHARGER_CHARGING_CURRENT_SENSOR, None)

        if self.charger_max_charging_current_number is None and self.charger_charging_current_sensor is None:
            _LOGGER.error(
                f"Charger {kwargs.get('name')} must have either {CONF_CHARGER_MAX_CHARGING_CURRENT_NUMBER} or {CONF_CHARGER_CHARGING_CURRENT_SENSOR} defined"
            )
            # raise ValueError(f"Charger {kwargs.get("name")} must have either {CONF_CHARGER_MAX_CHARGING_CURRENT_NUMBER} or {CONF_CHARGER_CHARGING_CURRENT_SENSOR} defined")

        self.charger_pause_resume_switch = kwargs.pop(CONF_CHARGER_PAUSE_RESUME_SWITCH, None)
        self.charger_three_to_one_phase_switch = kwargs.pop(CONF_CHARGER_THREE_TO_ONE_PHASE_SWITCH, None)
        self.charger_max_charge = kwargs.pop(CONF_CHARGER_MAX_CHARGE, 32)
        self.charger_min_charge = kwargs.pop(CONF_CHARGER_MIN_CHARGE, 6)
        self._charger_default_idle_charge = min(self.charger_max_charge, self.charger_min_charge)
        self.charger_reboot_button = kwargs.pop(CONF_CHARGER_REBOOT_BUTTON, None)

        self.charger_latitude = kwargs.pop(CONF_CHARGER_LATITUDE, None)
        self.charger_longitude = kwargs.pop(CONF_CHARGER_LONGITUDE, None)

        self.charger_consumption_W = kwargs.pop(CONF_CHARGER_CONSUMPTION, 70)

        self.charger_status_sensor = kwargs.pop(CONF_CHARGER_STATUS_SENSOR, None)
        self._charge_enabled_runs: _ChargeEnabledRuns | None = None

        self._internal_fake_is_plugged_id = "is_there_a_car_plugged"

        self.car: QSCar | None = None
        self.car_attach_time: datetime | None = None
        # QS-416 floor: best score of the attached car since its attach (cleared by
        # `detach_car`). Set BEFORE `super().__init__`, whose reset() detaches.
        self._attached_car_best_score: float | None = None
        # (car name, floor, saved_at, plug reading at the save): read from storage, then
        # moved to the boot slot by `device_post_home_init`, consumed by the matching
        # `attach_car`.
        self._saved_attached_car_best_score: tuple[str, float, datetime, str | None] | None = None
        self._boot_attached_car_best_score: tuple[str, float, datetime, str | None] | None = None
        # QS-416: save time (and the pinned car's plug reading at the save) of the
        # persisted user car pin (USER_ORIGINATED_CAR_NAME), read from storage, then
        # moved by `device_post_home_init` to the boot slot (pinned car name,
        # saved_at, plug reading) that guards that pin during the boot window.
        self._saved_user_pin_saved_at: datetime | None = None
        self._saved_user_pin_plug_state: str | None = None
        self._boot_user_pin: tuple[str, datetime, str | None] | None = None
        # QS-416 review fix #03 R3-2: the charger was seen plugged (a plugged cycle ran
        # or a car got attached) since its last unplug. The unplug branch clears the
        # user car choice only on that plugged -> unplugged EDGE, so a choice made on
        # an unplugged charger survives until the car is plugged and unplugged again.
        # Not persisted: an unplugged first cycle after a restart is no edge.
        self._seen_plugged: bool = False
        # QS-346: the car this charger last had attached, used to keep the plug-state
        # rescue alive after a `detach_car()` (e.g. a `qs_device_clean_and_reset`) so a
        # faulted charger does not lose the very car that proves it is plugged. Only
        # trusted at use-time while the remembered car is not homed to another charger.
        self._last_attached_car: QSCar | None = None

        # QS-346: one alert per fault episode. `_charger_fault_since` records when the
        # fault was first seen (None while healthy); `_charger_fault_notified` latches
        # once the debounce elapsed and the alert was sent. Neither is part of any reset
        # path, so a mid-episode `reset(keep_commands=True)` does not re-arm the alert.
        self._charger_fault_since: datetime | None = None
        self._charger_fault_notified: bool = False
        # QS-379 S2: records when a fault episode last cleared, so the zero-power
        # check can grant a just-recovered charger its own full re-check window
        # instead of alerting on the first post-recovery cycle (the frozen
        # `last_ping_time_success` would otherwise already be > the window old).
        self._charger_fault_cleared_at: datetime | None = None
        # QS-379 S1: tracks when QS last stopped wanting charge (target not True), used to
        # end a zero-power episode and clear `possible_charge_error_start_time` once QS has
        # not wanted charge for CHARGER_NO_POWER_EPISODE_END_S. None while wanting charge.
        # QS-379 S5: `reset()` clears it too (see there), so a stale "not wanting since"
        # timestamp from a prior plug session cannot clear a future fresh latch.
        self._no_charge_wanted_since: datetime | None = None
        # QS-538: start of the current, uninterrupted offer of current to the car (charge
        # allowed and wanted, confirmed by `_ensure_correct_state`). It gates the "zero power"
        # fallback of `is_car_stopped_asking_current`: right after a resume following a Quiet
        # Solar pause, zero power means the pause, not a car that stopped asking. It describes
        # the charger: a car reattribution without unplug keeps it, an unplug clears it.
        self._charge_offered_since: datetime | None = None
        # QS-538: since when `_ensure_correct_state` has read an unknown charge state over
        # consecutive reads (None while it reads a known one), and when it last read it;
        # see `_track_unknown_charge_state`.
        self._charge_state_unknown_since: datetime | None = None
        self._charge_state_last_read_at: datetime | None = None

        self.charge_state = STATE_UNKNOWN

        self._last_charger_state_prob_time = None

        self._asked_for_reboot_at_time: datetime | None = None
        self._last_amp_change_time: datetime | None = None

        self.minimum_reboot_duration_s = CHARGER_MIN_REBOOT_DURATION_S

        super().__init__(**kwargs)

        data = {
            CONF_CAR_CHARGER_MIN_CHARGE: self.charger_min_charge,
            CONF_CAR_CHARGER_MAX_CHARGE: self.charger_max_charge,
            CONF_CALENDAR: self.calendar,
            CONF_DEVICE_EFFICIENCY: self.efficiency,
            CONF_CAR_IS_INVITED: True,
            CAR_HARD_WIRED_CHARGER: self,
        }

        self._default_generic_car = QSCar(
            hass=self.hass, home=self.home, config_entry=None, name=f"{self.name} generic car", **data
        )

        self._inner_expected_charge_state: QSStateCmd | None = None
        self._inner_amperage: QSStateCmd | None = None
        self._inner_num_active_phases: QSStateCmd | None = None
        # QS-381: set when a never-converging phase switch makes us adopt the observed
        # phase count. A later flip of the switch then follows the observed value instead
        # of re-driving it; a genuine new budget phase request clears it.
        self._phases_adopted_at: datetime | None = None
        # QS-381 fix #05: when the expected phase count last changed from an OBSERVATION (the D1
        # adoption, a follow, and the idle-path set while an adoption is live), not from a budget.
        # is_phase_snapshot_stale drops a replayed snapshot taken before this instant while an
        # adoption is live (TIME-based, not value).
        self._phases_observed_change_at: datetime | None = None

        self.possible_charge_error_start_time: datetime | None = None
        self._warned_person_coverage_triplet: tuple | None = None

        self.reset()

        self.initial_num_in_out_immediate = 1
        self.charge_start_stop_retry_s = CHARGER_START_STOP_RETRY_S
        self._last_requested_update_time = None

        self._unknown_state_vals = set()
        self._unknown_state_vals.update([STATE_UNKNOWN, STATE_UNAVAILABLE])
        self._unknown_state_vals.update(self.get_car_status_unknown_vals())

        self.attach_ha_state_to_probe(
            self.charger_status_sensor,
            is_numerical=False,
            state_invalid_values=self._unknown_state_vals,
            attach_unfiltered=True,
        )

        self.charger_status_sensor_unfiltered = self.get_unfiltered_entity_name(self.charger_status_sensor)

        self.attach_ha_state_to_probe(
            self._internal_fake_is_plugged_id, is_numerical=False, non_ha_entity_get_state=self.is_plugged_state_getter
        )

        _LOGGER.info("Creating Charger: %s", self.name)

        self._power_steps = []

    def update_to_be_saved_extra_device_info(self, data_to_update: dict, time: datetime):
        super().update_to_be_saved_extra_device_info(data_to_update, time)

        # QS-416: persist ONLY the live floor of the attached car, stamped with the
        # save `time`. A restored value still waiting in `_saved_*` / the boot slot is
        # never re-written: it lives in memory until the matching attach, so saves
        # before that attach do not lose it (a 2nd restart inside the boot window
        # does — accepted risk), and a never-transferred `_saved_*` (charger rebuilt
        # after the home init) can never resurrect a stale floor.
        if self.car is not None and self._attached_car_best_score:
            data_to_update[STORAGE_KEY_ATTACHED_CAR_BEST_SCORE_CAR_NAME] = self.car.name
            data_to_update[STORAGE_KEY_ATTACHED_CAR_BEST_SCORE] = self._attached_car_best_score
            data_to_update[STORAGE_KEY_ATTACHED_CAR_BEST_SCORE_SAVED_AT] = time.isoformat()
            data_to_update[STORAGE_KEY_ATTACHED_CAR_BEST_SCORE_PLUG_STATE] = self._car_plug_reading(self.car, time)
        else:
            data_to_update[STORAGE_KEY_ATTACHED_CAR_BEST_SCORE_CAR_NAME] = None
            data_to_update[STORAGE_KEY_ATTACHED_CAR_BEST_SCORE] = None
            data_to_update[STORAGE_KEY_ATTACHED_CAR_BEST_SCORE_SAVED_AT] = None
            data_to_update[STORAGE_KEY_ATTACHED_CAR_BEST_SCORE_PLUG_STATE] = None

        # QS-416: stamp a car pin (persisted with the user-originated data) with the
        # save `time` and the pinned car's plug reading, so the boot guard can lift it
        # on an unplug seen since then. Only a pin on the car ATTACHED here (R5-1): a
        # pre-selection (car not attached here) arms no guard, so an unplug of that car
        # elsewhere cannot lift it across a restart.
        pinned_car_name = self.get_user_originated(USER_ORIGINATED_CAR_NAME)
        if pinned_car_name is not None and self.car is not None and self.car.name == pinned_car_name:
            data_to_update[STORAGE_KEY_USER_PIN_SAVED_AT] = time.isoformat()
            data_to_update[STORAGE_KEY_USER_PIN_PLUG_STATE] = self._car_plug_reading(self.car, time)
        else:
            data_to_update[STORAGE_KEY_USER_PIN_SAVED_AT] = None
            data_to_update[STORAGE_KEY_USER_PIN_PLUG_STATE] = None

    def use_saved_extra_device_info(self, stored_load_info: dict):
        super().use_saved_extra_device_info(stored_load_info)
        self._saved_attached_car_best_score = self._read_saved_attached_car_best_score(stored_load_info)
        self._saved_user_pin_saved_at = self._parse_saved_at(stored_load_info.get(STORAGE_KEY_USER_PIN_SAVED_AT))
        self._saved_user_pin_plug_state = self._parse_plug_reading(
            stored_load_info.get(STORAGE_KEY_USER_PIN_PLUG_STATE)
        )

    @staticmethod
    def _car_plug_reading(car: QSCar | None, time: datetime) -> str | None:
        """QS-416: last valid reading of the car plug sensor at `time` ("on" / "off"), else None."""
        if car is None or car.car_plugged is None:
            return None
        return QSChargerGeneric._parse_plug_reading(
            car.get_sensor_latest_possible_valid_value(entity_id=car.car_plugged, time=time)
        )

    @staticmethod
    def _parse_plug_reading(value: object) -> str | None:
        """A persisted plug reading: "on" / "off"; anything else (missing, malformed) → None (unknown)."""
        if value == STATE_ON:
            return STATE_ON
        if value == STATE_OFF:
            return STATE_OFF
        return None

    @staticmethod
    def _parse_saved_at(value: object) -> datetime | None:
        """A persisted ISO save time, tz-aware; anything else (missing, malformed, naive) → None."""
        if not isinstance(value, str):
            return None
        try:
            saved_at = datetime.fromisoformat(value)
        except ValueError:
            return None
        if saved_at.tzinfo is None:
            return None
        return saved_at

    @staticmethod
    def _read_saved_attached_car_best_score(
        stored_load_info: dict,
    ) -> tuple[str, float, datetime, str | None] | None:
        """Validate the persisted QS-416 floor; anything malformed (or an older store) → None.

        The plug reading at the save is optional: malformed or missing → None (unknown).
        """
        name = stored_load_info.get(STORAGE_KEY_ATTACHED_CAR_BEST_SCORE_CAR_NAME)
        best = stored_load_info.get(STORAGE_KEY_ATTACHED_CAR_BEST_SCORE)
        saved_at = QSChargerGeneric._parse_saved_at(stored_load_info.get(STORAGE_KEY_ATTACHED_CAR_BEST_SCORE_SAVED_AT))

        if not isinstance(name, str) or saved_at is None:
            return None
        if isinstance(best, bool) or not isinstance(best, int | float):
            return None
        # the bounds alone reject NaN (every comparison with it is False) and +/-inf,
        # and compare a huge int exactly — no `math.isfinite`, which raises
        # OverflowError on e.g. 10**400
        if not 0 < best < CAR_SCORE_MAX:
            return None
        plug_at_save = QSChargerGeneric._parse_plug_reading(
            stored_load_info.get(STORAGE_KEY_ATTACHED_CAR_BEST_SCORE_PLUG_STATE)
        )
        return name, float(best), saved_at, plug_at_save

    def support_user_override(self) -> bool:
        return True

    async def update_charger_for_user_change(self):
        time = datetime.now(pytz.UTC)
        if await self.do_run_check_load_activity_and_constraints(time):
            self.home.force_next_solve()

    async def user_clean_and_reset(self):
        # manual reset the user selected car for charger
        # QS-431: the charger-card buttons act on the attached car (and freeze it): the
        # charger-card reset resets the car's user side too, like the car-card reset
        # (its car-side steps, without the recursion back into this charger). When the
        # car-card reset drives this one, the car already left (`car.charger` is None)
        # and has run those steps itself: they — and the notifying allocation — run once.
        car = self.car if self.car is not None and self.car.charger is self else None
        if car is not None:
            self._clear_leaked_person_target_if_needed()  # constraints still live
        await super().user_clean_and_reset()  # detaches the car
        if car is not None:
            car.clear_all_user_originated()
            car.clear_system_person_hold()
            car.current_forecasted_person = None
            car.reset_charge_targets()  # lazy default (QS-352), no native-limit write
        await self.update_charger_for_user_change()
        if car is not None and self.home:
            await self.home.compute_and_set_best_persons_cars_allocations(force_update=True, do_notify=True)

    async def user_clean_constraints(self):
        await super().user_clean_constraints()
        await self.update_charger_for_user_change()

    @property
    def charger_group(self) -> QSChargerGroup:

        charger_group = self.father_device.charger_group

        if charger_group is None:
            charger_group = self.father_device.charger_group = QSChargerGroup(self.father_device)

        return charger_group

    def _can_use_group_power_sensor(self) -> bool:
        """Check if group power sensor can be used as fallback for this charger."""
        return (
            self.accurate_power_sensor is None
            and self.father_device is not None
            and self.father_device is not self.home
            and self.father_device.accurate_power_sensor is not None
            and self.charger_group.dync_group_chargers_only
        )

    def was_charge_enabled_in_window(self, start_time: datetime, end_time: datetime) -> bool:
        """Whether this charger was charge-enabled at any moment of `[start_time, end_time]`.

        Read from the charger-status history, whatever the plug state at `end_time`: a charger
        that charged during part of the window put its energy on the group sensor (QS-564).
        An unknown status counts as not charging. Without a status history to read, the
        instantaneous reading at `end_time` decides.
        """
        status_vals = self.get_car_charge_enabled_status_vals()
        if not status_vals or self.charger_status_sensor is None:
            return self.is_charge_enabled(time=end_time) is True

        # A state lasts until the next entry, and nothing is known before the first one.
        history = self._entity_probed_state.get(self.charger_status_sensor, [])
        if not history or end_time <= history[0][0]:
            return False
        from_time = max(start_time, history[0][0])
        enabled_vals = frozenset(status_vals)
        runs, tail_idx = self._get_charge_enabled_runs(history, enabled_vals)

        # the recent tail, read on every call: it extends or closes the last settled run, or opens new ones
        last_run_end = runs[-1][1] if runs else None
        is_open = bool(runs) and last_run_end is None
        tail_runs: list[list] = []
        for i in range(tail_idx, len(history)):
            entry_time, state = history[i][0], history[i][1]
            if state in enabled_vals:
                if not is_open:
                    tail_runs.append([entry_time, None])
                    is_open = True
            elif is_open:
                if tail_runs:
                    tail_runs[-1][1] = entry_time
                else:
                    last_run_end = entry_time
                is_open = False

        # runs are ordered and disjoint: only the last one starting before `end_time` can reach the window
        for run in reversed(tail_runs):
            if run[0] < end_time:
                return run[1] is None or run[1] > from_time
        idx = bisect.bisect_left(runs, end_time, key=lambda run: run[0]) - 1
        if idx < 0:
            return False
        run_end = last_run_end if idx == len(runs) - 1 else runs[idx][1]
        return run_end is None or run_end > from_time

    def _get_charge_enabled_runs(self, history: list, enabled_vals: frozenset[str]) -> tuple[list[list], int]:
        """The runs of the settled status entries, and the index of the first entry not settled.

        Only the entries settled since the last call are read; the history is read again when
        it was rewritten before its settled part.
        """
        cache = self._charge_enabled_runs
        from_idx = 0
        if cache is not None and cache.history is history and cache.enabled_vals == enabled_vals:
            if cache.last_settled is not None:
                # the 3-day limit drops entries from the front: find the last settled entry by its time
                last_idx = bisect.bisect_left(history, cache.last_settled[0], key=lambda entry: entry[0])
                if last_idx < len(history) and history[last_idx] is cache.last_settled:
                    from_idx = last_idx + 1
                else:
                    cache = None
        else:
            cache = None
        if cache is None:
            cache = _ChargeEnabledRuns(history=history, enabled_vals=enabled_vals, last_settled=None, runs=[])

        settle_before = history[-1][0] - timedelta(seconds=CHARGER_STATUS_RUNS_SETTLE_S)
        tail_idx = max(from_idx, bisect.bisect_right(history, settle_before, key=lambda entry: entry[0]))
        runs = cache.runs
        for i in range(from_idx, tail_idx):
            entry_time, state = history[i][0], history[i][1]
            if state in enabled_vals:
                if not runs or runs[-1][1] is not None:
                    runs.append([entry_time, None])
            elif runs and runs[-1][1] is None:
                runs[-1][1] = entry_time
        if tail_idx > from_idx:
            cache.last_settled = history[tail_idx - 1]
        while runs and runs[0][1] is not None and runs[0][1] <= history[0][0]:
            runs.pop(0)
        self._charge_enabled_runs = cache
        return runs, tail_idx

    def _add_state_history(self, entity_id, value, state_time, state, state_attr):
        """Record a state; a status entry written into the settled part of the history drops the kept runs."""
        cache = self._charge_enabled_runs
        if (
            entity_id == self.charger_status_sensor
            and cache is not None
            and cache.last_settled is not None
            and (state_time is None or state_time <= cache.last_settled[0])
        ):
            self._charge_enabled_runs = None
        super()._add_state_history(entity_id, value, state_time, state, state_attr)

    def _other_group_charger_charged_in_window(self, start_time: datetime, end_time: datetime) -> bool:
        """Whether another charger of the group may have put power on the group sensor."""
        return any(
            c.was_charge_enabled_in_window(start_time, end_time) for c in self.charger_group._chargers if c is not self
        )

    def is_charger_group_power_zero(self, time: datetime, for_duration: float) -> bool | None:
        val = self.father_device.get_average_power(for_duration, time, use_fallback_command=False)
        if val is None:
            return None

        return (
            self.charger_group.dampening_power_value_for_car_consumption(val) == 0.0
        )  # 70 W of consumption for the charger for ex

    @property
    def qs_bump_solar_charge_priority(self) -> bool:
        if self.car is not None:
            return self.car.qs_bump_solar_charge_priority
        return False

    @qs_bump_solar_charge_priority.setter
    def qs_bump_solar_charge_priority(self, value: bool):
        self.set_qs_bump_solar_charge_priority(value)

    def set_qs_bump_solar_charge_priority(self, value: bool, for_init: bool = False) -> None:
        """Proxy to the attached car's bump; `for_init` = entity restore replay (QS-416)."""
        if self.car is not None:
            self.car.set_qs_bump_solar_charge_priority(value, for_init=for_init)
            if value:
                ct = self.get_current_active_constraint()
                if ct is not None:
                    if ct.is_before_battery is False:
                        ct.is_before_battery = True

    @property
    def current_num_phases(self) -> int:
        if self.can_do_3_to_1_phase_switch() and self.physical_3p:
            state = self.hass.states.get(self.charger_three_to_one_phase_switch)

            if state is None or state.state in [STATE_UNKNOWN, STATE_UNAVAILABLE]:
                res = 3
            else:
                if state.state == "on":
                    res = 1
                else:
                    res = 3
            return res
        else:
            res = self.physical_num_phases

        return res

    def _has_real_phase_reading(self) -> bool:
        """QS-381: whether current_num_phases reflects a real reading, not a fallback.

        For a switch-based 3->1 charger, current_num_phases returns a hard-coded 3 when the
        phase switch entity is missing, `unknown` or `unavailable`. *Following* that phantom
        count would lock in a phase number the charger never reported. Three gates consult this:
        the follow branch of `_ensure_correct_state` (fix #03), the phase offer in
        `get_stable_dynamic_charge_status` (fix #04), and `get_consign_amps_values` (fix #05).
        The launch/adoption path is never gated on it: a phantom is still *adopted* once the
        launch retries run out, which is bounded and safe (it over-counts per-phase current).
        Chargers whose phase count comes from elsewhere always have a real reading."""
        if self.can_do_3_to_1_phase_switch() and self.physical_3p:
            state = self.hass.states.get(self.charger_three_to_one_phase_switch)
            return state is not None and state.state in (STATE_ON, STATE_OFF)
        return True

    def _is_phase_adoption_live(self, time: datetime) -> bool:
        """QS-381 fix #05: one source of truth for "a phase adoption is live", i.e. adopted and
        still inside the 30 min follow window. Used by the expiry clear, the follow gate, and the
        idle-path stamp."""
        return (
            self._phases_adopted_at is not None
            and (time - self._phases_adopted_at).total_seconds() < TIME_OK_BETWEEN_CHANGING_CHARGER_PHASES
        )

    async def _follow_observed_num_phases(self, current_active_phases: int, time: datetime) -> None:
        """QS-381: make the expected phase count follow the observed one (set + success).

        `set` goes first: a different value resets the command, dropping any
        reboot-on-success callback, so a phase switch that never physically happened never
        triggers a reboot (latent today: do_reboot_on_phase_switch is False in production).

        fix #05: both callers (the D1 adoption and a late follow) are observation-side phase
        changes, so stamp `_phases_observed_change_at`: a budget snapshot taken before this
        instant is stale while an adoption is live (TIME-based is_phase_snapshot_stale)."""
        self._phases_observed_change_at = time
        self._expected_num_active_phases.set(current_active_phases, time)
        await self._expected_num_active_phases.success(time=time)

    def get_phase_amps_from_power(self, power: float, is_3p=False) -> list[float | int]:

        if power == 0:
            return [0, 0, 0]

        if self.car is None:
            return [0, 0, 0]

        steps = self.car.get_charge_power_per_phase_A(is_3p)[0]
        resp = self._get_amps_from_power_steps(steps, power, safe_border=True)

        if is_3p:
            return [resp, resp, resp]
        else:
            ret = [0, 0, 0]
            ret[self.mono_phase_index] = resp
            return ret

    def get_device_amps_consumption(self, tolerance_seconds: float | None, time: datetime) -> list[float | int] | None:

        if self.is_charge_enabled(time=time):
            current_amp = self.get_charging_current()
            if current_amp is not None:
                if self.current_3p:
                    return [current_amp, current_amp, current_amp]
                else:
                    ret = [0.0, 0.0, 0.0]
                    ret[self.mono_phase_index] = current_amp
                    return ret

        return super().get_device_amps_consumption(tolerance_seconds, time)

    def _get_amps_from_power_steps(self, steps, power, safe_border=False) -> int | float | None:

        power = self.charger_group.dampening_power_value_for_car_consumption(power)

        if power is None or power == 0.0:
            return 0.0

        amp = self.min_charge + bisect.bisect_left(steps[self.min_charge : self.max_charge + 1], power)
        if amp <= self.min_charge:
            if safe_border is False and abs(steps[self.min_charge] - power) > CHARGER_MAX_POWER_AMPS_PRECISION_W:
                amp = None
            else:
                amp = self.min_charge
        elif amp > self.max_charge:
            if safe_border is False and abs(steps[self.max_charge] - power) > CHARGER_MAX_POWER_AMPS_PRECISION_W:
                amp = None
            else:
                amp = self.max_charge
        elif steps[amp] != power:
            if amp > self.min_charge and abs(steps[amp - 1] - power) < CHARGER_MAX_POWER_AMPS_PRECISION_W:
                amp = amp - 1
            elif amp < self.max_charge and abs(steps[amp + 1] - power) < CHARGER_MAX_POWER_AMPS_PRECISION_W:
                amp = amp + 1

        return amp

    def get_virtual_current_constraint_translation_key(self) -> str | None:
        return SENSOR_CONSTRAINT_SENSOR_CHARGE

    def get_update_value_callback_for_constraint_class(
        self, constraint: LoadConstraint
    ) -> Callable[[LoadConstraint, datetime], Awaitable[tuple[float | None, bool]]] | None:

        class_name = constraint.__class__.__name__

        if class_name == MultiStepsPowerLoadConstraintChargePercent.__name__:
            return self.constraint_update_value_callback_percent_soc

        if class_name == MultiStepsPowerLoadConstraint.__name__:
            return self.constraint_update_value_callback_energy_soc

        return None

    def dampening_power_value_for_car_consumption(self, value: float) -> float | None:
        if value is None:
            return None

        if abs(value) < self.charger_consumption_W:
            return 0.0
        else:
            return value

    def is_plugged_state_getter(
        self, entity_id: str, time: datetime | None
    ) -> tuple[datetime | None, float | str | None, dict | None] | None:

        is_plugged, state_time = self.is_charger_plugged_now(time)

        if is_plugged is None:
            state = None
        else:
            if is_plugged:
                state = QSChargerStates.PLUGGED
            else:
                state = QSChargerStates.UN_PLUGGED

        return (state_time, state, {})

    @property
    def _expected_charge_state(self):
        if self._inner_expected_charge_state is None:
            self._inner_expected_charge_state = QSStateCmd(
                initial_num_in_out_immediate=self.initial_num_in_out_immediate,
                command_retries_s=self.charge_start_stop_retry_s,
            )
        return self._inner_expected_charge_state

    @property
    def _expected_amperage(self):
        if self._inner_amperage is None:
            self._inner_amperage = QSStateCmd()
        return self._inner_amperage

    @property
    def _expected_num_active_phases(self):
        if self._inner_num_active_phases is None:
            self._inner_num_active_phases = QSStateCmd()
        return self._inner_num_active_phases

    def set_expected_num_active_phases(self, num_phases: int, time: datetime) -> None:
        """Budget/constraint entry point for the expected phase count (QS-381).

        A genuine new phase request (the value actually changes) ends any phase adoption,
        so that a real switch is launched again. Asking for the already-adopted value is
        not a new request and keeps the adoption marker (a late switch flip then follows
        the observed count instead of re-driving the switch).

        This is the BUDGET side; it does NOT stamp `_phases_observed_change_at` (that tracks
        observation-side changes only — the D1 adoption, the follow (see
        `_follow_observed_num_phases`), and the idle-path set while an adoption is live). A stale
        split replay is dropped before it reaches here by `is_phase_snapshot_stale` (TIME-based
        since fix #05)."""
        if self._expected_num_active_phases.set(num_phases, time):
            self._phases_adopted_at = None

    @property
    def expected_num_active_phases(self) -> int | None:
        """Public read accessor for the expected phase count (QS-381), used in group-side logs."""
        return self._expected_num_active_phases.value

    def is_phase_snapshot_stale(self, cs: QSChargerStatus) -> bool:
        """QS-381 fix #05: whether a budget snapshot predates the latest observation-side phase
        change while a phase adoption is live (TIME-based, not value-based).

        A split budget keeps `QSChargerStatus` snapshots in `remaining_budget_to_apply` across
        cycles. While a phase adoption is live (`_phases_adopted_at` set), replaying a snapshot
        taken BEFORE the adoption / follow moved the expected count (`_phases_observed_change_at`)
        would look like a fresh phase request and revert the adoption / re-drive the switch. So a
        snapshot is stale only when its `snapshot_time` is earlier than that observation change.

        This replaces the fix #03/#04 value clauses (current/budgeted != expected). Those also
        dropped a FRESH post-adoption split budget (current 3 / budget 1 is identical to the stale
        one), which starved an unrelated charger's amps increase; the TIME test keeps only the
        genuinely stale replays. The group calls this instead of reading `_phases_adopted_at`
        directly."""
        return (
            self._phases_adopted_at is not None
            and self._phases_observed_change_at is not None
            and cs.snapshot_time is not None
            and cs.snapshot_time < self._phases_observed_change_at
        )

    def get_stable_dynamic_charge_status(self, time: datetime) -> QSChargerStatus | None:

        if self.qs_enable_device is False:
            _LOGGER.info("get_stable_dynamic_charge_status: %s not enabled in qs", self.name)
            return None

        if self.car is None or self.is_not_plugged(time=time, for_duration=CHARGER_CHECK_STATE_WINDOW_S):
            _LOGGER.info("get_stable_dynamic_charge_status: %s no car or no plugged %s", self.name, self.car)
            return None

        if self.is_charger_unavailable(time=time):
            _LOGGER.info("get_stable_dynamic_charge_status: %s unavailable", self.name)
            return None

        handled = self._probe_and_enforce_stopped_charge_command_state(
            time, command=self.current_command, probe_only=True
        )

        if handled:
            # the charger is in a "static" state and is not consumming any current
            _LOGGER.info(
                f"get_stable_dynamic_charge_status: {self.name} None as _probe_and_enforce_stopped_charge_command_state"
            )
            return None

        cs = QSChargerStatus(self)
        # QS-381 fix #05: stamp the snapshot so TIME-based staleness (is_phase_snapshot_stale)
        # can tell a fresh post-adoption budget from one taken before the latest observation
        # change. The idle path stamps `_phases_observed_change_at` itself while an adoption is
        # live and builds no snapshot, so it needs no `snapshot_time`.
        cs.snapshot_time = time

        cs.accurate_current_power = self.get_median_sensor(
            self.accurate_power_sensor, CHARGER_ADAPTATION_WINDOW_S, time
        )

        cs.secondary_current_power = self.get_median_sensor(
            self.secondary_power_sensor, CHARGER_ADAPTATION_WINDOW_S, time
        )

        cs.current_real_max_charging_amp = self._expected_amperage.value

        cs.current_active_phase_number = self._expected_num_active_phases.value

        cs.command = self.current_command
        if cs.command.is_like(CMD_ON):
            cs.command = copy_command(
                CMD_AUTO_FROM_CONSIGN,
                power_consign=self.car.get_charge_power_per_phase_A(self.physical_3p)[0][self.min_charge],
            )

        cs.bump_solar = self.qs_bump_solar_charge_priority
        if cs.bump_solar:
            if cs.command.is_like(CMD_AUTO_GREEN_CAP):
                cs.command = copy_command_and_change_type(cs.command, CMD_AUTO_GREEN_ONLY.command)

        # if the car charge is in state "not charging" mark the real charge as 0
        if self._expected_charge_state.value is False:
            cs.current_real_max_charging_amp = 0
        elif cs.current_real_max_charging_amp < self.min_charge:
            cs.current_real_max_charging_amp = 0

        current_state = True
        if cs.current_real_max_charging_amp == 0:
            current_state = False

        cs.can_be_started_and_stopped = False

        if current_state is False:
            time_to_check = TIME_OK_BETWEEN_CHANGING_CHARGER_STATE_FROM_OFF_TO_ON_S
        else:
            time_to_check = TIME_OK_BETWEEN_CHANGING_CHARGER_STATE_FROM_ON_TO_OFF_S

        can_change_state = self._expected_charge_state.is_ok_to_set(time, time_to_check)

        # the solver asks this green consign to consume the battery: it is a command-forced charge
        forced_green_consign = (
            cs.command.is_like(CMD_AUTO_GREEN_CONSIGN)
            and cs.command.power_consign > 0
            and self.home.battery is not None
            and self.home.battery_can_discharge()
            # it is really adapting what was computed to get in the battery vs the situation now
            and self.home.battery.get_current_battery_asked_change_for_outside_production_system() < 0
        )

        # we need to force a charge here from a given minimum
        if cs.command.is_like(CMD_AUTO_FROM_CONSIGN):
            possible_num_phases, min_amps = cs.get_consign_amps_values(consign_is_minimum=True)
            if possible_num_phases is None:
                possible_num_phases = [cs.current_active_phase_number]

            # 0 is not an option to not allow to stop the charge while we got this consign, in "minimum" consign or "price" consign
            possible_amps = [i for i in range(min_amps, self.max_charge + 1)]

            _LOGGER.info(
                f"get_stable_dynamic_charge_status: {self.name} CMD_AUTO_FROM_CONSIGN power: {cs.command.power_consign} {possible_amps}"
            )

        else:
            max_charge = self.max_charge
            min_charge = self.min_charge
            possible_num_phases = None
            possible_amps = None

            cs.can_be_started_and_stopped = (
                True  # true for CMD_AUTO_GREEN_CONSIGN and CMD_AUTO_GREEN_ONLY and CMD_AUTO_GREEN_CAP
            )
            if cs.command.is_like(CMD_AUTO_PRICE):
                cs.can_be_started_and_stopped = (
                    False  # for CMD_AUTO_GREEN_CONSIGN see below a bit more complex in some cases
                )

            if cs.command.is_like(CMD_AUTO_GREEN_CAP):
                if cs.command.power_consign == 0:
                    # default: forbid charge to preserve battery charge plan
                    possible_num_phases = [cs.current_active_phase_number]
                    if current_state is True and can_change_state is False:
                        # we charge and we should stop but we can't ... stay at minimum
                        possible_amps = [self.min_charge]
                    else:
                        # check if there's enough surplus beyond the battery's charge demand
                        # to allow charging without hurting the battery .. in fact it is very properly handled directly in the
                        # budgeting algorithm budgeting_algorithm_minimize_diffs is is_before_battery is False : it will save the battery
                        # stay at minimal charging:
                        possible_amps = [0, self.min_charge]
                else:
                    possible_num_phases, max_charge = cs.get_consign_amps_values(
                        consign_is_minimum=False, add_tolerance=0.2
                    )
            # below is not needed as the auto green consign is made to consume battery, but still being really auto green, so no minimum amps here
            # the battery discharge will added to the power budget in that case
            # elif cs.command.is_like(CMD_AUTO_GREEN_CONSIGN):
            #
            #     possible_num_phases, min_charge = cs.get_consign_amps_values(consign_is_minimum=True)
            #     if possible_num_phases is None:
            #         possible_num_phases = [cs.current_active_phase_number]

            if possible_num_phases is None:
                possible_num_phases = [cs.current_active_phase_number]
                # check if we have the right to change phase number
                # QS-381 fix #04: never offer a phase change to a switch with no real reading. A
                # dead/unavailable switch would otherwise be asked for 1 phase again once the
                # 30 min spacing expires, repeating the adoption cycle (4 launches, ~196 s group
                # block) and a re-adoption every 30 min without end. `_has_real_phase_reading()`
                # is True for chargers without a phase switch, so they are unaffected.
                if self.can_do_3_to_1_phase_switch() and self._has_real_phase_reading():
                    if self._expected_num_active_phases.is_ok_to_set(time, TIME_OK_BETWEEN_CHANGING_CHARGER_PHASES):
                        # we can change the number of phases
                        possible_num_phases = [1, 3]

            if possible_amps is None:
                run_list = [i for i in range(min_charge, max_charge + 1)]
                # check if it is on or off : can we change from off to on or on to off because of allowed changes
                # check if we need to wait a bit before changing the state of the charger

                # that may force a change if can_stop False and Current_state is False
                possible_amps = run_list
                if cs.can_be_started_and_stopped:
                    if can_change_state:
                        if not forced_green_consign:
                            possible_amps = [0]
                            possible_amps.extend(run_list)

                    elif current_state is False:
                        # we are off and we can't change the state, so we can only stay off
                        possible_amps = [0]

            if cs.command.is_like_one_of_cmds(
                [CMD_AUTO_GREEN_CAP, CMD_AUTO_GREEN_CONSIGN]
            ) or self.current_command.is_like_one_of_cmds([CMD_AUTO_GREEN_CAP, CMD_AUTO_GREEN_CONSIGN]):
                _LOGGER.info(
                    f"get_stable_dynamic_charge_status: {self.name} CAP/GREEN_CONSIGN {cs.command} ({self.current_command}) {possible_amps} (can_change_state: {can_change_state} current_state: {current_state})"
                )

        if not possible_amps:
            _LOGGER.warning("get_stable_dynamic_charge_status: %s empty possible_amps, defaulting to [0]", self.name)
            possible_amps = [0]
        if not possible_num_phases:
            _LOGGER.warning(
                "get_stable_dynamic_charge_status: %s empty possible_num_phases, defaulting to [%s]",
                self.name,
                cs.current_active_phase_number,
            )
            possible_num_phases = [cs.current_active_phase_number]

        cs.possible_amps = possible_amps
        cs.possible_num_phases = possible_num_phases

        ct = self.get_current_active_constraint(time)

        cs.is_before_battery = self.compute_is_before_battery(ct, time)

        score = self.get_normalized_score(ct, time)

        _LOGGER.debug(
            "get_stable_dynamic_charge_status: %s for %s score:%s possible_amps:%s possible_num_phases:%s current_amps:%s command:%s",
            self.name,
            self.car.name,
            score,
            cs.possible_amps,
            cs.possible_num_phases,
            cs.get_current_charging_amps(),
            cs.command,
        )

        native_score_span_duration, native_score_span_battery, native_score_span = (
            self._get_normalized_score_native_spans()
        )
        cs.charge_score = score

        # a green charger that only can't stop yet because of its ON->OFF hysteresis is not forced to charge
        # (computed here: can_be_started_and_stopped is only final once the command has been handled)
        locked_on_by_hysteresis = (
            cs.can_be_started_and_stopped and current_state and not can_change_state and not forced_green_consign
        )

        if (
            cs.possible_amps is not None
            and len(cs.possible_amps) > 0
            and cs.possible_amps[0] > 0
            and not locked_on_by_hysteresis
        ):
            # only for command-forced charges: to be sure that we are above the ones that are not forced to charge
            cs.charge_score += native_score_span

        return cs

    def compute_is_before_battery(self, ct: LoadConstraint, time: datetime | None = None) -> bool:

        if ct is None:
            return False

        is_before_battery = ct.is_before_battery

        current_ct = self.get_current_active_constraint(time)

        if current_ct is not None and current_ct is ct:
            command = self.current_command
            if command is not None:
                if is_before_battery is True:
                    if command.is_like(CMD_AUTO_GREEN_CAP):
                        # if we are in a CAP, we don't want to have a score that is too high
                        # so we will not take into account the time to complete
                        is_before_battery = False
                elif command.is_like_one_of_cmds([CMD_AUTO_GREEN_CONSIGN, CMD_AUTO_PRICE, CMD_AUTO_FROM_CONSIGN]):
                    is_before_battery = True

                _LOGGER.debug(
                    f"compute_is_before_battery: is_before_battery {is_before_battery} command overcharge {command} for {self.name} car {self.car.name}"
                )

            if self.qs_bump_solar_charge_priority:
                if is_before_battery is False:
                    # respect the constraint in case it was GREEN_CAP overridden as we may have a bump solar constraint
                    # but with a target that is higher than the user car target charge
                    is_before_battery = ct.is_before_battery

        return is_before_battery

    def _get_normalized_score_native_spans(self):
        native_score_span_duration = 1000
        native_score_span_battery = 1000
        native_score_span = native_score_span_duration * native_score_span_battery

        return native_score_span_duration, native_score_span_battery, native_score_span

    def get_normalized_score(self, ct: LoadConstraint | None, time: datetime, score_span: int = 0) -> float:
        if self.car is None:
            return 0.0

        native_score_span_duration, native_score_span_battery, native_score_span = (
            self._get_normalized_score_native_spans()
        )

        if score_span <= 0:
            score_span = native_score_span

        native_score_duration = 0
        max_duration_h = 23  # 10*max_duration_h + 10 must be < native_score_span_duration
        if ct is not None:
            if ct.as_fast_as_possible:
                native_score_duration += 8 * max_duration_h + 8
            else:
                is_before_battery = self.compute_is_before_battery(ct, time)

                if is_before_battery:
                    native_score_duration += max_duration_h + 1

                if ct.end_of_constraint < DATETIME_MAX_UTC:
                    # there is a true end constraint
                    time_to_complete_h = (ct.end_of_constraint - time).total_seconds() / 3600.0

                    if time_to_complete_h < max_duration_h:
                        native_score_duration += int(max_duration_h - time_to_complete_h)

                        if ct.is_mandatory:
                            native_score_duration += 4 * max_duration_h + 4

        if self.qs_bump_solar_charge_priority:
            native_score_duration += (
                2 * max_duration_h + 2
            )  # to be above non mandatory but below in case of mandatory constraints

        native_score_duration = float(min(native_score_span_duration - 1, int(native_score_duration)))

        # give more to the ones with the lower car SOC percentage to reach their default target charge
        car_percent = self.car.get_car_charge_percent(time)
        if car_percent is None:
            _LOGGER.warning(
                f"get_stable_dynamic_charge_status: charging score: {self.name} for {self.car.name} car_percent is None"
            )
            car_percent = 0.0

        car_battery_capacity = self.car.car_battery_capacity
        if car_battery_capacity is None or car_battery_capacity == 0:
            car_battery_capacity = 100000  # (100kWh)

        # convert in kwh
        car_battery_capacity = car_battery_capacity / 1000.0
        max_battery = 400
        native_score_battery = float(int(max_battery - ((car_battery_capacity * car_percent) / 100.0)))

        if score_span != native_score_span:
            score_span_duration = int(
                (float(score_span) * float(native_score_span_duration)) / float(native_score_span)
            )
            score_duration = int(
                (float(score_span_duration) * float(native_score_duration)) / float(native_score_span_duration)
            )

            score_span_battery = int((float(score_span) * float(native_score_span_battery)) / float(native_score_span))
            score_battery = int(
                (float(score_span_battery) * float(native_score_battery)) / float(native_score_span_battery)
            )
        else:
            score_span_duration = native_score_span_duration
            score_duration = native_score_duration

            score_span_battery = native_score_span_battery
            score_battery = native_score_battery

        score_duration = int(max(0, min(score_duration, score_span_duration - 1)))
        score_battery = int(max(0, min(score_battery, score_span_battery - 1)))

        score = score_duration * score_span_battery + score_battery
        return score

    def reset_boot_data(self):
        self._boot_time = None
        self._boot_car = None
        # QS-416: a restored floor lives exactly as long as the other boot data
        self._boot_attached_car_best_score = None
        # QS-416: so does the guard of a persisted user car pin
        self._boot_user_pin = None
        self._boot_time_adjusted = None
        self._boot_constraints = []
        self._boot_last_completed_constraint = None

    def reset(self, keep_commands=False):
        # DEBUG: this runs every cycle in some states. `Constraint Reset device` is
        # the INFO marker for a reset that actually destroyed something.
        _LOGGER.debug("Charger reset %s", self.name)
        # QS-352: clear a person-derived leaked next-charge target BEFORE
        # `super().reset()` wipes `_constraints` (the person marker `detach_car`
        # relies on). Covers the reset-button and disable-toggle exits, which reach
        # `reset()` without going through the unplug / "no car" pre-reset clears and
        # whose constraints are gone by the time `detach_car()` below runs. Both this
        # site and the `detach_car()` clear are needed: reset() wipes constraints
        # first, detach-only callers keep them intact.
        self._clear_leaked_person_target_if_needed()
        super().reset(keep_commands=keep_commands)
        self.detach_car()
        self._reset_state_machine()
        self._asked_for_reboot_at_time = None
        self.qs_bump_solar_priority = False
        self.reset_boot_data()
        self.possible_charge_error_start_time = None
        # QS-379 S5: the latch is gone, so the end-of-episode clock must not carry a
        # stale timestamp into the next plug session's first not-wanted observation.
        self._no_charge_wanted_since = None

    def _reset_state_machine(self):
        _LOGGER.debug("_reset_state_machine: %s", self.name)
        self._verified_correct_state_time = None
        self._inner_expected_charge_state = None
        self._inner_amperage = None
        self._inner_num_active_phases = None
        self._phases_adopted_at = None
        self._phases_observed_change_at = None
        self._last_amp_change_time = None
        self._charge_offered_since = None
        self._charge_state_unknown_since = None
        self._charge_state_last_read_at = None

    def _set_expected_charge_state(self, value: bool, time: datetime, keep_offer: bool = False) -> bool:
        """Set the expected charge state; a change ends the current offer of current (QS-538).

        `keep_offer` is for the stop probe's "car stopped asking current" cut: that cut is
        the consequence of the stop it saw, and the SOC callback of the same cycle must
        still see it. Returns the result of `QSStateCmd.set` (True on a change).
        """
        changed = self._expected_charge_state.set(value, time)
        if changed and not keep_offer:
            self._charge_offered_since = None
        return changed

    def _is_charge_offered_for(self, time: datetime, for_duration: float) -> bool:
        """Whether Quiet Solar has offered current without interruption for `for_duration` s."""
        return (
            self._charge_offered_since is not None
            and (time - self._charge_offered_since).total_seconds() >= for_duration
        )

    def is_in_state_reset(self) -> bool:
        return (
            self._inner_expected_charge_state is None
            or self._inner_amperage is None
            or self._inner_num_active_phases is None
            or self._expected_charge_state.value is None
            or self._expected_amperage.value is None
            or self._expected_num_active_phases.value is None
        )

    async def on_device_state_change(
        self,
        time: datetime,
        device_change_type: str,
        title: str | None = None,
        message: str | None = None,
        *,
        notification_tag: str | None = None,
        car: QSCar | None = None,
    ) -> None:

        # QS-346: `car` overrides recipient selection so a remembered (detached) car's
        # person can still be alerted when no car is currently attached. It defaults to
        # the attached car, keeping every existing caller byte-identical.
        recipient_car = car if car is not None else self.car
        if recipient_car:
            if recipient_car.current_forecasted_person:
                load_name = recipient_car.name
                mobile_app = recipient_car.current_forecasted_person.mobile_app
                mobile_app_url = recipient_car.current_forecasted_person.mobile_app_url
            else:
                load_name = recipient_car.name
                mobile_app = recipient_car.mobile_app
                mobile_app_url = recipient_car.mobile_app_url
        else:
            load_name = self.name
            mobile_app = self.mobile_app
            mobile_app_url = self.mobile_app_url

        await self.on_device_state_change_helper(
            time,
            device_change_type,
            load_name=load_name,
            mobile_app=mobile_app,
            mobile_app_url=mobile_app_url,
            title=title,
            message=message,
            # QS-319: the recipient may be the car's person, but the tag keys on the
            # CHARGER's `device_id` either way — it identifies the failing device,
            # not who hears about it. So a car swapped mid-episode does not re-alert.
            notification_tag=notification_tag,
        )

    def get_car_score(self, car: QSCar, time: datetime, cache: dict) -> float:

        # QS-416 score tiers, from the least to the most significant (option C):
        #   score_plug_time_bump  fine plug sync (+1 for a > 20 min incumbent)  < plug_time_span
        #   score_dist_bump       fine distance (0.5 m buckets up to 50 m)     < dist_span
        #   score_sync_ok         car and charger plugged within 20 min        < sync_ok_span
        #   score_plug_bump       car plug sensor (5 / 2 fallback / 1 <= 3 m)  < plug_span
        #   score_proximity_bump  car GPS within 10 m of the charger           < proximity_span
        # Each sub-score stays strictly below its span, so a tier never overflows into
        # the next one: proximity, then the plug sensor, then sync_ok, then the fine
        # distance, then the fine sync. The attached car never scores below its best
        # score since the attach (the floor, persisted across restarts).
        plug_span = CAR_SCORE_PLUG_SPAN
        plug_time_span = CAR_SCORE_PLUG_TIME_SPAN
        dist_span = CAR_SCORE_DIST_SPAN
        sync_ok_span = CAR_SCORE_SYNC_OK_SPAN
        proximity_span = CAR_SCORE_PROXIMITY_SPAN

        score = None

        # compare by name: a config reload recreates the car object
        is_attached_here = self.car is not None and self.car.name == car.name
        connected_time_delta = None
        if is_attached_here:
            connected_time_delta = time - self.car_attach_time

        pinned_car_name = self.get_user_originated(USER_ORIGINATED_CAR_NAME)
        if pinned_car_name is not None:
            if pinned_car_name != CHARGER_NO_CAR_CONNECTED:
                # QS-416: resolve the generic car like `_compute_best_car` does, so a
                # pinned generic car gives 0 to every real car on this charger.
                if pinned_car_name == self._default_generic_car.name:
                    attached_car = self._default_generic_car
                else:
                    attached_car = self.home.get_car_by_name(pinned_car_name)
                if attached_car is not None and car is not None:
                    if attached_car.name != car.name:
                        score = 0.0
                        _LOGGER.debug(
                            f"get_car_score: {car.name} for {self.name} score: {score} when {attached_car.name} user attached to charger"
                        )

                    else:
                        score = CAR_SCORE_MAX
                        _LOGGER.debug(
                            f"get_car_score: {car.name} for {self.name} score: {score}, Best Car from user selection"
                        )

        if score is None and car.car_is_invited is False:
            score = 0.0

            score_plug_bump = 0
            plug_instant_fallback = False
            car_cache = cache.setdefault(car, {})
            car_plug_res = car_cache.get("car_plug_res", "NOT_FOUND")
            if car_plug_res == "NOT_FOUND":
                car_plug_res = car.is_car_plugged(time=time, for_duration=CHARGER_CHECK_STATE_WINDOW_S)
                if car_plug_res is None or car_plug_res is False:
                    plug_instant_fallback = car_plug_res is False
                    car_plug_res = car.is_car_plugged(time=time)
                car_cache["car_plug_res"] = car_plug_res
                car_cache["car_plug_instant_fallback"] = plug_instant_fallback
            else:
                plug_instant_fallback = car_cache.get("car_plug_instant_fallback", False)

            if car_plug_res:
                score_plug_bump = 2 if plug_instant_fallback else 5
                if plug_instant_fallback:
                    _LOGGER.debug(
                        "get_car_score: %s for %s using plug instant-check fallback (reduced weight %s)",
                        car.name,
                        self.name,
                        score_plug_bump,
                    )

            score_plug_time_bump = 0
            score_sync_ok = 0
            # sync is gated on the plug SENSOR only: the <= 3 m replacement bonus below
            # never earns a sync nor the incumbent +1
            if car_plug_res:
                charger_plugged_duration = cache.get(self, {}).get("charger_plugged_duration")
                if charger_plugged_duration is None:
                    charger_plugged_duration = self.get_continuous_plug_duration(time)
                    if charger_plugged_duration is None:
                        charger_plugged_duration = -1.0
                    cache.setdefault(self, {})["charger_plugged_duration"] = charger_plugged_duration

                car_plugged_duration = car_cache.get("car_plugged_duration")
                if car_plugged_duration is None:
                    car_plugged_duration = car.get_continuous_plug_duration(time)
                    if car_plugged_duration is None:
                        car_plugged_duration = -1.0
                    car_cache["car_plugged_duration"] = car_plugged_duration

                if charger_plugged_duration >= 0 and car_plugged_duration >= 0:
                    # check they have been roughly connected at the same time
                    if abs(charger_plugged_duration - car_plugged_duration) < CHARGER_LONG_CONNECTION_S:
                        score_plug_time_bump = 1.0 + int(
                            (plug_time_span / 10.0)
                            * (
                                (CHARGER_LONG_CONNECTION_S - abs(charger_plugged_duration - car_plugged_duration))
                                / CAR_CHARGER_LONG_RELATIONSHIP_S
                            )
                        )

                # set BEFORE the incumbent +1: that +1 must not count as a sync
                score_sync_ok = 1 if score_plug_time_bump > 0 else 0

                if connected_time_delta is not None and connected_time_delta > timedelta(
                    seconds=CHARGER_LONG_CONNECTION_S
                ):
                    # small preference for the incumbent inside a same tier
                    score_plug_time_bump += 1.0

            score_dist_bump = 0
            score_proximity_bump = 0
            dist = -1
            if self.charger_latitude is not None and self.charger_longitude is not None:
                max_dist = 50.0  # 50 meters
                car_lat, car_long = car.get_car_coordinates(time)
                if car_lat is not None and car_long is not None:
                    dist = haversine(
                        (self.charger_latitude, self.charger_longitude), (car_lat, car_long), unit=Unit.METERS
                    )
                    if dist <= max_dist:
                        score_dist_bump = 1.0 + int((dist_span / 10.0) * (max_dist - dist) / max_dist)

                    if dist <= CAR_CHARGER_PROXIMITY_RADIUS_M:
                        score_proximity_bump = 1

                    if dist <= CAR_CHARGER_PLUG_PROXY_RADIUS_M and score_plug_bump == 0:
                        # we are very very close to the charger, we can assume it is
                        # plugged: a REPLACEMENT bonus, never added to a real "on"
                        score_plug_bump = 1

            home_instant_fallback = False
            car_home_res = car_cache.get("car_home_res", "NOT_FOUND")
            if car_home_res == "NOT_FOUND":
                # check if the car is home
                car_home_res = car.is_car_home(time=time, for_duration=CHARGER_CHECK_STATE_WINDOW_S)
                if car_home_res is None or car_home_res is False:
                    home_instant_fallback = car_home_res is False
                    car_home_res = car.is_car_home(time=time)
                car_cache["car_home_res"] = car_home_res
                car_cache["car_home_instant_fallback"] = home_instant_fallback
            else:
                home_instant_fallback = car_cache.get("car_home_instant_fallback", False)

            if car_home_res and score_dist_bump == 0:
                score_dist_bump = 0.5 if home_instant_fallback else 1.0
                if home_instant_fallback:
                    _LOGGER.debug(
                        "get_car_score: %s for %s using home instant-check fallback (reduced weight %s)",
                        car.name,
                        self.name,
                        score_dist_bump,
                    )

            if score_plug_bump > 0 and (score_dist_bump > 0 or score_plug_time_bump > 0):
                # only if plugged .... then if home or a very compatible plug time
                score = (
                    score_plug_time_bump
                    + score_dist_bump * plug_time_span
                    + score_sync_ok * plug_time_span * dist_span
                    + score_plug_bump * plug_time_span * dist_span * sync_ok_span
                    + score_proximity_bump * plug_time_span * dist_span * sync_ok_span * plug_span
                )
            elif score_plug_bump > 0 or score_dist_bump > 0 or score_plug_time_bump > 0:
                _LOGGER.debug(
                    "get_car_score: %s for %s score is 0 despite sub-scores: "
                    "plug_bump=%s dist_bump=%s plug_time_bump=%s",
                    car.name,
                    self.name,
                    score_plug_bump,
                    score_dist_bump,
                    score_plug_time_bump,
                )

            # QS-416 floor: the attached car never scores below its best score since
            # the attach — protects a night charge against a sleeping car API, without
            # the old absolute 1-hour lock (a strictly better challenger still wins).
            raw_score = score
            floored = False
            if is_attached_here:
                self._attached_car_best_score = max(self._attached_car_best_score or 0.0, raw_score)
                score = self._attached_car_best_score
                floored = raw_score < score

            # Deliberate INFO exception to the "debug for non-user-facing" rule: this
            # decomposition is what makes allocation incidents diagnosable without a
            # recorder-DB session. Change key = the quantised tuple ONLY, so GPS jitter
            # inside a 0.5 m bucket emits nothing; raw distance and the attach delta
            # ride along as payload.
            self.log_info_on_change(
                f"get_car_score:{car.name}",
                (
                    score_proximity_bump,
                    score_plug_bump,
                    score_sync_ok,
                    score_plug_time_bump,
                    score_dist_bump,
                    floored,
                ),
                time,
                "get_car_score: %s for %s score: %s dist_bump: %s dist: %.2fm plug_bump: %s plug_time_bump: %s "
                "connected: %s proximity: %s sync_ok: %s floored: %s raw_score: %s",
                car.name,
                self.name,
                score,
                score_dist_bump,
                dist,
                score_plug_bump,
                score_plug_time_bump,
                connected_time_delta,
                score_proximity_bump,
                score_sync_ok,
                floored,
                raw_score,
            )

        if score is None:
            score = -1.0
            _LOGGER.debug(
                f"get_car_score: {car.name} for {self.name} score: {score}, score was None ... no chance to be selected"
            )

        return score

    def _on_qs_enable_device_changed(self, enabled: bool) -> None:
        super()._on_qs_enable_device_changed(enabled)
        # QS-416: a disabled charger leaves the home (`home.remove_device`), out of
        # reach of the pin clean-ups that walk the home's chargers: drop its car pin
        # now, or at the re-enable it would pull the car back from its new charger.
        if enabled is False:
            self.clear_user_originated(USER_ORIGINATED_CAR_NAME)

    def _on_user_originated_changed(self, key: str, value: Any) -> None:
        super()._on_user_originated_changed(key, value)
        # QS-416: a car pin set by the user after the restart postdates any unplug the
        # boot guard could see: it is no longer the persisted pin, never lift it.
        if key == USER_ORIGINATED_CAR_NAME:
            self._boot_user_pin = None

    def _lift_boot_user_pin_if_car_unplugged(self, time: datetime) -> None:
        """QS-416: drop a persisted user car pin whose car was unplugged while HA was down.

        Same positive-proof rule as the persisted floor (`_car_unplugged_since`: an
        "on" -> "off" transition of the pinned car's plug sensor since the pin's save
        time). Checked at every decision of the boot window (the car API may report
        only after a while); no proof (a stale re-polled "off", on, holes, no sensor,
        no saved time) keeps the pin, as before.
        """
        if self._boot_user_pin is None:
            return
        pinned_car_name, saved_at, plug_at_save = self._boot_user_pin
        if self.get_user_originated(USER_ORIGINATED_CAR_NAME) != pinned_car_name:
            # not the persisted pin any more (changed without the hook, e.g. a restore)
            self._boot_user_pin = None
            return
        car = self.home.get_car_by_name(pinned_car_name)
        if car is None:
            return
        # A `saved_at` in the future (clock behind the save) is an empty window: no
        # proof, the pin is kept and the guard stays ARMED, re-checked at the next
        # decisions. Unlike the floor, consumed once at the attach, which must refuse.
        unplugged_at = self._car_unplugged_since(car, saved_at, time, plug_at_save)
        if unplugged_at is None:
            return

        self._boot_user_pin = None
        self.clear_user_originated(USER_ORIGINATED_CAR_NAME)
        if car.get_user_originated(USER_ORIGINATED_CHARGER_NAME) == self.name:
            car.clear_user_originated(USER_ORIGINATED_CHARGER_NAME)
        if self._boot_car is not None and self._boot_car.name == car.name:
            self._boot_car = None
        _LOGGER.info(
            "boot_user_pin: %s on %s: persisted user pin lifted, car unplugged at %s (pin saved at %s)",
            car.name,
            self.name,
            unplugged_at,
            saved_at,
        )

    def get_best_car(self, time: datetime) -> QSCar | None:
        """Pick this charger's car, announcing the outcome through ONE throttled key.

        The decision lives in `_compute_best_car`; this wrapper is the single exit
        point, so every branch shares one key, one line shape and one budget.
        """
        best_car, reason, score = self._compute_best_car(time)
        # The change key is `(reason, car_name)` ONLY: the score is a per-cycle float,
        # so keying on it would preserve every line. It rides along as lazy payload.
        self.log_info_on_change(
            "get_best_car",
            (reason, None if best_car is None else best_car.name),
            time,
            "get_best_car: %s selected %s with score %s for charger %s",
            reason,
            None if best_car is None else best_car.name,
            score,
            self.name,
        )
        return best_car

    def _compute_best_car(self, time: datetime) -> tuple[QSCar | None, str, float | None]:
        """Return `(car, reason, score)`; `reason` names the branch that decided."""
        # find the best car ...

        # QS-416: a persisted pin whose car was unplugged during the downtime is lifted
        # BEFORE the user-selection branch below would honour it
        self._lift_boot_user_pin_if_car_unplugged(time)

        # cleanly handle the case where it has been user forced to a car
        if self.get_user_originated(USER_ORIGINATED_CAR_NAME) is not None:
            if self.get_user_originated(USER_ORIGINATED_CAR_NAME) != CHARGER_NO_CAR_CONNECTED:
                if self.get_user_originated(USER_ORIGINATED_CAR_NAME) == self._default_generic_car.name:
                    car = self._default_generic_car
                else:
                    car = self.home.get_car_by_name(self.get_user_originated(USER_ORIGINATED_CAR_NAME))

                if car is not None and (
                    car.get_user_originated(USER_ORIGINATED_CHARGER_NAME) == FORCE_CAR_NO_CHARGER_CONNECTED
                ):
                    car = None

                if car is not None:
                    for charger in self.home._chargers:
                        if charger.qs_enable_device is False:
                            continue

                        if charger != self and charger.car is not None and charger.car.name == car.name:
                            if (
                                charger.get_user_originated(USER_ORIGINATED_CAR_NAME) is not None
                                and charger.get_user_originated(USER_ORIGINATED_CAR_NAME) == car.name
                            ):
                                # Unthrottled: it clears the flag, so it cannot repeat.
                                _LOGGER.error(
                                    "get_best_car: %s manually attached to multiple chargers: %s and %s, detaching from %s",
                                    car.name,
                                    self.name,
                                    charger.name,
                                    charger.name,
                                )
                                charger.clear_user_originated(USER_ORIGINATED_CAR_NAME)
                            else:
                                # D7: repeatable every cycle while the sibling holds the
                                # car, so it needs the same throttle as the rest.
                                self.log_info_on_change(
                                    "manual_attach_conflict",
                                    (car.name, charger.name),
                                    time,
                                    "get_best_car: %s manually attached to charger %s, detaching from %s",
                                    car.name,
                                    self.name,
                                    charger.name,
                                )
                            charger.detach_car()

                    return car, "user_selection", None
            else:
                return None, "user_no_car", None

        active_chargers = [self]
        for charger in self.home._chargers:
            if charger.qs_enable_device is False:
                continue

            if charger == self:
                continue

            if charger.is_plugged(time, for_duration=CHARGER_CHECK_STATE_WINDOW_S):
                active_chargers.append(charger)

        # Defensive only: the cascade below scans all tied pairs, so it is already
        # caller-independent. Bounded transient: `self` joins unconditionally while
        # others must pass `is_plugged(for_duration=...)`, so callers can briefly see
        # different charger sets. `str(...)` is free insurance; `ranked` below still
        # carries raw names anyway.
        active_chargers.sort(key=lambda c: str(c.name))

        # QS-416: a car pinned (USER_ORIGINATED_CAR_NAME) on another ENABLED charger
        # that is not active here (e.g. unavailable > CHARGER_CHECK_STATE_WINDOW_S)
        # AND that holds it stays with that charger: it would otherwise be won here
        # and detached from it with its pin left in place. A pin on a charger NOT
        # holding the car protects nothing (it would block the car everywhere). A
        # pinned charger that IS active scores its car at CAR_SCORE_MAX itself.
        # car name -> name of the inactive charger holding it pinned
        pinned_elsewhere = {
            pinned: charger.name
            for charger in self.home._chargers
            if charger.qs_enable_device is not False
            and charger not in active_chargers
            and (pinned := charger.get_user_originated(USER_ORIGINATED_CAR_NAME)) is not None
            and charger.car is not None
            and charger.car.name == pinned
        }

        cache = {}

        chargers_scores = {}

        assigned_chargers = {}
        assigned_chargers_score = {}

        for charger in active_chargers:
            chargers_scores[charger] = []

            for car in self.home._cars:
                if car.get_user_originated(USER_ORIGINATED_CHARGER_NAME) == FORCE_CAR_NO_CHARGER_CONNECTED:
                    # DEBUG: a static user setting reported from inside a charger x car
                    # double loop, i.e. N^2*M lines per cycle at INFO.
                    _LOGGER.debug("get_best_car: FORCE_CAR_NO_CHARGER_CONNECTED car: %s", car.name)
                    continue

                if car.name in pinned_elsewhere:
                    # once per (pinning charger, car) episode, throttled like the rest
                    self.log_info_on_change(
                        f"pinned_elsewhere:{car.name}",
                        pinned_elsewhere[car.name],
                        time,
                        "get_best_car: %s pinned on inactive charger %s, skipped for charger %s",
                        car.name,
                        pinned_elsewhere[car.name],
                        self.name,
                    )
                    continue

                score = charger.get_car_score(car, time, cache)
                # a score of 0 can't be added : it means no chance to be selected
                if score > 0:
                    chargers_scores[charger].append((score, car))

        # now we do know the scores and the cars :
        for charger in active_chargers:
            # sort the scores
            chargers_scores[charger].sort(reverse=True, key=lambda x: x[0])

        while True:
            # assign the biggest score of the bunch

            # Exact score ties are NORMAL (0.5 m distance buckets), so they get a
            # deterministic cascade: max score -> regret -> stickiness -> stable
            # (charger name, car name). Every remaining pair, not just each list's
            # head — a tied car buried behind another must still win elsewhere — and
            # collected once so the max and the tied set cannot drift apart.
            candidates = [
                (score, charger, car)
                for charger in active_chargers
                if charger not in assigned_chargers
                # score > 0 by construction (see the get_car_score loop above)
                for score, car in chargers_scores[charger]
            ]

            if not candidates:
                # no more changes to do
                break

            best_cur_score = max(score for score, _charger, _car in candidates)

            ranked = []
            for score, charger, car in candidates:
                # Exact float `==` is safe: every score component is dyadic and both
                # sides are the identical expression, so tied pairs are bit-identical.
                # A non-dyadic component would silently kill the tie-break.
                if score != best_cur_score:
                    continue

                # Regret: how much this car loses if not assigned here — its tied
                # score minus its best score on any OTHER unassigned charger (no
                # other positive-score option → alternative 0, regret = own score).
                # Chargers already in assigned_chargers MUST be skipped: their
                # score lists are stale by design (only cars are removed on
                # assignment, never chargers).
                best_alternative = 0.0
                for other in active_chargers:
                    if other is charger or other in assigned_chargers:
                        continue
                    for other_score, other_car in chargers_scores[other]:
                        # By NAME, like removal and stickiness below. Do not "tidy"
                        # this to identity: names are not enforced unique, and under
                        # duplicates the comparators diverge and orphan a charger.
                        if other_car.name == car.name and other_score > best_alternative:
                            best_alternative = other_score
                regret = best_cur_score - best_alternative

                # Stickiness: among equal-regret tied pairs, prefer the charger
                # this car is currently attached to (keeps symmetric steady
                # states stable — no swap flapping).
                # CAVEAT (D13): `charger.car` is LIVE state on other chargers, not a
                # snapshot — it mutates as those chargers apply their own rows during
                # the round. See the story's mid-round mutation note; the cascade is
                # caller-independent regardless, because it scans all tied pairs.
                sticky = 1 if (charger.car is not None and charger.car.name == car.name) else 0

                # Stable order: charger name then car name — arbitrary but
                # identical for every caller (device names are unique de facto:
                # HA config-entry titles).
                ranked.append(((-regret, -sticky, charger.name, car.name), charger, car))

            _, best_cur_charger, best_cur_car = min(ranked, key=lambda item: item[0])

            assigned_chargers[best_cur_charger] = best_cur_car
            assigned_chargers_score[best_cur_charger] = best_cur_score

            # remove best_cur_car from all the lists
            for charger in active_chargers:
                if len(chargers_scores[charger]) == 0:
                    continue

                cur_scores = chargers_scores[charger]
                chargers_scores[charger] = [s for s in cur_scores if s[1].name != best_cur_car.name]

        # ok now we have the best car for each charger ..... simply use the one for the current charger
        # and detach if it was used elsewhere, will be re-attached by the other charger directly
        best_car = assigned_chargers.get(self)

        # QS-416: never take the boot car from an inactive charger holding it pinned
        boot_car = self._boot_car
        if boot_car is not None and (
            boot_car.get_user_originated(USER_ORIGINATED_CHARGER_NAME) == FORCE_CAR_NO_CHARGER_CONNECTED
            or boot_car.name in pinned_elsewhere
        ):
            boot_car = None

        if best_car is None:
            if boot_car is not None:
                best_car = boot_car
                reason = "boot"
            else:
                # there is no good car for this charger: get teh charger invited one
                best_car = self._default_generic_car
                reason = "generic_fallback"
                if self.home and self.home._cars:
                    _LOGGER.debug(
                        "get_best_car: generic car fallback despite %s real cars existing for charger %s",
                        len(self.home._cars),
                        self.name,
                    )
        else:
            if boot_car is not None and boot_car.name != best_car.name:
                # the best is not as good as the boot one ... we will use the boot one for now, whatever the score
                best_car = boot_car
                # NB: the logged score belongs to the discarded computed car — the boot
                # car was never scored on this charger.
                reason = "boot_over_computed"
            else:
                reason = "computed"

        if best_car.charger is not None and best_car.charger != self:
            # D3: THIS is the incident message — "removed from another charger", the
            # literal line that appeared 17 791 times. It sits inside the ping-pong
            # condition itself, and until now it was a raw unthrottled f-string.
            self.log_info_on_change(
                "detach_from_other_charger",
                (best_car.name, best_car.charger.name),
                time,
                "get_best_car: for charger %s: removed from another charger %s and select for charger %s",
                self.name,
                best_car.charger.name,
                self.name,
            )
            best_car.charger.detach_car()
            # hoping we won't have back and forth between chargers

        return best_car, reason, assigned_chargers_score.get(self)

    def get_car_options(self) -> list[str]:

        time = datetime.now(pytz.UTC)

        if self.is_optimistic_plugged(time):
            options = []
            for car in self.home._cars:
                options.append(car.name)

            options.extend([self._default_generic_car.name, CHARGER_NO_CAR_CONNECTED])
            return options
        else:
            return [CHARGER_NO_CAR_CONNECTED]

    def get_current_selected_car_option(self) -> str | None:
        if self.get_user_originated(USER_ORIGINATED_CAR_NAME) is not None:
            return self.get_user_originated(USER_ORIGINATED_CAR_NAME)

        if self.car is None:
            return None
        else:
            return self.car.name

    async def user_set_selected_car_by_name(self, car_name: str | None, time: datetime | None = None):
        if time is None:
            time = datetime.now(pytz.UTC)
        self.set_user_originated(USER_ORIGINATED_CAR_NAME, car_name)
        # QS-416 R4-2: a choice made once the charger is (instantly) unplugged is a
        # pre-selection: the plugged -> unplugged edge the check window confirms a few
        # seconds later must not wipe it (see `_seen_plugged`)
        if self.is_not_plugged(time):
            self._seen_plugged = False
        # QS-416: a REAL car chosen here drops that car's pin on every other charger
        # (mirror of the car-card path), or a stale pin there could later win the
        # "manually attached to multiple chargers" branch against this latest choice.
        if car_name is not None and self.home is not None and self.home.get_car_by_name(car_name) is not None:
            for charger in self.home._chargers:
                if charger is not self and charger.get_user_originated(USER_ORIGINATED_CAR_NAME) == car_name:
                    charger.clear_user_originated(USER_ORIGINATED_CAR_NAME)
        if self.car is not None and self.car.name != car_name:
            displaced_car = self.car
            self.detach_car()
            displaced_car.reset_car_api_stale_detection()

        await self.update_charger_for_user_change()

    @property
    def default_charge_time(self) -> dt_time | None:
        if self.car is not None:
            return self.car.default_charge_time
        return None

    @default_charge_time.setter
    def default_charge_time(self, value: dt_time | None):
        if self.car is not None:
            self.car.default_charge_time = value

    async def user_add_default_charge(self):
        if self.can_add_default_charge():
            await self.car.user_add_default_charge()

    def can_add_default_charge(self) -> bool:
        if self.car is not None and self.car.can_add_default_charge():
            return True
        return False

    def can_force_a_charge_now(self) -> bool:
        if self.car is not None and self.car.can_force_a_charge_now():
            return True
        return False

    async def user_force_charge_now(self):
        if self.can_force_a_charge_now():
            await self.car.user_force_charge_now()

    def device_post_home_init(self, time: datetime):
        """This method is called after the constraints have been loaded from storage."""
        # if there was an active constraint, we are here just after a reboot
        self.reset_boot_data()

        self._boot_time = time
        self._boot_car = None
        self._boot_time_adjusted = None

        old_connected_car_name = None
        if self.get_user_originated(USER_ORIGINATED_CAR_NAME) is not None:
            if self.get_user_originated(USER_ORIGINATED_CAR_NAME) != CHARGER_NO_CAR_CONNECTED:
                old_connected_car_name = self.get_user_originated(USER_ORIGINATED_CAR_NAME)
                _LOGGER.info(
                    f"device_post_home_init: found a stored user attached car to be kept with {old_connected_car_name}"
                )
                self._boot_car = self.home.get_car_by_name(old_connected_car_name)
                if self._boot_car is not None:
                    # Deliberate direct dict write: `set_user_originated()` would trigger
                    # `_on_user_originated_changed`, which snapshots the car's current
                    # (boot-time) charge targets into markers and would overwrite the
                    # persisted user-originated state being restored here
                    self._boot_car._user_originated[USER_ORIGINATED_CHARGER_NAME] = self.name
        elif self._constraints is not None and len(self._constraints) > 0:
            for ct in self._constraints:
                old_connected_car_name = ct.load_param
                self._boot_car = self.home.get_car_by_name(old_connected_car_name)
                if (
                    self._boot_car is not None
                    and self._boot_car.get_user_originated(USER_ORIGINATED_CHARGER_NAME)
                    == FORCE_CAR_NO_CHARGER_CONNECTED
                ):
                    self._boot_car = None
                    old_connected_car_name = None
                    continue
                if self._boot_car is None:
                    old_connected_car_name = None
                    _LOGGER.warning(
                        f"device_post_home_init: found a stored car constraint to be kept with {ct.load_param}  {ct.name} but the car is not available, so we will not use it"
                    )
                    continue
                _LOGGER.info(
                    f"device_post_home_init: found a stored car constraint to be kept with {ct.load_param}  {ct.name}"
                )
                break

            if old_connected_car_name is None and self._last_completed_constraint is not None:
                old_connected_car_name = self._last_completed_constraint.load_param
                _LOGGER.info(
                    f"device_post_home_init: found a stored last completed constraint to be kept with {old_connected_car_name}  {self._last_completed_constraint.name}"
                )

            self._boot_car = None
            if old_connected_car_name is not None:
                self._boot_car = self.home.get_car_by_name(old_connected_car_name)
                if (
                    self._boot_car is not None
                    and self._boot_car.get_user_originated(USER_ORIGINATED_CHARGER_NAME)
                    == FORCE_CAR_NO_CHARGER_CONNECTED
                ):
                    _LOGGER.info(
                        f"device_post_home_init: found a stored car constraint to be kept with {old_connected_car_name} but it is not attached to a charger, so we will not use it"
                    )
                    self._boot_car = None

        self._boot_last_completed_constraint = self._last_completed_constraint
        self._boot_constraints = self._constraints
        self._constraints = []

        # QS-416: hand the persisted floor to the boot window (the reset_boot_data()
        # above would otherwise have wiped it before any attach).
        self._boot_attached_car_best_score = self._saved_attached_car_best_score
        self._saved_attached_car_best_score = None

        # QS-416: arm the boot guard of a persisted user car pin (lifted by
        # `_lift_boot_user_pin_if_car_unplugged` on an unplug seen since the save).
        pinned_car_name = self.get_user_originated(USER_ORIGINATED_CAR_NAME)
        if (
            self._saved_user_pin_saved_at is not None
            and pinned_car_name is not None
            and pinned_car_name != CHARGER_NO_CAR_CONNECTED
        ):
            self._boot_user_pin = (pinned_car_name, self._saved_user_pin_saved_at, self._saved_user_pin_plug_state)
        self._saved_user_pin_saved_at = None
        self._saved_user_pin_plug_state = None

    def _has_state_to_reset(self, keep_commands: bool) -> bool:
        """Extend the base predicate with the user-initiated flags this class clears.

        QS-306: the override below destroys `do_force_next_charge` /
        `do_next_charge_time`, which are user-initiated actions — exactly the class
        of line the log-volume work set out to PRESERVE at INFO. `getattr` for the
        same `__init__`-ordering reason the base documents: `car` does not exist yet
        when `AbstractDevice.__init__` first calls the reset.
        """
        car = getattr(self, "car", None)
        return super()._has_state_to_reset(keep_commands) or (
            car is not None and (bool(car.do_force_next_charge) or car.do_next_charge_time is not None)
        )

    def constraint_reset_and_reset_commands_if_needed(self, keep_commands=True):
        super().constraint_reset_and_reset_commands_if_needed(keep_commands=keep_commands)
        # reset the next charge force state
        if self.car:
            self.car.do_force_next_charge = False
            self.car.do_next_charge_time = None

    def _has_live_person_constraint(self) -> bool:
        """True when a person-tagged constraint is live for the attached car.

        QS-352: the marker that the current `_next_charge_target` value is
        person-derived (the person push site tags its constraint with
        `CONSTRAINT_FORECASTED_PERSON_KEY`). Used to gate the leaked-target
        restore / clear so a legitimate user or default value is never touched.
        """
        if self.car is None:
            return False
        return any(
            ct is not None
            and ct.load_param == self.car.name
            and ct.load_info is not None
            and ct.load_info.get(CONSTRAINT_FORECASTED_PERSON_KEY) is not None
            for ct in self._constraints
        )

    def _clear_leaked_person_target_if_needed(self) -> None:
        """Reset a person-derived leaked next-charge target before the car detaches.

        QS-352: every car-detach exit (physical unplug, "no car" selected,
        car-switch) wipes the person constraint and the user markers but never the
        car-level ``_next_charge_target``, so the person value would linger on the
        select / autonomy sensor for the whole detached period. Clears the field to
        the lazy default whenever a person constraint is live for the car (the
        marker that the value is person-derived); a no-op otherwise. Any surviving
        user ``charge_target_percent`` marker (car-switch / "no car" exits, where
        ``clear_all_user_originated`` has not run) is honoured again on the next
        attach via the restore-to-user branch. Must be called BEFORE the
        constraints are wiped.

        Idempotent on the field: the unplug / "no car" exits call this explicitly
        and then again from ``reset()`` (constraints still live), so the
        ``_next_charge_target is not None`` guard stops a false second INFO line
        reporting the lazily-materialised default as a leak.
        """
        if self._has_live_person_constraint() and self.car._next_charge_target is not None:
            _LOGGER.info(
                "car %s clearing leaked person charge target %s%% to default on detach",
                self.car.name,
                self.car.get_car_target_SOC(),
            )
            self.car.clear_next_charge_target()

    @staticmethod
    def _is_filler_constraint(ct: LoadConstraint) -> bool:
        """QS-431: is ``ct`` part of the charger's artificial best-effort chain?

        Tagged with ``CONSTRAINT_ORIGINATOR_FILLER`` — or, for a filler persisted before
        the tag existed, untagged, not user-originated and without a deadline (the only
        constraint the charger ever built that way).
        """
        if ct.load_info:
            return ct.load_info.get(CONSTRAINT_ORIGINATOR_KEY) == CONSTRAINT_ORIGINATOR_FILLER
        return not ct.from_user and ct.end_of_constraint == DATETIME_MAX_UTC

    def _non_filler_constraints_signature(self) -> list[tuple]:
        """QS-431: shape of the real (non-filler) constraints, to detect a change.

        Shape only — what the filler's start depends on. No object identity: the
        agenda constraint is rebuilt every cycle with the live SOC as its start, and a
        replaced constraint of the same shape must keep the filler (no churn).
        """
        return [
            (ct.load_param, ct.type, ct.target_value, ct.end_of_constraint)
            for ct in self._constraints
            if ct is not None and not self._is_filler_constraint(ct)
        ]

    def _drop_filler_constraints(self, time: datetime) -> None:
        """QS-431: remove the filler chain; the best-effort block rebuilds it this cycle."""
        kept = [ct for ct in self._constraints if ct is not None and not self._is_filler_constraint(ct)]
        if len(kept) != len(self._constraints):
            _LOGGER.debug("check_load_activity_and_constraints: %s dropping filler constraints to rebuild", self.name)
            self.set_live_constraints(time, kept)

    def _person_constraint_ends_this_cycle(
        self,
        person,
        next_usage_time,
        person_min_target_charge,
        is_person_covered,
        car_current_charge_value,
        car_charge_agenda,
        is_target_percent: bool,
        time: datetime,
    ) -> bool:
        """Decision (no state mutation beyond log dedup; ``is_car_charged`` may emit one
        INFO line when the SOC is unknown, or a memoised ``stopped_asking_not_full`` line
        (QS-403)): does the person's minimum-charge constraint end this
        cycle? Single source of truth for ``do_remove_all_person_constraints`` and
        for the force/timed early restore (QS-352). Mirrors the removal block: a person
        need survives only when the person is assigned, range-uncovered, its
        preconditions are present, the charge-time is not the CLEARED sentinel, the
        agenda (if any) is far enough out, and the car is not already charged enough."""
        # QS-431: a car frozen by a user action gets no person constraint.
        if self.car.is_user_frozen() is True:
            return True
        if (
            person is None
            or next_usage_time is None
            or person_min_target_charge is None
            or is_person_covered is None
            or is_person_covered is not False
        ):
            return True
        if self.car.get_user_originated(USER_ORIGINATED_CHARGE_TIME) == CHARGE_TIME_CONSTRAINTS_CLEARED:
            return True
        agenda_in_person_window = not (
            car_charge_agenda is None or (car_charge_agenda.end_of_constraint - next_usage_time) > timedelta(hours=25)
        )
        if agenda_in_person_window:
            return True
        is_charged, _ = self.is_car_charged(
            time,
            current_charge=car_current_charge_value,
            target_charge=person_min_target_charge,
            is_target_percent=is_target_percent,
            accept_bigger_tolerance=True,
        )
        return is_charged is True

    async def check_load_activity_and_constraints(self, time: datetime) -> bool:
        # check that we have a connected car, and which one, or that it is completely disconnected
        #  if there is no more car ... just reset
        do_force_solve = False
        if not self._constraints:
            self._constraints = []

        # QS-431: what the real (non-filler) constraints look like before this cycle
        # touches them — the filler is rebuilt below whenever they changed.
        non_filler_signature_at_start = self._non_filler_constraints_signature()

        if self._asked_for_reboot_at_time is not None:
            if not self._is_reboot_wait_expired(time):
                return False
            self._give_up_reboot_wait(time)

        if self.is_charger_unavailable(time) is False:
            if self.probe_for_possible_needed_reboot(time):
                # we need to launch a reboot
                await self.reboot(time)
                return False

        # the problem is that just after a reboot we don't know in which state the charger is really
        # and we don't know if we are in fact plugged and we need to use the available constraints to attach
        # a car to the charger for example
        if self._boot_time is not None:
            if (time - self._boot_time).total_seconds() < 2 * CHARGER_CHECK_STATE_WINDOW_S:
                # do nothing until we do have a proper window of time to check the charger state
                return False

            # we can check the states on the charger and cars ... but prepare a bit for the constraints that should be kept
            # to know on which car we should be for example

            # by construction if we are here : not car could have been attached to the charger
            # get best car would use the car coming from the boot data
            if self._boot_time_adjusted is None:
                self._boot_time_adjusted = time

            # after a time th eboot time data is deprecated : kill it
            if (time - self._boot_time_adjusted).total_seconds() > CHARGER_BOOT_TIME_DATA_EXPIRATION_S:
                self.reset_boot_data()

        # QS-346: one alert per fault episode. Runs before `reset()` below so the
        # machine observes the fault each cycle before reset mutates state.
        await self._update_charger_fault_state(time)

        # QS-379 M1: end-of-episode bookkeeping for the zero-power latch, on the real
        # per-load path. `update_loads_constraints` calls `check_load_activity_and_constraints`
        # for every load regardless of `is_load_active` or whether the SOC callback fires —
        # i.e. every load-management cycle, except while the home is OFF / SENSORS_ONLY (that
        # method returns early) and except the boot / pending-reboot early returns above. So
        # the latch clears once QS stops wanting charge for a sustained period (the constraint
        # ends or is met, so the target leaves True) instead of living until unplug. A faulted
        # charger does NOT clear the latch here — a fault need not flip the target False; the
        # FAULTED car card simply takes display priority over NO_POWER in `get_charge_type`.
        self._update_no_power_episode(time)

        await self._on_charger_fault_cycle(time)

        if self.is_not_plugged(time, for_duration=CHARGER_CHECK_STATE_WINDOW_S):
            # QS-416 R4-1: a charger unplugged at boot never reaches `_compute_best_car`
            # in the boot window: run the persisted-pin guard here too (same on -> off
            # proof), or the pin outlives the boot window and its proof
            self._lift_boot_user_pin_if_car_unplugged(time)
            # QS-416 R3-2: edge-triggered — see `_seen_plugged` (a car still attached
            # here also proves the charger was plugged, as before QS-416)
            unplug_edge = self._seen_plugged or self.car is not None
            self._seen_plugged = False
            # QS-538: outside `if self.car:` — a charger whose car was taken by another
            # charger does not run `reset()` at its unplug
            self._charge_offered_since = None
            if self.car:
                _LOGGER.warning(
                    "check_load_activity_and_constraints: unplugged connected car %s on charger %s: "
                    "clearing user_selected_person=%s and resetting charger",
                    self.car.name,
                    self.name,
                    self.car.get_user_originated("person_name"),
                )
                # QS-352: clear a person-derived leaked next-charge target before the
                # reset below wipes the constraints and user markers (see
                # `_clear_leaked_person_target_if_needed`). `clear_all_user_originated()`
                # wipes any user target marker anyway, so there is no user choice to
                # preserve at unplug.
                self._clear_leaked_person_target_if_needed()
                self.car.clear_all_user_originated()
                self.car.clear_system_person_hold()  # QS-353 A′: physical unplug drops the hold
                # Edge-triggered (plugged→unplugged): clear the estimated-SOC
                # state. The genuine plug-in path also clears it (the
                # do_full_reset branch below), so the estimate is reset on every
                # plug cycle; only an HA reboot (boot re-attach, with
                # do_full_reset=False) preserves the persisted estimate.
                self.car.reset_soc_estimate()
                self.reset(keep_commands=True)  # will detach the car
                do_force_solve = True

            # physical unplug, reset the user selected car for charger — outside the
            # `if self.car:` above (QS-416): the pinned car may already have been taken
            # by another charger, and a surviving pin would pull it back at the replug.
            # Only on the plugged -> unplugged edge (R3-2): a choice made while the
            # charger stays unplugged (pre-selection before plugging) is kept.
            if unplug_edge:
                self.clear_user_originated(USER_ORIGINATED_CAR_NAME)

            # QS-346: a physical unplug kills the remembered car — after it, a replug on
            # a still-faulted charger must NOT re-attach on the strength of stale memory.
            # Placed after the `if self.car:` block (its `reset()` -> `detach_car()`
            # would otherwise re-record the memory) and before the idle defaults below.
            self._last_attached_car = None

            # set_charging_num_phases will check that this switch is possible
            # force single phase charge by default
            if await self.set_charging_num_phases(num_phases=1, time=time, for_default_when_unplugged=True) is False:
                # only do that if the prev one has done nothing
                await self.set_max_charging_current(
                    current=self.charger_default_idle_charge, time=time, for_default_when_unplugged=True
                )

        elif self.is_plugged(time, for_duration=CHARGER_CHECK_STATE_WINDOW_S):
            self._seen_plugged = True
            best_car = self.get_best_car(time)

            if (
                self._boot_car is not None
                and best_car is not None
                and best_car.name == self._boot_car.name
                and self._boot_constraints
                and len(self._constraints) == 0
            ):
                # we are back to the boot car ... we need to restore the constraints that were active at boot time
                self._last_completed_constraint = self._boot_last_completed_constraint
                for ct in self._boot_constraints:
                    if ct.load_param == best_car.name:
                        pushed, needs_ack = self.push_live_constraint(time, ct)
                        if needs_ack:
                            await self.ack_completed_constraint(time, ct)
                        if pushed:
                            do_force_solve = True

                self._boot_constraints = []
                self._boot_last_completed_constraint = None

            # user forced a "deconnection"
            if best_car is None:
                # Unconditional: `reset()` is idempotent, so do NOT gate it on a
                # predicate enumerating what it clears — such a mirror rots and the
                # failure mode is stale charger state. Volume is handled by logging.
                self.log_info_on_change(
                    "no_car_connected",
                    self.car is not None,
                    time,
                    "check_load_activity_and_constraints: plugged car with CHARGER_NO_CAR_CONNECTED selected option",
                )
                # QS-352: clear the person leak before reset() wipes the constraints.
                self._clear_leaked_person_target_if_needed()
                self.reset(keep_commands=True)
                return True

            elif self.car:
                # there is already a car connected, check if it is the right one
                # change car we have a better one ...
                if best_car is not self.car:
                    car_id_str = (
                        "CHANGE CONNECTED CAR!"
                        if best_car.name != self.car.name
                        else "REFRESHING stale car object (same name, different instance)"
                    )
                    _LOGGER.info(
                        "check_load_activity_and_constraints: %s (best name %s car name %s)",
                        car_id_str,
                        best_car.name,
                        self.car.name,
                    )
                    # QS-352: the leaked-target clear now lives at the top of detach_car().
                    self.detach_car()  # it will reset constraints and do what is needed, has self.car will be None
                else:
                    # check constraints
                    if self.clean_constraints_for_load_param_and_if_same_key_same_value_info(
                        time, load_param=self.car.name, for_full_reset=False
                    ):
                        do_force_solve = True

            if not self.car:
                # we may have some saved constraints that have been loaded already from the storage at init
                # so we need to check if they are still valid
                _LOGGER.info(
                    f"check_load_activity_and_constraints: plugging car {best_car.name} not connected: reset and attach car"
                )
                if self._boot_car is not None and self._boot_car.name == best_car.name:
                    do_full_reset = False
                else:
                    do_full_reset = True
                if do_full_reset:
                    # QS-243 — a genuine new plug-in resets the estimated-SOC
                    # state (fresh charge session). A boot re-attach has
                    # do_full_reset=False, so the persisted estimate survives an
                    # HA reboot.
                    best_car.reset_soc_estimate()
                if self.clean_constraints_for_load_param_and_if_same_key_same_value_info(
                    time, load_param=best_car.name, for_full_reset=do_full_reset
                ):
                    do_force_solve = True
                self.attach_car(best_car, time)

            # we have to check if the car supports soc percent charge constraints, ie that it has at least a soc percent sensor, and a known battery capacity
            is_target_percent = True
            if self.car.can_use_charge_percent_constraints():
                ConstraintClass = MultiStepsPowerLoadConstraintChargePercent
                target_charge = await self.car.setup_car_charge_target_if_needed()

                car_current_charge_value = car_initial_value = self.car.get_car_charge_percent(time)
                if car_initial_value is None:  # for possible percent issue
                    car_initial_value = 0.0
                    _LOGGER.info(
                        f"check_load_activity_and_constraints: plugged car {self.car.name} has a None car_initial_value... force init at 0"
                    )

            else:
                ConstraintClass = MultiStepsPowerLoadConstraint
                is_target_percent = False
                target_charge = self.car.get_car_target_charge_energy()
                # no need as to compute as the push constraint will respect the previous value of the constraint
                car_current_charge_value = 0
                car_initial_value = 0

            common_additional_kwargs = {"total_capacity_wh": self.car.car_battery_capacity}

            target_key = "charge_target_percent" if is_target_percent else "charge_target_energy"
            user_target = None
            if self.car.has_user_originated(target_key):
                user_target = self.car.get_user_originated(target_key)
                if user_target is not None and isinstance(user_target, (int, float)):
                    target_charge = user_target
                    if self.car.can_use_charge_percent_constraints():
                        await self.car.setup_car_charge_target_if_needed(target_charge)
                else:
                    user_target = None

            # now check if the exiting constraint has the right class, ie the self.car.can_use_charge_percent_constraints() has changed or not
            has_changed_ct = False
            for i, ct in enumerate(self._constraints):
                if ct.load_param == self.car.name:  # shouldn't be necessary here but ok
                    if ct.__class__ is not ConstraintClass:
                        # we need to convert the "old" constraint to the new class
                        new_ct = ct.copy_to_other_type(time, ConstraintClass, common_additional_kwargs)
                        self._constraints[i] = new_ct
                        has_changed_ct = True

            if has_changed_ct:
                _LOGGER.warning(
                    f"check_load_activity_and_constraints: plugged car {self.car.name} is changing constraint class to {ConstraintClass.__name__}, and we updated and existing constraint"
                )
                self.set_live_constraints(time, self._constraints)

            realized_charge_target = None
            # add a constraint ... for now just fill the car as much as possible
            force_constraint = None
            user_timed_constraint = None
            car_charge_agenda = None
            car_charge_person = None
            person_to_notify = None
            is_person_covered = None
            next_usage_time = None
            person_min_target_charge = None
            person = None

            if is_target_percent:
                (
                    is_person_covered,
                    next_usage_time,
                    person_min_target_charge,
                    person,
                ) = await self.car.get_best_person_next_need(time)
                person_to_notify = person

            if self.car.has_user_originated("force_charge"):
                force_charge = self.car.get_user_originated("force_charge")
            else:
                force_charge = self.car.do_force_next_charge

            has_charge_time = False
            if self.car.has_user_originated("charge_time"):
                ct_val = self.car.get_user_originated("charge_time")
                has_charge_time = ct_val is not None and ct_val != CHARGE_TIME_CONSTRAINTS_CLEARED
            if not has_charge_time:
                has_charge_time = self.car.do_next_charge_time is not None

            if force_charge is True and has_charge_time:
                # both are set ... we will ignore the time based one
                self.car.do_next_charge_time = None
                self.car.clear_user_originated("charge_time")

            if self.car.has_user_originated("bump_solar"):
                bump_solar = self.car.get_user_originated("bump_solar")
            else:
                bump_solar = self.qs_bump_solar_charge_priority

            degraded_type = CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN if bump_solar else CONSTRAINT_TYPE_FILLER

            # QS-352: the leaked-target restore lives in the person block below, which is
            # nested under `user_timed_constraint is None and force_constraint is None` — so a
            # "charge now" (force) or user-timed session would otherwise build its constraint
            # from the leaked person target and keep it for the whole session (hours). Realign
            # the leaked target here too, BEFORE the force/timed constraint consumes
            # `target_charge`. Gated on a live person constraint for this car (the marker that
            # the value is provably person-derived, so a legitimate user/default target is
            # never touched) AND the same "does the person constraint end this cycle?" decision
            # the removal branch uses (covered / absent / CLEARED / agenda-out / already
            # charged); the force reset below then removes that person constraint. Realigns to
            # the user's target when set, otherwise the default.
            if (
                is_target_percent
                and (force_charge is True or has_charge_time)
                and self._has_live_person_constraint()
                and self._person_constraint_ends_this_cycle(
                    person,
                    next_usage_time,
                    person_min_target_charge,
                    is_person_covered,
                    car_current_charge_value,
                    car_charge_agenda,
                    is_target_percent,
                    time,
                )
            ):
                bypass_restore = user_target if user_target is not None else self.car.car_default_charge
                if int(self.car.get_car_target_SOC()) != int(bypass_restore):
                    _LOGGER.info(
                        "check_load_activity_and_constraints: plugged car %s restoring %s charge target"
                        " %s%% (was %s%%) before forced/timed session after person left",
                        self.car.name,
                        "user" if user_target is not None else "default",
                        bypass_restore,
                        self.car.get_car_target_SOC(),
                    )
                    await self.car.set_next_charge_target_percent(bypass_restore, do_update_charger=False)
                    target_charge = self.car.get_car_target_SOC()

            # in case a user pressed the button ....clean everything and force the charge
            if force_charge is True:
                do_force_solve = True
                self.constraint_reset_and_reset_commands_if_needed(
                    keep_commands=True
                )  # cleanup any previous constraints to force this one!

                if car_initial_value >= target_charge:
                    _LOGGER.info(
                        f"check_load_activity_and_constraints: plugged car {self.car.name} ins as fast as possible and has a car_initial_value {car_initial_value} >= target_charge {target_charge}... force init at {max(0, target_charge - 5)}"
                    )
                    car_initial_value = max(0, target_charge - 5)

                force_constraint = ConstraintClass(
                    total_capacity_wh=self.car.car_battery_capacity,  # ok to leave it for MultiStepsPowerLoadConstraint, will be an unused kwargs
                    type=CONSTRAINT_TYPE_MANDATORY_AS_FAST_AS_POSSIBLE,
                    degraded_type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
                    time=time,
                    load=self,
                    load_param=self.car.name,
                    load_info={CONSTRAINT_ORIGINATOR_KEY: CONSTRAINT_ORIGINATOR_USER_OVERRIDE},
                    from_user=True,
                    initial_value=car_initial_value,
                    target_value=target_charge,
                    power_steps=self._power_steps,
                    support_auto=True,
                )

                pushed, needs_ack = self.push_live_constraint(time, force_constraint)
                if needs_ack:
                    await self.ack_completed_constraint(time, force_constraint)
                if pushed:
                    _LOGGER.info(
                        f"check_load_activity_and_constraints: plugged car {self.car.name}  target_charge {target_charge} /  next target {self.car.get_car_target_SOC()} pushed forces constraint {force_constraint.name}"
                    )
                    do_force_solve = True

            else:
                # we may have an as fast as possible constraint still active ... if so we need to update it
                for ct in self._constraints:
                    if ct.is_constraint_active_for_time_period(time):
                        if ct.as_fast_as_possible:
                            force_constraint = ct
                            ct.reset_load_param(self.car.name)
                            # Person-originated ASAP constraints keep their person-specific target
                            # unless the user explicitly overrode the charge target. QS-431: an
                            # override is a target marker on a user-FROZEN car — a boot-replayed
                            # marker must neither lower it (met -> dropped -> re-pushed loop) nor
                            # raise it to a replayed default.
                            has_person_info = (
                                force_constraint.load_info is not None
                                and force_constraint.load_info.get(CONSTRAINT_FORECASTED_PERSON_KEY) is not None
                            )
                            if (
                                (self.car.is_user_frozen() is True and user_target is not None) or not has_person_info
                            ) and force_constraint.target_value != target_charge:
                                force_constraint.target_value = target_charge
                                do_force_solve = True
                                # update the constraints to follow the new as fast target
                                self.set_live_constraints(time, self._constraints)
                            break

                if self.car.has_user_originated("charge_time"):
                    ct_val = self.car.get_user_originated("charge_time")
                    has_charge_time = ct_val is not None and ct_val != CHARGE_TIME_CONSTRAINTS_CLEARED
                else:
                    has_charge_time = self.car.do_next_charge_time is not None

                if force_constraint is not None and has_charge_time:
                    # we should kill the force constraint and push a time based one...it will be done just below
                    # to be sure the time based one is pushed
                    force_constraint = None

            if force_constraint is not None:
                # reset the next charge force state
                self.car.do_force_next_charge = False
                self.car.do_next_charge_time = None
                self.car.clear_user_originated("force_charge")
                self.car.clear_user_originated("charge_time")
                # Use constraint's actual target — for user-forced this equals target_charge,
                # for person-originated ASAP this preserves the person-specific target
                if force_charge is True:
                    realized_charge_target = target_charge
                else:
                    realized_charge_target = force_constraint.target_value
            else:
                user_timed_constraint = None
                # check for a possible user timed constraint — _user_originated is the canonical source
                charge_time = None
                if self.car.has_user_originated("charge_time"):
                    ct_val = self.car.get_user_originated("charge_time")
                    if ct_val is not None and ct_val != CHARGE_TIME_CONSTRAINTS_CLEARED:
                        if isinstance(ct_val, datetime):
                            charge_time = ct_val
                        elif isinstance(ct_val, str):
                            charge_time = datetime.fromisoformat(ct_val)
                else:
                    charge_time = self.car.do_next_charge_time

                if charge_time is not None:
                    # the constraint will be launched and the start time was the one pushed here : reset it
                    do_force_solve = True
                    local_end_of_constraint = charge_time
                    self.constraint_reset_and_reset_commands_if_needed(
                        keep_commands=True
                    )  # cleanup any previous constraints to force this one!

                    user_timed_constraint = ConstraintClass(
                        total_capacity_wh=self.car.car_battery_capacity,
                        type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
                        degraded_type=degraded_type,
                        time=time,
                        load=self,
                        load_param=self.car.name,
                        load_info={CONSTRAINT_ORIGINATOR_KEY: CONSTRAINT_ORIGINATOR_MANUAL},
                        from_user=True,
                        end_of_constraint=local_end_of_constraint,
                        initial_value=car_initial_value,
                        target_value=target_charge,
                        power_steps=self._power_steps,
                        support_auto=True,
                    )

                    pushed, needs_ack = self.push_live_constraint(time, user_timed_constraint)
                    if needs_ack:
                        await self.ack_completed_constraint(time, user_timed_constraint)
                    if pushed:
                        _LOGGER.info(
                            f"check_load_activity_and_constraints: plugged car {self.car.name} pushed user mandatory constraint {user_timed_constraint.name}"
                        )
                        do_force_solve = True

                else:
                    for ct in self._constraints:
                        if ct.is_constraint_active_for_time_period(time):
                            if ct.from_user:
                                user_timed_constraint = ct
                                ct.reset_load_param(self.car.name)
                                if user_timed_constraint.target_value != target_charge:
                                    user_timed_constraint.target_value = target_charge
                                    do_force_solve = True
                                    # update the constraints to follow the new target
                                    self.set_live_constraints(time, self._constraints)
                                break

                if user_timed_constraint:
                    self.car.do_next_charge_time = None
                    self.car.clear_user_originated("charge_time")
                    realized_charge_target = target_charge
                else:
                    # now see if we can have a schedule constraint from the agenda, not overridden by the time based user one above
                    # in case of a car schedule we take the start of the event as the target
                    start_time, _ = await self.car.get_next_scheduled_event(time, give_currently_running_event=False)

                    if start_time is not None and time > start_time:
                        # not need at all to push any time constraint ... we passed it
                        _LOGGER.info(
                            f"check_load_activity_and_constraints: plugged car {self.car.name} NOT pushing time mandatory constraint: {start_time}  time:{time}"
                        )
                        start_time = None

                    # if we do have a last completed one it means there was no plug / un plug or reset in between
                    if self._last_completed_constraint is not None:
                        do_kill_possible_time_constraint = True
                        is_car_charged, _ = self.is_car_charged(
                            time,
                            current_charge=car_current_charge_value,
                            target_charge=target_charge,
                            is_target_percent=is_target_percent,
                        )

                        if is_car_charged is False:
                            do_kill_possible_time_constraint = False
                        elif start_time is not None:
                            # the car seems to have been charged, but long ago enough or the next start time is close
                            if time - self._last_completed_constraint.end_of_constraint > timedelta(
                                hours=12
                            ) or start_time - time < timedelta(hours=8):
                                # we may want to try to push a time based constraint that may happen sooner just in case ...
                                do_kill_possible_time_constraint = False

                        if do_kill_possible_time_constraint:
                            if start_time is not None:
                                _LOGGER.info(
                                    f"check_load_activity_and_constraints: plugged car {self.car.name} removed a time constraint: {start_time} completed ct end: {self._last_completed_constraint.end_of_constraint} time:{time} is_car_charged:{is_car_charged}"
                                )
                            start_time = None

                    if start_time is not None:
                        car_charge_agenda = ConstraintClass(
                            total_capacity_wh=self.car.car_battery_capacity,
                            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
                            degraded_type=degraded_type,
                            time=time,
                            load=self,
                            load_param=self.car.name,
                            from_user=False,
                            end_of_constraint=start_time,
                            initial_value=car_initial_value,
                            target_value=target_charge,
                            power_steps=self._power_steps,
                            support_auto=True,
                        )

                        # push_agenda_constraints will add properly CONSTRAINT_ORIGINATOR_AGENDA on the constraint
                        # CONSTRAINT_ORIGINATOR_KEY load info
                        pushed, agenda_to_ack = self.push_agenda_constraints(time, [car_charge_agenda])
                        for ct_ack in agenda_to_ack:
                            await self.ack_completed_constraint(time, ct_ack)
                        if pushed:
                            _LOGGER.info(
                                f"check_load_activity_and_constraints: plugged car {self.car.name} pushed mandatory constraint {car_charge_agenda.name}"
                            )
                            do_force_solve = True

                        realized_charge_target = target_charge

            if is_target_percent:
                if person is not None:
                    if next_usage_time is None or person_min_target_charge is None or is_person_covered is None:
                        person = None
                    elif is_person_covered is False:
                        triplet = (self.car.name, person.name, next_usage_time)
                        if next_usage_time < time:
                            _LOGGER.debug(
                                "plugged car %s assigned to person %s: next usage %s is in the past, skipping coverage warning",
                                self.car.name,
                                person.name,
                                next_usage_time,
                            )
                        elif triplet != self._warned_person_coverage_triplet:
                            self._warned_person_coverage_triplet = triplet
                            _LOGGER.warning(
                                "plugged car %s is assigned to person %s next usage at %s"
                                " need min target charge %s%%, is_person_covered: %s",
                                self.car.name,
                                person.name,
                                next_usage_time,
                                person_min_target_charge,
                                is_person_covered,
                            )
                    else:
                        person = None

                # now there is a nice intermediate one : check if we can add an automatic constraint based on a person usage
                # for the car to have some minimum charge when needed
                # first check it is possible to add it ... and if it was not added  then removed before because of and end user reset
                if user_timed_constraint is None and force_constraint is None:
                    # first check (and remove) any previous person based constraint ... if different from the current one
                    # we found and removed a previous person based constraint, or anything not as it should be there
                    if person is not None:
                        if self.clean_constraints_for_load_param_and_if_same_key_same_value_info(
                            time,
                            load_param=self.car.name,
                            load_info={CONSTRAINT_FORECASTED_PERSON_KEY: person.name},
                            for_full_reset=False,
                        ):
                            do_force_solve = True

                        if self.car.get_user_originated("charge_time") == CHARGE_TIME_CONSTRAINTS_CLEARED:
                            person = None

                    # QS-352: single source of truth for "does the person constraint end
                    # this cycle?" — shared with the force/timed early restore above.
                    do_remove_all_person_constraints = self._person_constraint_ends_this_cycle(
                        person,
                        next_usage_time,
                        person_min_target_charge,
                        is_person_covered,
                        car_current_charge_value,
                        car_charge_agenda,
                        is_target_percent,
                        time,
                    )

                    person_need_applies = (
                        person is not None
                        and person_min_target_charge is not None
                        and (
                            car_charge_agenda is None
                            or (car_charge_agenda.end_of_constraint - next_usage_time) > timedelta(hours=25)
                        )
                    )

                    if do_remove_all_person_constraints:
                        car_frozen = self.car.is_user_frozen() is True
                        if car_frozen:
                            self.log_info_on_change(
                                f"person_ct_suppressed_frozen:{self.car.name}",
                                True,
                                time,
                                "check_load_activity_and_constraints: plugged car %s person constraint suppressed:"
                                " car frozen by user",
                                self.car.name,
                            )
                        # inside the applicable window the only "ends" reason is "already charged"
                        elif person_need_applies:
                            _LOGGER.info(
                                f"check_load_activity_and_constraints: plugged car {self.car.name} is already charged enough for the next person {person.name} usage at {next_usage_time} need min target charge {person_min_target_charge}"
                            )
                    else:
                        target_charge = person_min_target_charge

                        # we should check if there is not an existing person constraint and replace it by this one?
                        for ct in self._constraints:
                            if ct.is_constraint_active_for_time_period(time):
                                if (
                                    ct.type == CONSTRAINT_TYPE_MANDATORY_END_TIME
                                    and ct.load_param == self.car.name
                                    and ct.load_info is not None
                                    and ct.load_info.get(CONSTRAINT_FORECASTED_PERSON_KEY) == person.name
                                ):
                                    # ok found one ...
                                    car_charge_person = ct
                                    need_ct_update = False
                                    if car_charge_person.end_of_constraint != next_usage_time:
                                        car_charge_person.end_of_constraint = next_usage_time
                                        need_ct_update = True
                                    # QS-431: compare at display precision — a sub-percent drift
                                    # of the person need must not change the notified state. A
                                    # rise of the rounded % always rewrites (the rounded target is
                                    # never below the rounded need; the raw target may sit up to
                                    # just under 1 % on either side within one rounded bucket, or
                                    # less than 0.5 % above the need across a bucket boundary); a
                                    # fall needs a half-percent move too, so a need jittering
                                    # around a .5 boundary flips at most once
                                    rounded_target = int(round(car_charge_person.target_value))
                                    rounded_need = int(round(target_charge))
                                    if rounded_need > rounded_target or (
                                        rounded_need < rounded_target
                                        and car_charge_person.target_value - target_charge >= 0.5
                                    ):
                                        car_charge_person.target_value = target_charge
                                        need_ct_update = True
                                    if need_ct_update:
                                        do_force_solve = True
                                        # update the constraints to follow the new  target
                                        self.set_live_constraints(time, self._constraints)
                                    break

                        if car_charge_person is None:
                            target_charge = person_min_target_charge

                            # ok we do know we want to add a constraint to have at least this charge at this time
                            await self.car.set_next_charge_target_percent(target_charge)

                            car_charge_person = ConstraintClass(
                                total_capacity_wh=self.car.car_battery_capacity,
                                type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
                                degraded_type=degraded_type,
                                time=time,
                                load=self,
                                load_param=self.car.name,
                                load_info={
                                    CONSTRAINT_FORECASTED_PERSON_KEY: person.name,
                                    CONSTRAINT_ORIGINATOR_KEY: CONSTRAINT_ORIGINATOR_PERSON,
                                },
                                from_user=False,
                                initial_value=car_initial_value,
                                target_value=target_charge,
                                end_of_constraint=next_usage_time,
                                power_steps=self._power_steps,
                                support_auto=True,
                            )

                            pushed, needs_ack = self.push_live_constraint(time, car_charge_person)
                            if needs_ack:
                                await self.ack_completed_constraint(time, car_charge_person)
                            if pushed:
                                _LOGGER.info(
                                    "check_load_activity_and_constraints: plugged car %s pushed usage minimum charge constraint %s",
                                    self.car.name,
                                    car_charge_person.name,
                                )
                                do_force_solve = True

                        realized_charge_target = target_charge

                    if do_remove_all_person_constraints:
                        # we should remove ALL previous person based constraints from this car
                        _LOGGER.debug(
                            "check_load_activity_and_constraints: plugged car %s do_remove_all_person_constraints",
                            self.car.name,
                        )

                        if self.clean_constraints_for_load_param_and_if_same_key_same_value_info(
                            time,
                            load_param=self.car.name,
                            load_info={CONSTRAINT_FORECASTED_PERSON_KEY: "ANY_PERSON_OF_ANY_NAME"},
                            for_full_reset=False,
                        ):
                            do_force_solve = True

                        # QS-352: the person push site above (the `car_charge_person is
                        # None` branch -> `set_next_charge_target_percent`) persisted the
                        # person's target into the car's `_next_charge_target`, overwriting
                        # any user/default value regardless of `user_target`. No person
                        # constraint is live anymore -> realign `_next_charge_target` with the
                        # value the rest of the cycle already resolved: the user's choice if
                        # one exists, otherwise the car default. `user_target` was resolved by
                        # the `has_user_originated(target_key)` block above (None when the key
                        # is absent OR present-but-None); it is never reassigned before this
                        # point. Compare as int because `QSCar.set_next_charge_target_percent`
                        # int-casts its value while the config default is a float, so the "no
                        # churn" guard holds even for a fractional default. This whole percent
                        # target block sits under `if is_target_percent:` — if the SOC sensor
                        # becomes unavailable the percent target is inert anyway, so the leak
                        # cannot drive anything until percent capability returns. Closes the
                        # no-snapshot path only; the user-override snapshot path is #353.
                        restored_target = None
                        restore_reason = None
                        if user_target is None:
                            if int(self.car.get_car_target_SOC()) != int(self.car.car_default_charge):
                                restored_target = self.car.car_default_charge
                                restore_reason = "default"
                        elif int(self.car.get_car_target_SOC()) != int(user_target):
                            # A user target is set but the person push clobbered
                            # `_next_charge_target`; the constraints already follow
                            # `user_target` (resolved above), so realign the field too.
                            restored_target = user_target
                            restore_reason = "user"

                        if restored_target is not None:
                            pre_restore_target = self.car.get_car_target_SOC()
                            _LOGGER.info(
                                "check_load_activity_and_constraints: plugged car %s restoring %s charge"
                                " target %s%% (was %s%%) after person constraint removal",
                                self.car.name,
                                restore_reason,
                                restored_target,
                                pre_restore_target,
                            )
                            await self.car.set_next_charge_target_percent(restored_target, do_update_charger=False)
                            target_charge = self.car.get_car_target_SOC()
                            # Keep the filler chain consistent: the filler block below builds
                            # from `realized_charge_target`; leaving it at the leaked value
                            # would create a mandatory/filler mismatch.
                            if realized_charge_target is not None:
                                realized_charge_target = target_charge

                            # A live agenda constraint built while the target was leaked still
                            # carries the person value; realign every live agenda for this car
                            # still holding the pre-restore value (regardless of whether this
                            # cycle rebuilt one — a completed person ct suppresses the rebuild,
                            # leaving `car_charge_agenda` None). Update `requested_target_value`
                            # too: `to_dict` serializes it, so a restart inside the window would
                            # otherwise restore the leaked target.
                            agenda_realigned = False
                            for c in self._constraints:
                                if (
                                    c is not None
                                    and c.load_param == self.car.name
                                    and c.load_info is not None
                                    and c.load_info.get(CONSTRAINT_ORIGINATOR_KEY) == CONSTRAINT_ORIGINATOR_AGENDA
                                    and int(c.target_value) == int(pre_restore_target)
                                    and c.target_value != target_charge
                                ):
                                    c.target_value = target_charge
                                    c.requested_target_value = target_charge
                                    agenda_realigned = True
                            if agenda_realigned:
                                self.set_live_constraints(time, self._constraints)
                                do_force_solve = True

            # QS-431: the filler is artificial — it is chained after the real constraints
            # (it starts where they end). As soon as this cycle touched any of them (removed,
            # pushed, retargeted, moved), drop it so the block below rebuilds it from the
            # current chain: a kept filler would keep a stale start (e.g. the target of a
            # removed person constraint) and, through the same-end carry-over of
            # `push_live_constraint`, could complete its rebuilt replacement at push.
            if self._non_filler_constraints_signature() != non_filler_signature_at_start:
                self._drop_filler_constraints(time)

            if realized_charge_target is None or (
                is_target_percent and realized_charge_target < self.car.car_default_charge
            ):
                if realized_charge_target is None:
                    realized_charge_target = car_initial_value

                artificial_step_to_final_value = None

                if is_target_percent is False:
                    type = CONSTRAINT_TYPE_FILLER
                    if bump_solar:
                        type = CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN
                else:
                    if bump_solar:
                        type = CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN
                        default_type_for_low_battery = CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN
                        intermediate_target_charge = 0
                    else:
                        type = CONSTRAINT_TYPE_FILLER
                        default_type_for_low_battery = CONSTRAINT_TYPE_FILLER
                        intermediate_target_charge = self.car.get_car_minimum_ok_SOC()

                    if intermediate_target_charge <= 5:
                        intermediate_target_charge = 0.0

                    if intermediate_target_charge > target_charge:
                        intermediate_target_charge = 0.0

                    max_target_charge = max(
                        intermediate_target_charge,
                        max(max(target_charge, realized_charge_target), self.car.car_default_charge),
                    )

                    if realized_charge_target + 1.5 < intermediate_target_charge and intermediate_target_charge > 0:
                        # priority before we reach the minimum of the battery for this car
                        type = default_type_for_low_battery
                        artificial_step_to_final_value = target_charge
                        target_charge = intermediate_target_charge

                    elif realized_charge_target + 1.5 >= target_charge and target_charge < max_target_charge:
                        # after the desired target ... do as if it was not really bump priority anymore
                        # and be after battery, lowest priority
                        type = CONSTRAINT_TYPE_FILLER
                        target_charge = max_target_charge
                        if realized_charge_target >= target_charge:
                            # already fully charged — skip filler to avoid push-remove-push loop
                            type = None

                if type is not None:
                    car_charge_best_effort = ConstraintClass(
                        total_capacity_wh=self.car.car_battery_capacity,
                        type=type,
                        degraded_type=degraded_type,
                        time=time,
                        load=self,
                        load_param=self.car.name,
                        load_info={CONSTRAINT_ORIGINATOR_KEY: CONSTRAINT_ORIGINATOR_FILLER},
                        from_user=False,
                        artificial_step_to_final_value=artificial_step_to_final_value,
                        initial_value=realized_charge_target,
                        target_value=target_charge,
                        power_steps=self._power_steps,
                        support_auto=True,
                    )

                    pushed, needs_ack = self.push_live_constraint(time, car_charge_best_effort)
                    if needs_ack:
                        await self.ack_completed_constraint(time, car_charge_best_effort)
                    if pushed:
                        _LOGGER.info(
                            f"check_load_activity_and_constraints: plugged car {self.car.name} default charge: {self.car.car_default_charge}% pushed filler constraint {car_charge_best_effort.name}"
                        )
                        do_force_solve = True

            if person_to_notify is not None:
                await person_to_notify.notify_of_forecast_if_needed(
                    time,
                    notify_reason=PERSON_NOTIFY_REASON_DAILY_CHARGER_CONSTRAINTS,
                    user_ct=user_timed_constraint,
                    force_ct=force_constraint,
                    person_ct=car_charge_person,
                )

        return do_force_solve

    @property
    def min_charge(self):
        if self.car:
            return int(max(self.charger_min_charge, self.car.car_charger_min_charge))
        else:
            return int(self.charger_min_charge)

    @property
    def charger_default_idle_charge(self):
        return int(max(self._charger_default_idle_charge, self.min_charge))

    @property
    def efficiency_factor(self):
        if self.car:
            return self.car.efficiency_factor
        else:
            return super().efficiency_factor

    @property
    def max_charge(self):
        if self.car:
            return int(min(self.charger_max_charge, self.car.car_charger_max_charge))
        else:
            return int(self.charger_max_charge)

    def get_platforms(self):
        parent = super().get_platforms()
        parent = set(parent)
        parent.update([Platform.SENSOR, Platform.SELECT, Platform.SWITCH, Platform.BUTTON, Platform.TIME])
        return list(parent)

    def get_attached_virtual_devices(self) -> list[HADeviceMixin]:
        attached = list(super().get_attached_virtual_devices())
        if self._default_generic_car is not None:
            attached.append(self._default_generic_car)
        return attached

    def _is_generic_car(self, car) -> bool:
        # QS-379 S4: the per-charger default generic car is the "no real car identified
        # yet" fallback, not a real identity. Match by identity and by name (a config
        # reload recreates the object). Both call sites pass a non-None car
        # (`_default_generic_car` is always set in __init__).
        return car is self._default_generic_car or car.name == self._default_generic_car.name

    def attach_car(self, car, time: datetime):

        if self.car is not None:
            if self.car is car:
                return
            self.detach_car()

        # QS-379 N1/S4: a genuine swap of one *real* car for a *different* real car
        # starts a fresh charge session — do not inherit the previous car's zero-power
        # latch, which would show a NO_POWER card naming nobody relevant and mask the new
        # car's own stuck start. Compare by car *name*, not object identity: a config
        # reload recreates the `QSCar` so `is` would treat the same car as a swap. And
        # ignore transitions to/from the per-charger default generic car (the fallback
        # when no real car is identified yet) — a generic->real identification after
        # plug-in, or a real car dropping to the generic fallback and coming back, is not
        # a real identity change and must keep the latch. Re-attaching the same real car
        # (allocation churn, which goes through detach_car/attach_car without a reset)
        # also keeps the latch, so a genuine stuck start is not re-notified.
        prev = self._last_attached_car
        if (
            prev is not None
            and not self._is_generic_car(prev)
            and not self._is_generic_car(car)
            and prev.name != car.name
        ):
            self.possible_charge_error_start_time = None
            # Give the new car its own zero-power window rather than inheriting the old
            # car's reference (which could be > a window old and alert on the first cycle).
            if (
                self._inner_expected_charge_state is not None
                and self._expected_charge_state.last_ping_time_success is not None
            ):
                self._expected_charge_state.last_ping_time_success = time

        self.car = car

        # reset dampening to conf values, and some states
        car.reset(keep_commands=True)

        if car.calendar is None:
            car.calendar = self.calendar

        self.update_power_steps()
        self.car_attach_time = time
        # a car is only attached to a plugged charger (R3-2, see `_seen_plugged`)
        self._seen_plugged = True

        car.charger = self

        self._restore_boot_attached_car_best_score(car, time)

        if self.home:
            self.home.force_next_person_allocation_compute_and_set()

    def _restore_boot_attached_car_best_score(self, car: QSCar, time: datetime) -> None:
        """QS-416: restore the persisted floor when the SAME car re-attaches after a restart.

        A non-matching car (e.g. the generic car attaching first) consumes nothing.
        Refused only on positive proof of an unplug (`_car_unplugged_since`: an
        "on" -> "off" transition of the car plug sensor since `saved_at`). A stale
        "off" re-polled after the boot, `unavailable` / `unknown` / no state at all
        restore — a cloud integration restarting always leaves such holes.
        """
        boot = self._boot_attached_car_best_score
        if boot is None:
            return
        car_name, best_score, saved_at, plug_at_save = boot
        if car_name != car.name:
            return
        self._boot_attached_car_best_score = None

        if saved_at > time:
            # clock behind saved_at (host without RTC before the NTP sync): no "off"
            # since saved_at could ever be seen, so the guard cannot be trusted
            _LOGGER.info(
                "attach_car: %s on %s: persisted score floor NOT restored, saved at %s in the future of %s",
                car.name,
                self.name,
                saved_at,
                time,
            )
            return

        unplugged_at = self._car_unplugged_since(car, saved_at, time, plug_at_save)
        if unplugged_at is not None:
            _LOGGER.info(
                "attach_car: %s on %s: persisted score floor NOT restored, car unplugged at %s",
                car.name,
                self.name,
                unplugged_at,
            )
            return

        self._attached_car_best_score = best_score
        _LOGGER.info(
            "attach_car: %s on %s: persisted score floor %s restored (saved at %s)",
            car.name,
            self.name,
            best_score,
            saved_at,
        )

    @staticmethod
    def _car_unplugged_since(car: QSCar, since: datetime, time: datetime, plug_at_save: str | None) -> datetime | None:
        """QS-416: time of an unplug of the car proven in [since, time], else None.

        The proof is a TRANSITION (review fix #03 R3-1): a valid "off" sample at or
        after `since` whose previous valid reading is "on". A bare "off" proves
        nothing: every probed entity is re-polled and re-stamped with the poll time
        (boot included), so a sensor stuck at "off" before the save — the ID.buzz
        reports "off" while plugged — gets a fresh "off" sample after the restart.

        The previous valid reading of the first sample after `since` is
        `plug_at_save` (the reading persisted with the save) when known, else the
        last valid sample before `since` in the history. An "off" with no earlier
        valid reading at all (recorder history not loaded yet, nothing saved) is no
        proof; the check runs at every boot-window decision, so a real unplug is
        still seen once the history loads. Holes (`unavailable` / `unknown`) are
        skipped, never a proof; no sensor proves nothing. `since > time` (clock
        behind the save) is an empty window: nothing can be seen.
        """
        if car.car_plugged is None or since > time:
            return None
        samples = [
            (state_time, state)
            for state_time, state, _attr in car.get_state_history_data(car.car_plugged, None, to_ts=time)
            if state_time is not None
        ]
        before = [state for state_time, state in samples if state_time < since]
        previous = plug_at_save if plug_at_save is not None else (before[-1] if before else None)
        for state_time, state in samples:
            if state_time < since:
                continue
            if state == STATE_OFF and previous == STATE_ON:
                return state_time
            previous = state
        return None

    def detach_car(self):
        if self.car is not None:
            # QS-352: every "car leaves the charger" exit funnels through detach_car
            # (incl. the user car-select handler `user_set_selected_car_by_name`, which
            # detaches synchronously while the constraints are still live). Clear a
            # person-derived leaked next-charge target here, before the car reference is
            # dropped. A guaranteed no-op on the unplug / "no car" cycle exits (their
            # `reset()` wipes `_constraints` before reaching here), which keep their own
            # explicit pre-reset clears.
            self._clear_leaked_person_target_if_needed()
            # QS-346: remember the car we are detaching so the plug-state rescue can
            # still consult its sensor. Recorded unconditionally here (never blindly
            # from a `self.car is None` entry, which would overwrite the memory with
            # None and re-open the trap); the cross-charger discriminator is applied at
            # use-time in `_check_plugged_val`, not here.
            self._last_attached_car = self.car
            self.car.clear_inferred_flags()
            self.car.charger = None

        self.car = None
        self._power_steps = []
        self.car_attach_time = None
        self._attached_car_best_score = None
        # NO log-state wipe here, deliberately. `detach_car()` is on the churn path
        # itself, so wiping dropped the key on every allocation change and made the
        # throttle a no-op. It is also redundant: every key is car-qualified or carries
        # the car name as its value, so none can name a stale car. Do not reintroduce a
        # "session boundary" wipe here or in `reset()` — neither can distinguish churn
        # from a boundary, and the attach INFO plus the unplug WARNING already anchor
        # sessions.

    # update in place the power steps
    def update_power_steps(self):
        if self.car:
            if self.can_do_3_to_1_phase_switch():
                power_steps_3p, min_charge, max_charge = self.car.get_charge_power_per_phase_A(True)
                power_steps_1p, min_charge_1p, max_charge_1p = self.car.get_charge_power_per_phase_A(False)
                s = set(power_steps_3p[max(min_charge, self.min_charge) : min(self.max_charge, max_charge) + 1])
                s.update(power_steps_1p[max(min_charge_1p, self.min_charge) : min(self.max_charge, max_charge_1p) + 1])
            else:
                power_steps, min_charge, max_charge = self.car.get_charge_power_per_phase_A(self.physical_3p)
                s = set(power_steps[max(min_charge, self.min_charge) : min(self.max_charge, max_charge) + 1])

            if 0 in s:
                s.remove(0)

            power_steps = sorted(s)

            _LOGGER.info("update_power_steps: %s %s %s/%s", self.car.name, power_steps, min_charge, max_charge)
            steps = []

            for power in power_steps:
                steps.append(copy_command(CMD_AUTO_FROM_CONSIGN, power_consign=power))

            self._power_steps = steps

            for ct in self._constraints:
                if isinstance(ct, MultiStepsPowerLoadConstraint):
                    ct.update_power_steps(steps)

    def get_min_max_power(self) -> (float, float):
        if self._power_steps is None or len(self._power_steps) == 0 or self.car is None:
            return 0.0, 0.0

        return self._power_steps[0].power_consign, self._power_steps[-1].power_consign

    async def stop_charge(self, time: datetime):

        self._expected_charge_state.register_launch(value=False, time=time)
        charge_state = self.is_charge_enabled(time)

        if charge_state or charge_state is None:
            _LOGGER.info("STOP CHARGE LAUNCHED")
            try:
                await self.low_level_stop_charge(time)
            except Exception as e:
                _LOGGER.warning("stop_charge EXCEPTION %s", e, exc_info=True, stack_info=True)

    async def start_charge(self, time: datetime):
        self._expected_charge_state.register_launch(value=True, time=time)
        charge_state = self.is_charge_disabled(time)
        if charge_state or charge_state is None:
            _LOGGER.info("START CHARGE LAUNCHED")
            try:
                await self.low_level_start_charge(time)
            except Exception as e:
                _LOGGER.warning("start_charge EXCEPTION %s", e, exc_info=True, stack_info=True)

    def _check_charger_status(
        self, status_vals: list[str], time: datetime, for_duration: float | None = None, invert_prob=False
    ) -> bool | None:

        if not status_vals or self.charger_status_sensor is None:
            return None

        if for_duration is None or for_duration == 0:
            for_duration = None

        if for_duration is not None:
            contiguous_status = self.get_last_state_value_duration(
                self.charger_status_sensor,
                states_vals=status_vals,
                num_seconds_before=8 * for_duration,
                time=time,
                invert_val_probe=invert_prob,
            )[0]
            if contiguous_status is None:
                return None
            else:
                return contiguous_status >= for_duration and contiguous_status > 0

        else:
            latest_charger_valid_state = self.get_sensor_latest_possible_valid_value(
                self.charger_status_sensor, time=time
            )

            if latest_charger_valid_state is not None:
                if invert_prob is False:
                    return latest_charger_valid_state in status_vals
                else:
                    return latest_charger_valid_state not in status_vals
            else:
                return None

    def get_continuous_plug_duration(self, time: datetime) -> float | None:

        return self.get_last_state_value_duration(
            self._internal_fake_is_plugged_id, states_vals=[QSChargerStates.PLUGGED], num_seconds_before=None, time=time
        )[0]

    def _check_plugged_val(self, time: datetime, for_duration: float | None = None, check_for_val=True) -> bool | None:

        if check_for_val:
            ok_value = QSChargerStates.PLUGGED
            not_ok_value = QSChargerStates.UN_PLUGGED
        else:
            ok_value = QSChargerStates.UN_PLUGGED
            not_ok_value = QSChargerStates.PLUGGED

        if for_duration is None or for_duration <= 0.0:
            for_duration = None

        if for_duration is None:
            latest_charger_valid_state = self.get_sensor_latest_possible_valid_value(
                self._internal_fake_is_plugged_id, time=time
            )
            if latest_charger_valid_state is None:
                res = None
            else:
                res = latest_charger_valid_state == ok_value
        else:
            contiguous_status = self.get_last_state_value_duration(
                self._internal_fake_is_plugged_id,
                states_vals=[QSChargerStates.PLUGGED],
                num_seconds_before=8 * for_duration,
                time=time,
                invert_val_probe=not check_for_val,
            )[0]
            if contiguous_status is None:
                res = None
            else:
                res = contiguous_status >= for_duration

        # QS-346: fall back to a remembered car when none is currently attached, so a
        # faulted charger whose own plug probe is blind can still answer via the car's
        # own plug sensor. The memory is only trusted while the car is not homed to
        # another charger (`charger is None` — a genuinely detached car vs one re-homed
        # to charger B), which keeps the rescue from leaking across chargers.
        rescue_car = self.car or (
            self._last_attached_car
            if self._last_attached_car is not None and self._last_attached_car.charger is None
            else None
        )
        if res is None and rescue_car:
            latest_charger_valid_state = self.get_sensor_latest_possible_valid_value(
                self._internal_fake_is_plugged_id, time=time
            )

            if latest_charger_valid_state is None:
                res = None
            else:
                # only check car if we are very sure of the charger state
                res_car = rescue_car.is_car_plugged(time, for_duration)
                if res_car is not None:
                    if res_car is check_for_val and latest_charger_valid_state == ok_value:
                        res = True
                    if res_car is not check_for_val and latest_charger_valid_state == not_ok_value:
                        res = False

        return res

    def is_plugged(self, time: datetime, for_duration: float | None = None) -> bool | None:
        return self._check_plugged_val(time, for_duration, check_for_val=True)

    def is_optimistic_plugged(self, time: datetime) -> bool | None:
        is_plugged = self.is_plugged(time=time)
        if is_plugged is None:
            is_plugged = self.is_plugged(time, for_duration=CHARGER_CHECK_STATE_WINDOW_S)

        return is_plugged

    def is_not_plugged(self, time: datetime, for_duration: float | None = None) -> bool | None:
        return self._check_plugged_val(time, for_duration, check_for_val=False)

    def is_charger_plugged_now(self, time: datetime) -> tuple[bool | None, datetime]:

        if self.charger_status_sensor:
            state_wallbox = self.hass.states.get(self.charger_status_sensor)
            if state_wallbox is None or state_wallbox.state in self._unknown_state_vals:
                # if other are not available, we can't know if the charger is plugged at all
                if state_wallbox is not None:
                    state_time: datetime = state_wallbox.last_updated
                else:
                    state_time = time
                return None, state_time

            plugged_state_vals = self.get_car_plugged_in_status_vals()
            if plugged_state_vals:
                state_time: datetime = state_wallbox.last_updated
                if state_wallbox.state in plugged_state_vals:
                    return True, state_time
                else:
                    return False, state_time

        return self.low_level_plug_check_now(time)

    def check_charge_state(self, time: datetime, for_duration: float | None = None, check_for_val=True) -> bool | None:

        result = not check_for_val

        res_plug = self.is_optimistic_plugged(time=time)

        if res_plug is None:
            result = None
        elif res_plug:
            status_vals = self.get_car_charge_enabled_status_vals()

            result = self._check_charger_status(status_vals, time, for_duration, invert_prob=not check_for_val)

            if result is not None:
                return result

            if self.charger_status_sensor:
                state_wallbox = self.hass.states.get(self.charger_status_sensor)
                if state_wallbox is None or state_wallbox.state in self._unknown_state_vals:
                    return None

            result = self.low_level_charge_check_now(time)

            if result is not None and check_for_val is False:
                result = not result

        return result

    def is_charger_unavailable(self, time: datetime, for_duration: float | None = None) -> bool | None:

        if self.charger_status_sensor is not None:
            state_wallbox = self.hass.states.get(self.charger_status_sensor)
            if state_wallbox is None or state_wallbox.state == STATE_UNAVAILABLE:
                return True

        return False

    def is_charge_enabled(self, time: datetime, for_duration: float | None = None) -> bool | None:
        return self.check_charge_state(time, for_duration, check_for_val=True)

    def is_charge_disabled(self, time: datetime, for_duration: float | None = None) -> bool | None:
        return self.check_charge_state(time, for_duration, check_for_val=False)

    def _secondary_power_transform(self, value: float, state_attr: dict) -> tuple[float, dict]:
        """Zero out reported power when the charger is not actually charging."""
        if self.is_charge_enabled(datetime.now(tz=pytz.UTC)) is False:
            return 0.0, state_attr
        return value, state_attr

    def is_car_stopped_asking_current(
        self, time: datetime, for_duration: float = CHARGER_STOP_CAR_ASKING_FOR_CURRENT_TO_STOP_S
    ) -> bool | None:
        """Whether the plugged car itself stopped asking for current for `for_duration` s.

        A "car refuses" charger status over the window decides first. Without a status (or
        without status history) the fallback "charge enabled + zero power" is consulted only
        when Quiet Solar has offered current without interruption for the whole window
        (QS-538): right after a resume following a Quiet Solar pause, the zero average power
        is the pause, not the car.
        """
        result = False
        if self.is_plugged(time=time, for_duration=CHARGER_CHECK_STATE_WINDOW_S) or self.is_plugged(time=time):
            result = None

            charging_current = self.get_charging_current()
            if charging_current is None:
                self.log_info_on_change(
                    f"stopped_asking_current:{for_duration}",
                    "no_charging_current",
                    time,
                    "is_car_stopped_asking_current: %s unknown because charging_current None",
                    self.name,
                )
                return None

            # check that in fact the car could receive something...if not it may be waiting for power but cant get it
            if charging_current < self.min_charge:
                self.log_info_on_change(
                    f"stopped_asking_current:{for_duration}",
                    "low_charging_current",
                    time,
                    "is_car_stopped_asking_current: %s unknown because charging_current %s < %s",
                    self.name,
                    charging_current,
                    self.min_charge,
                )
                return None

            status_vals = self.get_car_stopped_asking_current_status_vals()

            if status_vals and len(status_vals) > 0:
                result = self._check_charger_status(status_vals, time, for_duration)
                if result:
                    self.log_info_on_change(
                        f"stopped_asking_current:{for_duration}",
                        "status",
                        time,
                        "is_car_stopped_asking_current: %s because charger state in %s for %s seconds",
                        self.name,
                        status_vals,
                        for_duration,
                    )

            if result is None and self._is_charge_offered_for(time, for_duration):
                if self.is_charge_enabled(time=time, for_duration=for_duration):
                    result = self.is_charging_power_zero(time=time, for_duration=for_duration)
                    if result:
                        self.log_info_on_change(
                            f"stopped_asking_current:{for_duration}",
                            "zero_power",
                            time,
                            "is_car_stopped_asking_current: %s because charging power is zero for %s seconds",
                            self.name,
                            for_duration,
                        )

        return result

    def is_charging_power_zero(self, time: datetime, for_duration: float) -> bool | None:
        """Check if charging power is zero, preferring group sensor when eligible."""
        if self._can_use_group_power_sensor():
            father_is_zero = self.is_charger_group_power_zero(time=time, for_duration=for_duration)
            if father_is_zero is True:
                return True
            if father_is_zero is False:
                if not self._other_group_charger_charged_in_window(time - timedelta(seconds=for_duration), time):
                    return False

        val = self.get_average_power(for_duration, time, use_fallback_command=False)
        if val is not None:
            return self.dampening_power_value_for_car_consumption(val) == 0.0

        return None

    async def set_max_charging_current(
        self, current, time: datetime, for_default_when_unplugged=False, force=False, blocking=False
    ) -> bool:

        if not self.can_set_amps_when_not_charging():
            is_charging = self.is_charge_enabled(time)
            if not is_charging:
                _LOGGER.info(
                    f"set_max_charging_current: BLOCKED {current}A "
                    f"(charger not actively charging, can_set_amps_when_not_charging=False)"
                )
                return False

        has_done_change = False
        if for_default_when_unplugged is False:
            self._expected_amperage.register_launch(value=current, time=time)

        if force or self.get_max_charging_amp_per_phase() != current:
            has_done_change = await self.low_level_set_max_charging_current(current, time, blocking)

        return has_done_change

    async def set_charging_current(self, current, time: datetime, force=False, blocking=False) -> bool:
        # By design, amps changes are NOT counted with `register_launch`: `_expected_amperage`
        # never runs out of retries, and the set-point is re-sent on every ensure cycle while
        # it differs. A set-point change does not wear the charger, unlike an on/off cycle or
        # a phase switch, whose commands are capped (see QS-381).

        if not self.can_set_amps_when_not_charging():
            is_charging = self.is_charge_enabled(time)
            if not is_charging:
                _LOGGER.info(
                    f"set_charging_current: BLOCKED {current}A "
                    f"(charger not actively charging, can_set_amps_when_not_charging=False)"
                )
                return False

        has_done_change = False

        if force or self.get_charging_current() != current:
            has_done_change = await self.low_level_set_charging_current(current, time, blocking)

        return has_done_change

    def can_do_3_to_1_phase_switch(self):
        if self.charger_three_to_one_phase_switch and self.physical_3p:
            return True
        return False

    def can_reboot(self):
        if self.charger_reboot_button:
            return True
        return False

    async def set_charging_num_phases(self, num_phases: int, time: datetime, for_default_when_unplugged=False) -> bool:

        has_done_change = False
        if self.can_do_3_to_1_phase_switch() and self.physical_3p:
            if for_default_when_unplugged is False:
                self._expected_num_active_phases.register_launch(value=num_phases, time=time)

            if self.current_num_phases != num_phases:
                has_done_change = await self.low_level_set_charging_num_phases(num_phases, time)

                if for_default_when_unplugged is False and self.do_reboot_on_phase_switch and has_done_change:
                    is_plugged = self.is_optimistic_plugged(time=time)

                    if is_plugged is True:
                        # we will need a restart of the charger to take the new phase switch into account
                        # we need to launch the rebbot only when the _expected_num_active_phases is met
                        self._expected_num_active_phases.register_success_cb(self.reboot, None)
        else:
            # success, direct
            if for_default_when_unplugged is False:
                self._expected_num_active_phases.register_launch(value=self.physical_num_phases, time=time)
                await self._expected_num_active_phases.success(time=time)
            has_done_change = True

        return has_done_change

    async def reboot(self, time: datetime):
        if self.can_reboot():
            self._asked_for_reboot_at_time = time
            _LOGGER.warning("reboot: %s", self.name)
            await self.low_level_reboot(time)

    def _is_reboot_wait_expired(self, time: datetime) -> bool:
        # QS-381: a requested reboot is waited for at most CHARGER_REBOOT_WAIT_TIMEOUT_S.
        return (
            self._asked_for_reboot_at_time is not None
            and (time - self._asked_for_reboot_at_time).total_seconds() >= CHARGER_REBOOT_WAIT_TIMEOUT_S
        )

    def _give_up_reboot_wait(self, time: datetime) -> None:
        waited_s = None
        if self._asked_for_reboot_at_time is not None:
            waited_s = (time - self._asked_for_reboot_at_time).total_seconds()
        _LOGGER.warning(
            "%s: reboot asked at %s never happened, giving up the wait (waited %ss)",
            self.name,
            self._asked_for_reboot_at_time,
            waited_s,
        )
        self._asked_for_reboot_at_time = None

    def probe_for_possible_needed_reboot(self, time):
        if self.can_reboot() is False:
            return False
        # for now no clear way of defining when a reboot is needed
        return False

    async def check_if_reboot_happened(self, from_time: datetime, to_time: datetime) -> bool:

        if self.can_reboot() is False:
            return True

        reboot_duration_s = (to_time - from_time).total_seconds()

        if reboot_duration_s <= self.minimum_reboot_duration_s:
            return False

        status_vals = self.get_car_status_rebooting_vals()
        if self.charger_status_sensor_unfiltered is not None and status_vals is not None and len(status_vals) > 0:
            contiguous_status = self.get_last_state_value_duration(
                self.charger_status_sensor_unfiltered,
                states_vals=status_vals,
                num_seconds_before=reboot_duration_s,
                time=to_time,
                invert_val_probe=False,
                count_only_duration=True,
            )[0]
            if contiguous_status is None or contiguous_status < 2 * CHARGER_STATE_REFRESH_INTERVAL_S:
                return False
            else:
                # long enough recognition of a state associated with a reboot, now check that we are no more in this state
                no_reboot_time = self.get_last_state_value_duration(
                    self.charger_status_sensor_unfiltered,
                    states_vals=status_vals,
                    num_seconds_before=reboot_duration_s,
                    time=to_time,
                    invert_val_probe=True,
                )[0]
                if no_reboot_time is not None and no_reboot_time > 2 * CHARGER_STATE_REFRESH_INTERVAL_S:
                    return True

        return True

    def _is_state_set(self, time: datetime) -> bool:
        return (
            self._expected_amperage.value is not None
            and self._expected_charge_state.value is not None
            and self._expected_num_active_phases.value is not None
        )

    def is_start_stuck(self, time: datetime) -> bool:
        # QS-376: the charger wants to charge, is not charging, and its start retries
        # are exhausted: nothing will change until its target is re-armed.
        return (
            not self.is_in_state_reset()
            and self._expected_charge_state.value is True
            and self.is_charge_enabled(time) is not True
            and not self._expected_charge_state.can_launch()
        )

    def is_charger_faulted(self, time: datetime) -> bool:

        contiguous_status = self.get_last_state_value_duration(
            self.charger_status_sensor_unfiltered,
            states_vals=self._unknown_state_vals,
            num_seconds_before=2 * CHARGER_STATE_REFRESH_INTERVAL_S,
            time=time,
            count_only_duration=True,
        )[0]
        if contiguous_status is None:
            return False

        return contiguous_status > 0

    def _charger_fault_message(self, time: datetime, status: str | float | None, car: QSCar | None) -> str:
        if car is not None:
            return (
                f"{self.name} is in error ({status}) and cannot charge. "
                f"Please go unplug and replug {car.name} on {self.name}."
            )
        return f"{self.name} is in error ({status}) and cannot charge. Please check the charger."

    async def _update_charger_fault_state(self, time: datetime) -> None:
        # QS-346 fault state machine, extracted (QS-379 S2) so the per-cycle fault
        # bookkeeping is testable in isolation. Plain per-cycle state machine (NOT a
        # rising-edge fire): set `_charger_fault_since` on the first faulted cycle,
        # clear both fields the moment the fault clears, and notify exactly once the
        # fault has held continuously for CHARGER_FAULT_NOTIFY_DEBOUNCE_S.
        if not self.is_charger_faulted(time):
            if self._charger_fault_since is not None and self._fault_held_for_debounce(time):
                # QS-379 S2: the fault just cleared this cycle — remember when, so the
                # zero-power check grants the restarted charger its own window. Only a
                # *real* fault (held at least the notify debounce) grants the grace; a
                # sub-debounce status blip (an `unavailable`/`unknown` flap on reload or a
                # flaky status entity) must NOT keep refreshing the grace, or a genuinely
                # stuck charger with a flaky sensor would never get its zero-power alert.
                self._charger_fault_cleared_at = time
            self._charger_fault_since = None
            self._charger_fault_notified = False
        elif self._charger_fault_since is None:
            self._charger_fault_since = time
        elif (
            not self._charger_fault_notified
            and (time - self._charger_fault_since).total_seconds() >= CHARGER_FAULT_NOTIFY_DEBOUNCE_S
        ):
            await self._notify_charger_fault(time)
            self._charger_fault_notified = True

    def _fault_held_for_debounce(self, time: datetime) -> bool:
        # QS-379 S2: True once the current fault episode has lasted at least the notify
        # debounce — i.e. a "real" fault rather than a one-cycle status blip. Equivalent
        # to "the QS-346 alert was (or is about to be) sent". Used both to gate the
        # recovery grace and the skip branch so sub-debounce blips do not interfere with
        # the zero-power alert.
        if self._charger_fault_since is None:
            return False
        return (
            self._charger_fault_notified
            or (time - self._charger_fault_since).total_seconds() >= CHARGER_FAULT_NOTIFY_DEBOUNCE_S
        )

    def _was_faulted_within_power_window(self, time: datetime) -> bool:
        # QS-379 S2: True while the charger is in a *real* fault (held at least the notify
        # debounce) or a real fault cleared less than a re-check window ago. The zero-power
        # check uses this to skip-and-re-arm so a just-recovered charger is not flagged for
        # zero power before it has had its own full window to start delivering (the callback
        # is gated off during the fault, so `last_ping_time_success` is frozen and would
        # otherwise already be stale). Sub-debounce status blips are ignored here, so a
        # stuck charger with a flaky status entity is still alerted on schedule (S2).
        if self._fault_held_for_debounce(time):
            return True
        if (
            self._charger_fault_cleared_at is not None
            and (time - self._charger_fault_cleared_at).total_seconds() <= CHARGER_CHECK_REAL_POWER_WINDOW_S
        ):
            return True
        return False

    def _update_no_power_episode(self, time: datetime) -> None:
        # QS-379 S1: define the end of a zero-power episode so the latch
        # (`possible_charge_error_start_time`) does not outlive the stuck start. While
        # QS wants charge (target True) the episode is live; once QS has not wanted
        # charge for CHARGER_NO_POWER_EPISODE_END_S the stuck start is over — clear the
        # latch so the car card recovers and a genuine later stuck start in the same
        # plug session can notify again.
        #
        # QS-379 M1: called every cycle from `check_load_activity_and_constraints`
        # (which `update_loads_constraints` runs regardless of `is_load_active` or
        # whether the SOC callback fires), so the clock still advances once the
        # constraint ends / is met (the target leaves True) — the SOC-callback path
        # only ran while the constraint was unmet and the load active, which let the
        # latch live until unplug. A fault does NOT advance the clock (it need not flip
        # the target False); the FAULTED card just outranks NO_POWER for display. A
        # missing command object (post `_reset_state_machine` / OCPP comm-error) counts
        # as "not wanting charge" rather than pausing the clock.
        wants_charge = self._inner_expected_charge_state is not None and self._expected_charge_state.value is True
        if wants_charge or self.possible_charge_error_start_time is None:
            # Wanting charge keeps the episode live; with nothing latched there is no
            # episode to end. In both cases clear the clock (QS-379 S5) so a stale
            # "not wanting since" timestamp cannot clear a future fresh latch on its
            # very first not-wanted observation.
            self._no_charge_wanted_since = None
            return
        if self._no_charge_wanted_since is None:
            self._no_charge_wanted_since = time
        elif (time - self._no_charge_wanted_since).total_seconds() > CHARGER_NO_POWER_EPISODE_END_S:
            # Episode over: drop the latch and stop re-writing the clock every cycle
            # (QS-379 S5 "clear once"; the `possible_charge_error_start_time is None`
            # guard above now short-circuits until a fresh latch is set).
            self.possible_charge_error_start_time = None
            self._no_charge_wanted_since = None

    async def _on_charger_fault_cycle(self, time: datetime) -> None:
        # QS-376: per-cycle hook run right after the QS-346 fault machine, for automatic
        # remedies of a charger-specific fault. No-op by default.
        return

    async def _notify_charger_fault(self, time: datetime) -> None:
        # QS-346: alert both the attached car's person (via the charger override, which
        # is silently dropped when no person is resolvable) AND the whole household
        # (guaranteed channel). The raw status is always non-None here: reaching this
        # point requires the fault to have held for the debounce, so the unfiltered
        # probe carries the fault value.
        status = self.get_sensor_latest_possible_valid_value(self.charger_status_sensor_unfiltered, time=time)
        # QS-346: trust a remembered car ONLY while it is genuinely detached
        # (`charger is None`) — the same discriminator `_check_plugged_val` applies. A
        # car re-homed to charger B is charging elsewhere and must never be named in
        # (or routed as the recipient of) charger A's fault alert. Computed once and
        # reused for both the message text and recipient routing.
        car = self.car or (
            self._last_attached_car
            if self._last_attached_car is not None and self._last_attached_car.charger is None
            else None
        )
        message = self._charger_fault_message(time, status, car)

        # QS-346: isolate the two channels. If either raises, the other must still run
        # and the method must return normally so the caller latches `_charger_fault_notified`
        # — otherwise the exception propagates and every later cycle replays the same
        # fault episode. Each channel logs-and-continues. The trusted `car` is passed to
        # recipient selection so the remembered car's person is reachable when
        # `self.car is None`.
        try:
            await self.on_device_state_change(time, DEVICE_STATUS_CHANGE_ERROR, message=message, car=car)
        except Exception:
            _LOGGER.error("Error sending charger-fault override notification for %s", self.name, exc_info=True)
        try:
            await self.home.async_notify_all_mobile_apps("Charger error — action needed", message)
        except Exception:
            _LOGGER.error("Error broadcasting charger-fault notification for %s", self.name, exc_info=True)

    def is_load_active(self, time: datetime) -> bool:
        # QS-346: a faulted charger is a human-fix problem, not a solver participant.
        # Reporting it inactive keeps it out of `active_loads` (so the solver stops
        # updating its constraint) while leaving the car and constraint attached, which
        # is what keeps the pair visible and red. On recovery the base predicate resumes.
        if self.is_charger_faulted(time):
            return False
        return super().is_load_active(time)

    def get_charge_type(self, return_charge_errors=True) -> tuple[str, None | LoadConstraint]:

        # set time as now
        time = datetime.now(pytz.UTC)

        if return_charge_errors:
            if self.is_charger_faulted(time):
                return CAR_CHARGE_TYPE_FAULTED, None

            if self.possible_charge_error_start_time is not None:
                return CAR_CHARGE_NO_POWER_ERROR, None

            if self.car is None:
                return CAR_CHARGE_TYPE_NOT_PLUGGED, None

        type = CAR_CHARGE_TYPE_NOT_CHARGING

        constraints: list[LoadConstraint] = self._constraints

        ct_ret = None

        for ct in constraints:
            if ct.is_constraint_active_for_time_period(time):
                if ct.as_fast_as_possible:
                    if (
                        ct.load_info
                        and ct.load_info.get(CONSTRAINT_ORIGINATOR_KEY) == CONSTRAINT_ORIGINATOR_USER_OVERRIDE
                    ):
                        type = CAR_CHARGE_TYPE_MANUAL_AS_FAST_AS_POSSIBLE
                    else:
                        type = CAR_CHARGE_TYPE_AS_FAST_AS_POSSIBLE
                else:
                    if ct.end_of_constraint < DATETIME_MAX_UTC:
                        if ct.load_info and CONSTRAINT_FORECASTED_PERSON_KEY in ct.load_info:
                            type = CAR_CHARGE_TYPE_PERSON_AUTOMATED
                        elif (
                            ct.load_info and ct.load_info.get(CONSTRAINT_ORIGINATOR_KEY) == CONSTRAINT_ORIGINATOR_AGENDA
                        ):
                            type = CAR_CHARGE_TYPE_CALENDAR
                        else:
                            type = CAR_CHARGE_TYPE_MANUAL
                    elif self.compute_is_before_battery(ct, time):
                        type = CAR_CHARGE_TYPE_SOLAR_PRIORITY_BEFORE_BATTERY
                    else:
                        type = CAR_CHARGE_TYPE_SOLAR_AFTER_BATTERY
                ct_ret = ct
                break

            elif ct.is_constraint_met(time=time):
                type = CAR_CHARGE_TYPE_TARGET_MET
                ct_ret = ct

        return type, ct_ret

    async def ensure_correct_state(
        self, time: datetime, probe_only: bool = False
    ) -> tuple[bool | None, bool, datetime | None]:

        await self._do_update_charger_state(time)

        if self.is_charger_unavailable(time=time):
            _LOGGER.info("ensure_correct_state: %s not available", self.name)
            # QS-538: an unavailable charger interrupts the offer of current
            self._charge_offered_since = None
            # return None in ths particular case as nothing frm this charger will be actionable
            return None, False, None

        if self.car is None or self.is_not_plugged(time=time, for_duration=CHARGER_CHECK_STATE_WINDOW_S):
            # if we reset here it will remove the current constraint list from the load!!!!
            _LOGGER.info("ensure_correct_state: %s no car or not plugged", self.name)
            return True, False, None

        if self.is_not_plugged(time=time):
            # could be a "short" unplug
            _LOGGER.info("ensure_correct_state:%s short unplug", self.name)
            return False, False, None  # we don't know if final

        if self.running_command is not None:
            _LOGGER.info("ensure_correct_state:%s running command %s", self.name, self.running_command)
            return False, False, None

        handled = self._probe_and_enforce_stopped_charge_command_state(
            time, command=self.current_command, probe_only=probe_only
        )
        return await self._ensure_correct_state(time, probe_only), handled, self._verified_correct_state_time

    def _track_unknown_charge_state(self, time: datetime) -> None:
        """End the offer of current when the charge state stays unknown too long (QS-538).

        Unknown for `CHARGER_OFFER_MAX_UNKNOWN_STATE_S` over consecutive reads is an
        outage, not a blip. A stretch without any read (a command in progress, a short
        unplug) is not counted as unknown time: the clock restarts after it.
        """
        last_read_at = self._charge_state_last_read_at
        self._charge_state_last_read_at = time
        if self.is_charge_enabled(time) is not None:
            self._charge_state_unknown_since = None
        elif (
            self._charge_state_unknown_since is None
            or last_read_at is None
            or (time - last_read_at).total_seconds() > CHARGER_OFFER_MAX_UNKNOWN_STATE_S
        ):
            self._charge_state_unknown_since = time
        elif (time - self._charge_state_unknown_since).total_seconds() >= CHARGER_OFFER_MAX_UNKNOWN_STATE_S:
            self._charge_offered_since = None

    async def _ensure_correct_state(self, time, probe_only: bool = False) -> bool:

        one_bad = False

        # QS-538: first, so that a state reset, a reboot wait or a phase mismatch (an outage
        # can blank the phase switch too) does not hide an unknown charge state
        self._track_unknown_charge_state(time)

        if self.is_in_state_reset():
            _LOGGER.info("Ensure State:%s no correct expected state", self.name)
            one_bad = True

        if one_bad is False:
            if self._asked_for_reboot_at_time is not None:
                # QS-538: a reboot interrupts the offer of current
                self._charge_offered_since = None
                is_reboot_done = await self.check_if_reboot_happened(
                    from_time=self._asked_for_reboot_at_time, to_time=time
                )
                if is_reboot_done:
                    _LOGGER.info("Ensure State:%s reboot asked and now restart happened", self.name)
                    self._asked_for_reboot_at_time = None
                elif self._is_reboot_wait_expired(time):
                    # QS-381: go on as if it had happened (the done branch only clears it too)
                    self._give_up_reboot_wait(time)
                else:
                    _LOGGER.info("Ensure State:%s reboot asked but still not happened", self.name)
                    one_bad = True

        if one_bad is False:
            current_active_phases = self.current_num_phases
            if self._phases_adopted_at is not None and not self._is_phase_adoption_live(time):
                # QS-381 fix #03: the adoption window has expired. Drop the marker so that
                # "a phase adoption is live" (read by apply_budgets' replay-drop guard) is
                # literally true only while the follow window is open.
                self._phases_adopted_at = None
            if current_active_phases != self._expected_num_active_phases.value:
                await self.update_data_request(time=time)

                one_bad = True
                # check first if amperage setting is ok
                if probe_only is False:
                    if self._has_real_phase_reading() and self._is_phase_adoption_live(time):
                        # QS-381: the phase switch finally flipped after we already adopted the
                        # observed count. This is not a new budget request (a genuine one clears
                        # _phases_adopted_at, see set_expected_num_active_phases), so follow the
                        # observed value instead of re-driving the switch back. The marker is NOT
                        # refreshed here: the follow window counts from the original adoption, so a
                        # flapping switch cannot keep it open forever (it would block the group one
                        # cycle per flap).
                        # fix #03: _has_real_phase_reading() gates ONLY this follow branch. A
                        # phantom reading (missing/unknown/unavailable switch reads 3) is never
                        # *followed* here, but it still falls through to the launch / adoption path
                        # below, so a permanently unavailable switch is adopted in bounded time
                        # (like a real `off`) rather than blocking the group forever.
                        _LOGGER.info(
                            "Ensure State:%s phase switch changed to %s phases after adoption: "
                            "following the observed count (was %s)",
                            self.name,
                            current_active_phases,
                            self._expected_num_active_phases.value,
                        )
                        await self._follow_observed_num_phases(current_active_phases, time)
                    elif self._expected_num_active_phases.is_ok_to_launch(
                        value=self._expected_num_active_phases.value, time=time
                    ):
                        _LOGGER.info(
                            f"Ensure State:{self.name} num_phases {current_active_phases} expected {self._expected_num_active_phases.value}"
                        )
                        await self.set_charging_num_phases(num_phases=self._expected_num_active_phases.value, time=time)
                    elif (
                        not self._expected_num_active_phases.can_launch()
                        and self._expected_num_active_phases.last_time_set is not None
                        and (time - self._expected_num_active_phases.last_time_set).total_seconds()
                        > self._expected_num_active_phases.command_retries_s
                    ):
                        # QS-381: the phase switch never followed. Budget from the observed phase
                        # count instead of blocking the group forever. The set inside the helper
                        # also restarts the phase-change spacing used by the budget.
                        _LOGGER.warning(
                            "Ensure State:%s phase switch never converged after %d launches: "
                            "adopting the observed %s phases (expected %s)",
                            self.name,
                            self._expected_num_active_phases.num_launched,
                            current_active_phases,
                            self._expected_num_active_phases.value,
                        )
                        await self._follow_observed_num_phases(current_active_phases, time)
                        if self._phases_adopted_at is None:
                            # QS-381 fix #04: only open a fresh window when no adoption is live.
                            # After a follow, a phantom reading can fall through here and re-adopt
                            # inside the window; keep the ORIGINAL stamp so the window still counts
                            # from the first adoption (a re-stamp would let it run forever).
                            self._phases_adopted_at = time
                    else:
                        _LOGGER.debug(
                            f"Ensure State:{self.name} NOT OK TO LAUNCH num phases {current_active_phases} expected {self._expected_num_active_phases.value}"
                        )
            else:
                await self._expected_num_active_phases.success(time=time)

        if one_bad is False:
            is_charge_enabled = self.is_charge_enabled(time)
            is_charge_disabled = self.is_charge_disabled(time)

            if is_charge_enabled is None:
                _LOGGER.info("Ensure State:%s is_charge_enabled state unknown", self.name)
            if is_charge_disabled is None:
                _LOGGER.info("Ensure State:%s is_charge_disabled state unknown", self.name)

            charging_current_amp = self.get_charging_current()
            want_charge = self._expected_charge_state.value is True
            currently_charging = is_charge_enabled is True

            if currently_charging and not want_charge:
                # === TRANSITION: charging -> want to stop ===
                # Set amps to min first, only stop once amps are confirmed
                amps_confirmed = charging_current_amp == self._expected_amperage.value
                # only fires if a caller counts amps launches: `set_charging_current` does not,
                # by design (see its comment). Giving the stop path a time bound is #386.
                amps_retries_exhausted = not self._expected_amperage.can_launch()
                one_bad = True  # because of the charge state

                if amps_confirmed or amps_retries_exhausted:
                    if amps_confirmed:
                        await self._expected_amperage.success(time=time)

                    if probe_only is False:
                        if self._expected_charge_state.is_ok_to_launch(value=False, time=time):
                            if amps_retries_exhausted and not amps_confirmed:
                                _LOGGER.warning(
                                    f"Ensure State:{self.name} stopping despite amps not confirmed "
                                    f"({charging_current_amp}A vs {self._expected_amperage.value}A) "
                                    f"after {self._expected_amperage.num_launched} retries"
                                )
                            _LOGGER.info("Ensure State:%s stop_charge", self.name)
                            await self.stop_charge(time=time)
                        else:
                            _LOGGER.debug("Ensure State:%s NOT OK TO LAUNCH stop", self.name)

                else:
                    # amps not yet at target: send amps command, delay stop
                    _LOGGER.info(
                        f"Ensure State:{self.name} current {charging_current_amp}A expected {self._expected_amperage.value}A "
                        f"(delaying stop until amps confirmed)"
                    )
                    if probe_only is False:
                        if self._expected_amperage.is_ok_to_launch(value=self._expected_amperage.value, time=time):
                            _LOGGER.info(
                                f"Ensure State:{self.name} set amperage to {self._expected_amperage.value}A before stop"
                            )
                            await self.set_charging_current(current=self._expected_amperage.value, time=time)

                    await self.update_data_request(time=time)

            elif not currently_charging and want_charge:
                # === TRANSITION: not charging -> want to start ===
                # Just start charge, amps will be set once charge is confirmed
                one_bad = True  # because of the charge state
                if is_charge_enabled is False:
                    # QS-538: the charge is really off (by hand, a falling charger, a reboot):
                    # the offer is interrupted. An unknown state (None) keeps it.
                    self._charge_offered_since = None
                _LOGGER.info("Ensure State:%s expected charge=True, is_charge_enabled=%s", self.name, is_charge_enabled)
                if probe_only is False:
                    if self._expected_charge_state.is_ok_to_launch(value=True, time=time):
                        _LOGGER.info("Ensure State:%s start_charge", self.name)
                        await self.start_charge(time=time)
                    elif (
                        not self._expected_charge_state.can_launch()
                        and self._expected_charge_state.last_time_set is not None
                        and (time - self._expected_charge_state.last_time_set).total_seconds()
                        >= CHARGER_START_RETRY_REARM_S
                    ):
                        # QS-376: the start never took effect and its retries are exhausted.
                        # Re-arm through the group: go back to an idle target (settled in this
                        # very call, so the group is not blocked one more cycle); only the group
                        # budget (`apply_budgets` -> `set(True)`) can start it again, with a
                        # fresh retry counter and after the usual off->on spacing.
                        _LOGGER.info(
                            "Ensure State: re-arming start of %s through the group after %d launches",
                            self.name,
                            self._expected_charge_state._num_launched,
                        )
                        self._set_expected_charge_state(False, time)
                        await self._expected_charge_state.success(time=time)
                        one_bad = False
                    else:
                        _LOGGER.debug("Ensure State:%s NOT OK TO LAUNCH start", self.name)

                await self.update_data_request(time=time)

            elif currently_charging and want_charge:
                # === STEADY STATE: charging and want to charge -> adapt amps ===
                if self._charge_offered_since is None:
                    # QS-538: the offer of current starts here (also when the car refuses
                    # from the start: OCPP `SuspendedEV`, Wallbox `WAITING_FOR_CAR`, 0 W)
                    self._charge_offered_since = time
                await self._expected_charge_state.success(time=time)

                if charging_current_amp == self._expected_amperage.value:
                    await self._expected_amperage.success(time=time)

                    duration_check_s = STATE_CMD_TIME_BETWEEN_RETRY_S * 2
                    if self._expected_amperage.last_ping_time_success == self._expected_amperage.first_time_success:
                        duration_check_s = STATE_CMD_TIME_BETWEEN_RETRY_S

                    if (time - self._expected_amperage.last_ping_time_success).total_seconds() > (
                        duration_check_s - 3.0
                    ):
                        await self.update_data_request(time=time)

                    if probe_only is False:
                        if (time - self._expected_amperage.last_ping_time_success).total_seconds() > duration_check_s:
                            _LOGGER.debug(
                                "Ensure State:%s amperage ping (no-op if %sA == %sA)",
                                self.name,
                                charging_current_amp,
                                self._expected_amperage.value,
                            )
                            await self.set_charging_current(current=self._expected_amperage.value, time=time)
                            self._expected_amperage.last_ping_time_success = time
                else:
                    one_bad = True
                    _LOGGER.info(
                        f"Ensure State:{self.name} current {charging_current_amp}A expected {self._expected_amperage.value}A"
                    )
                    if probe_only is False:
                        if self._expected_amperage.is_ok_to_launch(value=self._expected_amperage.value, time=time):
                            _LOGGER.info(
                                f"Ensure State:{self.name} set amperage {charging_current_amp}A -> {self._expected_amperage.value}A LAUNCH set_charging_current"
                            )
                            await self.set_charging_current(current=self._expected_amperage.value, time=time)
                        else:
                            _LOGGER.debug(
                                f"Ensure State:{self.name} NOT OK TO LAUNCH amps {charging_current_amp}A -> {self._expected_amperage.value}A"
                            )

                    await self.update_data_request(time=time)

            else:
                # === STEADY STATE: not charging and don't want to charge -> do nothing ===
                await self._expected_charge_state.success(time=time)

        if one_bad is False:
            _LOGGER.debug(
                f"Ensure State:{self.name} success amp {self._expected_amperage.value} (#phases: {self._expected_num_active_phases.value})"
            )

            if self._verified_correct_state_time is None:
                # ok we enter the state knowing where we are
                self._verified_correct_state_time = time
            return True
        else:
            self._verified_correct_state_time = None

        return False

    def _compute_added_charge_update(
        self, start_time: datetime, end_time: datetime, is_target_percent=True
    ) -> float | None:
        """Compute the percent charge update for a given time period."""
        if self.car is None:
            return None

        added_nrj = None

        if self._can_use_group_power_sensor():
            if not self._other_group_charger_charged_in_window(start_time, end_time):
                added_nrj = self.father_device.get_device_real_energy(
                    start_time=start_time,
                    end_time=end_time,
                    clip_to_zero_under_power=self.charger_group.charger_consumption_W,
                )

        if added_nrj is None:
            added_nrj = self.get_device_real_energy(
                start_time=start_time, end_time=end_time, clip_to_zero_under_power=self.charger_consumption_W
            )

        added_percent = None

        real_car_added_nrj = None

        if added_nrj is not None:
            real_car_added_nrj = added_nrj / self.efficiency_factor

        if (
            self.car.car_battery_capacity is not None
            and real_car_added_nrj is not None
            and self.car.car_battery_capacity > 0
        ):
            added_percent = (100.0 * real_car_added_nrj) / self.car.car_battery_capacity

        if is_target_percent:
            return added_percent
        else:
            return real_car_added_nrj

    async def constraint_update_value_callback_percent_soc(
        self, ct: LoadConstraint, time: datetime
    ) -> tuple[float | None, bool]:
        return await self.constraint_update_value_callback_soc(ct, time, is_target_percent=True)

    async def constraint_update_value_callback_energy_soc(
        self, ct: LoadConstraint, time: datetime
    ) -> tuple[float | None, bool]:
        return await self.constraint_update_value_callback_soc(ct, time, is_target_percent=False)

    async def constraint_update_value_callback_soc(
        self, ct: LoadConstraint, time: datetime, is_target_percent=True
    ) -> tuple[float | None, bool]:
        """Example of a value compute callback for a load constraint. like get a sensor state, compute energy available for a car from battery charge etc
        it could also update the current command of the load if needed
        """
        await self._do_update_charger_state(time)

        if self.car is None or self.is_not_plugged(time=time, for_duration=CHARGER_CHECK_STATE_WINDOW_S):
            # if we reset here it will remove the current constraint list from the load!!!!
            _LOGGER.info(
                f"update_value_callback (is %:{is_target_percent}): {self.name} reset because no car or not plugged"
            )
            return (None, False)

        if self.is_not_plugged(time=time):
            # could be a "short" unplug
            _LOGGER.info("update_value_callback (is %%:%s): %s short unplug", is_target_percent, self.name)
            return (None, True)

        result_calculus = None
        sensor_result = None
        delta_added = None

        estimating = is_target_percent and self.car.is_in_soc_estimation_mode(time)

        if self.current_command is None or self.current_command.is_off_or_idle():
            _LOGGER.info("update_value_callback (is %%:%s): %s no command or idle/off", is_target_percent, self.name)
            result = None
        else:
            probe_charge_window = 30 * 60
            if is_target_percent:
                if estimating:
                    sensor_result = None  # explicit bypass — SOC sensor not trusted while estimating
                else:
                    sensor_result = self.car.get_car_charge_percent_raw_sensor(
                        time, tolerance_seconds=probe_charge_window
                    )
            else:
                sensor_result = self.car.get_car_charge_energy(time, tolerance_seconds=probe_charge_window)

            total_charge_duration = (ct.last_value_update - ct.first_value_update).total_seconds()

            # QS-281: advance the unified SOC accumulator exactly ONCE per
            # PERCENT callback, hoisted out of the estimating-only branch so the
            # car's live best-estimate tracks a HEALTHY charge too (not just the
            # stale / no-sensor / manual-override "estimating" cases). The car
            # owns the running value; this callback is its sole writer. The
            # cursor advances on every call so a same-cycle re-entry integrates
            # a zero slice — no loss, no double-count across solver / constraint
            # churn or across a healthy↔stale mid-charge transition.
            #
            # The `is_target_percent` guard (fix-plan #02 #05) keeps the SOC
            # accumulator out of the energy-mode callback. The `inc` is a SOC
            # PERCENT slice; advancing it from the energy callback relied
            # implicitly on `can_use_charge_percent_constraints()` ⇒ a usable
            # battery capacity ⇒ `inc=None`, so the guard makes the safety
            # explicit rather than coupling-dependent (no phantom SOC delta).
            accumulator_estimate = None
            if is_target_percent:
                cursor = self.car.soc_integration_cursor
                if cursor is None:
                    # first cycle / post-reboot / post-base-set: anchor only.
                    inc = None
                else:
                    inc = self._compute_added_charge_update(start_time=cursor, end_time=time, is_target_percent=True)
                accumulator_estimate = self.car.accumulate_soc_delta(inc, time)

            if estimating:
                result_calculus = accumulator_estimate
            else:
                # Non-estimating (healthy sensor): the accumulator return is
                # DISCARDED — the constraint value stays driven by the raw
                # sensor / `delta_added` and is byte-identical to before QS-281.
                delta_added = self._compute_added_charge_update(
                    start_time=ct.last_value_change_update, end_time=time, is_target_percent=is_target_percent
                )

                if delta_added is not None:
                    if is_target_percent:
                        result_calculus = ct.current_value + int(
                            delta_added
                        )  # round it to int ... so stay the same for small updates
                    else:
                        result_calculus = ct.current_value + delta_added

            result = sensor_result

            if sensor_result is None:
                if self.car.car_charge_percent_sensor and is_target_percent:
                    _LOGGER.info(
                        f"update_value_callback (is %:{is_target_percent}):{self.name} {self.car.name} use calculus because sensor None {result_calculus}"
                    )
                result = result_calculus
            else:
                if is_target_percent and sensor_result > 99:
                    if delta_added is not None:
                        result = min(sensor_result, ct.current_value + delta_added)
                elif total_charge_duration >= probe_charge_window:
                    # keep the sensor result we are at the begining
                    delta_begin = self._compute_added_charge_update(
                        start_time=ct.first_value_update, end_time=time, is_target_percent=is_target_percent
                    )

                    if is_target_percent:
                        smallest_increment = 1  # 1%
                    else:
                        smallest_increment = 1000  # 1000 Wh

                    if delta_begin is None or delta_begin >= smallest_increment:
                        # we should have a growing one probe the last probe_window
                        computed_change_probe_window = self._compute_added_charge_update(
                            start_time=time - timedelta(seconds=probe_charge_window),
                            end_time=time,
                            is_target_percent=is_target_percent,
                        )

                        if (
                            computed_change_probe_window is not None
                            and computed_change_probe_window >= smallest_increment
                        ):
                            # we are growing in the last probe window
                            is_growing = self.car.is_car_charge_growing(num_seconds=probe_charge_window, time=time)
                            if is_growing is None:
                                _LOGGER.info(
                                    f"update_value_callback (is %:{is_target_percent}):{self.name} {self.car.name} use sensor because sensor growing unknown (expected growth:{computed_change_probe_window}%)  calculus:{result_calculus} sensor:{sensor_result}"
                                )
                                result = sensor_result
                            elif is_growing is False:
                                # we are not growing and we should ...
                                if computed_change_probe_window > 5 * smallest_increment:
                                    _LOGGER.info(
                                        f"update_value_callback (is %:{is_target_percent}):{self.name} {self.car.name} use calculus because sensor not growing (expected growth:{computed_change_probe_window}%)  {result_calculus}"
                                    )
                                    result = result_calculus
                            # else : the sensor is growing ... keep it

        # in case we do have a proper soc % and we expect a charge ongoing (ie "far" from the target)
        # we can check that the charger is really delivering power to the car

        # The zero-power hardware-fault check needs a *trusted* SOC reference to
        # decide growth, but it can also fall back to raw power measurement. It
        # is therefore only skipped when the SOC sensor is genuinely distrusted
        # (stale-percent mode / no sensor) — NOT for a plain manual override on a
        # healthy, sensor-equipped car (S1).
        if (
            is_target_percent
            and result is not None
            and ct.target_value - result >= CHARGER_CHECK_REAL_POWER_MIN_SOC_DIFF_PERCENT
            and not self.car.is_soc_sensor_distrusted()
        ):
            if (
                self._expected_charge_state.value is True
                and self._expected_charge_state.last_ping_time_success is not None
                and (time - self._expected_charge_state.last_ping_time_success).total_seconds()
                > CHARGER_CHECK_REAL_POWER_WINDOW_S
            ):
                if self._was_faulted_within_power_window(time):
                    # QS-379 S2: a fault within this window froze the reference; skip the
                    # zero-power check so the restarted charger gets its own window before
                    # any alert, instead of the QS-346 fault alert being chased
                    # immediately by a zero-power one.
                    #
                    # QS-379 S3: re-arm to the recovery time (`_charger_fault_cleared_at`),
                    # NOT to `time`. Re-arming to `time` at the first eligible check after a
                    # short fault would push the next check to `time + window`, which can
                    # land a whole F2 round later (past REARM) so the stuck round never
                    # alerts. Anchoring on the recovery time makes the first real check land
                    # exactly one full window after recovery. While still faulted
                    # (`_charger_fault_since` set) leave the reference frozen — do not push
                    # it forward past the fault start.
                    if self._charger_fault_since is None and self._charger_fault_cleared_at is not None:
                        self._expected_charge_state.last_ping_time_success = max(
                            self._expected_charge_state.last_ping_time_success,
                            self._charger_fault_cleared_at,
                        )
                else:
                    is_growing = self.car.is_car_charge_growing(
                        num_seconds=CHARGER_CHECK_REAL_POWER_WINDOW_S, time=time
                    )

                    charger_is_zero = False

                    if is_growing is None or is_growing is False:
                        # check power to be sure (is_charging_power_zero handles group fallback)
                        for_duration = CHARGER_CHECK_REAL_POWER_WINDOW_S
                        charger_is_zero = self.is_charging_power_zero(time=time, for_duration=for_duration)

                    if charger_is_zero is True:
                        _LOGGER.error(
                            "update_value_callback (is %%:%s):%s %s expected to be charging but no power detected"
                            " going to the car over the last %s seconds",
                            is_target_percent,
                            self.name,
                            self.car.name,
                            CHARGER_CHECK_REAL_POWER_WINDOW_S,
                        )
                        if self.possible_charge_error_start_time is None:
                            self.possible_charge_error_start_time = time
                            # QS-379 S5: a fresh episode starts here — restart the
                            # end-of-episode clock so a stale "not wanting since" from an
                            # earlier not-wanted period cannot clear this latch on the very
                            # next not-wanted cycle (which would break AC3 round 2).
                            self._no_charge_wanted_since = None
                            await self.on_device_state_change(
                                time=time,
                                device_change_type=DEVICE_STATUS_CHANGE_ERROR,
                                message=f"There is no power being delivered to the car ({self.car.name}) while charging was expected"
                                " — try unplugging and re-plugging the car",
                            )
                    else:
                        self.possible_charge_error_start_time = None

                    self._expected_charge_state.last_ping_time_success = time

        is_car_charged, result = self.is_car_charged(
            time,
            current_charge=result,
            target_charge=ct.target_value,
            is_target_percent=is_target_percent,
            strict_full_target=True,
        )

        if result is not None and ct.is_constraint_met(time=time, current_value=result):
            do_continue_constraint = False
        else:
            do_continue_constraint = True
            if is_target_percent:
                await self.car.setup_car_charge_target_if_needed(ct.target_value)

            # await self._dynamic_compute_and_launch_new_charge_state(time)
            await self.charger_group.dyn_handle(time)

        # The key includes `is_target_percent`: the percent and energy callbacks are two
        # delegating entry points, and one shared key would let them thrash. It also
        # includes the car name because that is what makes the key safe across a car
        # swap: nothing clears the log state on detach, so key qualification is the
        # only guarantee that a key cannot name a stale car.
        # The literal `%` must be `%%` or `record.getMessage()` raises ValueError.
        # The memo covers everything the message PRINTS, so no printed field can go
        # stale for up to 900 s — including `power_consign`, which `LoadCommand.__eq__`
        # compares but the command NAME alone hides. The continuous values are
        # quantised to whole units: these are SoC percentages and Wh figures where
        # sub-unit jitter carries no operator value, and memoizing them raw would make
        # the site log every cycle.
        self.log_info_on_change(
            f"update_value_callback_soc:{self.car.name}:{is_target_percent}",
            (
                do_continue_constraint,
                is_car_charged,
                None
                if self.current_command is None
                else (self.current_command.command, self.current_command.power_consign),
                None if result is None else round(result),
                None if sensor_result is None else round(sensor_result),
                None if result_calculus is None else round(result_calculus),
            ),
            time,
            "update_value_callback (is %%:%s):%s %s  %s/%s (%s/%s) is_car_charged %s cmd %s",
            is_target_percent,
            self.name,
            self.car.name,
            do_continue_constraint,
            result,
            sensor_result,
            result_calculus,
            is_car_charged,
            self.current_command,
            # Telemetry, not churn: the Wh/% figures advance every cycle while charging.
            budget=_LOG_TELEMETRY_VALUES_PER_WINDOW,
            max_values=_LOG_MAX_REMEMBERED_TELEMETRY_VALUES,
        )

        return (result, do_continue_constraint)

    def is_car_charged(
        self,
        time: datetime,
        current_charge: float | int | None,
        target_charge: float | int,
        is_target_percent: bool,
        accept_bigger_tolerance: bool = False,
        strict_full_target: bool = False,
    ) -> tuple[bool, int | float | None]:
        """Check if the car has reached its charge target.

        A percent target of 100 % or more is capped at 99 % until the car is seen full.
        `strict_full_target` (the running charge's SOC callback, QS-538): seen full only
        when a trusted raw SOC reads 100 % and the car itself stopped asking current for
        `CHARGER_CHECK_REAL_POWER_WINDOW_S`, or on the 20 min "stopped asking" path. Without
        it (the agenda and person callers): >= 98 % read and zero power for that window.
        """
        is_car_stopped_asked_current = self.is_car_stopped_asking_current(time=time)
        result = current_charge

        # an estimate (manual SOC override) is not sensor-backed: keep the legacy force
        trusted_car = (
            self._trusted_soc_car(time) if is_car_stopped_asked_current is True and is_target_percent else None
        )
        if trusted_car is not None:
            # QS-403: the car stopped asking current but a trusted SOC is far below target:
            # the car is faulty, not full — fall through to the normal SOC evaluation.
            # A `None` charge (idle/off command in the SOC callback) is judged on the raw
            # sensor, or the forced target would still complete the constraint there. Same
            # 30 min unavailability tolerance as the callback's own sensor read.
            trusted_soc = (
                current_charge
                if current_charge is not None
                else trusted_car.get_car_charge_percent_raw_sensor(time, tolerance_seconds=CHARGER_RAW_SOC_TOLERANCE_S)
            )
            # Strict `>` on purpose (QS-403): keeps "95 % for a 100 % target" on the charged
            # side, unlike the zero-power check's `>=` on the same constant. Do not harmonise.
            if trusted_soc is not None and target_charge - trusted_soc > CHARGER_CHECK_REAL_POWER_MIN_SOC_DIFF_PERCENT:
                self.log_info_on_change(
                    f"stopped_asking_not_full:{trusted_car.name}",
                    (round(trusted_soc), round(target_charge)),
                    time,
                    "%s car %s stopped asking current but trusted SOC %s%% is far below target %s%%"
                    " — not considered charged",
                    self.name,
                    trusted_car.name,
                    trusted_soc,
                    target_charge,
                )
                is_car_stopped_asked_current = False

        if is_car_stopped_asked_current is True:
            # force met constraint: a car that stopped asking current is considered charged,
            # except when its trusted SOC is far below a percent target (QS-403, above)
            result = target_charge
        elif current_charge is not None:
            if accept_bigger_tolerance:
                tolerance = CHARGER_SOC_TARGET_TOLERANCE_PERCENT
                if is_target_percent is False:
                    tolerance = CHARGER_SOC_TARGET_TOLERANCE_WH

                if abs(current_charge - target_charge) <= tolerance:
                    result = target_charge
                else:
                    ct = LoadConstraint()
                    ct.target_value = target_charge
                    ct.current_value = current_charge
                    if ct.is_constraint_met(time=time, current_value=current_charge):
                        # force met constraint
                        result = ct.target_value

            else:
                if is_target_percent and target_charge >= 100:
                    if strict_full_target:
                        # the QS-403 margin wins over a raw 100 % reading, from the fast path's
                        # 10 min on (the guard above only runs on the 20 min path)
                        is_seen_full = (
                            target_charge - current_charge <= CHARGER_CHECK_REAL_POWER_MIN_SOC_DIFF_PERCENT
                            and self._is_full_car_stopped_asking_current(time)
                        )
                    else:
                        is_seen_full = (
                            current_charge >= 98
                            and self.is_charging_power_zero(
                                time=time,
                                for_duration=CHARGER_CHECK_REAL_POWER_WINDOW_S,
                            )
                            is True
                        )
                    if is_seen_full:
                        result = target_charge
                    else:
                        # keeps the constraint open (met only at 99.5 %) while the car charges
                        result = min(current_charge, 99)
                else:
                    ct = LoadConstraint()
                    ct.target_value = target_charge
                    ct.current_value = current_charge
                    if ct.is_constraint_met(time=time, current_value=current_charge):
                        # force met constraint
                        result = ct.target_value

        if current_charge is None:
            _LOGGER.info("is_car_charged: %s current charge unknown", self.name)
            return False, result

        return result == target_charge, result

    def _trusted_soc_car(self, time: datetime) -> QSCar | None:
        """The attached car when its SOC sensor is trusted (not distrusted, not estimating), else None."""
        car = self.car
        if car is None or car.is_soc_sensor_distrusted() or car.is_in_soc_estimation_mode(time):
            return None
        return car

    def _is_full_car_stopped_asking_current(self, time: datetime) -> bool:
        """Fast end of a >= 100 % target (QS-538): raw SOC at 100 % and the car refusing for 10 min.

        Never on a reading alone, a Quiet Solar pause or the energy calculus. A car without a
        trusted reading (estimation mode, distrusted sensor, no raw value) has no fast path:
        only the 20 min "stopped asking" path of `is_car_charged` ends it. `is_car_charged`
        calls it only with a known `current_charge`, and its QS-403 guard reads the raw
        sensor only without one: one read per `is_car_charged` call.
        """
        car = self._trusted_soc_car(time)
        if car is None:
            return False
        raw_soc = car.get_car_charge_percent_raw_sensor(time, tolerance_seconds=CHARGER_RAW_SOC_TOLERANCE_S)
        if raw_soc is None or raw_soc < 100:
            return False
        return self.is_car_stopped_asking_current(time, for_duration=CHARGER_CHECK_REAL_POWER_WINDOW_S) is True

    def get_delta_dampened_power(
        self, from_amp: int | float, from_num_phase: int, to_amp: int | float, to_num_phase: int
    ) -> float | None:
        if self.car:
            return self.car.get_delta_dampened_power(
                from_amp=from_amp, from_num_phase=from_num_phase, to_amp=to_amp, to_num_phase=to_num_phase
            )
        else:
            return None

    def update_car_dampening_value(
        self,
        time: datetime,
        amperage: None | tuple[float, int] | tuple[int, int],
        amperage_transition: None | tuple[tuple[int, int] | tuple[float, int], tuple[int, int] | tuple[float, int]],
        power_value_or_delta: float,
        can_be_saved: bool = False,
    ):
        if self.car:
            if self.car.update_dampening_value(
                amperage=amperage,
                amperage_transition=amperage_transition,
                power_value_or_delta=power_value_or_delta,
                time=time,
                can_be_saved=can_be_saved,
            ):
                self.update_power_steps()

    def _probe_and_enforce_stopped_charge_command_state(
        self, time, command: LoadCommand, probe_only: bool = False
    ) -> bool:

        if self.car is None:
            _LOGGER.info("_probe_and_enforce_stopped_charge_command_state: %s NONE car, do nothing", self.name)
            return True

        handled = False
        car_stopped = False
        if self.is_car_stopped_asking_current(time):
            car_stopped = True
            _LOGGER.info(
                f"_probe_and_enforce_stopped_charge_command_state: {self.name} car {self.car.name} stopped asking current ... do nothing"
            )

            handled = True
        elif command is None or command.is_off_or_idle():
            handled = True
            _LOGGER.info(
                f"_probe_and_enforce_stopped_charge_command_state: {self.name} car {self.car.name} not a running command {command}"
            )
        elif command.is_auto() or command.is_like(CMD_ON):
            handled = False

        if self.is_in_state_reset():
            _LOGGER.info(
                f"_probe_and_enforce_stopped_charge_command_state: {self.name} car {self.car.name} in state reset at the end .. force an idle like state"
            )
            handled = True

        if probe_only is False and handled is True:
            # QS-538: a cut because the car stopped keeps the offer: the SOC callback of the
            # same cycle must still see the stop (the switch stop is not blocking)
            if self._set_expected_charge_state(False, time, keep_offer=car_stopped):
                self._expected_amperage.set(self.charger_default_idle_charge, time)
                if self._expected_num_active_phases.set(self.current_num_phases, time) and self._is_phase_adoption_live(
                    time
                ):
                    # QS-381 fix #06: while an adoption is live, an idle-path change of the expected
                    # phase count is an observation-side change too, so stamp
                    # `_phases_observed_change_at`. Without it a budget snapshot taken before this
                    # instant would not be recognised as stale for the one cycle the idle path runs.
                    self._phases_observed_change_at = time

        return handled

    async def execute_command(self, time: datetime, command: LoadCommand) -> bool | None:

        # force a homeassistant.update_entity service on the charger entity?
        if command is None:
            return True

        await self._do_update_charger_state(time)
        is_plugged = self.is_optimistic_plugged(time=time)

        if is_plugged and self.car is not None:
            do_reset = True
            if (
                self.current_command is not None
                and (
                    (command.is_like(CMD_ON) or command.is_auto())
                    and (self.current_command.is_auto() or self.current_command.is_like(CMD_ON))
                )
                and not self.is_in_state_reset()
            ):
                # well by construction , command and self.current_command are different
                # we are in the middle of the execution of probably the same on or command constraint (or another one) but in a continuity of commands
                do_reset = False

            if do_reset:
                self._reset_state_machine()
                _LOGGER.info(
                    f"DO RESET Execute command {command.command}/{command.power_consign} on charger {self.name}"
                )
                self._probe_and_enforce_stopped_charge_command_state(time, command=command)
                res = await self._ensure_correct_state(time)
            else:
                # we where already in automatic command ... no need to reset anything : just let the callback plays its role
                _LOGGER.info(
                    f"Recieved and acknowledged command {command.command}/{command.power_consign} on charger {self.name}"
                )
                res = True

            return res
        else:
            if command.is_off_or_idle():
                return True
            return None

    async def probe_if_command_set(self, time: datetime, command: LoadCommand) -> bool | None:
        await self._do_update_charger_state(time)
        is_plugged = self.is_optimistic_plugged(time=time)

        result = None
        if is_plugged and self.car is not None:
            _LOGGER.info("probe_if_command_set: command %s for %s", command, self.car.name)
            declare_idle_target = command is None or command.is_off_or_idle()
            self._probe_and_enforce_stopped_charge_command_state(
                time,
                command=command,
                probe_only=not declare_idle_target,
            )
            result = await self._ensure_correct_state(time, probe_only=True)
        else:
            if command.is_off_or_idle():
                result = True
            else:
                if self.car is None:
                    _LOGGER.info("Bad prob command set: plugged %s NO CAR", is_plugged)
                else:
                    _LOGGER.info("Bad prob command set: plugged %s Car: %s", is_plugged, self.car.name)

        return result

    async def _do_update_charger_state(self, time):

        entity_to_probe = self.get_probable_entities()

        if len(entity_to_probe) == 0:
            return

        if (
            self._last_charger_state_prob_time is None
            or (time - self._last_charger_state_prob_time).total_seconds() > CHARGER_STATE_REFRESH_INTERVAL_S
        ):
            state_time = self._last_charger_state_prob_time
            for entity in entity_to_probe:
                state = self.hass.states.get(entity)
                if state is not None:
                    state_last_update = state.last_updated
                    if state_time is None or state_last_update > state_time:
                        state_time = state_last_update

            if state_time is not None and (time - state_time).total_seconds() <= CHARGER_STATE_REFRESH_INTERVAL_S:
                # do nothing
                self._last_charger_state_prob_time = state_time
            else:
                try:
                    await self.hass.services.async_call(
                        homeassistant.DOMAIN,
                        homeassistant.SERVICE_UPDATE_ENTITY,
                        {ATTR_ENTITY_ID: entity_to_probe},
                        blocking=False,
                    )
                    self._last_charger_state_prob_time = time
                except Exception as e:
                    _LOGGER.error("_do_update_charger_state: Error %s", e, exc_info=True, stack_info=True)

    def _find_charger_entity_id(self, device, entries, prefix, suffix):

        found = []
        for entry in entries:
            if entry.entity_id.startswith(prefix) and suffix in entry.entity_id:
                found.append(entry)

        if len(found) == 0:
            found = None
        elif len(found) == 1:
            found = found[0].entity_id
        else:
            _LOGGER.warning(
                f"_find_charger_entity_id: Multiple entity_id found for device {device.id} with prefix {prefix} and suffix {suffix}: {[e.entity_id for e in found]}"
            )
            # select the longest entity_id string
            found.sort(key=lambda x: len(x.entity_id), reverse=True)
            found = found[0].entity_id

        if device is not None:
            device_name = device.name_by_user or device.name
            computed = prefix + slugify(device_name) + suffix

            if found is not None and found != computed:
                _LOGGER.warning(
                    f"_find_charger_entity_id: Entity ID {found} does not match expected {computed} for device {device.id}"
                )
                # we could rename it here if needed

            if found is None:
                _LOGGER.warning(
                    f"_find_charger_entity_id: Entity ID for {device_name} not found with prefix {prefix} and suffix {suffix}, expected {computed}"
                )
                found = computed

        if found is None:
            _LOGGER.warning("_find_charger_entity_id: Entity ID not found with prefix %s and suffix %s", prefix, suffix)

        return found

    async def update_data_request(self, time) -> bool:
        res = False
        if (
            self._last_requested_update_time is None
            or (time - self._last_requested_update_time).total_seconds() > CHARGER_TIME_BETWEEN_DATA_REQUEST_S
        ):
            self._last_requested_update_time = time
            res = await self.low_level_update_data_request(time)

        return res

    # ============================ INTERFACE TO BE OVERCHARGED ===================================== #

    def get_probable_entities(self) -> list[str]:
        entities = []
        if self.charger_plugged is not None:
            entities.append(self.charger_plugged)
        if self.charger_pause_resume_switch is not None:
            entities.append(self.charger_pause_resume_switch)
        if self.charger_max_charging_current_number is not None:
            entities.append(self.charger_max_charging_current_number)
        if self.charger_charging_current_sensor is not None:
            entities.append(self.charger_charging_current_sensor)
        return entities

    def get_max_charging_amp_per_phase(self):

        if self.charger_max_charging_current_number is None:
            return self.get_charging_current()

        state = self.hass.states.get(self.charger_max_charging_current_number)

        if state is None or state.state in [STATE_UNKNOWN, STATE_UNAVAILABLE]:
            result = None
        else:
            try:
                result = float(state.state)
            except Exception as e:
                _LOGGER.error(
                    "get_max_charging_amp_per_phase: exception for car %s (%s) %s",
                    self.name,
                    state.state,
                    e,
                    exc_info=True,
                    stack_info=True,
                )
                result = None

        return result

    def get_charging_current(self):
        if self.charger_charging_current_sensor is None:
            return self.get_max_charging_amp_per_phase()

        state = self.hass.states.get(self.charger_charging_current_sensor)

        if state is None or state.state in [STATE_UNKNOWN, STATE_UNAVAILABLE]:
            result = None
        else:
            try:
                result = float(state.state)
            except Exception as e:
                _LOGGER.error(
                    "get_charging_current: exception for car %s (%s) %s",
                    self.name,
                    state.state,
                    e,
                    exc_info=True,
                    stack_info=True,
                )
                result = None

        return result

    @property
    def do_reboot_on_phase_switch(self):
        return False

    def low_level_charge_check_now(self, time: datetime) -> bool | None:

        state = self.hass.states.get(self.charger_pause_resume_switch)
        if state is None or state.state in [STATE_UNKNOWN, STATE_UNAVAILABLE]:
            res_charge_check = None
        else:
            res_charge_check = state.state == "on"

        return res_charge_check

    def low_level_plug_check_now(self, time: datetime) -> tuple[bool | None, datetime]:

        if self.charger_plugged is None:
            return None, time

        state = self.hass.states.get(self.charger_plugged)
        if state is not None:
            state_time = state.last_updated
        else:
            state_time = time

        if state is None or state.state in [STATE_UNKNOWN, STATE_UNAVAILABLE]:
            res_plugged = None
        else:
            res_plugged = state.state == "on"

        return res_plugged, state_time

    async def low_level_update_data_request(self, time) -> bool:
        return True

    async def low_level_reboot(self, time):
        if self.can_reboot() and self.charger_reboot_button is not None:
            try:
                await self.hass.services.async_call(
                    domain=Platform.BUTTON,
                    service=SERVICE_PRESS,
                    target={ATTR_ENTITY_ID: self.charger_reboot_button},
                    blocking=False,
                )
                _LOGGER.info("Rebooting charger %s at %s", self.name, time)
            except Exception as e:
                _LOGGER.error("low_level_reboot: Error %s", e, exc_info=True, stack_info=True)

    async def low_level_set_charging_num_phases(self, num_phases: int, time: datetime) -> bool:
        if num_phases == 1:
            service = SERVICE_TURN_ON
        else:
            service = SERVICE_TURN_OFF

        try:
            await self.hass.services.async_call(
                domain=Platform.SWITCH,
                service=service,
                target={ATTR_ENTITY_ID: self.charger_three_to_one_phase_switch},
                blocking=False,
            )
            return True
        except Exception as e:
            _LOGGER.warning(
                f"low_level_set_charging_num_phases: num_phases {num_phases} Error {e}", exc_info=True, stack_info=True
            )
            return False

    async def low_level_set_max_charging_current(self, current, time: datetime, blocking=False) -> bool:

        if self.charger_max_charging_current_number is None:
            return await self.low_level_set_charging_current(current, time, blocking)

        try:
            _LOGGER.info("low_level_set_max_charging_current: %sA", current)
            data: dict[str, Any] = {ATTR_ENTITY_ID: self.charger_max_charging_current_number}
            range_value = float(current)
            service = number.SERVICE_SET_VALUE
            min_value = float(self.charger_min_charge)
            max_value = float(self.charger_max_charge)
            data[number.ATTR_VALUE] = int(min(max_value, max(min_value, range_value)))
            domain = number.DOMAIN

            await self.hass.services.async_call(domain, service, data, blocking=blocking)
            done = True
        except Exception as e:
            _LOGGER.warning("low_level_set_max_charging_current: Error %s", e, exc_info=True, stack_info=True)
            done = False
        return done

    async def low_level_set_charging_current(self, current, time: datetime, blocking=False) -> bool:
        if self.charger_max_charging_current_number is not None:
            return await self.low_level_set_max_charging_current(current=current, time=time, blocking=blocking)

        _LOGGER.error("low_level_set_charging_current: No way to set current %sA", current)
        raise NotImplementedError("No way to set charging current")

    async def low_level_stop_charge(self, time: datetime) -> bool:

        try:
            await self.hass.services.async_call(
                domain=Platform.SWITCH,
                service=SERVICE_TURN_OFF,
                target={ATTR_ENTITY_ID: self.charger_pause_resume_switch},
                blocking=False,
            )
            return True
        except Exception as e:
            _LOGGER.warning("low_level_stop_charge: Error %s", e, exc_info=True, stack_info=True)

        return False

    async def low_level_start_charge(self, time: datetime) -> bool:

        try:
            await self.hass.services.async_call(
                domain=Platform.SWITCH,
                service=SERVICE_TURN_ON,
                target={ATTR_ENTITY_ID: self.charger_pause_resume_switch},
                blocking=False,
            )
            return True
        except Exception as e:
            _LOGGER.warning("low_level_start_charge: Error %s", e, exc_info=True, stack_info=True)

        return False

    def get_car_charge_enabled_status_vals(self) -> list[str]:
        return []

    def get_car_plugged_in_status_vals(self) -> list[str]:
        return []

    def get_car_status_unknown_vals(self) -> list[str]:
        return []

    def get_car_stopped_asking_current_status_vals(self) -> list[str]:
        return []

    def get_car_status_rebooting_vals(self) -> list[str]:
        return []

    def can_set_amps_when_not_charging(self) -> bool:
        """Whether this charger accepts amp commands while not actively charging.

        Some chargers (e.g. OCPP) reset their internal amps to max
        when receiving an amp command while idle, causing a current spike
        on the next charge start.
        """
        return True


# for OCPP charger : OCPP integration , do no use automatic measurehands ... and select the power active import one at minimum
class QSChargerOCPP(QSChargerGeneric):
    conf_type_name = CONF_TYPE_NAME_QSChargerOCPP

    def __init__(self, **kwargs):
        self.charger_device_ocpp = kwargs.pop(CONF_CHARGER_DEVICE_OCPP, None)
        self.charger_ocpp_current_import = None
        self.charger_ocpp_power_active_import = None

        self.use_ocpp_custom_charging_profile = False

        hass: HomeAssistant | None = kwargs.get("hass", None)

        if self.charger_device_ocpp is not None and hass is not None:
            device_registry_instance = device_registry.async_get(hass)
            device = device_registry_instance.async_get(self.charger_device_ocpp)

            if device is None:
                _LOGGER.warning(
                    f"QSChargerOCPP: Device with ID {self.charger_device_ocpp} not found in device registry."
                )

            entity_reg = entity_registry.async_get(hass)
            entries = entity_registry.async_entries_for_device(entity_reg, self.charger_device_ocpp)

            self.devid = device.name_by_user or device.name

            kwargs[CONF_CHARGER_PAUSE_RESUME_SWITCH] = self._find_charger_entity_id(
                device, entries, "switch.", "_charge_control"
            )

            if self.use_ocpp_custom_charging_profile:
                kwargs[CONF_CHARGER_CHARGING_CURRENT_SENSOR] = self._find_charger_entity_id(
                    device, entries, "sensor.", "_current_offered"
                )  # this one seems to be the true session current for charge, not measure
                self.charger_ocpp_transaction_id = self._find_charger_entity_id(
                    device, entries, "sensor.", "_transaction_id"
                )
            else:
                self.charger_ocpp_transaction_id = None
                kwargs[CONF_CHARGER_MAX_CHARGING_CURRENT_NUMBER] = self._find_charger_entity_id(
                    device, entries, "number.", "_maximum_current"
                )

            kwargs[CONF_CHARGER_STATUS_SENSOR] = self._find_charger_entity_id(
                device, entries, "sensor.", "_status_connector"
            )
            # kwargs[CONF_CHARGER_REBOOT_BUTTON] = self._find_charger_entity_id(device, entries, "button.", "_reset")

            # self.charger_ocpp_current_import = self._find_charger_entity_id(device, entries, "sensor.", "_current_import")
            # measured current ... but well not super usefull as even if 0 charge in case of error ... there is still a value there ex for the twingo :
            # it was below 7amp (the car minimum) at 6.67, even if we had 15 in _current_offered ... the car was not charging

            self.charger_ocpp_power_active_import = self._find_charger_entity_id(
                device, entries, "sensor.", "_power_active_import"
            )

        super().__init__(**kwargs)

        self.secondary_power_sensor = (
            self.charger_ocpp_power_active_import
        )  # it is one phase (so need 3x for 3 phases sum)
        # self.attach_power_to_probe(self.charger_ocpp_current_import, transform_fn=self.convert_ocpp_current_import_amps_to_W)
        self.attach_power_to_probe(self.secondary_power_sensor, transform_fn=self._secondary_power_transform)

        # QS-376: last StatusNotification nudge sent while charge_control is held
        # unavailable (None when not in that condition). Not touched by reset().
        self._last_status_nudge_time: datetime | None = None

    def can_set_amps_when_not_charging(self) -> bool:
        """OCPP chargers reset to max amps when receiving amp commands while idle."""
        return False

    def _is_charge_control_unavailable_while_plugged(self, time: datetime) -> bool:
        # QS-376: lbbrhzn/ocpp holds the transaction-bound `charge_control` switch
        # unavailable while it cannot tell which connector a stop ended; the car is
        # plugged but can never be started. Raw HA states on purpose: the probe cache
        # would keep the last plugged status during a websocket drop.
        if self.charger_pause_resume_switch is None:
            return False
        switch_state = self.hass.states.get(self.charger_pause_resume_switch)
        if switch_state is None or switch_state.state != STATE_UNAVAILABLE or self.charger_status_sensor is None:
            return False
        status_state = self.hass.states.get(self.charger_status_sensor)
        return status_state is not None and status_state.state in (
            QSOCPPv16v201ChargePointStatus.preparing,
            QSOCPPv16v201ChargePointStatus.finishing,
            QSOCPPv16v201ChargePointStatus.ev_connected,
            QSOCPPv16v201ChargePointStatus.reserved,
        )

    def is_charger_faulted(self, time: datetime) -> bool:
        return super().is_charger_faulted(time) or self._is_charge_control_unavailable_while_plugged(time)

    def _charger_fault_message(self, time: datetime, status: str | float | None, car: QSCar | None) -> str:
        if status in self._unknown_state_vals or not self._is_charge_control_unavailable_while_plugged(time):
            return super()._charger_fault_message(time, status, car)
        if car is not None:
            return f"{self.name}: charge control unavailable, {car.name} cannot be started — unplug and replug the car"
        return f"{self.name}: charge control unavailable — please unplug and replug the car"

    async def _on_charger_fault_cycle(self, time: datetime) -> None:
        # QS-376: a connector-less StatusNotification trigger makes the charger report
        # every connector, which releases the OCPP hold. Sent on the first detection
        # (before the QS-346 alert debounce) and then at most every
        # CHARGER_OCPP_STATUS_NUDGE_S while the condition holds.
        if not self._is_charge_control_unavailable_while_plugged(time):
            self._last_status_nudge_time = None
            return
        if (
            self._last_status_nudge_time is not None
            and (time - self._last_status_nudge_time).total_seconds() < CHARGER_OCPP_STATUS_NUDGE_S
        ):
            return
        self._last_status_nudge_time = time
        _LOGGER.info("%s: charge control unavailable while plugged, requesting a StatusNotification", self.name)
        try:
            await self.hass.services.async_call(
                "ocpp",
                "trigger_custom_message",
                {"devid": self.devid, "requested_message": "StatusNotification"},
                blocking=False,
            )
        except Exception as e:
            _LOGGER.warning("status nudge OCPP: Error %s", e, exc_info=True, stack_info=True)

    async def handle_ocpp_notification(self, message: str, title: str = "OCPP Charger Notification"):
        """Handle notifications from the OCPP integration and take automated actions."""
        _LOGGER.info("Received OCPP notification for charger %s: %s - %s", self.name, title, message)
        # check message: Warning: Start transaction failed with response
        return

        try:
            _LOGGER.info("Received OCPP notification for charger %s: %s - %s", self.name, title, message)

            # Analyze the notification content and take appropriate actions
            message_lower = message.lower()
            title_lower = title.lower()

            # Check for conditions that require a reboot
            reboot_triggers = [
                "firmware upload status",
                "configuration changed",
                "reset required",
                "reboot required",
                "restart needed",
                "configuration update",
                "profile updated",
            ]

            should_reboot = False
            for trigger in reboot_triggers:
                if trigger in message_lower:
                    should_reboot = True
                    _LOGGER.info("OCPP notification indicates reboot needed: %s", trigger)
                    break

            # Check for error conditions that might need attention
            error_triggers = ["error", "failed", "fault", "warning", "exception", "timeout"]

            is_error = False
            for error_trigger in error_triggers:
                if error_trigger in message_lower:
                    is_error = True
                    _LOGGER.warning("OCPP notification indicates error condition: %s", error_trigger)
                    break

            # Take automated actions based on notification content
            current_time = datetime.now(pytz.UTC)

            if should_reboot and self.can_reboot():
                _LOGGER.info("Automatically rebooting charger %s due to OCPP notification: %s", self.name, message)
                await self.reboot(current_time)

            elif is_error:
                # For error conditions, we might want to reset the charger state or take other actions
                _LOGGER.info("Handling error condition for charger %s: %s", self.name, message)

                # Reset the charger's internal state if it's having issues
                if "connection" in message_lower or "communication" in message_lower:
                    self._reset_state_machine()
                    _LOGGER.info("Reset state machine for charger %s due to communication issues", self.name)

                # If the charger reports being unavailable, mark it as such
                if "unavailable" in message_lower or "offline" in message_lower:
                    self.status = "unavailable"
                    _LOGGER.info("Marked charger %s as unavailable due to OCPP notification", self.name)

            # Log successful operations
            elif any(keyword in message_lower for keyword in ["success", "completed", "ready", "available"]):
                _LOGGER.info("OCPP operation successful for charger %s: %s", self.name, message)

                # If charger is back online, ensure it's marked as available
                if "available" in message_lower or "ready" in message_lower:
                    self.status = "ok"
                    _LOGGER.info("Marked charger %s as available due to OCPP notification", self.name)

            # Handle firmware update notifications
            elif "firmware" in message_lower:
                _LOGGER.info("Firmware-related notification for charger %s: %s", self.name, message)

                if "upload status" in message_lower and ("completed" in message_lower or "success" in message_lower):
                    _LOGGER.info("Firmware upload completed for charger %s, scheduling reboot", self.name)
                    await self.reboot(current_time)

            # Handle diagnostic upload notifications
            elif "diagnostic" in message_lower:
                _LOGGER.info("Diagnostic-related notification for charger %s: %s", self.name, message)

            # General notification logging
            else:
                _LOGGER.info("General OCPP notification for charger %s: %s", self.name, message)
        except Exception as e:
            _LOGGER.error(
                f"Error handling OCPP notification for charger {self.name}: {e}", exc_info=True, stack_info=True
            )

    def get_probable_entities(self) -> list[str]:
        entities = super().get_probable_entities()
        if self.charger_ocpp_power_active_import is not None:
            entities.append(self.charger_ocpp_power_active_import)
        if self.charger_ocpp_current_import is not None:
            entities.append(self.charger_ocpp_current_import)
        if self.charger_ocpp_transaction_id is not None:
            entities.append(self.charger_ocpp_transaction_id)
        return entities

    # to be sent to have data refreshed for current, etc
    async def low_level_update_data_request(self, time) -> bool:

        # if self.use_ocpp_custom_charging_profile is False:
        #    return True

        try:
            data: dict[str, Any] = {"devid": self.devid}
            service = "trigger_custom_message"
            data["requested_message"] = "MeterValues"
            domain = "ocpp"
            await self.hass.services.async_call(domain, service, data, blocking=False)
            done = True
        except Exception as e:
            _LOGGER.warning("low_level_update_data OCPP: Error %s", e, exc_info=True, stack_info=True)
            done = False

        return done

    # async def _ocpp_reset_charging_profiles(self):
    #
    #     if self.use_ocpp_custom_charging_profile is False:
    #         return True
    #
    #     try:
    #         data: dict[str, Any] = {"devid": self.devid}
    #         service = "clear_profile"
    #         domain = "ocpp"
    #         await self.hass.services.async_call(
    #             domain, service, data, blocking=False
    #         )
    #         done = True
    #     except Exception as e:
    #         _LOGGER.warning(f"_occp_reset_charging_profiles OCPP: Error {e}", exc_info=True, stack_info=True)
    #         done = False
    #
    #     return done

    async def low_level_set_max_charging_current(self, current, time: datetime, blocking=False) -> bool:

        if self.use_ocpp_custom_charging_profile is False:
            return await super().low_level_set_max_charging_current(current, time)

        return await self.low_level_set_charging_current(current, time, blocking)

    async def low_level_set_charging_current(self, current, time: datetime, blocking=False) -> bool:

        # check : https://github.com/lbbrhzn/ocpp/blob/main/docs/Charge_automation.md  seems to be the right way
        # ex: use this during a charge (the transactionId as to be from sensor.charger_b_transaction_id
        #
        # really look at the ocpp code ocppv16.py set_charge_rate ... probably we may prefer use code directly than services
        #
        # it seems it got rejected on Wallbox
        # action: ocpp.set_charge_rate
        # data:
        #   devid: charger_B
        #   conn_id: 1
        #   custom_profile:
        #     transactionId: 0
        #     chargingProfileId: 1 => in fact by default 1000 is used here for max profile (see set_charge_rate)
        #     stackLevel: 0 => the priority of the profile
        #     chargingProfileKind: Relative
        #     chargingProfilePurpose: TxProfile   => TxDefaultProfile could be used too, use ChargePointMaxProfile to set the max
        #     chargingSchedule:
        #       chargingRateUnit: A
        #       chargingSchedulePeriod:
        #         - startPeriod: 0
        #           limit: 16

        # to update the current Offered immediately ... simply do:
        # action: ocpp.trigger_custom_message
        # data:
        #   devid: charger_A
        #   requested_message: "MeterValues"
        #
        #
        # to reset the charging profile:
        # action: ocpp.clear_profile
        # data:
        #   devid: charger_A
        #

        if self.use_ocpp_custom_charging_profile is False:
            return await super().low_level_set_charging_current(current, time)

        # _LOGGER.warning(f"low_level_set_charging_current OCPP: {current}A")
        #
        # state = self.hass.states.get(self.charger_ocpp_transaction_id )
        #
        # if state is None or state.state in [STATE_UNKNOWN, STATE_UNAVAILABLE]:
        #     _LOGGER.warning(f"low_level_set_max_charging_current: OCPP transaction ID not available or in unknown state")
        #     return False
        #
        # try:
        #
        #     data: dict[str, Any] = {"conn_id": 1}
        #     data["devid"] = self.devid
        #     data["custom_profile"] = {
        #         "transactionId": int(state.state),
        #         "chargingProfileId": 1000,
        #         "stackLevel": 0,
        #         "chargingProfilePurpose": "TxDefaultProfile",
        #         "chargingProfileKind": "Relative",
        #         "chargingSchedule": {
        #             "chargingRateUnit": "A",
        #             "chargingSchedulePeriod": [
        #                 {"startPeriod": 0, "limit": int(current)}
        #             ]
        #         }
        #     }
        #
        #     service = "set_charge_rate"
        #     domain = "ocpp"
        #
        #     await self.hass.services.async_call(
        #         domain, service, data, blocking=False
        #     )
        #     done = True
        # except Exception as e:
        #     _LOGGER.warning(f"low_level_set_charging_current OCPP: Error {e}", exc_info=True, stack_info=True)
        #     done = False

        # if done is False:
        #    # fallback to the number entity if any
        #    done = await super().low_level_set_max_charging_current(current, time)

        # return done

        return False

    # def convert_ocpp_current_import_amps_to_W(self, amps: float, attr:dict) -> tuple[float, dict]:
    #
    #     val = amps * self.voltage * self.current_num_phases
    #
    #     new_attr = {}
    #     if attr is not None:
    #         new_attr = dict(attr)
    #
    #     new_attr[ATTR_UNIT_OF_MEASUREMENT] = UnitOfPower.WATT
    #
    #     return val, new_attr

    def low_level_plug_check_now(self, time: datetime) -> tuple[bool | None, datetime]:

        if self.charger_plugged is not None:
            state = self.hass.states.get(self.charger_plugged)
        else:
            state = None

        if state is not None:
            state_time = state.last_updated
        else:
            state_time = time

        if state is None or state.state in [STATE_UNKNOWN, STATE_UNAVAILABLE]:
            res_plugged = None
        else:
            res_plugged = (
                state.state == "off"
            )  # if the car is plugged it won't be seen as "available" in OCPP, so we use "off" to mean "plugged in"

        return res_plugged, state_time

    def get_car_charge_enabled_status_vals(self) -> list[str]:
        return [
            QSOCPPv16v201ChargePointStatus.suspended_ev,
            QSOCPPv16v201ChargePointStatus.charging,
            QSOCPPv16v201ChargePointStatus.suspended_evse,
        ]

    def get_car_plugged_in_status_vals(self) -> list[str]:
        return [
            QSOCPPv16v201ChargePointStatus.preparing,
            QSOCPPv16v201ChargePointStatus.charging,
            QSOCPPv16v201ChargePointStatus.suspended_ev,
            QSOCPPv16v201ChargePointStatus.suspended_evse,
            QSOCPPv16v201ChargePointStatus.ev_connected,
            QSOCPPv16v201ChargePointStatus.finishing,
            QSOCPPv16v201ChargePointStatus.reserved,
        ]

    def get_car_status_unknown_vals(self) -> list[str]:
        return [QSOCPPv16v201ChargePointStatus.unavailable, QSOCPPv16v201ChargePointStatus.faulted]

    def get_car_stopped_asking_current_status_vals(self) -> list[str]:
        return [QSOCPPv16v201ChargePointStatus.suspended_ev]

    def get_car_status_rebooting_vals(self) -> list[str]:
        return [QSOCPPv16v201ChargePointStatus.unavailable]


class QSChargerWallbox(QSChargerGeneric):
    conf_type_name = CONF_TYPE_NAME_QSChargerWallbox

    def __init__(self, **kwargs):
        self.charger_device_wallbox = kwargs.pop(CONF_CHARGER_DEVICE_WALLBOX, None)
        self.charger_wallbox_charging_power = None
        hass: HomeAssistant | None = kwargs.get("hass", None)

        if self.charger_device_wallbox is not None and hass is not None:
            try:
                device_registry_instance = device_registry.async_get(hass)
                device = device_registry_instance.async_get(self.charger_device_wallbox)
            except:
                device = None

            entity_reg = entity_registry.async_get(hass)
            entries = entity_registry.async_entries_for_device(entity_reg, self.charger_device_wallbox)

            kwargs[CONF_CHARGER_MAX_CHARGING_CURRENT_NUMBER] = self._find_charger_entity_id(
                device, entries, "number.", "_maximum_charging_current"
            )
            kwargs[CONF_CHARGER_PAUSE_RESUME_SWITCH] = self._find_charger_entity_id(
                device, entries, "switch.", "_pause_resume"
            )
            self.charger_wallbox_charging_power = self._find_charger_entity_id(
                device, entries, "sensor.", "_charging_power"
            )
            kwargs[CONF_CHARGER_STATUS_SENSOR] = self._find_charger_entity_id(
                device, entries, "sensor.", "_status_description"
            )
            # kwargs[CONF_CHARGER_THREE_TO_ONE_PHASE_SWITCH] = self._find_charger_entity_id(device, entries, "switch.", "_phase_switch")

        super().__init__(**kwargs)

        self.secondary_power_sensor = self.charger_wallbox_charging_power
        self.attach_power_to_probe(self.secondary_power_sensor, transform_fn=self._secondary_power_transform)

        # the wallbox are starting charging right away
        self.initial_num_in_out_immediate = 2
        # self.do_reboot_on_phase_switch = True

    def low_level_plug_check_now(self, time: datetime) -> tuple[bool | None, datetime]:

        state = self.hass.states.get(self.charger_pause_resume_switch)
        if state is not None:
            state_time = state.last_updated
        else:
            state_time = time

        if state is None or state.state in [STATE_UNKNOWN, STATE_UNAVAILABLE]:
            res_plugged = False
        else:
            res_plugged = True

        return res_plugged, state_time

    def low_level_charge_check_now(self, time: datetime) -> bool | None:

        state = self.hass.states.get(self.charger_pause_resume_switch)
        if state is None or state.state in [STATE_UNKNOWN, STATE_UNAVAILABLE]:
            res_charge_check = False
        else:
            res_charge_check = state.state == "on"

        return res_charge_check

    def get_car_charge_enabled_status_vals(self) -> list[str]:
        return [
            WallboxChargerStatus.CHARGING.value,
            WallboxChargerStatus.DISCHARGING.value,
            WallboxChargerStatus.WAITING_FOR_CAR.value,
            WallboxChargerStatus.WAITING.value,
        ]

    def get_car_plugged_in_status_vals(self) -> list[str]:
        return [
            WallboxChargerStatus.CHARGING.value,
            WallboxChargerStatus.DISCHARGING.value,
            WallboxChargerStatus.PAUSED.value,
            WallboxChargerStatus.SCHEDULED.value,
            WallboxChargerStatus.WAITING_FOR_CAR.value,
            WallboxChargerStatus.WAITING.value,
            WallboxChargerStatus.LOCKED_CAR_CONNECTED.value,
            WallboxChargerStatus.WAITING_IN_QUEUE_POWER_SHARING.value,
            WallboxChargerStatus.WAITING_IN_QUEUE_POWER_BOOST.value,
            WallboxChargerStatus.WAITING_MID_FAILED.value,
            WallboxChargerStatus.WAITING_MID_SAFETY.value,
            WallboxChargerStatus.WAITING_IN_QUEUE_ECO_SMART.value,
        ]

    def get_car_stopped_asking_current_status_vals(self) -> list[str]:
        return [WallboxChargerStatus.WAITING_FOR_CAR.value]

    def get_car_status_unknown_vals(self) -> list[str]:
        return [
            WallboxChargerStatus.UNKNOWN.value,
            WallboxChargerStatus.ERROR.value,
            WallboxChargerStatus.DISCONNECTED.value,
            WallboxChargerStatus.UPDATING.value,
        ]

    def get_car_status_rebooting_vals(self) -> list[str]:
        return [
            WallboxChargerStatus.DISCONNECTED.value,
        ]

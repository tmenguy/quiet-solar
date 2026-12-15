import logging
import math
from datetime import datetime, timedelta
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import pytz

from ..const import (
    BATTERY_HYBRID_PV_MARGIN,
    MAX_POWER_INFINITE,
    SOLAR_DUSK_EARLIEST_LOCAL_HOUR,
    SOLAR_DUSK_SUSTAIN_S,
    SOLAR_DUSK_THRESHOLD_W,
    SOLAR_WASTE_CONFIDENCE_FACTOR,
    SOLAR_WASTE_SAFETY_MARGIN_FRACTION,
    SOLAR_WASTE_TRIGGER_THRESHOLD_WH,
    SOLVER_STEP_S,
)
from .battery import Battery
from .commands import (
    CMD_AUTO_GREEN_CAP,
    CMD_AUTO_GREEN_ONLY,
    CMD_FORCE_CHARGE,
    CMD_GREEN_CHARGE_AND_DISCHARGE,
    CMD_GREEN_CHARGE_ONLY,
    CMD_IDLE,
    LoadCommand,
    copy_command,
    copy_command_and_change_type,
    merge_commands,
)
from .constraints import DATETIME_MAX_UTC, LoadConstraint
from .home_utils import add_amps, slot_value_from_time_series
from .load import AbstractLoad

_LOGGER = logging.getLogger(__name__)


class BatteryChargingPower(NamedTuple):
    """Result of `PeriodSolver._battery_get_charging_power`.

    A NamedTuple so call sites unpack by name and a future field is a
    definition-only change (no positional arity sweep). Still a tuple, so
    legacy positional access (`[1]`, `[7]`) keeps working.
    """

    battery_ext_consumption_power: npt.NDArray[np.float64]
    battery_charge: npt.NDArray[np.float64]
    battery_commands: list[LoadCommand | None]
    prices_discharged_energy_buckets: dict[float, float]
    prices_remaining_grid_energy_buckets: dict[float, float]
    excess_solar_energy: float
    remaining_grid_energy: float
    battery_possible_discharge: npt.NDArray[np.float64]
    prices_leak_energy_buckets: dict[float, float]


class PeriodSolver:
    def __init__(
        self,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        tariffs: list[tuple[timedelta, float]] | float | None = None,
        actionable_loads: list[AbstractLoad] = None,
        battery: Battery | None = None,
        pv_forecast: list[tuple[datetime, float]] = None,
        unavoidable_consumption_forecast: list[tuple[datetime, float]] = None,
        step_s: timedelta = timedelta(seconds=SOLVER_STEP_S),
        max_inverter_dc_to_ac_power=None,
    ) -> None:
        """
        :param start_time: datetime: The start time of the period to solve.
        :param end_time: datetime: The end time of the day.
        :param tariffs: list of tuples, each tuple contains the following:
            - float: the price of the period per Wh
            - timedelta: the offset of the start time in a current day
        :param loads: list of AbstractLoad that have some constraint in it and their current states as constraint
        :param pv_forecast: list of time sorted tuples, each tuple contains the following:
            - float: the forecasted power output of the PV, in W
            - datetime: the time of the forecast
        :param unavoidable_consumption_forecast: list time sorted of tuples, each tuple contains the following:
            - float: the forecasted unavoidable power consumption in W
            - datetime: the time of the forecast
        """

        if start_time is None:
            start_time = datetime.now(tz=pytz.UTC)

        if end_time is None:
            end_time = start_time + timedelta(days=1)

        self._start_time = start_time
        self._end_time = end_time
        self._step_s = step_s.total_seconds()
        self._tariffs: list[tuple[datetime, float]] | None = None
        self._loads: list[AbstractLoad] = actionable_loads
        self._pv_forecast: list[tuple[datetime, float]] | None = pv_forecast
        self._ua_forecast: list[tuple[datetime, float]] | None = unavoidable_consumption_forecast
        self._battery = battery
        self._battery_charge_power_by_inverter_AC_clamping = None
        self._max_inverter_dc_to_ac_power = max_inverter_dc_to_ac_power

        if not tariffs:
            self._tariffs = [(start_time, 0.2 / 1000.0)]
        elif isinstance(tariffs, float):
            self._tariffs = [(start_time, tariffs)]
        elif len(tariffs) == 1:
            self._tariffs = [(start_time, tariffs[0][1])]
        else:
            self._tariffs = tariffs

        self._prices_ordered_values: list[float] = sorted(list(set([p[1] for p in self._tariffs])))

        # first lay off the time scales and slots, to match the constraints and tariffs timelines
        self._time_slots, self._active_constraints = self.create_time_slots(self._start_time, self._end_time)
        self._prices, self._durations_s, self._available_power, ua_consumption, pv_consumption = (
            self.create_power_slots(self._time_slots)
        )
        self._solar_production = pv_consumption
        self._total_consumed_power = ua_consumption.copy()
        self._ua_consumption = ua_consumption

        self._battery_charge_power_by_inverter_AC_clamping = None

        # fill the battery if we do have some production clamping at inverter level
        if not (
            self._battery is None
            or self._battery.is_dc_coupled is False
            or max_inverter_dc_to_ac_power is None
            or max_inverter_dc_to_ac_power == MAX_POWER_INFINITE
        ):
            self._battery_charge_power_by_inverter_AC_clamping = np.maximum(
                pv_consumption - max_inverter_dc_to_ac_power, 0
            )
            # reduce the available power to what is really available for the home: it is clamped by the maximum capacity of the inverter
            self._available_power = self._available_power + self._battery_charge_power_by_inverter_AC_clamping

        if max_inverter_dc_to_ac_power is not None:
            # Clamp so values are >= -max_inverter_dc_to_ac_power (limit excess production magnitude, in case of battery it is covered by the above)
            self._available_power = np.maximum(self._available_power, -float(max_inverter_dc_to_ac_power))

        self._available_power_no_battery = self._available_power.copy()

        if pv_forecast is None:
            _LOGGER.warning("PeriodSolver: NO SOLAR FORECAST FROM INPUT")
        else:
            s = sum([v for t, v in pv_forecast])
            if s == 0.0:
                _LOGGER.warning("PeriodSolver: NO AVAILABLE SOLAR 0 SUM")

        if unavoidable_consumption_forecast is None:
            _LOGGER.warning("PeriodSolver: NO UA FORECAST FROM INPUT")
        else:
            s = sum([v for t, v in unavoidable_consumption_forecast])
            if s == 0.0:
                _LOGGER.warning("PeriodSolver: NO AVAILABLE UA 0 SUM")

        if np.sum(self._available_power) == 0.0:
            _LOGGER.warning("PeriodSolver: NO AVAILABLE POWER 0 SUM")
        elif np.min(self._available_power) >= 0:
            _LOGGER.warning("PeriodSolver: NO AVAILABLE POWER ... MINIMUM IS POSITIVE, NO POWER TO CONSUME")

        # initial max_possible_production: solar + battery possible discharge when a battery is present
        bat_possible_discharge = None
        if self._battery is not None:
            bat_possible_discharge = self._battery_get_charging_power().battery_possible_discharge
        self._max_possible_production = self._compute_max_possible_production(
            battery_possible_discharge=bat_possible_discharge,
        )

        self._load_power_usage_for_test = None
        self._battery_power_external_consumption_for_test = None
        self._loads_energy_and_time_consumption_for_test = None
        self._constraints_for_test = None

    def _add_consumption_delta_power(self, delta_power: npt.NDArray[np.float64]) -> None:
        """Atomically update both _available_power and _total_consumed_power.

        Every place that modifies _available_power for load consumption must use
        this method to keep the two arrays in sync.  Battery-only operations
        (charge / discharge) should still modify _available_power directly.
        """
        self._available_power = self._available_power + delta_power
        self._available_power_no_battery = self._available_power_no_battery + delta_power
        self._total_consumed_power = self._total_consumed_power + delta_power

    def _compute_max_possible_production(
        self,
        battery_possible_discharge: npt.NDArray[np.float64] | None = None,
    ) -> npt.NDArray[np.float64]:
        """Compute per-slot maximum production power in watts.

        The result depends on the coupling type:
        DC-coupled battery:
            min(pv + possible, inverter_limit)
        AC-coupled battery :
            min(pv, inverter_limit) + possible)
        """
        num_slots = len(self._available_power)

        pv = self._solar_production  # raw solar
        inverter_limit = self._max_inverter_dc_to_ac_power

        # No inverter limit → no production ceiling to guard against; loads draw from grid
        if inverter_limit is None:
            return np.full(num_slots, np.inf, dtype=np.float64)

        if self._battery is not None and self._battery.is_dc_coupled:
            if battery_possible_discharge is not None:
                result = pv + battery_possible_discharge
            else:
                result = pv

            result = np.minimum(result, float(inverter_limit))
        else:
            result = np.minimum(pv, float(inverter_limit))

            if battery_possible_discharge is not None:
                result = result + battery_possible_discharge

        _LOGGER.debug(
            "max_possible_production: slots=%s, min=%.0f, max=%.0f, has_battery=%s",
            num_slots,
            float(np.min(result)),
            float(np.max(result)),
            battery_possible_discharge is not None,
        )

        return result

    def create_time_slots(
        self, start_time: datetime, end_time: datetime
    ) -> tuple[list[datetime], list[LoadConstraint]]:
        """
        Create the time slots for the forecast.

        Args:
            start_time: datetime: The start time of the solving period.
            end_time: datetime: The end time of the solving period.

        Returns:
            list: A list of time slots.
        """

        # gather all anchor point first:
        anchors = set()
        anchors.add(start_time)
        anchors.add(end_time)
        for tariff in self._tariffs:
            if tariff[0] >= start_time and tariff[0] <= end_time:
                anchors.add(tariff[0])

        active_constraints = []
        for load in self._loads:
            constraints = load.get_for_solver_constraints(start_time, end_time)
            for constraint in constraints:
                if constraint.end_of_constraint != DATETIME_MAX_UTC and constraint.end_of_constraint <= end_time:
                    anchors.add(constraint.end_of_constraint)
                active_constraints.append(constraint)

        core_anchors = sorted(list(anchors))

        for i in range(len(core_anchors) - 1):
            begin_slot = core_anchors[i]
            end_slot = core_anchors[i + 1]
            slots_s = (end_slot - begin_slot).total_seconds()

            num_slots = int(slots_s // self._step_s)

            if num_slots > 0:
                left_over = slots_s % self._step_s
                if left_over < self._step_s // 3:
                    # merge the last one with the previous one
                    num_slots -= 1

                for j in range(num_slots):
                    anchors.add(begin_slot + timedelta(seconds=(j + 1) * self._step_s))

        anchors = sorted(list(anchors))

        return anchors, active_constraints

    def create_power_slots(
        self, anchors: list[datetime]
    ) -> tuple[
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]:
        """Create the power slots for the forecast.

        Args:
            anchors: The list of time slots.

        Returns:
            Tuple of (prices, durations_s, available_power, ua_consumption, pv_consumption).
        """
        num = len(anchors) - 1
        prices: npt.NDArray[np.float64] = np.zeros(num, dtype=np.float64)
        durations_s: npt.NDArray[np.float64] = np.zeros(num, dtype=np.float64)
        available_power: npt.NDArray[np.float64] = np.zeros(num, dtype=np.float64)
        ua_consumption: npt.NDArray[np.float64] = np.zeros(num, dtype=np.float64)
        pv_consumption: npt.NDArray[np.float64] = np.zeros(num, dtype=np.float64)

        # anchors contain start stop and everything needed to create the slots
        i_tariff = 0
        i_ua = -1  # the latest entry used in the previous slot
        if self._ua_forecast and self._ua_forecast[0][0] < anchors[0]:
            while i_ua < len(anchors) - 1 and self._ua_forecast[i_ua + 1][0] <= anchors[0]:
                i_ua += 1

        i_pv = -1
        if self._pv_forecast and self._pv_forecast[0][0] < anchors[0]:
            while i_pv < len(anchors) - 1 and self._pv_forecast[i_pv + 1][0] <= anchors[0]:
                i_pv += 1

        for i in range(num):
            begin_slot = anchors[i]
            end_slot = anchors[i + 1]

            slots_s = (end_slot - begin_slot).total_seconds()
            durations_s[i] = slots_s

            # by construction slots have been computed to be inside core anchors ie always inside the same tariff
            # < end_slot and not <= end_slot because we don't want to get the next tarif as the slot is inside
            while i_tariff < len(self._tariffs) - 1 and self._tariffs[i_tariff + 1][0] < end_slot:
                i_tariff += 1

            prices[i] = self._tariffs[i_tariff][1]

            # now compute the best power for the slots
            i_ua, ua_power = slot_value_from_time_series(self._ua_forecast, begin_slot, end_slot, i_ua)
            i_pv, pv_power = slot_value_from_time_series(
                self._pv_forecast, begin_slot, end_slot, i_pv, geometric_smoothing=True
            )  # solar prediction can be smoothed a bit

            available_power[i] = ua_power - pv_power
            ua_consumption[i] = ua_power
            pv_consumption[i] = pv_power

        return prices, durations_s, available_power, ua_consumption, pv_consumption

    def _merge_commands_slots_for_load(
        self, loads, constraint, first_slot, last_slot, new_command_list, prio_on_new=False
    ):

        if new_command_list is None:
            return

        load = constraint.load

        default_cmd = CMD_IDLE
        if constraint.support_auto:
            # if the constraint supports auto, we should use the auto green command as default
            default_cmd = CMD_AUTO_GREEN_ONLY

        existing_cmds: list[LoadCommand | None] = loads.get(load, None)

        if existing_cmds is None:
            existing_cmds = [None] * len(new_command_list)

        for s in range(len(new_command_list)):
            new_cmd = new_command_list[s]

            prev_cmd = existing_cmds[s]

            if prev_cmd is not None:
                prev_cmd_amps = load.get_phase_amps_from_power_for_budgeting(prev_cmd.power_consign)

                if not prev_cmd.is_off_or_idle() or prev_cmd.power_consign != 0:
                    piloted_delta_power = load.update_demanding_clients_for_piloted_devices_for_budget(s, add=False)
                    if piloted_delta_power > 0:
                        piloted_amps = load.get_phase_amps_from_power_for_piloted_budgeting(piloted_delta_power)
                        prev_cmd_amps = add_amps(prev_cmd_amps, piloted_amps)

                # put back the amps in the available amps
                load.update_available_amps_for_group(s, prev_cmd_amps, add=True)

            if prev_cmd is None:
                prev_cmd = copy_command(default_cmd)

            cmd = None

            if new_cmd is None:
                cmd = prev_cmd
            elif prio_on_new:
                cmd = new_cmd

            if cmd is None:
                cmd = merge_commands(prev_cmd, new_cmd)

            cmd_amps = load.get_phase_amps_from_power_for_budgeting(cmd.power_consign)

            if not cmd.is_off_or_idle() or cmd.power_consign != 0:
                piloted_delta_power = load.update_demanding_clients_for_piloted_devices_for_budget(s, add=True)
                if piloted_delta_power > 0:
                    piloted_amps = load.get_phase_amps_from_power_for_piloted_budgeting(piloted_delta_power)
                    cmd_amps = add_amps(cmd_amps, piloted_amps)

            # consume the amps in the available amps
            load.update_available_amps_for_group(s, cmd_amps, add=False)

            existing_cmds[s] = copy_command(cmd)

        loads[load] = existing_cmds

    @staticmethod
    def _leak_normalize_discharged_buckets(
        prices_discharged_energy_buckets: dict, prices_leak_energy_buckets: dict
    ) -> dict:
        """Subtract the incompressible leak from the discharged buckets, once.

        Mutates and returns `prices_discharged_energy_buckets`, leaving only the
        **compressible** discharge the price-bucket optimizer may redistribute.
        Must be called exactly once, BEFORE the (revisiting) allocation loop —
        subtracting inside the loop would double-count on cheap-bucket revisits.
        The `max(0.0, ...)` guards floating-point drift; a leak can never exceed
        its own slot's discharge, so a well-formed bucket never underflows.
        """
        for leak_price, leak_energy in prices_leak_energy_buckets.items():
            prices_discharged_energy_buckets[leak_price] = max(
                0.0, prices_discharged_energy_buckets.get(leak_price, 0.0) - leak_energy
            )
        return prices_discharged_energy_buckets

    def _battery_get_charging_power(
        self,
        limited_discharge_per_price=None,
        existing_battery_commands=None,
    ):
        """Simulate the battery over the horizon under the given commands.

        The battery physics applies the one-way efficiency on every lossy flow
        (QS-463 D1). ``battery_charge`` is stored Wh; the discharged and leak
        buckets and the ``limited_discharge_per_price`` budgets are Wh
        delivered to the house (D5). A non-forced command's ``power_consign``
        is the external power of the slot (D12).
        """
        available_power_list = self._available_power_no_battery
        max_inverter_dc_to_ac_power = self._max_inverter_dc_to_ac_power
        num = len(available_power_list)
        battery_ext_consumption_power = np.zeros(num, dtype=np.float64)
        battery_charge = np.zeros(num, dtype=np.float64)
        battery_possible_discharge = np.zeros(num, dtype=np.float64)
        if existing_battery_commands is None:
            battery_commands = [None] * num
        else:
            battery_commands = existing_battery_commands
        prices_discharged_energy_buckets = {}
        prices_remaining_grid_energy_buckets = {}
        prices_leak_energy_buckets = {}
        remaining_grid_energy = 0
        excess_solar_energy = 0

        if self._battery:
            # outage safety floor: minimum discharge power the battery keeps
            # available even under a discharge-limiting command (default 0)
            floor_discharge_power = float(self._battery.min_discharging_power)
            e = self._battery.one_way_efficiency

            init_battery_charge = self._battery.current_charge
            if init_battery_charge is None:
                init_battery_charge = self._battery.get_value_empty()

            prev_battery_charge = init_battery_charge

            for i in range(len(available_power_list)):
                if battery_commands[i] is None:
                    battery_commands[i] = copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE)

                # as the clamping happened no matter what
                clamped_charge_power = 0.0
                if self._battery_charge_power_by_inverter_AC_clamping is not None:
                    clamped_charge_power = float(self._battery_charge_power_by_inverter_AC_clamping[i])

                is_forced = battery_commands[i].is_like(CMD_FORCE_CHARGE)
                if is_forced:
                    # QS-457 D7: the forced consign is the TOTAL charge power,
                    # simulated with the real available power (coupling physics)
                    available_power = float(available_power_list[i])
                    charging_power, consumption_power, max_possible_discharge = self._battery.get_forced_charger_power(
                        battery_commands[i].power_consign,
                        available_power,
                        float(self._solar_production[i]),
                        clamped_charge_power,
                        max_inverter_dc_to_ac_power,
                        float(self._durations_s[i]),
                        prev_battery_charge,
                    )
                else:
                    if battery_commands[i].is_like(CMD_GREEN_CHARGE_ONLY):
                        # discharge capped at the outage safety floor F (0 by default):
                        # surplus slots keep the negative surplus, demand slots cap at F
                        available_power = min(float(available_power_list[i]), floor_discharge_power)
                    else:
                        available_power = float(available_power_list[i])

                    charging_power, consumption_power, max_possible_discharge = self._battery.get_charger_power(
                        available_power,
                        clamped_charge_power,
                        max_inverter_dc_to_ac_power,
                        float(self._durations_s[i]),
                        prev_battery_charge,
                        solar_production=float(self._solar_production[i]),
                    )

                battery_ext_consumption_power[i] = consumption_power
                battery_possible_discharge[i] = max_possible_discharge

                duration_s = float(self._durations_s[i])
                charged_energy = (charging_power * duration_s) / 3600.0

                # D12: a non-forced consign is the external power — the DC-bus
                # charge on a charging DC-coupled battery (stored as is), else
                # the house-side consumption of the battery
                if self._battery.is_dc_coupled and charging_power > 0.0:
                    external_power = charging_power
                else:
                    external_power = consumption_power

                # D5: energy delivered to the house by a discharging slot
                delivered_energy = 0.0
                if charged_energy < 0.0:
                    delivered_energy = (max(0.0, -consumption_power) * duration_s) / 3600.0

                # incompressible leak: the slice of a slot's delivery that flows
                # even under a flipped (green-charge-only) command, bounded by the
                # floor F over the slot duration. Idempotent under the flip clamp
                # below, so it is computed once here with the pre-flip value.
                leak_energy = min(delivered_energy, floor_discharge_power * duration_s / 3600.0)

                if limited_discharge_per_price is not None:
                    limit_discharge = limited_discharge_per_price.get(self._prices[i], None)
                    if limit_discharge is not None:
                        # flip when the COMPRESSIBLE delivery (delivered - leak)
                        # exhausts the budget — the leak is incompressible and flows
                        # regardless. The flip condition uses the pre-clamp value.
                        if limit_discharge - (delivered_energy - leak_energy) <= 0.0:
                            # forbid the compressible discharge (keep it for higher
                            # prices) but keep the incompressible leak: F delivered,
                            # F / e stored
                            delivered_energy = leak_energy
                            charged_energy = max(charged_energy, -leak_energy / e)
                            charging_power = max(charging_power, -floor_discharge_power / e)
                            external_power = max(external_power, -floor_discharge_power)
                            battery_commands[i] = copy_command(CMD_GREEN_CHARGE_ONLY)

                        # debit only the delivery that SURVIVES the flip (post-clamp):
                        # a flipped slot keeps only its leak, so it consumes no budget
                        # and the residual stays available for later same-price slots.
                        # Reduces exactly to the pre-QS-349 behaviour at F = 0.
                        limited_discharge_per_price[self._prices[i]] = max(
                            0.0, limit_discharge - (delivered_energy - leak_energy)
                        )

                if not is_forced:
                    # a forced slot keeps its consign (QS-457 D7)
                    battery_commands[i].power_consign = external_power

                if charged_energy < 0.0:
                    prices_discharged_energy_buckets[self._prices[i]] = (
                        prices_discharged_energy_buckets.get(self._prices[i], 0.0) + delivered_energy
                    )
                    prices_leak_energy_buckets[self._prices[i]] = (
                        prices_leak_energy_buckets.get(self._prices[i], 0.0) + leak_energy
                    )

                # U10: `available_power` is the battery-dispatch input, not physical
                # grid demand — for a flipped CMD_GREEN_CHARGE_ONLY demand slot it is
                # already capped at F, so the resulting `prices_remaining_grid_energy_buckets`
                # / `remaining_grid_energy` report DISPATCH-relative, not physical, grid
                # energy (understating a flipped slot by `net_load − F`). Harmless today
                # (pass-1 decision inputs are flip-free; the allocation loop re-adds
                # removed energy explicitly), but do NOT consume these buckets from a call
                # whose battery_commands already contain CMD_GREEN_CHARGE_ONLY on demand
                # slots without re-deriving the physical residual. The same asymmetry
                # applies to a slot flipped WITHIN this pass: its `grid_nrj` uses the
                # pre-flip (uncapped) `available_power`, so a re-simulation with the
                # resulting commands caps that slot at F and its own price bucket
                # differs between plan and recompute (W4).
                grid_nrj = ((available_power + consumption_power) * float(self._durations_s[i])) / 3600.0
                if grid_nrj > 0:
                    # we will ask it from the grid:
                    remaining_grid_energy += grid_nrj
                    prices_remaining_grid_energy_buckets[self._prices[i]] = (
                        prices_remaining_grid_energy_buckets.get(self._prices[i], 0.0) + grid_nrj
                    )
                elif grid_nrj < 0:
                    excess_solar_energy = excess_solar_energy - grid_nrj

                battery_charge[i] = prev_battery_charge + charged_energy
                prev_battery_charge = battery_charge[i]

        return BatteryChargingPower(
            battery_ext_consumption_power=battery_ext_consumption_power,
            battery_charge=battery_charge,
            battery_commands=battery_commands,
            prices_discharged_energy_buckets=prices_discharged_energy_buckets,
            prices_remaining_grid_energy_buckets=prices_remaining_grid_energy_buckets,
            excess_solar_energy=excess_solar_energy,
            remaining_grid_energy=remaining_grid_energy,
            battery_possible_discharge=battery_possible_discharge,
            prices_leak_energy_buckets=prices_leak_energy_buckets,
        )

    # ------------------------------------------------------------------
    # QS-457: off-peak grid charge of the battery (CMD_FORCE_CHARGE)
    # ------------------------------------------------------------------

    def _grid_charge_amps_caps(self) -> list[float]:
        """Per-slot max battery power (W) left by the amps budget (D2b); inf when unbudgeted."""
        battery = self._battery
        num_slots = len(self._durations_s)
        group = battery.father_device or battery.home
        budget = getattr(group, "available_amps_for_group", None) if group is not None else None
        if budget is None:
            return [math.inf] * num_slots
        unit = battery.get_phase_amps_from_power_for_budgeting(1.0)
        caps: list[float] = []
        for i in range(num_slots):
            slot_budget = budget[i] if i < len(budget) else None
            if slot_budget is None:
                caps.append(math.inf)
                continue
            caps.append(min(float(slot_budget[ph]) / float(unit[ph]) for ph in range(3) if unit[ph] > 0))
        return caps

    @staticmethod
    def _water_fill_level(caps: list[float], durations_s: list[float], energy_wh: float) -> float:
        """Level L with sum(min(L, cap_i) * dur_i / 3600) == energy_wh (D12); max cap if unreachable."""
        order = sorted(range(len(caps)), key=lambda j: caps[j])
        remaining = energy_wh
        remaining_dur_h = sum(durations_s) / 3600.0
        level = 0.0
        for j in order:
            step_energy = (caps[j] - level) * remaining_dur_h
            if step_energy >= remaining:
                return level + remaining / remaining_dur_h
            remaining -= step_energy
            level = caps[j]
            remaining_dur_h -= durations_s[j] / 3600.0
        return level

    def _plan_grid_charge(self, battery_commands: list[LoadCommand | None]) -> list[LoadCommand | None]:
        """Plan CMD_FORCE_CHARGE slots in the off-peak windows preceding a peak (QS-457 D1).

        Analytical pass: hold baseline (D1c) -> peak deficits -> nearest preceding
        off-peak window (D1d) -> transfer capped by the forward battery headroom ->
        chronological allocation, displacement of hybrid PV first then grid (D7b),
        grid part water-filled at a constant quantised level (D2, D12). Returns a
        new command list; a window with nothing forced keeps its commands.
        """
        battery = self._battery
        e = battery.one_way_efficiency
        p_low = self._prices_ordered_values[0]
        if p_low >= e * self._prices_ordered_values[-1]:
            # not even displaced PV is profitable after the efficiency loss (D5)
            return battery_commands

        num_slots = len(self._durations_s)
        is_low = [abs(float(self._prices[i]) - p_low) < 1e-9 for i in range(num_slots)]
        windows: list[tuple[int, int]] = []
        for i in range(num_slots):
            if is_low[i]:
                if windows and windows[-1][1] == i - 1:
                    windows[-1] = (windows[-1][0], i)
                else:
                    windows.append((i, i))

        amps_caps = self._grid_charge_amps_caps()
        result = [copy_command(c) for c in battery_commands]
        for w_idx, (w_start, w_end) in enumerate(windows):
            targets_end = windows[w_idx + 1][0] if w_idx + 1 < len(windows) else num_slots
            if w_end + 1 >= targets_end:
                continue
            planned = self._plan_grid_charge_window(result, w_start, w_end, targets_end, e, p_low, amps_caps)
            if planned is not None:
                result = planned
        return result

    def _plan_grid_charge_window(
        self,
        result: list[LoadCommand | None],
        w_start: int,
        w_end: int,
        targets_end: int,
        e: float,
        p_low: float,
        amps_caps: list[float],
    ) -> list[LoadCommand | None] | None:
        """Plan one off-peak window [w_start, w_end] for the peak slots up to targets_end (exclusive)."""
        battery = self._battery
        q = float(battery.grid_charge_quantum_w)
        full = battery.get_value_full()
        empty = battery.get_value_empty()
        inv_limit = self._max_inverter_dc_to_ac_power
        has_inv_limit = inv_limit is not None and inv_limit != MAX_POWER_INFINITE
        inv = float(inv_limit) if has_inv_limit else math.inf
        dur = [float(d) for d in self._durations_s]

        def ceil_q(x: float) -> float:
            return math.ceil(x / q - 1e-9) * q

        def floor_q(x: float) -> float:
            return math.floor(x / q + 1e-9) * q

        def round_q(x: float) -> float:
            return math.floor(x / q + 0.5) * q

        # 1. hold baseline (D1c), on the battery physics of the published trajectory (QS-463 D6)
        hold = [copy_command(c) for c in result]
        for i in range(w_start, w_end + 1):
            hold[i] = copy_command(CMD_GREEN_CHARGE_ONLY)
        bcp = self._battery_get_charging_power(existing_battery_commands=hold)
        charge = [float(c) for c in bcp.battery_charge]
        init_charge = battery.current_charge
        if init_charge is None:
            init_charge = empty

        def prev_charge(i: int) -> float:
            return charge0[i - 1] if i > 0 else init_charge

        charge0 = list(charge)
        signed = [(charge0[i] - prev_charge(i)) * 3600.0 / dur[i] for i in range(len(dur))]

        # 2. deficits
        deficits: list[tuple[int, float, bool]] = []
        for k in range(w_end + 1, targets_end):
            price_k = float(self._prices[k])
            grid_k = (float(self._available_power_no_battery[k]) + float(bcp.battery_ext_consumption_power[k])) * (
                dur[k] / 3600.0
            )
            if grid_k <= 0.0 or p_low >= e * price_k or charge0[k] > empty + 1.0:
                continue
            if result[k] is None or not result[k].is_like(CMD_GREEN_CHARGE_AND_DISCHARGE):
                continue
            dc_limit = math.inf
            if battery.is_dc_coupled and has_inv_limit:
                dc_limit = max(0.0, inv - float(self._solar_production[k]))
            headroom = min(battery.max_discharging_power, dc_limit)
            already = e * max(0.0, prev_charge(k) - charge0[k])
            coverable = max(0.0, min(grid_k, headroom * dur[k] / 3600.0 - already))
            if coverable <= 0.0:
                continue
            deficits.append((k, coverable / e, p_low < e * e * price_k))

        if not deficits:
            return None

        # 3. slot caps
        window = list(range(w_start, w_end + 1))
        base: dict[int, float] = {}
        cap: dict[int, float] = {}
        sunny: dict[int, bool] = {}
        forceable: dict[int, bool] = {}
        for i in window:
            pv_i = float(self._solar_production[i])
            tot_cap = min(battery.max_charging_power, amps_caps[i])
            sunny[i] = battery.is_dc_coupled and pv_i >= q
            if sunny[i]:
                base[i] = ceil_q(pv_i * (1.0 + BATTERY_HYBRID_PV_MARGIN))
                cap[i] = min(tot_cap - base[i], pv_i + inv - base[i])
                no_load = float(self._total_consumed_power[i]) - float(self._ua_consumption[i]) <= 1e-6
                forceable[i] = cap[i] >= 0.0 and no_load
            else:
                # an AC base is the hold's external intake (stored / e, QS-463 D6), rounded
                # up so a forced slot never stores less than its hold
                base[i] = ceil_q(max(0.0, signed[i]) / e) if not battery.is_dc_coupled else 0.0
                cap[i] = tot_cap - base[i]
                if battery.is_dc_coupled:
                    cap[i] = min(cap[i], inv)
                forceable[i] = cap[i] >= 0.0

        disp_gain = {
            i: max(0.0, float(self._solar_production[i]) + e * (base[i] - float(self._solar_production[i])) - signed[i])
            * dur[i]
            / 3600.0
            for i in window
            if sunny[i] and forceable[i]
        }
        disp_cap = sum(disp_gain.values())
        free_cap = sum(max(0.0, -signed[i]) * dur[i] / 3600.0 for i in window if forceable[i] and not sunny[i])
        grid_cap = e * sum(max(0.0, cap[i]) * dur[i] / 3600.0 for i in window if forceable[i])

        # 4. transfer, chronological over the deficits
        used_disp = 0.0
        used_grid = 0.0
        last_served = None
        for k, need, grid_eligible in deficits:
            avail = disp_cap - used_disp
            if grid_eligible:
                avail += free_cap + grid_cap - used_grid
            room = min(full - charge[i] for i in range(w_start, k))
            transfer = min(need, avail, room)
            if transfer <= 1e-9:
                continue
            from_disp = min(transfer, disp_cap - used_disp)
            used_disp += from_disp
            used_grid += transfer - from_disp
            for i in range(w_start, k):
                charge[i] += transfer
            last_served = k

        if last_served is None:
            return None

        # 5. commands
        planned = [copy_command(c) for c in result]
        forced_any = False
        if used_grid <= 1e-9:
            # displacement only: latest-first, skipping a slot beyond the remaining headroom
            selected_gain = 0.0
            for j in sorted((i for i in window if i in disp_gain), reverse=True):
                if selected_gain >= used_disp - 1e-9:
                    break
                headroom_j = min(full - charge0[i] for i in range(j, last_served)) - selected_gain
                if disp_gain[j] > headroom_j + 1e-9 or disp_gain[j] <= 0.0:
                    continue
                selected_gain += disp_gain[j]
                planned[j] = LoadCommand(command=CMD_FORCE_CHARGE.command, power_consign=base[j])
                forced_any = True
        else:
            # F-016: a slot's free credit (its held floor) is only realised when that slot
            # is forced (grid part >= q). While a non-forced slot still counts credit, drop
            # it (earliest first): its credit becomes grid energy, concentrated on fewer slots.
            fill = [i for i in window if forceable[i]]
            while True:
                credit = sum(max(0.0, -signed[i]) * dur[i] / 3600.0 for i in fill if not sunny[i])
                grid_energy = max(0.0, (used_grid - credit) / e)
                level = self._water_fill_level([max(0.0, cap[i]) for i in fill], [dur[i] for i in fill], grid_energy)
                deltas = {i: min(round_q(min(level, cap[i])), floor_q(cap[i])) for i in fill}
                weak_with_credit = [i for i in fill if not sunny[i] and deltas[i] < q and signed[i] < 0.0]
                if not weak_with_credit:
                    break
                fill.remove(weak_with_credit[0])
            for i in fill:
                if sunny[i] or deltas[i] >= q:
                    planned[i] = LoadCommand(command=CMD_FORCE_CHARGE.command, power_consign=base[i] + deltas[i])
                    forced_any = True

        if not forced_any:
            return None

        for i in window:
            if not planned[i].is_like(CMD_FORCE_CHARGE):
                planned[i] = copy_command(CMD_GREEN_CHARGE_ONLY)
        _LOGGER.info(
            "_plan_grid_charge: window %s -> %s, displaced %.0f Wh, grid %.0f Wh (stored)",
            self._time_slots[w_start],
            self._time_slots[w_end],
            used_disp,
            used_grid,
        )
        return planned

    def _find_next_dusk_idx(self) -> int | None:
        """Return the index of the first slot in the sustained low-pv tail.

        Scans forward and returns the first slot index `i` such that:
        - some earlier slot had pv >= SOLAR_DUSK_THRESHOLD_W (have_seen_sun guard),
        - the local hour at slot i is >= SOLAR_DUSK_EARLIEST_LOCAL_HOUR,
        - pv stays below SOLAR_DUSK_THRESHOLD_W for a contiguous run summing to
          >= SOLAR_DUSK_SUSTAIN_S of duration.

        Returns None when no such slot exists (cloudy-all-day, or run begins
        post-sunset).

        Precondition: all ``self._time_slots[i]`` MUST be timezone-aware
        datetimes.  Naive datetimes would silently inherit OS-local tz
        semantics in ``astimezone(tz=None)``.

        Note: dusk detection is biased LATER than reality when a
        sustained low-pv run starts before SOLAR_DUSK_EARLIEST_LOCAL_HOUR.
        The pre-EARLIEST slots are skipped (not accumulated into the
        sustain budget), so the return value may overshoot the actual
        dusk transition by up to
        ``SOLAR_DUSK_EARLIEST_LOCAL_HOUR - run_start_hour`` minutes.
        This bias widens the waste-counting horizon, which is the
        intended direction on big-sun days.
        """
        num_slots: int = len(self._durations_s)
        pv: npt.NDArray[np.float64] = self._solar_production
        durations: npt.NDArray[np.float64] = self._durations_s
        time_slots: list[datetime] = self._time_slots

        have_seen_sun = False
        i = 0
        while i < num_slots:
            if float(pv[i]) >= SOLAR_DUSK_THRESHOLD_W:
                have_seen_sun = True
                i += 1
                continue
            if not have_seen_sun:
                i += 1
                continue
            if time_slots[i].tzinfo is None:
                raise ValueError(
                    "time_slots[i] must be tz-aware; start_time should be set with tzinfo for correct dusk detection."
                )
            if time_slots[i].astimezone(tz=None).hour < SOLAR_DUSK_EARLIEST_LOCAL_HOUR:
                i += 1
                continue
            sustained_s = 0.0
            j = i
            while j < num_slots and float(pv[j]) < SOLAR_DUSK_THRESHOLD_W:
                sustained_s += float(durations[j])
                if sustained_s >= SOLAR_DUSK_SUSTAIN_S:
                    return i
                j += 1
            # Sun-spike fallthrough: when the inner sustain loop exits
            # because `pv[j] >= threshold`, mark have_seen_sun for that
            # slot explicitly.  The outer loop's pv>=threshold branch
            # also sets this flag, but the explicit set here avoids
            # relying on outer-loop ordering and keeps this branch
            # self-contained.
            if j < num_slots:
                have_seen_sun = True
            i = j + 1
        return None

    def _compute_expected_solar_waste(
        self,
        battery_charge: npt.NDArray[np.float64],
    ) -> tuple[float, int | None, int | None]:
        """Compute the expected solar waste over the day until dusk.

        Sums per-slot waste — AC excess fed back to grid PLUS DC-clamping at
        the inverter — across slots where the battery is full (so the energy
        is truly unrecoverable).  Returns the tuple
        ``(expected_waste_wh, first_surplus_idx, last_surplus_idx)``.

        - ``expected_waste_wh``: total waste in Wh across the considered
          horizon.
        - ``first_surplus_idx`` / ``last_surplus_idx``: first/last slot
          index where ``waste_w > 0`` AND ``is_value_full``; both ``None``
          when no such slot exists.

        The iteration upper bound (dusk slot or ``num_slots - 1``) is an
        internal detail of this helper and is not exposed in the return
        tuple.

        Battery-fullness is tested via the same ``possible_charge``-clamped
        trajectory as the rest of the solver (see
        ``Battery.get_charger_power``), so numeric drift cannot fake a
        false positive.

        Precondition: ``len(battery_charge) == len(self._durations_s)``.
        """
        num_slots: int = len(self._durations_s)
        if len(battery_charge) != num_slots:
            raise ValueError(f"battery_charge length {len(battery_charge)} does not match slot count {num_slots}.")
        battery = self._battery
        if battery is None:
            return 0.0, None, None

        dusk_idx = self._find_next_dusk_idx()
        horizon_idx: int = dusk_idx if dusk_idx is not None else num_slots - 1
        end = horizon_idx + 1

        # Build the "battery is full" mask via the canonical
        # `Battery.is_value_full` method so the test semantic stays in
        # sync with the rest of the solver (the method also handles
        # value_full <= 0 edge cases).
        full_mask = np.array(
            [battery.is_value_full(float(battery_charge[i])) for i in range(end)],
            dtype=bool,
        )

        ac_excess = np.maximum(0.0, -self._available_power[:end])
        clamp_array = self._battery_charge_power_by_inverter_AC_clamping
        # Defensive np.maximum(0.0, ...): a negative DC clamp value
        # would reduce waste below the true AC-excess level and
        # under-trigger the surplus block.  Today the inverter-clamp
        # array is always >= 0, but a defensive wrap protects against
        # future regressions (review fix #04 should-fix #5).
        clamp_raw = clamp_array[:end] if clamp_array is not None else np.zeros(end, dtype=np.float64)
        clamp = np.maximum(0.0, clamp_raw)
        waste_w = ac_excess + clamp

        contributing = full_mask & (waste_w > 0.0)
        expected_waste_wh = float(np.sum(waste_w * contributing * self._durations_s[:end] / 3600.0))

        contributing_idx = np.flatnonzero(contributing)
        if contributing_idx.size == 0:
            first_surplus_idx: int | None = None
            last_surplus_idx: int | None = None
        else:
            first_surplus_idx = int(contributing_idx[0])
            last_surplus_idx = int(contributing_idx[-1])

        return expected_waste_wh, first_surplus_idx, last_surplus_idx

    def _build_surplus_probe_constraints(
        self,
        constraints_evolution: dict,
        constraints_bounds: dict,
        probe_window_start: int,
        is_off_grid: bool,
    ) -> list[tuple[LoadConstraint, float]]:
        """Build the list of (constraint, score) tuples for the surplus
        pre-discharge probe.

        Skips constraints that were already fully met before the probe
        window opens (no point reclaiming for an already-completed past).
        Skips best-effort-only loads when running off-grid.
        """
        constraints: list[tuple[LoadConstraint, float]] = []
        for c in self._active_constraints:
            c_now = constraints_evolution.get(c, c)
            if is_off_grid and c.load.is_best_effort_only_load():
                continue
            _first_slot, _last_slot, _min_idx, max_idx_with_energy_impact = constraints_bounds.get(
                c, (None, None, -1, -1)
            )
            if c_now.is_constraint_met() and max_idx_with_energy_impact < probe_window_start:
                # already met before window, don't bother
                continue
            constraints.append((c, c.score(self._start_time)))
        return constraints

    def _battery_drain_budget_wh(
        self,
        battery_charge: npt.NDArray[np.float64],
        start_idx: int,
        end_idx: int,
        floor_wh: float,
    ) -> float:
        """Energy the loads can draw from the battery above the floor (QS-463 D9).

        The peak stored charge over [start_idx, end_idx] above ``floor_wh``,
        converted to delivered energy (x e): it is spent by loads.
        """
        max_future_charge_wh = float(np.max(battery_charge[start_idx : end_idx + 1]))
        return self._battery.one_way_efficiency * max(0.0, max_future_charge_wh - floor_wh)

    def _refill_demand_wh(self, energy_to_be_spent_wh: float, solar_in_probe_wh: float) -> float:
        """Later surplus needed to refill what the surplus pre-discharge spends (QS-463 D13).

        The part of the spent energy the in-window solar covers is repaid 1:1;
        the part the battery delivers costs ``x / e`` stored, which later
        surplus refills at ``e_c``: it needs ``x / (e x e_c)`` of surplus.
        """
        drained_wh = max(0.0, energy_to_be_spent_wh - solar_in_probe_wh)
        loss_factor = 1.0 / (self._battery.one_way_efficiency * self._battery.solar_charge_efficiency) - 1.0
        return energy_to_be_spent_wh + drained_wh * loss_factor

    def _prepare_battery_segmentation(self, over_budget=0.2):

        to_shave_segment = None
        energy_delta = None

        num_slots = len(self._available_power)
        # check battery: if we give back to grid and battery is full: we should consume more from the grid to avoid giving back to grid, so we should not discharge the battery
        _bcp = self._battery_get_charging_power()
        battery_ext_consumption_power = _bcp.battery_ext_consumption_power
        battery_charge = _bcp.battery_charge
        battery_commands = _bcp.battery_commands
        prices_discharged_energy_buckets = _bcp.prices_discharged_energy_buckets
        prices_remaining_grid_energy_buckets = _bcp.prices_remaining_grid_energy_buckets
        excess_solar_energy = _bcp.excess_solar_energy
        remaining_grid_energy = _bcp.remaining_grid_energy

        empty_segments = [[None, num_slots - 1]]
        for i in range(num_slots):
            current_charge = float(battery_charge[i])
            if self._battery.is_value_empty(
                current_charge * (1.0 - over_budget)
            ):  # be a bit pessimistic here too ... 20%
                if empty_segments[-1][0] is None:
                    empty_segments[-1][0] = i
                empty_segments[-1][1] = i
            else:
                if empty_segments[-1][0] is not None:
                    empty_segments.append([None, num_slots - 1])
        # if the last segment is empty, we remove it
        if empty_segments[-1][0] is None:
            empty_segments.pop()

        if len(empty_segments) == 0 or (
            len(empty_segments) == 1 and (empty_segments[0][0] == 0 and empty_segments[0][1] == num_slots - 1)
        ):
            # not empty segments, so we can use the battery as we want ... or all empty we can do nothing
            pass
        else:
            # QS-463 D8: the empty segments' grid energy is energy to deliver.
            # Holding back y Wh of AC load stores e_c x y, which delivers
            # e x e_c x y; the shave segment's own import is saved 1:1.
            e = self._battery.one_way_efficiency
            e_c = self._battery.solar_charge_efficiency
            energy_to_get_back = [0.0] * len(empty_segments)
            segments_to_shave = [None] * len(empty_segments)
            for s_idx, s in enumerate(empty_segments):
                # self._available_power has no battery charge / discharge in it
                # the battery is empty in this segment so self._available_power in this segment is by construction pure
                # grid consumption ...
                # compute what is consumed from the grid in those empty segments ... to try to get it back by consuming less before
                # the empty segments
                for i in range(s[0], s[1] + 1):
                    energy_to_get_back[s_idx] += (
                        max(0.0, self._available_power[i] + battery_ext_consumption_power[i])
                        * self._durations_s[i]
                        / 3600.0
                    )
                energy_to_get_back[s_idx] /= e * e_c

                if s_idx == 0:
                    if s[0] > 0:
                        segments_to_shave[s_idx] = [0, s[0] - 1]
                else:
                    if (
                        empty_segments[s_idx - 1][1] < num_slots - 1
                    ):  # by construction should never happen, only for the last segment
                        segments_to_shave[s_idx] = [empty_segments[s_idx - 1][1] + 1, s[0] - 1]

                # compute what is consumed from the grid in those segments before the empty segment ... to know how much we can reclaim
                # only take what is still asked from the grid, not what is charged in the battery
                if segments_to_shave[s_idx] is not None:
                    for i in range(segments_to_shave[s_idx][0], segments_to_shave[s_idx][1] + 1):
                        energy_to_get_back[s_idx] += (
                            max(0.0, self._available_power[i] + battery_ext_consumption_power[i])
                            * self._durations_s[i]
                            / 3600.0
                        )

            for s_idx in range(len(segments_to_shave)):
                s = segments_to_shave[s_idx]
                if s is None:
                    continue

                to_shave_segment = [s[0], empty_segments[s_idx][1]]

                init_battery_charge = self._battery.current_charge
                if init_battery_charge is None:
                    init_battery_charge = self._battery.get_value_empty()

                # the stored-room caps, made external by / e_c (D8)
                reclaim_energy = (
                    self._battery.get_value_full()
                    - (1.0 - over_budget) * min(float(battery_charge[to_shave_segment[0]]), init_battery_charge)
                ) / e_c
                reclaim_energy = min(reclaim_energy, energy_to_get_back[s_idx]) * (1.0 + over_budget)
                reclaim_energy = min(self._battery.get_value_full() / e_c, reclaim_energy)

                _LOGGER.info(
                    "_prepare_battery_segmentation: at %s battery is expected to be empty",
                    self._time_slots[empty_segments[s_idx][0]],
                )
                _LOGGER.info(
                    "_prepare_battery_segmentation: need to reclaim %s Wh from %s to %s",
                    reclaim_energy,
                    self._time_slots[to_shave_segment[0]],
                    self._time_slots[to_shave_segment[1]],
                )

                max_charge_in_segment = (
                    np.max(battery_charge[to_shave_segment[0] : to_shave_segment[1] + 1]) + energy_to_get_back[s_idx]
                )
                _LOGGER.info(
                    "_prepare_battery_segmentation: raw computation battery should have peaked at %.0f Wh (%.1f%%)",
                    max_charge_in_segment,
                    (100.0 * max_charge_in_segment) / self._battery.capacity,
                )

                max_charge_in_segment = (
                    np.max(battery_charge[to_shave_segment[0] : to_shave_segment[1] + 1]) + reclaim_energy
                )
                _LOGGER.info(
                    "_prepare_battery_segmentation: 2nd computation battery should have peaked at %.0f Wh (%.1f%%)",
                    max_charge_in_segment,
                    (100.0 * max_charge_in_segment) / self._battery.capacity,
                )

                energy_delta = -reclaim_energy
                break

        return to_shave_segment, energy_delta

    def _pre_discharge_limits(
        self, sim: BatteryChargingPower, seg_end: int
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Return what keeps a surplus pre-discharge free of grid import (QS-602).

        First, the deliverable charge trajectory, lowered up to `seg_end` to its
        minimum from each slot to `seg_end`: the floor guard then sees the low
        point that follows a load's last slot, before the sun is back.
        Second, the power each slot can still take from the battery and the sun,
        given the slot's battery command and the inverter limit.
        """
        bat_charge_traj = self._battery.one_way_efficiency * sim.battery_charge
        bat_charge_traj[: seg_end + 1] = np.minimum.accumulate(bat_charge_traj[seg_end::-1])[::-1]

        deliverable = sim.battery_possible_discharge
        if self._max_inverter_dc_to_ac_power is not None:
            deliverable = np.minimum(deliverable, float(self._max_inverter_dc_to_ac_power))
        # a held battery delivers its outage floor only
        is_held = np.array([cmd is not None and cmd.is_like(CMD_GREEN_CHARGE_ONLY) for cmd in sim.battery_commands])
        deliverable = np.where(
            is_held, np.minimum(deliverable, float(self._battery.min_discharging_power)), deliverable
        )
        return bat_charge_traj, np.maximum(0.0, deliverable - self._available_power_no_battery)

    def _constraints_delta(
        self,
        energy_delta,
        constraints,
        constraints_evolution,
        constraints_bounds,
        actions,
        seg_start,
        seg_end,
        allow_change_state=True,
        battery_min_wh: float = 0.0,
        battery_commands: list | None = None,
        fill_order_reverse: bool = False,
    ):
        """Grow or shrink the given constraints' allocation by `energy_delta`
        over the `[seg_start, seg_end]` segment, applying the placements to
        `actions` and returning `(solved, has_changed, remaining_delta)`.

        `battery_min_wh` activates the Layer-3 per-slot battery-charge floor
        guard; `fill_order_reverse` is forwarded to `adapt_repartition` so the
        surplus pre-discharge caller can fill the window latest-first (hugging
        the solar-surplus onset).
        """
        solved = False
        has_changed = False

        # bat_charge_traj is OWNED by _constraints_delta.  It is
        # refreshed:
        #   (1) at entry here when `energy_delta > 0` (this block), AND
        #   (2) after each iteration that produced a placement
        #       (has_changes=True at the refresh site below).
        # Iterations with has_changes=False inherit the in-place-mutated
        # trajectory from the prior constraint in this _constraints_delta
        # call.  With the open-ended `bat_charge_traj[i:] -= state_delta_wh`
        # decrement in `constraints.py`, this inheritance correctly
        # reflects the post-placement physical trajectory; no additional
        # refresh is required.  For energy_delta < 0 (segmentation cap
        # loop), no trajectory is passed and the guard inside
        # adapt_repartition stays inert.
        #
        # `battery_commands` must be threaded through both
        # `_battery_get_charging_power()` calls so the floor-guard
        # trajectory matches the same battery state the surplus-block
        # budget was sized against (CMD_FORCE_CHARGE / CMD_GREEN_CHARGE_ONLY
        # slots produce a HIGHER charge trajectory than the default
        # CMD_GREEN_CHARGE_AND_DISCHARGE).  Without this threading the
        # budget and the floor-guard read different baselines.
        #
        # Gate on `battery_min_wh > 0`: ONLY the surplus block passes a
        # positive floor; all 49+ legacy positive-delta callers default
        # `battery_min_wh=0.0` and must retain pre-QS-178 semantics
        # (no `bat_charge_traj` injection, no Layer-3 clamp).  Without
        # this gate, every positive-delta call to `_constraints_delta`
        # would seed `bat_charge_traj` and silently change solver
        # behavior across the entire system (review fix #04 must-fix #1).
        #
        # QS-463 D7: the guard works in DELIVERABLE energy (stored x e, the
        # floor too), so an extra load of x Wh placed in a slot counts as a
        # drain of x / e stored Wh — an upper bound of the real drain, so the
        # guard stays safe whatever the slot's battery state.
        #
        # QS-602: the floor guard takes every placement as a battery drain, so
        # each slot is also limited to what the battery and the sun can deliver
        # (`slot_room_w`): the excess would come from the grid.
        bat_charge_traj: npt.NDArray[np.float64] | None = None
        slot_room_w: npt.NDArray[np.float64] | None = None
        guard_min_wh = battery_min_wh
        if battery_min_wh > 0 and energy_delta > 0 and self._battery is not None:
            e = self._battery.one_way_efficiency
            guard_min_wh = e * battery_min_wh
            bat_charge_traj, slot_room_w = self._pre_discharge_limits(
                self._battery_get_charging_power(existing_battery_commands=battery_commands), seg_end
            )
            # Load-bearing safety guard (NOT an `assert`, so it survives
            # `python -O`): NaN in the battery-charge trajectory would
            # silently disable Layer 3 (since `max(0, NaN - floor) = 0`
            # opens the floor check).  Catch at the upstream seed point.
            if np.any(np.isnan(bat_charge_traj)):
                raise ValueError(
                    "_battery_get_charging_power returned NaN values in "
                    "the battery-charge trajectory; check battery "
                    "configuration or upstream forecast."
                )

        if energy_delta != 0:
            if energy_delta > 0:
                # more consumption, start with the more important ones
                constraints = sorted(constraints, key=lambda x: x[1], reverse=True)
            else:
                # energy to reclaim
                # start with the less important constraints first, to be reduced if needed
                constraints = sorted(constraints, key=lambda x: x[1], reverse=False)

            orig_energy_delta = energy_delta

            if energy_delta > 0:
                _LOGGER.info(
                    "_constraints_delta: trying to consume more: %sWh from %s to %s for loads %s",
                    energy_delta,
                    self._time_slots[seg_start],
                    self._time_slots[seg_end],
                    [(c.load.name, score_c) for c, score_c in constraints],
                )
            else:
                _LOGGER.info(
                    "_constraints_delta: trying to reclaim: %sWh from %s to %s for loads %s",
                    energy_delta,
                    self._time_slots[seg_start],
                    self._time_slots[seg_end],
                    [(c.load.name, score_c) for c, score_c in constraints],
                )
            load_to_re_adapt = set()

            for ci, _ in constraints:
                out_c = constraints_evolution[ci]
                first_slot, last_slot, first_change_slot, last_change_slot = constraints_bounds.get(
                    ci, (None, None, None, None)
                )

                if first_slot is None or last_slot is None:
                    _LOGGER.warning("_constraints_delta: constraint %s has no bounds, skipping", ci)
                    continue

                out_commands = actions.get(ci.load, None)

                if seg_start > last_slot or first_slot > seg_end or out_commands is None:
                    # segment is not in the range of the constraint, skip it
                    continue
                st = max(seg_start, first_slot)
                nd = min(seg_end, last_slot)
                if st > nd:
                    continue

                has_direct_following_constraint = ci.has_a_following_constraint()
                allow_no_reclaim = has_direct_following_constraint or ci.is_mandatory is False

                # energy_delta can be negative or positive, negative means reduce the consumed energy by the constraint
                init_energy_delta = energy_delta
                power_headroom = self._max_possible_production - self._total_consumed_power
                if slot_room_w is not None:
                    # the headroom is compared with the total power of a command,
                    # so what the load already takes in the slot is added back
                    load_power_w = np.array([cmd.power_consign if cmd is not None else 0.0 for cmd in out_commands])
                    power_headroom = np.minimum(power_headroom, slot_room_w + load_power_w)
                out_c_adapted, solved, has_changes, energy_delta, out_commands_adapted, out_delta_power = (
                    out_c.adapt_repartition(
                        first_slot=st,
                        last_slot=nd,
                        energy_delta=energy_delta,
                        power_slots_duration_s=self._durations_s,
                        existing_commands=out_commands,
                        allow_change_state=allow_change_state,
                        time=self._start_time,
                        allow_no_reclaim=allow_no_reclaim if energy_delta > 0 else False,
                        time_slots=self._time_slots,
                        power_headroom=power_headroom,
                        bat_charge_traj=bat_charge_traj,
                        battery_min_wh=guard_min_wh,
                        fill_order_reverse=fill_order_reverse,
                    )
                )
                if has_changes:
                    _LOGGER.info(
                        "_constraints_delta: %s remaining: %s init: %s Wh orig ask: %sWh from %s to %s",
                        ci.load.name,
                        energy_delta,
                        init_energy_delta,
                        orig_energy_delta,
                        self._time_slots[st],
                        self._time_slots[nd],
                    )
                    has_changed = True
                    constraints_evolution[ci] = out_c_adapted
                    self._add_consumption_delta_power(out_delta_power)
                    self._merge_commands_slots_for_load(actions, ci, st, nd, out_commands_adapted, prio_on_new=True)

                    # recompute battery state and max_possible_production after each delta.
                    # Thread `battery_commands` so the refreshed
                    # trajectory matches the same battery state the
                    # surplus-block budget was sized against (see entry-
                    # point comment above).
                    bat_possible_discharge = None
                    if self._battery is not None:
                        refreshed = self._battery_get_charging_power(existing_battery_commands=battery_commands)
                        bat_possible_discharge = refreshed.battery_possible_discharge
                        # re-seed the trajectory for the next constraint's guard
                        if bat_charge_traj is not None:
                            bat_charge_traj, slot_room_w = self._pre_discharge_limits(refreshed, seg_end)
                            if np.any(np.isnan(bat_charge_traj)):
                                raise ValueError(
                                    "_battery_get_charging_power returned NaN values during "
                                    "per-placement refresh; check battery configuration."
                                )
                    self._max_possible_production = self._compute_max_possible_production(
                        battery_possible_discharge=bat_possible_discharge,
                    )
                else:
                    _LOGGER.info(
                        "_constraints_delta: %s no change, energy delta: %s Wh orig ask: %sWh from %s to %s",
                        ci.load.name,
                        energy_delta,
                        orig_energy_delta,
                        self._time_slots[st],
                        self._time_slots[nd],
                    )

                if ci.support_auto:
                    load_to_re_adapt.add(ci.load)

                if solved:
                    break

            # adapt all constraints that would need caping to respect less consumption
            if orig_energy_delta < 0 and len(load_to_re_adapt) > 1:
                # need to CAP all auto load if there is a CAP somewhere
                for i in range(seg_start, seg_end + 1):
                    has_cap = False

                    for load in load_to_re_adapt:
                        cmds = actions.get(load, None)
                        if cmds is not None:
                            cmd = cmds[i]
                            if cmd is not None and cmd.is_like(CMD_AUTO_GREEN_CAP):
                                # we need to cap it
                                has_cap = True
                                break

                    if has_cap:
                        for load in load_to_re_adapt:
                            cmds = actions.get(load, None)
                            if cmds is not None:
                                cmd = cmds[i]
                                if cmd is None:
                                    cmds[i] = copy_command(CMD_AUTO_GREEN_CAP)
                                elif cmd.is_like(CMD_AUTO_GREEN_ONLY):
                                    # we need to cap it
                                    cmds[i] = copy_command_and_change_type(cmd, CMD_AUTO_GREEN_CAP.command)

        return solved, has_changed, energy_delta

    def _allocate_constraints(
        self,
        constraints,
        always_use_available_only_power,
        constraints_evolution,
        constraints_bounds,
        actions,
        additional_energy_to_deplete=0.0,
        max_power_to_deplete=0.0,
    ):

        constraints = sorted(constraints, key=lambda x: x[1], reverse=True)

        # we should consume the battery first for the mandatory constraints
        remaining_additional_energy_to_deplete = additional_energy_to_deplete

        for ci, _ in constraints:
            c = constraints_evolution.get(ci, ci)
            if additional_energy_to_deplete >= 0.0:
                remaining_additional_energy_to_deplete = 0.0

            # always compute headroom so all constraints (including mandatory) are subject to production limits
            headroom = self._max_possible_production - self._total_consumed_power

            (
                out_c,
                is_solved,
                out_commands,
                out_power,
                first_slot,
                last_slot,
                min_idx_with_energy_impact,
                max_idx_with_energy_impact,
                remaining_additional_energy_to_deplete,
            ) = c.compute_best_period_repartition(
                do_use_available_power_only=always_use_available_only_power or not c.is_mandatory,
                prices=self._prices,
                power_slots_duration_s=self._durations_s,
                power_available_power=self._available_power,
                prices_ordered_values=self._prices_ordered_values,
                time_slots=self._time_slots,
                additional_available_energy_to_deplete=remaining_additional_energy_to_deplete,
                max_power_to_deplete=max_power_to_deplete,
                power_headroom=headroom,
            )
            constraints_evolution[ci] = out_c
            constraints_bounds[ci] = (first_slot, last_slot, min_idx_with_energy_impact, max_idx_with_energy_impact)
            self._add_consumption_delta_power(out_power)
            self._merge_commands_slots_for_load(actions, ci, first_slot, last_slot, out_commands)

            # recompute battery state and max_possible_production after each allocation
            bat_possible_discharge = None
            if self._battery is not None:
                bat_possible_discharge = self._battery_get_charging_power().battery_possible_discharge
            self._max_possible_production = self._compute_max_possible_production(
                battery_possible_discharge=bat_possible_discharge,
            )

            # warn when non-mandatory load exceeds production (safety net — should not happen with headroom)
            if not c.is_mandatory:
                excess = self._total_consumed_power - self._max_possible_production
                max_excess = float(np.max(excess))
                if max_excess > 0:
                    _LOGGER.warning(
                        "Non-mandatory load %s causes total consumption to exceed production by %.0fW",
                        c.load.name,
                        max_excess,
                    )

    def _get_power_from_commands(
        self, loads: dict[AbstractLoad, list[LoadCommand]]
    ) -> tuple[npt.NDArray[np.float64], dict]:

        out_power = np.zeros(len(self._available_power), dtype=np.float64)
        out_loads_consumption = {}

        if len(loads) > 0:
            piloted_device_set = set()
            for load in self._loads:
                piloted_device_set.update(load.devices_to_pilot)
                out_loads_consumption[load] = [0.0, 0.0]

            for pd in piloted_device_set:
                pd.prepare_slots_for_piloted_device_budget(len(self._available_power))

            for s in range(len(self._available_power)):
                power = 0.0

                for load, commands in loads.items():
                    if commands is None:
                        continue

                    cmd = commands[s]

                    load_power = 0.0

                    if cmd is not None and (not cmd.is_off_or_idle() or cmd.power_consign != 0):
                        load_power += load.update_demanding_clients_for_piloted_devices_for_budget(s, add=True)
                        load_power += cmd.power_consign
                        out_loads_consumption[load][1] += self._durations_s[s]
                        out_loads_consumption[load][0] += (load_power * self._durations_s[s]) / 3600.0

                    power += load_power

                out_power[s] = power

        return out_power, out_loads_consumption

    def solve(
        self, is_off_grid=False, with_self_test=False
    ) -> tuple[list[tuple[AbstractLoad, list[tuple[datetime, LoadCommand]]]], list[tuple[datetime, LoadCommand]]]:
        """
        Solve the day for the given loads and constraints.

        Args:
            start_time: datetime: The start time of the day.
            end_time: datetime: The end time of the day.

        Returns:
            dict: A dictionary with the scheduled loads.
        """

        # now we can optimize and laid out the constraints we have on the available slots
        # then optimize battery usage on top of that and iterate, may need linear programming to solve
        # but seeing all the forecast uncertainties, may be better to use a fast and simple approach here

        # first get ordered constraints, and they will fill one by one the slots with minimizing the cost for the constraint
        # special treatment for "dynamically adaptable load ex : a car with variable power charge, or the battery itself
        # the battery should have a "soft" constraint to cover the computed left unavoidable consumption (ie sum on the
        # positive numbers in available power)

        constraints_evolution = {}
        constraints_bounds = {}
        actions = {}

        available_power_init = None
        if with_self_test:
            available_power_init = self._available_power.copy()

        has_loads = bool(self._loads)
        home = self._loads[0].home if has_loads else None
        if not has_loads and self._battery is not None:
            # QS-457 D2b: a battery-only solve still needs a fresh amps budget,
            # the grid-charge pass caps its force charge with it
            home = self._battery.home

        if has_loads or home is not None:
            # prepare available amps in teh group graph
            if home:
                home.prepare_slots_for_amps_budget(self._start_time, num_slots=len(self._available_power))
                home.prepare_slots_for_piloted_device_budget(num_slots=len(self._available_power))

                if self._ua_consumption is not None:
                    for idx, ua_p in enumerate(self._ua_consumption):
                        if ua_p > 0:
                            amps = home.get_phase_amps_from_power_for_budgeting(ua_p)
                            home.update_available_amps_for_group(idx, amps, add=False)

            else:
                piloted_device_set = set()
                for load in self._loads:
                    piloted_device_set.update(load.devices_to_pilot)

                for pd in piloted_device_set:
                    pd.prepare_slots_for_piloted_device_budget(len(self._available_power))

        if not has_loads:
            _LOGGER.info("solve: NO LOADS!")

        # ordering constraints: what are the mandatory constraints that can be filled "quickly" and easily compared to now and their expiration date

        num_slots = len(self._durations_s)

        constraints = []
        for c in self._active_constraints:
            if c.is_before_battery:
                constraints.append((c, c.score(self._start_time)))

        always_use_available_only_power = False

        additional_energy_to_deplete = 0.0
        max_power_to_deplete = 0.0
        if is_off_grid:
            # the current battery is already in teh available power : the most important load will use it first
            # but as we are in off grid : now way we can use grid power
            always_use_available_only_power = True

        _bat_possible_disch = None
        if self._battery is not None:
            _bcp = self._battery_get_charging_power()
            _bat_possible_disch = _bcp.battery_possible_discharge
            battery_ext_consumption_power = _bcp.battery_ext_consumption_power
            battery_charge = _bcp.battery_charge
            battery_commands = _bcp.battery_commands
            prices_discharged_energy_buckets = _bcp.prices_discharged_energy_buckets
            prices_remaining_grid_energy_buckets = _bcp.prices_remaining_grid_energy_buckets
            excess_solar_energy = _bcp.excess_solar_energy
            remaining_grid_energy = _bcp.remaining_grid_energy

            if is_off_grid:
                battery_min = np.min(battery_charge)
                if self._battery.is_value_empty(battery_min * 0.8):
                    max_power_to_deplete = 0.0
                    additional_energy_to_deplete = 0.0
                else:
                    # in Wh delivered to the loads (QS-463 D9), negative value to
                    # consume it, 80% of battery usage
                    additional_energy_to_deplete = 0.0 - self._battery.one_way_efficiency * (
                        0.8 * battery_min - self._battery.get_value_empty()
                    )
                    max_power_to_deplete = self._battery.get_max_discharging_power()

        # update max_possible_production with battery info before first allocation
        self._max_possible_production = self._compute_max_possible_production(
            battery_possible_discharge=_bat_possible_disch,
        )

        # we can use battery depletion only there
        self._allocate_constraints(
            constraints=constraints,
            always_use_available_only_power=always_use_available_only_power,
            constraints_evolution=constraints_evolution,
            constraints_bounds=constraints_bounds,
            actions=actions,
            additional_energy_to_deplete=additional_energy_to_deplete,
            max_power_to_deplete=max_power_to_deplete,
        )

        constraints = []
        for c in self._active_constraints:
            if c.is_before_battery and (is_off_grid or c.is_mandatory is False):
                constraints.append((c, c.score(self._start_time)))

        if len(constraints) > 0 and self._battery is not None:
            # we have some spots where we need grid energy...so we consume perhaps too much already with the non-mandatory constraints
            # (even the mandatory in case of off grid) segment battery usage by spots where the battery will be empty, and try to cap the commands sent
            # for non-mandatory constraints, we will try to cap the commands sent to the battery so it can charge more

            while True:
                # check battery: if we give back to grid and battery is full:
                # we should consume more from the grid to avoid giving back to grid,
                # so we should not discharge the battery
                to_shave_segment, energy_delta = self._prepare_battery_segmentation()

                if to_shave_segment is None:
                    _LOGGER.info("solve: No segment to shave for battery low points")
                    break
                else:
                    # now we need to get the commands that are coming from the non-mandatory constraints
                    # and try to limit them so the battery can charge more and reclaim energy_to_get_back[s_idx] in the process
                    # to not ask anything from the grid
                    solved, has_changed, energy_delta = self._constraints_delta(
                        energy_delta,
                        constraints,
                        constraints_evolution,
                        constraints_bounds,
                        actions,
                        to_shave_segment[0],
                        to_shave_segment[1],
                    )

                    if has_changed:
                        _LOGGER.info(
                            f"solve: cap succeeded in saving some battery, left to save: {energy_delta} Wh {solved} / {has_changed}"
                        )

                    if solved or has_changed is False:
                        _LOGGER.info(
                            f"solve: cap no more constraints to adapt, energy left to save: {energy_delta} Wh {solved} / {has_changed}"
                        )
                        break

        # try to see the best way of using the battery to cover the consumption at the best price, first by maximizing reuse
        battery_commands = None
        battery_charge = None
        battery_ext_consumption_power = None

        if self._battery is not None:
            # the battery commands are:
            # - CMD_GREEN_CHARGE_AND_DISCHARGE: charge on solar only (not from grid) discharge when needed
            # - CMD_GREEN_CHARGE_ONLY: do not discharge the battery, charge at maximum from solar
            # - CMD_FORCE_CHARGE: charge the battery according to the power consign value

            # first try to fill the battery to the max of what is left and consume on all slots : if the battery covers all (ie no grid need) fine, we need to let the battery do its job
            # in automatic mode, it will discharge when needed, and charge when it can
            # if it is not the case :
            # first, if useful try to limit some non-mandatory loads so the battery can charge more
            # if not enough remove battery discharge from "lower prices", as much as we can until the total price decrease ... do that little by little (well limit the number of steps for computation)
            # if the battery "not used energy" from this pass is

            _bcp = self._battery_get_charging_power()
            battery_ext_consumption_power = _bcp.battery_ext_consumption_power
            battery_charge = _bcp.battery_charge
            battery_commands = _bcp.battery_commands
            prices_discharged_energy_buckets = _bcp.prices_discharged_energy_buckets
            prices_remaining_grid_energy_buckets = _bcp.prices_remaining_grid_energy_buckets
            excess_solar_energy = _bcp.excess_solar_energy
            remaining_grid_energy = _bcp.remaining_grid_energy
            bat_possible_discharge = _bcp.battery_possible_discharge
            prices_leak_energy_buckets = _bcp.prices_leak_energy_buckets

            # recompute max_possible_production with battery info
            self._max_possible_production = self._compute_max_possible_production(
                battery_possible_discharge=bat_possible_discharge,
            )

            # the goal is to lower as much as possible the remaining_grid_energy ... by, if possible, discharging more in the "high" prices and less in the low prices
            if (
                remaining_grid_energy <= 100 or len(self._prices_ordered_values) <= 1
            ):  # 100Wh hum or use a bit of a buffer here for uncertainty?
                # fantastic we do nothing
                pass
            else:
                # will be time now to see if one of the most expensive buckets should be covered my moving discharge for a least expensive one...we may have to do a few tries... well let's be aggressive here and do only one pass
                # not optimal but will work pretty well in practice
                limited_discharge_per_price = {}
                have_an_optim = False
                # one-time leak normalization: the discharged buckets carry the
                # incompressible leak, which the optimizer cannot move between
                # price buckets. Subtract it once here (before the revisiting loop)
                # so only the compressible energy is redistributed. At F = 0 every
                # leak is 0 and this is a no-op.
                self._leak_normalize_discharged_buckets(prices_discharged_energy_buckets, prices_leak_energy_buckets)
                for price_idx in range(
                    len(self._prices_ordered_values) - 1, 0, -1
                ):  # no need to go to the least expensive
                    price = self._prices_ordered_values[price_idx]
                    energy_to_cover = prices_remaining_grid_energy_buckets.get(price, 0.0)

                    if energy_to_cover <= 0.0:
                        continue
                    else:
                        # we have some energy to cover
                        # take the least expensive energy to cover first
                        for sub_price_idx in range(0, price_idx):
                            sub_price = self._prices_ordered_values[sub_price_idx]
                            energy_can_still_be_discharged = prices_discharged_energy_buckets.get(sub_price, 0.0)
                            if energy_can_still_be_discharged > 0.0:
                                # we have some energy to cover
                                if energy_can_still_be_discharged >= energy_to_cover:
                                    _LOGGER.info(
                                        f"solve: Battery: partial price cover {energy_to_cover} < {energy_can_still_be_discharged}"
                                    )
                                    # we can cover it
                                    energy_can_still_be_discharged = energy_can_still_be_discharged - energy_to_cover
                                    energy_to_cover = 0

                                else:
                                    _LOGGER.info(
                                        f"solve: Battery: complete price cover {energy_to_cover} > {energy_can_still_be_discharged}"
                                    )
                                    # the whole bucket is given up: it covers that much of the need
                                    energy_to_cover -= energy_can_still_be_discharged
                                    energy_can_still_be_discharged = 0

                                limited_discharge_per_price[sub_price] = energy_can_still_be_discharged
                                have_an_optim = True
                                prices_remaining_grid_energy_buckets[sub_price] = (
                                    prices_remaining_grid_energy_buckets.get(sub_price, 0.0)
                                    + prices_discharged_energy_buckets.get(sub_price, 0.0)
                                    - energy_can_still_be_discharged
                                )

                            prices_discharged_energy_buckets[sub_price] = energy_can_still_be_discharged

                            if energy_to_cover <= 0:
                                break

                if have_an_optim is True:
                    # Final recompute with the per-price budgets the loop built. This
                    # re-binds prices_discharged_energy_buckets from a fresh pass-2, but
                    # it is the FINAL output — not re-fed into the (already-finished)
                    # allocation loop — so the leak must NOT be re-subtracted here; the
                    # one-time normalization above governs only the loop's movable budget.
                    _bcp = self._battery_get_charging_power(limited_discharge_per_price=limited_discharge_per_price)
                    battery_ext_consumption_power = _bcp.battery_ext_consumption_power
                    battery_charge = _bcp.battery_charge
                    battery_commands = _bcp.battery_commands
                    prices_discharged_energy_buckets = _bcp.prices_discharged_energy_buckets
                    prices_remaining_grid_energy_buckets = _bcp.prices_remaining_grid_energy_buckets
                    excess_solar_energy = _bcp.excess_solar_energy
                    remaining_grid_energy = _bcp.remaining_grid_energy
                    bat_possible_discharge = _bcp.battery_possible_discharge
                    # keep the leak local consistent with the final pass (T11); it has
                    # no further reader here but leaving it stale is a latent trap
                    prices_leak_energy_buckets = _bcp.prices_leak_energy_buckets

                    self._max_possible_production = self._compute_max_possible_production(
                        battery_possible_discharge=bat_possible_discharge,
                    )

            # now we have the best battery commands for the period
            self._available_power = self._available_power + battery_ext_consumption_power

        # for the slots where we still have some surplus production even after battery charge: it means the battery was at full capacity ... we can do now other non mandatory stuffs
        # like surplus to the car or other non mandatory constraints, non mandatory constraint are only consuming free electricity ... if anything is left :)
        # should ONLY be done if the battery is full and we have free electricity by nature here the battery has been charged as much as it can with solar
        # normally after this phase : the battery should have been untouched (do_use_available_power_only is True)

        constraints = []
        for c in self._active_constraints:
            if c.is_before_battery is False:
                constraints.append((c, c.score(self._start_time)))

        additional_energy_to_deplete = 0.0
        max_power_to_deplete = 0.0
        # if is_off_grid:
        #     if self._battery is not None:
        #         # Do we need to really consume battery for this in off grid mode?
        #         battery_min = np.min(battery_charge)
        #         if self._battery.is_value_empty(battery_min*0.8):
        #             max_power_to_deplete = 0.0
        #             additional_energy_to_deplete = 0.0
        #         else:
        #             additional_energy_to_deplete = 0.0 - (battery_min - self._battery.get_value_empty())  # in Wh, negative value to consume it
        #             max_power_to_deplete = self._battery.get_max_discharging_power()

        self._allocate_constraints(
            constraints=constraints,
            always_use_available_only_power=True,
            constraints_evolution=constraints_evolution,
            constraints_bounds=constraints_bounds,
            actions=actions,
            additional_energy_to_deplete=additional_energy_to_deplete,
            max_power_to_deplete=max_power_to_deplete,
        )

        if self._battery is not None and battery_charge is not None:
            # Aggressive pre-discharge for forecast-proven big-sun days.
            # Layer 1: per-slot waste accounts for AC excess + DC clamp loss
            # over the full pre-dusk horizon (no fixed 6h cap).
            # Layer 2: global energy envelope bounds total extra-load energy.
            # Layer 3: per-slot battery-floor guard threaded into
            # _constraints_delta keeps cross-slot drain above the safety
            # margin even in overnight / early-morning probe windows.
            #
            # Refresh battery_charge: the second _allocate_constraints pass
            # (always_use_available_only_power=True) above absorbed surplus
            # into non-mandatory loads, so the local `battery_charge`
            # snapshot from before that pass is stale.  Without this
            # refresh, _compute_expected_solar_waste counts slots that
            # are no longer "full" post-allocation as full, inflating
            # expected_waste_wh and max_future_charge_wh.
            #
            # Read-only use here — no .copy() needed (review fix #04
            # should-fix #8, Option B).  Unlike the _constraints_delta
            # reseed which mutates the trajectory via the open-ended
            # decrement in adapt_repartition, the surplus block reads
            # battery_charge only for waste / budget / drain-budget
            # computations and never mutates it.
            battery_charge = self._battery_get_charging_power(existing_battery_commands=battery_commands).battery_charge
            expected_waste_wh, first_surplus_idx, last_surplus_idx = self._compute_expected_solar_waste(battery_charge)

            if (
                expected_waste_wh >= SOLAR_WASTE_TRIGGER_THRESHOLD_WH
                and first_surplus_idx is not None
                and last_surplus_idx is not None
            ):
                probe_window_start = 0
                probe_window_end = last_surplus_idx

                # Floor defined ONCE at the top of the surplus block:
                # `battery_drain_budget_wh` and Layer-3's `battery_min_wh`
                # are two encodings of the same quantity (empty +
                # safety margin); using a single variable removes the
                # drift risk.
                usable_capacity_wh = self._battery.get_value_full() - self._battery.get_value_empty()
                safety_margin_wh = SOLAR_WASTE_SAFETY_MARGIN_FRACTION * usable_capacity_wh
                floor_wh = self._battery.get_value_empty() + safety_margin_wh

                # Drain budget is bounded by the SIMULATED peak charge over
                # the probe window, not the NOW-time charge.  Rationale: a
                # battery that's currently 5 % but the trajectory says will
                # hit 90 % at noon has plenty of room for pre-discharge —
                # using the now-time charge would zero the budget out and
                # block the surplus block.  Recomputed AFTER the
                # refill-feasibility shrink below so the budget reflects
                # only head-room reachable from inside the shrunk window.
                battery_drain_budget_wh = self._battery_drain_budget_wh(
                    battery_charge, probe_window_start, probe_window_end, floor_wh
                )

                # AC-3 first-pass envelope using the full probe.
                #   energy_to_be_spent = min(0.7 * waste,
                #                            solar_in_probe + drain_budget)
                slice_avail = self._available_power[probe_window_start : probe_window_end + 1]
                slice_dur = self._durations_s[probe_window_start : probe_window_end + 1]
                solar_in_probe_wh = float(np.sum(np.where(slice_avail < 0.0, -slice_avail, 0.0) * slice_dur / 3600.0))
                energy_to_be_spent = min(
                    SOLAR_WASTE_CONFIDENCE_FACTOR * expected_waste_wh,
                    solar_in_probe_wh + battery_drain_budget_wh,
                )

                # Refill-feasibility shrink: a refinement on top of AC-4's
                # `probe_window_end = last_surplus_idx`.  Walk back from
                # last_surplus_idx so the remaining surplus between
                # probe_window_end+1 and last_surplus_idx is large enough
                # to refill the pre-drain we're about to spend.  Layer 3
                # caps cross-slot drain inside adapt_repartition, but
                # without this end-shrink the surplus block would push the
                # last probe slots to high power without any refill source.
                #
                # `remaining_refill_demand_wh` semantics: starts at the
                # positive refill demand (energy_to_be_spent, its
                # battery-drained part grossed up by 1 / (e x e_c) — QS-463
                # D13, `_refill_demand_wh`) and
                # DECREASES as we add each slot's *available_power* value
                # (which is NEGATIVE for surplus slots — surplus has
                # `available_power < 0`).  When the cumulative surplus
                # has reached the refill demand, the variable hits 0 and
                # the break fires.
                #
                # No-break case (loop exits without break): refill demand
                # exceeds total surplus on [probe_window_start,
                # last_surplus_idx].  `probe_window_end` ends up at the
                # final iteration's `i` (= probe_window_start).  The
                # break-slot's surplus is then both subtracted into the
                # refill accounting AND remains in the placement window —
                # bounded slack of one slot's surplus, accepted.
                remaining_refill_demand_wh = self._refill_demand_wh(energy_to_be_spent, solar_in_probe_wh)
                for i in range(last_surplus_idx, probe_window_start - 1, -1):
                    if self._available_power[i] < 0.0:
                        remaining_refill_demand_wh += (
                            float(self._available_power[i]) * float(self._durations_s[i]) / 3600.0
                        )
                    if remaining_refill_demand_wh <= 0.0:
                        # Break-slot i's surplus is fully consumed by
                        # refill; exclude it from the placement window
                        # (max(...) clamps to >= probe_window_start so we
                        # never produce a negative index).  The
                        # degenerate-window guard below uses STRICT > to
                        # also drop the
                        # [probe_window_start, probe_window_start] case.
                        probe_window_end = max(probe_window_start, i - 1)
                        break
                    probe_window_end = i

                # Recompute peak charge over the actual placement window
                # so battery_drain_budget_wh reflects only head-room
                # reachable from inside [probe_window_start, probe_window_end].
                # When the un-shrunk window's peak sat in the cut tail,
                # the old budget overstated head-room available to
                # placements.
                #
                # Gate on `>=` (broad) and let `np.max` handle the
                # length-1 slice when probe_window_end ==
                # probe_window_start (review fix #04 should-fix #10).
                # The strict `>` degenerate-window guard below catches
                # that edge case for the placement loop; this
                # always-recompute ensures `battery_drain_budget_wh` is
                # not stale even if a future change weakens the guard.
                if probe_window_end >= probe_window_start:
                    battery_drain_budget_wh = self._battery_drain_budget_wh(
                        battery_charge, probe_window_start, probe_window_end, floor_wh
                    )

                # Re-cap energy_to_be_spent by the shrunk probe's actually
                # usable surplus: solar AFTER probe_window_end is the
                # refill source, solar BEFORE is what the loads can absorb
                # in-slot.  Keeps the budget feasible inside the shrunk
                # window and prevents over-allocation to filler loads when
                # the trigger barely passes the threshold.
                shrunk_avail = self._available_power[probe_window_start : probe_window_end + 1]
                shrunk_dur = self._durations_s[probe_window_start : probe_window_end + 1]
                solar_in_shrunk_probe_wh = float(
                    np.sum(np.where(shrunk_avail < 0.0, -shrunk_avail, 0.0) * shrunk_dur / 3600.0)
                )
                energy_to_be_spent = min(
                    energy_to_be_spent,
                    solar_in_shrunk_probe_wh + battery_drain_budget_wh,
                )

                # Degenerate-window guard: with Option A's strict
                # exclusion (probe_window_end = i - 1), a refill that
                # fires on the very first iteration AND
                # last_surplus_idx == probe_window_start collapses the
                # window to a degenerate
                # [probe_window_start, probe_window_start] range whose
                # only slot was the refill break-slot.  STRICT > drops
                # both that case AND the empty-range case (window cut
                # below start) cleanly.
                if energy_to_be_spent > 0 and probe_window_end > probe_window_start:
                    constraints = self._build_surplus_probe_constraints(
                        constraints_evolution,
                        constraints_bounds,
                        probe_window_start,
                        is_off_grid,
                    )
                    all_c = [
                        (
                            c,
                            c.score(self._start_time),
                            constraints_evolution.get(c, c).is_constraint_met(),
                            c.is_mandatory,
                        )
                        for c in self._active_constraints
                    ]
                    _LOGGER.info(
                        "solve: Estimated Energy given back all cts: %s",
                        [f"{c.load.name} met:{met} mandatory:{mand} score:{score}" for c, score, met, mand in all_c],
                    )
                    if constraints:
                        _LOGGER.info(
                            "solve: surplus pre-discharge envelope %.0f Wh (waste %.0f Wh)",
                            energy_to_be_spent,
                            expected_waste_wh,
                        )
                        while True:
                            solved, has_changed, energy_to_be_spent = self._constraints_delta(
                                energy_to_be_spent,
                                constraints,
                                constraints_evolution,
                                constraints_bounds,
                                actions,
                                probe_window_start,
                                probe_window_end,
                                battery_min_wh=floor_wh,
                                battery_commands=battery_commands,
                                fill_order_reverse=True,
                            )
                            if has_changed:
                                _LOGGER.info(
                                    "solve: Surplus succeeded in consuming more for surplus %s Wh %s / %s",
                                    energy_to_be_spent,
                                    solved,
                                    has_changed,
                                )
                            if solved or has_changed is False:
                                _LOGGER.info(
                                    "solve: Surplus No more constraints to adapt, energy to be spent: %s Wh %s / %s",
                                    energy_to_be_spent,
                                    solved,
                                    has_changed,
                                )
                                break

        # QS-457 D1b: off-peak grid charge, planned last (loads keep priority on
        # the amps budget) and before the final battery recompute
        if (
            battery_commands is not None
            and not is_off_grid
            and self._battery.charge_from_grid
            and self._battery.current_charge is not None
            and len(self._prices_ordered_values) >= 2
        ):
            battery_commands = self._plan_grid_charge(battery_commands)

        # final battery
        if battery_commands is not None:
            # recompute all battery charge
            _bcp = self._battery_get_charging_power(existing_battery_commands=battery_commands)
            battery_ext_consumption_power = _bcp.battery_ext_consumption_power
            battery_charge = _bcp.battery_charge
            battery_commands = _bcp.battery_commands
            prices_discharged_energy_buckets = _bcp.prices_discharged_energy_buckets
            prices_remaining_grid_energy_buckets = _bcp.prices_remaining_grid_energy_buckets
            excess_solar_energy = _bcp.excess_solar_energy
            remaining_grid_energy = _bcp.remaining_grid_energy
            self._available_power = self._available_power_no_battery + battery_ext_consumption_power

        # we have now all the constraints solved, and the battery commands computed
        # now will be time to layout the commands for the constraints and their respective loads
        # commands are to be sent as change of state for the load attached to the constraints
        output_cmds = []

        if with_self_test:
            self._load_power_usage_for_test, self._loads_energy_and_time_consumption_for_test = (
                self._get_power_from_commands(actions)
            )

            res = available_power_init + self._load_power_usage_for_test

            if battery_commands is not None:
                self._battery_power_external_consumption_for_test = battery_ext_consumption_power
                ref = self._available_power_no_battery
            else:
                ref = self._available_power

            self._constraints_for_test = []
            for c in constraints_evolution:
                c_out = constraints_evolution[c]
                if c_out is not None:
                    self._constraints_for_test.append(c_out)

            max_diff = np.max(np.abs(res - ref))
            if max_diff > 1e-3:
                _LOGGER.error(
                    f"solve: SELF TEST FAILED max diff in available power after solving constraints: {max_diff} W"
                )
                raise Exception(f"SELF TEST FAILED max diff in available power after solving constraints: {max_diff} W")

        for load, command_list in actions.items():
            lcmd = []
            current_command = None
            for s in range(num_slots):
                s_cmd = command_list[s]
                if s_cmd is None:
                    s_cmd = copy_command(CMD_IDLE)

                if s_cmd != current_command or (s_cmd.power_consign != current_command.power_consign):
                    lcmd.append((self._time_slots[s], s_cmd))
                    current_command = s_cmd

            output_cmds.append((load, lcmd))

        bcmd = []
        if self._battery is not None and battery_commands is not None:
            # setup battery commands
            current_command = None
            for s in range(num_slots):
                cmd = battery_commands[s]
                if cmd is None:
                    cmd = copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE)
                if cmd != current_command or (cmd.power_consign != current_command.power_consign):
                    bcmd.append((self._time_slots[s], cmd))
                    current_command = cmd

        if len(bcmd) == 0:
            bcmd = [(self._time_slots[0], copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE))]

        # Expose the per-slot battery_commands array as a private
        # attribute so test code can resimulate the battery trajectory
        # using the EXACT commands `solve()` produced (rather than the
        # default CMD_GREEN_CHARGE_AND_DISCHARGE which can yield a
        # different trajectory when force-charge / charge-only slots
        # are present).  Test-only, not part of the public API.
        self._final_battery_commands = battery_commands

        # cmds are correctly ordered by time for each load by construction
        return output_cmds, bcmd

import logging
import pickle
from collections.abc import Mapping
from datetime import datetime, timedelta
from enum import StrEnum
from operator import itemgetter
from os.path import join
from typing import Any

import aiofiles.os
import numpy as np
import numpy.typing as npt
import pytz
from haversine import Unit, haversine
from homeassistant.components.recorder.models import LazyState
from homeassistant.const import STATE_UNAVAILABLE, STATE_UNKNOWN, Platform
from homeassistant.core import Event
from homeassistant.exceptions import HomeAssistantError, ServiceNotFound
from homeassistant.helpers.event import EventStateChangedData, async_track_state_change_event

from ..const import (
    CONF_DASHBOARD_SECTION_ICON,
    CONF_DASHBOARD_SECTION_NAME,
    CONF_DASHBOARD_SECTIONS_USER_REMOVED,
    CONF_GRID_POWER_SENSOR,
    CONF_GRID_POWER_SENSOR_INVERTED,
    CONF_HOME_END_OFF_PEAK_RANGE_1,
    CONF_HOME_END_OFF_PEAK_RANGE_2,
    CONF_HOME_OFF_PEAK_PRICE,
    CONF_HOME_PEAK_PRICE,
    CONF_HOME_START_OFF_PEAK_RANGE_1,
    CONF_HOME_START_OFF_PEAK_RANGE_2,
    CONF_HOME_VOLTAGE,
    CONF_OFF_GRID_ENTITY,
    CONF_OFF_GRID_INVERTED,
    CONF_OFF_GRID_STATE_VALUE,
    DASHBOARD_DEFAULT_SECTIONS,
    DASHBOARD_DEFAULT_SECTIONS_DICT,
    DASHBOARD_NUM_SECTION_MAX,
    DOMAIN,
    FAR_FUTURE_FORECAST_THRESHOLD_S,
    FLOATING_PERIOD_S,
    FORCE_CAR_NO_PERSON_ATTACHED,
    FULL_HA_SENSOR_HOME_NON_CONTROLLED_CONSUMPTION_POWER,
    GRID_CONSUMPTION_SENSOR,
    HOME_AVAILABLE_POWER_SENSOR,
    HOME_CONSUMPTION_SENSOR,
    HOME_NON_CONTROLLED_CONSUMPTION_SENSOR,
    INTERVALS_MN,
    MAX_POWER_INFINITE,
    NUM_INTERVAL_PER_HOUR,
    NUM_INTERVALS_PER_DAY,
    OFF_GRID_MODE_AUTO,
    OFF_GRID_MODE_FORCE_OFF_GRID,
    OFF_GRID_MODE_FORCE_ON_GRID,
    OVERRIDE_STATE_NO_OVERRIDE,
    PASS1_PREFERRED_CAR_PENALTY_WH,
    PASS2_PREFERRED_CAR_OFFSET_EPS_WH,
    PERSON_HISTORY_BACKFILL_DAYS,
    PERSON_NOTIFY_REASON_CHANGED_CAR,
    PLUGGED_COVERED_CAR_PENALTY_WH,
    PREFERRED_CAR_ENERGY_THRESHOLD_WH,
    SENSOR_CAR_CHARGE_ORIGIN,
    SENSOR_CAR_PERSON_FORECAST,
    CONF_TYPE_NAME_QSHome,
    QSForecastHomeNonControlledSensors,
    QSForecastSolarSensors,
)
from ..ha_model.battery import QSBattery
from ..ha_model.car import QSCar
from ..ha_model.charger import QSChargerGeneric
from ..ha_model.device import HADeviceMixin, convert_power_to_w, load_from_history
from ..ha_model.heat_pump import QSHeatPump
from ..ha_model.person import QSPerson
from ..ha_model.solar import QSSolar
from ..home_model.commands import CMD_FORCE_CHARGE, CMD_GREEN_CHARGE_AND_DISCHARGE, CMD_IDLE, LoadCommand
from ..home_model.home_utils import (
    add_amps,
    diff_amps,
    get_average_time_series,
    get_value_from_time_series,
    hungarian_algorithm,
    min_amps,
)
from ..home_model.load import (
    AbstractDevice,
    AbstractLoad,
    PilotedDevice,
    extract_name_and_index_from_dashboard_section_option,
)
from ..home_model.solver import PeriodSolver
from ..ui.dashboard import generate_dashboard_yaml
from .dynamic_group import QSDynamicGroup


class QSHomeMode(StrEnum):
    HOME_MODE_OFF = "home_mode_off"
    HOME_MODE_SENSORS_ONLY = "home_mode_sensors_only"
    HOME_MODE_CHARGER_ONLY = "home_mode_charger_only"
    HOME_MODE_NO_SOLAR_NO_BATTERY = "home_mode_no_solar_no_battery"
    HOME_MODE_NO_SOLAR = "home_mode_no_solar"
    HOME_MODE_ON = "home_mode_on"


_LOGGER = logging.getLogger(__name__)

MAX_SENSOR_HISTORY_S = 60 * 60 * 24 * 7

POWER_ALIGNMENT_TOLERANCE_S = 120


def _normalize_dashboard_sections_order(
    sections: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """Reorder dashboard sections so bundled defaults match const.py.

    Bundled default sections (names in
    ``DASHBOARD_DEFAULT_SECTIONS_DICT``) are emitted in the order of
    ``DASHBOARD_DEFAULT_SECTIONS``. User-defined custom sections
    (names NOT in the bundled dict) are preserved AFTER the bundled
    ones, in their original relative order.

    Called by ``QSHome.__init__`` and after every migration insertion
    so the in-memory ``dashboard_sections`` list always reflects the
    canonical bundled-section order, regardless of how the persisted
    ``CONF_DASHBOARD_SECTION_NAME_*`` keys ended up ordered (e.g.
    after an older append-only migration from QS-194 or QS-195).

    Duplicate names (defensive, shouldn't happen in practice) are
    deduplicated keeping the first occurrence.
    """
    seen: set[str] = set()
    bundled_present: dict[str, str] = {}
    custom_in_order: list[tuple[str, str]] = []
    for name, icon in sections:
        if name in seen:
            continue
        seen.add(name)
        if name in DASHBOARD_DEFAULT_SECTIONS_DICT:
            bundled_present[name] = icon
        else:
            custom_in_order.append((name, icon))
    ordered: list[tuple[str, str]] = []
    for default_name, _default_icon in DASHBOARD_DEFAULT_SECTIONS:
        if default_name in bundled_present:
            ordered.append((default_name, bundled_present[default_name]))
    ordered.extend(custom_in_order)
    return ordered


HOME_PERSON_CAR_DAY_JOURNEY_START_HOURS = 4
HOME_PERSON_CAR_MIN_SEGMENT_S = 30
HOME_PERSON_CAR_MIN_OVERLAP_S = 30
HOME_GPS_SEGMENTS_MIN_MERGE_GAP_S = 15 * 60

HOME_PERSON_CAR_ALLOCATION_CACHE_S = 3 * 60

HOME_SEGMENT_PRE_DELTA_TIMEDELTA = timedelta(minutes=30)


def get_time_from_state(state: LazyState | None) -> datetime | None:

    if state is None:
        return None

    time = state.last_updated
    attr = state.attributes

    if attr is not None:
        time_updated = attr.get("last_updated", None)
        if time_updated is not None and isinstance(time_updated, str):
            if time_updated.lower() in ["none", "null", "unknown", "unavailable"]:
                pass
            else:
                try:
                    time = datetime.fromisoformat(time_updated)
                except Exception as e:
                    _LOGGER.error(
                        "get_time_from_state: exception changing last_updated %s %s",
                        time_updated,
                        e,
                        exc_info=True,
                        stack_info=True,
                    )
        elif isinstance(time_updated, datetime):
            time = time_updated

    if isinstance(time, str):
        if time.lower() in ["none", "null", "unknown", "unavailable"]:
            return None
        else:
            try:
                time = datetime.fromisoformat(time)
            except Exception as e:
                _LOGGER.error("get_time_from_state: exception changing %s %s", time, e, exc_info=True, stack_info=True)
                return None

    if time is None or not isinstance(time, datetime):
        return None

    return time


class QSforecastValueSensor:
    _stored_values: list[tuple[datetime, float]]

    @classmethod
    def get_probers(cls, getter, getter_now, names_and_duration):

        probers = {}

        for name, duration_s in names_and_duration.items():
            probers[name] = cls(name, duration_s, getter, getter_now)

        return probers

    def __init__(self, name, duration_s, forecast_getter, current_getter=None):
        self._stored_values = []
        self._getter = forecast_getter
        self._current_getter = current_getter
        self._delta = timedelta(seconds=duration_s)
        self.name = name

    def serialize_stored_values(self) -> list[list]:
        """Serialize stored values for persistence across restarts."""
        return [
            [t.isoformat(), int(v) if isinstance(v, (int, np.integer)) else float(v)] for t, v in self._stored_values
        ]

    def restore_stored_values(self, data: list[list] | None) -> None:
        """Restore stored values from serialized data."""
        if data is None:
            return
        restored = []
        for entry in data:
            try:
                if len(entry) < 2:
                    continue
                t = datetime.fromisoformat(entry[0])
                v = float(entry[1])
                restored.append((t, v))
            except ValueError, TypeError, IndexError:
                continue
        self._stored_values = restored

    def push_and_get(self, time: datetime) -> float | None:

        if self._delta == timedelta(seconds=0) and self._current_getter is not None:
            # get the current value
            _, value = self._current_getter(time)
        else:
            future_time = time + self._delta
            future_time, future_val = self._getter(future_time)
            if future_val is not None:
                t, v, found, _ = get_value_from_time_series(self._stored_values, future_time)
                if found is False:
                    self._stored_values.append((future_time, float(future_val)))

            if not self._stored_values:
                return None

            # will give the best value for time
            time_found_idx, value, found, idx = get_value_from_time_series(self._stored_values, time)

            # the list is sorted ... remove all index before idx as we wil never ask again for a time before "time"
            if value is not None and idx > 0 and idx < len(self._stored_values):
                self._stored_values = self._stored_values[idx - 1 :]

        if value is not None and isinstance(value, (np.integer, np.floating)):
            value = int(value) if isinstance(value, np.integer) else float(value)
        return value


def _segments_weak_sub_on_main_overlap(segments_subs, segments_main, min_overlap=0):

    overlap_segments = []

    for s_main in segments_main:
        seg_main_start = s_main[0]
        seg_main_end = s_main[1]
        for s_sub in segments_subs:
            seg_sub_start = s_sub[0]
            seg_sub_end = s_sub[1]
            latest_start = max(seg_main_start, seg_sub_start)
            earliest_end = min(seg_main_end, seg_sub_end)
            if latest_start < earliest_end:
                duration_overlap = abs((earliest_end - latest_start).total_seconds())
                if duration_overlap > min_overlap:
                    seg1 = s_sub
                    seg2 = s_main
                    mx_length = max((seg1[1] - seg1[0]).total_seconds(), (seg2[1] - seg2[0]).total_seconds())
                    overlap_score = abs((earliest_end - latest_start).total_seconds()) / mx_length
                    overlap_segments.append((latest_start, earliest_end, seg1, seg2, overlap_score, duration_overlap))

    overlap_segments = sorted(overlap_segments, key=lambda x: x[0])

    return overlap_segments


def _segments_strong_overlap(segments_1, segments_2, min_overlap=0):
    # First pass: identify which seg1 overlaps with which seg2(s)
    seg1_to_seg2 = {}  # seg1_idx -> list of seg2_idx
    seg2_to_seg1 = {}  # seg2_idx -> list of seg1_idx
    overlap_segments = []

    for i, v in enumerate(segments_1):
        seg1_start = v[0]
        seg1_end = v[1]
        seg1_to_seg2[i] = []
        for j, (seg2_start, seg2_end) in enumerate(segments_2):
            if j not in seg2_to_seg1:
                seg2_to_seg1[j] = []
            latest_start = max(seg1_start, seg2_start)
            earliest_end = min(seg1_end, seg2_end)
            if latest_start < earliest_end:
                seg1_to_seg2[i].append((j, latest_start, earliest_end))
                seg2_to_seg1[j].append(i)

    # Second pass: only count overlaps where both segments overlap with exactly one segment from the other list
    for i, overlapping_seg2_list in seg1_to_seg2.items():
        if len(overlapping_seg2_list) == 1:
            j, latest_start, earliest_end = overlapping_seg2_list[0]
            # Check reverse: does seg2[j] overlap with only seg1[i]?
            duration_overlap = abs((earliest_end - latest_start).total_seconds())
            if len(seg2_to_seg1[j]) == 1 and duration_overlap > min_overlap:
                seg1 = segments_1[i]
                seg2 = segments_2[j]
                mx_length = max((seg1[1] - seg1[0]).total_seconds(), (seg2[1] - seg2[0]).total_seconds())
                overlap_score = abs((earliest_end - latest_start).total_seconds()) / mx_length
                overlap_segments.append((latest_start, earliest_end, seg1, seg2, overlap_score, duration_overlap))

    overlap_segments = sorted(overlap_segments, key=lambda x: x[0])

    return overlap_segments


class QSHome(QSDynamicGroup):
    conf_type_name = CONF_TYPE_NAME_QSHome

    def __init__(self, **kwargs) -> None:

        self.physical_battery: QSBattery | None = None
        self._voltage: int = 230

        self._chargers: list[QSChargerGeneric] = []
        self._cars: list[QSCar] = []
        self._persons: list = []
        self._heat_pumps: list[QSHeatPump] = []
        self._all_piloted_devices: list[PilotedDevice] = []

        self._all_devices: list[HADeviceMixin] = []
        self._disabled_devices: list[HADeviceMixin] = []
        self.physical_solar_plant: QSSolar | None = None
        self._all_loads: list[AbstractLoad] = []
        self._all_dynamic_groups: list[QSDynamicGroup] = []
        self._name_to_groups: dict[str, QSDynamicGroup] = {}
        self._name_to_piloted_devices: dict[str, PilotedDevice] = {}

        self._period: timedelta = timedelta(seconds=FLOATING_PERIOD_S)
        self._commands: list[tuple[AbstractLoad, list[tuple[datetime, LoadCommand]]]] = []
        self._battery_commands: list[tuple[datetime, LoadCommand]] = []
        # QS-491 D5: QS has a battery command to undo in a home mode that does not drive the battery
        self._battery_release_pending: bool = False
        self._solver_step_s: timedelta = timedelta(seconds=900)
        self._update_step_s: timedelta = timedelta(seconds=5)

        self.grid_active_power_sensor: str | None = None
        self.grid_active_power_sensor_inverted: bool = False

        self.qs_home_is_off_grid = False
        self.qs_home_real_off_grid = False
        self.qs_home_persistence_health = True
        self.off_grid_mode: str = OFF_GRID_MODE_AUTO
        self._off_grid_unsub = None

        self._voltage = kwargs.pop(CONF_HOME_VOLTAGE, 230)
        self.grid_active_power_sensor = kwargs.pop(CONF_GRID_POWER_SENSOR, None)
        self.grid_active_power_sensor_inverted = kwargs.pop(CONF_GRID_POWER_SENSOR_INVERTED, False)

        self._off_grid_entity: str | None = kwargs.pop(CONF_OFF_GRID_ENTITY, None)
        raw_state_value: str | None = kwargs.pop(CONF_OFF_GRID_STATE_VALUE, None)
        self._off_grid_state_value: str | None = self._normalize_off_grid_value(raw_state_value)
        self._off_grid_inverted: bool = kwargs.pop(CONF_OFF_GRID_INVERTED, False)

        self.tariff_start_1 = kwargs.pop(CONF_HOME_START_OFF_PEAK_RANGE_1, None)
        self.tariff_end_1 = kwargs.pop(CONF_HOME_END_OFF_PEAK_RANGE_1, None)
        self.tariff_start_2 = kwargs.pop(CONF_HOME_START_OFF_PEAK_RANGE_2, None)
        self.tariff_end_2 = kwargs.pop(CONF_HOME_END_OFF_PEAK_RANGE_2, None)
        self.price_peak = kwargs.pop(CONF_HOME_PEAK_PRICE, 0.2)
        if self.price_peak <= 0:
            self.price_peak = 0.2
        self.price_peak = self.price_peak / 1000.0
        self.price_off_peak = kwargs.pop(CONF_HOME_OFF_PEAK_PRICE, 0.0) / 1000.0

        self.dashboard_sections: list[tuple[str, str]] = []
        num_found_sections = 0
        for i in range(0, DASHBOARD_NUM_SECTION_MAX):
            key_section_name = f"{CONF_DASHBOARD_SECTION_NAME}_{i}"
            key_section_icon = f"{CONF_DASHBOARD_SECTION_ICON}_{i}"

            s_name: str | None = kwargs.pop(key_section_name, None)
            s_icon: str | None = kwargs.pop(key_section_icon, None)

            if s_name is None and s_icon is None:
                continue

            num_found_sections += 1
            if s_name is None:
                s_name = f"section_{num_found_sections}"
            else:
                s_name, found_index = extract_name_and_index_from_dashboard_section_option(s_name)

            self.dashboard_sections.append((s_name, s_icon))

        # Init-time bundled-default inclusion. Replaces the per-device
        # ``_maybe_migrate_missing_default_section`` mechanism with a
        # single deterministic pass: every entry in
        # ``DASHBOARD_DEFAULT_SECTIONS`` is added if missing (unless
        # the user explicitly opted out via
        # ``CONF_DASHBOARD_SECTIONS_USER_REMOVED``). Custom user
        # sections from the persisted slot keys are preserved.
        # Runtime-only — the user's ``config_entry.data`` is NOT
        # modified, so their customisation stays user-owned. The
        # dashboard YAML, the home options form, and every device's
        # section dropdown all read from this in-memory list, so all
        # three surfaces stay consistent without any per-device
        # migration timing concerns.
        user_removed_raw = kwargs.pop(CONF_DASHBOARD_SECTIONS_USER_REMOVED, None) or []
        user_removed: set[str] = set(user_removed_raw)
        existing_names = {name for name, _icon in self.dashboard_sections}
        for default_name, default_icon in DASHBOARD_DEFAULT_SECTIONS:
            if default_name in existing_names:
                continue
            if default_name in user_removed:
                continue
            self.dashboard_sections.append((default_name, default_icon))

        # Normalize so bundled defaults always render in canonical
        # ``DASHBOARD_DEFAULT_SECTIONS`` order regardless of the
        # persisted slot ordering. Custom user sections (names not in
        # ``DASHBOARD_DEFAULT_SECTIONS_DICT``) are preserved at the
        # tail in their original relative order.
        self.dashboard_sections = _normalize_dashboard_sections_order(self.dashboard_sections)

        self.home_non_controlled_consumption_sensor = HOME_NON_CONTROLLED_CONSUMPTION_SENSOR
        self.home_available_power_sensor = HOME_AVAILABLE_POWER_SENSOR
        self.home_consumption_sensor = HOME_CONSUMPTION_SENSOR
        self.grid_consumption_power_sensor = GRID_CONSUMPTION_SENSOR

        self.home_non_controlled_power_forecast_sensor_values = {}

        self.home_non_controlled_power_forecast_sensor_values_providers = QSforecastValueSensor.get_probers(
            self.get_non_controlled_consumption_from_current_forecast_getter,
            self.get_non_controlled_consumption_best_stored_value_getter,
            QSForecastHomeNonControlledSensors,
        )

        kwargs["home"] = self
        self.home = self
        super().__init__(**kwargs)
        self.home = self

        # will be used to get the home consumption power in case we don't have an accurate sensor for example
        self.secondary_power_sensor = self.home_consumption_sensor

        # self._all_devices.append(self)

        self.home_non_controlled_consumption = None
        self.home_consumption = None
        self.home_available_power = None
        self.grid_consumption_power = None
        self.home_mode = None

        self._last_active_load_time = None
        if self.grid_active_power_sensor_inverted:
            self.attach_power_to_probe(self.grid_active_power_sensor, transform_fn=lambda x, a: (-x, a))
        else:
            self.attach_power_to_probe(self.grid_active_power_sensor)

        self.attach_power_to_probe(
            self.home_consumption_sensor, non_ha_entity_get_state=self.home_consumption_sensor_state_getter
        )

        self.attach_power_to_probe(
            self.home_available_power_sensor, non_ha_entity_get_state=self.home_available_power_sensor_state_getter
        )

        self.attach_power_to_probe(
            self.grid_consumption_power_sensor, non_ha_entity_get_state=self.grid_consumption_power_sensor_state_getter
        )

        self.attach_power_to_probe(
            self.home_non_controlled_consumption_sensor,
            non_ha_entity_get_state=self.home_non_controlled_consumption_sensor_state_getter,
        )

        self.solar_and_consumption_forecast = QSHomeSolarAndConsumptionHistoryAndForecast(self)
        # self.register_all_on_change_states()
        self._last_solve_done: datetime | None = None
        self._last_forecast_probe_time: datetime | None = None

        self.add_device(self)

        self._register_off_grid_entity_listener()

        self._init_completed = False

        self._switch_to_off_grid_launched: datetime | None = None

        self._last_persons_car_allocation: dict[str, QSPerson] = {}
        self._last_persons_car_allocation_time: datetime | None = None

        try:
            # Get the home zone entity
            home_zone = self.hass.states.get("zone.home")

            if home_zone is None:
                _LOGGER.warning("Home zone not found")

            # Extract coordinates from zone attributes
            self.latitude = float(home_zone.attributes.get("latitude"))
            self.longitude = float(home_zone.attributes.get("longitude"))
            self.radius = float(home_zone.attributes.get("radius", 100.0))

        except Exception as err:
            _LOGGER.error("Home: Error getting home coordinates: %s", err)
            self.latitude = None
            self.longitude = None
            self.radius = None

    @property
    def battery(self) -> QSBattery | None:
        """Return the battery device."""
        if self.home_mode in [
            QSHomeMode.HOME_MODE_NO_SOLAR_NO_BATTERY.value,
            QSHomeMode.HOME_MODE_CHARGER_ONLY.value,
        ]:
            return None
        return self.physical_battery

    @property
    def solar_plant(self) -> QSSolar | None:
        """Return the solar plant device."""
        if self.home_mode in [
            QSHomeMode.HOME_MODE_NO_SOLAR_NO_BATTERY.value,
            QSHomeMode.HOME_MODE_NO_SOLAR.value,
            QSHomeMode.HOME_MODE_CHARGER_ONLY.value,
        ]:
            return None
        return self.physical_solar_plant

    async def _compute_mileage_for_period_per_person(self, start: datetime, end: datetime):

        persons_result = {}
        person_positions_cache = {}
        person_not_home_cache = {}

        car_result = {}

        for car in self._cars:
            car_positions = None
            car_segments_not_home = None

            if car.car_is_invited:
                continue

            for person in self._persons:
                if car.name in person.authorized_cars:
                    if car_positions is None:
                        car_positions = await load_from_history(
                            self.hass,
                            car.car_tracker,
                            start - HOME_SEGMENT_PRE_DELTA_TIMEDELTA,
                            end,
                            no_attributes=False,
                        )

                    if person_positions_cache.get(person) is None:
                        person_positions = await load_from_history(
                            self.hass,
                            person.get_tracker_id(),
                            start - HOME_SEGMENT_PRE_DELTA_TIMEDELTA,
                            end,
                            no_attributes=False,
                        )
                        person_positions_cache[person] = person_positions
                    else:
                        person_positions = person_positions_cache.get(person)

                    gps_segments, segments_person_not_home, segments_car_not_home = self.map_location_path(
                        person_positions, car_positions, start=start, end=end
                    )

                    segments_person_not_home = [
                        s
                        for s in segments_person_not_home
                        if (s[1] - s[0]).total_seconds() > HOME_PERSON_CAR_MIN_SEGMENT_S
                    ]
                    segments_car_not_home = [
                        s
                        for s in segments_car_not_home
                        if (s[1] - s[0]).total_seconds() > HOME_PERSON_CAR_MIN_SEGMENT_S
                    ]

                    overlap_not_home_segments = _segments_strong_overlap(
                        segments_person_not_home, segments_car_not_home, min_overlap=HOME_PERSON_CAR_MIN_OVERLAP_S
                    )

                    overlap_gps_segments = _segments_weak_sub_on_main_overlap(
                        gps_segments, segments_car_not_home, min_overlap=HOME_PERSON_CAR_MIN_OVERLAP_S
                    )

                    if person not in person_not_home_cache:
                        person_not_home_cache[person] = segments_person_not_home

                    # segments_car_not_home will always be the same as car_positions not changing
                    if car_segments_not_home is None:
                        car_segments_not_home = {}
                        for seg_start, seg_end in segments_car_not_home:
                            car_segments_not_home[seg_start] = [seg_start, seg_end, {}, False]

                    for (
                        s_s,
                        s_e,
                        person_not_home,
                        car_not_home,
                        overlap_score,
                        duration_overlap,
                    ) in overlap_not_home_segments:
                        if car_segments_not_home.get(car_not_home[0]) is not None and overlap_score > 0.0:
                            existing = car_segments_not_home.get(car_not_home[0])[2]
                            if existing.get(person) is None:
                                existing[person] = [
                                    0.0,
                                    0.0,
                                    min(person_not_home[0], car_not_home[0]),
                                    max(person_not_home[1], car_not_home[1]),
                                ]
                            existing[person][1] += overlap_score
                            existing[person][2] = min(existing[person][2], min(person_not_home[0], car_not_home[0]))
                            existing[person][3] = max(existing[person][3], max(person_not_home[1], car_not_home[1]))

                    for s_s, s_e, gps_segment, car_not_home, overlap_score, duration_overlap in overlap_gps_segments:
                        if car_segments_not_home.get(car_not_home[0]) is not None and overlap_score > 0.0:
                            existing = car_segments_not_home.get(car_not_home[0])[2]
                            if existing.get(person) is None:
                                existing[person] = [
                                    0.0,
                                    0.0,
                                    min(gps_segment[0], car_not_home[0]),
                                    max(gps_segment[1], car_not_home[1]),
                                ]
                            existing[person][0] += overlap_score
                            existing[person][2] = min(existing[person][2], min(gps_segment[0], car_not_home[0]))
                            existing[person][3] = max(existing[person][3], max(gps_segment[1], car_not_home[1]))

            if car_segments_not_home is None or len(car_segments_not_home) == 0:
                continue

            car_segments_not_home = [v for k, v in car_segments_not_home.items()]
            car_segments_not_home = sorted(car_segments_not_home, key=lambda x: x[0])
            car_result[car] = car_segments_not_home

        for car, car_segments_not_home in car_result.items():
            for i, v in enumerate(car_segments_not_home):
                seg_start, seg_end, p_res, treated = v

                if len(p_res) == 0 or treated:
                    # mark as treated anyway
                    car_segments_not_home[i][3] = True
                    continue

                persons_in_overlapping_segments = {k: [0] for k in p_res}

                segs = [(car, i)]

                # we will have to cross all cars segment to see the overlapping ones that may have the same person
                for c2, cs2 in car_result.items():
                    if c2.name == car.name:
                        continue

                    # find overlapping segments... terrible n^2 one ... but should be ok for now
                    for j, v in enumerate(cs2):
                        seg2_start, seg2_end, p2_res, treated_2 = v
                        if len(p2_res) == 0 or treated_2:
                            continue
                        latest_start = max(seg_start, seg2_start)
                        earliest_end = min(seg_end, seg2_end)
                        if latest_start < earliest_end:
                            # overlapping segments
                            segs.append((c2, j))
                            for person in p2_res:
                                persons_in_overlapping_segments.setdefault(person, []).append(len(segs) - 1)

                # compute a score matrix for all persons here
                num_persons = len(persons_in_overlapping_segments)
                persons = [(p, ps) for p, ps in persons_in_overlapping_segments.items()]
                scores = np.zeros((num_persons, len(segs)), dtype=np.float64)

                for pi, (person, seg_indices) in enumerate(persons):
                    for seg_idx in seg_indices:
                        c, si = segs[seg_idx]
                        seg_start2, seg_end2, p_res2, treated_2 = car_result[c][si]

                        if p_res2.get(person) is not None:
                            coverage_person_not_home = p_res2.get(person)[1]
                            coverage_person_near_car = p_res2.get(person)[0]

                            score = 0.0
                            if coverage_person_not_home > 0.9 and coverage_person_near_car == 0.0:
                                score = coverage_person_not_home + coverage_person_near_car
                            elif coverage_person_not_home == 0.0 and coverage_person_near_car > 0.0:
                                score = coverage_person_not_home + coverage_person_near_car
                            elif coverage_person_not_home > 0.0 and coverage_person_near_car > 0.0:
                                score = coverage_person_not_home + coverage_person_near_car

                            scores[pi, seg_idx] = score

                # now get the max of the matrix iteratively until we find the proper person for the segment 0
                # (the one we are working on) and we remove also the found candidate from all other segments

                found_person_idx = None
                while True:
                    max_idx = np.unravel_index(np.argmax(scores, axis=None), scores.shape)
                    max_person_idx = max_idx[0]
                    max_seg_idx = max_idx[1]
                    max_score = scores[max_person_idx, max_seg_idx]

                    if max_score == 0.0:
                        # no more candidate... it means no person for the current segment at all?
                        break

                    person, seg_indices = persons[max_person_idx]

                    if max_seg_idx == 0:
                        # found the best person for our original segment
                        found_person_idx = max_person_idx
                        break
                    else:
                        # remove this person from all segments
                        for si in seg_indices:
                            scores[max_person_idx, si] = 0.0

                # in all case we will mark it as treated, it will never be used again in any comparison
                car_segments_not_home[i][3] = True
                if found_person_idx is not None:
                    person, seg_indices = persons[found_person_idx]
                    # assign this person to the original segment
                    car_segments_not_home[i][2] = {person: car_segments_not_home[i][2][person]}

                    # remove it from all other overlapping segment from above:
                    for si in seg_indices:
                        if si == 0:
                            continue
                        c, sidx = segs[si]
                        car_result[c][sidx][2].pop(person, None)
                else:
                    # no person found for that segment
                    car_segments_not_home[i][2] = {}

        unassigned_segment_per_car = {}

        for car, car_segments_not_home in car_result.items():
            for i, v in enumerate(car_segments_not_home):
                seg_start, seg_end, p_res, treated = v

                if len(p_res) == 0:
                    car_unassigned_list = unassigned_segment_per_car.setdefault(car, [])
                    car_unassigned_list.append((seg_start, seg_end))
                    continue

                # ok we normally do have ONLY ONE assigned person here now
                for person in p_res:
                    _, _, s_s, s_e = p_res[person]
                    dist = await car.get_car_mileage_on_period_km(
                        s_s - timedelta(minutes=5), s_e + timedelta(minutes=5)
                    )
                    if dist is not None and dist > 0.0:
                        persons_result.setdefault(person, [0.0, None])[0] += dist
                        if persons_result[person][1] is None:
                            persons_result[person][1] = s_s
                        else:
                            persons_result[person][1] = min(persons_result[person][1], s_s)

        for car, unassigned_car_segments in unassigned_segment_per_car.items():
            if len(unassigned_car_segments) > 0:
                # try to assign these unassigned segments to the best matching person: the default one for the car if any
                default_person = None
                for person in self._persons:
                    preferred_car_name = person.preferred_car
                    if preferred_car_name is not None and preferred_car_name == car.name:
                        default_person = person
                        break
                if default_person is not None:
                    for seg_start, seg_end in unassigned_car_segments:
                        dist = await car.get_car_mileage_on_period_km(seg_start, seg_end)
                        if dist is not None and dist > 0.0:
                            if default_person not in persons_result:
                                persons_result[default_person] = [0.0, None]
                            persons_result[default_person][0] += dist
                            if persons_result[default_person][1] is None:
                                persons_result[default_person][1] = seg_start
                            else:
                                persons_result[default_person][1] = min(persons_result[default_person][1], seg_start)

        for person in persons_result:
            segments_person_not_home = person_not_home_cache.get(person)

            if segments_person_not_home is not None and len(segments_person_not_home) > 0:
                spnh_idx = 0
                while segments_person_not_home[spnh_idx][0] < start:
                    spnh_idx += 1
                    if spnh_idx >= len(segments_person_not_home):
                        break
                if spnh_idx >= len(segments_person_not_home):
                    # all segments after before start
                    _LOGGER.info(
                        f"_compute_mileage_for_period_per_person: No not home segments after start for person {person.name}, setting start time to None"
                    )
                    if persons_result[person][1] is not None and persons_result[person][1] <= start:
                        persons_result[person][1] = None
                else:
                    if persons_result[person][1] is None or persons_result[person][1] <= start:
                        persons_result[person][1] = max(start, segments_person_not_home[spnh_idx][0])
                    else:
                        persons_result[person][1] = max(
                            start, min(persons_result[person][1], segments_person_not_home[spnh_idx][0])
                        )
            else:
                _LOGGER.info(
                    f"_compute_mileage_for_period_per_person: No not home segments found for person {person.name}, setting start time to None"
                )
                if persons_result[person][1] is not None and persons_result[person][1] <= start:
                    persons_result[person][1] = None

        return persons_result

    def map_location_path(
        self,
        states_1: list[LazyState],
        states_2: list[LazyState],
        start: datetime,
        end: datetime,
        small_distance_threshold_m: float = 350,
    ) -> tuple[
        list[tuple[datetime, datetime, float]], list[tuple[datetime, datetime]], list[tuple[datetime, datetime]]
    ]:
        """
        Map two GPS paths based on timestamps.
        Returns a list of tuples: (time, lat1, lon1, lat2, lon2)
        """

        path_1 = []
        segments_1_not_home = []
        path_2 = []
        segments_2_not_home = []

        timings = set()

        home_latitude = None
        home_longitude = None

        home_bigger_radius_m = min(180.0, small_distance_threshold_m)

        num_home = 0
        for path, state_list, path_not_home in [
            (path_1, states_1, segments_1_not_home),
            (path_2, states_2, segments_2_not_home),
        ]:
            current_not_home_segment: list[None | datetime] = [None, None]
            last_unknown_start = None
            for state in state_list:
                try:
                    time = get_time_from_state(state)
                    attr = state.attributes

                    if time is None:
                        continue

                    if time in timings:
                        continue

                    if time > end:
                        time = end

                    if state.state == STATE_UNKNOWN or state.state == STATE_UNAVAILABLE:
                        if last_unknown_start is None:
                            last_unknown_start = time
                        continue

                    lat = None
                    lon = None
                    tracker = None

                    if "latitude" in attr and "longitude" in attr:
                        lat = float(attr.get("latitude"))
                        lon = float(attr.get("longitude"))
                        tracker = attr.get("source")

                    if lat is not None and lon is not None:
                        path.append((time, (lat, lon, tracker)))
                        timings.add(time)

                    if state.state != "home":
                        # starting of a new not home segment
                        if current_not_home_segment[0] is None:
                            if last_unknown_start is not None:
                                current_not_home_segment[0] = last_unknown_start
                            else:
                                current_not_home_segment[0] = time
                    else:
                        if lat is not None and lon is not None:
                            num_home += 1
                            if home_latitude is None or home_longitude is None:
                                home_latitude = 0
                                home_longitude = 0

                            home_latitude += float(attr.get("latitude"))
                            home_longitude += float(attr.get("longitude"))

                        # close current not home segment
                        if current_not_home_segment[0] is not None:
                            current_not_home_segment[1] = time
                            path_not_home.append((current_not_home_segment[0], current_not_home_segment[1]))
                            current_not_home_segment = [None, None]

                    last_unknown_start = None

                except ValueError, TypeError, KeyError:
                    _LOGGER.error(
                        f"map_location_path: Error processing state {state.entity_id} with state {state.state} and attributes {state.attributes}",
                        exc_info=True,
                        stack_info=True,
                    )

            if current_not_home_segment[0] is not None and end is not None:
                current_not_home_segment[1] = end
                path_not_home.append((current_not_home_segment[0], current_not_home_segment[1]))

        if home_latitude is not None:
            home_latitude = home_latitude / max(1, num_home)
        if home_longitude is not None:
            home_longitude = home_longitude / max(1, num_home)

        if home_latitude is not None and home_longitude is not None:
            if self.latitude is not None and self.longitude is not None:
                dhh = haversine((self.latitude, self.longitude), (home_latitude, home_longitude), unit=Unit.METERS)
                if dhh > home_bigger_radius_m or (self.radius is not None and dhh > self.radius):
                    _LOGGER.warning(
                        "map_location_path: Home point seems to be too far away from zone home, ignoring home position"
                    )
                    home_latitude = self.latitude
                    home_longitude = self.longitude
        else:
            home_latitude = self.latitude
            home_longitude = self.longitude

        # find all overlapping segment and compute the overlap duration

        # only get segments that are only overlappin one segments else it means the car or the person went home in between
        # so we do know that those segments are in fact nor really relevant
        # find all overlapping segments and compute the overlap duration
        # only count segments that overlap with exactly one segment from the other list (bidirectional check)

        timings = sorted(timings)

        # def interpolate_positions(ts1, ts2, target_time):
        #     delta = abs((ts2[0] - ts1[0]).total_seconds())
        #     if delta == 0:
        #         return (ts1[0], ts2[1])
        #     lat = ts1[1][0] + (ts2[1][0] - ts1[1][0]) * ((target_time - ts1[0]).total_seconds()) / delta
        #     lon = ts1[1][1] + (ts2[1][1] - ts1[1][1]) * ((target_time - ts1[0]).total_seconds()) / delta
        #     return (target_time, (lat, lon))

        mapped_path = []
        for t in timings:
            t1, p1, f1, idx1 = get_value_from_time_series(path_1, t)  # , interpolate_positions)
            if p1 is None:
                continue
            t2, p2, f2, idx2 = get_value_from_time_series(path_2, t)  # , interpolate_positions)
            if p2 is None:
                continue

            dh1 = dh2 = None

            if home_latitude is not None and home_longitude is not None:
                # check that the position are far away enough from the home position
                dh2 = haversine((p2[0], p2[1]), (home_latitude, home_longitude), unit=Unit.METERS)
                if dh2 < home_bigger_radius_m:
                    continue

                dh1 = haversine((p1[0], p1[1]), (home_latitude, home_longitude), unit=Unit.METERS)
                if dh1 < home_bigger_radius_m:
                    continue

            tracker_1 = path_1[idx1][1]
            tracker_2 = path_2[idx2][1]

            dist = haversine((p1[0], p1[1]), (p2[0], p2[1]), unit=Unit.METERS)
            mapped_path.append((t, dist, dh1, dh2, tracker_1, tracker_2))

        # now find the time segments where distance is small, ie < small_distance_threshold_m
        segments = []
        segment_start = None
        segment_distances = []

        for i, (t, dist, dh1, dh2, gps1, gps2) in enumerate(mapped_path):
            if dist < small_distance_threshold_m:
                # Start a new segment or continue existing one
                if segment_start is None:
                    segment_start = t
                    segment_distances = [dist]
                else:
                    segment_distances.append(dist)
            else:
                # End current segment if one exists
                if segment_start is not None:
                    segment_end = mapped_path[i - 1][0]
                    avg_distance = sum(segment_distances) / len(segment_distances) if segment_distances else 0.0
                    segments.append((segment_start, segment_end, avg_distance))
                    segment_start = None
                    segment_distances = []

        # Handle case where last segment extends to the end
        if segment_start is not None:
            segment_end = mapped_path[-1][0]
            avg_distance = sum(segment_distances) / len(segment_distances) if segment_distances else 0.0
            segments.append((segment_start, segment_end, avg_distance))

        merged_segments = []
        for seg in segments:
            if len(merged_segments) == 0:
                merged_segments.append(seg)
            else:
                last_seg = merged_segments[-1]
                # If segments are close in time, merge them
                if (seg[0] - last_seg[1]).total_seconds() <= HOME_GPS_SEGMENTS_MIN_MERGE_GAP_S:
                    new_end = seg[1]
                    d1 = (last_seg[1] - last_seg[0]).total_seconds()
                    d2 = (seg[1] - seg[0]).total_seconds()
                    avg_distance = ((last_seg[2] * d1) + (seg[2] * d2)) / (d1 + d2)
                    merged_segments[-1] = (last_seg[0], new_end, avg_distance)
                else:
                    merged_segments.append(seg)

        return merged_segments, segments_1_not_home, segments_2_not_home

    async def async_set_off_grid_mode(self, off_grid: bool, for_init: bool):

        do_reset = self.qs_home_is_off_grid != off_grid

        self.qs_home_is_off_grid = off_grid

        if do_reset and for_init is False:
            time = datetime.now(pytz.UTC)

            _LOGGER.warning("async_set_off_grid_mode: %s", off_grid)

            if self.is_off_grid():
                # Fix B (QS-349): restore the battery FIRST — it is the one command
                # that keeps the house alive. Shedding loads is secondary and each
                # load command is an awaited probe + service call.
                if self.battery is not None:
                    # Fault isolation (QS-349 S1): a raising battery restore must not
                    # cancel load shedding or the transition gate below. do_reset is
                    # already committed, so a swallowed error here would otherwise leave
                    # loads running off-grid with no retry.
                    try:
                        await self.battery.launch_command(
                            time=time,
                            command=CMD_GREEN_CHARGE_AND_DISCHARGE,
                            ctxt="launch command CMD_GREEN_CHARGE_AND_DISCHARGE for off grid mode",
                        )
                    except Exception:  # noqa: BLE001 — safety path, isolate the restore
                        _LOGGER.error("Off-grid battery restore failed", exc_info=True)

                for load in self._all_loads:
                    if load.qs_enable_device is False:
                        continue

                    # Fault isolation (QS-349 R2): a raising load command must not
                    # abort shedding of the remaining loads, nor skip the gate and
                    # re-solve below (do_reset is already committed).
                    try:
                        # to force an override reset
                        load.reset_override_state_and_set_reset_ask_time(time)

                        # _LOGGER.info(f"---> Set load idle {load.name} {load.is_load_has_a_command_now_or_coming(time)} {load.get_current_active_constraint(time)} {load.is_load_active(time)}")
                        await load.launch_command(
                            time=time, command=CMD_IDLE, ctxt="launch command idle for off grid mode"
                        )
                    except Exception:  # noqa: BLE001 — safety path, isolate per load
                        _LOGGER.error("Off-grid load shedding failed for %s", load.name, exc_info=True)

                # here we should wait for each load to be idle, nothing will happen before all the loads are idle
                # or ... 3 minutes
                self._switch_to_off_grid_launched = time
            else:
                # back to on-grid: clear the off-grid gate so update_loads resumes immediately
                self._switch_to_off_grid_launched = None

            # force solve
            self.force_next_solve()

            # force an update of all load will recompute what should be computed, like new constraints, etc
            # await self.force_update_all()

    def is_off_grid(self) -> bool:
        """Return whether the home is currently in off-grid mode."""
        return self.qs_home_is_off_grid

    @staticmethod
    def _normalize_off_grid_value(value: str | None) -> str | None:
        """Normalize a string for off-grid state comparison.

        Lowercases, strips whitespace, and removes dashes, underscores, and spaces
        so that user-entered values like 'Off Grid', 'off_grid', 'OFF-GRID' all
        match an HA state like 'offgrid'.
        """
        if value is None:
            return None
        return value.lower().replace(" ", "").replace("_", "").replace("-", "")

    def _compute_off_grid_from_entity_state(self, state_str: str, entity_id: str) -> bool:
        """Determine off-grid boolean from a raw HA entity state string."""
        if state_str in (STATE_UNKNOWN, STATE_UNAVAILABLE):
            return False
        if entity_id.startswith("sensor."):
            normalized = self._normalize_off_grid_value(state_str)
            return normalized == self._off_grid_state_value
        # binary_sensor or switch
        if self._off_grid_inverted:
            return state_str == "off"
        return state_str == "on"

    async def _compute_and_apply_off_grid_state(self, for_init: bool) -> None:
        """Compute the effective off-grid state from mode + real state, then apply it."""
        if self.off_grid_mode == OFF_GRID_MODE_FORCE_OFF_GRID:
            effective = True
        elif self.off_grid_mode == OFF_GRID_MODE_FORCE_ON_GRID:
            effective = False
        else:
            effective = self.qs_home_real_off_grid
        await self.async_set_off_grid_mode(effective, for_init)

    async def async_set_off_grid_mode_option(self, option: str, for_init: bool) -> None:
        """Handle off-grid mode select change."""
        self.off_grid_mode = option
        await self._compute_and_apply_off_grid_state(for_init)

    async def async_notify_all_mobile_apps(self, title: str, message: str) -> None:
        """Send an urgent notification to every mobile_app service registered in HA."""
        if self.hass is None:
            return
        mobile_apps: list[str] = [
            service_name
            for service_name in self.hass.services.async_services_for_domain(Platform.NOTIFY)
            if "mobile" in service_name
        ]
        if not mobile_apps:
            _LOGGER.debug("No mobile_app notification services found, skipping broadcast")
            return
        data = {
            "title": title,
            "message": message,
            "data": {
                "push": {
                    "sound": {
                        "name": "default",
                        "critical": 1,
                        "volume": 1.0,
                    },
                    "interruption-level": "critical",
                },
                "ttl": 0,
                "priority": "high",
                "channel": "alarm_stream",
                "importance": "high",
            },
        }
        for app in mobile_apps:
            _LOGGER.info("Broadcasting off-grid alert to %s", app)
            try:
                await self.hass.services.async_call(
                    domain=Platform.NOTIFY,
                    service=app,
                    service_data=data,
                    blocking=True,
                )
            except ServiceNotFound:
                _LOGGER.warning("Notification service %s not found, skipping", app)
            except HomeAssistantError:
                _LOGGER.error("Failed to send off-grid alert to %s", app, exc_info=True)
            except Exception:  # noqa: BLE001 — safety net for unforeseen errors
                _LOGGER.error("Unexpected error sending off-grid alert to %s", app, exc_info=True)

    def _off_grid_transition_notification(
        self, previous_real_off_grid: bool, current_real_off_grid: bool
    ) -> tuple[str, str] | None:
        """Return the (title, message) for a real on/off-grid transition, or None.

        Content and conditions are unchanged from the inline logic — only the
        override variants and the recovery messages, keyed by the transition
        direction and the current off-grid mode.
        """
        if current_real_off_grid and not previous_real_off_grid:
            if self.off_grid_mode == OFF_GRID_MODE_FORCE_ON_GRID:
                return (
                    "\U0001f6a8 Grid outage detected (override active)",
                    "The power grid appears to be down, but Quiet Solar is forced to on-grid mode. The system will NOT switch to off-grid. Check your installation if this is a real outage.",
                )
            return (
                "\u26a0\ufe0f URGENT: Power grid lost!",
                "Your home has gone off-grid. Quiet Solar is switching to off-grid mode. Non-essential loads will be shut down.",
            )
        if not current_real_off_grid and previous_real_off_grid:
            if self.off_grid_mode == OFF_GRID_MODE_FORCE_ON_GRID:
                return (
                    "\u2705 Grid outage resolved (override was active)",
                    "The power grid is back. The on-grid override is still active.",
                )
            return (
                "\u2705 Power grid restored",
                "Your home is back on-grid. Quiet Solar is switching back to normal mode.",
            )
        return None

    def _register_off_grid_entity_listener(self) -> None:
        """Register a state change listener for the external off-grid entity."""
        if self._off_grid_entity is None or self.hass is None:
            return

        async def _off_grid_entity_state_changed(event: Event[EventStateChangedData]) -> None:
            """Handle state changes of the external off-grid entity."""
            new_state = event.data["new_state"]
            if new_state is None:
                return
            previous_real_off_grid = self.qs_home_real_off_grid
            self.qs_home_real_off_grid = self._compute_off_grid_from_entity_state(
                new_state.state, self._off_grid_entity
            )

            # Fix A (QS-349): schedule the mobile broadcast as a fire-and-forget
            # background task BEFORE awaiting the apply, so neither delays the
            # other. Push notifications route through cloud services (which may
            # hang during an outage) and must never sit in the battery-restore
            # critical path; symmetrically a hung apply must not delay the alarm.
            notification = self._off_grid_transition_notification(previous_real_off_grid, self.qs_home_real_off_grid)
            if notification is not None:
                title, message = notification

                async def _broadcast() -> None:
                    try:
                        await self.async_notify_all_mobile_apps(title=title, message=message)
                    except Exception:  # noqa: BLE001 — background task, log only
                        _LOGGER.error("Off-grid alert broadcast failed", exc_info=True)

                self.hass.async_create_task(_broadcast())

            try:
                await self._compute_and_apply_off_grid_state(for_init=False)
            except Exception:  # noqa: BLE001 — safety-path listener, log only
                _LOGGER.error("Off-grid state apply failed after transition", exc_info=True)

        self._off_grid_unsub = async_track_state_change_event(
            self.hass,
            [self._off_grid_entity],
            _off_grid_entity_state_changed,
        )

        # Read initial state
        current_state = self.hass.states.get(self._off_grid_entity)
        if current_state is not None:
            self.qs_home_real_off_grid = self._compute_off_grid_from_entity_state(
                current_state.state, self._off_grid_entity
            )

    def _unregister_off_grid_entity_listener(self) -> None:
        """Unsubscribe the off-grid entity state listener."""
        if self._off_grid_unsub is not None:
            self._off_grid_unsub()
            self._off_grid_unsub = None

    @property
    def voltage(self) -> float:
        """Return the voltage of the home."""
        return self._voltage

    def get_home_max_available_production_power(self):
        """Return the maximum power currently available from production sources.

        Uses current solar production + battery discharge capacity, capped by
        inverter limits. For DC-coupled batteries the cap is the solar inverter
        rating; for AC-coupled, the battery inverter adds on top.
        """
        available_production_w = 0.0
        if self.solar_plant is not None:
            available_production_w = self.solar_plant.solar_production

        battery_discharge = 0.0
        is_dc_coupled = False
        if self.battery is not None and self.battery.battery_can_discharge():
            max_discharge_power = self.battery.get_max_discharging_power()
            if max_discharge_power is not None:
                battery_discharge = max_discharge_power
                available_production_w += battery_discharge
            is_dc_coupled = self.battery.is_dc_coupled

        if self.solar_plant:
            if is_dc_coupled:
                # DC-coupled: solar + battery share one inverter
                available_production_w = min(available_production_w, self.solar_plant.solar_max_output_power_value)
            else:
                # AC-coupled: battery has its own inverter, cap each independently
                solar_capped = min(
                    self.solar_plant.solar_production,
                    self.solar_plant.solar_max_output_power_value,
                )
                available_production_w = solar_capped + battery_discharge

        return available_production_w

    def get_home_max_phase_amps(self) -> float | int:

        static_amp = self.dyn_group_max_phase_current_conf
        if not self.is_off_grid():
            return static_amp

        # ok we are in off grid mode, we need to limit the current to the max phase current of the home
        available_production_w = self.get_home_max_available_production_power()

        if self.physical_3p:
            available_production_amp = (available_production_w / 3.0) / (self.voltage)
        else:
            available_production_amp = available_production_w / (self.voltage)

        available_production_amp = min(self.dyn_group_max_phase_current_conf, available_production_amp)

        if self.solar_plant:
            available_production_amp = min(available_production_amp, self.solar_plant.solar_max_phase_amps)

        return min(static_amp, available_production_amp)

    @property
    def dyn_group_max_phase_current(self) -> list[float | int]:

        static_amps = super().dyn_group_max_phase_current

        if not self.is_off_grid():
            return static_amps

        available_production_amp = self.get_home_max_phase_amps()

        if self.physical_3p:
            dyn_group_max_phase_current = [available_production_amp, available_production_amp, available_production_amp]
        else:
            dyn_group_max_phase_current = [0, 0, 0]
            dyn_group_max_phase_current[self.mono_phase_index] = available_production_amp

        # _LOGGER.info(f"dyn_group_max_phase_current: Home in off grid mode, setting max phase current to {available_production_amp}A instead of {self.dyn_group_max_phase_current_conf}A")

        dyn_group_max_phase_current = min_amps(dyn_group_max_phase_current, static_amps)

        return dyn_group_max_phase_current

    def get_devices_for_dashboard_section(self, section_name: str) -> list[HADeviceMixin]:

        found = set()

        for list in [self._all_devices, self._disabled_devices]:
            for d in list:
                if isinstance(d, AbstractDevice):
                    if d.dashboard_section == section_name:
                        found.add(d)

        for list in [self._all_devices]:
            for d in list:
                virtual_devices = d.get_attached_virtual_devices()
                for vd in virtual_devices:
                    # attach the virtual device if the main device is in the section
                    if d in found:
                        found.add(vd)
                    # attach the same type of virtual device is there is one in the section
                    for f in found:
                        if vd.device_type == f.device_type or type(vd) == type(f):
                            found.add(vd)
                            break

        found = sorted(found, key=lambda device: device.dashboard_sort_string)

        return found

    def get_best_tariff(self, time: datetime) -> float:
        if self.price_off_peak == 0:
            return self.price_peak
        else:
            return min(self.price_off_peak, self.price_peak)

    def force_next_solve(self):
        self._last_solve_done = None

    def force_next_person_allocation_compute_and_set(self):
        self._last_persons_car_allocation_time = None

    def get_non_controlled_consumption_from_current_forecast_getter(
        self, start_time: datetime
    ) -> tuple[datetime | None, str | float | None]:
        if self.solar_and_consumption_forecast:
            if self.solar_and_consumption_forecast.home_non_controlled_consumption:
                return (
                    self.solar_and_consumption_forecast.home_non_controlled_consumption.get_value_from_current_forecast(
                        start_time
                    )
                )
        return (None, None)

    def get_non_controlled_consumption_best_stored_value_getter(
        self, start_time: datetime
    ) -> tuple[datetime | None, str | float | None]:
        if self.solar_and_consumption_forecast:
            if self.solar_and_consumption_forecast.home_non_controlled_consumption:
                return self.solar_and_consumption_forecast.home_non_controlled_consumption.get_closest_stored_value(
                    start_time
                )
        return (None, None)

    async def compute_non_controlled_forecast(self, time: datetime) -> list[tuple[datetime | None, float | None]]:

        unavoidable_consumption_forecast = []
        if await self.solar_and_consumption_forecast.init_forecasts(time):
            unavoidable_consumption_forecast = self.solar_and_consumption_forecast.compute_non_controlled_forecast_intl(
                time
            )

        return unavoidable_consumption_forecast

    def get_solar_from_current_forecast_getter(
        self, start_time: datetime
    ) -> tuple[datetime | None, str | float | None]:
        if self.solar_plant:
            return self.solar_plant.get_value_from_current_forecast(start_time)
        return (None, None)

    def get_solar_from_current_forecast(
        self, start_time: datetime, end_time: datetime | None = None
    ) -> list[tuple[datetime | None, float | None]]:
        if self.solar_plant:
            return self.solar_plant.get_forecast(start_time, end_time)
        return []

    def _get_today_off_peak_ranges(self, time: datetime) -> list[tuple[datetime, datetime]]:

        if self.price_off_peak == 0:
            return []

        to_prob = [
            (self.tariff_start_1, self.tariff_end_1, self.price_off_peak),
            (self.tariff_start_2, self.tariff_end_2, self.price_off_peak),
        ]

        ranges_off_peak = []

        start_time_local = time.replace(tzinfo=pytz.UTC).astimezone(tz=None)

        for start, end, price in to_prob:
            if start is None or end is None or price is None or price == 0:
                continue

            if start == end:
                continue

            start_utc = (
                datetime.fromisoformat(f"{start_time_local.strftime('%Y-%m-%d')} {start}")
                .replace(tzinfo=None)
                .astimezone(tz=pytz.UTC)
            )
            end_utc = (
                datetime.fromisoformat(f"{start_time_local.strftime('%Y-%m-%d')} {end}")
                .replace(tzinfo=None)
                .astimezone(tz=pytz.UTC)
            )

            if end_utc < start_utc:
                end_utc += timedelta(days=1)

            ranges_off_peak.append((start_utc, end_utc))

        if len(ranges_off_peak) > 1:
            ranges_off_peak = sorted(ranges_off_peak, key=lambda x: x[0])

        return ranges_off_peak

    def get_tariff(self, start_time: datetime, end_time: datetime) -> float:
        if self.price_off_peak == 0:
            return self.price_peak

        ranges_off_peak = self._get_today_off_peak_ranges(start_time)

        if not ranges_off_peak:
            return self.price_peak

        price_start = self.price_peak
        for range_start, range_end in ranges_off_peak:
            if start_time < range_start:
                price_start = self.price_peak
                break
            if start_time < range_end:
                price_start = self.price_off_peak
                break

        price_end = self.price_peak
        for range_start, range_end in ranges_off_peak:
            if end_time < range_start:
                price_end = self.price_peak
                break
            if end_time < range_end:
                price_end = self.price_off_peak
                break

        return max(price_start, price_end)

    def get_tariffs(self, start_time: datetime, end_time: datetime) -> list[tuple[datetime, float]] | float:

        if self.is_off_grid():
            return 0.0

        if self.price_off_peak == 0:
            return self.price_peak

        ranges_off_peak = self._get_today_off_peak_ranges(start_time)

        if not ranges_off_peak:
            return self.price_peak

        span = end_time - start_time
        num_day = span.days + 1
        start_day = start_time.replace(hour=0, minute=0, second=0, microsecond=0)  # beware it is utc time
        tariffs = []
        curr_start = start_day
        for d in range(num_day):
            for first_start, first_end in ranges_off_peak:
                curr_end = first_start + timedelta(days=d)

                if curr_end > curr_start and curr_end >= start_time:
                    if curr_start < start_time:
                        curr_start = start_time
                    tariffs.append((curr_start, self.price_peak))

                curr_start = curr_end
                curr_end = first_end + timedelta(days=d)

                if curr_end > curr_start and curr_end >= start_time:
                    if curr_start < start_time:
                        curr_start = start_time
                    tariffs.append((curr_start, self.price_off_peak))

                curr_start = curr_end

                if curr_end >= end_time:
                    break

        return tariffs

    def get_platforms(self):
        parent = super().get_platforms()
        parent = set(parent)
        parent.update([Platform.SENSOR, Platform.SELECT, Platform.BUTTON, Platform.SWITCH])
        return list(parent)

    def get_car_by_name(self, name: str) -> QSCar | None:
        for car in self._cars:
            if car.name == name:
                return car
        return None

    def get_heat_pumps(self) -> list[QSHeatPump]:
        """Public accessor for registered heat pumps.

        Returns a **snapshot copy** of the internal list so external
        callers can iterate it safely without accidentally mutating the
        home's registry. Mutations must go through `add_device` /
        `remove_device` (CR2 review-fix).

        Callers outside this class (notably the config-flow's radiator
        and climate steps) should prefer this over reaching into
        `home._heat_pumps` directly — the private list may move or be
        renamed and `getattr` lookups silently return an empty list,
        making the heat-pump piloting dropdown vanish without warning
        (M3 review-fix).
        """
        return list(self._heat_pumps)

    def get_person_by_name(self, name: str | None) -> QSPerson | None:
        if name is None:
            return None
        for person in self._persons:
            if person.name == name:
                return person
        return None

    def get_preferred_person_for_car(self, car: QSCar) -> QSPerson | None:
        for person in self._persons:
            preferred_car_name = person.preferred_car
            if preferred_car_name is not None and preferred_car_name == car.name:
                return person
        return None

    def home_consumption_sensor_state_getter(
        self, entity_id: str, time: datetime | None
    ) -> tuple[datetime | None, float | str | None, dict | None] | None:

        if self.home_consumption is None:
            return None

        return (time, self.home_consumption, {})

    def home_available_power_sensor_state_getter(
        self, entity_id: str, time: datetime | None
    ) -> tuple[datetime | None, float | str | None, dict | None] | None:

        if self.home_available_power is None:
            return None

        return (time, self.home_available_power, {})

    def grid_consumption_power_sensor_state_getter(
        self, entity_id: str, time: datetime | None
    ) -> tuple[datetime | None, float | str | None, dict | None] | None:

        if self.grid_consumption_power is None:
            return None

        return (time, self.grid_consumption_power, {})

    def home_non_controlled_consumption_sensor_state_getter(
        self, entity_id: str, time: datetime | None
    ) -> tuple[datetime | None, float | str | None, dict | None] | None:

        # Home real consumption : Solar Production - grid_active_power_sensor - battery_charge_discharge_sensor
        # Available Power : grid_active_power_sensor + battery_charge_discharge_sensor
        # controlled consumption: sum of all controlled loads
        # Non controlled consumption : Home real consumption - controlled consumption

        # get solar production
        solar_production_not_clamped = None
        inverter_output_clamped = None

        battery_charge_clamped = None
        is_battery_dc_coupled = False
        if self.battery is not None:
            is_battery_dc_coupled = self.battery.is_dc_coupled
            battery_charge_clamped = self.battery.get_sensor_latest_possible_valid_value(
                self.battery.charge_discharge_sensor, tolerance_seconds=POWER_ALIGNMENT_TOLERANCE_S, time=time
            )

        if self.solar_plant is None:
            is_battery_dc_coupled = False

        if self.solar_plant is not None:
            self.solar_plant.solar_production = 0.0
            solar_production_not_clamped = None
            if self.solar_plant.solar_inverter_active_power:
                # this one has the battery inside! ... in case of dc coupled battery: but it is clamped to the max power of the inverter
                # the system can't ask more than the clamping of the inverter.
                inverter_output_clamped = self.solar_plant.get_sensor_latest_possible_valid_value(
                    self.solar_plant.solar_inverter_active_power,
                    tolerance_seconds=POWER_ALIGNMENT_TOLERANCE_S,
                    time=time,
                )

            if self.solar_plant.solar_inverter_input_active_power:
                # this one is the TRUE solar production, unclamped. If there is an hybrid charging battery : a part of the battery charge will actually be
                # because of this excess solar production that will go, not matter what inside the battery.
                solar_production_not_clamped = self.solar_plant.get_sensor_latest_possible_valid_value(
                    self.solar_plant.solar_inverter_input_active_power,
                    tolerance_seconds=POWER_ALIGNMENT_TOLERANCE_S,
                    time=time,
                )

            if (
                is_battery_dc_coupled
                and inverter_output_clamped is not None
                and solar_production_not_clamped is not None
                and battery_charge_clamped is None
            ):
                # comparing clamped and not clamped ... but no other way to get battery charge here
                battery_charge_clamped = self.battery.clamp_charge_power(
                    solar_production_not_clamped - inverter_output_clamped
                )

            if inverter_output_clamped is None:
                if (
                    is_battery_dc_coupled
                    and solar_production_not_clamped is not None
                    and battery_charge_clamped is not None
                ):
                    inverter_output_clamped = min(
                        self.solar_plant.solar_max_output_power_value,
                        solar_production_not_clamped - battery_charge_clamped,
                    )
                elif solar_production_not_clamped is not None:
                    inverter_output_clamped = min(
                        solar_production_not_clamped, self.solar_plant.solar_max_output_power_value
                    )

            if solar_production_not_clamped is not None:
                self.solar_plant.solar_production = solar_production_not_clamped
            elif inverter_output_clamped is not None:
                if battery_charge_clamped is not None:
                    solar_production_not_clamped = inverter_output_clamped + battery_charge_clamped
                else:
                    solar_production_not_clamped = inverter_output_clamped
                self.solar_plant.solar_production = solar_production_not_clamped

        elif battery_charge_clamped is not None:
            inverter_output_clamped = 0
            solar_production_not_clamped = 0

        if inverter_output_clamped is None:
            inverter_output_clamped = 0

        if battery_charge_clamped is None:
            battery_charge_clamped = 0

        if self.solar_plant is not None:
            self.solar_plant.inverter_output_power = inverter_output_clamped

        # get grid consumption
        grid_consumption = self.get_sensor_latest_possible_valid_value(
            self.grid_active_power_sensor, tolerance_seconds=POWER_ALIGNMENT_TOLERANCE_S, time=time
        )

        home_consumption = None
        if self.accurate_power_sensor is not None:
            home_consumption = self.get_sensor_latest_possible_valid_value(
                self.accurate_power_sensor, tolerance_seconds=POWER_ALIGNMENT_TOLERANCE_S, time=time
            )
            if home_consumption is not None and grid_consumption is None:
                if is_battery_dc_coupled:
                    grid_consumption = inverter_output_clamped - home_consumption
                else:
                    grid_consumption = inverter_output_clamped - home_consumption - battery_charge_clamped

        if home_consumption is None and grid_consumption is not None:
            if is_battery_dc_coupled:
                home_consumption = inverter_output_clamped - grid_consumption
            else:
                home_consumption = inverter_output_clamped - grid_consumption - battery_charge_clamped

        if grid_consumption is None or home_consumption is None:
            self.home_non_controlled_consumption = None
            self.home_consumption = None
            self.home_available_power = None
            self.grid_consumption_power = None
        else:
            controlled_consumption = 0.0
            for device in self._childrens:
                if isinstance(device, HADeviceMixin):
                    if device.qs_enable_device is False:
                        continue
                    p = device.get_device_power_latest_possible_valid_value(
                        tolerance_seconds=POWER_ALIGNMENT_TOLERANCE_S,
                        time=time,
                        ignore_auto_and_user_overridden_load=True,
                    )
                    if p is not None:
                        controlled_consumption += p
            piloted_sets = set()
            for load in self._all_loads:
                if load.qs_enable_device is False:
                    continue
                if load.is_user_overridden() is True:
                    continue  # don't add piloted devices of overridden loads
                    # Note: _all_loads is typed list[AbstractLoad] and never contains
                    # QSDynamicGroup (which inherits AbstractDevice, not AbstractLoad),
                    # so is_user_overridden() always returns bool, never None.
                if len(load.devices_to_pilot) != 0:
                    piloted_sets.update(load.devices_to_pilot)

            for piloted_device in piloted_sets:
                p = piloted_device.get_device_power_latest_possible_valid_value(
                    tolerance_seconds=POWER_ALIGNMENT_TOLERANCE_S, time=time, ignore_auto_and_user_overridden_load=True
                )
                if p is not None:
                    controlled_consumption += p

            self.grid_consumption_power = grid_consumption
            self.home_non_controlled_consumption = home_consumption - controlled_consumption
            self.home_consumption = home_consumption
            self.home_available_power = grid_consumption + battery_charge_clamped

            # For DC-coupled: subtract the DC overflow that is forced into the
            # battery and can never reach AC loads
            dc_overflow = 0.0
            if is_battery_dc_coupled and battery_charge_clamped > 0 and solar_production_not_clamped is not None:
                if self.solar_plant is not None and self.solar_plant.solar_max_output_power_value < MAX_POWER_INFINITE:
                    dc_overflow = max(0.0, solar_production_not_clamped - self.solar_plant.solar_max_output_power_value)
                    dc_overflow = min(dc_overflow, battery_charge_clamped)
                    self.home_available_power -= dc_overflow

            # If grid is importing while battery charges voluntarily, the
            # system is not redirecting charge to cover AC demand.  Don't
            # count voluntary charge as available.
            if battery_charge_clamped > 0:
                voluntary_charge = battery_charge_clamped - dc_overflow
                if voluntary_charge > 0 and grid_consumption < -200.0:
                    prev = self.home_available_power
                    self.home_available_power = min(self.home_available_power, 0.0)
                    _LOGGER.warning(
                        "Home available_power CLAMPED to 0: grid importing %.2f while battery charges %.2f voluntarily (dc_overflow:%.2f), was %.2f",
                        grid_consumption,
                        voluntary_charge,
                        dc_overflow,
                        prev,
                    )

            # clamp the available power to what could be really available, to not get from the grid
            if self.home_available_power > 0:
                # we need to check if what is available will "really" be available to consume by any dynamic load ...

                # grid_consumption is used directly: positive (export) adds
                # redirectable capacity, negative (import) represents a debt
                # that reduces what is truly available for new loads.

                max_available_home_power = MAX_POWER_INFINITE
                if self.battery is None or is_battery_dc_coupled:
                    if (
                        self.solar_plant is not None
                        and self.solar_plant.solar_max_output_power_value < MAX_POWER_INFINITE
                    ):
                        inverter_headroom = max(
                            0, self.solar_plant.solar_max_output_power_value - inverter_output_clamped
                        )
                        # DC-coupled battery charges on the DC bus; stopping
                        # that charge frees DC power for the inverter, but
                        # only up to inverter AC headroom. Charge beyond
                        # headroom is DC overflow (production > inverter AC
                        # capacity) and cannot reach AC loads.
                        if is_battery_dc_coupled and battery_charge_clamped > 0:
                            dc_battery_redirectable = min(battery_charge_clamped, inverter_headroom)
                            max_available_home_power = grid_consumption + dc_battery_redirectable
                        else:
                            max_available_home_power = grid_consumption + inverter_headroom
                        max_available_home_power = max(0, max_available_home_power)
                        max_available_home_power = min(
                            max_available_home_power, self.solar_plant.solar_max_output_power_value
                        )
                    else:
                        max_available_home_power = MAX_POWER_INFINITE
                else:
                    max_battery_discharge = self.battery.battery_get_current_possible_max_discharge_power()
                    if self.solar_plant is None:
                        max_available_home_power = max_battery_discharge
                    elif self.solar_plant.solar_max_output_power_value < MAX_POWER_INFINITE:
                        # AC-coupled: inverter and battery are independent
                        # paths, max available is their combined capacity
                        max_available_home_power = max(
                            0,
                            max_battery_discharge
                            + self.solar_plant.solar_max_output_power_value
                            - inverter_output_clamped
                            + grid_consumption,
                        )
                        # Cap at combined physical maximum of both paths
                        max_available_home_power = min(
                            max_available_home_power,
                            self.solar_plant.solar_max_output_power_value + max_battery_discharge,
                        )

                if self.home_available_power > (1.05 * max_available_home_power):  # 5% tolerance
                    _LOGGER.warning(
                        "Home available_power CLAMPED to max available home power: from %.2f to  %.2f, (inverter_output_clamped:%.2f, max_available_home_power:%.2f)",
                        self.home_available_power,
                        max(0.0, 1.05 * max_available_home_power),
                        inverter_output_clamped,
                        max_available_home_power,
                    )
                    self.home_available_power = max(0.0, 1.05 * max_available_home_power)

        val = self.home_non_controlled_consumption

        # slight hack to push the value to history:
        self.add_to_history(self.home_available_power_sensor, time)
        self.add_to_history(self.grid_consumption_power_sensor, time)

        if val is None:
            return None

        return (time, val, {})

    def get_current_over_clamp_production_power(self) -> float:

        if self.solar_plant is None:
            return 0.0

        return self.solar_plant.get_current_over_clamp_production_power()

    def get_current_maximum_production_output_power(self) -> float:

        if self.solar_plant is not None:
            # we need to check if what is available will "really" be available to consume by any dynamic load ...
            maximum_solar_production_output = float(self.solar_plant.solar_max_output_power_value)
        else:
            maximum_solar_production_output = 0.0

        is_dc_coupled = False
        if self.battery is not None:
            max_battery_discharge = float(self.battery.battery_get_current_possible_max_discharge_power())
            is_dc_coupled = self.battery.is_dc_coupled
        else:
            max_battery_discharge = 0.0

        # check what could really be the max production output...because we could not reach the max inverter output
        # with the current production of the solar plant + battery discharge
        if is_dc_coupled and maximum_solar_production_output > 0.0:
            if (
                self.solar_plant is not None
                and float(self.solar_plant.solar_production) + max_battery_discharge < maximum_solar_production_output
            ):
                maximum_production_output = min(
                    maximum_solar_production_output, float(self.solar_plant.solar_production) + max_battery_discharge
                )
            else:
                maximum_production_output = maximum_solar_production_output
        else:
            maximum_production_output = maximum_solar_production_output + max_battery_discharge

        return maximum_production_output

    def get_grid_active_power_values(
        self, duration_before_s: float, time: datetime
    ) -> list[tuple[datetime | None, str | float | None, Mapping[str, Any] | None | dict]]:
        return self.get_state_history_data(self.grid_active_power_sensor, duration_before_s, time)

    def get_available_power_values(
        self, duration_before_s: float, time: datetime
    ) -> list[tuple[datetime | None, str | float | None, Mapping[str, Any] | None | dict]]:
        return self.get_state_history_data(self.home_available_power_sensor, duration_before_s, time)

    def get_grid_consumption_power_values(
        self, duration_before_s: float, time: datetime
    ) -> list[tuple[datetime | None, str | float | None, Mapping[str, Any] | None | dict]]:
        return self.get_state_history_data(self.grid_consumption_power_sensor, duration_before_s, time)

    # no need to overcharge anymore now that a home can have an accurate power sensor ... and has always a secondary sensor for hone consumptionconsumption
    # def get_device_amps_consumption(self, tolerance_seconds: float | None, time:datetime) -> list[float|int] | None:

    def battery_can_discharge(self):

        if self.battery is None:
            return False

        return self.battery.battery_can_discharge()

    def get_battery_charge_values(
        self, duration_before_s: float, time: datetime
    ) -> list[tuple[datetime | None, str | float | None, Mapping[str, Any] | None | dict]]:
        if self.battery is None:
            return []
        return self.battery.get_state_history_data(self.battery.charge_discharge_sensor, duration_before_s, time)

    async def set_max_discharging_power(self, power: float | None = None, blocking: bool = False):
        if self.battery is not None:
            await self.battery.set_max_discharging_power(power, blocking)

    async def set_max_charging_power(self, power: float | None, blocking: bool = False):
        if self.battery is not None:
            await self.battery.set_max_charging_power(power, blocking)

    def _set_topology(self):

        self._name_to_groups = {}
        for group in self._all_dynamic_groups:
            self._name_to_groups[group.name] = group
            group._childrens = []

        for group in self._all_dynamic_groups:
            if self != group:
                # it is not home
                father = self._name_to_groups.get(group.dynamic_group_name, self)
                father._childrens.append(group)
                group.father_device = father

        for load in self._all_loads:
            if isinstance(load, QSDynamicGroup):
                continue
            load.father_device = None

        for load in self._all_loads:
            if isinstance(load, QSDynamicGroup):
                continue
            father = self._name_to_groups.get(load.dynamic_group_name, self)
            if load.father_device == father:
                # already in the group
                _LOGGER.warning("_set_topology Load %s already in its froup %s", load.name, father.name)
                continue
            if load.father_device is not None:
                _LOGGER.warning(
                    f"_set_topology Load {load.name} already in added elsewhere in {load.father_device} we wanted {father.name}"
                )
                continue

            father._childrens.append(load)
            load.father_device = father

        self._name_to_piloted_devices = {}
        for piloted_device in self._all_piloted_devices:
            self._name_to_piloted_devices[piloted_device.name] = piloted_device
            piloted_device.clients = []

        for load in self._all_loads:
            load.devices_to_pilot = []
            if load.piloted_device_name is not None:
                piloted_device = self._name_to_piloted_devices.get(load.piloted_device_name, None)
                if piloted_device is not None:
                    load.devices_to_pilot.append(piloted_device)
                    piloted_device.clients.append(load)

    def add_device(self, device):

        device.home = self

        # NOTE: there is no per-device dashboard-section migration here.
        # `QSHome.__init__` ensures every bundled `DASHBOARD_DEFAULT_SECTIONS`
        # entry is present in `self.dashboard_sections` (minus
        # `CONF_DASHBOARD_SECTIONS_USER_REMOVED`), so a device's
        # requested section is guaranteed to resolve as long as it's a
        # bundled default. Custom section names are the user's
        # responsibility (configure them via the home options form).

        if isinstance(device, QSBattery):
            self.physical_battery = device
        elif isinstance(device, QSCar):
            if device not in self._cars:
                self._cars.append(device)
        elif isinstance(device, QSChargerGeneric):
            if device not in self._chargers:
                self._chargers.append(device)
        elif isinstance(device, QSSolar):
            self.physical_solar_plant = device
        elif isinstance(device, QSPerson):
            if device not in self._persons:
                self._persons.append(device)
        elif isinstance(device, QSHeatPump):
            if device not in self._heat_pumps:
                self._heat_pumps.append(device)

        if isinstance(device, PilotedDevice):
            if device not in self._all_piloted_devices:
                self._all_piloted_devices.append(device)

        if isinstance(device, AbstractLoad):
            if device not in self._all_loads:
                self._all_loads.append(device)

        if isinstance(device, QSDynamicGroup):
            # it can be home....
            if device not in self._all_dynamic_groups:
                self._all_dynamic_groups.append(device)

        if isinstance(device, HADeviceMixin):
            if device not in self._all_devices:
                device.register_all_on_change_states()
                self._all_devices.append(device)

            for attached_device in device.get_attached_virtual_devices():
                if isinstance(attached_device, AbstractDevice):
                    self.add_device(attached_device)

        # will redo the whole topology each time
        self._set_topology()

    def remove_device(self, device):

        if device == self:
            self._unregister_off_grid_entity_listener()
            return

        device.home = self

        if isinstance(device, QSBattery):
            # F-020 / QS-491 D8: no forced charge may outlive QS — but in a home mode that does
            # not drive the battery, once released, a manual charge is the user's and survives
            if self._drives_battery() or self._battery_release_pending:
                device.schedule_grid_charge_release()
            # a pending release belongs to this battery, never to the next one (QS-491 F-005)
            self._battery_release_pending = False
            self.physical_battery = None
        elif isinstance(device, QSCar):
            for charger in self._chargers:
                if charger.car is device:
                    charger.detach_car()
            try:
                self._cars.remove(device)
            except Exception as e:
                _LOGGER.warning(
                    f"Attempted to remove car {device.name} that was not in the list of cars {e}",
                    exc_info=True,
                    stack_info=True,
                )
        elif isinstance(device, QSChargerGeneric):
            if device.car is not None:
                device.detach_car()
            try:
                self._chargers.remove(device)
            except Exception as e:
                _LOGGER.warning(
                    f"Attempted to remove charger {device.name} that was not in the list of chargers {e}",
                    exc_info=True,
                    stack_info=True,
                )
        elif isinstance(device, QSSolar):
            self.physical_solar_plant = None

        if isinstance(device, QSPerson):
            try:
                self._persons.remove(device)
            except Exception as e:
                _LOGGER.warning(
                    f"Attempted to remove person {device.name} that was not in the list of persons {e}",
                    exc_info=True,
                    stack_info=True,
                )

        if isinstance(device, QSHeatPump):
            try:
                self._heat_pumps.remove(device)
            except Exception as e:
                _LOGGER.warning(
                    f"Attempted to remove heat pump {device.name} that was not in the list of heat pumps {e}",
                    exc_info=True,
                    stack_info=True,
                )

        if isinstance(device, PilotedDevice):
            try:
                self._all_piloted_devices.remove(device)
            except Exception as e:
                _LOGGER.warning(
                    f"Attempted to remove pilted device {device.name} that was not in the list of piloted devices {e}",
                    exc_info=True,
                    stack_info=True,
                )

        if isinstance(device, AbstractLoad):
            try:
                self._all_loads.remove(device)
            except Exception as e:
                _LOGGER.warning(
                    f"Attempted to remove load {device.name} that was not in the list of loads {e}",
                    exc_info=True,
                    stack_info=True,
                )

        if isinstance(device, QSDynamicGroup):
            try:
                self._all_dynamic_groups.remove(device)
            except Exception as e:
                _LOGGER.warning(
                    f"Attempted to remove dynamic group {device.name} that was not in the list of dynamic groups {e}",
                    exc_info=True,
                    stack_info=True,
                )

        if isinstance(device, HADeviceMixin):
            for attached_device in device.get_attached_virtual_devices():
                self.remove_device(attached_device)

            try:
                self._all_devices.remove(device)
            except Exception:
                _LOGGER.warning("Attempted to remove device %s that was not in the list of devices", device.name)

        # will redo the whole topology each time
        self._set_topology()

    def add_disabled_device(self, device):
        if device not in self._disabled_devices:
            self._disabled_devices.append(device)

    def remove_disabled_device(self, device):
        try:
            self._disabled_devices.remove(device)
        except Exception as e:
            _LOGGER.warning(
                f"Attempted to remove device form disabled list {device.name} that was not in the list of disabled devices {e}",
                exc_info=True,
                stack_info=True,
            )

    async def finish_setup(self, time: datetime) -> bool:
        """
        Check if the home setup is finished.
        This is used to determine if the home is ready to be used.
        """

        if self._init_completed:
            return True

        # check if we have some devices
        if not self._all_devices:
            return False

        # check if we have a battery
        # if self.battery is None:
        #    return False

        # check if we have a solar plant
        # if self.solar_plant is None:
        #    return False

        # check if we have at least one load ... we may have zero if they are all disabled in fact!
        if not self._all_loads and not self._disabled_devices:
            return False

        for load in self._all_loads:
            if load.externally_initialized_constraints is False:
                return False

        for device in self._all_devices:
            if getattr(device, "config_entry_initialized", True) is False:
                return False

        for device in self._all_devices:
            if isinstance(device, AbstractDevice) and device.qs_enable_device:
                if isinstance(device, HADeviceMixin):
                    device.root_device_post_home_init(time)

        for device in self._all_devices:
            try:
                await device.update_states(time)
            except Exception as err:
                if isinstance(device, AbstractDevice):
                    _LOGGER.error(
                        f"Error updating states for device:{device.name} error: {err}", exc_info=True, stack_info=True
                    )
                else:
                    _LOGGER.error(
                        "Error updating states for unknown element %s %s", err, exc_info=True, stack_info=True
                    )

        self._init_completed = True
        return True

    async def update_loads_constraints(self, time: datetime):

        if self.home_mode is None or self.home_mode in [
            QSHomeMode.HOME_MODE_OFF.value,
            QSHomeMode.HOME_MODE_SENSORS_ONLY.value,
        ]:
            return

        if await self.finish_setup(time) is False:
            _LOGGER.info("update_loads_constraints: Home not finished setup, skipping")
            return

        # check for active loads
        for load in self._all_loads:
            now_local_date = time.replace(tzinfo=pytz.UTC).astimezone(tz=None)
            prev_local_date = (
                now_local_date
                if load.last_check_update is None
                else load.last_check_update.replace(tzinfo=pytz.UTC).astimezone(tz=None)
            )

            if prev_local_date.day != now_local_date.day:
                # we should reset some stuffs
                _LOGGER.info("update_live_constraints: day has changed, reset daily load datas for %s", load.name)
                load.reset_daily_load_datas(time)

            if load.qs_enable_device is False:
                pass
            elif self._switch_to_off_grid_launched is None:  # check for re-entrance
                if await load.do_run_check_load_activity_and_constraints(time):
                    self.force_next_solve()

            load.last_check_update = time

    async def _prepare_data_for_dump(self, start, end):
        car_data = []
        for car in self._cars:
            car_positions = None
            car_odos = None

            if car.car_tracker:
                car_positions = await load_from_history(
                    self.hass, car.car_tracker, start - HOME_SEGMENT_PRE_DELTA_TIMEDELTA, end, no_attributes=False
                )
            if car_positions is None:
                car_positions = []

            if car.car_odometer_sensor:
                car_odos = await load_from_history(
                    self.hass,
                    car.car_odometer_sensor,
                    start - HOME_SEGMENT_PRE_DELTA_TIMEDELTA,
                    end,
                    no_attributes=False,
                )
            if car_odos is None:
                car_odos = []

            car_data.append((car.name, car_positions, car_odos))

        person_data = []
        for person in self._persons:
            person_entity_id = person.person_entity_id
            tracker = person.get_tracker_id()

            person_positions = await load_from_history(
                self.hass, tracker, start - HOME_SEGMENT_PRE_DELTA_TIMEDELTA, end, no_attributes=False
            )
            if person_positions is None:
                person_positions = []

            person_data.append((person_entity_id, person_positions))

        return [start, end, car_data, person_data]

    async def dump_person_car_data_for_debug(self, time: datetime, storage_path: str):

        local_day, local_day_shifted, local_day_utc, is_passed_limit = self._compute_person_needed_time_and_date(time)
        if is_passed_limit is False:
            local_day_utc = local_day_utc - timedelta(days=1)

        # we are after 4am of the current day, we can recompute the last PERSON_HISTORY_BACKFILL_DAYS days
        # we shift to 4am to have mileage from 4am to 4am,

        data_to_save = []  # list of (start, end, [(car_name, car_positions, car_odos)], [(person, person_positions)])
        min_start = None
        max_end = None

        for d in range(0, PERSON_HISTORY_BACKFILL_DAYS):
            start = local_day_utc - timedelta(days=d + 1) + timedelta(hours=HOME_PERSON_CAR_DAY_JOURNEY_START_HOURS)
            end = local_day_utc - timedelta(days=d) + timedelta(hours=HOME_PERSON_CAR_DAY_JOURNEY_START_HOURS)

            if min_start is None or start < min_start:
                min_start = start
            if max_end is None or end > max_end:
                max_end = end

            range_data = await self._prepare_data_for_dump(start, end)
            data_to_save.append(range_data)

        final_data = {
            "full_range": await self._prepare_data_for_dump(min_start, max_end),
            "per_day": data_to_save,
            "time": time,
            "local_day_utc": local_day_utc,
        }

        file_path = join(storage_path, "person_and_car.pickle")

        def _pickle_save(file_path, obj):
            with open(file_path, "wb") as file:
                pickle.dump(obj, file)

        await self.hass.async_add_executor_job(_pickle_save, file_path, final_data)

    async def update_forecast_probers(self, time: datetime):

        if self.home_mode is None or self.home_mode in [
            QSHomeMode.HOME_MODE_OFF.value,
        ]:
            return

        prev_time = self._last_forecast_probe_time
        self._last_forecast_probe_time = time

        if await self.finish_setup(time) is False:
            _LOGGER.info("update_forecast_probers: Home not finished setup, skipping")
            return

        if await self.solar_and_consumption_forecast.init_forecasts(time) is False:
            _LOGGER.info("update_forecast_probers: solar_and_consumption_forecast not ready skipping")
            return

        for name, prober in self.home_non_controlled_power_forecast_sensor_values_providers.items():
            self.home_non_controlled_power_forecast_sensor_values[name] = prober.push_and_get(time)

        if self.solar_plant:
            await self.solar_plant.update_forecast_probers(time)

        if prev_time is not None:
            # car  / person forecasts probers
            # to be called at end of day to compute the finished day of cars mileage

            prev_local_day, prev_local_day_shifted, prev_local_day_utc, prev_is_passed_limit = (
                self._compute_person_needed_time_and_date(prev_time)
            )
            local_day, local_day_shifted, local_day_utc, is_passed_limit = self._compute_person_needed_time_and_date(
                time
            )

            # first check the existing values for the persons, if one is empty
            # we should recompute everyone as much as possible
            if is_passed_limit:
                # we are after 4am of the current day,

                has_person_to_recompute = False
                for person in self._persons:
                    if person.should_recompute_history(time):
                        _LOGGER.warning("update_forecast_probers: %s not initialized", person.name)
                        has_person_to_recompute = True

                if has_person_to_recompute:
                    # we are after 4am of the current day, we can recompute the last PERSON_HISTORY_BACKFILL_DAYS days
                    # we shift to 4am to have mileage from 4am to 4am,
                    await self.recompute_people_historical_data(time)

                if local_day_shifted != prev_local_day_shifted:
                    # we changed day, we can compute the previous day
                    await self._compute_and_store_person_car_forecasts(local_day_utc)
                    _LOGGER.info(
                        f"update_forecast_probers: compute prev day {local_day_shifted}/{prev_local_day_shifted} -> {local_day_utc}"
                    )

    def _compute_person_needed_time_and_date(self, time: datetime):

        local = time.replace(tzinfo=pytz.UTC).astimezone(tz=None)
        local_shifted = local - timedelta(
            hours=HOME_PERSON_CAR_DAY_JOURNEY_START_HOURS
        )  # we shift to 4am to have mileage from 4am to 4am,
        local_day_shifted = datetime(local_shifted.year, local_shifted.month, local_shifted.day, tzinfo=None)
        local_day = datetime(local.year, local.month, local.day, tzinfo=None)
        local_day_utc = local_day.replace(tzinfo=None).astimezone(tz=pytz.UTC)

        is_passed_limit = False
        if time > local_day_utc + timedelta(hours=HOME_PERSON_CAR_DAY_JOURNEY_START_HOURS):
            is_passed_limit = True

        return local_day, local_day_shifted, local_day_utc, is_passed_limit

    async def recompute_people_historical_data(self, time: datetime | None = None):

        if time is None:
            time = datetime.now(tz=pytz.UTC)

        for person in self._persons:
            person.historical_mileage_data = []

        local_day, local_day_shifted, local_day_utc, is_passed_limit = self._compute_person_needed_time_and_date(time)

        if is_passed_limit:
            delta = 0
        else:
            delta = 1
        for d in range(delta, PERSON_HISTORY_BACKFILL_DAYS + delta):
            await self._compute_and_store_person_car_forecasts(local_day_utc, day_shift=d)

        for person in self._persons:
            person.has_been_initialized = True
            person.update_person_forecast(force_update=True)

        _LOGGER.warning("update_forecast_probers: recomputed all persons historical data")

    async def _compute_and_store_person_car_forecasts(self, local_day_utc: datetime, day_shift: int = 0):

        start = local_day_utc - timedelta(days=day_shift + 1) + timedelta(hours=HOME_PERSON_CAR_DAY_JOURNEY_START_HOURS)
        end = local_day_utc - timedelta(days=day_shift) + timedelta(hours=HOME_PERSON_CAR_DAY_JOURNEY_START_HOURS)

        persons_mileage = await self._compute_mileage_for_period_per_person(start, end)

        for person in persons_mileage:
            if (
                persons_mileage[person][1] is not None
                and persons_mileage[person][0] is not None
                and persons_mileage[person][0] > 0
            ):
                person.add_to_mileage_history(
                    day=start, mileage=persons_mileage[person][0], leave_time=persons_mileage[person][1]
                )

    @staticmethod
    def _build_raw_energy_matrix(
        p_s: list[tuple],
        c_s: list,
        c_name_to_index: dict[str, int],
        time: datetime,
    ) -> tuple[np.ndarray, float]:
        """Build a raw energy matrix with sentinel values and track E_max.

        Sentinel values in the returned matrix:
          0.0  = unauthorized pair (person cannot drive car)
         -1.0  = no departure forecast (or forecast too far in the future)
         -2.0  = car data error
         -3.0  = already covered (no charging needed)
         >0    = diff_energy in Wh
        """
        costs = np.zeros((len(p_s), len(c_s)), dtype=np.float64)
        E_max = 0.0
        far_future_threshold = timedelta(seconds=FAR_FUTURE_FORECAST_THRESHOLD_S)

        for person_index, (person, p_leave_time, p_mileage) in enumerate(p_s):
            is_far_future = p_leave_time is not None and (p_leave_time - time) > far_future_threshold

            for p_car in person.get_authorized_cars():
                car_index = c_name_to_index.get(p_car.name, None)
                if car_index is None:
                    continue

                if p_leave_time is None or is_far_future:
                    score = -1.0
                else:
                    is_covered, current_soc, needed_soc, diff_energy = (
                        p_car.get_adapt_target_percent_soc_to_reach_range_km(p_mileage, time)
                    )
                    if is_covered is None:
                        score = -2.0
                    elif is_covered is True:
                        score = -3.0
                    elif diff_energy is None:
                        score = -2.0
                    else:
                        E_max = max(E_max, diff_energy)
                        score = diff_energy

                costs[person_index, car_index] = score

        return costs, E_max

    @staticmethod
    def _finalize_cost_matrix(
        raw_energy: np.ndarray,
        E_max: float,
        p_s: list[tuple],
        c_s: list,
        preferred_car_penalty: float,
    ) -> np.ndarray:
        """Convert raw sentinel-based energy matrix into a cost matrix for the Hungarian algorithm.

        Sentinel mapping (all no-need branches nudge a plugged car by
        PLUGGED_COVERED_CAR_PENALTY_WH so a person needing no charge prefers an
        unplugged car — QS-351 review-fix #03 N-4):
          0.0 (unauthorized)  -> maxi_val (effectively forbidden)
         -1.0 (no forecast)   -> E_max + 1.0 (+ plugged nudge if plugged)
         -2.0 (car data err)  -> E_max + 1.0 (+ plugged nudge if plugged)
         -3.0 (covered)       -> 0.0 if car is unplugged,
                                 PLUGGED_COVERED_CAR_PENALTY_WH if plugged

        The plugged-covered penalty discourages "wasting" a plugged-in car on a
        trip that needs no charging, saving it for someone who actually needs
        the car charged. It is an *absolute* tie-break (QS-351): it must stay
        below the ``E_max + 1.0`` sentinels, below the pass-2 offset and below
        any real charging need — never E_max-relative, or it would price a
        covered plugged car above every real need and so manufacture charging
        demand. See const.py for the full ordering relations (i)-(iii).
        """
        costs = raw_energy.copy()
        maxi_val = max(1e12, (E_max + 1.0) * (1.0 + max(len(c_s), len(p_s))))
        plugged_covered_penalty = PLUGGED_COVERED_CAR_PENALTY_WH

        for person_index in range(len(p_s)):
            for car_index in range(len(c_s)):
                is_plugged = c_s[car_index].charger is not None
                if costs[person_index, car_index] == 0.0:
                    costs[person_index, car_index] = maxi_val
                else:
                    if costs[person_index, car_index] in (-1.0, -2.0):
                        # No-need sentinel: prefer an unplugged car for a person
                        # who needs no charging (nudge the plugged option).
                        sentinel_cost = E_max + 1.0
                        if is_plugged:
                            sentinel_cost += plugged_covered_penalty
                        costs[person_index, car_index] = sentinel_cost
                    elif costs[person_index, car_index] == -3.0:
                        if is_plugged:
                            costs[person_index, car_index] = plugged_covered_penalty
                        else:
                            costs[person_index, car_index] = 0.0

                    if preferred_car_penalty > 0.0:
                        person = p_s[person_index][0]
                        if person.preferred_car != c_s[car_index].name:
                            costs[person_index, car_index] += preferred_car_penalty

        return costs

    @staticmethod
    def _compute_assignment_energy(
        assignment: dict[int, int],
        raw_energy: np.ndarray,
    ) -> float:
        """Compute total real charging energy for an assignment using raw energy values.

        Only counts positive diff_energy values (actual charging needed).
        Sentinels (-1, -2, -3) and unauthorized (0) are treated as zero energy.
        """
        total = 0.0
        for person_index, car_index in assignment.items():
            val = raw_energy[person_index, car_index]
            if val > 0.0:
                total += val
        return total

    async def compute_and_set_best_persons_cars_allocations(
        self, time: datetime | None = None, force_update=False, do_notify=True
    ) -> dict[str, QSPerson]:

        if time is None:
            time = datetime.now(tz=pytz.UTC)

        initial_car_allocated_persons = {}

        for car in self._cars:
            initial_car_allocated_persons[car.name] = car.current_forecasted_person

        if (
            self._last_persons_car_allocation_time is None
            or force_update
            or (time - self._last_persons_car_allocation_time).total_seconds() > HOME_PERSON_CAR_ALLOCATION_CACHE_S
        ):
            self._last_persons_car_allocation_time = time
            self._last_persons_car_allocation = {}

            covered_cars = set()
            covered_persons = set()

            for car in self._cars:
                car.current_forecasted_person = None

                # QS-353 A′: resolve the effective pin — a genuine user pin, else
                # an unexpired system hold; an expired hold is cleared and yields
                # None. Expiry is evaluated here, so a held car becomes free at most
                # HOME_PERSON_CAR_ALLOCATION_CACHE_S after `until` (or on force_update).
                _person_name = car.get_pinned_person_name(time)

                if _person_name is None:
                    continue

                if _person_name == FORCE_CAR_NO_PERSON_ATTACHED:
                    covered_cars.add(car.name)
                    continue

                p_per = self.get_person_by_name(_person_name)
                if p_per is not None:
                    if car.name not in p_per.authorized_cars:
                        _LOGGER.warning(
                            "get_best_persons_cars_allocations: clearing stale manual assignment "
                            "Car:%s -> Person:%s (not authorized)",
                            car.name,
                            p_per.name,
                        )
                        # QS-353 A-1/C-17: source-aware — clear the user store only
                        # for a genuine user pin; always drop the hold (a no-op for
                        # a pin-only car, D5), so a hold-only car keeps its store.
                        if car.get_user_originated("person_name") is not None:
                            car.clear_all_user_originated()
                        car.clear_system_person_hold()
                        continue
                    self._last_persons_car_allocation[car.name] = p_per
                    covered_persons.add(p_per.name)
                    covered_cars.add(car.name)

            for car in self._cars:
                # after direct assignement force invited cars to not be assigned
                if car.car_is_invited:
                    covered_cars.add(car.name)

            person_forecasts: dict[str, tuple[datetime | None, float | None]] = {}
            for person in self._persons:
                if person.name in covered_persons:
                    continue
                p_leave_time, p_mileage = person.update_person_forecast(time, force_update=True)
                if p_mileage is not None:
                    person_forecasts[person.name] = (p_leave_time, p_mileage)

            p_s = []
            for person in self._persons:
                if person.name in covered_persons:
                    continue
                forecast = person_forecasts.get(person.name)
                if forecast is None:
                    # no forecast no assignement, we consider the person as covered to not have them in the optimization problem
                    covered_persons.add(person.name)
                    continue
                p_s.append((person, forecast[0], forecast[1]))

            c_s = []
            c_name_to_index = {}
            for car in self._cars:
                if car.name in covered_cars:
                    continue
                c_name_to_index[car.name] = len(c_s)
                c_s.append(car)

            # Pre-filter persons who have no authorized car in the current set
            c_names = {c.name for c in c_s}
            p_s = [
                (person, leave_time, mileage)
                for person, leave_time, mileage in p_s
                if any(c.name in c_names for c in person.get_authorized_cars())
            ]

            if len(p_s) == 0 or len(c_s) == 0:
                _LOGGER.info("get_best_persons_cars_allocations: No persons or cars to allocate")
            else:
                raw_energy, E_max = self._build_raw_energy_matrix(p_s, c_s, c_name_to_index, time)

                # Log the raw energy matrix for diagnosis
                person_names = [p[0].name for p in p_s]
                car_names = [c.name for c in c_s]
                for pi, pname in enumerate(person_names):
                    row_str = ", ".join(f"{car_names[ci]}={raw_energy[pi, ci]:.1f}" for ci in range(len(car_names)))
                    _LOGGER.debug(
                        "get_best_persons_cars_allocations: raw_energy[%s] = [%s]",
                        pname,
                        row_str,
                    )

                costs_energy = self._finalize_cost_matrix(
                    raw_energy, E_max, p_s, c_s, preferred_car_penalty=PASS1_PREFERRED_CAR_PENALTY_WH
                )
                assignment_energy = hungarian_algorithm(costs_energy)
                total_energy_optimal = self._compute_assignment_energy(assignment_energy, raw_energy)

                # Pass-2 preferred-car offset. It must dominate the *aggregate*
                # base spread, not one cell's — Hungarian minimises total cost.
                # Two perfect matchings can differ in all n assigned cells, so
                # one assignment's base cost exceeds another's by at most
                # n·(E_max + 1.0 + PLUGGED) = n·M. Using n·M + eps guarantees pass 2
                # maximises preferred-car count for all n and E_max, with margin
                # exactly eps = 1.0 Wh (the per-cell form n·E_max + 1.0 + eps left
                # preferred matches on the table at small E_max — QS-351
                # review-fix #05 SF-1, path A; #06 SF-1 corrected the derivation's
                # off-by-one "(n-1)"). len(p_s) is the right multiplier (one
                # decision per person; extra cars are unused columns), and
                # maxi_val (>= 1e12) still dwarfs any legitimate assignment.
                penalty = len(p_s) * (E_max + 1.0 + PLUGGED_COVERED_CAR_PENALTY_WH) + PASS2_PREFERRED_CAR_OFFSET_EPS_WH
                costs_preferred = self._finalize_cost_matrix(raw_energy, E_max, p_s, c_s, preferred_car_penalty=penalty)
                assignment_preferred = hungarian_algorithm(costs_preferred)
                total_energy_preferred = self._compute_assignment_energy(assignment_preferred, raw_energy)

                # Wh subtraction vs a Wh threshold; the `<=` side means an exact
                # boundary tie (or an FP-epsilon wobble around it) resolves to
                # the preferred-car assignment by design — the threshold is far
                # coarser than real-need granularity, so no rounding guard is
                # needed (QS-351 review-fix #01 finding 4).
                if total_energy_preferred - total_energy_optimal <= PREFERRED_CAR_ENERGY_THRESHOLD_WH:
                    assignment = assignment_preferred
                    _LOGGER.info(
                        "get_best_persons_cars_allocations: using preferred-car assignment "
                        "(energy diff %.2f Wh <= threshold %.2f Wh)",
                        total_energy_preferred - total_energy_optimal,
                        PREFERRED_CAR_ENERGY_THRESHOLD_WH,
                    )
                else:
                    assignment = assignment_energy
                    _LOGGER.info(
                        "get_best_persons_cars_allocations: using energy-optimal assignment "
                        "(energy diff %.2f Wh > threshold %.2f Wh)",
                        total_energy_preferred - total_energy_optimal,
                        PREFERRED_CAR_ENERGY_THRESHOLD_WH,
                    )

                result_energy = {}
                for person_index, car_index in assignment.items():
                    # raw_energy == 0.0 means unauthorized pair — skip it
                    if raw_energy[person_index, car_index] == 0.0:
                        _LOGGER.debug(
                            "get_best_persons_cars_allocations: REJECTING unauthorized assignment Car:%s -> Person:%s",
                            c_s[car_index].name,
                            p_s[person_index][0].name,
                        )
                        continue
                    car = c_s[car_index]
                    person, p_leave_time, p_mileage = p_s[person_index]
                    result_energy[car.name] = person

                self._last_persons_car_allocation.update(result_energy)

            for car_name, person in self._last_persons_car_allocation.items():
                car = self.get_car_by_name(car_name)
                if car is not None:
                    covered_cars.add(car_name)
                    covered_persons.add(person.name)
                    car.current_forecasted_person = person
                    _LOGGER.debug("get_best_persons_cars_allocations: Car:%s -> Person:%s", car_name, person.name)

            str_p_c = ""
            for car_name, person in self._last_persons_car_allocation.items():
                str_p_c += f"{car_name}->{person.name} "
            if len(str_p_c) == 0:
                str_p_c = "No allocations"

            _LOGGER.info("get_best_persons_cars_allocations: %s", str_p_c)

        else:
            # Cache hit: re-apply allocation to car objects in case something
            # (e.g. car.reset() from attach_car) overwrote current_forecasted_person
            for car_name, person in self._last_persons_car_allocation.items():
                car = self.get_car_by_name(car_name)
                if car is not None and car.current_forecasted_person != person:
                    _LOGGER.info(
                        "get_best_persons_cars_allocations: cache re-apply: Car:%s -> Person:%s (was %s)",
                        car_name,
                        person.name,
                        car.current_forecasted_person.name if car.current_forecasted_person else "None",
                    )
                    car.current_forecasted_person = person

        # Apply default charge target for plugged cars with no person assigned
        # (Issue #30 / Story 4.1). Only sets the target when no person is
        # forecasted and no charge target already exists (user-originated or
        # otherwise).  When a person IS assigned the system-set default is
        # cleared so the person's forecast drives charging.
        for car in self._cars:
            default_charge = getattr(car, "car_default_charge", None)
            if default_charge is None:
                continue
            if car.current_forecasted_person is not None:
                # Person assigned → clear any system-set default so forecast
                # constraints drive charging instead.
                if (
                    car._next_charge_target is not None
                    and car._next_charge_target == default_charge
                    and not car.has_user_originated("charge_target_percent")
                    and not car.has_user_originated("charge_target_energy")
                ):
                    car._next_charge_target = None
                continue
            # No person assigned — set default charge if plugged and no target
            if car._next_charge_target is not None:
                continue
            is_plugged = car.is_car_plugged(time)
            if is_plugged is not False:
                car._next_charge_target = default_charge
                _LOGGER.info(
                    "get_best_persons_cars_allocations: no person for Car:%s, setting default charge target %s%%",
                    car.name,
                    default_charge,
                )

        # now check stuff to do on changed person / chargers, etc

        changed_person_names: set[str] = set()
        persons_that_changed: list[QSPerson] = []
        cars_that_changed: list[QSCar] = []
        for car in self._cars:
            initial_person: QSPerson | None = initial_car_allocated_persons.get(car.name, None)

            if initial_person is not car.current_forecasted_person:
                cars_that_changed.append(car)

            if initial_person is not None and car.current_forecasted_person is None:
                if initial_person.name not in changed_person_names:
                    changed_person_names.add(initial_person.name)
                    persons_that_changed.append(initial_person)
            elif initial_person is None and car.current_forecasted_person is not None:
                if car.current_forecasted_person.name not in changed_person_names:
                    changed_person_names.add(car.current_forecasted_person.name)
                    persons_that_changed.append(car.current_forecasted_person)
            elif (
                initial_person is not None
                and car.current_forecasted_person is not None
                and initial_person.name != car.current_forecasted_person.name
            ):
                if initial_person.name not in changed_person_names:
                    changed_person_names.add(initial_person.name)
                    persons_that_changed.append(initial_person)
                if car.current_forecasted_person.name not in changed_person_names:
                    changed_person_names.add(car.current_forecasted_person.name)
                    persons_that_changed.append(car.current_forecasted_person)

        if do_notify:
            for person in persons_that_changed:
                await person.notify_of_forecast_if_needed(notify_reason=PERSON_NOTIFY_REASON_CHANGED_CAR)

        for car in cars_that_changed:
            time = datetime.now(tz=pytz.UTC)
            person_forecast_entity = car.ha_entities.get(SENSOR_CAR_PERSON_FORECAST, None)
            if person_forecast_entity is not None:
                person_forecast_entity.async_update_callback(time)

            # The origin context line derives from the same person-allocation
            # state — refresh it immediately too so it doesn't lag a tick.
            charge_origin_entity = car.ha_entities.get(SENSOR_CAR_CHARGE_ORIGIN, None)
            if charge_origin_entity is not None:
                charge_origin_entity.async_update_callback(time)

            if car.charger:
                await car.charger.update_charger_for_user_change()

        return self._last_persons_car_allocation

    async def update_all_states(self, time: datetime):

        if self.home_mode is None or self.home_mode in [
            QSHomeMode.HOME_MODE_OFF.value,
        ]:
            return

        if await self.finish_setup(time) is False:
            _LOGGER.info("update_all_states: Home not finished setup, skipping")
            return

        if self.solar_plant:
            try:
                await self.solar_plant.update_forecast(time)
            except Exception as err:
                _LOGGER.error("Error updating solar forecast %s", err, exc_info=True, stack_info=True)

        for device in self._all_devices:
            try:
                await device.update_states(time)
            except Exception as err:
                if isinstance(device, AbstractDevice):
                    _LOGGER.error(
                        f"Error updating states for device:{device.name} error: {err}", exc_info=True, stack_info=True
                    )
                else:
                    _LOGGER.error("Error updating states for unknown device: %s", err, exc_info=True, stack_info=True)

        await self.solar_and_consumption_forecast.update_consumption_and_forecast_history(time)

        # it has its own logic of tiing and caching
        await self.compute_and_set_best_persons_cars_allocations(time=time, force_update=False, do_notify=True)

    async def finish_off_grid_switch(self, time: datetime) -> tuple[bool, bool]:

        if self._switch_to_off_grid_launched is None:
            return True, False

        if (time - self._switch_to_off_grid_launched) > timedelta(minutes=3):
            self._switch_to_off_grid_launched = None
            return True, True

        all_load_ok = await self.check_loads_commands(time)

        if all_load_ok:
            self._switch_to_off_grid_launched = None
            return True, True

        return False, False

    async def check_loads_commands(self, time: datetime) -> bool:

        if self.home_mode is None or self.home_mode in [
            QSHomeMode.HOME_MODE_OFF.value,
            QSHomeMode.HOME_MODE_SENSORS_ONLY.value,
        ]:
            return True

        if await self.finish_setup(time) is False:
            _LOGGER.info("update_loads: Home not finished setup, skipping")
            return False

        if self.battery is not None:
            all_extended_loads: list[AbstractDevice] = [self.battery]
            all_extended_loads.extend(self._all_loads)
        else:
            all_extended_loads = self._all_loads

        if self.home_mode == QSHomeMode.HOME_MODE_CHARGER_ONLY.value:
            all_extended_loads = self._chargers

        all_ok = True
        for load in all_extended_loads:
            try:
                # QS-304: probing, the saturating relaunch ladder and the
                # lost-control escalation all live in the pure layer, keyed on
                # `command_relaunch_delay_s()`. This is a thin driver whose only
                # job is the `all_ok` aggregation and per-load fault isolation.
                if await load.check_and_relaunch_command(time) is False:
                    all_ok = False
            except Exception as err:
                # QS-304: a load whose command cycle raised is by definition NOT
                # confirmed-good, so it must falsify `all_ok`. Treating it as OK let
                # `finish_off_grid_switch` complete the transition while that load's
                # command had never landed, violating AC8 for precisely the device
                # whose probe raises.
                all_ok = False
                _LOGGER.error(
                    f"check_loads_commands: Error checking load commands {load.name} {err}",
                    exc_info=True,
                    stack_info=True,
                )

        return all_ok

    async def update_loads(self, time: datetime):

        if self.home_mode is None:
            return

        if self.home_mode in [
            QSHomeMode.HOME_MODE_OFF.value,
            QSHomeMode.HOME_MODE_SENSORS_ONLY.value,
        ]:
            # QS-491 D5: these modes do not drive the battery — undo what QS left running first.
            # No `_switch_to_off_grid_launched` gate: these modes never reach `finish_off_grid_switch`.
            await self._release_battery(time)
            return

        if await self.finish_setup(time) is False:
            _LOGGER.info("update_loads: Home not finished setup, skipping")
            return

        finished_grid_switch, just_switched = await self.finish_off_grid_switch(time)
        if finished_grid_switch is False:
            _LOGGER.info("update_loads: Off grid switch not finished, skipping")
            return

        if self.home_mode == QSHomeMode.HOME_MODE_CHARGER_ONLY.value:
            all_loads = self._chargers
        else:
            all_loads = self._all_loads

        if just_switched is True:
            do_force_solve = True
        else:
            try:
                await self.update_loads_constraints(time)
            except Exception as err:
                _LOGGER.error("Error updating loads constraints %s", err, exc_info=True, stack_info=True)

            await self.check_loads_commands(time)

            do_force_solve = False
            for load in all_loads:
                # check _switch_to_off_grid_launched for re_entrance
                if load.is_load_active(time) is False or self._switch_to_off_grid_launched is not None:
                    continue

                try:
                    # need to add this self._update_step_s to add a tolerancy for the mandatory not met constraint, to not
                    # send an unwanted command (see bellow while len(commands) > 0 and commands[0][0] < time + self._update_step_s:
                    # to not accidentaly send an idle command on an unfinished command
                    if await load.update_live_constraints(time, self._period, 4 * self._update_step_s):
                        do_force_solve = True
                except Exception as err:
                    _LOGGER.error(
                        f"Error updating live constraints for load {load.name} {err}", exc_info=True, stack_info=True
                    )

            if self._last_solve_done is None or (time - self._last_solve_done) > timedelta(seconds=5 * 60):
                do_force_solve = True

        active_loads = []
        for load in all_loads:
            if load.is_load_active(time):
                active_loads.append(load)

        # we may also want to force solve ... if we have less energy than what was expected too ....imply force every 5mn

        if (
            do_force_solve and (active_loads or self.battery is not None) and self._switch_to_off_grid_launched is None
        ):  # _switch_to_off_grid_launched for re-entrance
            _LOGGER.info("DO SOLVE")

            self._last_solve_done = time

            unavoidable_consumption_forecast = await self.compute_non_controlled_forecast(time)
            pv_forecast = self.get_solar_from_current_forecast(time, time + self._period)

            max_inverter_dc_to_ac_power = None
            if self.solar_plant is not None and self.solar_plant.solar_max_output_power_value < MAX_POWER_INFINITE:
                max_inverter_dc_to_ac_power = self.solar_plant.solar_max_output_power_value

            end_time = time + self._period
            solver = PeriodSolver(
                start_time=time,
                end_time=end_time,
                tariffs=self.get_tariffs(time, end_time),
                actionable_loads=active_loads,
                battery=self.battery,
                pv_forecast=pv_forecast,
                unavoidable_consumption_forecast=unavoidable_consumption_forecast,
                step_s=self._solver_step_s,
                max_inverter_dc_to_ac_power=max_inverter_dc_to_ac_power,
            )

            # need to tweak a bit if there is some available power now for ex (or not) vs what is forecasted here.
            # use the available power virtual sensor to modify the begining of the PeriodSolver available power
            # computation based on forecasts

            self._commands, self._battery_commands = solver.solve(is_off_grid=self.is_off_grid())

        # we should order commands by load that have key constraints ... and the launch command should forbid as a last ressort
        # any command that would go above amps budget (especially true in case of off grid mode)

        delta_amps: list[float | int] = [0, 0, 0]

        if self._switch_to_off_grid_launched is None:  # _switch_to_off_grid_launched for re-entrance
            if self.battery is not None and self._battery_commands is not None:
                # QS-457 D2c / QS-491 D4: a positive accepted battery delta is carried to the loads
                delta_amps = await self._launch_battery_command(time)
            elif self.battery is None:
                # QS-491 D5: charger only / no solar no battery do not drive the battery
                await self._release_battery(time)

        if self._switch_to_off_grid_launched is None:  # _switch_to_off_grid_launched for re-entrance
            for load, commands in self._commands:
                # QS-457 D13: a refused command is dropped and never becomes the reference
                prev_cmd = load.current_command
                if prev_cmd is None:
                    prev_cmd = CMD_IDLE

                while len(commands) > 0 and commands[0][0] < time + self._update_step_s:
                    cmd_time, command = commands.pop(0)

                    new_amps = load.get_phase_amps_from_power_for_budgeting(command.power_consign)
                    current_amps = load.get_phase_amps_from_power_for_budgeting(prev_cmd.power_consign)
                    delta_load_amps = diff_amps(new_amps, current_amps)

                    acceptable = True
                    if command.power_consign != 0 and any(d > 0 for d in delta_load_amps):
                        acceptable, _ = load.father_device.is_delta_current_acceptable(
                            delta_amps=add_amps(delta_amps, delta_load_amps), time=time
                        )

                    if acceptable:
                        await load.launch_command(time, command, ctxt=f"upload_time true launch at {cmd_time}")
                        # only launch one at a time for a given load
                        delta_amps = add_amps(delta_amps, delta_load_amps)
                        break

                    _LOGGER.warning(
                        "update_loads: ---> FORBID Set load command %s %s delta_amps %s delta_load_amps %s",
                        load.name,
                        command,
                        delta_amps,
                        delta_load_amps,
                    )

            for load in all_loads:
                if (
                    load.is_load_has_a_command_now_or_coming(time) is False
                    or load.get_current_active_constraint(time) is None
                    or load.is_load_active(time) is False
                ):
                    # set them back to a kind of "idle" state, many times will be "OFF" CMD
                    # _LOGGER.info(f"---> Set load idle {load.name} {load.is_load_has_a_command_now_or_coming(time)} {load.get_current_active_constraint(time)} {load.is_load_active(time)}")
                    await load.launch_command(
                        time=time,
                        command=CMD_IDLE,
                        ctxt="launch command idle for active, no command loads or not active",
                    )

                await load.do_probe_state_change(time)

    # ---- QS-457 / QS-491: battery launch gate (D2c), re-check (D4) and release (D5) ----

    def _battery_gate(
        self, battery: QSBattery, command: LoadCommand, time: datetime, warn: bool = True
    ) -> tuple[bool, list[float | int]]:
        """Amps gate of a battery command, like a load (D2c).

        Delta = amps(new power) - amps(reference), the new power being the grid
        power the command asserts (QS-491 F-001), the reference being the
        MEASURED grid-charge reading while the current command is a force
        charge (an ended device charge reads 0), else 0. A delta <= 0 on every
        phase skips the gate. Returns (accepted, positive delta to carry).
        `warn=False` (QS-491 D4, the per-cycle re-check) logs a refusal at debug.
        """
        reference = 0.0
        current = battery.current_command
        if current is not None and current.is_like(CMD_FORCE_CHARGE):
            reference = float(battery.get_grid_charge_power() or 0)
        delta = diff_amps(
            # QS-491 F-001: the power the command really asserts — a force charge that now asserts 0
            # (switch OFF, stop-only number) is a reduction, never refused, never a phantom delta
            battery.get_phase_amps_from_power_for_budgeting(battery.commanded_grid_charge_power(command)),
            battery.get_phase_amps_from_power_for_budgeting(reference),
        )
        if all(d <= 0 for d in delta):
            return True, [0, 0, 0]
        group = battery.father_device or self
        acceptable, _ = group.is_delta_current_acceptable(delta_amps=delta, time=time)
        if not acceptable:
            _LOGGER.log(
                logging.WARNING if warn else logging.DEBUG,
                "update_loads: ---> FORBID battery command %s %s delta_amps %s",
                battery.name,
                command,
                delta,
            )
            return False, [0, 0, 0]
        return True, delta

    async def _launch_battery_command(self, time: datetime) -> list[float | int]:
        """Launch the oldest due battery command through the amps gate, or re-check the confirmed one (D4)."""
        battery = self.battery
        # QS-491 D5: the plan owns the battery again
        self._battery_release_pending = False
        if len(self._battery_commands) > 0 and self._battery_commands[0][0] < time + self._update_step_s:
            # only launch one at a time; a refused command is dropped, the next solve re-emits slot 0
            cmd_time, command = self._battery_commands.pop(0)
            accepted, delta = self._battery_gate(battery, command, time)
            if accepted:
                await battery.launch_command(time, command, ctxt=f"launch command battery true launch at {cmd_time}")
            return delta

        # QS-491 D4: no command due — the confirmed command must still hold on the device
        if await battery.is_current_command_still_set(time):
            return [0, 0, 0]
        current = battery.current_command
        accepted, delta = self._battery_gate(battery, current, time, warn=False)
        if accepted:
            await battery.launch_command(time, current, ctxt="current command no longer set", recheck=True)
        return delta

    def _drives_battery(self) -> bool:
        """QS-491 D5 / D8: the home mode drives the battery (set, not off / sensors only, battery in use)."""
        if self.home_mode is None or self.home_mode in [
            QSHomeMode.HOME_MODE_OFF.value,
            QSHomeMode.HOME_MODE_SENSORS_ONLY.value,
        ]:
            return False
        return self.battery is not None

    async def _release_battery(self, time: datetime) -> None:
        """QS-491 D5: in a home mode that does not drive the battery, undo once what QS left running.

        Only when QS has something to undo: a non-idle in-flight, stacked or
        confirmed command — or, after an invalid-probe give-up left no confirmed
        command, the last confirmed one. The in-flight command is dropped (its rung
        and lost-control clock with it), `CMD_IDLE` is launched and checked until
        confirmed; then QS touches nothing more. A battery QS never commanded is
        never touched.
        """
        battery = self.physical_battery
        if battery is None or battery.qs_enable_device is False:
            return
        try:
            held = [battery.running_command, battery._stacked_command, battery.current_command]
            if battery.current_command is None:
                # after an invalid-probe give-up
                held.append(battery.prev_command)
            if any(c is not None and c != CMD_IDLE for c in held):
                self._battery_release_pending = True
            if not self._battery_release_pending:
                return
            if (
                battery.running_command is None
                and battery._stacked_command is None
                and battery.current_command == CMD_IDLE
            ):
                self._battery_release_pending = False
                return
            if battery.running_command is not None and battery.running_command != CMD_IDLE:
                battery.drop_running_command(reason="home mode does not drive the battery")
            await battery.launch_command(
                time, CMD_IDLE, ctxt="home mode does not drive the battery: release", recheck=True
            )
            await battery.check_and_relaunch_command(time)
        except Exception as err:  # noqa: BLE001 - background cycle boundary
            _LOGGER.error("Error releasing the battery %s: %s", battery.name, err, exc_info=True, stack_info=True)

    async def force_update_all(self, time: datetime = None):
        if time is None:
            time = datetime.now(pytz.UTC)
        await self.update_all_states(time)
        await self.update_loads(time)

    async def reset_forecasts(self, time: datetime = None):
        if time is None:
            time = datetime.now(pytz.UTC)
        if self.solar_and_consumption_forecast:
            await self.solar_and_consumption_forecast.reset_forecasts(time)
        if self.solar_plant:
            self.solar_plant.reset_scoring(time)

    async def light_reset_forecasts(self, time: datetime = None):
        if time is None:
            time = datetime.now(pytz.UTC)
        if self.solar_and_consumption_forecast:
            await self.solar_and_consumption_forecast.reset_forecasts(time, light_reset=True)

    async def dump_for_debug(self):
        storage_path: str = join(self.hass.config.path(), DOMAIN, "debug")
        await aiofiles.os.makedirs(storage_path, exist_ok=True)

        if self.solar_plant:
            await self.solar_plant.dump_for_debug(storage_path)

        time = datetime.now(pytz.UTC)

        if self.solar_and_consumption_forecast:
            await self.solar_and_consumption_forecast.dump_for_debug(storage_path)

        debugs = {"now": time}

        await self.dump_person_car_data_for_debug(time, storage_path)

        file_path = join(storage_path, "debug_conf.pickle")

        def _pickle_save(file_path, obj):
            with open(file_path, "wb") as file:
                pickle.dump(obj, file)

        await self.hass.async_add_executor_job(_pickle_save, file_path, debugs)

    async def generate_yaml_for_dashboard(self):
        await generate_dashboard_yaml(self)

    def prepare_slots_for_piloted_device_budget(self, num_slots: int):

        for piloted_device in self._all_piloted_devices:
            piloted_device.prepare_slots_for_piloted_device_budget(num_slots)


# to be able to easily fell on the same week boundaries, it has to be a multiple of 7, take 80 to go more than 1.5 year
BUFFER_SIZE_DAYS = 80 * 7
BEGINING_OF_TIME = datetime(2022, 1, 1, 0, 0, 0, tzinfo=pytz.UTC)
BUFFER_SIZE_IN_INTERVALS = BUFFER_SIZE_DAYS * NUM_INTERVALS_PER_DAY


def _sanitize_idx(idx):
    # it works for negative values too -2 * 10 => 8
    return idx % BUFFER_SIZE_IN_INTERVALS


class QSHomeSolarAndConsumptionHistoryAndForecast:
    def __init__(self, home: QSHome | None, storage_path: str = None) -> None:
        self.home = home
        if home is None:
            self.hass = None
        else:
            self.hass = home.hass

        self.home_non_controlled_consumption: QSSolarHistoryVals | None = None

        self.solar_production_history: QSSolarHistoryVals | None = None

        self.solar_forecast_history: dict[str, QSSolarHistoryVals] | None = None

        self.solar_forecast_history_per_provider: dict[str, dict[str, QSSolarHistoryVals] | None] | None = None

        self._in_reset = False
        if storage_path is None:
            if self.hass is None:
                self.storage_path = None
            else:
                self.storage_path = join(self.hass.config.path(), DOMAIN)
        else:
            self.storage_path = storage_path

        # ok now go through the various spots

    def get_forecast_histories_for_provider(self, provider_name: str) -> dict[str, QSSolarHistoryVals]:
        if self.solar_forecast_history_per_provider is None:
            return {}
        return self.solar_forecast_history_per_provider.get(provider_name, {})

    async def dump_for_debug(self, path: str):
        if self.home_non_controlled_consumption is not None:
            file_path = join(path, self.home_non_controlled_consumption.file_name)
            await self.home_non_controlled_consumption.save_values(file_path)

        if self.solar_production_history is not None:
            file_path = join(path, self.solar_production_history.file_name)
            await self.solar_production_history.save_values(file_path)

        if self.solar_forecast_history is not None:
            for name, history in self.solar_forecast_history.items():
                file_path = join(path, history.file_name)
                await history.save_values(file_path)

        if self.solar_forecast_history_per_provider is not None:
            for provider_name, providers_histories in self.solar_forecast_history_per_provider.items():
                for name, history in providers_histories.items():
                    file_path = join(path, history.file_name)
                    await history.save_values(file_path)

    async def init_forecasts(self, time: datetime):

        if self._in_reset is False and self.home_non_controlled_consumption is None and self.home is not None:
            self.home_non_controlled_consumption = QSSolarHistoryVals(
                entity_id=FULL_HA_SENSOR_HOME_NON_CONTROLLED_CONSUMPTION_POWER, forecast=self
            )
            await self.home_non_controlled_consumption.init(time)

        await self.solar_forecast_set_and_reset(time)

        return not self._in_reset

    def compute_non_controlled_forecast_intl(self, time: datetime) -> list[tuple[datetime | None, float | None]]:

        forecast = self.home_non_controlled_consumption.compute_now_forecast(
            time_now=time,
            history_in_hours=24,
            future_needed_in_hours=int(self.home._period.total_seconds() // 3600) + 1,
            set_as_current=True,
        )

        return forecast

    async def update_consumption_and_forecast_history(self, time: datetime):

        if await self.init_forecasts(time):
            if self.home_non_controlled_consumption is not None:
                if self.home_non_controlled_consumption.add_value(time, self.home.home_non_controlled_consumption):
                    await self.home_non_controlled_consumption.save_values()

            if self.home_non_controlled_consumption.update_current_forecast_if_needed(time):
                self.compute_non_controlled_forecast_intl(time)

            if self.home.solar_plant:
                if self.solar_production_history is not None and self.home.solar_plant.solar_production is not None:
                    if self.solar_production_history.add_value(time, self.home.solar_plant.solar_production):
                        await self.solar_production_history.save_values()

                if self.solar_forecast_history is not None:
                    for name, history in self.solar_forecast_history.items():
                        value = self.home.solar_plant.solar_forecast_sensor_values.get(name, None)
                        if value is not None:
                            if history.add_value(time, value):
                                await history.save_values()

                if self.solar_forecast_history_per_provider is not None:
                    for provider_name, provider_histories in self.solar_forecast_history_per_provider.items():
                        for name, history in provider_histories.items():
                            full_name = f"{provider_name}_{name}"
                            value = self.home.solar_plant.solar_forecast_sensor_values_per_provider.get(full_name, None)
                            if value is not None:
                                if history.add_value(time, value):
                                    await history.save_values()

    async def solar_forecast_set_and_reset(self, time: datetime, for_reset: bool = False):

        do_solar_production = False
        do_solar_forecast = False
        do_solar_forecast_per_provider = False

        if for_reset is False:
            if self._in_reset is False and self.home is not None and self.home.solar_plant is not None:
                if (
                    self.solar_production_history is None
                    and self.home.solar_plant.solar_inverter_input_active_power is not None
                ):
                    do_solar_production = True

                if self.solar_forecast_history is None:
                    do_solar_forecast = True

                if self.solar_forecast_history_per_provider is None:
                    do_solar_forecast_per_provider = True
        else:
            if self.home is not None and self.home.solar_plant is not None:
                if self.home.solar_plant.solar_inverter_input_active_power is not None:
                    do_solar_production = True
                do_solar_forecast = True
                do_solar_forecast_per_provider = True

        if do_solar_production:
            solar_production_history = QSSolarHistoryVals(
                entity_id=self.home.solar_plant.solar_inverter_input_active_power, forecast=self
            )
            await solar_production_history.init(time, for_reset=for_reset)
            if for_reset:
                await solar_production_history.save_values(for_reset=True)
                self.solar_production_history = None
            else:
                self.solar_production_history = solar_production_history

        if do_solar_forecast:
            ret = {}
            solar = self.home.solar_plant
            for forecast_entity_name in QSForecastSolarSensors:
                ha_entity = solar.ha_entities.get(forecast_entity_name, None)
                if ha_entity is not None:
                    forecast_history = QSSolarHistoryVals(entity_id=ha_entity.entity_id, forecast=self)
                    await forecast_history.init(time, for_reset=for_reset)
                    if for_reset:
                        await forecast_history.save_values(for_reset=True)
                    ret[forecast_entity_name] = forecast_history

            if for_reset:
                self.solar_forecast_history = None
            elif len(ret) > 0:
                self.solar_forecast_history = ret

        if do_solar_forecast_per_provider:
            ret = {}
            solar = self.home.solar_plant

            for provider_name in solar.solar_forecast_providers:
                ret_provider = {}

                for forecast_entity_name_base in QSForecastSolarSensors:
                    forecast_entity_name = f"{provider_name}_{forecast_entity_name_base}"
                    ha_entity = solar.ha_entities.get(forecast_entity_name, None)
                    if ha_entity is not None:
                        forecast_history = QSSolarHistoryVals(entity_id=ha_entity.entity_id, forecast=self)
                        await forecast_history.init(time, for_reset=for_reset)
                        if for_reset:
                            await forecast_history.save_values(for_reset=True)
                        ret_provider[forecast_entity_name_base] = forecast_history

                if len(ret_provider) > 0:
                    ret[provider_name] = ret_provider

            if for_reset:
                self.solar_forecast_history_per_provider = None
            elif len(ret) > 0:
                self.solar_forecast_history_per_provider = ret

    def _combine_stored_forecast_values(self, val1, val2, do_add=True):

        val1_ok_values = np.asarray(val1[1] != 0, dtype=np.int32)
        val2_ok_values = np.asarray(val2[1] != 0, dtype=np.int32)

        diff_day = val1[1] - val2[1]
        val_common = np.asarray(diff_day == 0, dtype=np.int32)

        check_vals = val1_ok_values * val2_ok_values * val_common

        ret = np.zeros_like(val1)
        if do_add:
            ret[0] = (val1[0] + val2[0]) * check_vals
        else:
            ret[0] = (val1[0] - val2[0]) * check_vals

        ret[1] = (val1[1]) * check_vals  # take days from val1 only, it will be only the common days anyway ...

        return ret

    @staticmethod
    def _apply_override_mask(load_sensor: QSSolarHistoryVals, override_states: list, current_time: datetime) -> None:
        """Zero out power values in load_sensor for intervals where override was active.

        Walks override_states chronologically. For each state change:
        - State starting with "Override:" → overridden (power excluded from controlled)
        - Otherwise → not overridden

        Overrides shorter than SOLVER_STEP_S (900s) may be invisible because
        start_idx == end_idx produces an empty slice. This is expected at
        solver-step resolution.
        """
        if load_sensor.values is None:
            return

        # Ensure chronological order for correct interval masking
        override_states.sort(key=lambda s: s.last_changed)

        is_overridden = False
        prev_time = None

        for state in override_states:
            if state.state is None or state.state in [STATE_UNKNOWN, STATE_UNAVAILABLE]:
                continue

            state_time = state.last_changed
            new_is_overridden = state.state != OVERRIDE_STATE_NO_OVERRIDE

            if is_overridden and prev_time is not None:
                start_idx = load_sensor.get_index_from_time(prev_time)[0]
                end_idx = load_sensor.get_index_from_time(state_time)[0]
                if start_idx <= end_idx:
                    load_sensor.values[0][start_idx:end_idx] = 0
                else:
                    load_sensor.values[0][start_idx:] = 0
                    load_sensor.values[0][:end_idx] = 0

            is_overridden = new_is_overridden
            prev_time = state_time

        # Handle trailing override (overridden until current_time)
        if is_overridden and prev_time is not None:
            start_idx = load_sensor.get_index_from_time(prev_time)[0]
            end_idx = load_sensor.get_index_from_time(current_time)[0]
            if start_idx <= end_idx:
                load_sensor.values[0][start_idx:end_idx] = 0
            else:
                load_sensor.values[0][start_idx:] = 0
                load_sensor.values[0][:end_idx] = 0

    async def reset_forecasts(self, time: datetime, light_reset=False):

        self._in_reset = True

        if light_reset is False:
            # compute from history all the values that are not yet computed ... from "true HA" sensors, not QS computed ones

            # start with home consumption
            strt = BEGINING_OF_TIME
            end = time + timedelta(days=1)

            is_one_bad = False

            battery_charge = None
            if self.home.battery is not None:
                if self.home.battery.charge_discharge_sensor:
                    battery_charge = QSSolarHistoryVals(
                        entity_id=self.home.battery.charge_discharge_sensor, forecast=self
                    )
                    s, e = await battery_charge.init(time, for_reset=True)
                    if s is None or e is None:
                        is_one_bad = True
                    else:
                        if s > strt:
                            strt = s
                        if e < end:
                            end = e

            values_for_debug = {}

            inverter_output_power = None
            _LOGGER.info("Resetting home consumption 1: is_one_bad %s", is_one_bad)
            if is_one_bad is False:
                if self.home.solar_plant is not None:
                    if self.home.solar_plant.solar_inverter_active_power:
                        # this one has the battery inside!
                        inverter_output_power = QSSolarHistoryVals(
                            entity_id=self.home.solar_plant.solar_inverter_active_power, forecast=self
                        )
                        s, e = await inverter_output_power.init(time, for_reset=True)
                        if s is None or e is None:
                            is_one_bad = True
                        else:
                            if s > strt:
                                strt = s
                            if e < end:
                                end = e
                    elif self.home.solar_plant.solar_inverter_input_active_power:
                        # in fact it is input power ... but will reuse it in place
                        inverter_output_power = QSSolarHistoryVals(
                            entity_id=self.home.solar_plant.solar_inverter_input_active_power, forecast=self
                        )
                        s, e = await inverter_output_power.init(time, for_reset=True)
                        if s is None or e is None:
                            is_one_bad = True
                        else:
                            if s > strt:
                                strt = s
                            if e < end:
                                end = e

                        if is_one_bad is False and battery_charge is not None and self.home.battery.is_dc_coupled:
                            inverter_output_power.values = self._combine_stored_forecast_values(
                                inverter_output_power.values, battery_charge.values, do_add=False
                            )
                        if self.home.solar_plant.solar_max_output_power_value < 2000000000:  # int 32 limit
                            inverter_output_power.values[0] = np.minimum(
                                inverter_output_power.values[0], int(self.home.solar_plant.solar_max_output_power_value)
                            )

            if inverter_output_power is not None:
                values_for_debug["inverter_output_power"] = np.copy(inverter_output_power.values)

            home_consumption = None
            _LOGGER.info("Resetting home consumption 2: is_one_bad %s", is_one_bad)
            if is_one_bad is False:
                if self.home.grid_active_power_sensor:
                    home_consumption = QSSolarHistoryVals(entity_id=self.home.grid_active_power_sensor, forecast=self)
                    s, e = await home_consumption.init(time, for_reset=True)
                    if s is None or e is None:
                        is_one_bad = True
                    else:
                        if s > strt:
                            strt = s
                        if e < end:
                            end = e
                        if inverter_output_power is None:
                            if self.home.grid_active_power_sensor_inverted is False:
                                home_consumption.values[0] = (-1) * home_consumption.values[0]
                            # else do nothing, it is already in the right format
                        else:
                            # if self.home.grid_active_power_sensor_inverted is False:
                            #    home_consumption.values[0] = inverter_output_power.values[0] - home_consumption.values[0]
                            # else:
                            #    home_consumption.values[0] = inverter_output_power.values[0] + home_consumption.values[0]

                            # when not inverted it means grid consumption is negative : when the house consume from teh grid is it negative : so we need to remove it from solar production
                            # if "inverted, simply add it to solar production
                            values_for_debug["grid"] = np.copy(home_consumption.values)
                            home_consumption.values = self._combine_stored_forecast_values(
                                inverter_output_power.values,
                                home_consumption.values,
                                do_add=self.home.grid_active_power_sensor_inverted,
                            )

            _LOGGER.info("Resetting home consumption 3: is_one_bad %s", is_one_bad)
            if is_one_bad is False and home_consumption is not None:
                # ok we do have the computed home consumption ... now time for the controlled loads

                controlled_power_values = None
                added_controlled = False

                bfs_queue = []
                bfs_queue.extend(self.home._childrens)

                piloted_sets = set()
                ha_entity_to_read = {}
                override_sensor_for_entity: dict[str, str] = {}  # power_entity_id → override_sensor_entity_id

                piloted_to_owner: dict[AbstractDevice, AbstractLoad] = {}
                for load in self.home._all_loads:
                    if load.qs_enable_device is False:
                        continue
                    for pd in load.devices_to_pilot:
                        existing = piloted_to_owner.setdefault(pd, load)
                        if existing is not load:
                            _LOGGER.debug(
                                "Piloted device %s shared by %s and %s, using first owner",
                                pd.name if hasattr(pd, "name") else pd,
                                existing.name,
                                load.name,
                            )
                    if len(load.devices_to_pilot) != 0:
                        piloted_sets.update(load.devices_to_pilot)

                for piloted_device in piloted_sets:
                    ha_best_entity_id = piloted_device.get_best_power_HA_entity()
                    ha_entity_to_read[ha_best_entity_id] = None
                    # Check owning load for override sensor
                    owner = piloted_to_owner.get(piloted_device)
                    if ha_best_entity_id is not None and owner is not None and owner.support_user_override():
                        override_ha = owner.ha_entities.get("load_override_state")
                        if override_ha is not None:
                            override_sensor_for_entity[ha_best_entity_id] = override_ha.entity_id

                while len(bfs_queue) > 0:
                    device = bfs_queue.pop(0)

                    if device.qs_enable_device is False:
                        continue

                    ha_best_entity_id = None
                    if isinstance(device, QSDynamicGroup):
                        if device.accurate_power_sensor is None:
                            # use the children power consumption if there is no group good power sensor
                            bfs_queue.extend(device._childrens)
                            continue
                        else:
                            ha_best_entity_id = device.accurate_power_sensor
                    else:
                        if isinstance(device, AbstractLoad) and device.load_is_auto_to_be_boosted:
                            continue

                        if not isinstance(device, HADeviceMixin):
                            continue

                        ha_best_entity_id = device.get_best_power_HA_entity()

                    switch_device = None
                    if ha_best_entity_id is None:
                        if isinstance(device, AbstractLoad) and device.switch_entity:
                            ha_best_entity_id = device.switch_entity
                            switch_device = device

                    if ha_best_entity_id is None:
                        ha_entity_to_read[ha_best_entity_id] = switch_device

                    # Track override sensor for devices that support it
                    if (
                        ha_best_entity_id is not None
                        and isinstance(device, AbstractLoad)
                        and device.support_user_override()
                    ):
                        override_ha = device.ha_entities.get("load_override_state")
                        if override_ha is not None:
                            override_sensor_for_entity[ha_best_entity_id] = override_ha.entity_id

                for ha_best_entity_id, switch_device in ha_entity_to_read.items():
                    if ha_best_entity_id is not None:
                        load_sensor = QSSolarHistoryVals(entity_id=ha_best_entity_id, forecast=self)
                        s, e = await load_sensor.init(time, for_reset=True, reset_for_switch_device=switch_device)
                        if s is None or e is None:
                            is_one_bad = True
                            break
                        else:
                            if s > strt:
                                strt = s
                            if e < end:
                                end = e

                            # Apply override mask: zero out intervals where load was user-overridden
                            # Known limitation: if the override sensor was created after the
                            # power sensor's history start, intervals before the sensor existed
                            # are treated as non-overridden (cold-start default).
                            override_entity_id = override_sensor_for_entity.get(ha_best_entity_id)
                            if override_entity_id is not None and load_sensor.values is not None:
                                override_states = await load_from_history(self.hass, override_entity_id, s, e)
                                if override_states:
                                    self._apply_override_mask(load_sensor, override_states, min(time, e))
                                else:
                                    _LOGGER.debug(
                                        "No override history for %s, assuming not overridden",
                                        override_entity_id,
                                    )

                        values_for_debug[ha_best_entity_id] = np.copy(load_sensor.values)

                        if controlled_power_values is None:
                            controlled_power_values = load_sensor.values
                        else:
                            controlled_power_values = self._combine_stored_forecast_values(
                                controlled_power_values, load_sensor.values, do_add=True
                            )

                        added_controlled = True
                        _LOGGER.info(
                            f"Resetting home consumption 4: is_one_bad {is_one_bad} load {device.name} {ha_best_entity_id}"
                        )

                _LOGGER.info(
                    f"Resetting home consumption 6: is_one_bad {is_one_bad} added_controlled {added_controlled}"
                )
                if is_one_bad is False and added_controlled:
                    values_for_debug["controlled_sum"] = np.copy(controlled_power_values)
                    home_consumption.values = self._combine_stored_forecast_values(
                        home_consumption.values, controlled_power_values, do_add=False
                    )

            if is_one_bad is False and home_consumption is not None:
                _LOGGER.info("Resetting home consumption 7: is_one_bad %s", is_one_bad)
                # ok we do have now a pretty good idea of the non-controllable house consumption:
                # let's first clean it with the proper start and end
                strt_idx, strt_days = home_consumption.get_index_from_time(strt)
                end_idx, end_days = home_consumption.get_index_from_time(end)
                # rolling buffer cleaning
                if strt_idx == end_idx:
                    # equal
                    is_one_bad = True
                else:
                    last_good_reset = end_idx
                    delta_reset = None
                    for i in range(BUFFER_SIZE_IN_INTERVALS):
                        last_good_common = _sanitize_idx(end_idx - i)
                        if home_consumption.values[1][last_good_common] != 0 and delta_reset is None:
                            last_good_reset = last_good_common
                            delta_reset = i
                            break

                    if delta_reset is not None:
                        _LOGGER.info(
                            "Resetting home consumption 7: start %s end %s", strt.astimezone(), end.astimezone()
                        )
                        _LOGGER.info(
                            f"Resetting home consumption 7: RESET: found last good idx {last_good_reset} ({delta_reset} from {end_idx}) for time {home_consumption.get_utc_time_from_index(last_good_reset, home_consumption.values[1][last_good_reset]).astimezone()} "
                        )

                        home_non_controlled_consumption = QSSolarHistoryVals(
                            entity_id=FULL_HA_SENSOR_HOME_NON_CONTROLLED_CONSUMPTION_POWER, forecast=self
                        )
                        await home_non_controlled_consumption.init(time, for_reset=True)

                        for i in range(30 * NUM_INTERVAL_PER_HOUR):
                            idx = _sanitize_idx(last_good_reset - i)

                            if home_consumption.values[1][idx] == 0:
                                continue

                            utc_time = home_consumption.get_utc_time_from_index(idx, home_consumption.values[1][idx])
                            days = home_consumption.values[1][idx]
                            # convert utc time to local time
                            loc_time = utc_time.astimezone()
                            val_reset = home_consumption.values[0][idx]
                            val_real = home_non_controlled_consumption.values[0][idx]
                            _LOGGER.info(
                                f"Resetting home consumption 7: {loc_time} ({idx}/{days}): reset {val_reset} real {val_real}"
                            )
                            debug_values = "Resetting home consumption 7:"
                            for k, v in values_for_debug.items():
                                debug_values += f" {k}={v[0][idx]} "
                            _LOGGER.debug(debug_values)

            _LOGGER.info("Resetting home consumption 8: is_one_bad %s", is_one_bad)
            if is_one_bad is False:
                # now we do have something to save!
                home_non_controlled_consumption = QSSolarHistoryVals(
                    entity_id=FULL_HA_SENSOR_HOME_NON_CONTROLLED_CONSUMPTION_POWER, forecast=self
                )
                home_non_controlled_consumption.values = home_consumption.values
                await home_non_controlled_consumption.save_values(for_reset=True)
                _LOGGER.info("Resetting home consumption 9: is_one_bad %s", is_one_bad)
                self.home_non_controlled_consumption = None

        else:
            home_non_controlled_consumption = QSSolarHistoryVals(
                entity_id=FULL_HA_SENSOR_HOME_NON_CONTROLLED_CONSUMPTION_POWER, forecast=self
            )
            await home_non_controlled_consumption.init(time, for_reset=True)
            await home_non_controlled_consumption.save_values(for_reset=True)
            _LOGGER.info("Resetting home consumption LIGHT")
            self.home_non_controlled_consumption = None

        await self.solar_forecast_set_and_reset(time, for_reset=True)

        self._in_reset = False
        await self.init_forecasts(time)
        return True


class QSSolarHistoryVals:
    def __init__(self, forecast: QSHomeSolarAndConsumptionHistoryAndForecast, entity_id: str) -> None:

        self.forecast = forecast
        if forecast is None:
            self.hass = None
            self.home = None
        else:
            self.home = forecast.home
            if self.home is None:
                self.hass = None
            else:
                self.hass = self.home.hass

        self.entity_id: str = entity_id
        self.values: npt.NDArray | None = None
        self.storage_path: str = forecast.storage_path
        self.file_name = f"{self.entity_id}.npy"
        self.file_path = join(self.storage_path, self.file_name)

        self._current_values: list[tuple[datetime, float | None]] = []
        self._current_idx = None
        self._current_days = None
        self._init_done = False
        self._current_forecast = None
        self._last_forecast_update_time = None

    def get_historical_solar_pattern(self, time: datetime, future_hours: int = 24) -> list[tuple[datetime, float]]:
        """Return historical solar production as a fallback forecast.

        Searches 1 to 7 days prior for a day with valid data and returns
        that day's power values shifted to start at ``time``.
        """
        if self.values is None:
            return []

        now_idx, _now_days = self.get_index_from_time(time)
        num_intervals = future_hours * NUM_INTERVAL_PER_HOUR

        for probe_days in range(1, 8):
            past_start_idx = _sanitize_idx(now_idx - probe_days * NUM_INTERVALS_PER_DAY)
            past_end_idx = _sanitize_idx(past_start_idx + num_intervals - 1)

            power_vals, day_vals = self._get_values(past_start_idx, past_end_idx)

            if power_vals is None or day_vals is None:
                continue

            # Need at least 60% valid entries
            valid_count = int(np.sum(day_vals != 0))
            if valid_count < 0.6 * num_intervals:
                continue

            # Build time series shifted to current time
            result: list[tuple[datetime, float]] = []
            for i in range(len(power_vals)):
                ts = time + timedelta(minutes=i * INTERVALS_MN)
                val = float(power_vals[i]) if day_vals[i] != 0 else 0.0
                result.append((ts, val))
            return result

        return []

    def get_historical_data(self, time: datetime, past_hours: int = 24) -> list[tuple[datetime, float]]:
        """Return historical values as a time series"""
        if self.values is None:
            return []

        now_idx, now_days = self.get_index_from_time(time)
        time_now_idx = self.get_utc_time_from_index(now_idx, now_days)

        num_intervals = past_hours * NUM_INTERVAL_PER_HOUR

        past_start_idx = _sanitize_idx(now_idx - num_intervals)

        power_vals, day_vals = self._get_values(past_start_idx, now_idx)

        if power_vals is None or day_vals is None:
            return []

        # Need at least 60% valid entries
        valid_count = int(np.sum(day_vals != 0))
        if valid_count < 0.6 * num_intervals:
            return []

        # Build time series shifted to current time
        result: list[tuple[datetime, float]] = []

        for i in range(len(power_vals)):
            ts = time_now_idx - timedelta(minutes=(len(power_vals) - 1 - i) * INTERVALS_MN)
            if day_vals[i] != 0:
                result.append((ts, power_vals[i]))
            else:
                result.append((ts, 0.0))

        return result

    def update_current_forecast_if_needed(self, time: datetime) -> bool:
        if self._last_forecast_update_time is None or (time - self._last_forecast_update_time) >= timedelta(
            minutes=INTERVALS_MN
        ):
            return True
        return False

    def get_value_from_current_forecast(self, time: datetime) -> tuple[datetime | None, str | float | None]:
        res = get_value_from_time_series(self._current_forecast, time)
        return res[0], res[1]

    def _get_possible_past_consumption_for_forecast(
        self, now_idx, now_days, history_in_hours: int, use_val_as_current: float = None
    ):

        end_idx = now_idx
        if use_val_as_current is None:
            end_idx -= 1  # step back one INTERVALS_MN as we want to have a full INTERVALS_MN of history for the current values to select
        end_idx = _sanitize_idx(end_idx)

        start_idx = _sanitize_idx(end_idx - (history_in_hours * NUM_INTERVAL_PER_HOUR))

        current_values, current_days = self._get_values(start_idx, end_idx)

        if current_values is None or current_days is None:
            _LOGGER.debug("_get_possible_past_consumption_for_forecast no current_values !!!")
            return []

        if use_val_as_current is not None:
            # override the last one with the current value
            current_values = np.copy(current_values)
            current_values[-1] = use_val_as_current
            current_days = np.copy(current_days)
            current_days[-1] = now_days

        current_ok_vales = np.asarray(current_days != 0, dtype=np.int32)

        # best_past_probes_in_days = [
        #     1,
        #     3,
        #     6,
        #     7,
        #     7*4,
        #     7*8,
        #     7*12,
        #     7*51,
        #     7*52,
        #     7*53,
        # ]
        # after a lot for trials with the compute_prediction_score : RMS is best .. and only 7 days is enough
        best_past_probes_in_days = range(1, 7 + 1)

        scores = []

        for probe_days in best_past_probes_in_days:
            for i in range(-2, 3):
                past_delta = probe_days * NUM_INTERVALS_PER_DAY + i

                if past_delta < history_in_hours * NUM_INTERVAL_PER_HOUR:
                    # not enough history for this probe
                    _LOGGER.debug(
                        f"_get_possible_past_consumption_for_forecast (hist: {history_in_hours}) trash a past match {probe_days} days ago + {i} for bad too small history"
                    )
                    continue

                score = self._get_range_score(current_values, current_ok_vales, start_idx, past_delta=past_delta)

                if score:
                    scores.append(score)

        if not scores:
            _LOGGER.info("_get_possible_past_consumption_for_forecast (hist: %s) no scores !!!", history_in_hours)
            return []

        scores = sorted(scores, key=itemgetter(1))

        return scores

    def _get_range_score(self, current_values, current_ok_vales, start_idx, past_delta, num_score=1):
        past_start_idx = _sanitize_idx(start_idx - past_delta)
        past_start_idx = _sanitize_idx(past_start_idx)
        past_end_idx = _sanitize_idx(past_start_idx + current_values.shape[0] - 1)

        past_values, past_days = self._get_values(past_start_idx, past_end_idx)

        if past_values is None or past_days is None:
            # bad history
            _LOGGER.debug("_get_range_score trash a past match for None past values")
            return []

        past_ok_values = np.asarray(past_days != 0, dtype=np.int32)

        check_vals = past_ok_values * current_ok_vales
        num_ok_vals = np.sum(check_vals)

        if num_ok_vals < 0.6 * current_values.shape[0]:
            # bad history
            # _LOGGER.debug(
            #    f"_get_range_score trash a past match for bad values {num_ok_vals} - {current_values.shape[0]}")
            return []

        # compute various scores
        res = [past_delta]

        for score_idx in range(num_score):
            if score_idx == 0:
                # rmse
                score = float(
                    np.sqrt(np.sum(np.square(current_values - past_values) * check_vals) / float(num_ok_vals))
                )
            elif score_idx == 1:
                # mean ratio
                score = (
                    float(np.abs(np.sum(past_values * check_vals) / np.sum(current_values * check_vals) - 1.0)) * 100.0
                )
            elif score_idx == 2:
                # pearson correlation no lag
                c_vals = [current_values[i] for i in range(current_values.shape[0]) if check_vals[i] > 0]
                p_vals = [past_values[i] for i in range(past_values.shape[0]) if check_vals[i] > 0]

                if len(c_vals) != num_ok_vals or len(p_vals) != num_ok_vals:
                    _LOGGER.debug(
                        f"_get_range_score trash a past match for bad values after check {len(c_vals)} - {num_ok_vals}"
                    )
                    return []

                # score = self.xcorr_max_pearson(c_vals, p_vals, Lmax=4)[2]
                score = self.xcorr_max_pearson(c_vals, p_vals, Lmax=0)[2]
            elif score_idx == 3:
                # mean bias error
                score = float(np.abs(np.sum((current_values - past_values) * check_vals))) / float(num_ok_vals)
            elif score_idx == 4:
                # mean abs error
                score = float(np.sum(np.abs(current_values - past_values) * check_vals)) / float(num_ok_vals)
            else:
                score = 0.0

            res.append(score)

        return res

    def _get_possible_now_val_for_forcast(self, time_now: datetime):

        now_val, now_duration = self.get_current_non_stored_val_at_time(time_now)
        # try to see if the current INTERVALS_MN, still not stored, can be used to improve the forecast
        if now_duration is not None and now_duration > (INTERVALS_MN * 60) // 2:
            # take it into account, enough data, even if unstored
            pass
        else:
            now_val = None

        return now_val

    def xcorr_max_pearson(self, x, y, Lmax):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        n = len(x)
        # z-score
        sx = x.std(ddof=0)
        sy = y.std(ddof=0)
        if sx == 0 or sy == 0:
            return -1, 0, 1
            # no correlation, worst score
        zx = (x - x.mean()) / sx
        zy = (y - y.mean()) / sy

        best_r = -np.inf
        best_lag = 0

        for lag in range(-Lmax, Lmax + 1):
            if lag >= 0:
                a = zx[: n - lag]
                b = zy[lag:]
            else:
                a = zx[-lag:]
                b = zy[: n + lag]
            if len(a) < 2:  # too few points to compute correlation
                continue

            r = np.corrcoef(a, b)[0, 1]  # Pearson on the overlap
            if r > best_r:
                best_r, best_lag = r, lag

        best_r = float(best_r)
        S = 100.0 * (1.0 - ((1 + best_r) / 2.0))  # score [0,100] : 0 is best, 1 is worst
        return best_r, best_lag, S

    def _get_predicted_data(self, future_needed_in_hours: int, now_idx, now_days, scores):

        forecast_values = None
        past_days = None

        num_intervals_to_get = (future_needed_in_hours + 1) * NUM_INTERVAL_PER_HOUR  # add one hour to cover the futur
        num_intervals_pushed = 0

        for item_past in scores:
            probe_num_intervals = item_past[0]

            past_start_idx = _sanitize_idx(now_idx + num_intervals_pushed - probe_num_intervals)
            new_to_get = min(probe_num_intervals - num_intervals_pushed - 1, num_intervals_to_get)
            past_end_idx = _sanitize_idx(past_start_idx + new_to_get)

            c_forecast_values, c_past_days = self._get_values(past_start_idx, past_end_idx)

            if c_forecast_values is None or c_past_days is None:
                # bad forecast
                _LOGGER.debug("_get_predicted_data: trash a forecast for None values")
                continue

            c_past_ok_values = np.asarray(c_past_days != 0, dtype=np.int32)
            num_ok_vals = np.sum(c_past_ok_values)

            if num_ok_vals < 0.6 * c_past_days.shape[0]:
                # bad forecast
                _LOGGER.debug(
                    f"_get_predicted_data: trash a forecast for bad values {num_ok_vals} - {c_past_days.shape[0]}"
                )
                continue

            # ok we will keep it
            num_intervals_pushed += new_to_get
            num_intervals_to_get -= new_to_get

            # fill the forecast values
            if forecast_values is None:
                forecast_values = c_forecast_values
                past_days = c_past_days
            else:
                forecast_values = np.concatenate((forecast_values, c_forecast_values))
                past_days = np.concatenate((past_days, c_past_days))

            if num_intervals_to_get <= 0:
                # we are done
                break

        return forecast_values, past_days

    # def compute_prediction_score(self, score_number = 1, num_exploration_days = 3):
    #
    #     #find the "biggest index" of the stored values
    #     if self.values is None:
    #         return
    #
    #     first_max_day = np.argmax(self.values[1]) # will give the first occurence of the max
    #     now_idx = first_max_day
    #     now_days = self.values[1][now_idx]
    #     while now_days == self.values[1][_sanitize_idx(now_idx + 1)]:
    #         now_idx = _sanitize_idx(now_idx + 1)
    #
    #     # ok we have the end of the stored values
    #     forecast_window = 24*NUM_INTERVAL_PER_HOUR
    #     past_check_window = 24*NUM_INTERVAL_PER_HOUR
    #
    #     all_res = []
    #
    #     num_exploration = num_exploration_days*NUM_INTERVALS_PER_DAY
    #
    #     all_res_numpy = np.zeros((num_exploration, score_number, 2*score_number + 1),
    #                              dtype=np.float64)  # +1 for the day offset
    #
    #
    #     for dpast in range(num_exploration):
    #
    #         end_idx = _sanitize_idx(now_idx - dpast)
    #         start_idx = _sanitize_idx(end_idx - forecast_window - 1)
    #         current_values, current_days = self._get_values(start_idx, end_idx)
    #
    #         if current_values is None or current_days is None:
    #             # bad forecast
    #             _LOGGER.debug(
    #                 f"compute_prediction_score: trash a current forecast for None values")
    #             continue
    #
    #
    #         current_ok_vales = np.asarray(current_days != 0, dtype=np.int32)
    #
    #
    #         check_end_idx = _sanitize_idx(start_idx - 1)
    #         check_start_idx = _sanitize_idx(check_end_idx - past_check_window - 1)
    #         check_current_values, check_current_days = self._get_values(check_start_idx, check_end_idx)
    #
    #         if check_current_values is None or check_current_days is None:
    #             # bad forecast
    #             _LOGGER.debug(
    #                 f"compute_prediction_score: trash a forecast check values for None values")
    #             continue
    #
    #         check_current_ok_vales = np.asarray(check_current_days != 0, dtype=np.int32)
    #
    #
    #         scores = []
    #         check_scores = []
    #
    #         best_past_probes_in_days = [
    #             1,
    #             2,
    #             3,
    #             4,
    #             5,
    #             6,
    #             7,
    #         7 * 4,]
    #         a = [
    #             7 * 4,
    #             7 * 8,
    #             7 * 12,
    #             7 * 51,
    #             7 * 52,
    #             7 * 53,
    #         ]
    #
    #         best_past_probes_in_days = range(1, 7+1)
    #
    #
    #         for past_days in best_past_probes_in_days:
    #
    #             for i in range(-2, 3):
    #                 past_delta = past_days*NUM_INTERVALS_PER_DAY + i
    #                 # score of the forecast prediction vs real values
    #                 score = self._get_range_score(current_values, current_ok_vales, start_idx, past_delta=past_delta, num_score=score_number)
    #
    #                 # score of the "check" to get the forecast
    #                 check_score = self._get_range_score(check_current_values, check_current_ok_vales, check_start_idx, past_delta=past_delta, num_score=score_number)
    #
    #                 if check_score and score:
    #                     check_score.extend(score[1:])
    #                     scores.append(score)
    #                     check_scores.append(check_score)
    #
    #
    #
    #         # 1 is rms sum of abs diff
    #         # 2 is sum_forecast/sum_real
    #         # 3 is pearson
    #         # 4 is mean diff
    #         # 5 is sum of abs diff
    #         probe_scores = []
    #         for score_idx in range(score_number):
    #             probe_scores.append(sorted(check_scores, key=itemgetter(score_idx+1)))
    #
    #         res = []
    #         for score_idx in range(score_number):
    #             probe = probe_scores[score_idx][0]
    #             probe[0] = probe[0] / (24*NUM_INTERVAL_PER_HOUR)
    #             res.append(probe)
    #
    #             all_res_numpy[dpast, score_idx, :] = probe
    #
    #         all_res.append(res)
    #
    #         algo_names = {5: " SumAbsDiff ", 1: " RMS        ", 3: " Pearson    ", 4: " MeanDiff   ", 2: " sumF/sumR  "}
    #
    #         res_table = np.zeros((score_number, 2*score_number+1), dtype=np.float64)
    #         for probe_idx in range(score_number):
    #             vals = all_res_numpy[:dpast + 1, probe_idx, 0]
    #             res_table[probe_idx, 0] = np.mean(vals)
    #             for res_idx in range(score_number):
    #                 vals_forecast = all_res_numpy[:dpast+1, probe_idx, score_number + 1 + res_idx]
    #                 res_table[probe_idx, res_idx+1] = np.mean(vals_forecast)
    #                 vals_check = all_res_numpy[:dpast + 1, probe_idx, res_idx + 1]
    #                 res_table[probe_idx, res_idx + 1 + score_number] = np.mean(vals_check)
    #
    #         # log the result table
    #         _LOGGER.info(f"Prediction score table (mean over {dpast} explorations):")
    #         _LOGGER.info("  predictor |                forecast result                    ")
    #
    #         columns_description = "            | days         |"
    #         separator =           "------------|--------------|"
    #         for probe_idx in range(1, score_number+1):
    #             columns_description += f" {algo_names[probe_idx]} |"
    #             separator += "--------------|"
    #
    #         _LOGGER.info(columns_description)
    #         _LOGGER.info(separator)
    #         for probe_idx in range(1, score_number+1):
    #             line = f"{algo_names[probe_idx]}|"
    #             line += f" {res_table[probe_idx-1, 0]:12.1f} |"
    #             for res_idx in range(1, score_number+1):
    #                 line += f"{res_table[probe_idx-1, res_idx]:6.1f}({res_table[probe_idx-1, res_idx+score_number]:6.1f})|"
    #             _LOGGER.info(line)

    def compute_now_forecast(
        self, time_now: datetime, history_in_hours: int, future_needed_in_hours: int, set_as_current=False
    ) -> list[tuple[datetime, float]]:

        _LOGGER.debug("compute_now_forecast called")

        if set_as_current:
            self._last_forecast_update_time = time_now

        now_idx, now_days = self.get_index_from_time(time_now)

        now_val = self._get_possible_now_val_for_forcast(time_now)

        scores = self._get_possible_past_consumption_for_forecast(
            now_idx, now_days, history_in_hours, use_val_as_current=now_val
        )

        forecast_values, past_days = self._get_predicted_data(future_needed_in_hours, now_idx, now_days, scores)

        if forecast_values is not None and past_days is not None:
            forecast = []

            # add the best possible matches until we have enough future
            time_now_from_idx = self.get_utc_time_from_index(now_idx, now_days)

            if time_now_from_idx > time_now:
                _LOGGER.warning(
                    "compute_now_forecast: time_now_from_idx > time_now %s > %s", time_now_from_idx, time_now
                )

            prev_val = None

            prev_val_idx = now_idx
            tries = NUM_INTERVAL_PER_HOUR * 2
            while tries > 0:
                prev_val_idx = _sanitize_idx(prev_val_idx - 1)
                if self.values[1][prev_val_idx] != 0:
                    prev_val = self.values[0][prev_val_idx]
                    break
                tries -= 1

            if prev_val is None:
                prev_val = now_val

            # the first forecast value represents now_idx, we will replace it with the current value if we have one, now_val
            # by construction idx, so time_now_from_idx < time_now that has been asked
            if now_val is not None:
                forecast_values = np.copy(forecast_values)
                forecast_values[0] = now_val
                past_days = np.copy(past_days)
                past_days[0] = now_days
            else:
                # we want to be sure the first one has a good value
                if past_days[0] == 0:
                    # ok le's get the last good value before
                    if prev_val is not None:
                        forecast_values = np.copy(forecast_values)
                        forecast_values[0] = prev_val
                        past_days = np.copy(past_days)
                        past_days[0] = now_days
                    else:
                        _LOGGER.error("compute_now_forecast no prev_val !!!!")
                        return []

            if time_now < time_now_from_idx + timedelta(minutes=INTERVALS_MN // 2):
                # we are before the middle of the current INTERVALS_MN, so we want to have a value before time_now
                # and this value can be real
                if prev_val is None:
                    prev_val = forecast_values[0]
                forecast.append(
                    (time_now_from_idx - timedelta(minutes=INTERVALS_MN - INTERVALS_MN // 2), int(prev_val))
                )

            for i in range(past_days.shape[0]):
                if past_days[i] == 0:
                    continue
                # adding INTERVALS_MN//2 has we have a mean on INTERVALS_MN
                forecast_time = time_now_from_idx + timedelta(minutes=i * INTERVALS_MN + INTERVALS_MN // 2)
                forecast.append((forecast_time, int(forecast_values[i])))

            # complement with the future if there is not enough data at the end
            if forecast[-1][0] < time_now + timedelta(hours=future_needed_in_hours):
                forecast.append((time_now + timedelta(hours=future_needed_in_hours), int(forecast[-1][1])))

            _LOGGER.debug("compute_now_forecast A GOOD ONE  %s", past_days.shape[0])

            if set_as_current:
                self._current_forecast = forecast

            return forecast

        _LOGGER.debug("compute_now_forecast nothing works!")
        return []

    def _get_values(self, start_idx, end_idx):
        if self.values is None:
            _LOGGER.info("NO VALUES IN _get_values")
            return None, None

        start_idx = _sanitize_idx(start_idx)
        end_idx = _sanitize_idx(end_idx)

        if end_idx > start_idx:
            return self.values[0][start_idx : end_idx + 1], self.values[1][start_idx : end_idx + 1]
        else:
            return np.concatenate((self.values[0][start_idx:], self.values[0][: end_idx + 1])), np.concatenate(
                (self.values[1][start_idx:], self.values[1][: end_idx + 1])
            )

    async def save_values(self, file_path: str = None, for_reset: bool = False) -> None:
        def _save_values_to_file(path: str, values) -> None:
            """Write numpy."""
            try:
                np.save(path, values)
                _LOGGER.info("Write numpy success for %s (reset=%s)", path, for_reset)
                if self.home is not None:
                    self.home.qs_home_persistence_health = True
            except OSError as e:
                _LOGGER.warning("Write numpy failed for %s (reset=%s): %s", path, for_reset, e)
                if self.home is not None:
                    self.home.qs_home_persistence_health = False

        if file_path is None:
            file_path = self.file_path

        if self.hass is None:
            _save_values_to_file(file_path, self.values)
        else:
            await self.hass.async_add_executor_job(_save_values_to_file, file_path, self.values)

    def read_value(self):
        try:
            ret = np.load(self.file_path)
        except (OSError, ValueError, EOFError, pickle.UnpicklingError) as e:
            _LOGGER.warning("Read numpy failed for %s: %s", self.file_path, e)
            if self.home is not None:
                self.home.qs_home_persistence_health = False
            ret = None
        else:
            if self.home is not None:
                self.home.qs_home_persistence_health = True
        return ret

    async def read_values_async(self):
        def _load_values_from_file(path: str) -> Any | None:
            """Read numpy."""
            try:
                ret = np.load(path)
            except (OSError, ValueError, EOFError, pickle.UnpicklingError) as e:
                _LOGGER.warning("Read numpy failed for %s: %s", path, e)
                if self.home is not None:
                    self.home.qs_home_persistence_health = False
                ret = None
            else:
                if self.home is not None:
                    self.home.qs_home_persistence_health = True
            return ret

        if self.hass is None:
            return _load_values_from_file(self.file_path)
        else:
            return await self.hass.async_add_executor_job(_load_values_from_file, self.file_path)

    def is_time_in_current_interval(self, time: datetime) -> bool:

        if self._current_idx is None or self._current_days is None:
            return False

        idx, days = self.get_index_from_time(time)

        if idx == self._current_idx and days == self._current_days:
            return True

        return False

    def get_current_interval_value(self) -> tuple[datetime | None, float | None]:

        if self._current_values and self._current_idx is not None and self._current_days is not None:
            from_time = self.get_utc_time_from_index(self._current_idx, self._current_days)
            up_to_time = from_time + timedelta(minutes=INTERVALS_MN)

            nv = get_average_time_series(self._current_values, first_timing=from_time, last_timing=up_to_time)

            return from_time, nv

        return None, None

    def _cache_current_vals(self, extend_but_not_cover_idx=None) -> bool:

        done_something = False
        from_time, nv = self.get_current_interval_value()

        if from_time is not None:
            done_something = True
            if self.values is None:
                self.values = np.zeros((2, BUFFER_SIZE_IN_INTERVALS), dtype=np.int32)

            self.values[0][self._current_idx] = nv
            self.values[1][self._current_idx] = self._current_days

            if extend_but_not_cover_idx is not None and extend_but_not_cover_idx != _sanitize_idx(
                self._current_idx + 1
            ):
                # used to make the ring buffer contiguous, in case there was a hole
                if extend_but_not_cover_idx <= self._current_idx:
                    # we have circled around the ring buffer
                    extend_but_not_cover_idx = extend_but_not_cover_idx + BUFFER_SIZE_IN_INTERVALS

                last_value = self._current_values[-1][1]

                for delta in range(1, extend_but_not_cover_idx - self._current_idx):
                    new_idx, new_days = self.get_index_with_delta(self._current_idx, self._current_days, delta)
                    self.values[0][new_idx] = last_value
                    self.values[1][new_idx] = new_days

        return done_something

    def store_and_flush_current_vals(self, extend_but_not_cover_idx=None) -> bool:

        done_something = self._cache_current_vals(extend_but_not_cover_idx=extend_but_not_cover_idx)

        self._current_values = []
        self._current_idx = None
        self._current_days = None

        return done_something

    def get_current_non_stored_val_at_time(self, time: datetime) -> tuple[float | None, float | None]:

        if self._current_idx is None or self._current_values is None or len(self._current_values) == 0:
            return None, None

        idx, days = self.get_index_from_time(time)

        if idx == self._current_idx and days == self._current_days:
            mean_v = get_average_time_series(self._current_values, last_timing=time)
            duration_s = (time - self._current_values[0][0]).total_seconds()
            return mean_v, duration_s

        return None, None

    def get_closest_stored_value(self, time: datetime) -> tuple[datetime | None, str | float | None]:

        if self.values is None:
            return None, None

        val = None
        time_out = None

        idx, days = self.get_index_from_time(time)

        if self._current_idx is not None and _sanitize_idx(self._current_idx + 1) == idx:
            time_out, val = self.get_current_interval_value()
        elif idx == self._current_idx and days == self._current_days:
            # get the previous one
            idx = _sanitize_idx(idx - 1)

        if val is None:
            v = self.values[0][idx]
            d = self.values[1][idx]
            if d > 0 and (d == days or d == days - 1) and v is not None:
                val = v
                time_out = self.get_utc_time_from_index(idx, d)

        if val is None:
            time_out = None

        return time_out, val

    def add_value(self, time: datetime, value: float) -> bool:

        something_done = False

        idx, days = self.get_index_from_time(
            time
        )  # idx is % BUFFER_SIZE_IN_INTERVALS, begining of the interval minutes

        if self._current_idx is None:
            self._current_idx = idx
            self._current_days = days
            self._current_values = []

        if self._current_idx != idx or self._current_days != days:
            something_done = self._cache_current_vals(extend_but_not_cover_idx=idx)
            self._current_idx = idx
            self._current_days = days
            self._current_values = [(time, value)]
        else:
            # ensure one value per timestamp in current interval, then keep chronological order
            for i, (existing_time, _existing_value) in enumerate(self._current_values):
                if existing_time == time:
                    self._current_values[i] = (time, value)
                    break
            else:
                self._current_values.append((time, value))

            self._current_values.sort(key=lambda item: item[0])

        return something_done

    def get_index_from_time(self, time: datetime) -> tuple[int, int]:
        days = (time - BEGINING_OF_TIME).days
        idx = int((time - BEGINING_OF_TIME).total_seconds() // (60 * INTERVALS_MN)) % (BUFFER_SIZE_IN_INTERVALS)
        return idx, days

    def get_index_with_delta(self, idx: int, days: int, delta_idx: int) -> tuple[int, int]:
        init_time = self.get_utc_time_from_index(idx, days)
        next_time = init_time + timedelta(minutes=delta_idx * INTERVALS_MN)
        return self.get_index_from_time(next_time)

    def get_utc_time_from_index(self, idx: int, days: int) -> datetime:
        days_index = int((days * 24 * 60) // INTERVALS_MN) % (BUFFER_SIZE_IN_INTERVALS)
        if idx >= days_index:
            num_intervals = int(idx) - days_index
            return BEGINING_OF_TIME + timedelta(days=int(days)) + timedelta(minutes=int(num_intervals * INTERVALS_MN))
        else:
            num_intervals = BUFFER_SIZE_IN_INTERVALS - days_index + idx
            return (
                BEGINING_OF_TIME + timedelta(days=int(days - 1)) + timedelta(minutes=int(num_intervals * INTERVALS_MN))
            )

    async def init(
        self, time: datetime, for_reset: bool = False, reset_for_switch_device: AbstractLoad | None = None
    ) -> tuple[datetime | None, datetime | None]:

        if self._init_done:
            return None, None

        self._init_done = True

        if for_reset is False and self.values is not None:
            return None, None

        now_idx, now_days = self.get_index_from_time(time)
        time_now_idx = self.get_utc_time_from_index(now_idx, now_days)

        if for_reset:
            self.values = None
        else:
            if self.hass is not None:
                await aiofiles.os.makedirs(self.storage_path, exist_ok=True)
            else:
                import os

                os.makedirs(self.storage_path, exist_ok=True)
            self.values = await self.read_values_async()

            if np.max(self.values) == 0 and np.min(self.values) == 0:
                self.values = None

        last_bad_idx = None
        num_slots_before_now_idx = 0
        do_save = False
        if self.values is not None:
            if self.values.shape[0] != 2 or self.values.shape[1] != BUFFER_SIZE_IN_INTERVALS:
                _LOGGER.warning(
                    "Error loading forecast values for %s shape %s, resetting", self.entity_id, self.values.shape
                )
                self.values = None

        if self.values is not None:
            last_bad_idx = now_idx

            # QS-346: bound the backward scan to a single lap around the ring. A
            # degenerate buffer (nonzero data row but an all-zero/stale day row, which
            # a shared on-disk file racing between processes can produce) has NO good
            # slot, so an unbounded `while True` here would loop forever. After a full
            # lap with no good slot, every slot is stale -> full refresh (the
            # `start_time` math below already handles num_slots == buffer size).
            for _ in range(self.values.shape[1]):
                try_prev_idx = last_bad_idx - 1
                if try_prev_idx < 0:
                    try_prev_idx = self.values.shape[1] - 1

                if self.values[1][try_prev_idx] == 0 or now_days - self.values[1][try_prev_idx] >= BUFFER_SIZE_DAYS:
                    last_bad_idx = try_prev_idx
                    num_slots_before_now_idx += 1
                else:
                    break

            # not sure why we would need to reset all in case we have a 1 week gap
            # if num_slots_before_now_idx*60*INTERVALS_MN > MAX_SENSOR_HISTORY_S:
            #    last_bad_idx = None
        else:
            do_save = True
            self.values = np.zeros((2, BUFFER_SIZE_IN_INTERVALS), dtype=np.int32)

        end_time = time
        if last_bad_idx is not None:
            start_time = time_now_idx - timedelta(minutes=(num_slots_before_now_idx) * INTERVALS_MN)
        else:
            start_time = time - timedelta(days=BUFFER_SIZE_DAYS - 1)

        states: list[LazyState] = await load_from_history(self.hass, self.entity_id, start_time, end_time)

        # states : ordered LazySates
        # we will fill INTERVALS_IN_MN slots with the mean of the values in the state
        # the last remaining for the current one will be put as current value
        self._current_idx = None
        self._current_days = None
        history_start = None
        history_end = None

        if states:
            # in states we have "LazyState" objects ... with no attribute
            # bewarei n homeassitant the states will "only change" meaning if ther eis no change, no measure, it is VERY important
            # to factor that in teh add value below!
            real_state = self.hass.states.get(self.entity_id)
            if real_state is None:
                state_attr = {}
            else:
                state_attr = real_state.attributes

            history_start = states[0].last_changed
            history_end = states[-1].last_changed

            for s in states:
                if s is None:
                    continue
                if s.last_changed < start_time:
                    continue
                if s.last_changed > end_time:
                    continue

                value = None
                if s.state is None or s.state in [STATE_UNKNOWN, STATE_UNAVAILABLE]:
                    # we may forget what is between this "wrong measure' and the time before .. ti be seen if we don't use the last good value
                    pass
                else:
                    try:
                        if reset_for_switch_device is None:
                            value = float(s.state)
                        else:
                            value = float(reset_for_switch_device.get_power_from_switch_state(s.state))
                    except ValueError, TypeError:
                        value = None
                        _LOGGER.debug("Error loading lazy safe value for %s state %s", self.entity_id, s.state)
                        # is it the same as a bad state above?

                if value is not None:
                    value, _ = convert_power_to_w(value, state_attr)

                if value is not None:
                    if self.add_value(s.last_changed, value):
                        # need to save if one value added, only do  it once at the end
                        do_save = True
                else:
                    if self.is_time_in_current_interval(s.last_changed):
                        # ok the current interval covers this, forget this bad value:
                        pass
                    else:
                        # forget history before this bad value
                        if self.store_and_flush_current_vals():
                            do_save = True

                    # possibly a wrong state
                    _LOGGER.debug("Error loading lazy safe value for %s", self.entity_id)

            if self._current_idx is not None and self._current_idx != now_idx:
                if self.store_and_flush_current_vals():
                    do_save = True

            self._current_idx = None
            self._current_days = None

            if for_reset is False and do_save:
                await self.save_values()

        return history_start, history_end

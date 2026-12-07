"""Tests for QSBattery class in ha_model/battery.py."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest
import pytz
from homeassistant.const import (
    ATTR_ENTITY_ID,
    CONF_NAME,
    STATE_UNAVAILABLE,
    STATE_UNKNOWN,
    Platform,
)
from homeassistant.core import HomeAssistant
from pytest_homeassistant.common import MockConfigEntry

from custom_components.quiet_solar.const import (
    BATTERY_GRID_CHARGE_READBACK_GRACE_S,
    CONF_BATTERY_CAPACITY,
    CONF_BATTERY_CHARGE_DISCHARGE_SENSOR,
    CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER,
    CONF_BATTERY_CHARGE_FROM_GRID_SWITCH,
    CONF_BATTERY_CHARGE_PERCENT_SENSOR,
    CONF_BATTERY_IS_DC_COUPLED,
    CONF_BATTERY_MAX_CHARGE_POWER_NUMBER,
    CONF_BATTERY_MAX_CHARGE_POWER_VALUE,
    CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER,
    CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE,
    CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE,
    DATA_HANDLER,
    DOMAIN,
)
from custom_components.quiet_solar.ha_model.battery import QSBattery
from custom_components.quiet_solar.home_model.commands import (
    CMD_AUTO_GREEN_ONLY,
    CMD_FORCE_CHARGE,
    CMD_GREEN_CHARGE_AND_DISCHARGE,
    CMD_GREEN_CHARGE_ONLY,
    CMD_IDLE,
    CMD_ON,
    LoadCommand,
    copy_command,
)
from tests.factories import create_minimal_home_model

# QS-491 D3: a grid-charge reading is trusted once the last write is this old
_PAST_GRACE = timedelta(seconds=BATTERY_GRID_CHARGE_READBACK_GRACE_S)

# QS-457: a valid grid-charge power number (min 0, W)
GRID_ATTRS = {"unit_of_measurement": "W", "min": 0, "max": 10000, "step": 1}


async def _async_set_state(hass, entity_id: str, state: str, attributes: dict | None = None):
    """Set state; await only if async_set returns a coroutine (real HA)."""
    result = hass.states.async_set(entity_id, state, attributes)
    if result is not None:
        await result


@pytest.fixture
def battery_config_entry() -> MockConfigEntry:
    """Config entry for battery tests."""
    return MockConfigEntry(
        domain=DOMAIN,
        entry_id="test_battery_entry",
        data={CONF_NAME: "Test Battery"},
        title="battery: Test Battery",
    )


@pytest.fixture
def battery_home():
    """Home for battery tests; add get_current_over_clamp_production_power where needed."""
    home = create_minimal_home_model()
    home.get_current_over_clamp_production_power = MagicMock(return_value=0.0)
    return home


@pytest.fixture
def battery_data_handler(battery_home):
    """Data handler for battery tests."""
    handler = MagicMock()
    handler.home = battery_home
    return handler


@pytest.fixture
def battery_hass_data(hass: HomeAssistant, battery_data_handler):
    """Set hass.data[DOMAIN][DATA_HANDLER] for battery tests."""
    hass.data.setdefault(DOMAIN, {})
    hass.data[DOMAIN][DATA_HANDLER] = battery_data_handler


@pytest.fixture
def recorded_service_calls(hass: HomeAssistant):
    """Record service calls (domain, service, service_data) for assertions."""
    from homeassistant.core import ServiceRegistry

    recorded = []

    async def record_only(self, domain, service, service_data=None, **kwargs):
        recorded.append((domain, service, service_data or {}))

    with patch.object(ServiceRegistry, "async_call", record_only):
        yield recorded


class TestQSBatteryInit:
    """Test QSBattery initialization."""

    def test_init_with_all_sensors(
        self,
        hass,
        battery_config_entry,
        battery_home,
        battery_hass_data,
    ):
        """Test initialization with all sensor configurations."""
        battery = QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_CHARGE_DISCHARGE_SENSOR: "sensor.battery_power",
                CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER: "number.max_discharge",
                CONF_BATTERY_MAX_CHARGE_POWER_NUMBER: "number.max_charge",
                CONF_BATTERY_CHARGE_PERCENT_SENSOR: "sensor.battery_soc",
                CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER: "number.grid_charge",
                CONF_BATTERY_IS_DC_COUPLED: True,
                CONF_BATTERY_CAPACITY: 10000,
                CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
                CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 5000,
            },
        )

        assert battery.charge_discharge_sensor == "sensor.battery_power"
        assert battery.max_discharge_number == "number.max_discharge"
        assert battery.max_charge_number == "number.max_charge"
        assert battery.charge_percent_sensor == "sensor.battery_soc"
        assert battery.grid_charge_power_number == "number.grid_charge"
        assert battery.is_dc_coupled is True
        assert battery.capacity == 10000

    def test_init_with_minimal_sensors(
        self,
        hass,
        battery_config_entry,
        battery_home,
        battery_hass_data,
    ):
        """Test initialization with minimal sensor configurations."""
        battery = QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_CHARGE_DISCHARGE_SENSOR: "sensor.battery_power",
                CONF_BATTERY_CAPACITY: 7000,
            },
        )

        assert battery.charge_discharge_sensor == "sensor.battery_power"
        assert battery.max_discharge_number is None
        assert battery.max_charge_number is None
        assert battery.charge_percent_sensor is None
        assert battery.grid_charge_power_number is None
        assert battery.qs_battery_grid_charge_off_peak is True
        assert battery.is_dc_coupled is False

    def test_init_without_optional_sensors(
        self,
        hass,
        battery_config_entry,
        battery_home,
        battery_hass_data,
    ):
        """Test initialization without any optional sensors."""
        battery = QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
            },
        )

        assert battery.charge_discharge_sensor is None
        assert battery.max_discharge_number is None
        assert battery.max_charge_number is None


class TestQSBatteryCurrentCharge:
    """Test QSBattery current_charge property."""

    @pytest.fixture
    def battery(
        self,
        hass,
        battery_config_entry,
        battery_home,
        battery_hass_data,
    ):
        """Battery instance with charge percent sensor and capacity."""
        return QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_CHARGE_PERCENT_SENSOR: "sensor.battery_soc",
                CONF_BATTERY_CAPACITY: 10000,
            },
        )

    def test_current_charge_normal(self, battery):
        """Test current_charge with normal value."""
        battery.get_sensor_latest_possible_valid_value = MagicMock(return_value=50.0)

        result = battery.current_charge

        assert result == 5000.0

    def test_current_charge_none(self, battery):
        """Test current_charge when sensor returns None."""
        battery.get_sensor_latest_possible_valid_value = MagicMock(return_value=None)

        result = battery.current_charge

        assert result is None

    def test_current_charge_zero_percent(self, battery):
        """Test current_charge at 0%."""
        battery.get_sensor_latest_possible_valid_value = MagicMock(return_value=0.0)

        result = battery.current_charge

        assert result == 0.0

    def test_current_charge_full(self, battery):
        """Test current_charge at 100%."""
        battery.get_sensor_latest_possible_valid_value = MagicMock(return_value=100.0)

        result = battery.current_charge

        assert result == 10000.0


class TestQSBatteryCommandToValues:
    """Test QSBattery _command_to_values method."""

    @pytest.fixture
    def battery(
        self,
        hass,
        battery_config_entry,
        battery_home,
        battery_hass_data,
    ):
        """Battery instance with number entities (valid grid-charge number)."""
        hass.states.async_set("number.grid_charge", "0", GRID_ATTRS)
        return QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_CHARGE_DISCHARGE_SENSOR: "sensor.battery_power",
                CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER: "number.max_discharge",
                CONF_BATTERY_MAX_CHARGE_POWER_NUMBER: "number.max_charge",
                CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER: "number.grid_charge",
                CONF_BATTERY_CAPACITY: 10000,
                CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
                CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 5000,
            },
        )

    def test_command_to_values_cmd_on(self, battery):
        """Test _command_to_values with CMD_ON."""
        result = battery._command_to_values(CMD_ON)

        assert result["grid_charge_power"] == 0.0
        assert result["max_discharging_power"] == 5000
        assert result["max_charging_power"] == 5000

    def test_command_to_values_cmd_idle(self, battery):
        """Test _command_to_values with CMD_IDLE."""
        result = battery._command_to_values(CMD_IDLE)

        assert result["grid_charge_power"] == 0.0
        assert result["max_discharging_power"] == 5000
        assert result["max_charging_power"] == 5000

    def test_command_to_values_cmd_auto_green_only(self, battery):
        """Test _command_to_values with CMD_AUTO_GREEN_ONLY."""
        result = battery._command_to_values(CMD_AUTO_GREEN_ONLY)

        assert result["grid_charge_power"] == 0.0
        assert result["max_discharging_power"] == 5000
        assert result["max_charging_power"] == 5000

    def test_command_to_values_cmd_green_charge_and_discharge(self, battery):
        """Test _command_to_values with CMD_GREEN_CHARGE_AND_DISCHARGE."""
        result = battery._command_to_values(CMD_GREEN_CHARGE_AND_DISCHARGE)

        assert result["grid_charge_power"] == 0.0
        assert result["max_discharging_power"] == 5000
        assert result["max_charging_power"] == 5000

    def test_command_to_values_cmd_green_charge_only(self, battery):
        """Test _command_to_values with CMD_GREEN_CHARGE_ONLY."""
        result = battery._command_to_values(CMD_GREEN_CHARGE_ONLY)

        assert result["grid_charge_power"] == 0.0
        assert result["max_discharging_power"] == 0
        assert result["max_charging_power"] == 5000

    def test_command_to_values_cmd_force_charge(self, battery):
        """Test _command_to_values with CMD_FORCE_CHARGE."""
        command = copy_command(CMD_FORCE_CHARGE, power_consign=3000)
        result = battery._command_to_values(command)

        assert result["grid_charge_power"] == 3000.0
        assert result["max_discharging_power"] == 0
        # QS-457 D7: the max-charge limit stays wide open during a forced charge
        assert result["max_charging_power"] == 5000

    def test_command_to_values_invalid_command(self, battery):
        """Test _command_to_values with invalid command."""
        invalid_command = LoadCommand(command="invalid", power_consign=0.0)

        with pytest.raises(ValueError, match="Invalid command"):
            battery._command_to_values(invalid_command)

    def test_command_to_values_emits_snap_direction(self, battery):
        """AA1: the discharge snap semantics travel WITH the value in the dict.

        Floor-emitting commands snap UP (a safety minimum); the max-discharge
        restore snaps DOWN (a maximum). Both the write and the probe read this
        flag, so they can never derive opposite snap directions.
        """
        assert battery._command_to_values(CMD_GREEN_CHARGE_ONLY)["max_discharging_power_snap_up"] is True
        force = copy_command(CMD_FORCE_CHARGE, power_consign=3000)
        assert battery._command_to_values(force)["max_discharging_power_snap_up"] is True
        for cmd in (CMD_ON, CMD_IDLE, CMD_AUTO_GREEN_ONLY, CMD_GREEN_CHARGE_AND_DISCHARGE):
            assert battery._command_to_values(cmd)["max_discharging_power_snap_up"] is False

    def test_command_to_values_without_optional_entities(
        self,
        hass,
        battery_config_entry,
        battery_home,
        battery_hass_data,
    ):
        """Test _command_to_values when optional entities are None."""
        battery = QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery Minimal",
                CONF_BATTERY_CAPACITY: 10000,
                CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
                CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 5000,
            },
        )

        result = battery._command_to_values(CMD_ON)

        assert result["grid_charge_power"] is None
        assert result["max_discharging_power"] is None
        assert result["max_charging_power"] is None


class TestQSBatteryDischargeFloor:
    """Test the outage safety floor emission (min_discharging_power)."""

    def _floored_battery(self, hass, battery_config_entry, battery_home, floor, max_dis=5000, max_cha=5000):
        return QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_CHARGE_DISCHARGE_SENSOR: "sensor.battery_power",
                CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER: "number.max_discharge",
                CONF_BATTERY_MAX_CHARGE_POWER_NUMBER: "number.max_charge",
                CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER: "number.grid_charge",
                CONF_BATTERY_CAPACITY: 10000,
                CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: max_dis,
                CONF_BATTERY_MAX_CHARGE_POWER_VALUE: max_cha,
                CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE: floor,
            },
        )

    def test_green_charge_only_emits_floor(self, hass, battery_config_entry, battery_home, battery_hass_data):
        """AC 1: CMD_GREEN_CHARGE_ONLY emits the floor, never 0."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        result = battery._command_to_values(CMD_GREEN_CHARGE_ONLY)
        assert result["max_discharging_power"] == 300

    def test_force_charge_emits_floor(self, hass, battery_config_entry, battery_home, battery_hass_data):
        """AC 2: CMD_FORCE_CHARGE emits the floor, never 0."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        command = copy_command(CMD_FORCE_CHARGE, power_consign=3000)
        result = battery._command_to_values(command)
        assert result["max_discharging_power"] == 300

    @pytest.mark.asyncio
    async def test_execute_green_charge_only_writes_floor(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """AC 1: executing CMD_GREEN_CHARGE_ONLY writes set_value(number, 300)."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        await _async_set_state(hass, "number.max_discharge", "5000")
        await _async_set_state(hass, "number.max_charge", "5000")
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        assert any(c[2].get("value") == 300 for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge")

    @pytest.mark.asyncio
    async def test_probe_confirms_non_integer_floor(self, hass, battery_config_entry, battery_home, battery_hass_data):
        """AC 4: a non-integer floor (300.7 -> 301) confirms; no eternal-retry."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300.7)
        # init rounds 300.7 -> 301.0
        assert battery.min_discharging_power == 301.0
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)
        await _async_set_state(hass, "number.max_discharge", "301")
        await _async_set_state(hass, "number.max_charge", "5000")

        result = await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        assert result is True

    @pytest.mark.asyncio
    async def test_kw_entity_write_converts_and_probe_confirms(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """S2: a kW-denominated number entity gets the unit-converted floor and confirms."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        await _async_set_state(hass, "number.max_discharge", "5", {"unit_of_measurement": "kW"})
        await _async_set_state(hass, "number.max_charge", "5000")
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        # 300 W written as 0.3 kW (not a raw 300 that would land as 300 kW)
        assert any(
            c[2].get("value") == pytest.approx(0.3) for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"
        )

        # entity now reads the converted value; probe reads it back as 300 W and confirms
        await _async_set_state(hass, "number.max_discharge", "0.3", {"unit_of_measurement": "kW"})
        result = await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)
        assert result is True

    @pytest.mark.asyncio
    async def test_stepped_entity_snaps_floor_and_probe_confirms(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """S2: a min/max/step-constrained entity snaps the floor; write and probe agree."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        attrs = {"unit_of_measurement": "W", "min": 0, "max": 10000, "step": 40}
        await _async_set_state(hass, "number.max_discharge", "5000", attrs)
        await _async_set_state(hass, "number.max_charge", "5000")
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        # 300 W snaps UP to the next multiple of the 40 W step: 320 W (a floor
        # is a safety minimum and must never be lowered by snapping)
        assert any(
            c[2].get("value") == pytest.approx(320.0)
            for c in calls
            if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"
        )

        await _async_set_state(hass, "number.max_discharge", "320", attrs)
        result = await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)
        assert result is True

    @pytest.mark.asyncio
    async def test_kw_entity_step_one_snaps_floor_up_never_zero(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """R1: a kW entity with step 1 snaps the floor UP to 1 kW, never down to 0."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        attrs = {"unit_of_measurement": "kW", "step": 1}
        await _async_set_state(hass, "number.max_discharge", "5", attrs)
        await _async_set_state(hass, "number.max_charge", "5000")
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        # 300 W -> 0.3 kW -> ceil to 1 kW (>= floor, NEVER the hazardous 0)
        discharge_writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"]
        assert discharge_writes
        assert all(v == pytest.approx(1.0) for v in discharge_writes)
        assert all(v > 0 for v in discharge_writes)

        await _async_set_state(hass, "number.max_discharge", "1", attrs)
        assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY) is True

    @pytest.mark.asyncio
    async def test_stepped_entity_snap_up_stays_in_range(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """R1: min/step entity — snap-up stays in range, no out-of-range write, probe confirms."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 100)
        attrs = {"unit_of_measurement": "W", "min": 100, "max": 5000, "step": 250}
        await _async_set_state(hass, "number.max_discharge", "5000", attrs)
        await _async_set_state(hass, "number.max_charge", "5000")
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        # floor 100 -> clamp to min 100 -> ceil(100/250)*250 = 250 (in range, >= floor)
        writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"]
        assert writes and all(v == pytest.approx(250.0) for v in writes)

        await _async_set_state(hass, "number.max_discharge", "250", attrs)
        assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY) is True

    @pytest.mark.asyncio
    async def test_kw_charge_entity_write_converts_and_probe_confirms(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """R5: kW-denominated charge numbers get converted values and the probe confirms."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 0)
        await _async_set_state(hass, "number.max_discharge", "0", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.max_charge", "1", {"unit_of_measurement": "kW"})
        await _async_set_state(hass, "number.grid_charge", "0", {"unit_of_measurement": "kW", "min": 0})
        command = copy_command(CMD_FORCE_CHARGE, power_consign=2300)

        await battery.execute_command(datetime.now(pytz.UTC), command)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        # 2300 W grid charge -> 2.3 kW written (not a raw 2300 landing as 2300 kW)
        grid_writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.grid_charge"]
        assert grid_writes and all(v == pytest.approx(2.3) for v in grid_writes)
        # the max-charge limit is opened to the configured max (5 kW)
        charge_writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_charge"]
        assert charge_writes and all(v == pytest.approx(5.0) for v in charge_writes)

        # simulate the landed states
        await _async_set_state(hass, "number.max_charge", "5", {"unit_of_measurement": "kW"})
        await _async_set_state(hass, "number.grid_charge", "2.3", {"unit_of_measurement": "kW", "min": 0})
        assert await battery.probe_if_command_set(datetime.now(pytz.UTC) + _PAST_GRACE, command) is True

    @pytest.mark.asyncio
    async def test_stepped_charge_entity_snaps_down(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """R5/T3: the grid-charge power snaps DOWN (never raised past the amps-capped plan)."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 0)
        await _async_set_state(hass, "number.max_discharge", "0", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", {"unit_of_measurement": "W", "min": 0, "step": 100})
        command = copy_command(CMD_FORCE_CHARGE, power_consign=2340)

        await battery.execute_command(datetime.now(pytz.UTC), command)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        grid_writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.grid_charge"]
        # 2340 -> floor to the 100 W step -> 2300
        assert grid_writes and all(v == pytest.approx(2300.0) for v in grid_writes)

    @pytest.mark.asyncio
    async def test_charge_consign_above_max_probe_confirms_clamped(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """T2: a consign above max_charging_power is clamped identically by write and probe."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 0)
        await _async_set_state(hass, "number.max_discharge", "0", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.max_charge", "0", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)
        command = copy_command(CMD_FORCE_CHARGE, power_consign=6000)

        await battery.execute_command(datetime.now(pytz.UTC), command)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        grid_writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.grid_charge"]
        assert grid_writes and all(v == pytest.approx(5000.0) for v in grid_writes)

        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "5000", GRID_ATTRS)
        assert await battery.probe_if_command_set(datetime.now(pytz.UTC) + _PAST_GRACE, command) is True

    @pytest.mark.asyncio
    async def test_charge_max_not_divisible_by_step_snaps_down_in_range(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """T1(a): charge max not a step multiple → snap DOWN, in range, probe confirms."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 0)
        attrs = {"unit_of_measurement": "W", "max": 5000, "step": 300}
        await _async_set_state(hass, "number.max_discharge", "0", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.max_charge", "0", attrs)
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)
        command = copy_command(CMD_FORCE_CHARGE, power_consign=3000)

        await battery.execute_command(datetime.now(pytz.UTC), command)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        charge_writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_charge"]
        # floor(5000/300)*300 = 4800 (in range, never the out-of-range 5100)
        assert charge_writes and all(v == pytest.approx(4800.0) for v in charge_writes)

        await _async_set_state(hass, "number.max_charge", "4800", attrs)
        await _async_set_state(hass, "number.grid_charge", "3000", GRID_ATTRS)
        assert await battery.probe_if_command_set(datetime.now(pytz.UTC) + _PAST_GRACE, command) is True

    @pytest.mark.asyncio
    async def test_charge_min_step_force_charge_stays_in_range(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """QS-457 D16: a grid-charge number with min > 0 cannot stop a charge — never written."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 0)
        attrs = {"unit_of_measurement": "W", "min": 100, "step": 250}
        await _async_set_state(hass, "number.max_discharge", "0", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "100", attrs)
        command = copy_command(CMD_FORCE_CHARGE, power_consign=100)

        await battery.execute_command(datetime.now(pytz.UTC), command)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        assert not [c for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.grid_charge"]
        assert battery.charge_from_grid is False

    @pytest.mark.asyncio
    async def test_discharge_restore_stepped_never_exceeds_configured_max(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """T3: the max-discharge restore snaps DOWN, never above the configured max."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 0)
        # entity range allows 5100, but the configured max is 5000 — must not overshoot
        attrs = {"unit_of_measurement": "W", "max": 6000, "step": 300}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_AND_DISCHARGE)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        discharge_writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"]
        # floor(5000/300)*300 = 4800 <= 5000 (never the 5100 overshoot)
        assert discharge_writes and all(v == pytest.approx(4800.0) and v <= 5000.0 for v in discharge_writes)

    @pytest.mark.asyncio
    async def test_floor_exact_step_multiple_stays_exact(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """T5: a floor that is an exact step multiple does not overshoot by a whole step."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 400)
        attrs = {"unit_of_measurement": "W", "step": 100}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        discharge_writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"]
        # 400 is already a multiple of 100 -> stays 400 (not 500)
        assert discharge_writes and all(v == pytest.approx(400.0) for v in discharge_writes)

    @pytest.mark.asyncio
    async def test_non_numeric_step_treated_as_absent(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """T7: a non-numeric step attribute is treated as absent — no crash, raw write."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        attrs = {"unit_of_measurement": "W", "step": "unknown"}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        discharge_writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"]
        assert discharge_writes and all(v == pytest.approx(300.0) for v in discharge_writes)

        await _async_set_state(hass, "number.max_discharge", "300", attrs)
        assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY) is True

    @pytest.mark.asyncio
    async def test_entity_min_forcing_value_above_request_logs_warning(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls, caplog
    ):
        """T8/U5: the entity min forces the landed value above the request — warn ONCE."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 0)
        attrs = {"unit_of_measurement": "W", "min": 1000}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        with caplog.at_level(logging.WARNING):
            # two writes with the same divergence must warn only once (U5 dedupe)
            await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)
            await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        discharge_writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"]
        assert discharge_writes and all(v == pytest.approx(1000.0) for v in discharge_writes)
        assert caplog.text.count("above the requested") == 1

    @pytest.mark.asyncio
    async def test_probe_does_not_emit_divergence_warning(
        self, hass, battery_config_entry, battery_home, battery_hass_data, caplog
    ):
        """V6: the probe is a pure read — it never emits the divergence warning."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 0)
        attrs = {"unit_of_measurement": "W", "min": 1000}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        with caplog.at_level(logging.WARNING):
            await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        assert "the requested" not in caplog.text

    @pytest.mark.asyncio
    async def test_device_step_echo_probe_confirms_within_one_step(
        self, hass, battery_config_entry, battery_home, battery_hass_data
    ):
        """V1: a device that quantizes a non-aligned domain-bound write to its step confirms."""
        # F=1100, configured max=1200, step 500 -> green-only writes 1200 (non-aligned);
        # a step-quantizing device stores 1000 -> probe must still confirm (within 1 step)
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 1100, max_dis=1200)
        attrs = {"unit_of_measurement": "W", "max": 6000, "step": 500}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        # device echoed the step-aligned neighbour of the 1200 W write
        await _async_set_state(hass, "number.max_discharge", "1000", attrs)
        assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY) is True

        # but a read further than one step away must NOT confirm
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY) is False

    @pytest.mark.asyncio
    async def test_stepless_entity_requires_exact_probe_match(
        self, hass, battery_config_entry, battery_home, battery_hass_data
    ):
        """V1: with no advertised step, the probe still requires an exact read-back."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        await _async_set_state(hass, "number.max_discharge", "301", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)
        # 301 != expected 300 and no step tolerance -> not confirmed
        assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY) is False

    @pytest.mark.asyncio
    async def test_snap_up_underdelivery_warns_below_one_step(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls, caplog
    ):
        """V2: on snap-up, a shortfall under one step is still a real safety-floor gap — warn."""
        # floor 1100 W, kW entity step 0.5 (=500 W), max 0.8 kW (=800 W) -> lands 800 W;
        # shortfall 300 W < one step (500 W) but must still warn (external cap binding)
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 1100)
        attrs = {"unit_of_measurement": "kW", "max": 0.8, "step": 0.5}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        with caplog.at_level(logging.WARNING):
            await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        assert "below the requested" in caplog.text

    @pytest.mark.asyncio
    async def test_restore_snap_down_respects_safety_floor(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """U1: a snapped-down restore never drops below the safety floor F."""
        # F=1100, configured max=1200, step 500: floor(1200/500)*500 = 1000 < F
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 1100, max_dis=1200)
        attrs = {"unit_of_measurement": "W", "max": 6000, "step": 500}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_AND_DISCHARGE)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"]
        # snapped-down 1000 would drop below F; the floor wins upward -> 1100
        assert writes and all(v == pytest.approx(1100.0) for v in writes)

    @pytest.mark.asyncio
    async def test_floor_equals_max_restore_and_green_only_agree(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """U1: floor == max on a stepped entity — restore and green-only land the same >= F."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 5000, max_dis=5000)
        attrs = {"unit_of_measurement": "W", "max": 6000, "step": 300}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_AND_DISCHARGE)
        restore = [
            c[2].get("value")
            for c in recorded_service_calls
            if c[1] == "set_value" and c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"
        ]
        recorded_service_calls.clear()
        # move the entity off the target so the green-only write is not short-circuited
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)
        green_only = [
            c[2].get("value")
            for c in recorded_service_calls
            if c[1] == "set_value" and c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"
        ]
        assert restore and green_only
        assert restore[-1] == pytest.approx(5000.0)
        assert green_only[-1] == pytest.approx(5000.0)

    @pytest.mark.asyncio
    async def test_floor_ceil_capped_at_configured_max(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """U2: the floor's ceil snap is capped at the configured max, not the looser entity max."""
        # floor 4900, configured max 5000, step 300, entity max 6000 -> ceil 5100 must cap at 5000
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 4900, max_dis=5000)
        attrs = {"unit_of_measurement": "W", "max": 6000, "step": 300}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"]
        assert writes and all(v == pytest.approx(5000.0) and v <= 5000.0 for v in writes)

    @pytest.mark.asyncio
    async def test_entity_max_below_floor_underdelivers_and_warns(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls, caplog
    ):
        """U3: entity max below the requested floor forces under-delivery — landed < request, warn."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        attrs = {"unit_of_measurement": "W", "max": 100}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        with caplog.at_level(logging.WARNING):
            await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"]
        assert writes and all(v == pytest.approx(100.0) for v in writes)
        assert "below the requested" in caplog.text

    @pytest.mark.asyncio
    async def test_step_larger_than_entity_max_not_zeroed(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """U7: step > entity max must not zero the floor (lands at the raw entity max)."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        # kW entity: max 0.05 kW, step 0.1 kW -> a step-aligned cap would be 0
        attrs = {"unit_of_measurement": "kW", "max": 0.05, "step": 0.1}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"]
        assert writes and all(v == pytest.approx(0.05) and v > 0 for v in writes)

    @pytest.mark.asyncio
    async def test_inconsistent_min_max_attributes_treated_as_absent(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """U6: min > max (corrupt attributes) are ignored, avoiding an out-of-range eternal retry."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        attrs = {"unit_of_measurement": "W", "min": 500, "max": 100}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"]
        # inconsistent bounds ignored -> the floor 300 lands unclamped
        assert writes and all(v == pytest.approx(300.0) for v in writes)
        await _async_set_state(hass, "number.max_discharge", "300", attrs)
        assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY) is True

    @pytest.mark.asyncio
    async def test_unavailable_entity_skips_write(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls, caplog
    ):
        """U4: no write is issued while the number entity is unavailable (stale
        attributes) — and the deferred write is surfaced at INFO (X8/Y5):
        the switch has already flipped, so the half-applied command must not be
        silent on default installs (which do not record debug)."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        await _async_set_state(hass, "number.max_discharge", STATE_UNAVAILABLE)
        await _async_set_state(hass, "number.max_charge", STATE_UNAVAILABLE)
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        with caplog.at_level(logging.INFO):
            await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        writes = [c for c in recorded_service_calls if c[1] == "set_value"]
        assert writes == []
        assert "set_max_discharging_power: number.max_discharge unavailable, deferring write of" in caplog.text
        assert "set_max_charging_power: number.max_charge unavailable, deferring write of" in caplog.text

    @pytest.mark.asyncio
    async def test_stale_aligned_reading_rejected_and_write_retried(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """W1(a): a step-ALIGNED expected value must read back exactly — a stale
        aligned reading one step away is a swallowed write, NOT a quantized echo.

        Floor 1000 / max 1500 / step 500 (all aligned). The battery sits at the
        green-only landed 1000; the restore to 1500 was swallowed. The probe must
        NOT confirm (|1000-1500| == step must not pass) and the next
        execute_command must re-issue the write (retry, no lost-control silence).
        """
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 1000, max_dis=1500)
        attrs = {"unit_of_measurement": "W", "max": 6000, "step": 500}
        await _async_set_state(hass, "number.max_discharge", "1000", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        # expected landed value for the restore is the aligned 1500 — a reading
        # of 1000 is provably stale, never a quantization echo
        assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_AND_DISCHARGE) is False

        # and the failed restore keeps retrying: the write is re-issued
        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_AND_DISCHARGE)
        writes = [
            c[2].get("value")
            for c in recorded_service_calls
            if c[1] == "set_value" and c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"
        ]
        assert writes and all(v == pytest.approx(1500.0) for v in writes)

    @pytest.mark.asyncio
    async def test_probe_rejects_reading_exactly_one_step_from_non_aligned_expected(
        self, hass, battery_config_entry, battery_home, battery_hass_data
    ):
        """W1(b): a genuine step-echo of a NON-aligned value is strictly < one step
        away, so a reading exactly one step away must NOT confirm."""
        # green-only expected landed value is 1200 (non-aligned, domain-bound);
        # its step-neighbours are 1000/1500 — a reading of 700 is one full step
        # below the expectation and can only be stale/foreign
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 1100, max_dis=1200)
        attrs = {"unit_of_measurement": "W", "max": 6000, "step": 500}
        await _async_set_state(hass, "number.max_discharge", "700", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY) is False

    @pytest.mark.asyncio
    async def test_write_skip_tolerates_quantized_echo_but_retries_wrong_value(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """W1(c): the write-skip check shares the probe's step-aware comparison —
        a quantized echo does not re-issue the same write every cycle (churn),
        while a genuinely wrong reading still retries."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 1100, max_dis=1200)
        attrs = {"unit_of_measurement": "W", "max": 6000, "step": 500}
        # the device quantized the earlier non-aligned 1200 write to 1000 (echo)
        await _async_set_state(hass, "number.max_discharge", "1000", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)
        writes = [
            c
            for c in recorded_service_calls
            if c[1] == "set_value" and c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"
        ]
        assert writes == []  # echo accepted: no write/re-quantize churn

        # a genuinely wrong reading (>= one step away) must re-issue the write.
        # X9: 700 is exactly one step below the non-aligned expected 1200, so
        # the plain boundary-reject is pinned independently of the zero rule.
        await _async_set_state(hass, "number.max_discharge", "700", attrs)
        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)
        writes = [
            c[2].get("value")
            for c in recorded_service_calls
            if c[1] == "set_value" and c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"
        ]
        assert writes and all(v == pytest.approx(1200.0) for v in writes)

    @pytest.mark.asyncio
    async def test_full_step_divergence_in_snap_direction_warns(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls, caplog
    ):
        """W2: a real snap moves the landed value strictly LESS than one step, so a
        full-step divergence in the snap direction is an external bound — warn."""
        # floor 500 is step-aligned (ceil is a no-op); the +500 comes from the
        # entity min 1000, not from quantization — it must be surfaced
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 500)
        attrs = {"unit_of_measurement": "W", "min": 1000, "max": 6000, "step": 500}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        with caplog.at_level(logging.WARNING):
            await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        assert "above the requested" in caplog.text

    @pytest.mark.asyncio
    async def test_persistent_divergence_warns_once_across_confirmed_probes(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls, caplog
    ):
        """W3(a): a confirmed probe keeps the latch entries that still describe the
        entity's current landing — a persistent divergence warns once, not once
        per command/probe cycle."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 0)
        # entity pinned at 1000: every green-only write diverges to 1000
        attrs = {"unit_of_measurement": "W", "min": 1000, "max": 1000}
        await _async_set_state(hass, "number.max_discharge", "1000", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        with caplog.at_level(logging.WARNING):
            await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)
            # the probe confirms (expected landed value is the pinned 1000) —
            # the still-current divergence must stay latched
            assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY) is True
            await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        assert caplog.text.count("above the requested") == 1

    @pytest.mark.asyncio
    async def test_divergence_recurring_after_resolution_warns_again(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls, caplog
    ):
        """W3/V5: once the entity confirms at a DIFFERENT landing the old
        divergence is resolved — a later recurrence warns again."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 0)
        attrs = {"unit_of_measurement": "W", "min": 1000, "max": 6000}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        with caplog.at_level(logging.WARNING):
            # green-only floor 0 lands at the entity min 1000 -> warn
            await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)
            # the restore lands cleanly at 5000 and confirms -> divergence resolved
            await _async_set_state(hass, "number.max_discharge", "5000", attrs)
            assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_AND_DISCHARGE) is True
            # the same divergence recurring later must warn again
            await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        assert caplog.text.count("above the requested") == 2

    @pytest.mark.asyncio
    async def test_divergence_dedupe_key_includes_request(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls, caplog
    ):
        """W3(b): two DIFFERENT requests landing on the same value/direction are
        distinct divergences — each warns (the dedupe key includes the request)."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 0)
        attrs = {"unit_of_measurement": "W", "min": 1000, "max": 6000}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        with caplog.at_level(logging.WARNING):
            await battery.set_max_discharging_power(0, snap_up=True)
            await battery.set_max_discharging_power(500, snap_up=True)

        assert caplog.text.count("above the requested 0 W") == 1
        assert caplog.text.count("above the requested 500 W") == 1

    @pytest.mark.asyncio
    async def test_comparison_helper_defensive_branches(
        self, hass, battery_config_entry, battery_home, battery_hass_data
    ):
        """W1 helper guards: absent readings/expectations compare as plain
        equality, and a missing/unavailable entity advertises no step."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        # absent reading vs absent expectation match; absent vs present do not
        assert (
            battery._number_reading_matches("number.max_discharge", None, None, None, battery.max_discharging_power)
            is True
        )
        assert (
            battery._number_reading_matches("number.max_discharge", None, 300, 0.3, battery.max_discharging_power)
            is False
        )
        # no entity at all, or an unavailable one, advertises no step
        assert battery._entity_step(None, battery.max_discharging_power) == (0.0, 0.0)
        await _async_set_state(hass, "number.max_discharge", STATE_UNAVAILABLE, {"unit_of_measurement": "W"})
        assert battery._entity_step("number.max_discharge", battery.max_discharging_power) == (0.0, 0.0)

    @pytest.mark.asyncio
    async def test_probe_zero_reading_never_confirms_nonzero_floor(
        self, hass, battery_config_entry, battery_home, battery_hass_data
    ):
        """X1/U7: on the PROBE path, a zero reading strictly inside the step
        window of a non-zero, non-aligned expected value must NOT confirm —
        that would falsely confirm a zeroed safety floor."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        # expected landed 50 W (entity max 0.05 kW), step_w 100 W: a zero
        # reading is a step-neighbour (|0 - 50| < 100) but must be rejected
        attrs = {"unit_of_measurement": "kW", "max": 0.05, "step": 0.1}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY) is False

    @pytest.mark.asyncio
    async def test_getters_return_none_on_non_finite_reading(
        self, hass, battery_config_entry, battery_home, battery_hass_data
    ):
        """X2: an 'inf' entity state parses to a non-finite float — the getters
        must honour the None-on-unparsable contract, not raise OverflowError."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        await _async_set_state(hass, "number.max_discharge", "inf", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.max_charge", "1e999", {"unit_of_measurement": "W"})

        assert battery.get_max_discharging_power() is None
        assert battery.get_max_charging_power() is None

    @pytest.mark.asyncio
    async def test_echo_confirmed_divergence_stays_latched(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls, caplog
    ):
        """X3/W3: a probe confirmed through the step-echo tolerance (read !=
        expected landed value) must keep the still-current divergence latched —
        warned once, not re-warned every execute/probe cycle."""
        # floor 500 -> entity min 1150 + step 500 ceils to 1500, capped at the
        # configured max 1200 -> landed 1200 (diverges from the 500 request);
        # the quantizing device echoes 1000 (within one step of 1200)
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 500, max_dis=1200)
        attrs = {"unit_of_measurement": "W", "min": 1150, "max": 6000, "step": 500}
        await _async_set_state(hass, "number.max_discharge", "1000", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        with caplog.at_level(logging.WARNING):
            await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)
            # the echo confirms: |1000 - 1200| < step 500 (non-aligned write)
            assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY) is True
            await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        assert caplog.text.count("above the requested") == 1

    @pytest.mark.asyncio
    async def test_divergence_latch_bounded_drop_oldest(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls, caplog
    ):
        """X4: varying requests against a pinned entity must not grow the
        warned latch without bound — oldest entries are evicted at the cap
        (an evicted divergence may warn again; per-distinct-request dedupe
        for live entries is kept)."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 0)
        # entity pinned at 1000: every distinct request diverges to 1000
        attrs = {"unit_of_measurement": "W", "min": 1000, "max": 1000}
        await _async_set_state(hass, "number.max_discharge", "1000", attrs)

        cap = QSBattery._NUMBER_DIVERGENCE_LATCH_MAX
        with caplog.at_level(logging.WARNING):
            for i in range(cap + 5):
                await battery.set_max_discharging_power(float(i), snap_up=True)

        assert len(battery._number_divergence_warned) == cap
        # request 0 was evicted: re-issuing it warns again (bounded, not silent)
        with caplog.at_level(logging.WARNING):
            await battery.set_max_discharging_power(0.0, snap_up=True)
        assert caplog.text.count("above the requested 0 W") == 2

    @pytest.mark.asyncio
    async def test_oversized_step_requires_exact_match(
        self, hass, battery_config_entry, battery_home, battery_hass_data
    ):
        """X5: a corrupt step wider than the configured domain max must not
        widen the echo window arbitrarily — exact matching is required."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 1100, max_dis=1200)
        attrs = {"unit_of_measurement": "W", "max": 6000, "step": 100000}
        await _async_set_state(hass, "number.max_discharge", "1000", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        # |1000 - 1200| is far inside the corrupt 100 kW step window: reject
        assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY) is False

        # a finite kW step whose W conversion overflows to inf is equally oversized
        attrs_inf = {"unit_of_measurement": "kW", "max": 6000, "step": 1e307}
        await _async_set_state(hass, "number.max_discharge", "1000", attrs_inf)
        assert (
            battery._number_reading_matches("number.max_discharge", 1000, 1200, 1200.0, battery.max_discharging_power)
            is False
        )

    @pytest.mark.asyncio
    async def test_large_value_small_step_aligned_write_needs_exact_echo(
        self, hass, battery_config_entry, battery_home, battery_hass_data
    ):
        """X6: alignment must be judged in the value domain — a large aligned
        write with a tiny step must NOT be demoted to the non-aligned
        tolerance window by fp noise in the ratio."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        attrs = {"unit_of_measurement": "W", "step": 0.01}
        await _async_set_state(hass, "number.max_discharge", "1", attrs)
        # 1234567890.12 is exactly 123456789012 steps of 0.01; the ratio-space
        # check misreads it as non-aligned (fp error ~1.5e-5 > 1e-6) and lets a
        # near-miss reading confirm — it must require an exact echo instead
        assert (
            battery._number_reading_matches(
                "number.max_discharge", 1234567890.115, 1234567890.12, 1234567890.12, battery.max_discharging_power
            )
            is False
        )

    @pytest.mark.asyncio
    async def test_corrupt_oversized_step_does_not_suppress_divergence_warning(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls, caplog
    ):
        """Y1: a corrupt oversized step must not silence the divergence warning
        (snap_step_w would be huge/inf, making `delta >= snap_step_w` eternally
        false) — treat the step as absent, so the entity-min divergence warns
        and the write is not inflated by a garbage snap."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 0)
        # corrupt 100 kW step; the entity min forces landing 1000 W above the request 0
        attrs = {"unit_of_measurement": "W", "min": 1000, "step": 100000}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        with caplog.at_level(logging.WARNING):
            await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)
        assert caplog.text.count("above the requested") == 1

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"]
        # step treated as absent: the entity min lands raw (no garbage snap to the max)
        assert writes and all(v == pytest.approx(1000.0) for v in writes)

        # a finite kW step whose W conversion overflows to inf is equally corrupt
        attrs_inf = {"unit_of_measurement": "kW", "min": 2.0, "step": 1e307}
        await _async_set_state(hass, "number.max_discharge", "0", attrs_inf)
        with caplog.at_level(logging.WARNING):
            await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)
        assert caplog.text.count("above the requested") == 2

    @pytest.mark.asyncio
    async def test_denormal_tiny_step_treated_as_absent(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """Y2: a denormal-tiny corrupt step (write/step overflows to inf, then
        ceil/round would raise OverflowError) is treated as absent — raw
        passthrough write, exact-match probe, no raise."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        attrs = {"unit_of_measurement": "W", "step": 1e-320}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"]
        assert writes and all(v == pytest.approx(300.0) for v in writes)

        # exact-match probe: the tolerance window is NOT widened by the corrupt step
        await _async_set_state(hass, "number.max_discharge", "300", attrs)
        assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY) is True
        assert (
            battery._number_reading_matches("number.max_discharge", 299.5, 300, 300.0, battery.max_discharging_power)
            is False
        )

    @pytest.mark.asyncio
    async def test_corrupt_huge_entity_min_does_not_crash_snap_or_match(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls, caplog
    ):
        """Y2: even a SANE-looking step can overflow `value / step` when a
        corrupt entity min inflates the value — the non-finite ratio skips the
        snap and fails the alignment match instead of raising OverflowError."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        # 1e308 / 1e-6 == inf; the entity min is HA's hard bound, so it wins
        attrs = {"unit_of_measurement": "W", "min": 1e308, "step": 1e-6}
        await _async_set_state(hass, "number.max_discharge", "250", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        with caplog.at_level(logging.WARNING):
            await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)
        assert "above the requested" in caplog.text

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"]
        assert writes and all(v == pytest.approx(1e308) for v in writes)

    @pytest.mark.asyncio
    async def test_corrupt_huge_kw_entity_min_does_not_crash_landed_conversion(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """Z1: a corrupt-but-finite kW entity min (1e306 kW) survives
        coerce_finite_float and wins the hard min re-clamp, then the W
        conversion of the write overflows to inf — the landed EXPECTATION
        must fall back to the domain-clamped request instead of raising
        OverflowError in int(round(inf))."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        attrs = {"unit_of_measurement": "kW", "min": 1e306}
        await _async_set_state(hass, "number.max_discharge", "0.3", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        # neither the write nor the probe may raise
        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)
        # the 0.3 kW reading (300 W) matches the fallen-back landed expectation
        assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY) is True

        # the write keeps the entity's hard min (HA validates min/max) while
        # the landed expectation falls back to the domain-clamped request
        write_value, landed_w = battery._discharge_number_target(300.0, snap_up=True, warn=False)
        assert write_value == pytest.approx(1e306)
        assert landed_w == 300

    @pytest.mark.asyncio
    async def test_latch_clear_with_none_expected_is_a_no_op(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """Z2: clearing with expected=None (no landed value confirmed) must
        not wipe the entity's latch — that would re-arm warnings for
        still-current divergences."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 300)
        attrs = {"unit_of_measurement": "W", "min": 1000}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)

        # the entity min forces landing 1000 W above the 300 W request: latched
        await battery.set_max_discharging_power(300.0, snap_up=True)
        assert len(battery._number_divergence_warned) == 1

        battery._clear_number_divergence_latch("number.max_discharge", None)
        assert len(battery._number_divergence_warned) == 1

    @pytest.mark.asyncio
    async def test_shared_entity_discharge_leg_uses_discharge_domain_max_for_step_sanity(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """Z3: with the SAME number entity backing both legs, the discharge
        leg's step sanity bound is the DISCHARGE domain max — an entity step
        between the two maxima must not widen the discharge echo window."""
        battery = QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_CHARGE_DISCHARGE_SENSOR: "sensor.battery_power",
                CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER: "number.max_power",
                CONF_BATTERY_MAX_CHARGE_POWER_NUMBER: "number.max_power",
                CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER: "number.grid_charge",
                CONF_BATTERY_CAPACITY: 10000,
                CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 100,
                CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 5000,
                CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE: 50,
            },
        )
        # a 2000 W step: sane for the 5000 W charge leg, oversized for the
        # 100 W discharge leg — the sanity bound is per-LEG, not per-entity
        attrs = {"unit_of_measurement": "W", "max": 6000, "step": 2000}
        await _async_set_state(hass, "number.max_power", "1500", attrs)

        assert battery._entity_step("number.max_power", battery.max_charging_power) == (2000.0, 2000.0)
        assert battery._entity_step("number.max_power", battery.max_discharging_power) == (0.0, 0.0)

        # 1500 is inside the 2000 W step window around the expected 100 W —
        # the discharge leg must still reject it (step absent under ITS max)
        assert (
            battery._number_reading_matches("number.max_power", 1500, 100, 100.0, battery.max_discharging_power)
            is False
        )

        # the write-skip check shares the comparison: the stale 1500 W reading
        # must NOT be confirmed away — the floor write is re-issued, un-snapped
        # by the (per-leg corrupt) step
        await battery.set_max_discharging_power(50.0, snap_up=True)
        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_power"]
        assert writes and all(v == pytest.approx(50.0) for v in writes)

    @pytest.mark.asyncio
    async def test_step_wider_than_configured_max_never_confirms_above_max(
        self, hass, battery_config_entry, battery_home, battery_hass_data
    ):
        """Y3: when the configured domain max is legitimately smaller than the
        entity's advertised step, exact match is forced — a device that
        up-echoes 50 -> 100 never confirms a reading ABOVE the configured
        hardware max (the safety-correct choice, pinned on purpose)."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 50, max_dis=50)
        attrs = {"unit_of_measurement": "W", "max": 6000, "step": 100}
        # the device quantized the 50 W write up to its 100 W step
        await _async_set_state(hass, "number.max_discharge", "100", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY) is False

    @pytest.mark.asyncio
    async def test_none_unit_of_measurement_treated_as_watts(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
    ):
        """Y6: a present-but-None unit_of_measurement attribute is treated as
        watts (isinstance pre-check) — the step still applies, no crash."""
        battery = self._floored_battery(hass, battery_config_entry, battery_home, 250)
        attrs = {"unit_of_measurement": None, "step": 100}
        await _async_set_state(hass, "number.max_discharge", "0", attrs)
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)

        assert battery._entity_step("number.max_discharge", battery.max_discharging_power) == (100.0, 100.0)

        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        writes = [c[2].get("value") for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge"]
        # the 250 W floor snaps up on the 100 (W) step
        assert writes and all(v == pytest.approx(300.0) for v in writes)

        await _async_set_state(hass, "number.max_discharge", "300", attrs)
        assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_ONLY) is True


class TestQSBatteryExecuteCommand:
    """Test QSBattery execute_command method."""

    @pytest.fixture
    def battery(
        self,
        hass,
        battery_config_entry,
        battery_home,
        battery_hass_data,
    ):
        """Battery instance for execute_command tests."""
        return QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_CHARGE_DISCHARGE_SENSOR: "sensor.battery_power",
                CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER: "number.max_discharge",
                CONF_BATTERY_MAX_CHARGE_POWER_NUMBER: "number.max_charge",
                CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER: "number.grid_charge",
                CONF_BATTERY_CAPACITY: 10000,
                CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
                CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 5000,
            },
        )

    @pytest.mark.asyncio
    async def test_execute_command_success(self, hass, battery):
        """Test successful command execution."""
        await _async_set_state(hass, "number.max_discharge", "5000")
        await _async_set_state(hass, "number.max_charge", "5000")
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)
        time = datetime.now(pytz.UTC)

        result = await battery.execute_command(time, CMD_ON)

        assert result is False

    @pytest.mark.asyncio
    async def test_execute_command_green_charge_only(self, hass, battery, recorded_service_calls):
        """Test execute_command with green charge only."""
        await _async_set_state(hass, "number.max_discharge", "5000")
        await _async_set_state(hass, "number.max_charge", "5000")
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)
        time = datetime.now(pytz.UTC)

        result = await battery.execute_command(time, CMD_GREEN_CHARGE_ONLY)

        assert result is False
        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        assert any(c[2].get("value") == 0 for c in calls if c[2].get(ATTR_ENTITY_ID) == "number.max_discharge")

    @pytest.mark.asyncio
    async def test_execute_command_force_charge(self, hass, battery, recorded_service_calls):
        """Test execute_command with force charge."""
        await _async_set_state(hass, "number.max_discharge", "5000")
        await _async_set_state(hass, "number.max_charge", "5000")
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)
        time = datetime.now(pytz.UTC)
        command = copy_command(CMD_FORCE_CHARGE, power_consign=3000)

        result = await battery.execute_command(time, command)

        assert result is False
        writes = [c[2] for c in recorded_service_calls if c[1] == "set_value"]
        grid_writes = [w["value"] for w in writes if w.get(ATTR_ENTITY_ID) == "number.grid_charge"]
        assert grid_writes == [3000]
        # the grid-charge power is written last (floor and max charge first)
        assert writes[-1][ATTR_ENTITY_ID] == "number.grid_charge"


class TestQSBatteryProbeIfCommandSet:
    """Test QSBattery probe_if_command_set method."""

    @pytest.fixture
    def battery(
        self,
        hass,
        battery_config_entry,
        battery_home,
        battery_hass_data,
    ):
        """Battery instance for probe tests."""
        return QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_CHARGE_DISCHARGE_SENSOR: "sensor.battery_power",
                CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER: "number.max_discharge",
                CONF_BATTERY_MAX_CHARGE_POWER_NUMBER: "number.max_charge",
                CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER: "number.grid_charge",
                CONF_BATTERY_CAPACITY: 10000,
                CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
                CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 5000,
            },
        )

    @pytest.mark.asyncio
    async def test_probe_command_matches(self, hass, battery):
        """Test probe_if_command_set when command matches current state."""
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)
        await _async_set_state(hass, "number.max_discharge", "5000")
        await _async_set_state(hass, "number.max_charge", "5000")
        time = datetime.now(pytz.UTC)

        result = await battery.probe_if_command_set(time, CMD_ON)

        assert result is True

    @pytest.mark.asyncio
    async def test_probe_command_does_not_match(self, hass, battery):
        """Test probe_if_command_set when command doesn't match."""
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)
        await _async_set_state(hass, "number.max_discharge", "5000")
        await _async_set_state(hass, "number.max_charge", "5000")
        time = datetime.now(pytz.UTC)

        result = await battery.probe_if_command_set(time, CMD_GREEN_CHARGE_ONLY)

        assert result is False

    @pytest.mark.asyncio
    async def test_probe_grid_number_unavailable_is_inconclusive(self, hass, battery):
        """QS-491 D2: an unavailable grid-charge number is still owned — the probe cannot confirm."""
        await _async_set_state(hass, "number.grid_charge", STATE_UNAVAILABLE)
        await _async_set_state(hass, "number.max_discharge", "5000")
        await _async_set_state(hass, "number.max_charge", "5000")
        time = datetime.now(pytz.UTC)

        result = await battery.probe_if_command_set(time, CMD_ON)

        assert result is None

    @pytest.mark.asyncio
    async def test_probe_grid_number_unparsable_returns_none(self, hass, battery):
        """A usable grid-charge number whose state is not a number makes the probe inconclusive."""
        await _async_set_state(hass, "number.grid_charge", "not-a-number", GRID_ATTRS)
        await _async_set_state(hass, "number.max_discharge", "5000")
        await _async_set_state(hass, "number.max_charge", "5000")

        assert await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_ON) is None

    @pytest.mark.asyncio
    async def test_probe_discharge_number_unavailable(self, hass, battery):
        """Test probe_if_command_set when discharge number is unavailable."""
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)
        await _async_set_state(hass, "number.max_discharge", STATE_UNKNOWN)
        await _async_set_state(hass, "number.max_charge", "5000")
        time = datetime.now(pytz.UTC)

        result = await battery.probe_if_command_set(time, CMD_ON)

        assert result is None


class TestGridChargeNumber:
    """QS-457 AC-11: the grid-charge power number (D3, D15, D16)."""

    @pytest.fixture
    def battery(self, hass, battery_config_entry, battery_home, battery_hass_data):
        return QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER: "number.max_discharge",
                CONF_BATTERY_MAX_CHARGE_POWER_NUMBER: "number.max_charge",
                CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER: "number.grid_charge",
                CONF_BATTERY_CAPACITY: 10000,
                CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
                CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 5000,
            },
        )

    async def _set_numbers(self, hass, grid="0", grid_attrs=None, discharge="5000"):
        await _async_set_state(hass, "number.max_discharge", discharge, {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", grid, grid_attrs or GRID_ATTRS)

    @pytest.mark.asyncio
    async def test_force_charge_writes_number_and_opens_max_charge(self, hass, battery, recorded_service_calls):
        """CMD_FORCE_CHARGE(3000) writes 3000 W to the number and max_charging_power to max-charge."""
        await _async_set_state(hass, "number.max_discharge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.max_charge", "1000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)
        time = datetime(2024, 1, 1, 22, 0, tzinfo=pytz.UTC)

        await battery.execute_command(time, copy_command(CMD_FORCE_CHARGE, power_consign=3000))

        writes = [(c[2][ATTR_ENTITY_ID], c[2]["value"]) for c in recorded_service_calls if c[1] == "set_value"]
        assert ("number.max_charge", 5000) in writes
        assert writes[-1] == ("number.grid_charge", 3000)
        assert battery.grid_charge_write_age_s(time) == 0.0

    @pytest.mark.asyncio
    async def test_other_commands_write_zero_first(self, hass, battery, recorded_service_calls):
        """Any other command stops a forced charge first (writes 0 before the other numbers)."""
        await _async_set_state(hass, "number.max_discharge", "0", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.max_charge", "1000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.grid_charge", "3000", GRID_ATTRS)

        await battery.execute_command(datetime.now(pytz.UTC), CMD_GREEN_CHARGE_AND_DISCHARGE)

        writes = [(c[2][ATTR_ENTITY_ID], c[2]["value"]) for c in recorded_service_calls if c[1] == "set_value"]
        assert writes[0] == ("number.grid_charge", 0)

    @pytest.mark.asyncio
    async def test_probe_compares_landed_value(self, hass, battery):
        """The probe compares the snapped (landed) grid-charge value; 0 never confirms a charge."""
        attrs = {"unit_of_measurement": "W", "min": 0, "max": 10000, "step": 100}
        command = copy_command(CMD_FORCE_CHARGE, power_consign=3040)
        await self._set_numbers(hass, grid="3000", grid_attrs=attrs, discharge="0")
        assert await battery.probe_if_command_set(datetime.now(pytz.UTC), command) is True
        await self._set_numbers(hass, grid="0", grid_attrs=attrs, discharge="0")
        assert await battery.probe_if_command_set(datetime.now(pytz.UTC), command) is False

    @pytest.mark.asyncio
    async def test_write_skipped_when_already_landed(self, hass, battery, recorded_service_calls):
        """No write when the number already reads the landed value (no write stamp either)."""
        await self._set_numbers(hass, grid="3000")
        await battery.set_grid_charge_power(3000.0)
        assert not [c for c in recorded_service_calls if c[1] == "set_value"]
        assert battery.grid_charge_write_age_s(datetime.now(pytz.UTC)) is None

    @pytest.mark.asyncio
    async def test_write_without_time_uses_now(self, hass, battery, recorded_service_calls):
        """The switch callback passes no time: the write is stamped with now."""
        await self._set_numbers(hass, grid="3000")
        await battery.set_grid_charge_power(0)
        assert battery.grid_charge_write_age_s(datetime.now(pytz.UTC)) < 5.0

    @pytest.mark.asyncio
    async def test_write_none_or_unavailable_is_skipped(self, hass, battery, recorded_service_calls):
        """None power, or an unavailable number, writes nothing."""
        await battery.set_grid_charge_power(None)
        await _async_set_state(hass, "number.grid_charge", STATE_UNAVAILABLE)
        await battery.set_grid_charge_power(1000.0)
        assert not [c for c in recorded_service_calls if c[1] == "set_value"]

    @pytest.mark.asyncio
    async def test_write_exception_is_logged(self, hass, battery, caplog):
        """A failing service call is logged, never raised."""
        from homeassistant.core import ServiceRegistry

        async def raise_error(self, *args, **kwargs):
            raise RuntimeError("boom")

        await self._set_numbers(hass, grid="0")
        with patch.object(ServiceRegistry, "async_call", raise_error):
            await battery.set_grid_charge_power(1000.0)
        assert "error setting grid charge power" in caplog.text

    @pytest.mark.asyncio
    async def test_quantum_from_number_step(self, hass, battery):
        """D15: a 100 W-step number gives a 100 W quantum; a fine step keeps the 50 W constant."""
        await self._set_numbers(hass, grid_attrs={"unit_of_measurement": "W", "min": 0, "step": 100})
        assert battery.grid_charge_quantum_w == 100.0
        await self._set_numbers(hass, grid_attrs={"unit_of_measurement": "W", "min": 0, "step": 1})
        assert battery.grid_charge_quantum_w == 50.0

    @pytest.mark.parametrize("case", ["missing", "invalid", "unavailable"])
    @pytest.mark.asyncio
    async def test_unusable_number_never_written(
        self, hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls, caplog, case
    ):
        """No / invalid (min > 0) / unavailable number: no write, charge_from_grid False.

        The probe ignores a missing or invalid number; an unavailable one is still owned (QS-491 D2): None.
        """
        conf = {
            CONF_NAME: "Test Battery",
            CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER: "number.max_discharge",
            CONF_BATTERY_MAX_CHARGE_POWER_NUMBER: "number.max_charge",
            CONF_BATTERY_CAPACITY: 10000,
            CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
            CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 5000,
        }
        if case != "missing":
            conf[CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER] = "number.grid_charge"
        battery = QSBattery(hass=hass, config_entry=battery_config_entry, home=battery_home, **conf)
        await _async_set_state(hass, "number.max_discharge", "5000", {"unit_of_measurement": "W"})
        await _async_set_state(hass, "number.max_charge", "5000", {"unit_of_measurement": "W"})
        if case == "invalid":
            await _async_set_state(hass, "number.grid_charge", "500", {"unit_of_measurement": "W", "min": 500})
        elif case == "unavailable":
            await _async_set_state(hass, "number.grid_charge", STATE_UNAVAILABLE)

        command = copy_command(CMD_FORCE_CHARGE, power_consign=3000)
        with caplog.at_level(logging.INFO):
            assert battery.charge_from_grid is False
            assert battery.charge_from_grid is False
            await battery.execute_command(datetime.now(pytz.UTC), command)
            probe = await battery.probe_if_command_set(datetime.now(pytz.UTC), CMD_ON)
            assert probe is (None if case == "unavailable" else True)

        assert not [c for c in recorded_service_calls if c[2].get(ATTR_ENTITY_ID) == "number.grid_charge"]
        if case == "invalid":
            assert caplog.text.count("has a min above 0") == 1
        elif case == "unavailable":
            assert caplog.text.count("grid charge suspended") == 1
            # the latch re-arms when the number recovers
            await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)
            assert battery.charge_from_grid is True

    def test_get_grid_charge_power_without_number(self, battery):
        battery.grid_charge_power_number = None
        assert battery.get_grid_charge_power() is None

    @pytest.mark.asyncio
    async def test_get_grid_charge_power_unavailable(self, hass, battery):
        await _async_set_state(hass, "number.grid_charge", STATE_UNAVAILABLE)
        assert battery.get_grid_charge_power() is None

    @pytest.mark.asyncio
    async def test_get_grid_charge_power_non_finite(self, hass, battery):
        await _async_set_state(hass, "number.grid_charge", "inf", GRID_ATTRS)
        assert battery.get_grid_charge_power() is None
        await _async_set_state(hass, "number.grid_charge", "1.5", {"unit_of_measurement": "kW", "min": 0})
        assert battery.get_grid_charge_power() == 1500



def test_legacy_charge_from_grid_switch_ignored(
    hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
):
    """AC-12: a legacy entry with the switch key loads and never calls switch.turn_on/turn_off."""
    battery = QSBattery(
        hass=hass,
        config_entry=battery_config_entry,
        home=battery_home,
        **{
            CONF_NAME: "Legacy Battery",
            CONF_BATTERY_CHARGE_FROM_GRID_SWITCH: "switch.charge_from_grid",
            CONF_BATTERY_CAPACITY: 10000,
        },
    )
    assert battery.grid_charge_power_number is None
    assert not hasattr(battery, "charge_from_grid_switch")
    assert battery.charge_from_grid is False
    assert battery._command_to_values(copy_command(CMD_FORCE_CHARGE, power_consign=1000))["grid_charge_power"] is None


@pytest.mark.asyncio
async def test_legacy_switch_never_driven(
    hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
):
    """AC-12: executing commands on a legacy entry never touches the switch domain."""
    battery = QSBattery(
        hass=hass,
        config_entry=battery_config_entry,
        home=battery_home,
        **{
            CONF_NAME: "Legacy Battery",
            CONF_BATTERY_CHARGE_FROM_GRID_SWITCH: "switch.charge_from_grid",
            CONF_BATTERY_CAPACITY: 10000,
        },
    )
    await battery.execute_command(datetime.now(pytz.UTC), copy_command(CMD_FORCE_CHARGE, power_consign=1000))
    await battery.execute_command(datetime.now(pytz.UTC), CMD_ON)
    assert not [c for c in recorded_service_calls if c[0] == Platform.SWITCH or c[0] == "switch"]


@pytest.mark.parametrize(
    ("number", "switch_on", "expected"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
@pytest.mark.asyncio
async def test_charge_from_grid_requires_number_and_switch(
    hass, battery_config_entry, battery_home, battery_hass_data, number, switch_on, expected
):
    """AC-14 / D9: charge_from_grid = usable number AND switch ON."""
    conf = {CONF_NAME: "Test Battery", CONF_BATTERY_CAPACITY: 10000}
    if number:
        conf[CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER] = "number.grid_charge"
    battery = QSBattery(hass=hass, config_entry=battery_config_entry, home=battery_home, **conf)
    await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)
    battery.qs_battery_grid_charge_off_peak = switch_on
    assert battery.charge_from_grid is expected


def test_asked_change_zero_during_force_charge(hass, battery_config_entry, battery_home, battery_hass_data):
    """AC-17: under CMD_FORCE_CHARGE the chargers never see the forced power as a solar budget."""
    battery = QSBattery(
        hass=hass,
        config_entry=battery_config_entry,
        home=battery_home,
        **{CONF_NAME: "Test Battery", CONF_BATTERY_CAPACITY: 10000},
    )
    battery.current_command = copy_command(CMD_FORCE_CHARGE, power_consign=3000)
    assert battery.get_current_battery_asked_change_for_outside_production_system() == 0.0


class TestQSBatteryPowerManagement:
    """Test QSBattery power management methods."""

    @pytest.fixture
    def battery(
        self,
        hass,
        battery_config_entry,
        battery_home,
        battery_hass_data,
    ):
        """Battery instance with max discharge/charge numbers."""
        return QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER: "number.max_discharge",
                CONF_BATTERY_MAX_CHARGE_POWER_NUMBER: "number.max_charge",
                CONF_BATTERY_CAPACITY: 10000,
                CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
                CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 5000,
            },
        )

    @pytest.mark.asyncio
    async def test_get_max_discharging_power_valid(self, hass, battery):
        """Test get_max_discharging_power with valid numeric state."""
        await _async_set_state(hass, "number.max_discharge", "3000")

        result = battery.get_max_discharging_power()

        assert result == 3000

    @pytest.mark.asyncio
    async def test_get_max_discharging_power_unavailable(self, hass, battery):
        """Test get_max_discharging_power when unavailable."""
        await _async_set_state(hass, "number.max_discharge", STATE_UNAVAILABLE)

        result = battery.get_max_discharging_power()

        assert result is None

    @pytest.mark.asyncio
    async def test_get_max_discharging_power_unknown(self, hass, battery):
        """Test get_max_discharging_power when unknown."""
        await _async_set_state(hass, "number.max_discharge", STATE_UNKNOWN)

        result = battery.get_max_discharging_power()

        assert result is None

    @pytest.mark.asyncio
    async def test_get_max_discharging_power_invalid_string(self, hass, battery):
        """Test get_max_discharging_power with invalid string."""
        await _async_set_state(hass, "number.max_discharge", "not_a_number")

        result = battery.get_max_discharging_power()

        assert result is None

    def test_get_max_discharging_power_no_entity(self, battery):
        """Test get_max_discharging_power when entity not configured."""
        battery.max_discharge_number = None

        result = battery.get_max_discharging_power()

        assert result is None

    @pytest.mark.asyncio
    async def test_get_max_charging_power_valid(self, hass, battery):
        """Test get_max_charging_power with valid numeric state."""
        await _async_set_state(hass, "number.max_charge", "4000")

        result = battery.get_max_charging_power()

        assert result == 4000

    @pytest.mark.asyncio
    async def test_get_max_charging_power_unavailable(self, hass, battery):
        """Test get_max_charging_power when unavailable."""
        await _async_set_state(hass, "number.max_charge", STATE_UNAVAILABLE)

        result = battery.get_max_charging_power()

        assert result is None

    @pytest.mark.asyncio
    async def test_get_max_charging_power_invalid(self, hass, battery):
        """Test get_max_charging_power with invalid value."""
        await _async_set_state(hass, "number.max_charge", "invalid")

        result = battery.get_max_charging_power()

        assert result is None

    @pytest.mark.asyncio
    async def test_set_max_discharging_power(self, hass, battery, recorded_service_calls):
        """Test setting max discharging power."""
        await _async_set_state(hass, "number.max_discharge", "5000")

        await battery.set_max_discharging_power(3000)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        assert len(calls) == 1
        assert calls[0][2]["value"] == 3000

    @pytest.mark.asyncio
    async def test_set_max_discharging_power_no_change(self, hass, battery, recorded_service_calls):
        """Test set_max_discharging_power when value already set."""
        await _async_set_state(hass, "number.max_discharge", "3000")

        await battery.set_max_discharging_power(3000)

        assert len(recorded_service_calls) == 0

    @pytest.mark.asyncio
    async def test_set_max_discharging_power_clamped_max(self, hass, battery, recorded_service_calls):
        """Test set_max_discharging_power clamped to max."""
        await _async_set_state(hass, "number.max_discharge", "0")

        await battery.set_max_discharging_power(10000)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        assert len(calls) == 1
        assert calls[0][2]["value"] == 5000

    @pytest.mark.asyncio
    async def test_set_max_charging_power(self, hass, battery, recorded_service_calls):
        """Test setting max charging power."""
        await _async_set_state(hass, "number.max_charge", "5000")

        await battery.set_max_charging_power(4000)

        calls = [c for c in recorded_service_calls if c[1] == "set_value"]
        assert len(calls) == 1
        assert calls[0][2]["value"] == 4000

    @pytest.mark.asyncio
    async def test_set_max_power_none_entity(self, battery, recorded_service_calls):
        """Test set_max_*_power with None entity."""
        battery.max_discharge_number = None

        await battery.set_max_discharging_power(3000)

        assert len(recorded_service_calls) == 0

    @pytest.mark.asyncio
    async def test_set_max_power_none_value(self, battery, recorded_service_calls):
        """Test set_max_*_power with None value."""
        await battery.set_max_discharging_power(None)

        assert len(recorded_service_calls) == 0


class TestQSBatteryDCCoupled:
    """Test QSBattery DC coupled behavior."""

    def test_dc_coupled_no_command(
        self,
        hass,
        battery_config_entry,
        battery_home,
        battery_hass_data,
    ):
        """Test get_current_battery_asked_change_for_outside_production_system with no command."""
        battery = QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_IS_DC_COUPLED: True,
                CONF_BATTERY_CAPACITY: 10000,
            },
        )
        battery.current_command = None

        result = battery.get_current_battery_asked_change_for_outside_production_system()

        assert result == 0.0

    def test_dc_coupled_zero_consign(
        self,
        hass,
        battery_config_entry,
        battery_home,
        battery_hass_data,
    ):
        """Test get_current_battery_asked_change_for_outside_production_system with zero consign."""
        battery = QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_IS_DC_COUPLED: True,
                CONF_BATTERY_CAPACITY: 10000,
            },
        )
        battery.current_command = LoadCommand(command="on", power_consign=0.0)

        result = battery.get_current_battery_asked_change_for_outside_production_system()

        assert result == 0.0

    def test_not_dc_coupled(
        self,
        hass,
        battery_config_entry,
        battery_home,
        battery_hass_data,
    ):
        """Test get_current_battery_asked_change_for_outside_production_system when not DC coupled."""
        battery = QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_IS_DC_COUPLED: False,
                CONF_BATTERY_CAPACITY: 10000,
            },
        )
        battery.current_command = LoadCommand(command="on", power_consign=3000.0)

        result = battery.get_current_battery_asked_change_for_outside_production_system()

        assert result == 3000.0

    def test_dc_coupled_with_clamp(
        self,
        hass,
        battery_config_entry,
        battery_home,
        battery_hass_data,
    ):
        """Test DC coupled with inverter clamp."""
        battery_home.get_current_over_clamp_production_power = MagicMock(return_value=500.0)
        battery = QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_IS_DC_COUPLED: True,
                CONF_BATTERY_CAPACITY: 10000,
            },
        )
        battery.current_command = LoadCommand(command="on", power_consign=3000.0)

        result = battery.get_current_battery_asked_change_for_outside_production_system()

        assert result == 2500.0

    def test_dc_coupled_negative_consign(
        self,
        hass,
        battery_config_entry,
        battery_home,
        battery_hass_data,
    ):
        """Test DC coupled with negative power consign (discharge)."""
        battery = QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_IS_DC_COUPLED: True,
                CONF_BATTERY_CAPACITY: 10000,
            },
        )
        battery.current_command = LoadCommand(command="on", power_consign=-2000.0)

        result = battery.get_current_battery_asked_change_for_outside_production_system()

        assert result == -2000.0


class TestQSBatteryDischarge:
    """Test QSBattery discharge capability methods."""

    @pytest.fixture
    def battery(
        self,
        hass,
        battery_config_entry,
        battery_home,
        battery_hass_data,
    ):
        """Battery instance for discharge tests."""
        return QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER: "number.max_discharge",
                CONF_BATTERY_CHARGE_PERCENT_SENSOR: "sensor.battery_soc",
                CONF_BATTERY_CAPACITY: 10000,
                CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
            },
        )

    @pytest.mark.asyncio
    async def test_battery_can_discharge_true(self, hass, battery):
        """Test battery_can_discharge returns True when discharge possible."""
        battery.get_sensor_latest_possible_valid_value = MagicMock(return_value=50.0)
        await _async_set_state(hass, "number.max_discharge", "5000")

        result = battery.battery_can_discharge()

        assert result is True

    @pytest.mark.asyncio
    async def test_battery_can_discharge_false_zero_power(self, hass, battery):
        """Test battery_can_discharge returns False when max discharge is 0."""
        battery.get_sensor_latest_possible_valid_value = MagicMock(return_value=50.0)
        await _async_set_state(hass, "number.max_discharge", "0")

        result = battery.battery_can_discharge()

        assert result is False

    @pytest.mark.asyncio
    async def test_battery_can_discharge_empty(self, hass, battery):
        """Test battery_can_discharge when battery is empty."""
        battery.get_sensor_latest_possible_valid_value = MagicMock(return_value=0.0)
        await _async_set_state(hass, "number.max_discharge", "5000")

        result = battery.battery_can_discharge()

        assert result is False

    @pytest.mark.asyncio
    async def test_battery_get_current_possible_max_discharge_power(self, hass, battery):
        """Test battery_get_current_possible_max_discharge_power."""
        battery.get_sensor_latest_possible_valid_value = MagicMock(return_value=50.0)
        await _async_set_state(hass, "number.max_discharge", "3000")

        result = battery.battery_get_current_possible_max_discharge_power()

        assert result == 3000

    def test_battery_get_current_possible_max_discharge_unknown_charge(self, battery):
        """Test battery_get_current_possible_max_discharge_power with unknown charge."""
        battery.get_sensor_latest_possible_valid_value = MagicMock(return_value=None)

        result = battery.battery_get_current_possible_max_discharge_power()

        assert result == 5000


class TestQSBatteryProbeChargeNumberNone:
    """Test probe_if_command_set returns None when get_max_charging_power() is None."""

    @pytest.fixture
    def battery(
        self,
        hass,
        battery_config_entry,
        battery_home,
        battery_hass_data,
    ):
        """Battery with all entities configured."""
        return QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_CHARGE_DISCHARGE_SENSOR: "sensor.battery_power",
                CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER: "number.max_discharge",
                CONF_BATTERY_MAX_CHARGE_POWER_NUMBER: "number.max_charge",
                CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER: "number.grid_charge",
                CONF_BATTERY_CAPACITY: 10000,
                CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
                CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 5000,
            },
        )

    @pytest.mark.asyncio
    async def test_probe_returns_none_when_charge_number_unavailable(self, hass, battery):
        """Lines 101-103: probe returns None when max_charging_power state is unavailable."""
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)
        await _async_set_state(hass, "number.max_discharge", "5000")
        await _async_set_state(hass, "number.max_charge", STATE_UNAVAILABLE)
        time = datetime.now(pytz.UTC)

        result = await battery.probe_if_command_set(time, CMD_ON)

        assert result is None

    @pytest.mark.asyncio
    async def test_probe_returns_none_when_charge_number_unknown(self, hass, battery):
        """Lines 101-103: probe returns None when max_charging_power state is unknown."""
        await _async_set_state(hass, "number.grid_charge", "0", GRID_ATTRS)
        await _async_set_state(hass, "number.max_discharge", "5000")
        await _async_set_state(hass, "number.max_charge", STATE_UNKNOWN)
        time = datetime.now(pytz.UTC)

        result = await battery.probe_if_command_set(time, CMD_ON)

        assert result is None


class TestQSBatterySetMaxChargingPowerEdge:
    """Test set_max_charging_power no-op and exception paths."""

    @pytest.fixture
    def battery(
        self,
        hass,
        battery_config_entry,
        battery_home,
        battery_hass_data,
    ):
        """Battery with max charge number configured."""
        return QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_MAX_CHARGE_POWER_NUMBER: "number.max_charge",
                CONF_BATTERY_CAPACITY: 10000,
                CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
                CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 5000,
            },
        )

    @pytest.mark.asyncio
    async def test_set_max_charging_power_no_op_same_value(self, hass, battery, recorded_service_calls):
        """Line 231/241: set_max_charging_power is a no-op when value equals current."""
        await _async_set_state(hass, "number.max_charge", "4000")

        await battery.set_max_charging_power(4000)

        assert len(recorded_service_calls) == 0

    @pytest.mark.asyncio
    async def test_set_max_charging_power_no_arg_returns_early(self, hass, battery, recorded_service_calls):
        """Line 231: set_max_charging_power() with no argument (power=None) returns early."""
        await _async_set_state(hass, "number.max_charge", "4000")

        await battery.set_max_charging_power()

        assert len(recorded_service_calls) == 0

    @pytest.mark.asyncio
    async def test_set_max_charging_power_exception_caught(self, hass, battery):
        """Lines 253-254: set_max_charging_power catches exception from service call."""
        from homeassistant.core import ServiceRegistry

        await _async_set_state(hass, "number.max_charge", "5000")

        async def raise_error(*args, **kwargs):
            raise RuntimeError("Service fail")

        with patch.object(ServiceRegistry, "async_call", raise_error):
            await battery.set_max_charging_power(3000)

    @pytest.mark.asyncio
    async def test_get_max_charging_power_bad_float(self, hass, battery):
        """Lines 220-223: get_max_charging_power returns None on unparseable state."""
        await _async_set_state(hass, "number.max_charge", "not_a_number")

        result = battery.get_max_charging_power()

        assert result is None

    @pytest.mark.asyncio
    async def test_set_max_discharging_power_exception_caught(
        self, hass, battery_config_entry, battery_home, battery_hass_data
    ):
        """Lines 171-172: set_max_discharging_power catches exception from service call."""
        from homeassistant.core import ServiceRegistry

        battery = QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER: "number.max_discharge",
                CONF_BATTERY_CAPACITY: 10000,
                CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
                CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 5000,
            },
        )
        await _async_set_state(hass, "number.max_discharge", "5000")

        async def raise_error(*args, **kwargs):
            raise RuntimeError("Service fail")

        with patch.object(ServiceRegistry, "async_call", raise_error):
            await battery.set_max_discharging_power(3000)


class TestQSBatteryPlatforms:
    """Test QSBattery get_platforms method."""

    def test_get_platforms(
        self,
        hass,
        battery_config_entry,
        battery_home,
        battery_hass_data,
    ):
        """Test get_platforms returns expected platforms."""
        battery = QSBattery(
            hass=hass,
            config_entry=battery_config_entry,
            home=battery_home,
            **{
                CONF_NAME: "Test Battery",
                CONF_BATTERY_CAPACITY: 10000,
            },
        )

        platforms = battery.get_platforms()

        assert Platform.SENSOR in platforms
        assert Platform.SWITCH in platforms


def _grid_battery(hass, battery_config_entry, battery_home, **extra):
    return QSBattery(
        hass=hass,
        config_entry=battery_config_entry,
        home=battery_home,
        **{
            CONF_NAME: "Test Battery",
            CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER: "number.grid_charge",
            CONF_BATTERY_CAPACITY: 10000,
            CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 5000,
            **extra,
        },
    )


def _grid_writes(recorded_service_calls):
    return [c[2]["value"] for c in recorded_service_calls if c[2].get(ATTR_ENTITY_ID) == "number.grid_charge"]


_T0 = datetime(2024, 1, 1, 22, 0, tzinfo=pytz.UTC)
_STOP_ONLY_ATTRS = {"unit_of_measurement": "W", "min": 0, "max": 20}
_LIMIT_NUMBERS = {
    CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER: "number.max_discharge",
    CONF_BATTERY_MAX_CHARGE_POWER_NUMBER: "number.max_charge",
    CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
}


def _s(seconds: float) -> datetime:
    return _T0 + timedelta(seconds=seconds)


def _forced(power: float = 8000.0) -> LoadCommand:
    return copy_command(CMD_FORCE_CHARGE, power_consign=power)


async def _grid_reads(hass, value: str, attrs: dict | None = None) -> None:
    await _async_set_state(hass, "number.grid_charge", value, attrs or GRID_ATTRS)


async def _limits_read(hass, discharge: str, charge: str = "5000") -> None:
    await _async_set_state(hass, "number.max_discharge", discharge, {"unit_of_measurement": "W"})
    await _async_set_state(hass, "number.max_charge", charge, {"unit_of_measurement": "W"})


@pytest.mark.parametrize(
    "attrs",
    [
        {"unit_of_measurement": "W", "min": 0, "max": 0},
        {"unit_of_measurement": "kW", "min": 0, "max": 0.01},
    ],
)
@pytest.mark.asyncio
async def test_number_with_max_below_quantum_is_invalid(
    hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls, caplog, attrs
):
    """F-021 / QS-491 D6 (AC-10): a stop-only number never runs a charge, takes 0, logs one error."""
    battery = _grid_battery(hass, battery_config_entry, battery_home)
    await _async_set_state(hass, "number.grid_charge", "0", attrs)
    with caplog.at_level(logging.ERROR):
        assert battery.charge_from_grid is False
        assert battery.charge_from_grid is False
    assert caplog.text.count("grid charge disabled") == 1
    # never written with a charge, 0 asserted even under a force charge
    assert battery._command_to_values(_forced(3000.0))["grid_charge_power"] == 0.0
    await battery.set_grid_charge_power(1000.0, _T0)
    assert _grid_writes(recorded_service_calls) == []


@pytest.mark.asyncio
async def test_low_max_number_still_accepts_the_stop(
    hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
):
    """F-031 / QS-491 D6: a number whose max dropped mid-charge is stopped through the pipeline.

    The stale plan re-issues the confirmed force charge: `launch_command` short-circuits, and the
    re-check (D4) catches the charge still shown, then the re-launch writes 0.
    """
    battery = _grid_battery(hass, battery_config_entry, battery_home)
    battery.current_command = _forced(3000.0)
    # the integration lowered max while a forced charge was still running
    await _grid_reads(hass, "3000", _STOP_ONLY_ATTRS)
    assert battery.charge_from_grid is False

    await battery.launch_command(_T0, _forced(3000.0), ctxt="stale plan")
    assert _grid_writes(recorded_service_calls) == []

    assert await battery.is_current_command_still_set(_T0) is False
    await battery.launch_command(_T0, battery.current_command, recheck=True)
    assert _grid_writes(recorded_service_calls) == [0]

    await _grid_reads(hass, "0", _STOP_ONLY_ATTRS)
    await battery.check_and_relaunch_command(_s(31))
    assert battery.current_command == _forced(3000.0)
    assert battery.running_command is None


@pytest.mark.asyncio
async def test_min_above_zero_number_never_written(
    hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls, caplog
):
    """D16 / QS-491 D6 (AC-10): a number with min > 0 cannot stop a charge — never written, one error log."""
    battery = _grid_battery(hass, battery_config_entry, battery_home)
    await _async_set_state(hass, "number.grid_charge", "3000", {"unit_of_measurement": "W", "min": 100})
    with caplog.at_level(logging.ERROR):
        await battery.set_grid_charge_power(0)
        await battery.execute_command(_T0, CMD_ON)
        await battery.execute_command(_T0, _forced(3000.0))
    assert _grid_writes(recorded_service_calls) == []
    assert battery._command_to_values(CMD_ON)["grid_charge_power"] is None
    assert caplog.text.count("has a min above 0") == 1


@pytest.mark.parametrize("echo", ["arrived", "late"])
@pytest.mark.asyncio
async def test_switch_off_before_echo_stop_written(
    hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls, echo
):
    """QS-491 AC-1 (F-030): switch OFF before the force charge echoed — 0 is written, never skipped.

    Run without the limit numbers: only the grid-charge number decides the probe.
    """
    battery = _grid_battery(hass, battery_config_entry, battery_home, **{CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 10000})
    green = copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE)
    await _grid_reads(hass, "0")

    await battery.launch_command(_T0, _forced(), ctxt="slot 0")
    assert _grid_writes(recorded_service_calls) == [8000]

    battery.qs_battery_grid_charge_off_peak = False
    await battery.launch_command(_s(3), green, ctxt="re-solve after switch OFF")
    assert battery._stacked_command == green

    # still inside the grace: the stale 0 neither confirms nor skips anything
    await battery.check_and_relaunch_command(_s(7))
    await battery.check_and_relaunch_command(_s(28))
    assert battery.current_command is None
    assert _grid_writes(recorded_service_calls) == [8000]

    if echo == "arrived":
        await _grid_reads(hass, "8000")
        await battery.check_and_relaunch_command(_s(35))
        assert battery.running_command == _forced()
        # first relaunch rung: the force charge is re-executed, now asserting 0
        await battery.check_and_relaunch_command(_s(56))
        assert _grid_writes(recorded_service_calls) == [8000, 0]
        await _grid_reads(hass, "0")
        await battery.check_and_relaunch_command(_s(91))
        assert battery.prev_command == _forced()
        assert battery.current_command == green
        assert battery.running_command is None
        assert battery._stacked_command is None
        return

    # echo slower than the grace: the trusted 0 acks the force charge, then the stop
    await battery.check_and_relaunch_command(_s(35))
    assert battery.current_command == green
    assert battery.running_command is None
    # the late 8000 echo is caught by the re-check, and 0 written
    await _grid_reads(hass, "8000")
    assert await battery.is_current_command_still_set(_s(56)) is False
    await battery.launch_command(_s(56), battery.current_command, recheck=True)
    assert _grid_writes(recorded_service_calls) == [8000, 0]
    await _grid_reads(hass, "0")
    await battery.check_and_relaunch_command(_s(91))
    assert battery.current_command == green
    assert battery.running_command is None


@pytest.mark.asyncio
async def test_stop_number_unavailable_no_limit_numbers(
    hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
):
    """QS-491 AC-2: number unavailable at stop time, no limit numbers — the give-up path."""
    battery = _grid_battery(hass, battery_config_entry, battery_home)
    green = copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE)
    battery.current_command = _forced(3000.0)
    await _async_set_state(hass, "number.grid_charge", STATE_UNAVAILABLE)

    await battery.launch_command(_T0, green, ctxt="stop")
    assert battery.running_command == green
    for k in range(1, 11):
        await battery.check_and_relaunch_command(_s(5 * k))
    # the invalid-probe give-up clears the confirmed command
    assert battery.running_command is None
    assert battery.current_command is None
    assert _grid_writes(recorded_service_calls) == []

    # the number comes back still charging; the next solve launches the stop again
    await _grid_reads(hass, "3000")
    await battery.launch_command(_s(60), green, ctxt="next solve")
    assert _grid_writes(recorded_service_calls) == [0]
    await _grid_reads(hass, "0")
    await battery.check_and_relaunch_command(_s(91))
    assert battery.current_command == green


@pytest.mark.asyncio
async def test_stop_number_unavailable_with_limit_numbers(
    hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
):
    """QS-491 AC-3: number unavailable at stop time, with the limit numbers — the relaunch path."""
    battery = _grid_battery(hass, battery_config_entry, battery_home, **_LIMIT_NUMBERS)
    green = copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE)
    battery.current_command = _forced(3000.0)
    await _limits_read(hass, discharge="0")
    await _async_set_state(hass, "number.grid_charge", STATE_UNAVAILABLE)

    await battery.launch_command(_T0, green, ctxt="stop")
    # the limits are written, the grid number cannot be: not acked
    assert _grid_writes(recorded_service_calls) == []
    await _limits_read(hass, discharge="5000")
    assert battery.running_command == green

    # the number comes back still charging, before the give-up
    await _grid_reads(hass, "3000")
    await battery.check_and_relaunch_command(_s(20))
    assert battery.running_command == green
    # first relaunch rung writes 0
    await battery.check_and_relaunch_command(_s(51))
    assert _grid_writes(recorded_service_calls) == [0]
    await _grid_reads(hass, "0")
    await battery.check_and_relaunch_command(_s(82))
    assert battery.current_command == green
    assert battery.running_command is None


@pytest.mark.asyncio
async def test_switch_off_with_charge_shown(
    hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
):
    """QS-491 AC-4: switch OFF while the number shows the charge — 0 written first, acked on a trusted 0."""
    battery = _grid_battery(hass, battery_config_entry, battery_home, **_LIMIT_NUMBERS)
    green = copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE)
    await _limits_read(hass, discharge="0")
    await _grid_reads(hass, "0")

    await battery.launch_command(_T0, _forced(3000.0), ctxt="slot 0")
    await _grid_reads(hass, "3000")
    await battery.check_and_relaunch_command(_s(31))
    assert battery.current_command == _forced(3000.0)

    battery.qs_battery_grid_charge_off_peak = False
    recorded_service_calls.clear()
    await battery.launch_command(_s(40), green, ctxt="re-solve after switch OFF")
    writes = [(c[2][ATTR_ENTITY_ID], c[2]["value"]) for c in recorded_service_calls if c[1] == "set_value"]
    assert writes[0] == ("number.grid_charge", 0)

    await _grid_reads(hass, "0")
    await _limits_read(hass, discharge="5000")
    await battery.check_and_relaunch_command(_s(71))
    assert battery.current_command == green


@pytest.mark.parametrize("command_kind", ["force", "green"])
@pytest.mark.parametrize("switch_on", [True, False])
@pytest.mark.parametrize("status", ["missing", "invalid", "stop_only", "ok", "unusable"])
@pytest.mark.asyncio
async def test_command_to_values_grid_ownership(
    hass, battery_config_entry, battery_home, battery_hass_data, status, switch_on, command_kind
):
    """QS-491 AC-5 (D1 / D2): the grid value every battery command asserts."""
    extra = {} if status != "missing" else {CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER: None}
    battery = _grid_battery(hass, battery_config_entry, battery_home, **extra)
    if status == "invalid":
        await _grid_reads(hass, "0", {"unit_of_measurement": "W", "min": 100})
    elif status == "stop_only":
        await _grid_reads(hass, "0", _STOP_ONLY_ATTRS)
    elif status == "ok":
        await _grid_reads(hass, "0")
    elif status == "unusable":
        await _async_set_state(hass, "number.grid_charge", STATE_UNAVAILABLE)
    battery.qs_battery_grid_charge_off_peak = switch_on
    command = _forced(3000.0) if command_kind == "force" else copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE)

    grid = battery._command_to_values(command)["grid_charge_power"]

    if status in ("missing", "invalid"):
        assert grid is None
    elif status in ("ok", "unusable") and switch_on and command_kind == "force":
        assert grid == 3000.0
    else:
        assert grid == 0.0


@pytest.mark.asyncio
async def test_force_charge_on_unavailable_number_not_acked(
    hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
):
    """QS-491 AC-5 / D2: a force charge launched while the number is unavailable is not acked."""
    battery = _grid_battery(hass, battery_config_entry, battery_home, **_LIMIT_NUMBERS)
    await _limits_read(hass, discharge="0")
    await _async_set_state(hass, "number.grid_charge", STATE_UNAVAILABLE)

    await battery.launch_command(_T0, _forced(3000.0), ctxt="slot 0")
    await battery.check_and_relaunch_command(_s(10))

    assert battery.current_command is None
    assert battery.running_command == _forced(3000.0)
    assert _grid_writes(recorded_service_calls) == []


@pytest.mark.asyncio
async def test_switch_off_asserts_zero_over_a_manual_value(
    hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls
):
    """QS-491 D1: with the switch OFF every command asserts 0 — a manual value is overwritten."""
    battery = _grid_battery(hass, battery_config_entry, battery_home)
    await _grid_reads(hass, "2000")  # a manual forced charge
    battery.qs_battery_grid_charge_off_peak = False

    assert battery._command_to_values(CMD_ON)["grid_charge_power"] == 0.0
    assert await battery.probe_if_command_set(_T0, CMD_ON) is False
    await battery.execute_command(_T0, CMD_ON)
    assert _grid_writes(recorded_service_calls) == [0]


@pytest.mark.asyncio
async def test_readback_guard(hass, battery_config_entry, battery_home, battery_hass_data, recorded_service_calls):
    """QS-491 AC-6 (D3): a reading younger than 30 s after a write never confirms and never skips a write."""
    battery = _grid_battery(hass, battery_config_entry, battery_home)
    command = _forced(3000.0)
    await _grid_reads(hass, "0")
    assert battery._grid_charge_reading_trusted(_T0) is True

    await battery.set_grid_charge_power(3000.0, _T0)
    assert _grid_writes(recorded_service_calls) == [3000]

    # inside the grace: False whatever the readable value, None when unreadable
    for reading in ("0", "3000"):
        await _grid_reads(hass, reading)
        assert await battery.probe_if_command_set(_s(29), command) is False
    await _async_set_state(hass, "number.grid_charge", STATE_UNAVAILABLE)
    assert await battery.probe_if_command_set(_s(29), command) is None

    # at exactly 30 s and later, the reading is used
    await _grid_reads(hass, "3000")
    assert await battery.probe_if_command_set(_s(30), command) is True
    await _grid_reads(hass, "0")
    assert await battery.probe_if_command_set(_s(45), command) is False

    # a clock stepped back before the last write counts as trusted
    await _grid_reads(hass, "3000")
    assert battery._grid_charge_reading_trusted(_s(-10)) is True
    assert await battery.probe_if_command_set(_s(-10), command) is True

    # an untrusted matching reading does not skip the write; a trusted one does
    await battery.set_grid_charge_power(3000.0, _s(10))
    assert _grid_writes(recorded_service_calls) == [3000, 3000]
    await battery.set_grid_charge_power(3000.0, _s(40))
    assert _grid_writes(recorded_service_calls) == [3000, 3000]

    # with no time, now is used for both the trust check and the stamp
    await battery.set_grid_charge_power(3000.0)
    assert _grid_writes(recorded_service_calls) == [3000, 3000]
    await _grid_reads(hass, "0")
    await battery.set_grid_charge_power(3000.0)
    assert _grid_writes(recorded_service_calls) == [3000, 3000, 3000]
    assert battery.grid_charge_write_age_s(datetime.now(pytz.UTC)) < 5.0
    assert battery._grid_charge_reading_trusted(datetime.now(pytz.UTC)) is False


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        ("missing", True),
        ("match", True),
        ("mismatch", False),
        ("charge_ended", False),
        ("untrusted", True),
        ("unreadable", None),
        ("full_charge_expected", True),
        ("full_stop_expected", False),
        ("unknown_soc", False),
    ],
)
@pytest.mark.asyncio
async def test_probe_if_current_command_still_set(
    hass, battery_config_entry, battery_home, battery_hass_data, case, expected
):
    """QS-491 D4: the re-check hook reads the grid leg only."""
    extra = {CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER: None} if case == "missing" else {}
    battery = _grid_battery(hass, battery_config_entry, battery_home, **_LIMIT_NUMBERS, **extra)
    # a limit number off its value is never re-checked
    await _limits_read(hass, discharge="1234", charge="10")
    command = _forced(3000.0)
    battery.is_value_full = MagicMock(return_value=case.startswith("full"))
    reading = {"mismatch": "1000", "charge_ended": "0", "full_stop_expected": "3000", "unknown_soc": "0"}
    await _grid_reads(hass, reading.get(case, "3000"))
    if case == "untrusted":
        battery._grid_charge_last_write_time = _s(-10)
    elif case == "unreadable":
        await _async_set_state(hass, "number.grid_charge", STATE_UNAVAILABLE)
    elif case == "full_stop_expected":
        battery.qs_battery_grid_charge_off_peak = False
    elif case == "unknown_soc":
        battery.is_value_full = _real_is_value_full(battery)

    assert await battery.probe_if_current_command_still_set(_T0, command) is expected


def _real_is_value_full(battery):
    """The real `is_value_full`, on a battery with no SOC sensor (current_charge None)."""
    assert battery.current_charge is None
    return type(battery).is_value_full.__get__(battery)


@pytest.mark.parametrize(
    ("status", "switch_on", "expected_writes"),
    [
        ("ok", True, [0]),
        ("ok", False, [0]),
        ("stop_only", True, [0]),
        ("unusable", True, []),
        ("missing", True, []),
    ],
)
@pytest.mark.asyncio
async def test_release_grid_charge_on_removal(
    hass,
    battery_config_entry,
    battery_home,
    battery_hass_data,
    recorded_service_calls,
    status,
    switch_on,
    expected_writes,
):
    """F-020 / QS-491 D8: unload writes 0 once on a number ok or stop_only, whatever the switch."""
    extra = {CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER: None} if status == "missing" else {}
    battery = _grid_battery(hass, battery_config_entry, battery_home, **extra)
    if status == "unusable":
        await _async_set_state(hass, "number.grid_charge", STATE_UNAVAILABLE)
    else:
        await _grid_reads(hass, "3000", _STOP_ONLY_ATTRS if status == "stop_only" else None)
    battery.qs_battery_grid_charge_off_peak = switch_on
    battery.schedule_grid_charge_release()
    await hass.async_block_till_done()
    assert _grid_writes(recorded_service_calls) == expected_writes


@pytest.mark.parametrize(
    ("status", "switch_on", "expected"),
    [("ok", True, 3000.0), ("ok", False, 0.0), ("stop_only", True, 0.0), ("missing", True, 0.0)],
)
@pytest.mark.asyncio
async def test_commanded_grid_charge_power(
    hass, battery_config_entry, battery_home, battery_hass_data, status, switch_on, expected
):
    """QS-491 F-001: the grid power a command really asserts (0 when nothing is asserted)."""
    extra = {CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER: None} if status == "missing" else {}
    battery = _grid_battery(hass, battery_config_entry, battery_home, **extra)
    await _grid_reads(hass, "0", _STOP_ONLY_ATTRS if status == "stop_only" else None)
    battery.qs_battery_grid_charge_off_peak = switch_on
    assert battery.commanded_grid_charge_power(_forced(3000.0)) == expected
    assert battery.commanded_grid_charge_power(CMD_ON) == 0.0

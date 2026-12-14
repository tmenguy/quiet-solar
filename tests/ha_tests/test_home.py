"""Tests for quiet_solar home.py functionality."""

from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import pytz
from homeassistant.config_entries import ConfigEntry, ConfigEntryState
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant.common import MockConfigEntry

from custom_components.quiet_solar.const import (
    CONF_DASHBOARD_SECTION_ICON,
    CONF_DASHBOARD_SECTION_NAME,
    CONF_DASHBOARD_SECTIONS_USER_REMOVED,
    CONF_DEVICE_DASHBOARD_SECTION,
    CONF_GRID_POWER_SENSOR,
    CONF_HOME_VOLTAGE,
    DASHBOARD_DEFAULT_SECTIONS,
    DATA_HANDLER,
    DOMAIN,
    FORCE_CAR_NO_PERSON_ATTACHED,
    SENSOR_CAR_CHARGE_ORIGIN,
    SENSOR_CAR_PERSON_FORECAST,
)
from custom_components.quiet_solar.ha_model.device import HADeviceMixin
from custom_components.quiet_solar.ha_model.solar import QSSolar
from custom_components.quiet_solar.home_model.commands import CMD_IDLE, CMD_ON, copy_command
from custom_components.quiet_solar.home_model.load import AbstractDevice
from tests.factories import NeverAcksLoad, attach_minimal_load_to_home


class _HashableNS(SimpleNamespace):
    """SimpleNamespace with __hash__ for use in sets."""

    __hash__ = object.__hash__


class _FakeCharger:
    """Stub charger with awaitable update method."""

    async def update_charger_for_user_change(self):
        pass


from custom_components.quiet_solar.ha_model.home import (
    BEGINING_OF_TIME,
    BUFFER_SIZE_IN_INTERVALS,
    NUM_INTERVALS_PER_DAY,
    QSforecastValueSensor,
    QSHomeMode,
    QSHomeSolarAndConsumptionHistoryAndForecast,
    QSSolarHistoryVals,
    _segments_strong_overlap,
    _segments_weak_sub_on_main_overlap,
    get_time_from_state,
)


class _HashableNS(SimpleNamespace):
    """SimpleNamespace with __hash__ for use in sets."""

    __hash__ = object.__hash__


pytestmark = pytest.mark.usefixtures("mock_sensor_states")


async def test_home_initialization(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """Test home device initialization."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    assert home_config_entry.state is ConfigEntryState.LOADED
    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    assert data_handler is not None
    assert data_handler.home is not None


async def test_home_voltage_configuration(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """Test home voltage configuration."""
    from .const import MOCK_HOME_CONFIG

    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    assert home.voltage == MOCK_HOME_CONFIG[CONF_HOME_VOLTAGE]


async def test_home_grid_power_sensor(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """Test home grid power sensor configuration."""
    from .const import MOCK_HOME_CONFIG

    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    assert home.grid_active_power_sensor == MOCK_HOME_CONFIG[CONF_GRID_POWER_SENSOR]


async def test_home_sensor_entities(
    hass: HomeAssistant, home_config_entry: ConfigEntry, entity_registry: er.EntityRegistry
) -> None:
    """Test home sensor entities are created."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    entity_entries = er.async_entries_for_config_entry(entity_registry, home_config_entry.entry_id)
    sensor_entries = [e for e in entity_entries if e.domain == "sensor"]
    assert len(sensor_entries) >= 10


async def test_home_select_entities(
    hass: HomeAssistant, home_config_entry: ConfigEntry, entity_registry: er.EntityRegistry
) -> None:
    """Test home select entities are created."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    entity_entries = er.async_entries_for_config_entry(entity_registry, home_config_entry.entry_id)
    select_entries = [e for e in entity_entries if e.domain == "select"]
    assert len(select_entries) >= 1


async def test_home_switch_entities(
    hass: HomeAssistant, home_config_entry: ConfigEntry, entity_registry: er.EntityRegistry
) -> None:
    """Test home has no switch entities (off-grid switch was replaced by select)."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    entity_entries = er.async_entries_for_config_entry(entity_registry, home_config_entry.entry_id)
    switch_entries = [e for e in entity_entries if e.domain == "switch"]
    assert len(switch_entries) == 0


async def test_home_button_entities(
    hass: HomeAssistant, home_config_entry: ConfigEntry, entity_registry: er.EntityRegistry
) -> None:
    """Test home button entities are created."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    entity_entries = er.async_entries_for_config_entry(entity_registry, home_config_entry.entry_id)
    button_entries = [e for e in entity_entries if e.domain == "button"]
    assert len(button_entries) >= 4


async def test_home_with_solar(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """Test home with solar inverter configured."""
    from .const import MOCK_SOLAR_CONFIG

    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    solar_entry = MockConfigEntry(
        domain=DOMAIN,
        data=MOCK_SOLAR_CONFIG,
        entry_id="solar_test",
        title=f"solar: {MOCK_SOLAR_CONFIG['name']}",
        unique_id="quiet_solar_solar_test",
    )
    solar_entry.add_to_hass(hass)
    await hass.config_entries.async_setup(solar_entry.entry_id)
    await hass.async_block_till_done()
    assert solar_entry.state is ConfigEntryState.LOADED


async def test_home_with_battery(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """Test home with battery configured."""
    from .const import MOCK_BATTERY_CONFIG

    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    battery_entry = MockConfigEntry(
        domain=DOMAIN,
        data=MOCK_BATTERY_CONFIG,
        entry_id="battery_test",
        title=f"battery: {MOCK_BATTERY_CONFIG['name']}",
        unique_id="quiet_solar_battery_test",
    )
    battery_entry.add_to_hass(hass)
    await hass.config_entries.async_setup(battery_entry.entry_id)
    await hass.async_block_till_done()
    assert battery_entry.state is ConfigEntryState.LOADED


async def test_home_mode_selection(
    hass: HomeAssistant, home_config_entry: ConfigEntry, entity_registry: er.EntityRegistry
) -> None:
    """Test home mode selection entity."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    entity_entries = er.async_entries_for_config_entry(entity_registry, home_config_entry.entry_id)
    home_mode_entries = [e for e in entity_entries if e.domain == "select" and "home_mode" in (e.unique_id or "")]
    assert len(home_mode_entries) == 1
    state = hass.states.get(home_mode_entries[0].entity_id)
    assert state is not None
    assert state.state == "home_mode_sensors_only"


async def test_home_off_grid_mode_select(
    hass: HomeAssistant, home_config_entry: ConfigEntry, entity_registry: er.EntityRegistry
) -> None:
    """Test home off-grid mode select entity exists with default auto option."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    entity_entries = er.async_entries_for_config_entry(entity_registry, home_config_entry.entry_id)
    off_grid_entries = [e for e in entity_entries if e.domain == "select" and "off_grid_mode" in (e.unique_id or "")]
    assert len(off_grid_entries) == 1
    state = hass.states.get(off_grid_entries[0].entity_id)
    assert state is not None
    assert state.state == "off_grid_mode_auto"


async def test_home_reset_button(
    hass: HomeAssistant, home_config_entry: ConfigEntry, entity_registry: er.EntityRegistry
) -> None:
    """Test home reset button entity exists."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    entity_entries = er.async_entries_for_config_entry(entity_registry, home_config_entry.entry_id)
    reset_entries = [e for e in entity_entries if e.domain == "button" and "qs_home_reset_history" in (e.unique_id or "")]
    assert len(reset_entries) == 1
    state = hass.states.get(reset_entries[0].entity_id)
    assert state is not None


async def test_home_forecast_sensors(
    hass: HomeAssistant, home_config_entry: ConfigEntry, entity_registry: er.EntityRegistry
) -> None:
    """Test home forecast sensor entities are created."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    entity_entries = er.async_entries_for_config_entry(entity_registry, home_config_entry.entry_id)
    sensor_entries = [e for e in entity_entries if e.domain == "sensor"]
    forecast_sensors = [e for e in sensor_entries if "forecast" in e.entity_id.lower()]
    assert len(forecast_sensors) >= 6


async def test_home_consumption_sensors(
    hass: HomeAssistant, home_config_entry: ConfigEntry, entity_registry: er.EntityRegistry
) -> None:
    """Test home consumption sensor entities are created."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    entity_entries = er.async_entries_for_config_entry(entity_registry, home_config_entry.entry_id)
    sensor_entries = [e for e in entity_entries if e.domain == "sensor"]
    consumption_sensors = [e for e in sensor_entries if "consumption" in e.entity_id.lower()]
    assert len(consumption_sensors) >= 2


async def test_home_available_power_sensor(
    hass: HomeAssistant, home_config_entry: ConfigEntry, entity_registry: er.EntityRegistry
) -> None:
    """Test home available power sensor is created."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    entity_entries = er.async_entries_for_config_entry(entity_registry, home_config_entry.entry_id)
    sensor_entries = [e for e in entity_entries if e.domain == "sensor"]
    available_power_sensors = [e for e in sensor_entries if "available_power" in e.entity_id.lower()]
    assert len(available_power_sensors) >= 1


async def test_home_unload_and_reload(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """Test home unload and reload functionality."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    assert home_config_entry.state is ConfigEntryState.LOADED
    await hass.config_entries.async_unload(home_config_entry.entry_id)
    await hass.async_block_till_done()
    assert home_config_entry.state is ConfigEntryState.NOT_LOADED
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    assert home_config_entry.state is ConfigEntryState.LOADED


async def test_home_device_registry(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """Test home device is registered in device registry."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    device_registry = dr.async_get(hass)
    devices = dr.async_entries_for_config_entry(device_registry, home_config_entry.entry_id)
    assert len(devices) >= 1


async def test_home_get_platforms(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """Test home returns correct platforms."""
    from homeassistant.const import Platform

    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    platforms = home.get_platforms()
    assert Platform.SENSOR in platforms
    assert Platform.SELECT in platforms
    assert Platform.SWITCH in platforms
    assert Platform.BUTTON in platforms


async def test_home_with_full_setup(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """Test home with full setup (solar, battery, charger, car, person)."""
    from .const import MOCK_BATTERY_CONFIG, MOCK_CAR_CONFIG, MOCK_CHARGER_CONFIG, MOCK_PERSON_CONFIG, MOCK_SOLAR_CONFIG

    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    # Create solar
    solar_entry = MockConfigEntry(
        domain=DOMAIN,
        data=MOCK_SOLAR_CONFIG,
        entry_id="solar_full_test",
        title=f"solar: {MOCK_SOLAR_CONFIG['name']}",
        unique_id="quiet_solar_solar_full_test",
    )
    solar_entry.add_to_hass(hass)
    await hass.config_entries.async_setup(solar_entry.entry_id)
    await hass.async_block_till_done()

    # Create battery
    battery_entry = MockConfigEntry(
        domain=DOMAIN,
        data=MOCK_BATTERY_CONFIG,
        entry_id="battery_full_test",
        title=f"battery: {MOCK_BATTERY_CONFIG['name']}",
        unique_id="quiet_solar_battery_full_test",
    )
    battery_entry.add_to_hass(hass)
    await hass.config_entries.async_setup(battery_entry.entry_id)
    await hass.async_block_till_done()

    # Create charger
    charger_entry = MockConfigEntry(
        domain=DOMAIN,
        data=MOCK_CHARGER_CONFIG,
        entry_id="charger_full_test",
        title=f"charger: {MOCK_CHARGER_CONFIG['name']}",
        unique_id="quiet_solar_charger_full_test",
    )
    charger_entry.add_to_hass(hass)
    await hass.config_entries.async_setup(charger_entry.entry_id)
    await hass.async_block_till_done()

    # Create car
    car_entry = MockConfigEntry(
        domain=DOMAIN,
        data=MOCK_CAR_CONFIG,
        entry_id="car_full_test",
        title=f"car: {MOCK_CAR_CONFIG['name']}",
        unique_id="quiet_solar_car_full_test",
    )
    car_entry.add_to_hass(hass)
    await hass.config_entries.async_setup(car_entry.entry_id)
    await hass.async_block_till_done()

    # Create person
    person_entry = MockConfigEntry(
        domain=DOMAIN,
        data=MOCK_PERSON_CONFIG,
        entry_id="person_full_test",
        title=f"person: {MOCK_PERSON_CONFIG['name']}",
        unique_id="quiet_solar_person_full_test",
    )
    person_entry.add_to_hass(hass)
    await hass.config_entries.async_setup(person_entry.entry_id)
    await hass.async_block_till_done()

    # Verify all entries are loaded
    assert home_config_entry.state is ConfigEntryState.LOADED
    assert solar_entry.state is ConfigEntryState.LOADED
    assert battery_entry.state is ConfigEntryState.LOADED
    assert charger_entry.state is ConfigEntryState.LOADED
    assert car_entry.state is ConfigEntryState.LOADED
    assert person_entry.state is ConfigEntryState.LOADED


async def test_home_data_handler_reference(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """Test data handler holds reference to home."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    assert data_handler.home is not None
    assert data_handler.hass is hass


async def test_home_get_car_by_name_none(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """Test home get_car_by_name returns None for unknown car."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    # Non-existent car
    car = home.get_car_by_name("NonExistentCar")
    assert car is None


async def test_home_get_person_by_name_none(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """Test home get_person_by_name returns None for unknown person."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    # Non-existent person
    person = home.get_person_by_name("NonExistentPerson")
    assert person is None


async def test_home_cars_list_empty(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """Test home cars list is empty when no cars are configured."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    # Initially no cars
    assert len(home._cars) == 0


async def test_home_chargers_list_empty(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """Test home chargers list is empty when no chargers are configured."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    # Initially no chargers
    assert len(home._chargers) == 0


async def test_home_persons_list_empty(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """Test home persons list is empty when no persons are configured."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    # Initially no persons
    assert len(home._persons) == 0


async def test_home_with_car_populated(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """Test home cars list is populated when car is added."""
    from .const import MOCK_CAR_CONFIG

    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    # Add car
    car_entry = MockConfigEntry(
        domain=DOMAIN,
        data=MOCK_CAR_CONFIG,
        entry_id="car_pop_test",
        title=f"car: {MOCK_CAR_CONFIG['name']}",
        unique_id="quiet_solar_car_pop_test",
    )
    car_entry.add_to_hass(hass)
    await hass.config_entries.async_setup(car_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    # Now should have 1 car
    assert len(home._cars) == 1

    # Get car by name
    car = home.get_car_by_name(MOCK_CAR_CONFIG["name"])
    assert car is not None
    assert car.name == MOCK_CAR_CONFIG["name"]


async def test_home_off_grid_limits_and_reset(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test off-grid mode updates limits and resets loads."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    # Set home_mode to allow solar_plant and battery properties to return the mocked values
    home.home_mode = QSHomeMode.HOME_MODE_ON.value

    home.physical_solar_plant = MagicMock(
        solar_production=3000.0,
        solar_max_output_power_value=2500.0,
        solar_max_phase_amps=10.0,
    )
    home.physical_battery = MagicMock(
        battery_can_discharge=MagicMock(return_value=True),
        get_max_discharging_power=MagicMock(return_value=2000.0),
        launch_command=AsyncMock(),
    )

    load = MagicMock()
    load.qs_enable_device = True
    load.launch_command = AsyncMock()
    home._all_loads = [load]

    await home.async_set_off_grid_mode(True, for_init=False)

    load.launch_command.assert_awaited()
    assert load.launch_command.call_args.kwargs["command"] == CMD_IDLE

    max_phase_amps = home.get_home_max_phase_amps()
    assert max_phase_amps <= home.dyn_group_max_phase_current_conf

    dyn_limits = home.dyn_group_max_phase_current
    assert len(dyn_limits) == 3
    assert all(val <= home.dyn_group_max_phase_current_conf for val in dyn_limits)

    budget_limits = home.dyn_group_max_phase_current_for_budget
    assert len(budget_limits) == 3


async def test_home_devices_for_dashboard_section_includes_virtual_devices(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test dashboard section includes attached virtual devices."""
    from .const import MOCK_CHARGER_CONFIG

    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    charger_entry = MockConfigEntry(
        domain=DOMAIN,
        data=MOCK_CHARGER_CONFIG,
        entry_id="charger_dashboard_section_test",
        title=f"charger: {MOCK_CHARGER_CONFIG['name']}",
        unique_id="quiet_solar_charger_dashboard_section_test",
    )
    charger_entry.add_to_hass(hass)
    await hass.config_entries.async_setup(charger_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    charger_device = hass.data[DOMAIN].get(charger_entry.entry_id)

    devices = home.get_devices_for_dashboard_section(charger_device.dashboard_section)
    device_names = {device.name for device in devices}

    assert charger_device.name in device_names
    assert charger_device._default_generic_car.name in device_names


async def test_home_default_section_visible_after_device_add(
    hass: HomeAssistant,
) -> None:
    """BH replacement: a pre-existing user's customised
    `dashboard_sections` list that's missing `water_boilers` (because
    it pre-dates QS-194) STILL has the section available — the
    init-time bundled-default inclusion in `QSHome.__init__` ensures
    `water_boilers` is present regardless of what's persisted, so a
    water_boiler device added afterwards resolves to the right bucket
    on the dashboard. Replaces the old per-device auto-migration test.
    """
    from .const import MOCK_HOME_CONFIG, MOCK_WATER_BOILER_CONFIG

    # Customised home config that pre-dates QS-194 — no water_boilers
    # section in the CONF_DASHBOARD_SECTION_NAME_<i> slots.
    custom_home_config = {
        **MOCK_HOME_CONFIG,
        f"{CONF_DASHBOARD_SECTION_NAME}_0": "#1 - cars",
        f"{CONF_DASHBOARD_SECTION_ICON}_0": "mdi:car",
        f"{CONF_DASHBOARD_SECTION_NAME}_1": "#2 - settings",
        f"{CONF_DASHBOARD_SECTION_ICON}_1": "mdi:cog-outline",
    }
    home_entry = MockConfigEntry(
        domain=DOMAIN,
        data=custom_home_config,
        entry_id="wf5_home_entry",
        title="home: WF5 Home",
        unique_id="wf5_home_entry",
    )
    home_entry.add_to_hass(hass)
    await hass.config_entries.async_setup(home_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    # Init-time auto-include ensures water_boilers is present even
    # though the persisted slot keys don't mention it.
    initial_section_names = {s[0] for s in home.dashboard_sections}
    assert "water_boilers" in initial_section_names, (
        f"Init-time auto-include must add the bundled water_boilers "
        f"default; got {initial_section_names}"
    )

    # Add a water_boiler device — resolves to the water_boilers bucket.
    boiler_entry = MockConfigEntry(
        domain=DOMAIN,
        data=MOCK_WATER_BOILER_CONFIG,
        entry_id="wf5_boiler_entry",
        title=f"water_boiler: {MOCK_WATER_BOILER_CONFIG['name']}",
        unique_id="wf5_boiler_entry",
    )
    boiler_entry.add_to_hass(hass)
    await hass.config_entries.async_setup(boiler_entry.entry_id)
    await hass.async_block_till_done()

    boiler_device = hass.data[DOMAIN].get(boiler_entry.entry_id)
    assert boiler_device.dashboard_section == "water_boilers"
    devices_in_section = home.get_devices_for_dashboard_section("water_boilers")
    assert boiler_device in devices_in_section


async def test_home_init_places_bundled_defaults_in_const_order(
    hass: HomeAssistant,
) -> None:
    """BH (post-QS-195 user bug): the init-time auto-include MUST
    place each bundled default at its canonical
    `DASHBOARD_DEFAULT_SECTIONS` position — NOT at the end.

    Without this, the user's symptom was: "I put a radiator in the
    radiator dashboard section ... but it is now placed in the main
    dashboard AFTER the settings". The dashboard renders sections in
    `home.dashboard_sections` order; appending at the end places the
    heating sections below `settings`, breaking the visual grouping
    that `DASHBOARD_DEFAULT_SECTIONS` declares.
    """
    from .const import MOCK_HOME_CONFIG

    # Pre-QS-194/QS-195 customised list — has `others` and `settings`
    # but no `water_boilers` or `radiators`. Auto-include must place
    # `water_boilers` BEFORE `others`, not at the end.
    custom_home_config = {
        **MOCK_HOME_CONFIG,
        f"{CONF_DASHBOARD_SECTION_NAME}_0": "#1 - cars",
        f"{CONF_DASHBOARD_SECTION_ICON}_0": "mdi:car",
        f"{CONF_DASHBOARD_SECTION_NAME}_1": "#2 - others",
        f"{CONF_DASHBOARD_SECTION_ICON}_1": "mdi:home",
        f"{CONF_DASHBOARD_SECTION_NAME}_2": "#3 - settings",
        f"{CONF_DASHBOARD_SECTION_ICON}_2": "mdi:cog-outline",
    }
    home_entry = MockConfigEntry(
        domain=DOMAIN,
        data=custom_home_config,
        entry_id="insert_at_const_home_entry",
        title="home: Insert Const Home",
        unique_id="insert_at_const_home_entry",
    )
    home_entry.add_to_hass(hass)
    await hass.config_entries.async_setup(home_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    section_names = [s[0] for s in home.dashboard_sections]

    # After auto-include + normalize: water_boilers must appear BEFORE
    # others and settings (const order: ..., water_boilers, radiators,
    # others, settings).
    assert "water_boilers" in section_names, (
        f"Auto-include should have added water_boilers; got {section_names}"
    )
    wb_idx = section_names.index("water_boilers")
    others_idx = section_names.index("others")
    settings_idx = section_names.index("settings")
    assert wb_idx < others_idx, (
        f"water_boilers must appear BEFORE others (const order); "
        f"got order {section_names}"
    )
    assert wb_idx < settings_idx, (
        f"water_boilers must appear BEFORE settings (const order); "
        f"got order {section_names}"
    )


async def test_home_init_normalizes_existing_dashboard_sections(
    hass: HomeAssistant,
) -> None:
    """BH (post-QS-195 user bug): when the persisted
    `CONF_DASHBOARD_SECTION_NAME_*` keys are in the wrong const order
    (e.g. because an older append-only migration tacked sections onto
    the end), `QSHome.__init__` MUST normalize them on load so the
    dashboard renders in `DASHBOARD_DEFAULT_SECTIONS` order without
    the user having to re-edit the home config.
    """
    from .const import MOCK_HOME_CONFIG

    # Persisted in the BROKEN order (append-only migration result):
    # ..., others, settings, water_boilers, radiators.
    broken_order_config = {
        **MOCK_HOME_CONFIG,
        f"{CONF_DASHBOARD_SECTION_NAME}_0": "#1 - cars",
        f"{CONF_DASHBOARD_SECTION_ICON}_0": "mdi:car",
        f"{CONF_DASHBOARD_SECTION_NAME}_1": "#2 - others",
        f"{CONF_DASHBOARD_SECTION_ICON}_1": "mdi:home",
        f"{CONF_DASHBOARD_SECTION_NAME}_2": "#3 - settings",
        f"{CONF_DASHBOARD_SECTION_ICON}_2": "mdi:cog-outline",
        f"{CONF_DASHBOARD_SECTION_NAME}_3": "#4 - water_boilers",
        f"{CONF_DASHBOARD_SECTION_ICON}_3": "mdi:water-boiler",
        f"{CONF_DASHBOARD_SECTION_NAME}_4": "#5 - radiators",
        f"{CONF_DASHBOARD_SECTION_ICON}_4": "mdi:radiator",
    }
    home_entry = MockConfigEntry(
        domain=DOMAIN,
        data=broken_order_config,
        entry_id="normalize_home_entry",
        title="home: Normalize Home",
        unique_id="normalize_home_entry",
    )
    home_entry.add_to_hass(hass)
    await hass.config_entries.async_setup(home_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    names = [s[0] for s in home.dashboard_sections]
    wb_idx = names.index("water_boilers")
    radiators_idx = names.index("radiators")
    others_idx = names.index("others")
    settings_idx = names.index("settings")

    # After normalize: water_boilers, radiators must be BEFORE others
    # and settings (per const order).
    assert wb_idx < others_idx < settings_idx, (
        f"After normalize, expected water_boilers < others < settings; "
        f"got {names}"
    )
    assert radiators_idx < others_idx < settings_idx, (
        f"After normalize, expected radiators < others < settings; "
        f"got {names}"
    )
    # water_boilers also before radiators (const order: water_boilers, radiators)
    assert wb_idx < radiators_idx, (
        f"After normalize, expected water_boilers < radiators; got {names}"
    )


async def test_home_init_includes_all_bundled_default_sections(
    hass: HomeAssistant,
) -> None:
    """BH replacement for the per-device migration: at home init, every
    bundled section in `DASHBOARD_DEFAULT_SECTIONS` must be present in
    `self.dashboard_sections` — even when the persisted slot keys
    pre-date the section's introduction (pre-QS-194 layouts don't have
    `water_boilers`, pre-QS-195 don't have `radiators`).

    Replaces the per-device `_maybe_migrate_missing_default_section`
    mechanism with a single deterministic init-time pass: simpler,
    no per-device timing, no in-memory-vs-persisted divergence.
    """
    from .const import MOCK_HOME_CONFIG

    # Pre-QS-194 layout: only the original 5 bundled defaults persisted.
    legacy_config = {
        **MOCK_HOME_CONFIG,
        f"{CONF_DASHBOARD_SECTION_NAME}_0": "#1 - cars",
        f"{CONF_DASHBOARD_SECTION_ICON}_0": "mdi:car",
        f"{CONF_DASHBOARD_SECTION_NAME}_1": "#2 - climates",
        f"{CONF_DASHBOARD_SECTION_ICON}_1": "mdi:home-thermometer",
        f"{CONF_DASHBOARD_SECTION_NAME}_2": "#3 - pools",
        f"{CONF_DASHBOARD_SECTION_ICON}_2": "mdi:pool",
        f"{CONF_DASHBOARD_SECTION_NAME}_3": "#4 - others",
        f"{CONF_DASHBOARD_SECTION_ICON}_3": "mdi:home",
        f"{CONF_DASHBOARD_SECTION_NAME}_4": "#5 - settings",
        f"{CONF_DASHBOARD_SECTION_ICON}_4": "mdi:cog-outline",
    }
    home_entry = MockConfigEntry(
        domain=DOMAIN,
        data=legacy_config,
        entry_id="init_includes_all_home_entry",
        title="home: Init Includes All",
        unique_id="init_includes_all_home_entry",
    )
    home_entry.add_to_hass(hass)
    await hass.config_entries.async_setup(home_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    section_names = [s[0] for s in home.dashboard_sections]
    expected = [name for name, _icon in DASHBOARD_DEFAULT_SECTIONS]
    assert section_names == expected, (
        f"After init, every bundled default in const order must be present "
        f"in home.dashboard_sections. Expected {expected}, got "
        f"{section_names}"
    )


async def test_home_init_preserves_custom_user_sections(
    hass: HomeAssistant,
) -> None:
    """The init-time bundled-default inclusion must NOT discard user-
    defined custom sections (names not in `DASHBOARD_DEFAULT_SECTIONS_DICT`).
    Custom sections are preserved at the tail in their original order.
    """
    from .const import MOCK_HOME_CONFIG

    custom_layout = {
        **MOCK_HOME_CONFIG,
        f"{CONF_DASHBOARD_SECTION_NAME}_0": "#1 - cars",
        f"{CONF_DASHBOARD_SECTION_ICON}_0": "mdi:car",
        f"{CONF_DASHBOARD_SECTION_NAME}_1": "my_workshop",  # custom
        f"{CONF_DASHBOARD_SECTION_ICON}_1": "mdi:hammer",
        f"{CONF_DASHBOARD_SECTION_NAME}_2": "#3 - pools",
        f"{CONF_DASHBOARD_SECTION_ICON}_2": "mdi:pool",
    }
    home_entry = MockConfigEntry(
        domain=DOMAIN,
        data=custom_layout,
        entry_id="init_preserve_custom_entry",
        title="home: Init Preserves Custom",
        unique_id="init_preserve_custom_entry",
    )
    home_entry.add_to_hass(hass)
    await hass.config_entries.async_setup(home_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    names = [s[0] for s in home.dashboard_sections]
    assert "my_workshop" in names, (
        f"Custom user section 'my_workshop' must be preserved; got {names}"
    )
    # All bundled defaults must also be present.
    for default_name, _ in DASHBOARD_DEFAULT_SECTIONS:
        assert default_name in names, (
            f"Bundled default {default_name!r} missing after init; got {names}"
        )
    # Custom sections appear AFTER all bundled defaults.
    workshop_idx = names.index("my_workshop")
    for default_name, _ in DASHBOARD_DEFAULT_SECTIONS:
        assert names.index(default_name) < workshop_idx, (
            f"Custom section 'my_workshop' must appear after all bundled "
            f"defaults; bundled {default_name!r} came after it in {names}"
        )


async def test_home_init_honours_user_removed_section_optout(
    hass: HomeAssistant,
) -> None:
    """Init-time bundled-default inclusion must honour the
    `CONF_DASHBOARD_SECTIONS_USER_REMOVED` opt-out: a power user who
    listed e.g. `settings` in that list does NOT get it auto-added on
    every restart.
    """
    from .const import MOCK_HOME_CONFIG

    custom_with_optout = {
        **MOCK_HOME_CONFIG,
        f"{CONF_DASHBOARD_SECTION_NAME}_0": "#1 - cars",
        f"{CONF_DASHBOARD_SECTION_ICON}_0": "mdi:car",
        CONF_DASHBOARD_SECTIONS_USER_REMOVED: ["water_boilers", "settings"],
    }
    home_entry = MockConfigEntry(
        domain=DOMAIN,
        data=custom_with_optout,
        entry_id="init_opt_out_entry",
        title="home: Init Opt Out",
        unique_id="init_opt_out_entry",
    )
    home_entry.add_to_hass(hass)
    await hass.config_entries.async_setup(home_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    names = {s[0] for s in home.dashboard_sections}
    assert "water_boilers" not in names, (
        f"User opted out of water_boilers; init MUST NOT re-add it. "
        f"Got {names}"
    )
    assert "settings" not in names, (
        f"User opted out of settings; init MUST NOT re-add it. Got {names}"
    )
    # Sections NOT in the opt-out list are still auto-added.
    assert "radiators" in names, (
        f"Bundled default radiators (not in opt-out) must still be "
        f"auto-added; got {names}"
    )


async def test_home_logs_warning_when_device_section_is_unknown(
    hass: HomeAssistant,
    caplog,
) -> None:
    """WF-5 tier 1: a device whose requested section can neither be found
    nor auto-migrated (because it's not a `DASHBOARD_DEFAULT_SECTIONS`
    entry) logs a clear warning naming the device and the bad section.
    """
    import logging

    from .const import MOCK_HOME_CONFIG, MOCK_WATER_BOILER_CONFIG

    # Customised home WITHOUT water_boilers
    custom_home_config = {
        **MOCK_HOME_CONFIG,
        f"{CONF_DASHBOARD_SECTION_NAME}_0": "#1 - cars",
        f"{CONF_DASHBOARD_SECTION_ICON}_0": "mdi:car",
    }
    home_entry = MockConfigEntry(
        domain=DOMAIN,
        data=custom_home_config,
        entry_id="wf5_logger_home_entry",
        title="home: WF5 Logger Home",
        unique_id="wf5_logger_home_entry",
    )
    home_entry.add_to_hass(hass)
    await hass.config_entries.async_setup(home_entry.entry_id)
    await hass.async_block_till_done()

    # Boiler device with a NON-default section name — auto-migration
    # won't kick in (only default sections can be auto-added), so the
    # tier-1 warning must surface in logs.
    bogus_section_config = {
        **MOCK_WATER_BOILER_CONFIG,
        CONF_DEVICE_DASHBOARD_SECTION: "#9 - my_custom_section_that_doesnt_exist",
    }
    boiler_entry = MockConfigEntry(
        domain=DOMAIN,
        data=bogus_section_config,
        entry_id="wf5_logger_boiler_entry",
        title=f"water_boiler: {bogus_section_config['name']}",
        unique_id="wf5_logger_boiler_entry",
    )
    boiler_entry.add_to_hass(hass)

    caplog.set_level(logging.WARNING, logger="custom_components.quiet_solar.home_model.load")
    await hass.config_entries.async_setup(boiler_entry.entry_id)
    await hass.async_block_till_done()

    # Force section resolution (caches the warning emission)
    boiler_device = hass.data[DOMAIN].get(boiler_entry.entry_id)
    _ = boiler_device.dashboard_section

    warnings = [
        rec for rec in caplog.records
        if rec.levelno == logging.WARNING
        and "dashboard section" in rec.getMessage()
        and "my_custom_section_that_doesnt_exist" in rec.getMessage()
    ]
    assert warnings, (
        "Expected a WARNING log naming the missing section; got: "
        f"{[r.getMessage() for r in caplog.records]}"
    )


async def test_home_best_tariff_selection(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test best tariff selection logic."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home.price_peak = 0.30
    home.price_off_peak = 0.12
    assert home.get_best_tariff(datetime.now(tz=pytz.UTC)) == 0.12

    home.price_off_peak = 0.0
    assert home.get_best_tariff(datetime.now(tz=pytz.UTC)) == 0.30


async def test_home_battery_helpers_and_topology(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test battery helpers and topology setup."""
    from .const import MOCK_DYNAMIC_GROUP_CONFIG

    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    battery = MagicMock()
    battery.get_state_history_data = MagicMock(return_value=[(datetime.now(tz=pytz.UTC), 100.0, {})])
    battery.set_max_discharging_power = AsyncMock()
    battery.set_max_charging_power = AsyncMock()
    home.physical_battery = battery

    values = home.get_battery_charge_values(3600.0, datetime.now(tz=pytz.UTC))
    assert values

    await home.set_max_discharging_power(1200.0, blocking=True)
    battery.set_max_discharging_power.assert_awaited_with(1200.0, True)

    await home.set_max_charging_power(500.0, blocking=False)
    battery.set_max_charging_power.assert_awaited_with(500.0, False)

    dynamic_group_entry = MockConfigEntry(
        domain=DOMAIN,
        data=MOCK_DYNAMIC_GROUP_CONFIG,
        entry_id="dynamic_group_topology_test",
        title=f"dynamic_group: {MOCK_DYNAMIC_GROUP_CONFIG['name']}",
        unique_id="quiet_solar_dynamic_group_topology_test",
    )
    dynamic_group_entry.add_to_hass(hass)
    await hass.config_entries.async_setup(dynamic_group_entry.entry_id)
    await hass.async_block_till_done()

    dynamic_group_device = hass.data[DOMAIN].get(dynamic_group_entry.entry_id)
    dynamic_group_device.dynamic_group_name = home.name

    mock_load = MagicMock()
    home._all_dynamic_groups = [dynamic_group_device]
    home._all_loads = [dynamic_group_device, mock_load]

    home._set_topology()

    assert dynamic_group_device.father_device is home


async def test_home_update_all_states(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test update_all_states updates devices and forecasts."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    home.home_mode = QSHomeMode.HOME_MODE_ON.value
    home.finish_setup = AsyncMock(return_value=True)

    solar = MagicMock()
    solar.update_forecast = AsyncMock()
    home.physical_solar_plant = solar

    device = MagicMock()
    device.update_states = AsyncMock()
    home._all_devices = [device]

    consumption = MagicMock()
    consumption.add_value = MagicMock(return_value=True)
    consumption.save_values = AsyncMock()
    consumption.update_current_forecast_if_needed = MagicMock(return_value=True)

    home.solar_and_consumption_forecast = MagicMock()
    home.solar_and_consumption_forecast.init_forecasts = AsyncMock(return_value=True)
    home.solar_and_consumption_forecast.home_non_controlled_consumption = consumption
    home.solar_and_consumption_forecast.update_consumption_and_forecast_history = AsyncMock()

    time = datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)
    await home.update_all_states(time)

    solar.update_forecast.assert_awaited()
    device.update_states.assert_awaited()


async def test_home_update_loads_solver_path(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test update_loads runs solver and launches commands."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    home.home_mode = QSHomeMode.HOME_MODE_ON.value
    home.finish_setup = AsyncMock(return_value=True)
    home.update_loads_constraints = AsyncMock()
    home.compute_non_controlled_forecast = AsyncMock(return_value=[])
    home.get_solar_from_current_forecast = MagicMock(return_value=[])

    time = datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)
    # QS-304: a real load — `check_loads_commands` now drives the real
    # probe/relaunch/escalate lifecycle, which a MagicMock breaks silently.
    load = attach_minimal_load_to_home(home, name="Load 1", time=time, with_constraint=True)
    load.launch_command = AsyncMock(wraps=load.launch_command)
    home._chargers = [load]

    battery = MagicMock()
    battery.launch_command = AsyncMock()
    battery.check_and_relaunch_command = AsyncMock(return_value=True)
    # QS-457: the battery launch is amps-gated — real commands and a tuple-returning father
    battery.current_command = None
    battery.running_command = None
    battery.commanded_grid_charge_power = MagicMock(return_value=0.0)
    battery.get_phase_amps_from_power_for_budgeting = lambda p: [p / 230.0, 0.0, 0.0]
    battery.father_device = MagicMock()
    battery.father_device.is_delta_current_acceptable = MagicMock(return_value=(True, [0.0, 0.0, 0.0]))
    home.physical_battery = battery

    class DummySolver:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def solve(self, is_off_grid: bool):
            cmd_time = datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)
            return ([(load, [(cmd_time, CMD_IDLE)])], [(cmd_time, CMD_IDLE)])

    with patch("custom_components.quiet_solar.ha_model.home.PeriodSolver", DummySolver):
        await home.update_loads(time)

    load.launch_command.assert_awaited()
    battery.launch_command.assert_awaited()


async def test_home_best_persons_cars_allocations_basic(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test car/person allocation flow."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    car_a = SimpleNamespace(
        name="Car A",
        current_forecasted_person=None,
        _user_originated={},
        car_is_invited=False,
        charger=_FakeCharger(),
        ha_entities={},
        get_adapt_target_percent_soc_to_reach_range_km=MagicMock(return_value=(False, 40.0, 80.0, 10.0)),
    )
    car_a.get_user_originated = lambda key, default=None: car_a._user_originated.get(key, default)
    car_a.set_user_originated = lambda key, value: car_a._user_originated.__setitem__(key, value)
    car_a.has_user_originated = lambda key: key in car_a._user_originated
    car_a.clear_user_originated = lambda key: car_a._user_originated.pop(key, None)
    car_a._system_person_hold_name = None
    car_a._system_person_hold_until = None
    car_a.get_pinned_person_name = lambda time, _c=car_a: _c.get_user_originated("person_name")
    car_a.clear_system_person_hold = lambda _c=car_a: None
    car_b = SimpleNamespace(
        name="Car B",
        current_forecasted_person=None,
        _user_originated={},
        car_is_invited=False,
        charger=_FakeCharger(),
        ha_entities={},
        get_adapt_target_percent_soc_to_reach_range_km=MagicMock(return_value=(True, 90.0, 60.0, 0.0)),
    )
    car_b.get_user_originated = lambda key, default=None: car_b._user_originated.get(key, default)
    car_b.set_user_originated = lambda key, value: car_b._user_originated.__setitem__(key, value)
    car_b.has_user_originated = lambda key: key in car_b._user_originated
    car_b.clear_user_originated = lambda key: car_b._user_originated.pop(key, None)
    car_b._system_person_hold_name = None
    car_b._system_person_hold_until = None
    car_b.get_pinned_person_name = lambda time, _c=car_b: _c.get_user_originated("person_name")
    car_b.clear_system_person_hold = lambda _c=car_b: None

    person_a = _HashableNS(
        name="Person A",
        preferred_car="Car A",
        update_person_forecast=MagicMock(return_value=(datetime(2026, 1, 16, 8, 0, tzinfo=pytz.UTC), 30.0)),
        get_authorized_cars=MagicMock(return_value=[car_a, car_b]),
        notify_of_forecast_if_needed=AsyncMock(),
    )
    person_b = _HashableNS(
        name="Person B",
        preferred_car="Car B",
        update_person_forecast=MagicMock(return_value=(datetime(2026, 1, 16, 9, 0, tzinfo=pytz.UTC), 20.0)),
        get_authorized_cars=MagicMock(return_value=[car_a, car_b]),
        notify_of_forecast_if_needed=AsyncMock(),
    )

    home._cars = [car_a, car_b]
    home._persons = [person_a, person_b]

    with patch(
        "custom_components.quiet_solar.ha_model.home.hungarian_algorithm",
        return_value={0: 0, 1: 1},
    ):
        result = await home.compute_and_set_best_persons_cars_allocations(
            time=datetime(2026, 1, 15, 8, 0, tzinfo=pytz.UTC),
            force_update=True,
            do_notify=False,
        )

    assert result
    assert car_a.current_forecasted_person is not None
    assert car_b.current_forecasted_person is not None


async def test_home_allocation_nudges_both_forecast_and_origin_sensors(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """QS-274 review-fix #01 finding 8 — on a person-allocation change, BOTH
    the person-forecast sensor and the new charge-origin sensor are refreshed
    immediately (the origin row must not lag a tick)."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    forecast_entity = MagicMock()
    origin_entity = MagicMock()

    car_a = SimpleNamespace(
        name="Car A",
        current_forecasted_person=None,
        _user_originated={},
        car_is_invited=False,
        charger=_FakeCharger(),
        ha_entities={
            SENSOR_CAR_PERSON_FORECAST: forecast_entity,
            SENSOR_CAR_CHARGE_ORIGIN: origin_entity,
        },
        get_adapt_target_percent_soc_to_reach_range_km=MagicMock(return_value=(False, 40.0, 80.0, 10.0)),
    )
    car_a.get_user_originated = lambda key, default=None: car_a._user_originated.get(key, default)
    car_a.set_user_originated = lambda key, value: car_a._user_originated.__setitem__(key, value)
    car_a.has_user_originated = lambda key: key in car_a._user_originated
    car_a.clear_user_originated = lambda key: car_a._user_originated.pop(key, None)
    car_a._system_person_hold_name = None
    car_a._system_person_hold_until = None
    car_a.get_pinned_person_name = lambda time, _c=car_a: _c.get_user_originated("person_name")
    car_a.clear_system_person_hold = lambda _c=car_a: None

    person_a = _HashableNS(
        name="Person A",
        preferred_car="Car A",
        update_person_forecast=MagicMock(return_value=(datetime(2026, 1, 16, 8, 0, tzinfo=pytz.UTC), 30.0)),
        get_authorized_cars=MagicMock(return_value=[car_a]),
        notify_of_forecast_if_needed=AsyncMock(),
    )

    home._cars = [car_a]
    home._persons = [person_a]

    with patch(
        "custom_components.quiet_solar.ha_model.home.hungarian_algorithm",
        return_value={0: 0},
    ):
        await home.compute_and_set_best_persons_cars_allocations(
            time=datetime(2026, 1, 15, 8, 0, tzinfo=pytz.UTC),
            force_update=True,
            do_notify=False,
        )

    assert car_a.current_forecasted_person is not None
    forecast_entity.async_update_callback.assert_called_once()
    origin_entity.async_update_callback.assert_called_once()


async def test_home_allocation_rejects_unauthorized_cross_assignment(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Bug 116/6: optimizer cross-assigns unauthorized pairs; rejection logs at DEBUG."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    # Car A only authorized for Person A, Car B only for Person B
    car_a = SimpleNamespace(
        name="Car A",
        current_forecasted_person=None,
        _user_originated={},
        car_is_invited=False,
        charger=_FakeCharger(),
        ha_entities={},
        get_adapt_target_percent_soc_to_reach_range_km=MagicMock(return_value=(False, 40.0, 80.0, 10.0)),
    )
    car_a.get_user_originated = lambda key, default=None: car_a._user_originated.get(key, default)
    car_a.set_user_originated = lambda key, value: car_a._user_originated.__setitem__(key, value)
    car_a.has_user_originated = lambda key: key in car_a._user_originated
    car_a.clear_user_originated = lambda key: car_a._user_originated.pop(key, None)
    car_a._system_person_hold_name = None
    car_a._system_person_hold_until = None
    car_a.get_pinned_person_name = lambda time, _c=car_a: _c.get_user_originated("person_name")
    car_a.clear_system_person_hold = lambda _c=car_a: None
    car_b = SimpleNamespace(
        name="Car B",
        current_forecasted_person=None,
        _user_originated={},
        car_is_invited=False,
        charger=_FakeCharger(),
        ha_entities={},
        get_adapt_target_percent_soc_to_reach_range_km=MagicMock(return_value=(False, 30.0, 70.0, 8.0)),
    )
    car_b.get_user_originated = lambda key, default=None: car_b._user_originated.get(key, default)
    car_b.set_user_originated = lambda key, value: car_b._user_originated.__setitem__(key, value)
    car_b.has_user_originated = lambda key: key in car_b._user_originated
    car_b.clear_user_originated = lambda key: car_b._user_originated.pop(key, None)
    car_b._system_person_hold_name = None
    car_b._system_person_hold_until = None
    car_b.get_pinned_person_name = lambda time, _c=car_b: _c.get_user_originated("person_name")
    car_b.clear_system_person_hold = lambda _c=car_b: None

    # Person A authorized for car_a only, Person B for car_b only
    person_a = _HashableNS(
        name="Person A",
        preferred_car="Car A",
        update_person_forecast=MagicMock(return_value=(datetime(2026, 1, 16, 8, 0, tzinfo=pytz.UTC), 30.0)),
        get_authorized_cars=MagicMock(return_value=[car_a]),
        notify_of_forecast_if_needed=AsyncMock(),
    )
    person_b = _HashableNS(
        name="Person B",
        preferred_car="Car B",
        update_person_forecast=MagicMock(return_value=(datetime(2026, 1, 16, 9, 0, tzinfo=pytz.UTC), 20.0)),
        get_authorized_cars=MagicMock(return_value=[car_b]),
        notify_of_forecast_if_needed=AsyncMock(),
    )

    home._cars = [car_a, car_b]
    home._persons = [person_a, person_b]

    # Force optimizer to cross-assign: person_a → car_b, person_b → car_a
    # Both pairs are unauthorized (raw_energy == 0.0), so REJECTING fires
    with patch(
        "custom_components.quiet_solar.ha_model.home.hungarian_algorithm",
        return_value={0: 1, 1: 0},
    ):
        result = await home.compute_and_set_best_persons_cars_allocations(
            time=datetime(2026, 1, 15, 8, 0, tzinfo=pytz.UTC),
            force_update=True,
            do_notify=False,
        )

    # Both cross-assignments should be rejected — no person assigned
    assert len(result) == 0
    assert car_a.current_forecasted_person is None
    assert car_b.current_forecasted_person is None


async def test_home_recompute_people_historical_data(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test recompute_people_historical_data flow."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    person = SimpleNamespace(
        name="Person A",
        historical_mileage_data=[("x", 1, "y", 0)],
        has_been_initialized=False,
        update_person_forecast=MagicMock(),
    )
    home._persons = [person]

    home._compute_and_store_person_car_forecasts = AsyncMock()

    await home.recompute_people_historical_data(datetime(2026, 1, 15, 8, 0, tzinfo=pytz.UTC))

    assert person.has_been_initialized is True
    person.update_person_forecast.assert_called()


async def test_home_compute_and_store_person_car_forecasts(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test storing mileage forecasts for people."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    person = MagicMock()
    person.name = "Person A"
    person.add_to_mileage_history = MagicMock()
    home._persons = [person]

    leave_time = datetime(2026, 1, 14, 18, 0, tzinfo=pytz.UTC)
    home._compute_mileage_for_period_per_person = AsyncMock(return_value={person: (25.0, leave_time)})

    await home._compute_and_store_person_car_forecasts(datetime(2026, 1, 15, 0, 0, tzinfo=pytz.UTC), day_shift=1)

    person.add_to_mileage_history.assert_called()


async def test_home_update_loads_relaunch_and_forbid(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test update_loads relaunch and forbid command paths."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    home.home_mode = QSHomeMode.HOME_MODE_ON.value
    home.finish_setup = AsyncMock(return_value=True)
    home.update_loads_constraints = AsyncMock()

    time = datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)
    # QS-304: a real load that never acks, with a genuinely stale in-flight
    # command — 60 s of silence against a 50 s first rung — is what makes the
    # driver relaunch. A MagicMock would swallow the whole path.
    load = attach_minimal_load_to_home(
        home, name="Load 2", time=time, with_constraint=True, load_class=NeverAcksLoad
    )
    load.current_command = CMD_IDLE
    load.running_command = copy_command(CMD_ON, power_consign=1000.0)
    load.running_command_first_launch = time - timedelta(seconds=60)
    load.running_command_last_launch = time - timedelta(seconds=60)
    load.force_relaunch_command = AsyncMock(wraps=load.force_relaunch_command)
    load.update_live_constraints = AsyncMock(return_value=False)
    # The load's real `father_device` is the home; refuse the amps delta there.
    home.is_delta_current_acceptable = MagicMock(return_value=(False, [1.0, 0.0, 0.0]))

    home._commands = [(load, [(time, CMD_IDLE)])]
    home._battery_commands = []
    home._last_solve_done = datetime(2026, 1, 15, 8, 59, tzinfo=pytz.UTC)

    await home.update_loads(time)

    load.force_relaunch_command.assert_awaited()


def test_solar_history_vals_forecast_scores(tmp_path) -> None:
    """Test history values forecast scoring."""
    forecast = SimpleNamespace(home=None, hass=None, storage_path=str(tmp_path))
    vals = QSSolarHistoryVals(forecast=forecast, entity_id="sensor.test_power")

    vals.values = np.zeros((2, BUFFER_SIZE_IN_INTERVALS))
    vals.values[0][:] = 10.0
    vals.values[1][:] = 1

    now_idx = NUM_INTERVALS_PER_DAY * 2
    scores = vals._get_possible_past_consumption_for_forecast(
        now_idx=now_idx,
        now_days=2,
        history_in_hours=4,
    )

    assert scores


def test_solar_history_vals_add_value(tmp_path) -> None:
    """Test adding values and reading current non-stored value."""
    forecast = SimpleNamespace(home=None, hass=None, storage_path=str(tmp_path))
    vals = QSSolarHistoryVals(forecast=forecast, entity_id="sensor.test_power")
    vals.values = np.zeros((2, BUFFER_SIZE_IN_INTERVALS))

    time = datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)
    added = vals.add_value(time, 50.0)
    assert added is False

    current_val, current_duration = vals.get_current_non_stored_val_at_time(time)
    assert current_val is not None


def test_solar_history_vals_range_score(tmp_path) -> None:
    """Test range scoring and correlation helpers."""
    forecast = SimpleNamespace(home=None, hass=None, storage_path=str(tmp_path))
    vals = QSSolarHistoryVals(forecast=forecast, entity_id="sensor.test_power")

    current_values = np.array([1.0, 2.0, 3.0, 4.0])
    current_ok = np.array([1, 1, 1, 1])
    vals.values = np.zeros((2, BUFFER_SIZE_IN_INTERVALS))
    vals.values[0][:] = 1.0
    vals.values[1][:] = 1

    score = vals._get_range_score(current_values, current_ok, start_idx=10, past_delta=NUM_INTERVALS_PER_DAY)
    assert score

    corr = vals.xcorr_max_pearson([1, 1, 1], [2, 2, 2], Lmax=0)
    assert corr[2] == 1


def test_solar_history_vals_time_helpers(tmp_path) -> None:
    """Test time index helpers."""
    forecast = SimpleNamespace(home=None, hass=None, storage_path=str(tmp_path))
    vals = QSSolarHistoryVals(forecast=forecast, entity_id="sensor.test_power")

    time = datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)
    idx, days = vals.get_index_from_time(time)
    next_idx, next_days = vals.get_index_with_delta(idx, days, delta_idx=4)
    assert next_idx != idx or next_days != days

    utc_time = vals.get_utc_time_from_index(idx, days)
    assert utc_time is not None


@pytest.mark.asyncio
async def test_home_consumption_reset_forecasts(tmp_path) -> None:
    """Test reset_forecasts with mocked history values."""
    home = SimpleNamespace(
        hass=None,
        battery=SimpleNamespace(charge_discharge_sensor="sensor.battery_power"),
        solar_plant=SimpleNamespace(
            solar_inverter_active_power="sensor.solar_power",
            solar_inverter_input_active_power="sensor.solar_input_power",
            solar_forecast_providers={},
            ha_entities={},
        ),
        grid_active_power_sensor="sensor.grid_power",
        grid_active_power_sensor_inverted=False,
        _childrens=[],
        _all_loads=[],
    )
    forecast = QSHomeSolarAndConsumptionHistoryAndForecast(home=home, storage_path=str(tmp_path))
    forecast._all_loads = []

    class DummyHistory:
        def __init__(self, entity_id, forecast):
            self.entity_id = entity_id
            self.forecast = forecast
            self.values = np.zeros((2, BUFFER_SIZE_IN_INTERVALS))
            self.file_name = f"{entity_id}.npy"

        async def init(self, time, for_reset=False, reset_for_switch_device=None):
            return BEGINING_OF_TIME, time

        async def save_values(self, *args, **kwargs):
            return None

        def get_index_from_time(self, time):
            return 0, 0

    with patch(
        "custom_components.quiet_solar.ha_model.home.QSSolarHistoryVals",
        DummyHistory,
    ):
        result = await forecast.reset_forecasts(
            datetime(2026, 1, 15, 8, 0, tzinfo=pytz.UTC),
            light_reset=False,
        )

    assert result is True


def test_forecast_value_sensor_and_segments() -> None:
    """Test forecast value sensor and segment overlap helpers."""
    now = datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)

    def getter(time):
        return time, 10.0

    def getter_now(time):
        return time, 5.0

    probers = QSforecastValueSensor.get_probers(
        getter=getter,
        getter_now=getter_now,
        names_and_duration={"now": 0, "later": 3600},
    )
    assert probers["now"].push_and_get(now) == 5.0
    assert probers["later"].push_and_get(now) == 10.0

    segs_main = [(now, now + timedelta(hours=2))]
    segs_sub = [(now + timedelta(minutes=30), now + timedelta(hours=1))]
    weak_overlap = _segments_weak_sub_on_main_overlap(segs_sub, segs_main, min_overlap=60)
    assert weak_overlap

    segs_1 = [(now, now + timedelta(hours=1))]
    segs_2 = [(now + timedelta(minutes=15), now + timedelta(minutes=45))]
    strong_overlap = _segments_strong_overlap(segs_1, segs_2, min_overlap=60)
    assert strong_overlap


def test_get_time_from_state_parses_attribute_and_string() -> None:
    """Test get_time_from_state handles attribute overrides and strings."""
    base_time = datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)
    attr_time = datetime(2026, 1, 15, 10, 0, tzinfo=pytz.UTC)
    state = SimpleNamespace(
        last_updated=base_time,
        attributes={"last_updated": attr_time.isoformat()},
        state="home",
    )

    result = get_time_from_state(state)
    assert result == attr_time

    bad_state = SimpleNamespace(
        last_updated="invalid",
        attributes={"last_updated": "not-a-date"},
        state="home",
    )
    assert get_time_from_state(bad_state) is None


def test_forecast_value_sensor_handles_missing_values() -> None:
    """Test forecast value sensor returns None without stored data."""
    now = datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)

    def getter(time):
        return time, None

    sensor = QSforecastValueSensor("test", 3600, getter)
    assert sensor.push_and_get(now) is None


async def test_home_map_location_path_segments(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test map_location_path builds segments for home and away."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    start = datetime(2026, 1, 15, 8, 0, tzinfo=pytz.UTC)
    end = datetime(2026, 1, 15, 10, 0, tzinfo=pytz.UTC)

    def make_state(time, state, lat, lon):
        return SimpleNamespace(
            entity_id="device_tracker.test",
            state=state,
            last_updated=time,
            attributes={"latitude": lat, "longitude": lon, "source": "gps"},
        )

    person_states = [
        make_state(start, "home", 48.8566, 2.3522),
        make_state(start + timedelta(minutes=30), "not_home", 48.857, 2.36),
        make_state(start + timedelta(hours=1, minutes=30), "home", 48.8566, 2.3522),
    ]
    car_states = [
        make_state(start + timedelta(minutes=40), "not_home", 48.8575, 2.361),
        make_state(start + timedelta(hours=1, minutes=10), "home", 48.8566, 2.3522),
    ]

    gps_segments, person_not_home, car_not_home = home.map_location_path(
        person_states, car_states, start=start, end=end
    )

    assert gps_segments
    assert len(person_not_home) == 1
    assert len(car_not_home) == 1


async def test_home_compute_mileage_for_period_per_person_basic(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test mileage computation assigns distance and leave time."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    start = datetime(2026, 1, 15, 8, 0, tzinfo=pytz.UTC)
    end = datetime(2026, 1, 15, 10, 0, tzinfo=pytz.UTC)

    car = MagicMock()
    car.name = "Car A"
    car.car_is_invited = False
    car.car_tracker = "device_tracker.car_a"
    car.get_car_mileage_on_period_km = AsyncMock(return_value=12.0)

    person = MagicMock()
    person.name = "Person A"
    person.authorized_cars = ["Car A"]
    person.preferred_car = "Car A"
    person.get_tracker_id = MagicMock(return_value="device_tracker.person_a")

    home._cars = [car]
    home._persons = [person]

    def make_state(entity_id, time, state, lat, lon):
        return SimpleNamespace(
            entity_id=entity_id,
            state=state,
            last_updated=time,
            attributes={"latitude": lat, "longitude": lon, "source": "gps"},
        )

    person_states = [
        make_state("device_tracker.person_a", start, "home", 48.8566, 2.3522),
        make_state("device_tracker.person_a", start + timedelta(minutes=20), "not_home", 48.857, 2.36),
        make_state("device_tracker.person_a", start + timedelta(hours=1, minutes=20), "home", 48.8566, 2.3522),
    ]
    car_states = [
        make_state("device_tracker.car_a", start + timedelta(minutes=25), "not_home", 48.8575, 2.361),
        make_state("device_tracker.car_a", start + timedelta(hours=1, minutes=10), "home", 48.8566, 2.3522),
    ]

    async def load_history_side_effect(hass_ref, entity_id, start_time, end_time, no_attributes=True):
        if entity_id == "device_tracker.person_a":
            return person_states
        if entity_id == "device_tracker.car_a":
            return car_states
        return []

    with patch(
        "custom_components.quiet_solar.ha_model.home.load_from_history",
        new=AsyncMock(side_effect=load_history_side_effect),
    ):
        result = await home._compute_mileage_for_period_per_person(start, end)

    assert person in result
    assert result[person][0] == 12.0
    assert result[person][1] is not None


async def test_home_tariff_helpers(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test tariff range and pricing helpers."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home.price_off_peak = 0.1
    home.price_peak = 0.3
    home.tariff_start_1 = "22:00"
    home.tariff_end_1 = "06:00"
    home.tariff_start_2 = None
    home.tariff_end_2 = None

    now = datetime(2026, 1, 15, 21, 0, tzinfo=pytz.UTC)
    ranges = home._get_today_off_peak_ranges(now)
    assert len(ranges) == 1
    assert ranges[0][1] > ranges[0][0]

    start_peak = ranges[0][0] - timedelta(hours=1)
    end_peak = ranges[0][0] - timedelta(minutes=30)
    assert home.get_tariff(start_peak, end_peak) == home.price_peak

    start_off_peak = ranges[0][0] + timedelta(minutes=5)
    end_off_peak = ranges[0][0] + timedelta(hours=1)
    assert home.get_tariff(start_off_peak, end_off_peak) == home.price_off_peak

    tariffs = home.get_tariffs(start_peak, end_off_peak)
    assert isinstance(tariffs, list)
    assert tariffs

    with patch.object(home, "is_off_grid", return_value=True):
        assert home.get_tariffs(start_peak, end_off_peak) == 0.0


async def test_home_forecast_getters_and_compute(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test forecast getter helpers and compute_non_controlled_forecast."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    forecast_vals = SimpleNamespace(
        get_value_from_current_forecast=MagicMock(return_value=(None, 12.0)),
        get_closest_stored_value=MagicMock(return_value=(None, 8.0)),
    )
    home.solar_and_consumption_forecast = SimpleNamespace(
        home_non_controlled_consumption=forecast_vals,
        init_forecasts=AsyncMock(return_value=True),
        compute_non_controlled_forecast_intl=MagicMock(return_value=[(None, 5.0)]),
    )

    assert home.get_non_controlled_consumption_from_current_forecast_getter(
        datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)
    ) == (None, 12.0)
    assert home.get_non_controlled_consumption_best_stored_value_getter(
        datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)
    ) == (None, 8.0)

    forecast = await home.compute_non_controlled_forecast(datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC))

    assert forecast == [(None, 5.0)]


async def test_home_non_controlled_consumption_calculation(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test non-controlled consumption calculation with solar and battery."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home.home_mode = QSHomeMode.HOME_MODE_ON.value

    battery = MagicMock()
    battery.charge_discharge_sensor = "sensor.battery_power"
    battery.get_sensor_latest_possible_valid_value = MagicMock(return_value=100.0)
    battery.battery_get_current_possible_max_discharge_power = MagicMock(return_value=0.0)
    battery.is_dc_coupled = False

    solar = MagicMock()
    solar.solar_inverter_active_power = "sensor.solar_power"
    solar.solar_inverter_input_active_power = None
    solar.get_sensor_latest_possible_valid_value = MagicMock(return_value=500.0)
    solar.solar_max_output_power_value = 2000.0
    solar.solar_production = 0.0

    home.physical_battery = battery
    home.physical_solar_plant = solar
    home.accurate_power_sensor = None
    home._childrens = []
    home._all_loads = []

    def sensor_value(entity_id, tolerance_seconds=None, time=None):
        if entity_id == home.grid_active_power_sensor:
            return 200.0
        return None

    home.get_sensor_latest_possible_valid_value = MagicMock(side_effect=sensor_value)

    time_now = datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)
    result = home.home_non_controlled_consumption_sensor_state_getter(
        home.home_non_controlled_consumption_sensor, time_now
    )

    assert result is not None
    assert result[1] == 200.0
    assert home.home_available_power == 300.0
    assert home.grid_consumption_power == 200.0


def _setup_home_for_dc_test(
    home,
    *,
    is_dc_coupled: bool,
    battery_charge: float,
    solar_production: float | None,
    inverter_output: float,
    grid_consumption: float,
    inverter_max: float = 12000.0,
    max_discharge: float = 5000.0,
):
    """Set up home with battery/solar mocks for DC-coupled testing."""
    home.home_mode = QSHomeMode.HOME_MODE_ON.value

    battery = MagicMock()
    battery.charge_discharge_sensor = "sensor.battery_power"
    battery.get_sensor_latest_possible_valid_value = MagicMock(return_value=battery_charge)
    battery.battery_get_current_possible_max_discharge_power = MagicMock(return_value=max_discharge)
    battery.is_dc_coupled = is_dc_coupled
    battery.clamp_charge_power = MagicMock(side_effect=lambda x: max(0, x))

    solar = MagicMock()
    solar.solar_inverter_active_power = "sensor.solar_power"
    solar.solar_inverter_input_active_power = (
        "sensor.solar_input_power" if solar_production is not None else None
    )

    def solar_sensor_val(entity_id, tolerance_seconds=None, time=None):
        if entity_id == "sensor.solar_power":
            return inverter_output
        if entity_id == "sensor.solar_input_power":
            return solar_production
        return None

    solar.get_sensor_latest_possible_valid_value = MagicMock(side_effect=solar_sensor_val)
    solar.solar_max_output_power_value = inverter_max
    solar.solar_production = 0.0
    solar.inverter_output_power = 0.0

    home.physical_battery = battery
    home.physical_solar_plant = solar
    home.accurate_power_sensor = None
    home._childrens = []
    home._all_loads = []

    def home_sensor_val(entity_id, tolerance_seconds=None, time=None):
        if entity_id == home.grid_active_power_sensor:
            return grid_consumption
        return None

    home.get_sensor_latest_possible_valid_value = MagicMock(side_effect=home_sensor_val)


@pytest.mark.parametrize(
    ("solar_prod", "inverter_max", "inverter_out", "battery_charge", "grid", "expected_overflow", "expected_avail"),
    [
        # DC overflow: solar 14000, inverter max 12000, inverter out 11000
        # overflow = max(0, 14000-12000) = 2000, min(2000, 3000) = 2000
        # home_available = 800 + 3000 - 2000 = 1800
        # Downstream: headroom=1000, redirectable=min(3000,1000)=1000, max_avail=1800 → no clamp
        (14000.0, 12000.0, 11000.0, 3000.0, 800.0, 2000.0, 1800.0),
        # No overflow: solar < inverter max
        # home_available = 300 + 2000 = 2300
        # Downstream: headroom=2000, redirectable=2000, max_avail=2300 → no clamp
        (10000.0, 12000.0, 10000.0, 2000.0, 300.0, 0.0, 2300.0),
    ],
    ids=["dc_overflow_subtracted", "no_overflow_when_below_max"],
)
async def test_home_dc_coupled_overflow_subtraction(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
    solar_prod: float,
    inverter_max: float,
    inverter_out: float,
    battery_charge: float,
    grid: float,
    expected_overflow: float,
    expected_avail: float,
) -> None:
    """DC-coupled: home_available_power is reduced by DC overflow."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    _setup_home_for_dc_test(
        home,
        is_dc_coupled=True,
        battery_charge=battery_charge,
        solar_production=solar_prod,
        inverter_output=inverter_out,
        grid_consumption=grid,
        inverter_max=inverter_max,
    )

    time_now = datetime(2026, 1, 15, 12, 0, tzinfo=pytz.UTC)
    home.home_non_controlled_consumption_sensor_state_getter(
        home.home_non_controlled_consumption_sensor, time_now
    )

    # raw = grid + battery_charge, expected = raw - overflow
    raw = grid + battery_charge
    assert expected_avail == pytest.approx(raw - expected_overflow)
    assert home.home_available_power == pytest.approx(expected_avail, abs=1.0)


async def test_home_dc_coupled_voluntary_charge_clamp(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Voluntary charge with grid import clamps home_available_power to 0."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    # Grid importing -500 W, battery charging 2400 W.
    # Regardless of overflow amount, voluntary_charge remains > 0 and must clamp available power to 0.
    _setup_home_for_dc_test(
        home,
        is_dc_coupled=True,
        battery_charge=2400.0,
        solar_production=10000.0,
        inverter_output=10000.0,
        grid_consumption=-500.0,
        inverter_max=12000.0,
    )

    time_now = datetime(2026, 1, 15, 12, 0, tzinfo=pytz.UTC)
    home.home_non_controlled_consumption_sensor_state_getter(
        home.home_non_controlled_consumption_sensor, time_now
    )

    # voluntary_charge = 2400 - 0 = 2400, grid < -200 → clamp to 0
    assert home.home_available_power == pytest.approx(0.0)


async def test_home_ac_coupled_no_dc_overflow(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """AC-coupled system: dc_overflow is always 0, no change in behavior."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    # max_discharge=5000 keeps downstream clamp generous for AC-coupled path:
    # max_avail = max(0, 5000+12000-12000+500) = 5500 → 4100 < 5775 → no clamp
    _setup_home_for_dc_test(
        home,
        is_dc_coupled=False,
        battery_charge=3600.0,
        solar_production=13200.0,
        inverter_output=12000.0,
        grid_consumption=500.0,
        inverter_max=12000.0,
        max_discharge=5000.0,
    )

    time_now = datetime(2026, 1, 15, 12, 0, tzinfo=pytz.UTC)
    home.home_non_controlled_consumption_sensor_state_getter(
        home.home_non_controlled_consumption_sensor, time_now
    )

    # AC-coupled: no DC overflow subtraction, raw = 500 + 3600 = 4100
    assert home.home_available_power == pytest.approx(4100.0, abs=1.0)


async def test_home_ac_coupled_voluntary_charge_clamp(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """AC-coupled: voluntary charge clamp fires when grid imports during charge."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    # AC-coupled battery charging 2000 W while grid imports -500 W.
    # dc_overflow = 0 (AC-coupled), voluntary_charge = 2000, grid < -200 → clamp to 0.
    _setup_home_for_dc_test(
        home,
        is_dc_coupled=False,
        battery_charge=2000.0,
        solar_production=10000.0,
        inverter_output=10000.0,
        grid_consumption=-500.0,
        inverter_max=12000.0,
        max_discharge=5000.0,
    )

    time_now = datetime(2026, 1, 15, 12, 0, tzinfo=pytz.UTC)
    home.home_non_controlled_consumption_sensor_state_getter(
        home.home_non_controlled_consumption_sensor, time_now
    )

    # raw = -500 + 2000 = 1500, but voluntary clamp → 0
    assert home.home_available_power == pytest.approx(0.0)


async def test_home_dc_coupled_no_solar_plant(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """No solar plant: dc_overflow = 0 regardless of DC coupling flag."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    home.home_mode = QSHomeMode.HOME_MODE_ON.value

    battery = MagicMock()
    battery.charge_discharge_sensor = "sensor.battery_power"
    battery.get_sensor_latest_possible_valid_value = MagicMock(return_value=1000.0)
    # High max discharge so downstream clamp doesn't interfere
    battery.battery_get_current_possible_max_discharge_power = MagicMock(return_value=5000.0)
    battery.is_dc_coupled = True

    home.physical_battery = battery
    home.physical_solar_plant = None
    home.accurate_power_sensor = None
    home._childrens = []
    home._all_loads = []

    def sensor_val(entity_id, tolerance_seconds=None, time=None):
        if entity_id == home.grid_active_power_sensor:
            return 300.0
        return None

    home.get_sensor_latest_possible_valid_value = MagicMock(side_effect=sensor_val)

    time_now = datetime(2026, 1, 15, 12, 0, tzinfo=pytz.UTC)
    home.home_non_controlled_consumption_sensor_state_getter(
        home.home_non_controlled_consumption_sensor, time_now
    )

    # No solar plant → is_battery_dc_coupled forced False → no overflow
    # With no solar but battery not None → inverter=0, solar=0
    # home_available_power = grid + battery_charge = 300 + 1000 = 1300
    # Downstream (AC path, no solar): max_avail = max_discharge = 5000 → no clamp
    assert home.home_available_power == pytest.approx(1300.0, abs=1.0)


async def test_home_dc_coupled_zero_battery_charge(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Zero battery charge: dc_overflow = 0, no voluntary clamp."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    _setup_home_for_dc_test(
        home,
        is_dc_coupled=True,
        battery_charge=0.0,
        solar_production=13200.0,
        inverter_output=12000.0,
        grid_consumption=500.0,
        inverter_max=12000.0,
    )

    time_now = datetime(2026, 1, 15, 12, 0, tzinfo=pytz.UTC)
    home.home_non_controlled_consumption_sensor_state_getter(
        home.home_non_controlled_consumption_sensor, time_now
    )

    # battery_charge = 0 → dc_overflow guard fails → raw = 500 + 0 = 500
    assert home.home_available_power == pytest.approx(500.0, abs=1.0)


async def test_home_update_all_states_basic_flow(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test update_all_states with forecast and device updates."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home.home_mode = QSHomeMode.HOME_MODE_ON.value
    home.finish_setup = AsyncMock(return_value=True)

    solar = MagicMock()
    solar.update_forecast = AsyncMock()
    home.physical_solar_plant = solar

    device_ok = MagicMock()
    device_ok.update_states = AsyncMock()
    device_ok.name = "ok"
    device_error = MagicMock()
    device_error.update_states = AsyncMock(side_effect=RuntimeError("boom"))
    device_error.name = "err"
    home._all_devices = [device_ok, device_error]

    forecast_vals = SimpleNamespace(
        add_value=MagicMock(return_value=True),
        save_values=AsyncMock(),
        update_current_forecast_if_needed=MagicMock(return_value=True),
    )
    home.solar_and_consumption_forecast = SimpleNamespace(
        init_forecasts=AsyncMock(return_value=True),
        home_non_controlled_consumption=forecast_vals,
        update_consumption_and_forecast_history=AsyncMock(),
    )
    home.home_non_controlled_consumption = 123.0

    await home.update_all_states(datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC))

    solar.update_forecast.assert_called()
    device_ok.update_states.assert_called()


async def test_home_update_loads_no_solver(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test update_loads runs command checks and idle launch without solver."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home.home_mode = QSHomeMode.HOME_MODE_ON.value
    home.finish_setup = AsyncMock(return_value=True)
    home.update_loads_constraints = AsyncMock()
    home._last_solve_done = datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)

    time = datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)
    # QS-304: a real never-acking load with a stale in-flight command.
    load = attach_minimal_load_to_home(
        home, name="load1", time=time, with_constraint=True, load_class=NeverAcksLoad
    )
    load.current_command = CMD_IDLE
    load.running_command = copy_command(CMD_ON, power_consign=1000.0)
    load.running_command_first_launch = time - timedelta(seconds=60)
    load.running_command_last_launch = time - timedelta(seconds=60)
    load.force_relaunch_command = AsyncMock(wraps=load.force_relaunch_command)
    load.update_live_constraints = AsyncMock(return_value=False)
    load.launch_command = AsyncMock(wraps=load.launch_command)
    load.do_probe_state_change = AsyncMock(wraps=load.do_probe_state_change)
    load.get_current_active_constraint = MagicMock(return_value=None)

    home._chargers = []
    home.physical_battery = None
    home._commands = []
    home._battery_commands = []

    await home.update_loads(time)

    load.force_relaunch_command.assert_called()
    load.launch_command.assert_called()
    load.do_probe_state_change.assert_called()


async def test_home_update_loads_finish_setup_false(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test update_loads returns when setup incomplete."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home.home_mode = QSHomeMode.HOME_MODE_ON.value
    home.finish_setup = AsyncMock(return_value=False)

    await home.update_loads(datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC))


async def test_home_update_loads_constraints_runs_loads(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test update_loads_constraints triggers load checks."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home.home_mode = QSHomeMode.HOME_MODE_ON.value
    home.finish_setup = AsyncMock(return_value=True)
    home.force_next_solve = MagicMock()

    load = MagicMock()
    load.qs_enable_device = True
    load.do_run_check_load_activity_and_constraints = AsyncMock(return_value=True)
    disabled_load = MagicMock()
    disabled_load.qs_enable_device = False
    disabled_load.do_run_check_load_activity_and_constraints = AsyncMock(return_value=True)
    home._all_loads = [load, disabled_load]

    await home.update_loads_constraints(datetime(2026, 1, 15, 10, 0, tzinfo=pytz.UTC))

    home.force_next_solve.assert_called()


async def test_home_update_loads_constraints_early_return(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test update_loads_constraints returns when home mode off."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home.home_mode = QSHomeMode.HOME_MODE_OFF.value
    await home.update_loads_constraints(datetime(2026, 1, 15, 10, 0, tzinfo=pytz.UTC))


async def test_home_update_loads_constraints_finish_setup_false(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test update_loads_constraints returns when setup incomplete."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home.home_mode = QSHomeMode.HOME_MODE_ON.value
    home.finish_setup = AsyncMock(return_value=False)
    await home.update_loads_constraints(datetime(2026, 1, 15, 11, 0, tzinfo=pytz.UTC))


async def test_home_prepare_data_for_dump(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test prepare data for debug dump."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    car = SimpleNamespace(
        name="Car A",
        car_tracker="device_tracker.car_a",
        car_odometer_sensor="sensor.car_a_odo",
    )
    car_no_tracker = SimpleNamespace(
        name="Car B",
        car_tracker=None,
        car_odometer_sensor=None,
    )
    person = SimpleNamespace(
        person_entity_id="person.a",
        get_tracker_id=MagicMock(return_value="device_tracker.person_a"),
    )
    home._cars = [car, car_no_tracker]
    home._persons = [person]

    async def load_history_side_effect(hass_ref, entity_id, start_time, end_time, no_attributes=True):
        if entity_id == "device_tracker.person_a":
            return None
        return [SimpleNamespace(entity_id=entity_id, state="home", last_updated=start_time, attributes={})]

    with patch(
        "custom_components.quiet_solar.ha_model.home.load_from_history",
        new=AsyncMock(side_effect=load_history_side_effect),
    ):
        result = await home._prepare_data_for_dump(
            datetime(2026, 1, 15, 8, 0, tzinfo=pytz.UTC),
            datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC),
        )

    assert result[2][0][0] == "Car A"
    assert result[2][1][0] == "Car B"
    assert result[3][0][0] == "person.a"


async def test_home_dump_person_car_data_for_debug(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
    tmp_path,
) -> None:
    """Test debug dump writes via executor."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home._prepare_data_for_dump = AsyncMock(return_value=["start", "end", [], []])
    home._compute_person_needed_time_and_date = MagicMock(
        return_value=(datetime(2026, 1, 15), datetime(2026, 1, 15), datetime(2026, 1, 15, tzinfo=pytz.UTC), False)
    )
    # Scoped: since HA 2026.12 the registries save through the executor too,
    # so a mock left on `hass` breaks their write at teardown.
    with patch.object(home.hass, "async_add_executor_job", AsyncMock()) as executor_job:
        await home.dump_person_car_data_for_debug(
            datetime(2026, 1, 16, 8, 0, tzinfo=pytz.UTC),
            storage_path=str(tmp_path),
        )

    executor_job.assert_called()


async def test_home_update_forecast_probers_flow(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test forecast probers update and recompute flow."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home.home_mode = QSHomeMode.HOME_MODE_ON.value
    home.finish_setup = AsyncMock(return_value=True)
    home.solar_and_consumption_forecast = SimpleNamespace(init_forecasts=AsyncMock(return_value=True))

    home.home_non_controlled_power_forecast_sensor_values_providers = {
        "now": SimpleNamespace(push_and_get=MagicMock(return_value=1.0))
    }
    home.home_solar_forecast_sensor_values_probers = {"now": SimpleNamespace(push_and_get=MagicMock(return_value=2.0))}
    home.home_non_controlled_power_forecast_sensor_values = {}
    home.home_solar_forecast_sensor_values = {}

    # Set physical_solar_plant so the solar_plant property returns it
    mock_solar_plant = SimpleNamespace(update_forecast_probers=AsyncMock())
    home.physical_solar_plant = mock_solar_plant

    person = SimpleNamespace(
        name="Person A",
        should_recompute_history=MagicMock(return_value=True),
    )
    home._persons = [person]

    home.recompute_people_historical_data = AsyncMock()
    home._compute_and_store_person_car_forecasts = AsyncMock()
    home.compute_and_set_best_persons_cars_allocations = AsyncMock()

    prev_time = datetime(2026, 1, 15, 2, 0, tzinfo=pytz.UTC)
    home._last_forecast_probe_time = prev_time

    prev_local_day = datetime(2026, 1, 14)
    next_local_day = datetime(2026, 1, 15)
    home._compute_person_needed_time_and_date = MagicMock(
        side_effect=[
            (prev_local_day, prev_local_day, datetime(2026, 1, 14, tzinfo=pytz.UTC), True),
            (next_local_day, next_local_day, datetime(2026, 1, 15, tzinfo=pytz.UTC), True),
        ]
    )

    await home.update_forecast_probers(datetime(2026, 1, 15, 6, 0, tzinfo=pytz.UTC))

    home.recompute_people_historical_data.assert_called()
    home._compute_and_store_person_car_forecasts.assert_called()
    mock_solar_plant.update_forecast_probers.assert_awaited_once()


async def test_home_update_all_states_handles_solar_exception(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test update_all_states handles solar forecast exceptions."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home.home_mode = QSHomeMode.HOME_MODE_ON.value
    home.finish_setup = AsyncMock(return_value=True)

    solar = MagicMock()
    solar.update_forecast = AsyncMock(side_effect=RuntimeError("boom"))
    home.physical_solar_plant = solar
    home._all_devices = []

    home.solar_and_consumption_forecast = SimpleNamespace(
        init_forecasts=AsyncMock(return_value=False),
        update_consumption_and_forecast_history=AsyncMock(),
    )

    await home.update_all_states(datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC))


async def test_home_update_forecast_probers_early_returns(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test forecast probers early return paths."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home.home_mode = QSHomeMode.HOME_MODE_OFF.value
    await home.update_forecast_probers(datetime(2026, 1, 15, 6, 0, tzinfo=pytz.UTC))

    home.home_mode = QSHomeMode.HOME_MODE_ON.value
    home.finish_setup = AsyncMock(return_value=False)
    await home.update_forecast_probers(datetime(2026, 1, 15, 7, 0, tzinfo=pytz.UTC))

    home.finish_setup = AsyncMock(return_value=True)
    home.solar_and_consumption_forecast = SimpleNamespace(init_forecasts=AsyncMock(return_value=False))
    await home.update_forecast_probers(datetime(2026, 1, 15, 8, 0, tzinfo=pytz.UTC))


async def test_home_best_persons_cars_allocations_fallbacks_and_notify(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test allocation fallbacks and notification path."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    class HashablePerson(SimpleNamespace):
        __hash__ = object.__hash__

    person_selected = HashablePerson(
        name="Person Selected",
        preferred_car=None,
        authorized_cars=["Car Selected"],
        update_person_forecast=MagicMock(return_value=(None, None)),
        get_authorized_cars=MagicMock(return_value=[]),
        notify_of_forecast_if_needed=AsyncMock(),
    )
    person_preferred = HashablePerson(
        name="Person Preferred",
        preferred_car="Car Preferred",
        authorized_cars=["Car Preferred"],
        update_person_forecast=MagicMock(return_value=(None, None)),
        get_authorized_cars=MagicMock(return_value=[]),
        notify_of_forecast_if_needed=AsyncMock(),
    )
    car_authorized = SimpleNamespace(name="Car Authorized")
    person_authorized = HashablePerson(
        name="Person Authorized",
        preferred_car=None,
        authorized_cars=["Car Authorized"],
        update_person_forecast=MagicMock(return_value=(None, None)),
        get_authorized_cars=MagicMock(return_value=[car_authorized]),
        notify_of_forecast_if_needed=AsyncMock(),
    )

    car_selected = SimpleNamespace(
        name="Car Selected",
        current_forecasted_person=None,
        _user_originated={"person_name": "Person Selected"},
        car_is_invited=False,
        charger=_FakeCharger(),
        ha_entities={},
    )
    car_selected.get_user_originated = lambda key, default=None: car_selected._user_originated.get(key, default)
    car_selected.set_user_originated = lambda key, value: car_selected._user_originated.__setitem__(key, value)
    car_selected.has_user_originated = lambda key: key in car_selected._user_originated
    car_selected.clear_user_originated = lambda key: car_selected._user_originated.pop(key, None)
    car_selected._system_person_hold_name = None
    car_selected._system_person_hold_until = None
    car_selected.get_pinned_person_name = lambda time, _c=car_selected: _c.get_user_originated("person_name")
    car_selected.clear_system_person_hold = lambda _c=car_selected: None
    car_force_none = SimpleNamespace(
        name="Car Force None",
        current_forecasted_person=person_preferred,
        _user_originated={"person_name": FORCE_CAR_NO_PERSON_ATTACHED},
        car_is_invited=False,
        charger=_FakeCharger(),
        ha_entities={},
    )
    car_force_none.get_user_originated = lambda key, default=None: car_force_none._user_originated.get(key, default)
    car_force_none.set_user_originated = lambda key, value: car_force_none._user_originated.__setitem__(key, value)
    car_force_none.has_user_originated = lambda key: key in car_force_none._user_originated
    car_force_none.clear_user_originated = lambda key: car_force_none._user_originated.pop(key, None)
    car_force_none._system_person_hold_name = None
    car_force_none._system_person_hold_until = None
    car_force_none.get_pinned_person_name = lambda time, _c=car_force_none: _c.get_user_originated("person_name")
    car_force_none.clear_system_person_hold = lambda _c=car_force_none: None
    car_preferred = SimpleNamespace(
        name="Car Preferred",
        current_forecasted_person=person_selected,
        _user_originated={},
        car_is_invited=False,
        charger=_FakeCharger(),
        ha_entities={},
    )
    car_preferred.get_user_originated = lambda key, default=None: car_preferred._user_originated.get(key, default)
    car_preferred.set_user_originated = lambda key, value: car_preferred._user_originated.__setitem__(key, value)
    car_preferred.has_user_originated = lambda key: key in car_preferred._user_originated
    car_preferred.clear_user_originated = lambda key: car_preferred._user_originated.pop(key, None)
    car_preferred._system_person_hold_name = None
    car_preferred._system_person_hold_until = None
    car_preferred.get_pinned_person_name = lambda time, _c=car_preferred: _c.get_user_originated("person_name")
    car_preferred.clear_system_person_hold = lambda _c=car_preferred: None
    car_authorized = SimpleNamespace(
        name="Car Authorized",
        current_forecasted_person=None,
        _user_originated={},
        car_is_invited=False,
        charger=_FakeCharger(),
        ha_entities={},
    )
    car_authorized.get_user_originated = lambda key, default=None: car_authorized._user_originated.get(key, default)
    car_authorized.set_user_originated = lambda key, value: car_authorized._user_originated.__setitem__(key, value)
    car_authorized.has_user_originated = lambda key: key in car_authorized._user_originated
    car_authorized.clear_user_originated = lambda key: car_authorized._user_originated.pop(key, None)
    car_authorized._system_person_hold_name = None
    car_authorized._system_person_hold_until = None
    car_authorized.get_pinned_person_name = lambda time, _c=car_authorized: _c.get_user_originated("person_name")
    car_authorized.clear_system_person_hold = lambda _c=car_authorized: None

    home._cars = [car_selected, car_force_none, car_preferred, car_authorized]
    home._persons = [person_selected, person_preferred, person_authorized]

    result = await home.compute_and_set_best_persons_cars_allocations(
        time=datetime(2026, 1, 15, 8, 0, tzinfo=pytz.UTC),
        force_update=True,
        do_notify=True,
    )

    assert result
    assert car_selected.current_forecasted_person == person_selected
    # Phase 5 fallback was removed; persons with no forecast don't get assigned
    assert car_preferred.current_forecasted_person is None
    assert car_authorized.current_forecasted_person is None

    person_selected.notify_of_forecast_if_needed.assert_called()


async def test_home_update_loads_error_paths(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test update_loads error and branch handling."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home.home_mode = QSHomeMode.HOME_MODE_ON.value
    home.finish_setup = AsyncMock(return_value=True)
    home.update_loads_constraints = AsyncMock(side_effect=RuntimeError("boom"))
    time_now = datetime(2026, 1, 15, 9, 30, tzinfo=pytz.UTC)
    home._last_solve_done = time_now
    home._commands = []
    home._battery_commands = []
    home.physical_battery = None
    home.compute_non_controlled_forecast = AsyncMock(return_value=[])
    home.get_solar_from_current_forecast = MagicMock(return_value=[])

    # QS-304: real loads — one inactive (no constraint), one active whose
    # live-constraint update blows up. Both carry a stale in-flight command so
    # the relaunch ladder is really exercised.
    inactive_load = attach_minimal_load_to_home(home, name="inactive", load_class=NeverAcksLoad)
    inactive_load.running_command = copy_command(CMD_ON, power_consign=1000.0)
    inactive_load.running_command_num_relaunch = 3
    inactive_load.running_command_first_launch = time_now - timedelta(seconds=60)
    inactive_load.running_command_last_launch = time_now - timedelta(seconds=60)

    active_load = attach_minimal_load_to_home(
        home, name="active", time=time_now, with_constraint=True, load_class=NeverAcksLoad
    )
    active_load.current_command = CMD_IDLE
    active_load.running_command = copy_command(CMD_ON, power_consign=1000.0)
    active_load.running_command_num_relaunch = 3
    active_load.running_command_first_launch = time_now - timedelta(seconds=60)
    active_load.running_command_last_launch = time_now - timedelta(seconds=60)
    active_load.update_live_constraints = AsyncMock(side_effect=RuntimeError("boom"))

    home._chargers = []

    await home.update_loads(time_now)

    # Review fix #01/25: assert BOTH halves the comment claims. The active load
    # keeps being retried rather than deadlocked, and the inactive one (no
    # constraint, so `is_load_active` is False) is still swept by
    # `check_loads_commands` and climbs its own ladder — being inactive exempts a
    # load from the solver, not from command reconciliation.
    assert active_load.running_command is not None
    assert inactive_load.is_load_active(time_now) is False
    assert inactive_load.running_command is not None


async def test_home_update_loads_charger_only(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test update_loads uses charger-only mode list."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home.home_mode = QSHomeMode.HOME_MODE_CHARGER_ONLY.value
    home.finish_setup = AsyncMock(return_value=True)
    home.update_loads_constraints = AsyncMock()
    home._last_solve_done = datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)

    # QS-304: a real load standing in for the charger, so the driver runs the
    # real `check_and_relaunch_command`.
    charger = attach_minimal_load_to_home(home, name="charger")
    charger.current_command = CMD_IDLE
    charger.launch_command = AsyncMock(wraps=charger.launch_command)

    home._chargers = [charger]
    home._all_loads = []
    home.physical_battery = None
    home._commands = []
    home._battery_commands = []

    await home.update_loads(datetime(2026, 1, 15, 9, 45, tzinfo=pytz.UTC))

    # Charger-only mode drives the charger list, and the inactive charger gets
    # pushed back to idle.
    charger.launch_command.assert_awaited()


async def test_home_finish_setup_initializes_devices(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test finish_setup initializes devices and updates states."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    class DummyDevice(HADeviceMixin, AbstractDevice):
        def __init__(self):
            self._enabled = True
            self.home = None
            self.config_entry_initialized = True
            self.root_device_post_home_init = MagicMock()
            self.update_states = AsyncMock()
            self.name = "Dummy"

    dummy_device = DummyDevice()
    error_device = DummyDevice()
    error_device.name = "Boom"
    error_device.update_states = AsyncMock(side_effect=RuntimeError("boom"))
    home._all_devices = [dummy_device]
    home._all_loads = [SimpleNamespace(externally_initialized_constraints=True)]
    home._disabled_devices = []
    home._init_completed = False

    home._all_devices.append(error_device)
    result = await home.finish_setup(datetime(2026, 1, 15, 10, 0, tzinfo=pytz.UTC))

    assert result is True
    dummy_device.root_device_post_home_init.assert_called()
    dummy_device.update_states.assert_called()


async def test_home_finish_setup_refreshes_persons_after_all_restored(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """QS-565 review F-002: a person's prediction reads the other persons'
    histories, so finish_setup forces every person's forecast once every
    device has run its post-home init."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    calls = MagicMock()

    class DummyDevice(HADeviceMixin, AbstractDevice):
        def __init__(self, name: str):
            self._enabled = True
            self.home = None
            self.config_entry_initialized = True
            self.root_device_post_home_init = getattr(calls, f"{name}_post_init")
            self.update_person_forecast = getattr(calls, f"{name}_forecast")
            self.update_states = AsyncMock()
            self.name = name

    person_a = DummyDevice("a")
    person_b = DummyDevice("b")
    home._all_devices = [person_a, person_b]
    home._persons = [person_a, person_b]
    home._all_loads = [SimpleNamespace(externally_initialized_constraints=True)]
    home._disabled_devices = []
    home._init_completed = False

    time = datetime(2026, 1, 15, 10, 0, tzinfo=pytz.UTC)
    assert await home.finish_setup(time) is True

    names = [c[0] for c in calls.mock_calls]
    assert names == ["a_post_init", "b_post_init", "a_forecast", "b_forecast"]
    calls.a_forecast.assert_called_once_with(time, force_update=True)
    calls.b_forecast.assert_called_once_with(time, force_update=True)


async def test_home_recompute_people_historical_data_delta_branch(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test recompute_people_historical_data when not passed limit."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    person = SimpleNamespace(
        name="Person A",
        historical_mileage_data=[("x", 1, "y", 0)],
        has_been_initialized=False,
        update_person_forecast=MagicMock(),
    )
    home._persons = [person]

    home._compute_and_store_person_car_forecasts = AsyncMock()
    home._compute_person_needed_time_and_date = MagicMock(
        return_value=(datetime(2026, 1, 15), datetime(2026, 1, 15), datetime(2026, 1, 15, tzinfo=pytz.UTC), False)
    )

    await home.recompute_people_historical_data(datetime(2026, 1, 15, 8, 0, tzinfo=pytz.UTC))

    assert person.has_been_initialized is True


async def test_home_best_persons_cars_allocations_cost_matrix_branches(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test allocation cost matrix branches."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    car_main = SimpleNamespace(
        name="Car Main",
        current_forecasted_person=None,
        _user_originated={},
        car_is_invited=False,
        charger=_FakeCharger(),
        ha_entities={},
        get_adapt_target_percent_soc_to_reach_range_km=MagicMock(return_value=(False, 40.0, 80.0, 10.0)),
    )
    car_main.get_user_originated = lambda key, default=None: car_main._user_originated.get(key, default)
    car_main.set_user_originated = lambda key, value: car_main._user_originated.__setitem__(key, value)
    car_main.has_user_originated = lambda key: key in car_main._user_originated
    car_main.clear_user_originated = lambda key: car_main._user_originated.pop(key, None)
    car_main._system_person_hold_name = None
    car_main._system_person_hold_until = None
    car_main.get_pinned_person_name = lambda time, _c=car_main: _c.get_user_originated("person_name")
    car_main.clear_system_person_hold = lambda _c=car_main: None
    car_unused = SimpleNamespace(
        name="Car Unused",
        current_forecasted_person=None,
        _user_originated={},
        car_is_invited=False,
        charger=_FakeCharger(),
        ha_entities={},
        get_adapt_target_percent_soc_to_reach_range_km=MagicMock(return_value=(False, 40.0, 80.0, 10.0)),
    )
    car_unused.get_user_originated = lambda key, default=None: car_unused._user_originated.get(key, default)
    car_unused.set_user_originated = lambda key, value: car_unused._user_originated.__setitem__(key, value)
    car_unused.has_user_originated = lambda key: key in car_unused._user_originated
    car_unused.clear_user_originated = lambda key: car_unused._user_originated.pop(key, None)
    car_unused._system_person_hold_name = None
    car_unused._system_person_hold_until = None
    car_unused.get_pinned_person_name = lambda time, _c=car_unused: _c.get_user_originated("person_name")
    car_unused.clear_system_person_hold = lambda _c=car_unused: None

    person = _HashableNS(
        name="Person A",
        preferred_car=None,
        update_person_forecast=MagicMock(return_value=(None, 30.0)),
        get_authorized_cars=MagicMock(return_value=[car_main, SimpleNamespace(name="Other")]),
        notify_of_forecast_if_needed=AsyncMock(),
    )

    home._cars = [car_main, car_unused]
    home._persons = [person]

    with patch(
        "custom_components.quiet_solar.ha_model.home.hungarian_algorithm",
        return_value={0: 0},
    ):
        await home.compute_and_set_best_persons_cars_allocations(
            time=datetime(2026, 1, 15, 8, 0, tzinfo=pytz.UTC),
            force_update=True,
            do_notify=False,
        )

    assert car_main.current_forecasted_person is person


async def test_home_best_persons_cars_allocations_no_allocations(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test allocation with no persons or cars."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home._cars = []
    home._persons = []

    result = await home.compute_and_set_best_persons_cars_allocations(
        time=None,
        force_update=True,
        do_notify=False,
    )

    assert result == {}


async def test_home_update_all_states_device_error_logging(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test update_all_states handles AbstractDevice errors."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home.home_mode = QSHomeMode.HOME_MODE_ON.value
    home.finish_setup = AsyncMock(return_value=True)
    home.physical_solar_plant = None

    class DummyAbstract(AbstractDevice):
        async def update_states(self, time):  # type: ignore[override]
            raise RuntimeError("boom")

    device = DummyAbstract(name="Device", device_type=None, home=home)
    home._all_devices = [device]
    home.solar_and_consumption_forecast = SimpleNamespace(
        init_forecasts=AsyncMock(return_value=False),
        update_consumption_and_forecast_history=AsyncMock(),
    )

    await home.update_all_states(datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC))


async def test_home_update_loads_home_mode_sensors_only(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test update_loads returns when in sensors-only mode."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home.home_mode = QSHomeMode.HOME_MODE_SENSORS_ONLY.value
    await home.update_loads(datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC))


async def test_home_best_persons_cars_allocations_skip_cases(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test allocation skip branches for invited and preset cars."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    invited_car = SimpleNamespace(
        name="Invited",
        current_forecasted_person=None,
        _user_originated={},
        car_is_invited=True,
        charger=_FakeCharger(),
        ha_entities={},
    )
    invited_car.get_user_originated = lambda key, default=None: invited_car._user_originated.get(key, default)
    invited_car.set_user_originated = lambda key, value: invited_car._user_originated.__setitem__(key, value)
    invited_car.has_user_originated = lambda key: key in invited_car._user_originated
    invited_car.clear_user_originated = lambda key: invited_car._user_originated.pop(key, None)
    invited_car._system_person_hold_name = None
    invited_car._system_person_hold_until = None
    invited_car.get_pinned_person_name = lambda time, _c=invited_car: _c.get_user_originated("person_name")
    invited_car.clear_system_person_hold = lambda _c=invited_car: None
    preset_car = SimpleNamespace(
        name="Preset",
        current_forecasted_person=SimpleNamespace(name="PresetPerson"),
        _user_originated={},
        car_is_invited=False,
        charger=_FakeCharger(),
        ha_entities={},
    )
    preset_car.get_user_originated = lambda key, default=None: preset_car._user_originated.get(key, default)
    preset_car.set_user_originated = lambda key, value: preset_car._user_originated.__setitem__(key, value)
    preset_car.has_user_originated = lambda key: key in preset_car._user_originated
    preset_car.clear_user_originated = lambda key: preset_car._user_originated.pop(key, None)
    preset_car._system_person_hold_name = None
    preset_car._system_person_hold_until = None
    preset_car.get_pinned_person_name = lambda time, _c=preset_car: _c.get_user_originated("person_name")
    preset_car.clear_system_person_hold = lambda _c=preset_car: None
    home._cars = [invited_car, preset_car]
    home._persons = []

    result = await home.compute_and_set_best_persons_cars_allocations(
        time=datetime(2026, 1, 15, 8, 0, tzinfo=pytz.UTC),
        force_update=True,
        do_notify=False,
    )

    assert result == {}


async def test_home_finish_setup_returns_false_on_uninitialized_load(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test finish_setup returns False when constraints uninitialized."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    home._all_devices = [SimpleNamespace(config_entry_initialized=True)]
    home._all_loads = [SimpleNamespace(externally_initialized_constraints=False)]
    home._disabled_devices = []
    home._init_completed = False

    result = await home.finish_setup(datetime(2026, 1, 15, 10, 0, tzinfo=pytz.UTC))
    assert result is False


async def test_home_sensor_state_getters_and_battery_helpers(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test sensor state getters and battery helpers."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    home.home_mode = QSHomeMode.HOME_MODE_ON.value

    time_now = datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)
    home.home_consumption = 50.0
    home.home_available_power = 10.0
    home.grid_consumption_power = 5.0

    assert home.home_consumption_sensor_state_getter("x", time_now)[1] == 50.0
    assert home.home_available_power_sensor_state_getter("x", time_now)[1] == 10.0
    assert home.grid_consumption_power_sensor_state_getter("x", time_now)[1] == 5.0

    battery = MagicMock()
    battery.charge_discharge_sensor = "sensor.battery_power"
    battery.get_state_history_data = MagicMock(return_value=[(time_now, 1.0, {})])
    battery.battery_can_discharge = MagicMock(return_value=True)
    home.physical_battery = battery

    assert home.battery_can_discharge() is True
    assert home.get_battery_charge_values(60, time_now)


async def test_home_power_helpers(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test power helper computations."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    home.home_mode = QSHomeMode.HOME_MODE_ON.value

    home.physical_solar_plant = QSSolar(hass=hass, config_entry={}, name="test_solar_production")
    home.physical_solar_plant.solar_production = 1500.0
    home.physical_solar_plant.solar_max_output_power_value = 1000

    assert home.get_current_over_clamp_production_power() == 500.0

    battery = SimpleNamespace(
        is_dc_coupled=True,
        battery_get_current_possible_max_discharge_power=MagicMock(return_value=200.0),
    )
    home.physical_battery = battery
    home.physical_solar_plant.solar_production = 300.0
    home.physical_solar_plant.solar_max_output_power_value = 2000.0
    assert home.get_current_maximum_production_output_power() == 500.0


async def test_home_max_available_production_dc_coupled(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """DC-coupled battery: production capped at solar inverter max."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    home.home_mode = QSHomeMode.HOME_MODE_ON.value

    home.physical_solar_plant = QSSolar(hass=hass, config_entry={}, name="solar")
    home.physical_solar_plant.solar_production = 8000.0
    home.physical_solar_plant.solar_max_output_power_value = 12000.0

    battery = SimpleNamespace(
        is_dc_coupled=True,
        battery_can_discharge=MagicMock(return_value=True),
        get_max_discharging_power=MagicMock(return_value=5000.0),
    )
    home.physical_battery = battery

    result = home.get_home_max_available_production_power()
    # DC: solar(8000) + battery(5000) = 13000 → capped at inverter max 12000
    assert result == 12000.0


async def test_home_max_available_production_ac_coupled(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """AC-coupled battery: battery adds on top of solar inverter."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    home.home_mode = QSHomeMode.HOME_MODE_ON.value

    home.physical_solar_plant = QSSolar(hass=hass, config_entry={}, name="solar")
    home.physical_solar_plant.solar_production = 8000.0
    home.physical_solar_plant.solar_max_output_power_value = 12000.0

    battery = SimpleNamespace(
        is_dc_coupled=False,
        battery_can_discharge=MagicMock(return_value=True),
        get_max_discharging_power=MagicMock(return_value=5000.0),
    )
    home.physical_battery = battery

    result = home.get_home_max_available_production_power()
    # AC: min(solar 8000, max 12000) + battery 5000 = 13000 (not capped at 12000!)
    assert result == 13000.0


async def test_home_max_available_production_no_battery(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """No battery: production equals solar only, capped at inverter max."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    home.home_mode = QSHomeMode.HOME_MODE_ON.value

    home.physical_solar_plant = QSSolar(hass=hass, config_entry={}, name="solar")
    home.physical_solar_plant.solar_production = 15000.0
    home.physical_solar_plant.solar_max_output_power_value = 12000.0
    home.physical_battery = None

    result = home.get_home_max_available_production_power()
    # No battery, solar capped at inverter max
    assert result == 12000.0


async def test_home_forecast_getters_without_sources(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Test forecast getters when no forecast sources exist."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    assert home.get_non_controlled_consumption_from_current_forecast_getter(
        datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)
    ) == (None, None)
    assert home.get_non_controlled_consumption_best_stored_value_getter(
        datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)
    ) == (None, None)
    assert home.get_solar_from_current_forecast_getter(datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)) == (None, None)
    assert home.get_solar_from_current_forecast(datetime(2026, 1, 15, 9, 0, tzinfo=pytz.UTC)) == []


async def test_update_loads_constraints_resets_daily_on_day_change(
    hass: HomeAssistant,
    setup_home_entry: ConfigEntry,
    setup_charger_entry: ConfigEntry,
) -> None:
    """Test that update_loads_constraints resets num_on_off when the day changes."""
    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home
    home.home_mode = QSHomeMode.HOME_MODE_ON.value
    home._init_completed = True

    assert len(home._all_loads) > 0
    load = home._all_loads[0]

    load.externally_initialized_constraints = True
    load.config_entry_initialized = True

    yesterday_utc = datetime(2026, 1, 19, 20, 0, tzinfo=pytz.UTC)
    load.last_check_update = yesterday_utc
    load.num_on_off = 5

    time_now = datetime(2026, 1, 20, 20, 0, tzinfo=pytz.UTC)

    await home.update_loads_constraints(time_now)

    assert load.num_on_off == 0


async def test_home_allocation_clears_stale_unauthorized_manual_assignment(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Allocation clears a manual car->person assignment when person is not authorized (home.py:2222-2228)."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    class HashablePerson(SimpleNamespace):
        __hash__ = object.__hash__

    # Person exists but is NOT authorized for the car
    person_stale = HashablePerson(
        name="Stale Person",
        preferred_car=None,
        authorized_cars=[],  # car not in authorized list
        update_person_forecast=MagicMock(return_value=(None, None)),
        get_authorized_cars=MagicMock(return_value=[]),
        notify_of_forecast_if_needed=AsyncMock(),
    )

    car_stale = SimpleNamespace(
        name="Stale Car",
        current_forecasted_person=None,
        _user_originated={"person_name": "Stale Person"},
        car_is_invited=False,
        charger=_FakeCharger(),
        ha_entities={},
    )
    car_stale.get_user_originated = lambda key, default=None: car_stale._user_originated.get(key, default)
    car_stale.set_user_originated = lambda key, value: car_stale._user_originated.__setitem__(key, value)
    car_stale.has_user_originated = lambda key: key in car_stale._user_originated
    car_stale.clear_user_originated = lambda key: car_stale._user_originated.pop(key, None)
    car_stale._system_person_hold_name = None
    car_stale._system_person_hold_until = None
    car_stale.get_pinned_person_name = lambda time, _c=car_stale: _c.get_user_originated("person_name")
    car_stale.clear_system_person_hold = lambda _c=car_stale: None
    car_stale.clear_all_user_originated = lambda: car_stale._user_originated.clear()

    home._cars = [car_stale]
    home._persons = [person_stale]

    result = await home.compute_and_set_best_persons_cars_allocations(
        time=datetime(2026, 1, 15, 8, 0, tzinfo=pytz.UTC),
        force_update=True,
        do_notify=True,
    )

    # The stale manual assignment should have been cleared
    assert car_stale._user_originated.get("person_name") is None


async def test_home_allocation_rejects_unauthorized_hungarian_assignment(
    hass: HomeAssistant,
    home_config_entry: ConfigEntry,
) -> None:
    """Allocation rejects unauthorized pair from Hungarian algorithm when raw_energy==0.0 (home.py:2314-2319)."""
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()

    data_handler = hass.data[DOMAIN][DATA_HANDLER]
    home = data_handler.home

    class HashablePerson(SimpleNamespace):
        __hash__ = object.__hash__

    person = HashablePerson(
        name="Person X",
        preferred_car=None,
        authorized_cars=["Car X"],
        update_person_forecast=MagicMock(return_value=(datetime(2026, 1, 15, 18, 0, tzinfo=pytz.UTC), 50.0)),
        get_authorized_cars=MagicMock(return_value=[]),  # returns no authorized cars -> raw_energy stays 0.0
        notify_of_forecast_if_needed=AsyncMock(),
    )

    car = SimpleNamespace(
        name="Car X",
        current_forecasted_person=None,
        _user_originated={},
        car_is_invited=False,
        charger=_FakeCharger(),
        ha_entities={},
    )
    car.get_user_originated = lambda key, default=None: car._user_originated.get(key, default)
    car.set_user_originated = lambda key, value: car._user_originated.__setitem__(key, value)
    car.has_user_originated = lambda key: key in car._user_originated
    car.clear_user_originated = lambda key: car._user_originated.pop(key, None)
    car._system_person_hold_name = None
    car._system_person_hold_until = None
    car.get_pinned_person_name = lambda time, _c=car: _c.get_user_originated("person_name")
    car.clear_system_person_hold = lambda _c=car: None

    home._cars = [car]
    home._persons = [person]

    # raw_energy will be all zeros (person.get_authorized_cars returns [])
    # hungarian_algorithm will still return {0: 0} assigning person to car
    # The code should reject it because raw_energy[0, 0] == 0.0
    result = await home.compute_and_set_best_persons_cars_allocations(
        time=datetime(2026, 1, 15, 8, 0, tzinfo=pytz.UTC),
        force_update=True,
        do_notify=True,
    )

    # Car should NOT have the person assigned
    assert car.current_forecasted_person is None


# ---------------------------------------------------------------------------
# QS-457 — battery launch gate (D2c), load gate (D13); QS-491 — re-check (D4), release (D5)
# ---------------------------------------------------------------------------

_QS457_T0 = datetime(2026, 1, 15, 22, 0, tzinfo=pytz.UTC)
_GRID_NUMBER = "number.qs457_grid_charge"


async def _qs457_home_with_battery(hass: HomeAssistant, home_config_entry: ConfigEntry, grid_reading: str = "0"):
    from homeassistant.const import CONF_NAME

    from custom_components.quiet_solar.const import (
        CONF_BATTERY_CAPACITY,
        CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER,
        CONF_BATTERY_MAX_CHARGE_POWER_VALUE,
        CONF_IS_3P,
        CONF_MONO_PHASE,
    )
    from custom_components.quiet_solar.ha_model.battery import QSBattery

    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    home = hass.data[DOMAIN][DATA_HANDLER].home
    home.home_mode = QSHomeMode.HOME_MODE_ON.value

    entry = MockConfigEntry(domain=DOMAIN, data={}, entry_id="qs457_battery", title="battery: gate")
    battery = QSBattery(
        hass=hass,
        config_entry=entry,
        home=home,
        **{
            CONF_NAME: "Gate Battery",
            CONF_BATTERY_CAPACITY: 10000,
            CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 6000,
            CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER: _GRID_NUMBER,
            CONF_IS_3P: False,
            CONF_MONO_PHASE: 1,
        },
    )
    hass.states.async_set(_GRID_NUMBER, grid_reading, {"unit_of_measurement": "W", "min": 0, "step": 1})
    battery.launch_command = AsyncMock()
    battery.execute_command = AsyncMock()
    battery.father_device = home
    home.physical_battery = battery
    return home, battery


def _force(power: float):
    from custom_components.quiet_solar.home_model.commands import CMD_FORCE_CHARGE

    return copy_command(CMD_FORCE_CHARGE, power_consign=power)


@pytest.mark.parametrize("case", ["refused", "accepted", "after_device_charge_ended", "from_measured_reading"])
async def test_force_charge_launch_gated_by_amps(
    hass: HomeAssistant, home_config_entry: ConfigEntry, caplog, case: str
) -> None:
    """AC-15: a force charge is amps-gated at launch; refused → dropped with a FORBID warning."""
    reading = "3000" if case == "from_measured_reading" else "0"
    home, battery = await _qs457_home_with_battery(hass, home_config_entry, grid_reading=reading)
    new_power = 4000.0 if case == "from_measured_reading" else 3000.0
    if case in ("after_device_charge_ended", "from_measured_reading"):
        battery.current_command = _force(3000.0)
    acceptable = case != "refused"
    home.is_delta_current_acceptable = MagicMock(return_value=(acceptable, [0.0, 0.0, 0.0]))
    home._battery_commands = [(_QS457_T0, _force(new_power))]

    delta = await home._launch_battery_command(_QS457_T0)

    assert home._battery_commands == []
    gate_delta = home.is_delta_current_acceptable.call_args.kwargs["delta_amps"]
    expected_w = 1000.0 if case == "from_measured_reading" else 3000.0
    assert gate_delta[0] == pytest.approx(expected_w / home.voltage)
    if case == "refused":
        battery.launch_command.assert_not_awaited()
        assert "FORBID battery command" in caplog.text
        assert delta == [0, 0, 0]
    else:
        battery.launch_command.assert_awaited_once()
        assert delta[0] == pytest.approx(expected_w / home.voltage)


async def test_battery_reduction_skips_gate(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """AC-15: stopping a running force charge is never blocked by the gate."""
    from custom_components.quiet_solar.home_model.commands import CMD_GREEN_CHARGE_AND_DISCHARGE

    home, battery = await _qs457_home_with_battery(hass, home_config_entry, grid_reading="3000")
    battery.current_command = _force(3000.0)
    home.is_delta_current_acceptable = MagicMock(return_value=(False, [9.0, 0.0, 0.0]))
    home._battery_commands = [(_QS457_T0, copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE))]

    delta = await home._launch_battery_command(_QS457_T0)

    home.is_delta_current_acceptable.assert_not_called()
    battery.launch_command.assert_awaited_once()
    assert delta == [0, 0, 0]


async def test_force_charge_delta_carried_to_loads(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """AC-15: an accepted positive battery delta starts the load loop's delta."""
    home, battery = await _qs457_home_with_battery(hass, home_config_entry)
    home.finish_setup = AsyncMock(return_value=True)
    home.update_loads_constraints = AsyncMock()
    home._last_solve_done = _QS457_T0
    load = attach_minimal_load_to_home(home, name="gate_load", time=_QS457_T0, with_constraint=True)
    load.current_command = CMD_IDLE
    load.update_live_constraints = AsyncMock(return_value=False)
    load.launch_command = AsyncMock()
    home._chargers = []
    home.is_delta_current_acceptable = MagicMock(return_value=(True, [0.0, 0.0, 0.0]))
    home._battery_commands = [(_QS457_T0, _force(2300.0))]
    home._commands = [(load, [(_QS457_T0, copy_command(CMD_ON, power_consign=2300.0))])]

    await home.update_loads(_QS457_T0)

    deltas = [c.kwargs["delta_amps"] for c in home.is_delta_current_acceptable.call_args_list]
    assert deltas[0][0] == pytest.approx(10.0)
    load_amps = load.get_phase_amps_from_power_for_budgeting(2300.0)
    assert sum(deltas[1]) == pytest.approx(10.0 + sum(load_amps))
    load.launch_command.assert_awaited()


async def _qs457_load_home(hass: HomeAssistant, home_config_entry: ConfigEntry, current_power: float | None):
    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    home = hass.data[DOMAIN][DATA_HANDLER].home
    home.home_mode = QSHomeMode.HOME_MODE_ON.value
    home.finish_setup = AsyncMock(return_value=True)
    home.update_loads_constraints = AsyncMock()
    home._last_solve_done = _QS457_T0
    home.physical_battery = None
    home._chargers = []
    home._battery_commands = []
    load = attach_minimal_load_to_home(home, name="gated_load", time=_QS457_T0, with_constraint=True)
    load.current_command = CMD_IDLE if current_power is None else copy_command(CMD_ON, power_consign=current_power)
    load.update_live_constraints = AsyncMock(return_value=False)
    load.launch_command = AsyncMock()
    return home, load


async def test_load_launch_refused_by_amps_gate(hass: HomeAssistant, home_config_entry: ConfigEntry, caplog) -> None:
    """AC-19: a refused load command is dropped; the next due one is measured from current_command."""
    home, load = await _qs457_load_home(hass, home_config_entry, current_power=None)
    first = copy_command(CMD_ON, power_consign=2000.0)
    second = copy_command(CMD_ON, power_consign=1000.0)
    home.is_delta_current_acceptable = MagicMock(side_effect=[(False, [1.0, 0, 0]), (True, [0, 0, 0])])
    home._commands = [(load, [(_QS457_T0, first), (_QS457_T0, second)])]

    await home.update_loads(_QS457_T0)

    assert "FORBID Set load command" in caplog.text
    deltas = [c.kwargs["delta_amps"] for c in home.is_delta_current_acceptable.call_args_list]
    assert len(deltas) == 2
    # measured from IDLE (the current command), not from the refused 2000 W
    assert sum(deltas[1]) == pytest.approx(sum(load.get_phase_amps_from_power_for_budgeting(1000.0)))
    launched = [c.args[1] for c in load.launch_command.call_args_list if c.args[1].power_consign > 0]
    assert launched == [second]


async def test_load_launch_accepted_by_amps_gate(hass: HomeAssistant, home_config_entry: ConfigEntry) -> None:
    """AC-19: an accepted load command is launched."""
    home, load = await _qs457_load_home(hass, home_config_entry, current_power=None)
    command = copy_command(CMD_ON, power_consign=2000.0)
    home.is_delta_current_acceptable = MagicMock(return_value=(True, [0, 0, 0]))
    home._commands = [(load, [(_QS457_T0, command)])]

    await home.update_loads(_QS457_T0)

    home.is_delta_current_acceptable.assert_called_once()
    assert any(c.args[1] == command for c in load.launch_command.call_args_list)


@pytest.mark.parametrize("new_power", [1000.0, 0.0])
async def test_load_reduction_launches_when_over_limit(
    hass: HomeAssistant, home_config_entry: ConfigEntry, new_power: float
) -> None:
    """AC-19: a reduction (or a 0 W command) launches even while the group is over its limit."""
    home, load = await _qs457_load_home(hass, home_config_entry, current_power=2000.0)
    command = copy_command(CMD_ON, power_consign=new_power)
    home.is_delta_current_acceptable = MagicMock(return_value=(False, [5.0, 5.0, 5.0]))
    home._commands = [(load, [(_QS457_T0, command)])]

    await home.update_loads(_QS457_T0)

    home.is_delta_current_acceptable.assert_not_called()
    assert any(c.args[1] == command for c in load.launch_command.call_args_list)


# ---------------------------------------------------------------------------
# QS-491 — the battery through the real command pipeline: re-check (D4), release (D5), unload (D8)
# ---------------------------------------------------------------------------

_QS491_MAX_DISCHARGE = "number.qs491_max_discharge"
_QS491_MAX_CHARGE = "number.qs491_max_charge"
_QS491_W = {"unit_of_measurement": "W"}
_QS491_GRID_ATTRS = {"unit_of_measurement": "W", "min": 0, "step": 1}


@pytest.fixture
def qs491_service_calls():
    """Record number.set_value calls as (entity_id, value)."""
    from homeassistant.core import ServiceRegistry

    recorded: list[tuple[str, float]] = []

    async def record_only(self, domain, service, service_data=None, **kwargs):
        data = service_data or {}
        if service == "set_value":
            recorded.append((data.get("entity_id"), data.get("value")))

    with patch.object(ServiceRegistry, "async_call", record_only):
        yield recorded


def _qs491_grid_writes(calls: list[tuple[str, float]]) -> list[float]:
    return [v for e, v in calls if e == _GRID_NUMBER]


def _qs491_t(seconds: float) -> datetime:
    return _QS457_T0 + timedelta(seconds=seconds)


async def _qs491_home_with_real_battery(
    hass: HomeAssistant, home_config_entry: ConfigEntry, *, grid_reading: str = "0", with_limit_numbers: bool = False
):
    """A home with a QSBattery that keeps the real launch / probe / execute pipeline."""
    from homeassistant.const import CONF_NAME

    from custom_components.quiet_solar.const import (
        CONF_BATTERY_CAPACITY,
        CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER,
        CONF_BATTERY_MAX_CHARGE_POWER_NUMBER,
        CONF_BATTERY_MAX_CHARGE_POWER_VALUE,
        CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER,
        CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE,
        CONF_IS_3P,
        CONF_MONO_PHASE,
    )
    from custom_components.quiet_solar.ha_model.battery import QSBattery

    await hass.config_entries.async_setup(home_config_entry.entry_id)
    await hass.async_block_till_done()
    home = hass.data[DOMAIN][DATA_HANDLER].home
    home.home_mode = QSHomeMode.HOME_MODE_ON.value

    conf = {
        CONF_NAME: "Real Battery",
        CONF_BATTERY_CAPACITY: 10000,
        CONF_BATTERY_MAX_CHARGE_POWER_VALUE: 6000,
        CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE: 5000,
        CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER: _GRID_NUMBER,
        CONF_IS_3P: False,
        CONF_MONO_PHASE: 1,
    }
    if with_limit_numbers:
        conf[CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER] = _QS491_MAX_DISCHARGE
        conf[CONF_BATTERY_MAX_CHARGE_POWER_NUMBER] = _QS491_MAX_CHARGE
        hass.states.async_set(_QS491_MAX_DISCHARGE, "0", _QS491_W)
        hass.states.async_set(_QS491_MAX_CHARGE, "6000", _QS491_W)
    entry = MockConfigEntry(domain=DOMAIN, data={}, entry_id="qs491_battery", title="battery: real")
    battery = QSBattery(hass=hass, config_entry=entry, home=home, **conf)
    hass.states.async_set(_GRID_NUMBER, grid_reading, _QS491_GRID_ATTRS)
    battery.father_device = home
    home.physical_battery = battery
    home._battery_commands = []
    home.is_delta_current_acceptable = MagicMock(return_value=(True, [0.0, 0.0, 0.0]))
    return home, battery


@pytest.mark.parametrize(
    "case",
    [
        "charge_ended",
        "hand_set",
        "stop_on_full_battery",
        "in_flight",
        "stacked",
        "untrusted",
        "full",
        "gate_refused",
        "hook_raises",
        "limit_number_only",
    ],
)
async def test_battery_recheck_current_command(
    hass: HomeAssistant, home_config_entry: ConfigEntry, qs491_service_calls, caplog, case: str
) -> None:
    """QS-491 AC-7 (D4): with no command due, the confirmed command is re-launched when the number lost it."""
    import logging

    from custom_components.quiet_solar.home_model.commands import CMD_GREEN_CHARGE_AND_DISCHARGE

    reading = {"hand_set": "1500", "stop_on_full_battery": "8000", "limit_number_only": "3000"}.get(case, "0")
    home, battery = await _qs491_home_with_real_battery(
        hass, home_config_entry, grid_reading=reading, with_limit_numbers=case == "limit_number_only"
    )
    green = copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE)
    battery.current_command = green if case == "hand_set" else _force(3000.0)
    battery.is_value_full = MagicMock(return_value=case in ("stop_on_full_battery", "full"))
    if case == "stop_on_full_battery":
        battery.qs_battery_grid_charge_off_peak = False
    elif case == "in_flight":
        battery.running_command = _force(2000.0)
        battery.running_command_last_launch = _QS457_T0
    elif case == "stacked":
        battery._stacked_command = _force(2000.0)
    elif case == "untrusted":
        battery._grid_charge_last_write_time = _qs491_t(-10)
    elif case == "gate_refused":
        home.is_delta_current_acceptable = MagicMock(return_value=(False, [1.0, 0.0, 0.0]))
    elif case == "hook_raises":
        battery.probe_if_current_command_still_set = AsyncMock(side_effect=RuntimeError("boom"))
    elif case == "limit_number_only":
        # the force-charge floor is off on the discharge number: never re-checked
        hass.states.async_set(_QS491_MAX_DISCHARGE, "5000", _QS491_W)
    home._battery_release_pending = True

    with caplog.at_level(logging.DEBUG):
        delta = await home._launch_battery_command(_QS457_T0)

    assert home._battery_release_pending is False
    expected = {"charge_ended": [3000], "hand_set": [0], "stop_on_full_battery": [0]}.get(case, [])
    assert _qs491_grid_writes(qs491_service_calls) == expected
    if case == "charge_ended":
        assert battery.running_command == _force(3000.0)
        assert delta[0] == pytest.approx(3000.0 / home.voltage)
        return
    if expected:
        assert battery.running_command == battery.current_command
        assert delta == [0, 0, 0]
        return
    assert delta == [0, 0, 0]
    assert battery.running_command == (_force(2000.0) if case == "in_flight" else None)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING and "FORBID" in r.getMessage()]
    if case == "gate_refused":
        assert "FORBID battery command" in caplog.text
    if case == "hook_raises":
        assert "Error while re-checking command" in caplog.text


@pytest.mark.parametrize("why_zero", ["switch_off", "stop_only"])
async def test_battery_recheck_stop_gated_on_asserted_value(
    hass: HomeAssistant, home_config_entry: ConfigEntry, qs491_service_calls, why_zero: str
) -> None:
    """QS-491 F-001: a confirmed force charge that now asserts 0 is a reduction — never refused, no phantom delta."""
    home, battery = await _qs491_home_with_real_battery(hass, home_config_entry, grid_reading="1000")
    if why_zero == "switch_off":
        battery.qs_battery_grid_charge_off_peak = False
    else:
        hass.states.async_set(_GRID_NUMBER, "1000", {"unit_of_measurement": "W", "min": 0, "max": 20})
    battery.current_command = _force(3000.0)
    battery.is_value_full = MagicMock(return_value=False)
    home.is_delta_current_acceptable = MagicMock(return_value=(False, [9.0, 0.0, 0.0]))

    delta = await home._launch_battery_command(_QS457_T0)

    home.is_delta_current_acceptable.assert_not_called()
    assert delta == [0, 0, 0]
    assert _qs491_grid_writes(qs491_service_calls) == [0]


async def test_battery_recheck_escalates(
    hass: HomeAssistant, home_config_entry: ConfigEntry, qs491_service_calls, caplog
) -> None:
    """QS-491 AC-7: a number that never complies climbs the standard ladder to the lost-control clock."""
    home, battery = await _qs491_home_with_real_battery(hass, home_config_entry, grid_reading="0")
    battery.current_command = _force(3000.0)
    battery.is_value_full = MagicMock(return_value=False)

    await home._launch_battery_command(_QS457_T0)
    assert _qs491_grid_writes(qs491_service_calls) == [3000]

    elapsed = 0.0
    for rung in range(1, 7):
        assert battery.unresponsive_since is None
        elapsed += 50 * rung + 1
        await battery.check_and_relaunch_command(_qs491_t(elapsed))
        assert battery.running_command_num_relaunch == rung

    assert battery.unresponsive_since == _qs491_t(elapsed)
    assert "Lost control of load" in caplog.text
    # every relaunch re-wrote the consign the device refuses
    assert _qs491_grid_writes(qs491_service_calls) == [3000] * 7


def _qs491_release_start(battery, state: str) -> None:
    from custom_components.quiet_solar.home_model.commands import CMD_IDLE as IDLE

    if state == "confirmed":
        battery.current_command = _force(3000.0)
    elif state == "in_flight":
        battery.running_command = _force(3000.0)
    elif state == "in_flight_over_idle":
        battery.current_command = copy_command(IDLE)
        battery.running_command = _force(3000.0)
    elif state in ("idle_in_flight_over_force", "idle_in_flight_force_stacked"):
        battery.running_command = copy_command(IDLE)
        if state == "idle_in_flight_over_force":
            battery.current_command = _force(3000.0)
        else:
            battery.current_command = copy_command(IDLE)
            battery._stacked_command = _force(3000.0)
    elif state == "given_up":
        battery.prev_command = _force(3000.0)
    if battery.running_command is not None:
        battery.running_command_first_launch = _qs491_t(-60)
        battery.running_command_last_launch = _qs491_t(-60)
        if not battery.running_command.is_off_or_idle():
            # a force charge already climbing the ladder, its lost-control clock running
            battery.running_command_num_relaunch = 3
            battery.unresponsive_since = _qs491_t(-600)


def _qs491_stub_solve_path(home) -> None:
    home.finish_setup = AsyncMock(return_value=True)
    home.update_loads_constraints = AsyncMock()
    home.check_loads_commands = AsyncMock(return_value=True)
    home._last_solve_done = _QS457_T0
    home._chargers = []


@pytest.mark.parametrize(
    "state",
    [
        "confirmed",
        "in_flight",
        "in_flight_over_idle",
        "idle_in_flight_over_force",
        "idle_in_flight_force_stacked",
        "given_up",
    ],
)
@pytest.mark.parametrize(
    "mode",
    [
        QSHomeMode.HOME_MODE_OFF.value,
        QSHomeMode.HOME_MODE_SENSORS_ONLY.value,
        QSHomeMode.HOME_MODE_CHARGER_ONLY.value,
        QSHomeMode.HOME_MODE_NO_SOLAR_NO_BATTERY.value,
    ],
)
async def test_home_mode_release_battery(
    hass: HomeAssistant, home_config_entry: ConfigEntry, qs491_service_calls, mode: str, state: str
) -> None:
    """QS-491 AC-9 (D5): a home mode that does not drive the battery releases it once, then leaves it alone."""
    home, battery = await _qs491_home_with_real_battery(
        hass, home_config_entry, grid_reading="3000", with_limit_numbers=True
    )
    _qs491_stub_solve_path(home)
    _qs491_release_start(battery, state)
    home.home_mode = mode

    await home.update_loads(_QS457_T0)

    assert home._battery_release_pending is True
    # the in-flight force charge is dropped: no rung, no lost-control clock inherited
    assert battery.running_command == CMD_IDLE
    # a release already in flight was relaunched once this cycle; a fresh one starts at rung 0
    assert battery.running_command_num_relaunch == (1 if state.startswith("idle_in_flight") else 0)
    assert battery.unresponsive_since is None
    assert battery._stacked_command is None
    assert _qs491_grid_writes(qs491_service_calls) == [0]
    assert (_QS491_MAX_DISCHARGE, 5000) in qs491_service_calls

    # the device echoes the grid number and the max charge, the discharge limit one cycle late
    hass.states.async_set(_GRID_NUMBER, "0", _QS491_GRID_ATTRS)
    await home.update_loads(_qs491_t(31))
    assert battery.running_command == CMD_IDLE
    hass.states.async_set(_QS491_MAX_DISCHARGE, "5000", _QS491_W)
    await home.update_loads(_qs491_t(40))
    assert battery.current_command == CMD_IDLE
    assert battery.running_command is None

    await home.update_loads(_qs491_t(45))
    assert home._battery_release_pending is False

    # later cycles write nothing: a manual value is left alone
    hass.states.async_set(_GRID_NUMBER, "1500", _QS491_GRID_ATTRS)
    await home.update_loads(_qs491_t(400))
    await home.update_loads(_qs491_t(900))
    assert _qs491_grid_writes(qs491_service_calls) == [0]
    assert all(v != 3000 for _e, v in qs491_service_calls)


async def test_home_mode_release_relaunched_after_give_up(
    hass: HomeAssistant, home_config_entry: ConfigEntry, qs491_service_calls
) -> None:
    """QS-491 AC-9 (D5): after an invalid-probe give-up of the release, it is launched again."""
    from homeassistant.const import STATE_UNAVAILABLE

    home, battery = await _qs491_home_with_real_battery(hass, home_config_entry, grid_reading="3000")
    battery.current_command = _force(3000.0)
    home.home_mode = QSHomeMode.HOME_MODE_OFF.value

    hass.states.async_set(_GRID_NUMBER, STATE_UNAVAILABLE)
    for k in range(10):
        await home.update_loads(_qs491_t(4 * k))
    # the tenth invalid probe gave the release up: nothing in flight, nothing confirmed
    assert battery.running_command is None
    assert battery.current_command is None
    assert home._battery_release_pending is True

    hass.states.async_set(_GRID_NUMBER, "3000", _QS491_GRID_ATTRS)
    await home.update_loads(_qs491_t(60))
    assert battery.running_command == CMD_IDLE
    assert _qs491_grid_writes(qs491_service_calls) == [0]


@pytest.mark.parametrize("case", ["never_commanded", "confirmed_idle", "home_mode_none", "disabled"])
async def test_home_mode_release_skips_never_commanded_battery(
    hass: HomeAssistant, home_config_entry: ConfigEntry, qs491_service_calls, case: str
) -> None:
    """QS-491 AC-9 (D5): a battery with no command of record is never written; nothing runs without a mode."""
    home, battery = await _qs491_home_with_real_battery(hass, home_config_entry, grid_reading="3000")
    home.home_mode = None if case == "home_mode_none" else QSHomeMode.HOME_MODE_SENSORS_ONLY.value
    if case == "confirmed_idle":
        battery.current_command = copy_command(CMD_IDLE)
        battery.prev_command = _force(3000.0)
    elif case in ("home_mode_none", "disabled"):
        battery.current_command = _force(3000.0)
    if case == "disabled":
        battery._enabled = False

    await home.update_loads(_QS457_T0)
    await home.update_loads(_qs491_t(400))

    assert qs491_service_calls == []
    assert home._battery_release_pending is False
    assert battery.running_command is None


async def test_home_mode_release_error_is_logged(
    hass: HomeAssistant, home_config_entry: ConfigEntry, caplog
) -> None:
    """QS-491 D5: a release that raises is logged, never propagated out of the cycle."""
    home, battery = await _qs491_home_with_real_battery(hass, home_config_entry, grid_reading="3000")
    battery.current_command = _force(3000.0)
    battery.launch_command = AsyncMock(side_effect=RuntimeError("boom"))
    home.home_mode = QSHomeMode.HOME_MODE_OFF.value

    await home.update_loads(_QS457_T0)

    assert "Error releasing the battery" in caplog.text


async def test_release_marker_cleared_when_home_drives_battery(
    hass: HomeAssistant, home_config_entry: ConfigEntry, qs491_service_calls
) -> None:
    """QS-491 D5: the battery block of a driving mode clears the release marker (the plan owns it again)."""
    home, battery = await _qs491_home_with_real_battery(hass, home_config_entry, grid_reading="3000")
    battery.current_command = _force(3000.0)
    home.home_mode = QSHomeMode.HOME_MODE_SENSORS_ONLY.value
    await home.update_loads(_QS457_T0)
    assert home._battery_release_pending is True

    _qs491_stub_solve_path(home)
    home.home_mode = QSHomeMode.HOME_MODE_ON.value
    await home.update_loads(_qs491_t(10))
    assert home._battery_release_pending is False


@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.parametrize(
    "mode",
    [QSHomeMode.HOME_MODE_ON.value, QSHomeMode.HOME_MODE_OFF.value, QSHomeMode.HOME_MODE_CHARGER_ONLY.value, None],
)
async def test_remove_battery_writes_nothing(
    hass: HomeAssistant, home_config_entry: ConfigEntry, qs491_service_calls, mode, pending: bool
) -> None:
    """QS-491 D8 (F-011): a removed or disabled battery gets nothing written, whatever the mode."""
    home, battery = await _qs491_home_with_real_battery(hass, home_config_entry, grid_reading="3000")
    battery.current_command = _force(3000.0)
    home.home_mode = mode
    home._battery_release_pending = pending

    home.remove_device(battery)
    await hass.async_block_till_done()

    assert qs491_service_calls == []
    assert home.physical_battery is None
    # QS-491 F-005: a pending release belongs to the removed battery, never to the next one
    assert home._battery_release_pending is False

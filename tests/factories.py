"""Factory functions for creating real quiet-solar objects in tests.

This module provides factory functions that create real instances of quiet-solar
objects (QSCar, QSChargerGeneric, constraints, etc.) for use in tests. These
factories should be preferred over SimpleNamespace or MagicMock when testing
actual behavior.

For HA-related tests, use these factories with the real `hass` fixture from
pytest_homeassistant rather than FakeHass.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytz
from homeassistant.const import CONF_NAME

from custom_components.quiet_solar.const import (
    CONF_CAR_BATTERY_CAPACITY,
    CONF_CAR_CHARGE_PERCENT_SENSOR,
    CONF_CAR_CHARGER_MAX_CHARGE,
    CONF_CAR_CHARGER_MIN_CHARGE,
    CONF_CAR_IS_INVITED,
    CONF_CAR_PLUGGED,
    CONF_CAR_TRACKER,
    CONF_CHARGER_DEVICE_OCPP,
    CONF_CHARGER_MAX_CHARGE,
    CONF_CHARGER_MAX_CHARGING_CURRENT_NUMBER,
    CONF_CHARGER_MIN_CHARGE,
    CONF_CHARGER_PAUSE_RESUME_SWITCH,
    CONF_CHARGER_PLUGGED,
    CONF_CHARGER_STATUS_SENSOR,
    CONF_DEFAULT_CAR_CHARGE,
    CONF_DEVICE_EFFICIENCY,
    CONF_DYN_GROUP_MAX_PHASE_AMPS,
    CONF_GRID_POWER_SENSOR,
    CONF_HOME_VOLTAGE,
    CONF_IS_3P,
    CONF_MINIMUM_OK_CAR_CHARGE,
    CONF_MONO_PHASE,
    CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
    CONSTRAINT_TYPE_FILLER,
    CONSTRAINT_TYPE_FILLER_AUTO,
    CONSTRAINT_TYPE_MANDATORY_AS_FAST_AS_POSSIBLE,
    CONSTRAINT_TYPE_MANDATORY_END_TIME,
    USER_ORIGINATED_USER_FROZEN,
    CONF_TYPE_NAME_QSRadiator,
)
from custom_components.quiet_solar.ha_model.bistate_transport import (
    ClimateTransport,
    SwitchTransport,
)
from custom_components.quiet_solar.home_model.commands import (
    CMD_ON,
    LoadCommand,
    copy_command,
)
from custom_components.quiet_solar.home_model.constraints import (
    LoadConstraint,
    MultiStepsPowerLoadConstraint,
    MultiStepsPowerLoadConstraintChargePercent,
)
from custom_components.quiet_solar.home_model.load import AbstractDevice, AbstractLoad

if TYPE_CHECKING:
    from homeassistant.config_entries import ConfigEntry
    from homeassistant.core import HomeAssistant

    from custom_components.quiet_solar.ha_model.car import QSCar
    from custom_components.quiet_solar.ha_model.charger import (
        QSChargerGeneric,
        QSChargerGroup,
        QSStateCmd,
    )
    from custom_components.quiet_solar.ha_model.home import QSHome


# =============================================================================
# Minimal Load for Constraint Testing
# =============================================================================


class MinimalTestHome:
    """Minimal home model for testing that provides voltage."""

    def __init__(self, voltage: float = 230.0, is_3p: bool = True):
        self.voltage = voltage
        self.is_3p = is_3p
        self._cars = []
        self._chargers = []

    def get_phase_amps_from_power_for_budgeting(self, power: float) -> list[float | int]:
        """Convert power to per-phase amps, matching AbstractDevice logic."""
        if power == 0.0:
            return [0.0, 0.0, 0.0]
        if self.is_3p:
            p = power / 3.0 / self.voltage
            return [p, p, p]
        else:
            return [power / self.voltage, 0.0, 0.0]

    # QS-319: the `qs_enable_device` setter moves the device between the home's
    # enabled and disabled registries, so a pure-domain test of the disable /
    # re-enable transition needs these four. No-ops on purpose — this double models
    # voltage and budgeting, not membership, and the setter's other collaborator
    # (`_exposed_entities`) is already `hasattr`-guarded.

    def remove_device(self, device) -> None:
        """Ignore removal — this double keeps no device registry."""

    def add_device(self, device) -> None:
        """Ignore addition — this double keeps no device registry."""

    def add_disabled_device(self, device) -> None:
        """Ignore the disabled registry — this double keeps none."""

    def remove_disabled_device(self, device) -> None:
        """Ignore the disabled registry — this double keeps none."""


class MinimalTestLoad(AbstractLoad):
    """Minimal load implementation for testing constraints and solver.

    This class provides just enough implementation to test constraint logic
    without requiring a full HA setup.
    """

    def __init__(
        self,
        name: str = "TestLoad",
        power: float = 1000.0,
        voltage: float = 230.0,
        efficiency: float = 100.0,
        **kwargs,
    ):
        """Initialize minimal test load.

        Args:
            name: Load name
            power: Power consumption in watts
            voltage: Voltage (default 230V)
            efficiency: Efficiency percentage (default 100%)
        """
        # Create a minimal home to provide voltage if not provided
        home = kwargs.pop("home", None)
        if home is None:
            home = MinimalTestHome(voltage=voltage)

        super().__init__(
            name=name,
            device_type="test_load",
            home=home,
            **kwargs,
        )
        self._power = power
        self._efficiency = efficiency
        self._constraints: list[LoadConstraint] = []
        self.current_command: LoadCommand | None = None

    @property
    def power_use(self) -> float:
        return self._power

    @property
    def efficiency_factor(self) -> float:
        return self._efficiency / 100.0

    def get_update_value_callback_for_constraint_class(self, constraint):
        """Return callback for constraint value updates."""
        return None

    def is_off_grid(self) -> bool:
        """Check if load is off-grid."""
        return False


# =============================================================================
# QS-304: Loads whose commands never land
# =============================================================================


class NeverAcksLoad(MinimalTestLoad):
    """A load that answers its probe but never reaches the target state.

    This is the Cumulus Pool House / Cumulus Enfants shape: the device is
    reachable (the probe returns a real `False`, never `None`) but the
    command is never confirmed, so `_ack_command` is never reached.

    Three knobs let a single double cover the whole incident lifecycle:
    `probe_result` (flip to `True` to make the device finally comply, or to
    `None` to make it unreachable), `suppress_override` (make the load behave
    as if a user override were swallowing commands), and `executed_commands`
    (the recorded service calls).
    """

    def __init__(self, **kwargs):
        """Initialize the load and its recording knobs."""
        super().__init__(**kwargs)
        self.executed_commands: list[LoadCommand] = []
        self.state_change_notifications: list[tuple[datetime, str, str | None]] = []
        self.probe_result: bool | None = False
        self.suppress_override: bool = False
        # Set either to make that step of the cycle blow up, so the
        # exception-shadowing guarantee can be pinned.
        self.probe_error: Exception | None = None
        self.notify_error: Exception | None = None

    async def probe_if_command_set(self, time: datetime, command: LoadCommand) -> bool | None:
        """Answer the probe with the configured (by default unconfirmed) result."""
        if self.probe_error is not None:
            raise self.probe_error
        return self.probe_result

    async def execute_command(self, time: datetime, command: LoadCommand) -> bool | None:
        """Record the service call and report the command as not yet set."""
        self.executed_commands.append(command)
        return False

    def is_command_suppressed_by_override(self, time: datetime, command: LoadCommand) -> bool:
        """Report whether the configured user override swallows commands."""
        return self.suppress_override

    async def on_device_state_change(
        self,
        time: datetime,
        device_change_type: str,
        title: str | None = None,
        message: str | None = None,
        *,
        notification_tag: str | None = None,
    ):
        """Record the notification, or blow up like a real push channel can.

        `QSChargerGeneric.on_device_state_change` dereferences optional car state
        before its inner try/except, so a push really can raise.

        QS-319: `notification_tag` mirrors the keyword-only argument the
        production overrides take. It is deliberately NOT recorded — the
        recorded tuple stays a 3-tuple — because the tag is an HA-layer payload
        key and its assertions live in `tests/ha_tests`. A missing parameter
        here would raise a `TypeError` that `_finish_command_cycle` swallows,
        which shows up as "notifications stopped being recorded" rather than as
        a red test.

        The append stays ABOVE the raise: it is what lets a test distinguish
        "a push was attempted and failed" from "no push was attempted".
        """
        self.state_change_notifications.append((time, device_change_type, message))
        if self.notify_error is not None:
            raise self.notify_error


class RaisingProbeLoad(MinimalTestLoad):
    """A load whose `probe_if_command_set` always raises."""

    async def probe_if_command_set(self, time: datetime, command: LoadCommand) -> bool | None:
        """Raise, as a device whose entity lookup blows up would."""
        raise RuntimeError("probe exploded")


class RaisingExecuteLoad(MinimalTestLoad):
    """A load whose `execute_command` always raises, and never acks."""

    async def probe_if_command_set(self, time: datetime, command: LoadCommand) -> bool | None:
        """Answer the probe, but never confirm the command."""
        return False

    async def execute_command(self, time: datetime, command: LoadCommand) -> bool | None:
        """Raise, as a failing HA service call would."""
        raise RuntimeError("execute exploded")


class RaisingCheckLoad(MinimalTestLoad):
    """A load whose whole command cycle blows up.

    Review fix #01/1: `QSHome.check_loads_commands` keeps a per-load `try/except`
    so one bad device cannot stop the sweep. Task 7's de-Mock conversion removed
    the `MagicMock` loads whose swallowed `TypeError` had been *accidentally*
    covering that branch, so it needs a deliberate double.
    """

    async def check_and_relaunch_command(self, time: datetime) -> bool:
        """Raise, as a device whose command cycle is broken would."""
        raise RuntimeError("check_and_relaunch exploded")


class AlwaysReplansLoad(MinimalTestLoad):
    """A load whose live constraints always report "something changed".

    Review fix #01/2: every other real double returns `False` from
    `update_live_constraints`, so nothing drove `update_loads`'
    `do_force_solve = True` branch after the de-Mock conversion.
    """

    async def update_live_constraints(
        self, time: datetime, period: timedelta, end_constraint_min_tolerancy: timedelta = timedelta(seconds=2)
    ) -> bool:
        """Report a constraint change, forcing the solver to re-plan."""
        return True


class NeverAcksDevice(AbstractDevice):
    """A plain `AbstractDevice` (NOT an `AbstractLoad`) that never acks.

    Used to exercise the `AbstractDevice._notify_unresponsive` no-op — the
    notification channel only exists on `AbstractLoad`, but the relaunch
    driver also runs against `QSBattery`, which is `AbstractDevice`-side.
    """

    def __init__(self, name: str = "TestDevice", **kwargs):
        """Initialize the device with a minimal home."""
        home = kwargs.pop("home", None)
        if home is None:
            home = MinimalTestHome()
        super().__init__(name=name, device_type="test_device", home=home, **kwargs)

    async def probe_if_command_set(self, time: datetime, command: LoadCommand) -> bool | None:
        """Answer the probe, but never confirm the command."""
        return False


def attach_minimal_load_to_home(
    home: Any,
    name: str = "Test Load",
    power: float = 1000.0,
    time: datetime | None = None,
    with_constraint: bool = False,
    load_class: type[MinimalTestLoad] = MinimalTestLoad,
    **kwargs,
) -> MinimalTestLoad:
    """Create a real `MinimalTestLoad`, register it on `home`, and return it.

    QS-304: `QSHome.check_loads_commands` and `QSHome.update_loads` drive real
    `AbstractLoad` behaviour — probing, the relaunch ladder, the lost-control
    escalation. A `MagicMock` passed as a load fails *silently* there, because
    the resulting `TypeError` is swallowed by the per-load `except`, so `all_ok`
    stays `True` and the test's assertions never fire. Use a real load.

    `home.add_device` appends the load to `_all_loads` and re-runs
    `_set_topology()`, which is what gives the load a usable `father_device`.
    """
    load = load_class(name=name, power=power, home=home, **kwargs)
    home.add_device(load)

    if with_constraint:
        if time is None:
            time = datetime.now(tz=pytz.UTC)
        pushed, _needs_ack = load.push_live_constraint(
            time,
            create_constraint(
                load=load,
                time=time,
                end_of_constraint=time + timedelta(hours=2),
                target_value=power,
                power=power,
            ),
        )
        # Review fix #01/28: an already-met constraint returns (False, True) and
        # appends nothing, which would silently hand back a load with NO live
        # constraint and make every dependent assertion vacuous. Fail loudly.
        assert pushed is True, f"constraint was not pushed onto {name}"

    return load


# =============================================================================
# Constraint Factories
# =============================================================================


def create_constraint(
    load: AbstractLoad | None = None,
    constraint_type: int = CONSTRAINT_TYPE_FILLER_AUTO,
    time: datetime | None = None,
    start_of_constraint: datetime | None = None,
    end_of_constraint: datetime | None = None,
    initial_value: float = 0.0,
    target_value: float = 100.0,
    power: float = 1000.0,
    **kwargs,
) -> MultiStepsPowerLoadConstraint:
    """Create a real MultiStepsPowerLoadConstraint for testing.

    Args:
        load: The load this constraint applies to (creates MinimalTestLoad if None)
        constraint_type: Type of constraint (CONSTRAINT_TYPE_*)
        time: Current time for constraint creation
        start_of_constraint: When constraint starts
        end_of_constraint: When constraint must be met
        initial_value: Starting value (Wh for energy constraints)
        target_value: Target value to reach
        power: Power in watts for the constraint command
        **kwargs: Additional constraint parameters

    Returns:
        A real MultiStepsPowerLoadConstraint instance
    """
    if time is None:
        time = datetime.now(tz=pytz.UTC)

    if load is None:
        load = MinimalTestLoad(name="TestLoad", power=power)

    return MultiStepsPowerLoadConstraint(
        time=time,
        load=load,
        type=constraint_type,
        start_of_constraint=start_of_constraint,
        end_of_constraint=end_of_constraint,
        initial_value=initial_value,
        target_value=target_value,
        power=power,
        **kwargs,
    )


def create_charge_percent_constraint(
    load: AbstractLoad | None = None,
    constraint_type: int = CONSTRAINT_TYPE_MANDATORY_END_TIME,
    time: datetime | None = None,
    end_of_constraint: datetime | None = None,
    initial_value: float = 50.0,
    target_value: float = 80.0,
    total_capacity_wh: float = 60000.0,
    power: float = 7000.0,
    **kwargs,
) -> MultiStepsPowerLoadConstraintChargePercent:
    """Create a real charge percent constraint for car charging tests.

    Args:
        load: The load this constraint applies to
        constraint_type: Type of constraint
        time: Current time
        end_of_constraint: When charging must complete
        initial_value: Starting charge percent
        target_value: Target charge percent
        total_capacity_wh: Battery capacity in Wh
        power: Charging power in watts
        **kwargs: Additional parameters

    Returns:
        A real MultiStepsPowerLoadConstraintChargePercent instance
    """
    if time is None:
        time = datetime.now(tz=pytz.UTC)

    if end_of_constraint is None:
        end_of_constraint = time + timedelta(hours=8)

    if load is None:
        load = MinimalTestLoad(name="TestCar", power=power)

    return MultiStepsPowerLoadConstraintChargePercent(
        time=time,
        load=load,
        type=constraint_type,
        end_of_constraint=end_of_constraint,
        initial_value=initial_value,
        target_value=target_value,
        total_capacity_wh=total_capacity_wh,
        power=power,
        **kwargs,
    )


# =============================================================================
# Command Factories
# =============================================================================


def create_load_command(
    command: int = CMD_ON,
    power_consign: float = 1000.0,
    **kwargs,
) -> LoadCommand:
    """Create a real LoadCommand for testing.

    Args:
        command: Command type (CMD_ON, CMD_AUTO_GREEN_ONLY, etc.)
        power_consign: Power consign in watts
        **kwargs: Additional command parameters

    Returns:
        A real LoadCommand instance
    """
    return copy_command(
        LoadCommand(command=command, power_consign=power_consign),
        **kwargs,
    )


# =============================================================================
# QSStateCmd Factory
# =============================================================================


def create_state_cmd(
    initial_value: Any = None,
    is_ok_to_set: bool = True,
    command_retries_s: float = 42.0,
) -> QSStateCmd:
    """Create a real QSStateCmd for testing charger state management.

    Args:
        initial_value: Initial value for the state
        is_ok_to_set: Whether setting is allowed
        command_retries_s: Retry interval in seconds

    Returns:
        A real QSStateCmd instance
    """
    from custom_components.quiet_solar.ha_model.charger import QSStateCmd

    state_cmd = QSStateCmd(command_retries_s=command_retries_s)
    if initial_value is not None:
        state_cmd.value = initial_value
    return state_cmd


# =============================================================================
# Home Model Factories (for pure logic tests, no HA required)
# =============================================================================


def create_minimal_home_model(
    name: str = "TestHome",
    voltage: float = 230.0,
    is_3p: bool = True,
    max_phase_amps: float = 32.0,
) -> MagicMock:
    """Create a minimal home model mock for pure logic tests.

    This is for tests that don't need full HA integration but need
    a home object for device relationships.

    Args:
        name: Home name
        voltage: Voltage (default 230V)
        is_3p: Three-phase configuration
        max_phase_amps: Max amps per phase

    Returns:
        A MagicMock with home-like attributes
    """
    home = MagicMock()
    home.name = name
    home.voltage = voltage
    home.is_3p = is_3p
    # QS-457 D10: Battery.__init__ falls back to the home's configured phases;
    # pin them so a MagicMock attribute never reads as a truthy 3-phase flag
    home.configured_3p = is_3p
    home.mono_phase_index = 0
    home._cars = []
    home._chargers = []
    home._loads = []
    home._heat_pumps = []
    home._last_persons_car_allocation = {}
    home.available_amps_for_group = [[max_phase_amps] * 3]
    home.compute_and_set_best_persons_cars_allocations = AsyncMock(return_value={})
    home.get_preferred_person_for_car = MagicMock(return_value=None)

    def get_car_by_name(car_name: str):
        for car in home._cars:
            if car.name == car_name:
                return car
        return None

    home.get_car_by_name = get_car_by_name

    # M3 — mirror the canonical `QSHome.get_heat_pumps()` accessor so tests
    # can keep setting `home._heat_pumps = [...]` and observe the change
    # through the public method the config flow now uses.
    def get_heat_pumps():
        return home._heat_pumps

    home.get_heat_pumps = get_heat_pumps
    home._consumption_forecast = None
    return home


# =============================================================================
# HA Device Factories (for tests using real HA fixtures)
# =============================================================================


def get_default_car_config(
    name: str = "Test Car",
    **overrides,
) -> dict[str, Any]:
    """Get default configuration for a QSCar.

    Args:
        name: Car name
        **overrides: Override any default values

    Returns:
        Configuration dict suitable for QSCar initialization
    """
    config = {
        CONF_NAME: name,
        CONF_CAR_TRACKER: f"device_tracker.{name.lower().replace(' ', '_')}",
        CONF_CAR_PLUGGED: f"binary_sensor.{name.lower().replace(' ', '_')}_plugged",
        CONF_CAR_CHARGE_PERCENT_SENSOR: f"sensor.{name.lower().replace(' ', '_')}_soc",
        CONF_CAR_BATTERY_CAPACITY: 60000,  # 60 kWh
        CONF_CAR_CHARGER_MIN_CHARGE: 6,
        CONF_CAR_CHARGER_MAX_CHARGE: 32,
        CONF_DEFAULT_CAR_CHARGE: 80.0,
        CONF_MINIMUM_OK_CAR_CHARGE: 20.0,
    }
    config.update(overrides)
    return config


def get_default_charger_config(
    name: str = "Test Charger",
    **overrides,
) -> dict[str, Any]:
    """Get default configuration for a QSChargerGeneric.

    Args:
        name: Charger name
        **overrides: Override any default values

    Returns:
        Configuration dict suitable for QSChargerGeneric initialization
    """
    slug = name.lower().replace(" ", "_")
    config = {
        CONF_NAME: name,
        CONF_CHARGER_MIN_CHARGE: 6,
        CONF_CHARGER_MAX_CHARGE: 32,
        CONF_IS_3P: False,
        CONF_MONO_PHASE: 1,
        CONF_CHARGER_MAX_CHARGING_CURRENT_NUMBER: f"number.{slug}_max_current",
        CONF_CHARGER_PAUSE_RESUME_SWITCH: f"switch.{slug}_pause_resume",
        CONF_CHARGER_STATUS_SENSOR: f"sensor.{slug}_status",
        CONF_CHARGER_PLUGGED: f"binary_sensor.{slug}_plugged",
    }
    config.update(overrides)
    return config


def get_default_home_config(
    name: str = "Test Home",
    **overrides,
) -> dict[str, Any]:
    """Get default configuration for a QSHome.

    Args:
        name: Home name
        **overrides: Override any default values

    Returns:
        Configuration dict suitable for QSHome initialization
    """
    config = {
        CONF_NAME: name,
        CONF_HOME_VOLTAGE: 230,
        CONF_IS_3P: True,
        CONF_GRID_POWER_SENSOR: "sensor.grid_power",
        CONF_DYN_GROUP_MAX_PHASE_AMPS: 63,
    }
    config.update(overrides)
    return config


# =============================================================================
# Async Device Factories (for use with real hass fixture)
# =============================================================================


async def create_real_car(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    home: QSHome,
    name: str = "Test Car",
    **config_overrides,
) -> QSCar:
    """Create a real QSCar instance for HA integration tests.

    This factory creates a real QSCar using the actual class, suitable for
    tests that use the pytest_homeassistant fixtures.

    Args:
        hass: Real HomeAssistant instance from fixture
        config_entry: MockConfigEntry for the car
        home: QSHome instance (the car's parent)
        name: Car name
        **config_overrides: Override default config values

    Returns:
        A real QSCar instance
    """
    from custom_components.quiet_solar.ha_model.car import QSCar

    config = get_default_car_config(name=name, **config_overrides)

    car = QSCar(
        hass=hass,
        config_entry=config_entry,
        home=home,
        **config,
    )

    # Register with home
    if hasattr(home, "_cars"):
        home._cars.append(car)

    return car


async def create_real_charger(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    home: QSHome,
    name: str = "Test Charger",
    **config_overrides,
) -> QSChargerGeneric:
    """Create a real QSChargerGeneric instance for HA integration tests.

    Args:
        hass: Real HomeAssistant instance from fixture
        config_entry: MockConfigEntry for the charger
        home: QSHome instance
        name: Charger name
        **config_overrides: Override default config values

    Returns:
        A real QSChargerGeneric instance
    """
    from custom_components.quiet_solar.ha_model.charger import QSChargerGeneric

    config = get_default_charger_config(name=name, **config_overrides)

    charger = QSChargerGeneric(
        hass=hass,
        config_entry=config_entry,
        home=home,
        **config,
    )

    # Register with home
    if hasattr(home, "_chargers"):
        home._chargers.append(charger)

    return charger


# =============================================================================
# Charger Group Factory
# =============================================================================


def create_charger_group(
    home: Any,
    chargers: list[Any] | None = None,
    name: str = "Test Charger Group",
    max_amps: list[float] | None = None,
) -> QSChargerGroup:
    """Create a real QSChargerGroup for testing group charging logic.

    Args:
        home: Home object (real or mock)
        chargers: List of chargers in the group
        name: Group name
        max_amps: Max amps per phase [phase1, phase2, phase3]

    Returns:
        A real QSChargerGroup instance
    """
    from custom_components.quiet_solar.ha_model.charger import QSChargerGroup
    from custom_components.quiet_solar.ha_model.dynamic_group import QSDynamicGroup

    if chargers is None:
        chargers = []

    if max_amps is None:
        max_amps = [32.0, 32.0, 32.0]

    # Create a dynamic group that the charger group wraps
    dyn_group = MagicMock(spec=QSDynamicGroup)
    dyn_group.name = name
    dyn_group.home = home
    dyn_group._childrens = chargers
    dyn_group.available_amps_for_group = [max_amps]

    return QSChargerGroup(dyn_group)


# =============================================================================
# Test Scenario Helpers
# =============================================================================


def setup_car_charging_scenario(
    car: Any,
    charger: Any,
    current_soc: float = 50.0,
    target_soc: float = 80.0,
    is_plugged: bool = True,
) -> dict[str, Any]:
    """Set up a car charging scenario for testing.

    Args:
        car: QSCar or mock car object
        charger: QSChargerGeneric or mock charger
        current_soc: Current state of charge (%)
        target_soc: Target state of charge (%)
        is_plugged: Whether car is plugged in

    Returns:
        Dict with scenario details for assertions
    """
    # Link car to charger
    car.charger = charger
    charger.car = car

    # Set up state
    if hasattr(car, "_current_charge_percent"):
        car._current_charge_percent = current_soc

    return {
        "car": car,
        "charger": charger,
        "current_soc": current_soc,
        "target_soc": target_soc,
        "is_plugged": is_plugged,
        "energy_needed_wh": (target_soc - current_soc) / 100.0 * car.car_battery_capacity
        if hasattr(car, "car_battery_capacity")
        else 0,
    }


# =============================================================================
# Charger Internal State Helpers
# =============================================================================


def create_inner_state(
    value: Any = None,
    is_ok_to_set_return: bool = True,
) -> QSStateCmd:
    """Create a QSStateCmd for charger internal state testing.

    This replaces patterns like:
        SimpleNamespace(value=True, is_ok_to_set=MagicMock(return_value=True))

    Args:
        value: Initial value for the state
        is_ok_to_set_return: What is_ok_to_set() should return

    Returns:
        A real QSStateCmd instance with the value set
    """
    from custom_components.quiet_solar.ha_model.charger import QSStateCmd

    state = QSStateCmd()
    state.value = value
    # QSStateCmd.is_ok_to_set() takes time and min_change_time args
    # The real method will work correctly for most tests
    return state


def setup_charger_inner_states(
    charger: Any,
    charge_state_value: bool = True,
    amperage_value: int | None = None,
    num_phases_value: int = 3,
) -> None:
    """Set up charger internal state objects for testing.

    This replaces patterns like:
        charger._inner_expected_charge_state = SimpleNamespace(value=True, ...)
        charger._inner_amperage = SimpleNamespace(value=6)
        charger._inner_num_active_phases = SimpleNamespace(value=3, ...)

    Args:
        charger: The charger device to configure
        charge_state_value: Value for _inner_expected_charge_state
        amperage_value: Value for _inner_amperage (None = charger.min_charge)
        num_phases_value: Value for _inner_num_active_phases
    """
    from custom_components.quiet_solar.ha_model.charger import QSStateCmd

    if amperage_value is None:
        amperage_value = getattr(charger, "min_charge", 6)

    charger._inner_expected_charge_state = QSStateCmd()
    charger._inner_expected_charge_state.value = charge_state_value

    charger._inner_amperage = QSStateCmd()
    charger._inner_amperage.value = amperage_value

    charger._inner_num_active_phases = QSStateCmd()
    charger._inner_num_active_phases.value = num_phases_value


# =============================================================================
# Test Double Helpers (for unit tests that don't need full HA)
# =============================================================================


class TestCarDouble:
    """Test double for QSCar that provides minimal required interface.

    Use this instead of SimpleNamespace for car mocks in unit tests.
    """

    # pytest opt-out: this is a test helper, not a test class, despite the
    # `Test` prefix.  Pytest's default `python_classes = Test*` collection
    # rule would otherwise try to instantiate it and emit
    # `cannot collect test class 'TestCarDouble'` (it has an `__init__`).
    __test__ = False

    def __init__(
        self,
        name: str = "Test Car",
        car_charger_min_charge: int = 6,
        car_charger_max_charge: int = 32,
        car_battery_capacity: int = 60000,
        qs_bump_solar_charge_priority: bool = False,
        **kwargs,
    ):
        self.name = name
        self.car_charger_min_charge = car_charger_min_charge
        self.car_charger_max_charge = car_charger_max_charge
        self.car_battery_capacity = car_battery_capacity
        self.qs_bump_solar_charge_priority = qs_bump_solar_charge_priority
        self.charger = None
        self._current_charge_percent = kwargs.get("current_soc", 50.0)
        self._user_originated: dict[str, Any] = {}
        # QS-353 — system person hold (not user-originated).
        self._system_person_hold_name: str | None = None
        self._system_person_hold_until: datetime | None = None
        # QS-243 — observable so plug-in / full-reset tests can prove the
        # SOC-estimate reset actually fired.
        self.reset_soc_estimate_call_count = 0

        # Apply any additional kwargs as attributes
        for key, value in kwargs.items():
            setattr(self, key, value)

    # Mirror AbstractDevice user_originated API
    def set_user_originated(self, key: str, value: Any) -> None:
        self._user_originated[key] = value

    def get_user_originated(self, key: str, default: Any = None) -> Any:
        return self._user_originated.get(key, default)

    def has_user_originated(self, key: str) -> bool:
        return key in self._user_originated

    def is_user_frozen(self) -> bool:
        """QS-431: mirrors ``QSCar.is_user_frozen``."""
        return self._user_originated.get(USER_ORIGINATED_USER_FROZEN) is True

    def clear_user_originated(self, key: str) -> None:
        self._user_originated.pop(key, None)

    def clear_all_user_originated(self) -> None:
        self._user_originated.clear()

    def set_qs_bump_solar_charge_priority(self, value: bool, for_init: bool = False) -> None:
        """Mirror QSCar.set_qs_bump_solar_charge_priority (QS-416: the charger proxy calls it)."""
        self.qs_bump_solar_charge_priority = value

    def clear_system_person_hold(self) -> None:
        """Mirror QSCar.clear_system_person_hold (QS-353): drop the system hold."""
        self._system_person_hold_name = None
        self._system_person_hold_until = None

    def get_pinned_person_name(self, time):
        """Mirror QSCar.get_pinned_person_name (QS-353): user pin, else hold.

        Normalises a naive ``time`` to aware UTC exactly like production so the
        double cannot diverge on a naive-time comparison.
        """
        if time.tzinfo is None:
            time = time.replace(tzinfo=pytz.UTC)
        user = self.get_user_originated("person_name")
        if user is not None:
            return user
        hold_name = getattr(self, "_system_person_hold_name", None)
        hold_until = getattr(self, "_system_person_hold_until", None)
        if hold_name is not None and hold_until is not None and time < hold_until:
            return hold_name
        if hold_name is not None:
            self.clear_system_person_hold()
        return None

    def reset_soc_estimate(self) -> None:
        """Mirror QSCar.reset_soc_estimate (QS-243); records that it fired."""
        self.reset_soc_estimate_call_count += 1

    def get_charge_power_per_phase_A(
        self,
        target_amps: int,
        num_phases: int,
    ) -> tuple[list[float], int, int]:
        """Default implementation returning theoretical power."""
        voltage = 230.0
        if num_phases == 1:
            power = [0.0, 0.0, 0.0]
            power[0] = target_amps * voltage
        else:
            power = [target_amps * voltage] * 3
        return power, self.car_charger_min_charge, self.car_charger_max_charge


class TestChargerDouble:
    """Test double for QSChargerGeneric that provides minimal required interface.

    Use this instead of SimpleNamespace for charger mocks in unit tests.
    """

    # pytest opt-out: this is a test helper, not a test class, despite the
    # `Test` prefix.  Pytest's default `python_classes = Test*` collection
    # rule would otherwise try to instantiate it and emit
    # `cannot collect test class 'TestChargerDouble'` (it has an `__init__`).
    __test__ = False

    def __init__(
        self,
        name: str = "Test Charger",
        mono_phase_index: int = 0,
        min_charge: int = 6,
        max_charge: int = 32,
        car: Any = None,
        **kwargs,
    ):
        from custom_components.quiet_solar.ha_model.charger import QSStateCmd

        self.name = name
        self.mono_phase_index = mono_phase_index
        self.min_charge = min_charge
        self.max_charge = max_charge
        self.car = car
        self.physical_3p = kwargs.pop("physical_3p", False)
        self.charger_default_idle_charge = min_charge
        self.num_on_off = 0
        self.qs_enable_device = True

        # State commands
        self._expected_charge_state = QSStateCmd()
        self._expected_amperage = QSStateCmd()
        self._expected_num_active_phases = QSStateCmd()
        self._last_amp_change_time: datetime | None = None
        self._phases_adopted_at: datetime | None = None
        self._phases_observed_change_at: datetime | None = None
        self._charge_offered_since: datetime | None = None

        # Apply any additional kwargs as attributes
        for key, value in kwargs.items():
            setattr(self, key, value)

    def _set_expected_charge_state(self, value: bool, time: datetime, keep_offer: bool = False) -> bool:
        """Run the production QSChargerGeneric._set_expected_charge_state on this double (QS-538)."""
        from custom_components.quiet_solar.ha_model.charger import QSChargerGeneric

        return QSChargerGeneric._set_expected_charge_state(self, value, time, keep_offer)

    def set_expected_num_active_phases(self, num_phases: int, time: datetime) -> None:
        """Mirror QSChargerGeneric.set_expected_num_active_phases (QS-381)."""
        if self._expected_num_active_phases.set(num_phases, time):
            self._phases_adopted_at = None

    @property
    def expected_num_active_phases(self):
        """Mirror QSChargerGeneric.expected_num_active_phases (QS-381 fix #04)."""
        return self._expected_num_active_phases.value

    def is_phase_snapshot_stale(self, cs) -> bool:
        """Mirror QSChargerGeneric.is_phase_snapshot_stale (QS-381 fix #05, TIME-based)."""
        return (
            self._phases_adopted_at is not None
            and self._phases_observed_change_at is not None
            and cs.snapshot_time is not None
            and cs.snapshot_time < self._phases_observed_change_at
        )

    def update_amps_with_delta(
        self,
        current_amps: list[float],
        delta_amps: float,
        num_phases: int,
    ) -> list[float]:
        """Default implementation."""
        result = list(current_amps)
        if num_phases == 1:
            result[self.mono_phase_index] += delta_amps
        else:
            for i in range(3):
                result[i] += delta_amps
        return result

    def get_delta_dampened_power(
        self,
        from_amp: float,
        from_phases: int,
        to_amp: float,
        to_phases: int,
    ) -> float:
        """Default implementation returning theoretical power difference."""
        voltage = 230.0
        from_power = from_amp * voltage * from_phases
        to_power = to_amp * voltage * to_phases
        return to_power - from_power

    def _get_amps_from_power_steps(
        self,
        power: float,
        num_phases: int,
    ) -> int | None:
        """Default implementation."""
        voltage = 230.0
        amps = int(power / (voltage * num_phases))
        if amps < self.min_charge:
            return None
        return min(amps, self.max_charge)

    def can_do_3_to_1_phase_switch(self) -> bool:
        """Default implementation."""
        return True

    def _has_real_phase_reading(self) -> bool:
        """Mirror QSChargerGeneric._has_real_phase_reading (QS-381 fix #05): the double has no
        phantom phase-switch entity, so its phase reading is always real."""
        return True


class TestDynamicGroupDouble:
    """Test double for QSDynamicGroup that provides minimal required interface.

    Supports multi-slot amp budgets.
    """

    # pytest opt-out: this is a test helper, not a test class, despite the
    # `Test` prefix.  Pytest's default `python_classes = Test*` collection
    # rule would otherwise try to instantiate it and emit
    # `cannot collect test class 'TestDynamicGroupDouble'` (it has an `__init__`).
    __test__ = False

    def __init__(
        self,
        name: str = "Test Group",
        home: Any = None,
        chargers: list | None = None,
        max_amps: list[float] | None = None,
        num_slots: int = 1,
        is_3p: bool = True,
        **kwargs,
    ):
        self.name = name
        self.home = home or MinimalTestHome()
        self._childrens = chargers or []
        self.father_device = None
        self._is_3p = is_3p
        self.charger_group = None

        consumption = max_amps or [32.0, 32.0, 32.0]
        self.available_amps_for_group = [list(consumption) for _ in range(num_slots)]

        for key, value in kwargs.items():
            setattr(self, key, value)

    @property
    def physical_3p(self) -> bool:
        """Return whether this group is three-phase."""
        return self._is_3p

    @property
    def physical_num_phases(self) -> int:
        """Return number of phases."""
        return 3 if self._is_3p else 1

    @property
    def mono_phase_index(self) -> int:
        """Return mono-phase index (0 by default)."""
        return 0

    def update_available_amps_for_group(
        self,
        idx: int,
        amps: list[float | int],
        add: bool,
    ) -> None:
        """Update consumption amp budget."""
        from custom_components.quiet_solar.home_model.home_utils import add_amps, diff_amps

        if self.available_amps_for_group is not None and idx < len(self.available_amps_for_group):
            op = add_amps if add else diff_amps
            self.available_amps_for_group[idx] = op(self.available_amps_for_group[idx], amps)

        if self.father_device is not None and self.father_device != self:
            return self.father_device.update_available_amps_for_group(idx, amps, add)

    def is_current_acceptable(self, amps: list[float]) -> bool:
        """Check if current is within limits."""
        max_amps = self.available_amps_for_group[0]
        for i, amp in enumerate(amps):
            if amp > max_amps[i]:
                return False
        return True


def create_test_car_double(**kwargs) -> TestCarDouble:
    """Create a TestCarDouble for unit testing.

    Example:
        car = create_test_car_double(name="My Car", car_battery_capacity=75000)
    """
    return TestCarDouble(**kwargs)


class TestRadiatorDouble:
    """Lightweight test double for QSRadiator-like behaviour.

    Use this in unit tests that need a radiator-shaped object (with the
    `_transport`, `_state_on/off`, `bistate_entity`, `piloted_device_name`
    surface) but don't need to instantiate a full HA-backed device.
    """

    # pytest opt-out: this is a test helper, not a test class, despite the
    # `Test` prefix.
    __test__ = False

    def __init__(
        self,
        name: str = "Test Radiator",
        backing: str = "switch",
        switch_entity: str = "switch.radiator",
        climate_entity: str = "climate.radiator",
        hvac_on: str = "heat",
        hvac_off: str = "off",
        piloted_device_name: str | None = None,
        power: float = 1000.0,
        **kwargs,
    ):
        if backing not in ("switch", "climate"):
            raise ValueError("backing must be 'switch' or 'climate'")

        self.name = name
        self.power_use = power
        self.piloted_device_name = piloted_device_name

        if backing == "switch":
            self._transport = SwitchTransport(switch_entity)
        else:
            self._transport = ClimateTransport(climate_entity, hvac_on, hvac_off)

        self._state_on = self._transport.default_state_on()
        self._state_off = self._transport.default_state_off()
        self._bistate_mode_on = self._state_on
        self._bistate_mode_off = self._state_off
        self.bistate_entity = self._transport.entity
        # N12 — use the canonical constant rather than the literal `"radiator"`.
        self.conf_type_name = CONF_TYPE_NAME_QSRadiator
        self.device_type = CONF_TYPE_NAME_QSRadiator

        for key, value in kwargs.items():
            setattr(self, key, value)


def create_test_radiator_double(**kwargs) -> TestRadiatorDouble:
    """Create a TestRadiatorDouble for unit testing.

    Example:
        radiator = create_test_radiator_double(name="Bathroom", backing="switch")
        radiator = create_test_radiator_double(name="Living Room", backing="climate")
    """
    return TestRadiatorDouble(**kwargs)


def create_test_charger_double(car: Any = None, **kwargs) -> TestChargerDouble:
    """Create a TestChargerDouble for unit testing.

    Example:
        car = create_test_car_double()
        charger = create_test_charger_double(car=car, name="My Charger")
    """
    return TestChargerDouble(car=car, **kwargs)


def create_test_dynamic_group_double(**kwargs) -> TestDynamicGroupDouble:
    """Create a TestDynamicGroupDouble for unit testing.

    Example:
        group = create_test_dynamic_group_double(name="Charger Group")
    """
    return TestDynamicGroupDouble(**kwargs)


# =============================================================================
# Solver replay helper (QS-178)
# =============================================================================


def replay_solver_with_pv_scaling(
    solver: Any,
    factor: float,
) -> Any:
    """Build a fresh PeriodSolver from an existing one with pv_forecast
    rescaled by `factor`.

    Used for the AC-11 pessimistic-forecast re-run: pass 1 plans against
    the sunny forecast, pass 2 reuses the same scenario with PV halved
    (factor=0.5) and verifies the battery trajectory still respects the
    safety floor and mandatory-constraint satisfaction does not regress
    below the pass-1 baseline.

    Reads the inputs the solver was constructed with off the solver
    instance attributes; reconstructs a new ``PeriodSolver`` with the
    rescaled PV.  Loads / battery / UA / tariffs are reused as-is.

    NOTE: accesses private PeriodSolver attributes; update this helper
    if `PeriodSolver` is refactored.  Test-only.
    """
    import math

    from custom_components.quiet_solar.home_model.solver import PeriodSolver

    # Defensive factor sanity — NaN / inf / negative would silently
    # corrupt the rescaled forecast.  `isfinite` rejects both NaN and
    # ±inf in a single check.  Raise (not assert) so the guard survives
    # `python -O`.
    if not math.isfinite(factor):
        raise ValueError(f"factor must be finite; got {factor}")
    if factor < 0:
        raise ValueError(f"factor must be non-negative; got {factor}")

    # Defensive attribute checks — fail loudly if PeriodSolver's
    # private surface changed.
    required = (
        "_pv_forecast",
        "_ua_forecast",
        "_tariffs",
        "_loads",
        "_max_inverter_dc_to_ac_power",
        "_start_time",
        "_end_time",
        "_battery",
    )
    for attr in required:
        if not hasattr(solver, attr):
            raise AttributeError(
                f"replay_solver_with_pv_scaling: PeriodSolver missing "
                f"required attribute '{attr}'.  Implementation may have "
                f"changed; update this factory."
            )

    scaled_pv = [(t, max(0.0, v * factor)) for t, v in (solver._pv_forecast or [])]
    return PeriodSolver(
        start_time=solver._start_time,
        end_time=solver._end_time,
        # Pass the full tariff list deterministically — the constructor
        # handles both single-entry and multi-entry shapes.
        tariffs=solver._tariffs,
        actionable_loads=solver._loads,
        battery=solver._battery,
        pv_forecast=scaled_pv,
        unavoidable_consumption_forecast=solver._ua_forecast,
        max_inverter_dc_to_ac_power=solver._max_inverter_dc_to_ac_power,
    )


# =============================================================================
# Constraint Type Constants (re-exported for convenience)
# =============================================================================

CONSTRAINT_TYPES = {
    "filler_auto": CONSTRAINT_TYPE_FILLER_AUTO,
    "filler": CONSTRAINT_TYPE_FILLER,
    "before_battery": CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
    "mandatory_end_time": CONSTRAINT_TYPE_MANDATORY_END_TIME,
    "mandatory_asap": CONSTRAINT_TYPE_MANDATORY_AS_FAST_AS_POSSIBLE,
}


# =============================================================================
# Charger / home / car test factories (QS-379 N6: moved here from
# tests/test_charger_coverage_deep.py so cross-module test imports use public
# names in one place instead of reaching for underscored helpers).
# =============================================================================


def make_hass() -> MagicMock:
    """Minimal hass mock: only for HA-level I/O (states, services, bus)."""
    hass = MagicMock()
    hass.states = MagicMock()
    hass.states.get = MagicMock(return_value=None)
    hass.services = MagicMock()
    hass.services.async_call = AsyncMock()
    hass.config = MagicMock()
    hass.config.config_dir = "/tmp/test"
    hass.bus = MagicMock()
    hass.bus.async_listen = MagicMock(return_value=lambda: None)
    hass.async_add_executor_job = AsyncMock(side_effect=lambda f, *a: f(*a))
    return hass


def make_home(battery=None, voltage=230.0, home_load_power=500.0, max_production_power=3000.0):
    """Create a mock home.  Home has no simple real constructor so we mock it."""
    home = MagicMock()
    home.name = "TestHome"
    home.voltage = voltage
    home.is_3p = True
    home._cars = []
    home._chargers = []
    home._loads = []
    home._persons = []
    home.available_amps_for_group = [[32.0, 32.0, 32.0]]
    home.battery = battery
    home.get_car_by_name = lambda n: next((c for c in home._cars if c.name == n), None)
    home.get_available_power_values = MagicMock(return_value=None)
    home.get_grid_consumption_power_values = MagicMock(return_value=None)
    home.get_best_tariff = MagicMock(return_value=0.15)
    home.get_tariff = MagicMock(return_value=0.20)
    home.battery_can_discharge = MagicMock(return_value=True)
    home.is_off_grid = MagicMock(return_value=False)
    home.dashboard_sections = None
    home.compute_and_set_best_persons_cars_allocations = AsyncMock()
    home.get_preferred_person_for_car = MagicMock(return_value=None)
    home._last_persons_car_allocation = {}
    home.force_next_person_allocation_compute_and_set = MagicMock()

    # Provide realistic power values for budget capping in
    # budgeting_algorithm_minimize_diffs when battery discharge is involved.
    _now = datetime.now(pytz.UTC)
    home.get_device_power_values = MagicMock(
        return_value=[
            (_now - timedelta(seconds=30), home_load_power, {}),
            (_now - timedelta(seconds=15), home_load_power, {}),
            (_now, home_load_power, {}),
        ]
    )
    home.get_home_max_available_production_power = MagicMock(return_value=max_production_power)
    home.get_current_maximum_production_output_power = MagicMock(return_value=max_production_power)
    home.solar_plant = None

    return home


def make_real_car(
    hass,
    home,
    name="TestCar",
    battery_capacity=60000,
    min_charge=6,
    max_charge=32,
    default_charge=80.0,
    minimum_ok_charge=20.0,
    is_invited=False,
    has_soc_sensor=True,
):
    """Create a REAL QSCar with minimal HA mocking."""
    from custom_components.quiet_solar.ha_model.car import QSCar

    kwargs = {
        "name": name,
        "hass": hass,
        "home": home,
        "config_entry": None,
        CONF_CAR_BATTERY_CAPACITY: battery_capacity,
        CONF_CAR_CHARGER_MIN_CHARGE: min_charge,
        CONF_CAR_CHARGER_MAX_CHARGE: max_charge,
        CONF_DEFAULT_CAR_CHARGE: default_charge,
        CONF_MINIMUM_OK_CAR_CHARGE: minimum_ok_charge,
        CONF_CAR_IS_INVITED: is_invited,
        CONF_DEVICE_EFFICIENCY: 90.0,
    }
    if has_soc_sensor:
        kwargs[CONF_CAR_CHARGE_PERCENT_SENSOR] = f"sensor.{name.lower().replace(' ', '_')}_soc"
    car = QSCar(**kwargs)
    home._cars.append(car)
    return car


def make_charger_group(home, chargers, max_amps=None):
    """Build QSChargerGroup around a mock dynamic-group (the group has no easy real ctor)."""
    from custom_components.quiet_solar.ha_model.charger import QSChargerGroup
    from custom_components.quiet_solar.ha_model.dynamic_group import QSDynamicGroup

    if max_amps is None:
        max_amps = [32.0, 32.0, 32.0]

    dg = MagicMock(spec=QSDynamicGroup)
    dg.name = "TestGroup"
    dg.home = home
    dg._childrens = chargers
    dg.available_amps_for_group = [max_amps]
    dg.dyn_group_max_phase_current = max(max_amps)
    dg.is_current_acceptable = MagicMock(return_value=True)
    dg.is_current_acceptable_and_diff = MagicMock(return_value=(True, [0.0, 0.0, 0.0]))
    dg.get_median_sensor = MagicMock(return_value=None)
    dg.accurate_power_sensor = "sensor.group_power"
    dg.secondary_power_sensor = None

    group = QSChargerGroup(dg)
    group.charger_consumption_W = 70
    return group


def create_charger(hass, home, name="TestCharger", is_3p=False, min_charge=6, max_charge=32, **extra):
    """Create a REAL QSChargerGeneric."""
    from custom_components.quiet_solar.ha_model.charger import QSChargerGeneric

    config_entry = MagicMock()
    config_entry.entry_id = f"test_entry_{name}"
    config_entry.data = {}

    config = {
        "name": name,
        "hass": hass,
        "home": home,
        "config_entry": config_entry,
        CONF_CHARGER_MIN_CHARGE: min_charge,
        CONF_CHARGER_MAX_CHARGE: max_charge,
        CONF_IS_3P: is_3p,
        CONF_MONO_PHASE: 1,
        CONF_CHARGER_STATUS_SENSOR: f"sensor.{name}_status",
        CONF_CHARGER_PLUGGED: f"sensor.{name}_plugged",
        CONF_CHARGER_MAX_CHARGING_CURRENT_NUMBER: f"number.{name}_max_current",
    }
    config.update(extra)

    with patch("custom_components.quiet_solar.ha_model.charger.entity_registry"):
        charger = QSChargerGeneric(**config)

    home._chargers.append(charger)

    if hasattr(charger, "father_device") and charger.father_device is not None:
        group = make_charger_group(home, [charger])
        charger.father_device.charger_group = group
    return charger


def make_entity_entry(entity_id):
    """Create a fake entity registry entry with just entity_id."""
    e = MagicMock()
    e.entity_id = entity_id
    return e


def create_ocpp_charger(hass, home, name="OcppCharger", min_charge=6, max_charge=32, extra_entity_ids=()):
    """Create a REAL QSChargerOCPP by mocking just the device/entity registry lookups.

    `extra_entity_ids` — full entity ids appended to the discovered registry entries (e.g.
    `sensor.<devname>_current_offered`, registered by lbbrhzn/ocpp v0.12.0; see QS-362).
    """
    from custom_components.quiet_solar.ha_model.charger import QSChargerOCPP

    config_entry = MagicMock()
    config_entry.entry_id = f"test_entry_{name}"
    config_entry.data = {}

    device_id = f"device_{name}"
    devname = name.lower().replace(" ", "_")

    # Build fake device registry entries that _find_charger_entity_id will discover
    entries = [
        make_entity_entry(f"switch.{devname}_charge_control"),
        make_entity_entry(f"number.{devname}_maximum_current"),
        make_entity_entry(f"sensor.{devname}_status_connector"),
        make_entity_entry(f"sensor.{devname}_power_active_import"),
    ]
    entries.extend(make_entity_entry(eid) for eid in extra_entity_ids)

    fake_device = MagicMock()
    fake_device.id = device_id
    fake_device.name = name
    fake_device.name_by_user = None

    with (
        patch("custom_components.quiet_solar.ha_model.charger.device_registry") as mock_dev_reg,
        patch("custom_components.quiet_solar.ha_model.charger.entity_registry") as mock_ent_reg,
    ):
        dev_reg_instance = MagicMock()
        dev_reg_instance.async_get.return_value = fake_device
        mock_dev_reg.async_get.return_value = dev_reg_instance

        ent_reg_instance = MagicMock()
        mock_ent_reg.async_get.return_value = ent_reg_instance
        mock_ent_reg.async_entries_for_device.return_value = entries

        charger = QSChargerOCPP(
            name=name,
            hass=hass,
            home=home,
            config_entry=config_entry,
            **{CONF_CHARGER_DEVICE_OCPP: device_id},
            **{CONF_CHARGER_MIN_CHARGE: min_charge, CONF_CHARGER_MAX_CHARGE: max_charge},
            **{CONF_IS_3P: False, CONF_MONO_PHASE: 1},
            **{CONF_CHARGER_PLUGGED: f"sensor.{devname}_plugged"},
        )

    home._chargers.append(charger)

    if hasattr(charger, "father_device") and charger.father_device is not None:
        group = make_charger_group(home, [charger])
        charger.father_device.charger_group = group
    return charger

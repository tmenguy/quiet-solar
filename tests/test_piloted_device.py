"""
Test suite for PilotedDevice functionality.

This test suite tests the PilotedDevice feature where devices like heat pumps
are only considered "on" when at least one of their attached client devices
(like climate controllers) are actually on. The solver must properly account
for this in its power budgeting.

Key concepts tested:
- PilotedDevice reference counting for on/off states
- prepare_slots_for_piloted_device_budget initialization
- possible_delta_power_for_slot calculations
- update_num_demanding_clients_for_slot tracking
- Solver integration with multiple climates connected to a heat pump
"""

from datetime import datetime, timedelta
from unittest import TestCase

import pytest
import pytz

from custom_components.quiet_solar.const import (
    CONF_BATTERY_MAX_CHARGE_PERCENT,
    CONF_BATTERY_MIN_CHARGE_PERCENT,
    CONF_DEVICE_TO_PILOT_NAME,
    CONF_POWER,
    CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
    CONSTRAINT_TYPE_MANDATORY_END_TIME,
)
from custom_components.quiet_solar.home_model.battery import Battery
from custom_components.quiet_solar.home_model.commands import (
    CMD_OFF,
    CMD_ON,
    copy_command,
)
from custom_components.quiet_solar.home_model.constraints import (
    TimeBasedSimplePowerLoadConstraint,
)
from custom_components.quiet_solar.home_model.load import (
    AbstractLoad,
    PilotedDevice,
)
from custom_components.quiet_solar.home_model.solver import PeriodSolver


class MockPilotedDevice(PilotedDevice):
    """Test implementation of PilotedDevice for unit testing."""

    def __init__(self, name: str, power: float = 2000, **kwargs):
        kwargs[CONF_POWER] = power
        kwargs["name"] = name
        super().__init__(**kwargs)


class MockClimateLoad(AbstractLoad):
    """Test implementation of a climate-like load that can be connected to a piloted device."""

    def __init__(self, name: str, power: float = 1500, piloted_device_name: str | None = None, **kwargs):
        kwargs[CONF_POWER] = power
        kwargs["name"] = name
        if piloted_device_name:
            kwargs[CONF_DEVICE_TO_PILOT_NAME] = piloted_device_name
        super().__init__(**kwargs)
        self.min_p = power
        self.max_p = power
        self.is_load_time_sensitive = True

    def get_min_max_power(self) -> tuple[float, float]:
        return self.min_p, self.max_p


class MockHome:
    """Mock home for testing topology setup."""

    def __init__(self):
        self._all_piloted_devices: list[PilotedDevice] = []
        self._all_loads: list[AbstractLoad] = []
        self._name_to_piloted_devices: dict[str, PilotedDevice] = {}
        self.voltage = 230.0
        self.available_amps_for_group = None

    def is_off_grid(self) -> bool:
        return False

    def add_piloted_device(self, device: PilotedDevice):
        device.home = self
        if device not in self._all_piloted_devices:
            self._all_piloted_devices.append(device)
        self._name_to_piloted_devices[device.name] = device

    def add_load(self, load: AbstractLoad):
        load.home = self
        load.father_device = self
        if load not in self._all_loads:
            self._all_loads.append(load)

    def setup_topology(self):
        """Set up the topology linking loads to their piloted devices."""
        # Reset piloted device clients
        for piloted_device in self._all_piloted_devices:
            piloted_device.clients = []

        # Connect loads to their piloted devices
        for load in self._all_loads:
            load.devices_to_pilot = []
            if load.piloted_device_name is not None:
                piloted_device = self._name_to_piloted_devices.get(load.piloted_device_name)
                if piloted_device is not None:
                    load.devices_to_pilot.append(piloted_device)
                    piloted_device.clients.append(load)

    def prepare_slots_for_piloted_device_budget(self, num_slots: int):
        """Prepare slots for all piloted devices."""
        for piloted_device in self._all_piloted_devices:
            piloted_device.prepare_slots_for_piloted_device_budget(num_slots)

    def prepare_slots_for_amps_budget(self, time: datetime, num_slots: int, from_father_budget=None):
        """Prepare amp slots - simplified mock."""
        pass

    def get_phase_amps_from_power_for_budgeting(self, power: float) -> list[float | int]:
        """Convert power to per-phase amps (3-phase balanced)."""
        if power == 0.0:
            return [0.0, 0.0, 0.0]
        p = power / 3.0 / self.voltage
        return [p, p, p]

    def update_available_amps_for_group(self, idx: int, amps: list[float | int], add: bool):
        """Update available amps - simplified mock."""
        pass


class TestPilotedDeviceBasics(TestCase):
    """Test basic PilotedDevice functionality."""

    def test_piloted_device_creation(self):
        """Test that a PilotedDevice can be created with power."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=3000)

        self.assertEqual(heat_pump.name, "heat_pump")
        self.assertEqual(heat_pump.power_use, 3000)
        self.assertEqual(heat_pump.clients, [])
        self.assertIsNone(heat_pump.num_demanding_clients)

    def test_prepare_slots_initialization(self):
        """Test that prepare_slots_for_piloted_device_budget initializes the slot tracking."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        time = datetime.now(pytz.UTC)
        num_slots = 10

        heat_pump.prepare_slots_for_piloted_device_budget(num_slots)

        self.assertIsNotNone(heat_pump.num_demanding_clients)
        self.assertEqual(len(heat_pump.num_demanding_clients), num_slots)
        self.assertTrue(all(c == 0 for c in heat_pump.num_demanding_clients))

    def test_possible_delta_power_no_clients(self):
        """Test that delta power is 0 when there are no clients."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        heat_pump.prepare_slots_for_piloted_device_budget(10)

        # No clients means no delta power
        delta = heat_pump.possible_delta_power_for_slot(0, add=True)
        self.assertEqual(delta, 0)

    def test_possible_delta_power_first_client_add(self):
        """Test that adding the first client returns the heat pump power."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        climate = MockClimateLoad(name="climate1", power=1500)
        heat_pump.clients.append(climate)
        heat_pump.prepare_slots_for_piloted_device_budget(10)

        # First client add should return the heat pump power
        delta = heat_pump.possible_delta_power_for_slot(0, add=True)
        self.assertEqual(delta, 2000)

    def test_possible_delta_power_second_client_add(self):
        """Test that adding a second client returns 0 (pump already on)."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        climate1 = MockClimateLoad(name="climate1", power=1500)
        climate2 = MockClimateLoad(name="climate2", power=1500)
        heat_pump.clients.extend([climate1, climate2])
        heat_pump.prepare_slots_for_piloted_device_budget(10)

        # Simulate first client already on
        heat_pump.num_demanding_clients[0] = 1

        # Second client add should return 0 (pump already on)
        delta = heat_pump.possible_delta_power_for_slot(0, add=True)
        self.assertEqual(delta, 0)

    def test_possible_delta_power_last_client_remove(self):
        """Test that removing the last client returns the heat pump power."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        climate = MockClimateLoad(name="climate1", power=1500)
        heat_pump.clients.append(climate)
        heat_pump.prepare_slots_for_piloted_device_budget(10)

        # Simulate one client on
        heat_pump.num_demanding_clients[0] = 1

        # Removing last client should return the power (pump will turn off)
        delta = heat_pump.possible_delta_power_for_slot(0, add=False)
        self.assertEqual(delta, 2000)

    def test_possible_delta_power_not_last_client_remove(self):
        """Test that removing a non-last client returns 0 (pump stays on)."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        climate1 = MockClimateLoad(name="climate1", power=1500)
        climate2 = MockClimateLoad(name="climate2", power=1500)
        heat_pump.clients.extend([climate1, climate2])
        heat_pump.prepare_slots_for_piloted_device_budget(10)

        # Simulate two clients on
        heat_pump.num_demanding_clients[0] = 2

        # Removing one client should return 0 (pump stays on)
        delta = heat_pump.possible_delta_power_for_slot(0, add=False)
        self.assertEqual(delta, 0)


class TestPilotedDeviceClientTracking(TestCase):
    """Test the client tracking / ref counting mechanism."""

    def test_update_num_demanding_clients_add(self):
        """Test that adding clients increments the count and returns correct power delta."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        climate1 = MockClimateLoad(name="climate1", power=1500)
        climate2 = MockClimateLoad(name="climate2", power=1500)
        heat_pump.clients.extend([climate1, climate2])
        heat_pump.prepare_slots_for_piloted_device_budget(10)

        # Add first client
        delta1 = heat_pump.update_num_demanding_clients_for_slot(0, add=True)
        self.assertEqual(delta1, 2000)  # First add turns on pump
        self.assertEqual(heat_pump.num_demanding_clients[0], 1)

        # Add second client
        delta2 = heat_pump.update_num_demanding_clients_for_slot(0, add=True)
        self.assertEqual(delta2, 0)  # Second add, pump already on
        self.assertEqual(heat_pump.num_demanding_clients[0], 2)

    def test_update_num_demanding_clients_remove(self):
        """Test that removing clients decrements the count and returns correct power delta."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        climate1 = MockClimateLoad(name="climate1", power=1500)
        climate2 = MockClimateLoad(name="climate2", power=1500)
        heat_pump.clients.extend([climate1, climate2])
        heat_pump.prepare_slots_for_piloted_device_budget(10)

        # Start with two clients on
        heat_pump.num_demanding_clients[0] = 2

        # Remove first client
        delta1 = heat_pump.update_num_demanding_clients_for_slot(0, add=False)
        self.assertEqual(delta1, 0)  # Not the last, pump stays on
        self.assertEqual(heat_pump.num_demanding_clients[0], 1)

        # Remove second client
        delta2 = heat_pump.update_num_demanding_clients_for_slot(0, add=False)
        self.assertEqual(delta2, 2000)  # Last removal turns off pump
        self.assertEqual(heat_pump.num_demanding_clients[0], 0)

    def test_update_prevents_negative_count(self):
        """Test that the count doesn't go negative."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        climate = MockClimateLoad(name="climate1", power=1500)
        heat_pump.clients.append(climate)
        heat_pump.prepare_slots_for_piloted_device_budget(10)

        # Try to remove when count is 0
        delta = heat_pump.update_num_demanding_clients_for_slot(0, add=False)
        self.assertEqual(heat_pump.num_demanding_clients[0], 0)

    def test_update_prevents_overflow_count(self):
        """Test that the count doesn't exceed the number of clients."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        climate1 = MockClimateLoad(name="climate1", power=1500)
        climate2 = MockClimateLoad(name="climate2", power=1500)
        heat_pump.clients.extend([climate1, climate2])
        heat_pump.prepare_slots_for_piloted_device_budget(10)

        # Set count to max clients
        heat_pump.num_demanding_clients[0] = 2

        # Try to add more - should cap at clients count
        heat_pump.update_num_demanding_clients_for_slot(0, add=True)
        self.assertEqual(heat_pump.num_demanding_clients[0], 2)


class TestTopologySetup(TestCase):
    """Test the topology setup that connects loads to piloted devices."""

    def test_topology_links_load_to_piloted_device(self):
        """Test that topology setup correctly links loads to their piloted devices."""
        home = MockHome()

        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        climate1 = MockClimateLoad(name="climate1", power=1500, piloted_device_name="heat_pump")
        climate2 = MockClimateLoad(name="climate2", power=1500, piloted_device_name="heat_pump")

        home.add_piloted_device(heat_pump)
        home.add_load(climate1)
        home.add_load(climate2)
        home.setup_topology()

        # Check heat pump has both climates as clients
        self.assertEqual(len(heat_pump.clients), 2)
        self.assertIn(climate1, heat_pump.clients)
        self.assertIn(climate2, heat_pump.clients)

        # Check each climate has the heat pump in its devices_to_pilot
        self.assertEqual(len(climate1.devices_to_pilot), 1)
        self.assertEqual(climate1.devices_to_pilot[0], heat_pump)
        self.assertEqual(len(climate2.devices_to_pilot), 1)
        self.assertEqual(climate2.devices_to_pilot[0], heat_pump)

    def test_load_without_piloted_device(self):
        """Test that loads without piloted_device_name don't get linked."""
        home = MockHome()

        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        climate = MockClimateLoad(name="climate", power=1500)  # No piloted_device_name

        home.add_piloted_device(heat_pump)
        home.add_load(climate)
        home.setup_topology()

        self.assertEqual(len(heat_pump.clients), 0)
        self.assertEqual(len(climate.devices_to_pilot), 0)


class TestLoadDeltaPowerFromPilotedDevices(TestCase):
    """Test the get_possible_delta_power_from_piloted_devices_for_budget method on loads."""

    def test_load_delta_power_from_piloted_device(self):
        """Test that a load correctly gets delta power from its piloted device."""
        home = MockHome()

        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        climate1 = MockClimateLoad(name="climate1", power=1500, piloted_device_name="heat_pump")
        climate2 = MockClimateLoad(name="climate2", power=1500, piloted_device_name="heat_pump")

        home.add_piloted_device(heat_pump)
        home.add_load(climate1)
        home.add_load(climate2)
        home.setup_topology()

        time = datetime.now(pytz.UTC)
        home.prepare_slots_for_piloted_device_budget(10)

        # First climate add should return heat pump power
        delta = climate1.get_possible_delta_power_from_piloted_devices_for_budget(0, add=True)
        self.assertEqual(delta, 2000)

    def test_load_update_demanding_clients(self):
        """Test that a load can update demanding clients through its piloted device."""
        home = MockHome()

        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        climate1 = MockClimateLoad(name="climate1", power=1500, piloted_device_name="heat_pump")
        climate2 = MockClimateLoad(name="climate2", power=1500, piloted_device_name="heat_pump")

        home.add_piloted_device(heat_pump)
        home.add_load(climate1)
        home.add_load(climate2)
        home.setup_topology()

        time = datetime.now(pytz.UTC)
        home.prepare_slots_for_piloted_device_budget(10)

        # Add climate1 - should turn on heat pump
        delta1 = climate1.update_demanding_clients_for_piloted_devices_for_budget(0, add=True)
        self.assertEqual(delta1, 2000)
        self.assertEqual(heat_pump.num_demanding_clients[0], 1)

        # Add climate2 - heat pump already on
        delta2 = climate2.update_demanding_clients_for_piloted_devices_for_budget(0, add=True)
        self.assertEqual(delta2, 0)
        self.assertEqual(heat_pump.num_demanding_clients[0], 2)


class TestSolverWithPilotedDevice(TestCase):
    """Test the solver integration with PilotedDevice."""

    def test_solver_two_climates_one_heat_pump_both_mandatory(self):
        """
        Test solver with two climate loads connected to one heat pump,
        both with mandatory constraints. The solver should account for
        the heat pump power when both are running.
        """
        dt = datetime(year=2024, month=6, day=1, hour=10, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=8)

        tariffs = 0.25 / 1000.0

        # Create home with heat pump and two climates
        home = MockHome()

        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        climate1 = MockClimateLoad(name="climate1", power=1500, piloted_device_name="heat_pump")
        climate2 = MockClimateLoad(name="climate2", power=1500, piloted_device_name="heat_pump")

        home.add_piloted_device(heat_pump)
        home.add_load(climate1)
        home.add_load(climate2)
        home.setup_topology()

        # Create mandatory constraints for both climates
        climate1_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=climate1,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=6),
            initial_value=0,
            target_value=3 * 3600,  # 3 hours of runtime
            power=1500,
        )
        climate1.push_live_constraint(dt, climate1_constraint)

        climate2_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=climate2,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=6),
            initial_value=0,
            target_value=3 * 3600,  # 3 hours of runtime
            power=1500,
        )
        climate2.push_live_constraint(dt, climate2_constraint)

        # Solar forecast with good production
        pv_forecast = []
        for h in range(8):
            hour = dt + timedelta(hours=h)
            if h < 2:
                solar_power = 3000
            elif h < 5:
                solar_power = 6000  # Peak solar
            else:
                solar_power = 2000
            pv_forecast.append((hour, solar_power))

        # Low base consumption
        unavoidable_consumption_forecast = []
        for h in range(8):
            hour = dt + timedelta(hours=h)
            unavoidable_consumption_forecast.append((hour, 500))

        # Create and run solver
        solver = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[climate1, climate2],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, battery_commands = solver.solve(with_self_test=True)

        # Verify basic solver output
        self.assertIsNotNone(load_commands)
        self.assertEqual(len(load_commands), 2)

        climate1_cmds = load_commands[0][1]
        climate2_cmds = load_commands[1][1]

        self.assertTrue(len(climate1_cmds) > 0, "Climate 1 should have commands")
        self.assertTrue(len(climate2_cmds) > 0, "Climate 2 should have commands")

        # Count ON commands for each climate
        climate1_on_count = sum(1 for _, cmd in climate1_cmds if not cmd.is_off_or_idle())
        climate2_on_count = sum(1 for _, cmd in climate2_cmds if not cmd.is_off_or_idle())

        print(f"Climate 1 ON commands: {climate1_on_count}")
        print(f"Climate 2 ON commands: {climate2_on_count}")

        # Both should have ON commands
        self.assertTrue(climate1_on_count > 0, "Climate 1 should have ON commands")
        self.assertTrue(climate2_on_count > 0, "Climate 2 should have ON commands")

    def test_solver_heat_pump_power_accounted_in_budget(self):
        """
        Test that the solver correctly accounts for heat pump power
        when the first climate turns on.

        When climate1 turns on:
        - climate1 power: 1500W
        - heat_pump power: 2000W (added because it's the first client)
        - Total: 3500W

        When climate2 also turns on:
        - climate2 power: 1500W
        - heat_pump power: 0W (already on)
        - Total additional: 1500W
        """
        dt = datetime(year=2024, month=6, day=1, hour=12, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=4)

        tariffs = 0.25 / 1000.0

        # Create home with heat pump and two climates
        home = MockHome()

        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        climate1 = MockClimateLoad(name="climate1", power=1500, piloted_device_name="heat_pump")
        climate2 = MockClimateLoad(name="climate2", power=1500, piloted_device_name="heat_pump")

        home.add_piloted_device(heat_pump)
        home.add_load(climate1)
        home.add_load(climate2)
        home.setup_topology()

        # Climate1 needs 2 hours, climate2 needs 1 hour
        climate1_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=climate1,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=3),
            initial_value=0,
            target_value=2 * 3600,
            power=1500,
        )
        climate1.push_live_constraint(dt, climate1_constraint)

        climate2_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=climate2,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=3),
            initial_value=0,
            target_value=1 * 3600,
            power=1500,
        )
        climate2.push_live_constraint(dt, climate2_constraint)

        # Exactly enough solar for the scenario
        # With both climates + heat pump: 1500 + 1500 + 2000 = 5000W
        pv_forecast = [(dt + timedelta(hours=h), 5500) for h in range(4)]
        unavoidable_consumption_forecast = [(dt + timedelta(hours=h), 500) for h in range(4)]

        solver = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[climate1, climate2],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, battery_commands = solver.solve(with_self_test=True)

        # Verify solver worked
        self.assertIsNotNone(load_commands)

        # Extract command lists
        climate1_cmds = load_commands[0][1]
        climate2_cmds = load_commands[1][1]

        # Print commands for debugging
        print("\nClimate 1 commands:")
        for time_cmd, cmd in climate1_cmds:
            print(f"  {time_cmd.strftime('%H:%M')}: {cmd.command} (power: {cmd.power_consign}W)")

        print("\nClimate 2 commands:")
        for time_cmd, cmd in climate2_cmds:
            print(f"  {time_cmd.strftime('%H:%M')}: {cmd.command} (power: {cmd.power_consign}W)")

        # Verify both climates got scheduled
        climate1_on = any(not cmd.is_off_or_idle() for _, cmd in climate1_cmds)
        climate2_on = any(not cmd.is_off_or_idle() for _, cmd in climate2_cmds)

        self.assertTrue(climate1_on, "Climate 1 should be scheduled to run")
        self.assertTrue(climate2_on, "Climate 2 should be scheduled to run")

    def test_solver_limited_power_prefers_one_climate(self):
        """
        Test that when power is limited, the solver prefers running one
        climate at a time rather than trying to run both.

        This tests the heat pump ref counting - running both would need:
        - climate1: 1500W
        - climate2: 1500W
        - heat_pump: 2000W (only once, shared)
        - Total: 5000W

        But running them sequentially:
        - First slot: climate1 (1500W) + heat_pump (2000W) = 3500W
        - Second slot: climate2 (1500W) + heat_pump (2000W) = 3500W
        """
        dt = datetime(year=2024, month=6, day=1, hour=12, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=4)

        tariffs = 0.25 / 1000.0

        home = MockHome()

        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        climate1 = MockClimateLoad(name="climate1", power=1500, piloted_device_name="heat_pump")
        climate2 = MockClimateLoad(name="climate2", power=1500, piloted_device_name="heat_pump")

        home.add_piloted_device(heat_pump)
        home.add_load(climate1)
        home.add_load(climate2)
        home.setup_topology()

        # Both need 1 hour each
        climate1_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=climate1,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=3),
            initial_value=0,
            target_value=1 * 3600,
            power=1500,
        )
        climate1.push_live_constraint(dt, climate1_constraint)

        climate2_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=climate2,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=3),
            initial_value=0,
            target_value=1 * 3600,
            power=1500,
        )
        climate2.push_live_constraint(dt, climate2_constraint)

        # Limited solar - only enough for one climate + heat pump at a time
        # 3500W available (can run one climate + heat pump)
        # But NOT enough for both climates + heat pump (would need 5000W)
        pv_forecast = [(dt + timedelta(hours=h), 4000) for h in range(4)]
        unavoidable_consumption_forecast = [(dt + timedelta(hours=h), 500) for h in range(4)]

        solver = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[climate1, climate2],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, battery_commands = solver.solve(with_self_test=True)

        self.assertIsNotNone(load_commands)

        climate1_cmds = load_commands[0][1]
        climate2_cmds = load_commands[1][1]

        # Both climates should eventually run (mandataory constraints)
        climate1_on_times = [time_cmd for time_cmd, cmd in climate1_cmds if not cmd.is_off_or_idle()]
        climate2_on_times = [time_cmd for time_cmd, cmd in climate2_cmds if not cmd.is_off_or_idle()]

        print(f"\nClimate 1 ON times: {[t.strftime('%H:%M') for t in climate1_on_times]}")
        print(f"Climate 2 ON times: {[t.strftime('%H:%M') for t in climate2_on_times]}")

        # Both should have some ON time
        self.assertTrue(len(climate1_on_times) > 0, "Climate 1 should run")
        self.assertTrue(len(climate2_on_times) > 0, "Climate 2 should run")

    def test_solver_three_climates_sequential_activation(self):
        """
        Test with three climates connected to one heat pump.
        Verifies that the solver handles multiple clients correctly.
        """
        dt = datetime(year=2024, month=6, day=1, hour=10, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=6)

        tariffs = 0.20 / 1000.0

        home = MockHome()

        heat_pump = MockPilotedDevice(name="heat_pump", power=2500)
        climate1 = MockClimateLoad(name="climate1", power=1000, piloted_device_name="heat_pump")
        climate2 = MockClimateLoad(name="climate2", power=1000, piloted_device_name="heat_pump")
        climate3 = MockClimateLoad(name="climate3", power=1000, piloted_device_name="heat_pump")

        home.add_piloted_device(heat_pump)
        home.add_load(climate1)
        home.add_load(climate2)
        home.add_load(climate3)
        home.setup_topology()

        # Each climate needs 1 hour
        for i, climate in enumerate([climate1, climate2, climate3]):
            constraint = TimeBasedSimplePowerLoadConstraint(
                time=dt,
                load=climate,
                type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
                end_of_constraint=dt + timedelta(hours=5),
                initial_value=0,
                target_value=1 * 3600,
                power=1000,
            )
            climate.push_live_constraint(dt, constraint)

        # Moderate solar
        pv_forecast = [(dt + timedelta(hours=h), 4500) for h in range(6)]
        unavoidable_consumption_forecast = [(dt + timedelta(hours=h), 500) for h in range(6)]

        solver = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[climate1, climate2, climate3],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, battery_commands = solver.solve(with_self_test=True)

        self.assertIsNotNone(load_commands)
        self.assertEqual(len(load_commands), 3)

        # Verify all three climates get scheduled
        for i, (load, cmds) in enumerate(load_commands):
            on_count = sum(1 for _, cmd in cmds if not cmd.is_off_or_idle())
            print(f"Climate {i + 1} ON slots: {on_count}")
            self.assertTrue(on_count > 0, f"Climate {i + 1} should have ON commands")


class TestSolverWithBatteryAndPilotedDevice(TestCase):
    """Test solver with battery and piloted devices."""

    def test_solver_battery_heat_pump_interaction(self):
        """
        Test that the solver correctly handles battery and heat pump interaction.
        The heat pump power should be properly accounted when deciding battery usage.
        """
        dt = datetime(year=2024, month=6, day=1, hour=14, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=6)

        tariffs = 0.25 / 1000.0

        home = MockHome()

        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        climate1 = MockClimateLoad(name="climate1", power=1500, piloted_device_name="heat_pump")
        climate2 = MockClimateLoad(name="climate2", power=1500, piloted_device_name="heat_pump")

        home.add_piloted_device(heat_pump)
        home.add_load(climate1)
        home.add_load(climate2)
        home.setup_topology()

        # Battery
        battery = Battery(
            name="test_battery",
            **{CONF_BATTERY_MIN_CHARGE_PERCENT: 10.0, CONF_BATTERY_MAX_CHARGE_PERCENT: 95.0},
        )
        battery.capacity = 10000
        battery.max_charging_power = 5000
        battery.max_discharging_power = 5000
        battery._current_charge_value = 5000  # 50% charged

        # Constraints
        climate1_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=climate1,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=4),
            initial_value=0,
            target_value=2 * 3600,
            power=1500,
        )
        climate1.push_live_constraint(dt, climate1_constraint)

        climate2_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=climate2,
            type=CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,  # Best effort
            end_of_constraint=None,
            initial_value=0,
            target_value=2 * 3600,
            power=1500,
        )
        climate2.push_live_constraint(dt, climate2_constraint)

        # Solar declining through afternoon
        pv_forecast = []
        for h in range(6):
            hour = dt + timedelta(hours=h)
            if h < 2:
                solar_power = 5000
            elif h < 4:
                solar_power = 3000
            else:
                solar_power = 1000
            pv_forecast.append((hour, solar_power))

        unavoidable_consumption_forecast = [(dt + timedelta(hours=h), 500) for h in range(6)]

        solver = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[climate1, climate2],
            battery=battery,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, battery_commands = solver.solve(with_self_test=True)

        self.assertIsNotNone(load_commands)
        self.assertIsNotNone(battery_commands)

        # Print results for debugging
        print("\nClimate 1 commands:")
        for time_cmd, cmd in load_commands[0][1]:
            print(f"  {time_cmd.strftime('%H:%M')}: {cmd.command} (power: {cmd.power_consign}W)")

        print("\nClimate 2 commands:")
        for time_cmd, cmd in load_commands[1][1]:
            print(f"  {time_cmd.strftime('%H:%M')}: {cmd.command} (power: {cmd.power_consign}W)")

        print("\nBattery commands:")
        for time_cmd, cmd in battery_commands:
            print(f"  {time_cmd.strftime('%H:%M')}: {cmd.command} (power: {cmd.power_consign}W)")

        # Verify mandatory constraint is satisfied
        climate1_on_count = sum(1 for _, cmd in load_commands[0][1] if not cmd.is_off_or_idle())
        self.assertTrue(climate1_on_count > 0, "Climate 1 (mandatory) should run")


class TestSolverPowerConsignWithPilotedDevice(TestCase):
    """
    Test that the solver correctly accounts for power usage (including piloted devices)
    when loads are connected to piloted devices (heat pumps).

    Key behaviors (verified via solver._load_power_usage_for_test):
    - First climate ON: total power = climate_power + heat_pump_power
    - Second climate ON while first is ON: total power includes both climates + one heat_pump
    - When one climate turns OFF, the total power adjusts accordingly

    Note: power_consign on commands no longer reflects the heat pump power;
    use solver._load_power_usage_for_test to verify actual power consumption per slot.
    """

    def _get_slot_index_for_time(self, solver, target_time):
        """Helper to find the slot index for a given time."""
        for idx, slot_time in enumerate(solver._time_slots):
            if slot_time == target_time:
                return idx
            if idx + 1 < len(solver._time_slots) and slot_time <= target_time < solver._time_slots[idx + 1]:
                return idx
        return len(solver._time_slots) - 1

    def _get_command_state_at_slot(self, cmds, solver, slot_idx):
        """
        Get the command state at a specific slot index.
        Commands are only emitted on state change, so we need to find the last command
        before or at the slot time.
        """
        slot_time = solver._time_slots[slot_idx]
        current_cmd = None
        for t, cmd in cmds:
            if t <= slot_time:
                current_cmd = cmd
            else:
                break
        return current_cmd

    def _is_on_at_slot(self, cmds, solver, slot_idx):
        """Check if a load is ON at a specific slot index."""
        cmd = self._get_command_state_at_slot(cmds, solver, slot_idx)
        return cmd is not None and not cmd.is_off_or_idle()

    def test_first_climate_on_gets_heat_pump_power_in_consign(self):
        """
        Test that when only one climate is ON, the solver accounts for
        both the climate power AND the heat pump power.

        Expected total power usage: 1500W (climate) + 2000W (heat_pump) = 3500W
        """
        dt = datetime(year=2024, month=6, day=1, hour=12, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=2)

        tariffs = 0.25 / 1000.0

        home = MockHome()

        heat_pump_power = 2000
        climate_power = 1500

        heat_pump = MockPilotedDevice(name="heat_pump", power=heat_pump_power)
        climate1 = MockClimateLoad(name="climate1", power=climate_power, piloted_device_name="heat_pump")

        home.add_piloted_device(heat_pump)
        home.add_load(climate1)
        home.setup_topology()

        # Climate1 needs to run for 1 hour
        climate1_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=climate1,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=2),
            initial_value=0,
            target_value=1 * 3600,
            power=climate_power,
        )
        climate1.push_live_constraint(dt, climate1_constraint)

        # Plenty of solar to run
        pv_forecast = [(dt + timedelta(hours=h), 6000) for h in range(2)]
        unavoidable_consumption_forecast = [(dt + timedelta(hours=h), 500) for h in range(2)]

        solver = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[climate1],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, battery_commands = solver.solve(with_self_test=True)

        self.assertIsNotNone(load_commands)
        climate1_cmds = load_commands[0][1]

        expected_power = climate_power + heat_pump_power  # 1500 + 2000 = 3500W

        print("\n=== First Climate ON Gets Heat Pump Power ===")
        print(
            f"Expected total power usage: {expected_power}W (climate: {climate_power}W + heat_pump: {heat_pump_power}W)"
        )

        # Check all slots where climate1 is ON - use len of power array
        found_on_slot = False
        num_slots = len(solver._load_power_usage_for_test)
        for slot_idx in range(num_slots):
            if self._is_on_at_slot(climate1_cmds, solver, slot_idx):
                found_on_slot = True
                actual_power = solver._load_power_usage_for_test[slot_idx]
                print(
                    f"  slot {slot_idx} ({solver._time_slots[slot_idx].strftime('%H:%M')}): power usage = {actual_power}W"
                )
                self.assertEqual(
                    actual_power,
                    expected_power,
                    f"Total power usage should be {expected_power}W (climate + heat_pump), got {actual_power}W",
                )

        self.assertTrue(found_on_slot, "Climate 1 should have ON slots")

    def test_second_climate_on_gets_only_climate_power_in_consign(self):
        """
        Test that when a second climate turns ON while the first is already ON,
        the total power usage accounts for both climates but only one heat pump.

        Scenario:
        - Both climates need to run at the same time (overlapping)
        - If overlapping: Total power = Climate1 (1500W) + Climate2 (1500W) + HeatPump (2000W) = 5000W
        - If sequential: Each slot uses Climate (1500W) + HeatPump (2000W) = 3500W

        The solver may choose to run them sequentially OR overlapping.
        """
        dt = datetime(year=2024, month=6, day=1, hour=12, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=2)  # Shorter window to force overlap

        tariffs = 0.25 / 1000.0

        home = MockHome()

        heat_pump_power = 2000
        climate_power = 1500

        heat_pump = MockPilotedDevice(name="heat_pump", power=heat_pump_power)
        climate1 = MockClimateLoad(name="climate1", power=climate_power, piloted_device_name="heat_pump")
        climate2 = MockClimateLoad(name="climate2", power=climate_power, piloted_device_name="heat_pump")

        home.add_piloted_device(heat_pump)
        home.add_load(climate1)
        home.add_load(climate2)
        home.setup_topology()

        # Both climates need 1.5 hours in a 2-hour window - they MUST overlap by at least 1 hour
        climate1_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=climate1,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=2),
            initial_value=0,
            target_value=int(1.5 * 3600),  # 1.5 hours = 5400s
            power=climate_power,
        )
        climate1.push_live_constraint(dt, climate1_constraint)

        climate2_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=climate2,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=2),
            initial_value=0,
            target_value=int(1.5 * 3600),  # 1.5 hours = 5400s
            power=climate_power,
        )
        climate2.push_live_constraint(dt, climate2_constraint)

        # Enough solar to run both simultaneously
        # Both climates + heat pump = 1500 + 1500 + 2000 = 5000W
        pv_forecast = [(dt + timedelta(hours=h), 7000) for h in range(2)]
        unavoidable_consumption_forecast = [(dt + timedelta(hours=h), 500) for h in range(2)]

        solver = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[climate1, climate2],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, battery_commands = solver.solve(with_self_test=True)

        self.assertIsNotNone(load_commands)

        climate1_cmds = load_commands[0][1]
        climate2_cmds = load_commands[1][1]

        print("\n=== Second Climate ON Gets Only Climate Power (Total Power Check) ===")
        print(f"Heat pump power: {heat_pump_power}W, Climate power: {climate_power}W")

        power_with_both = 2 * climate_power + heat_pump_power  # 5000W
        power_with_one = climate_power + heat_pump_power  # 3500W

        # Categorize all slots by state - iterate over power usage array
        both_on_count = 0
        only_c1_count = 0
        only_c2_count = 0

        num_slots = len(solver._load_power_usage_for_test)
        print("\nSlot-by-slot power usage verification:")
        for slot_idx in range(num_slots):
            c1_on = self._is_on_at_slot(climate1_cmds, solver, slot_idx)
            c2_on = self._is_on_at_slot(climate2_cmds, solver, slot_idx)
            actual_power = solver._load_power_usage_for_test[slot_idx]
            slot_time = solver._time_slots[slot_idx]

            state_str = "NONE"
            if c1_on and c2_on:
                both_on_count += 1
                state_str = "BOTH"
                expected = power_with_both
            elif c1_on:
                only_c1_count += 1
                state_str = "C1_ONLY"
                expected = power_with_one
            elif c2_on:
                only_c2_count += 1
                state_str = "C2_ONLY"
                expected = power_with_one
            else:
                expected = 0

            print(f"  {state_str} at {slot_time.strftime('%H:%M')}: {actual_power}W (expected {expected}W)")

            if c1_on and c2_on:
                self.assertEqual(
                    actual_power, power_with_both, f"When both ON: should have {power_with_both}W, got {actual_power}W"
                )
            elif c1_on:
                self.assertEqual(
                    actual_power,
                    power_with_one,
                    f"When only Climate1 ON: should have {power_with_one}W, got {actual_power}W",
                )
            elif c2_on:
                self.assertEqual(
                    actual_power,
                    power_with_one,
                    f"When only Climate2 ON: should have {power_with_one}W, got {actual_power}W",
                )

        print(f"\nSlot counts - Both ON: {both_on_count}, Only C1: {only_c1_count}, Only C2: {only_c2_count}")

        # At least one climate should have run
        self.assertTrue(
            only_c1_count > 0 or only_c2_count > 0 or both_on_count > 0, "At least one climate should have ON slots"
        )

        print("✅ Power usage test passed!")

    def test_climate_off_overlap_transfers_heat_pump_power_to_remaining(self):
        """
        Test the scenario where:
        1. Both climates start ON (heat pump power shared)
        2. One climate turns OFF
        3. The total power usage adjusts correctly (remaining climate + heat pump)

        This tests that the solver correctly tracks power usage through transitions.
        """
        dt = datetime(year=2024, month=6, day=1, hour=12, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        num_tot_hours = 8
        end_time = dt + timedelta(hours=num_tot_hours)

        tariffs = 0.25 / 1000.0

        home = MockHome()

        heat_pump_power = 2000
        climate_power = 1500

        heat_pump = MockPilotedDevice(name="heat_pump", power=heat_pump_power)
        climate1 = MockClimateLoad(name="climate1", power=climate_power, piloted_device_name="heat_pump")
        climate2 = MockClimateLoad(name="climate2", power=climate_power, piloted_device_name="heat_pump")

        home.add_piloted_device(heat_pump)
        home.add_load(climate1)
        home.add_load(climate2)
        home.setup_topology()

        # Climate1 needs 3 hours, Climate2 needs 3 hours (staggered windows)
        climate1_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=climate1,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=4),
            start_of_constraint=dt + timedelta(hours=1),
            initial_value=0,
            target_value=3 * 3600,  # 3 hours
            power=climate_power,
        )
        climate1.push_live_constraint(dt, climate1_constraint)

        climate2_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=climate2,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=6),
            start_of_constraint=dt + timedelta(hours=3),
            initial_value=0,
            target_value=3 * 3600,  # 3 hours
            power=climate_power,
        )
        climate2.push_live_constraint(dt, climate2_constraint)

        # Enough solar
        pv_forecast = [(dt + timedelta(hours=h), 6000) for h in range(num_tot_hours)]
        unavoidable_consumption_forecast = [(dt + timedelta(hours=h), 500) for h in range(num_tot_hours)]

        solver = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[climate1, climate2],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, battery_commands = solver.solve(with_self_test=True)

        self.assertIsNotNone(load_commands)
        climate1_cmds = load_commands[0][1]
        climate2_cmds = load_commands[1][1]

        print("\n=== Climate OFF Transfers Heat Pump Power (Overlap Test) ===")
        print("Climate 1 needs 3h, Climate 2 needs 3h in staggered window")

        power_with_both = 2 * climate_power + heat_pump_power  # 5000W
        power_with_one = climate_power + heat_pump_power  # 3500W

        # Categorize all slots by state
        both_on_count = 0
        only_c1_count = 0
        only_c2_count = 0

        num_slots = len(solver._load_power_usage_for_test)
        print("\nSlot-by-slot power usage verification:")
        for slot_idx in range(num_slots):
            c1_on = self._is_on_at_slot(climate1_cmds, solver, slot_idx)
            c2_on = self._is_on_at_slot(climate2_cmds, solver, slot_idx)
            actual_power = solver._load_power_usage_for_test[slot_idx]
            slot_time = solver._time_slots[slot_idx]

            if c1_on and c2_on:
                both_on_count += 1
                print(f"  Both ON at {slot_time.strftime('%H:%M')}: {actual_power}W (expected {power_with_both}W)")
                self.assertEqual(
                    actual_power, power_with_both, f"When both ON: should have {power_with_both}W, got {actual_power}W"
                )
            elif c1_on:
                only_c1_count += 1
                print(f"  Only C1 ON at {slot_time.strftime('%H:%M')}: {actual_power}W (expected {power_with_one}W)")
                self.assertEqual(
                    actual_power,
                    power_with_one,
                    f"When only Climate1 ON: should have {power_with_one}W, got {actual_power}W",
                )
            elif c2_on:
                only_c2_count += 1
                print(f"  Only C2 ON at {slot_time.strftime('%H:%M')}: {actual_power}W (expected {power_with_one}W)")
                self.assertEqual(
                    actual_power,
                    power_with_one,
                    f"When only Climate2 ON: should have {power_with_one}W, got {actual_power}W",
                )

        print(f"\nSlot counts - Both ON: {both_on_count}, Only C1: {only_c1_count}, Only C2: {only_c2_count}")

        # We should have at least one ON slot
        self.assertTrue(both_on_count > 0 or only_c1_count > 0 or only_c2_count > 0, "Should have some ON slots")

    def test_power_consign_transition_sequence(self):
        """
        Test a complete transition sequence:
        1. Only Climate1 ON -> total power = 3500W (1500 + 2000)
        2. Climate2 also turns ON -> total power = 5000W (1500 + 1500 + 2000)
        3. Climate1 turns OFF -> total power = 3500W (1500 + 2000)

        This tests that the solver correctly tracks total power usage through transitions.
        """
        dt = datetime(year=2024, month=6, day=1, hour=10, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=6)

        tariffs = 0.25 / 1000.0

        home = MockHome()

        heat_pump_power = 2000
        climate_power = 1500

        heat_pump = MockPilotedDevice(name="heat_pump", power=heat_pump_power)
        climate1 = MockClimateLoad(name="climate1", power=climate_power, piloted_device_name="heat_pump")
        climate2 = MockClimateLoad(name="climate2", power=climate_power, piloted_device_name="heat_pump")

        home.add_piloted_device(heat_pump)
        home.add_load(climate1)
        home.add_load(climate2)
        home.setup_topology()

        # Climate1: Must finish by hour 3
        # Climate2: Starts being relevant at hour 2
        climate1_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=climate1,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=3),  # Must finish by hour 3
            initial_value=0,
            target_value=2 * 3600,  # 2 hours
            power=climate_power,
        )
        climate1.push_live_constraint(dt, climate1_constraint)

        climate2_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt + timedelta(hours=2),  # Starts being relevant at hour 2
            load=climate2,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=6),
            initial_value=0,
            target_value=2 * 3600,  # 2 hours
            power=climate_power,
        )
        climate2.push_live_constraint(dt, climate2_constraint)

        # Enough solar throughout
        pv_forecast = [(dt + timedelta(hours=h), 6000) for h in range(6)]
        unavoidable_consumption_forecast = [(dt + timedelta(hours=h), 500) for h in range(6)]

        solver = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[climate1, climate2],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, battery_commands = solver.solve(with_self_test=True)

        self.assertIsNotNone(load_commands)
        climate1_cmds = load_commands[0][1]
        climate2_cmds = load_commands[1][1]

        print("\n=== Power Usage Transition Sequence ===")

        power_with_both = 2 * climate_power + heat_pump_power  # 5000W
        power_with_one = climate_power + heat_pump_power  # 3500W

        num_slots = len(solver._load_power_usage_for_test)
        print("Time sequence of commands and power usage:")
        for slot_idx in range(num_slots):
            c1_on = self._is_on_at_slot(climate1_cmds, solver, slot_idx)
            c2_on = self._is_on_at_slot(climate2_cmds, solver, slot_idx)
            actual_power = solver._load_power_usage_for_test[slot_idx]
            slot_time = solver._time_slots[slot_idx]

            c1_str = "ON" if c1_on else "OFF"
            c2_str = "ON" if c2_on else "OFF"

            print(f"  {slot_time.strftime('%H:%M')}: C1={c1_str}, C2={c2_str}, Total power usage={actual_power}W")

            if c1_on and not c2_on:
                # Only C1 on -> total power = climate + HP
                self.assertEqual(
                    actual_power, power_with_one, f"When only C1 ON: should have {power_with_one}W, got {actual_power}W"
                )
            elif c2_on and not c1_on:
                # Only C2 on -> total power = climate + HP
                self.assertEqual(
                    actual_power, power_with_one, f"When only C2 ON: should have {power_with_one}W, got {actual_power}W"
                )
            elif c1_on and c2_on:
                # Both on -> total power = 2 climates + HP
                self.assertEqual(
                    actual_power, power_with_both, f"When both ON: should have {power_with_both}W, got {actual_power}W"
                )


class TestEdgeCases(TestCase):
    """Test edge cases for piloted devices."""

    def test_piloted_device_no_power(self):
        """Test piloted device with zero power."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=0)
        climate = MockClimateLoad(name="climate", power=1500, piloted_device_name="heat_pump")
        heat_pump.clients.append(climate)
        heat_pump.prepare_slots_for_piloted_device_budget(10)

        # Should return 0 since heat pump power is 0
        delta = heat_pump.possible_delta_power_for_slot(0, add=True)
        self.assertEqual(delta, 0)

    def test_piloted_device_multiple_slots_independent(self):
        """Test that different slots are tracked independently."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        climate = MockClimateLoad(name="climate", power=1500)
        heat_pump.clients.append(climate)
        heat_pump.prepare_slots_for_piloted_device_budget(5)

        # Add to slot 0
        heat_pump.update_num_demanding_clients_for_slot(0, add=True)

        # Slot 0 should have 1, others should have 0
        self.assertEqual(heat_pump.num_demanding_clients[0], 1)
        self.assertEqual(heat_pump.num_demanding_clients[1], 0)
        self.assertEqual(heat_pump.num_demanding_clients[2], 0)

        # Add to slot 2
        heat_pump.update_num_demanding_clients_for_slot(2, add=True)

        self.assertEqual(heat_pump.num_demanding_clients[0], 1)
        self.assertEqual(heat_pump.num_demanding_clients[1], 0)
        self.assertEqual(heat_pump.num_demanding_clients[2], 1)

    def test_is_piloted_device_activated(self):
        """Test the is_piloted_device_activated property."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        climate1 = MockClimateLoad(name="climate1", power=1500)
        climate2 = MockClimateLoad(name="climate2", power=1500)
        heat_pump.clients.extend([climate1, climate2])

        # Both climates have no command - pump should be inactive
        climate1.current_command = None
        climate2.current_command = None
        self.assertFalse(heat_pump.is_piloted_device_activated)

        # Climate1 has ON command - pump should be active
        climate1.current_command = copy_command(CMD_ON)
        self.assertTrue(heat_pump.is_piloted_device_activated)

        # Climate1 has OFF command, climate2 has ON - pump should be active
        climate1.current_command = copy_command(CMD_OFF)
        climate2.current_command = copy_command(CMD_ON)
        self.assertTrue(heat_pump.is_piloted_device_activated)

        # Both have OFF - pump should be inactive
        climate1.current_command = copy_command(CMD_OFF)
        climate2.current_command = copy_command(CMD_OFF)
        self.assertFalse(heat_pump.is_piloted_device_activated)


@pytest.mark.integration
class TestPilotedDeviceMultiClientStress(TestCase):
    """Test piloted device coordination with 3+ client devices (AC #7).

    Stress tests for multi-client scenarios: pilot ON/OFF logic,
    client addition/removal, and power delta accuracy.
    """

    def setUp(self):
        self.dt = datetime(year=2024, month=6, day=1, hour=6, minute=0, second=0, tzinfo=pytz.UTC)

    def test_pilot_on_when_any_of_four_clients_active(self):
        """Pilot activates when any one of 4 clients is ON."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=3000)
        clients = [MockClimateLoad(name=f"climate_{i}", power=1000) for i in range(4)]
        for c in clients:
            heat_pump.clients.append(c)
            c.current_command = copy_command(CMD_OFF)
            c.qs_enable_device = True

        # All off -> pump inactive
        self.assertFalse(heat_pump.is_piloted_device_activated)

        # One client on -> pump active
        clients[2].current_command = copy_command(CMD_ON)
        self.assertTrue(heat_pump.is_piloted_device_activated)

    def test_pilot_off_only_when_all_clients_off(self):
        """Pilot turns OFF only when ALL clients are OFF."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=3000)
        clients = [MockClimateLoad(name=f"climate_{i}", power=1000) for i in range(3)]
        for c in clients:
            heat_pump.clients.append(c)
            c.current_command = copy_command(CMD_ON)
            c.qs_enable_device = True

        # All on -> pump active
        self.assertTrue(heat_pump.is_piloted_device_activated)

        # Turn off one -> still active
        clients[0].current_command = copy_command(CMD_OFF)
        self.assertTrue(heat_pump.is_piloted_device_activated)

        # Turn off second -> still active (third still on)
        clients[1].current_command = copy_command(CMD_OFF)
        self.assertTrue(heat_pump.is_piloted_device_activated)

        # Turn off last -> pump inactive
        clients[2].current_command = copy_command(CMD_OFF)
        self.assertFalse(heat_pump.is_piloted_device_activated)

    def test_power_delta_first_and_subsequent_clients(self):
        """First client adds pilot power, subsequent add zero."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=3000)
        clients = [MockClimateLoad(name=f"c_{i}", power=1000) for i in range(4)]
        for c in clients:
            heat_pump.clients.append(c)

        heat_pump.prepare_slots_for_piloted_device_budget(10)

        # First client -> pilot power
        delta = heat_pump.update_num_demanding_clients_for_slot(0, add=True)
        self.assertEqual(delta, 3000)
        self.assertEqual(heat_pump.num_demanding_clients[0], 1)

        # Second client -> no additional pilot power
        delta = heat_pump.update_num_demanding_clients_for_slot(0, add=True)
        self.assertEqual(delta, 0)
        self.assertEqual(heat_pump.num_demanding_clients[0], 2)

        # Third client -> still no additional
        delta = heat_pump.update_num_demanding_clients_for_slot(0, add=True)
        self.assertEqual(delta, 0)
        self.assertEqual(heat_pump.num_demanding_clients[0], 3)

    def test_power_delta_last_client_removal_returns_pilot_power(self):
        """Only the last client removal returns pilot power delta."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=3000)
        clients = [MockClimateLoad(name=f"c_{i}", power=1000) for i in range(3)]
        for c in clients:
            heat_pump.clients.append(c)

        heat_pump.prepare_slots_for_piloted_device_budget(10)

        # Add 3 clients
        for _ in range(3):
            heat_pump.update_num_demanding_clients_for_slot(0, add=True)
        self.assertEqual(heat_pump.num_demanding_clients[0], 3)

        # Remove first -> no pilot power change
        delta = heat_pump.update_num_demanding_clients_for_slot(0, add=False)
        self.assertEqual(delta, 0)
        self.assertEqual(heat_pump.num_demanding_clients[0], 2)

        # Remove second -> no pilot power change
        delta = heat_pump.update_num_demanding_clients_for_slot(0, add=False)
        self.assertEqual(delta, 0)
        self.assertEqual(heat_pump.num_demanding_clients[0], 1)

        # Remove last -> pilot power returned
        delta = heat_pump.update_num_demanding_clients_for_slot(0, add=False)
        self.assertEqual(delta, 3000)
        self.assertEqual(heat_pump.num_demanding_clients[0], 0)

    def test_concurrent_slots_with_multiple_clients(self):
        """Multiple slots track clients independently across many clients."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=2500)
        clients = [MockClimateLoad(name=f"c_{i}", power=800) for i in range(5)]
        for c in clients:
            heat_pump.clients.append(c)

        heat_pump.prepare_slots_for_piloted_device_budget(8)

        # Add to different slots
        heat_pump.update_num_demanding_clients_for_slot(0, add=True)
        heat_pump.update_num_demanding_clients_for_slot(0, add=True)
        heat_pump.update_num_demanding_clients_for_slot(3, add=True)
        heat_pump.update_num_demanding_clients_for_slot(7, add=True)
        heat_pump.update_num_demanding_clients_for_slot(7, add=True)
        heat_pump.update_num_demanding_clients_for_slot(7, add=True)

        self.assertEqual(heat_pump.num_demanding_clients[0], 2)
        self.assertEqual(heat_pump.num_demanding_clients[1], 0)
        self.assertEqual(heat_pump.num_demanding_clients[3], 1)
        self.assertEqual(heat_pump.num_demanding_clients[7], 3)

    def test_solver_four_climates_one_heat_pump(self):
        """Solver handles 4 climates connected to one heat pump."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=3000)
        climates = []
        for i in range(4):
            c = MockClimateLoad(name=f"climate_{i}", power=800, piloted_device_name="heat_pump")
            climates.append(c)

        home = MockHome()
        home.add_piloted_device(heat_pump)
        for c in climates:
            home.add_load(c)
        home.setup_topology()

        self.assertEqual(len(heat_pump.clients), 4)

        # Add mandatory constraints for all 4
        for c in climates:
            ct = TimeBasedSimplePowerLoadConstraint(
                time=self.dt,
                load=c,
                type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
                end_of_constraint=self.dt + timedelta(hours=16),
                initial_value=0,
                target_value=8 * 3600,
                power=c.min_p,
            )
            c.push_live_constraint(self.dt, ct)

        from tests.utils.scenario_builders import build_realistic_solar_forecast, create_test_battery

        battery = create_test_battery(
            capacity_wh=10000.0,
            initial_soc_percent=50.0,
            min_soc_percent=10.0,
            max_discharge_power=5000.0,
        )

        forecast = build_realistic_solar_forecast(self.dt, num_hours=18, peak_power=8000.0)
        consumption = [(self.dt + timedelta(hours=h), 500.0) for h in range(18)]

        solver = PeriodSolver(
            start_time=self.dt,
            end_time=self.dt + timedelta(hours=18),
            tariffs=0.20 / 1000.0,
            actionable_loads=climates,
            battery=battery,
            pv_forecast=forecast,
            unavoidable_consumption_forecast=consumption,
        )

        result, _ = solver.solve(with_self_test=True)
        assert result is not None

        # At least some climates should get commands
        clients_with_cmds = [r for r in result if r[0] in climates]
        assert len(clients_with_cmds) > 0, "Some climates should get commands"

    def test_disabled_client_does_not_activate_pilot(self):
        """Disabled clients don't count for pilot activation."""
        heat_pump = MockPilotedDevice(name="heat_pump", power=2000)
        c1 = MockClimateLoad(name="c1", power=1000)
        c2 = MockClimateLoad(name="c2", power=1000)
        c3 = MockClimateLoad(name="c3", power=1000)

        heat_pump.clients.extend([c1, c2, c3])

        # Disable first, then set commands (setter calls reset() which clears command)
        c1.qs_enable_device = False
        c1.current_command = copy_command(CMD_ON)
        c2.qs_enable_device = False
        c2.current_command = copy_command(CMD_ON)
        c3.current_command = copy_command(CMD_OFF)
        c3.qs_enable_device = True

        # Even though c1 and c2 have ON commands, they're disabled
        self.assertFalse(heat_pump.is_piloted_device_activated)

        # Enable c2 (reset() clears command), then set ON again
        c2.qs_enable_device = True
        c2.current_command = copy_command(CMD_ON)
        self.assertTrue(heat_pump.is_piloted_device_activated)


if __name__ == "__main__":
    import unittest

    unittest.main()

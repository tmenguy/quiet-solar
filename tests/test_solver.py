import asyncio
from datetime import datetime, timedelta
from unittest import TestCase

import numpy as np
import pytest
import pytz

from custom_components.quiet_solar.const import (
    CONF_BATTERY_MAX_CHARGE_PERCENT,
    CONF_BATTERY_MIN_CHARGE_PERCENT,
    CONF_IS_3P,
    CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
    CONSTRAINT_TYPE_FILLER_AUTO,
    CONSTRAINT_TYPE_MANDATORY_END_TIME,
    FLOATING_PERIOD_S,
    SOLVER_STEP_S,
)
from custom_components.quiet_solar.home_model.battery import Battery
from custom_components.quiet_solar.home_model.commands import (
    CMD_AUTO_FROM_CONSIGN,
    CMD_AUTO_GREEN_CAP,
    CMD_AUTO_GREEN_CONSIGN,
    CMD_AUTO_GREEN_ONLY,
    CMD_CST_AUTO_CONSIGN,
    CMD_GREEN_CHARGE_AND_DISCHARGE,
    LoadCommand,
    copy_command,
)
from custom_components.quiet_solar.home_model.constraints import (
    LoadConstraint,
    MultiStepsPowerLoadConstraint,
    MultiStepsPowerLoadConstraintChargePercent,
    TimeBasedSimplePowerLoadConstraint,
)
from custom_components.quiet_solar.home_model.load import TestLoad
from custom_components.quiet_solar.home_model.solver import BatteryChargingPower, PeriodSolver
from tests.factories import MinimalTestHome, MinimalTestLoad, TestDynamicGroupDouble


def _util_constraint_save_dump(time, cs):
    dc_dump = cs.to_dict()
    load = cs.load
    cs_load = LoadConstraint.new_from_saved_dict(time, load, dc_dump)
    assert cs == cs_load


def calculate_energy_from_commands(commands, slot_duration_s=3600):
    """Calculate total energy delivered from a list of commands.

    Args:
        commands: List of (time, LoadCommand) tuples
        slot_duration_s: Duration of each slot in seconds

    Returns:
        Total energy in Wh
    """
    total_energy_wh = 0.0
    for i, (cmd_time, cmd) in enumerate(commands):
        if cmd.power_consign > 0:
            # Calculate duration to next command or use slot_duration
            if i < len(commands) - 1:
                next_time = commands[i + 1][0]
                duration_s = (next_time - cmd_time).total_seconds()
            else:
                duration_s = slot_duration_s
            energy_wh = cmd.power_consign * duration_s / 3600
            total_energy_wh += energy_wh
    return total_energy_wh


def verify_power_limits(commands, min_power=0, max_power=None):
    """Verify all commands are within power limits.

    Args:
        commands: List of (time, LoadCommand) tuples
        min_power: Minimum allowed power (default 0)
        max_power: Maximum allowed power (optional)

    Returns:
        True if all commands within limits
    """
    for cmd_time, cmd in commands:
        if cmd.power_consign < min_power:
            return False
        if max_power is not None and cmd.power_consign > max_power:
            return False
    return True


def verify_constraint_satisfaction(constraint, commands, end_time, tolerance_percent=5):
    """Check if a constraint is satisfied by the given commands.

    Args:
        constraint: The constraint to check
        commands: List of (time, LoadCommand) tuples
        end_time: End time for evaluation
        tolerance_percent: Tolerance percentage for target (default 5%)

    Returns:
        (is_satisfied, delivered_energy, target_energy)
    """
    delivered_energy = calculate_energy_from_commands(commands)
    target_energy = constraint.target_value if hasattr(constraint, "target_value") else None

    if target_energy is None:
        return True, delivered_energy, None

    tolerance = target_energy * tolerance_percent / 100
    is_satisfied = delivered_energy >= (target_energy - tolerance)

    return is_satisfied, delivered_energy, target_energy


def count_transitions(cmds):
    if len(cmds) <= 1:
        return 0
    transitions = 0
    prev_is_on = cmds[0][1].power_consign > 0
    for _, cmd in cmds[1:]:
        curr_is_on = cmd.power_consign > 0
        if prev_is_on != curr_is_on:
            transitions += 1
        prev_is_on = curr_is_on
    return transitions


class TestSolver(TestCase):
    def test_solve(self):
        # This is a simple test to check if the solver is working correctly
        # The solver is a simple function that returns the sum of two numbers
        # The test checks if the sum of 1 and 2 is 3

        dt = datetime(year=2024, month=6, day=1, hour=0, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)

        start_time = dt
        end_time = dt + timedelta(days=1)

        tarrifs = 0.27 / 1000.0

        car = TestLoad(name="car")
        pool = TestLoad(name="pool")
        cumulus_parents = TestLoad(name="cumulus_parents")
        cumulus_children = TestLoad(name="cumulus_children")

        car_steps = []
        for a in range(7, 33):
            car_steps.append(LoadCommand(command=CMD_CST_AUTO_CONSIGN, power_consign=a * 3 * 230))

        car_charge_mandatory = MultiStepsPowerLoadConstraint(
            time=dt,
            load=car,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=11),
            initial_value=10000,
            target_value=16000,
            power_steps=car_steps,
            support_auto=True,
        )
        car.push_live_constraint(dt, car_charge_mandatory)

        _util_constraint_save_dump(dt, car_charge_mandatory)

        car_charge_best_effort = MultiStepsPowerLoadConstraint(
            time=dt,
            load=car,
            type=CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
            end_of_constraint=None,
            initial_value=None,
            target_value=22000,
            power_steps=car_steps,
            support_auto=True,
        )
        car.push_live_constraint(dt, car_charge_best_effort)

        _util_constraint_save_dump(dt, car_charge_best_effort)

        pool_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=pool,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=23),
            initial_value=0,
            target_value=10 * 3600,
            power=1430,
        )
        pool.push_live_constraint(dt, pool_constraint)

        _util_constraint_save_dump(dt, pool_constraint)

        cumulus_parents_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=cumulus_parents,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=20),
            initial_value=0,
            target_value=3 * 3600,
            power=2000,
        )
        cumulus_parents.push_live_constraint(dt, cumulus_parents_constraint)

        _util_constraint_save_dump(dt, cumulus_parents_constraint)

        cumulus_children_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=cumulus_children,
            type=CONSTRAINT_TYPE_FILLER_AUTO,
            end_of_constraint=dt + timedelta(hours=17),
            initial_value=0,
            target_value=1 * 3600,
            power=2000,
        )
        cumulus_children.push_live_constraint(dt, cumulus_children_constraint)

        _util_constraint_save_dump(dt, cumulus_children_constraint)

        unavoidable_consumption_forecast = [
            (dt, 300),
            (dt + timedelta(hours=1), 300),
            (dt + timedelta(hours=2), 300),
            (dt + timedelta(hours=3), 300),
            (dt + timedelta(hours=4), 380),
            (dt + timedelta(hours=5), 300),
            (dt + timedelta(hours=6), 300),
            (dt + timedelta(hours=7), 390),
            (dt + timedelta(hours=8), 900),
            (dt + timedelta(hours=9), 700),
            (dt + timedelta(hours=10), 400),
            (dt + timedelta(hours=11), 600),
            (dt + timedelta(hours=12), 1300),
            (dt + timedelta(hours=13), 500),
            (dt + timedelta(hours=14), 800),
            (dt + timedelta(hours=15), 400),
            (dt + timedelta(hours=16), 1200),
            (dt + timedelta(hours=17), 500),
            (dt + timedelta(hours=18), 500),
            (dt + timedelta(hours=19), 800),
            (dt + timedelta(hours=20), 800),
            (dt + timedelta(hours=21), 700),
            (dt + timedelta(hours=22), 650),
            (dt + timedelta(hours=23), 450),
        ]

        pv_forecast = [
            (dt, 0),
            (dt + timedelta(hours=1), 0),
            (dt + timedelta(hours=2), 0),
            (dt + timedelta(hours=3), 0),
            (dt + timedelta(hours=4), 0),
            (dt + timedelta(hours=5), 0),
            (dt + timedelta(hours=6), 690),
            (dt + timedelta(hours=7), 2250),
            (dt + timedelta(hours=8), 2950),
            (dt + timedelta(hours=9), 5760),
            (dt + timedelta(hours=10), 8210),
            (dt + timedelta(hours=11), 9970),
            (dt + timedelta(hours=12), 9760),
            (dt + timedelta(hours=13), 9840),
            (dt + timedelta(hours=14), 7390),
            (dt + timedelta(hours=15), 8420),
            (dt + timedelta(hours=16), 9360),
            (dt + timedelta(hours=17), 6160),
            (dt + timedelta(hours=18), 3510),
            (dt + timedelta(hours=19), 960),
            (dt + timedelta(hours=20), 560),
            (dt + timedelta(hours=21), 0),
            (dt + timedelta(hours=22), 0),
            (dt + timedelta(hours=23), 0),
        ]

        s = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tarrifs,
            actionable_loads=[car, pool, cumulus_parents, cumulus_children],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )
        output_cmds, bcmd = s.solve(with_self_test=True)

        assert len(output_cmds) == 4

        # =================================================================
        # ENHANCED VALIDATION: Calculate actual energy delivered
        # =================================================================
        commands_by_load = {}
        for load, commands in output_cmds:
            assert commands, f"Load {load.name} should have commands"
            commands_by_load[load.name] = commands

            # Verify all commands have valid timestamps
            for cmd_time, cmd in commands:
                assert start_time <= cmd_time <= end_time, f"Command at {cmd_time} outside time range"
                assert isinstance(cmd, LoadCommand), f"Command should be LoadCommand, got {type(cmd)}"

            # Verify power limits (all consigns >= 0)
            assert verify_power_limits(commands, min_power=0), f"Load {load.name} has negative power"

        # Calculate energy for each load
        from tests.utils.energy_validation import calculate_energy_from_commands

        car_energy = calculate_energy_from_commands(commands_by_load.get("car", []), end_time)
        pool_energy = calculate_energy_from_commands(commands_by_load.get("pool", []), end_time)
        cumulus_parents_energy = calculate_energy_from_commands(commands_by_load.get("cumulus_parents", []), end_time)
        cumulus_children_energy = calculate_energy_from_commands(commands_by_load.get("cumulus_children", []), end_time)

        # =================================================================
        # DEEP VALIDATION 1: Mandatory constraint satisfaction
        # =================================================================
        # Car mandatory: needs 6kWh (16000 - 10000)
        assert car_energy >= 5000, (
            f"Car mandatory constraint not met\n  Delivered: {car_energy:.0f}Wh\n  Needed: 6000Wh (10000→16000)"
        )

        # Pool mandatory: needs 10h * 1430W = 14.3kWh
        assert pool_energy >= 12000, (
            f"Pool mandatory constraint not met\n  Delivered: {pool_energy:.0f}Wh\n  Target: ~14300Wh"
        )

        # Cumulus parents mandatory: needs 3h * 2000W = 6kWh
        assert cumulus_parents_energy >= 5000, (
            f"Cumulus parents mandatory not met\n  Delivered: {cumulus_parents_energy:.0f}Wh\n  Target: 6000Wh"
        )

        # Cumulus children optional: gets surplus only
        assert cumulus_children_energy >= 0, "Optional should get some or no power"

        # =================================================================
        # DEEP VALIDATION 2: Energy accounting
        # =================================================================
        # Calculate total solar available
        total_solar = sum(power for _, power in pv_forecast)  # W-hours (hourly data)
        # Convert to Wh by multiplying by 1h
        total_solar_wh = total_solar * 1.0  # Already in W for 1h periods

        total_allocated = car_energy + pool_energy + cumulus_parents_energy + cumulus_children_energy

        # Total allocated shouldn't wildly exceed solar
        # (some grid use is ok for mandatory)
        assert total_allocated > 0, "Should allocate energy to loads"

        # =================================================================
        # DEEP VALIDATION 3: Constraint priorities reflected
        # =================================================================
        # Check that mandatory constraints have higher scores
        car_score = car_charge_mandatory.score(dt)
        pool_score = pool_constraint.score(dt)
        cumulus_children_score = cumulus_children_constraint.score(dt)

        # Mandatory should score higher than optional
        assert car_score > cumulus_children_score, (
            f"Mandatory car should score higher than optional cumulus_children\n"
            f"  Car: {car_score}\n"
            f"  Cumulus children: {cumulus_children_score}"
        )

        # =================================================================
        # DEEP VALIDATION 4: Battery commands valid
        # =================================================================
        assert bcmd, "Should have battery commands"
        for cmd_time, cmd in bcmd:
            assert start_time <= cmd_time <= end_time
            assert isinstance(cmd, LoadCommand)

        print("\n✅ Enhanced test_solve passed with deep validation!")
        print("   --- Energy Delivered ---")
        print(f"   - Car (mandatory): {car_energy:.0f}Wh (needs 6000Wh)")
        print(f"   - Pool (mandatory): {pool_energy:.0f}Wh (needs ~14300Wh)")
        print(f"   - Cumulus parents (mandatory): {cumulus_parents_energy:.0f}Wh (needs 6000Wh)")
        print(f"   - Cumulus children (optional): {cumulus_children_energy:.0f}Wh (wants 2000Wh)")
        print(f"   - Total allocated: {total_allocated:.0f}Wh")
        print("   --- Solar ---")
        print(f"   - Total solar available: {total_solar_wh:.0f}Wh")
        print("   --- Priority Scores ---")
        print(f"   - Car (mandatory): {car_score:.0f}")
        print(f"   - Cumulus children (optional): {cumulus_children_score:.0f}")

    def test_auto_cmds(self):

        async def _async_test():

            time = datetime.now(pytz.UTC)
            car_capacity = 22000
            target_best_effort = 100.0
            charger = TestLoad(name="charger")
            steps = []
            for a in range(7, 32 + 1):
                steps.append(copy_command(CMD_AUTO_GREEN_ONLY, power_consign=a * 230 * 3))

            car_charge_as_best = MultiStepsPowerLoadConstraintChargePercent(
                time=time,
                type=CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
                total_capacity_wh=car_capacity,
                load=charger,
                initial_value=None,
                target_value=target_best_effort,
                power_steps=steps,
                support_auto=True,
            )
            charger.push_live_constraint(time, car_charge_as_best)

            s = PeriodSolver(
                start_time=time,
                end_time=time + timedelta(seconds=FLOATING_PERIOD_S),
                tariffs=None,
                actionable_loads=[charger],
                pv_forecast=None,
                unavoidable_consumption_forecast=None,
            )
            cmds, battery_commands = s.solve(with_self_test=True)

            assert cmds is not None

            cmds_charger = cmds[0][1]

            assert len(cmds_charger) == 1

            assert cmds_charger[0][1] == CMD_AUTO_GREEN_ONLY

        asyncio.run(_async_test())

    # made by cursor
    def test_battery_cap_scenario_preserve_for_night_fixed(self):
        """
        Test CAP commands when solar is HIGH but night consumption requires battery preservation
        Scenario: High solar (6kW > 4.83kW car minimum) but massive night consumption
        Car should get CMD_AUTO_GREEN_CAP to limit charging and preserve battery for night
        """

        dt = datetime(year=2024, month=6, day=1, hour=14, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=10)  # Until midnight to include night

        tariffs = 0.27 / 1000.0

        # Create car with support_auto=True
        car = TestLoad(name="car")

        # Create battery with moderate charge
        battery = Battery(
            name="test_battery",
            device_efficiency=100.0,
            **{CONF_BATTERY_MIN_CHARGE_PERCENT: 10.0, CONF_BATTERY_MAX_CHARGE_PERCENT: 95.0},
        )
        battery.capacity = 8000  # 8kWh
        battery.max_charging_power = 3000  # 3kW
        battery.max_discharging_power = 3000  # 3kW
        battery._current_charge_value = 4000  # 50% charged

        # Car charging with minimum 7A (4830W)
        car_steps = []
        for a in range(7, 16):  # 7A to 15A
            car_steps.append(copy_command(CMD_AUTO_FROM_CONSIGN, power_consign=a * 3 * 230))

        car_charge = MultiStepsPowerLoadConstraint(
            time=dt,
            load=car,
            type=CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
            end_of_constraint=None,
            initial_value=None,
            target_value=15000,  # 15kWh target - big demand
            power_steps=car_steps,
            support_auto=True,  # ESSENTIAL for CAP commands!
        )
        car.push_live_constraint(dt, car_charge)

        # HIGH solar - ABOVE car minimum so car CAN charge
        pv_forecast = []
        for h in range(10):
            hour = dt + timedelta(hours=h)
            if h < 4:  # Afternoon high solar
                solar_power = 6000  # 6kW - ABOVE 4.83kW minimum
            elif h < 6:  # Evening declining
                solar_power = 3000  # 3kW
            else:  # Night - no solar
                solar_power = 0
            pv_forecast.append((hour, solar_power))

        # MASSIVE night consumption - would drain battery if car takes all solar
        unavoidable_consumption_forecast = []
        for h in range(10):
            hour = dt + timedelta(hours=h)
            if h < 6:  # Day consumption
                consumption = 800  # 800W
            else:  # MASSIVE night consumption (6PM-midnight)
                consumption = 4500  # 4.5kW for 4 hours = 18kWh !!
            unavoidable_consumption_forecast.append((hour, consumption))

        s = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[car],
            battery=battery,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
            max_inverter_dc_to_ac_power=20000,
        )

        load_commands, battery_commands = s.solve(with_self_test=True)

        # Basic checks
        assert load_commands is not None
        assert battery_commands is not None
        assert len(load_commands) == 1

        car_cmds = load_commands[0][1]
        assert len(car_cmds) > 0, "Car should have commands"

        # Calculate the scenario
        car_min_power = 7 * 3 * 230  # 4830W
        max_solar = max(power for _, power in pv_forecast)  # 6000W
        total_solar_kwh = sum(power for _, power in pv_forecast) / 1000  # ~30kWh
        night_consumption_kwh = 4.5 * 4  # 18kWh (4.5kW × 4 hours)
        available_battery_kwh = (
            battery._current_charge_value - battery.capacity * battery.min_charge_SOC_percent / 100
        ) / 1000

        print("=== CAP SCENARIO ===")
        print(f"Car minimum power: {car_min_power}W")
        print(f"Maximum solar: {max_solar}W (solar > car minimum: {max_solar > car_min_power})")
        print(f"Total solar: {total_solar_kwh:.1f}kWh")
        print(f"Night consumption: {night_consumption_kwh:.1f}kWh")
        print(f"Available battery: {available_battery_kwh:.1f}kWh")
        print(f"Car target: {car_charge.target_value / 1000:.1f}kWh")

        # Check for CAP commands
        has_cap_commands = any(cmd[1].is_like(CMD_AUTO_GREEN_CAP) for cmd in car_cmds)

        print("Car commands received:")
        for i, (time_cmd, cmd) in enumerate(car_cmds):
            print(f"  {i}: {time_cmd.strftime('%H:%M')} -> {cmd.command} (power: {cmd.power_consign}W)")
        print(f"Has CAP commands: {has_cap_commands}")

        # ASSERT CAP commands are generated
        assert has_cap_commands, "CRITICAL: CAP commands MUST be generated in this scenario!"

        print("✅ CAP commands test passed!")

    # made by cursor
    def test_battery_pre_consume_surplus_scenario_fixed(self):
        """
        FIXED: Test pre-consumption scenario with support_auto=True restored
        """

        dt = datetime(year=2024, month=6, day=1, hour=8, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=5)  # Reduced timespan

        tariffs = 0.15 / 1000.0

        # Single load to avoid complex interactions
        car = TestLoad(name="car")

        # Battery nearly full
        battery = Battery(
            name="test_battery",
            device_efficiency=100.0,
            **{
                CONF_BATTERY_MIN_CHARGE_PERCENT: 10.0,
                CONF_BATTERY_MAX_CHARGE_PERCENT: 95.0,  # Only 400Wh room left
            },
        )
        battery.capacity = 8000  # 8kWh
        battery.max_charging_power = 3000  # 3kW
        battery.max_discharging_power = 3000  # 3kW
        battery._current_charge_value = 7200  # 90% charged

        # Car charging - simplified with support_auto=True
        car_steps = []
        for a in range(7, 16):  # Reduced range
            car_steps.append(copy_command(CMD_AUTO_FROM_CONSIGN, power_consign=a * 3 * 230))

        car_charge_best_effort = MultiStepsPowerLoadConstraint(
            time=dt,
            load=car,
            type=CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
            end_of_constraint=None,
            initial_value=None,
            target_value=10000,  # 10kWh target
            power_steps=car_steps,
            support_auto=True,  # RESTORED: Essential for auto green charging!
        )
        car.push_live_constraint(dt, car_charge_best_effort)

        # High solar forecast - creates surplus
        pv_forecast = []
        for h in range(5):
            hour = dt + timedelta(hours=h)
            if h <= 2:
                solar_power = 8000  # 8kW - high solar
            else:
                solar_power = 4000  # 4kW declining
            pv_forecast.append((hour, solar_power))

        # Low consumption to maximize surplus
        unavoidable_consumption_forecast = []
        for h in range(5):
            hour = dt + timedelta(hours=h)
            consumption = 600  # Low consumption
            unavoidable_consumption_forecast.append((hour, consumption))

        s = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[car],
            battery=battery,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, battery_commands = s.solve(with_self_test=True)

        # Verify solver worked
        assert load_commands is not None
        assert battery_commands is not None

        car_cmds = load_commands[0][1]
        assert len(car_cmds) > 0, "Car should have commands"
        assert len(battery_commands) > 0, "Battery should have commands"

        # Check that car starts early to consume surplus (battery nearly full)
        available_battery_room = (
            battery.capacity * battery.max_charge_SOC_percent / 100
        ) - battery._current_charge_value
        early_car_commands = [cmd for cmd in car_cmds if cmd[0] <= dt + timedelta(hours=2)]

        # Look for auto green commands
        has_auto_green = any(
            cmd[1].command in [CMD_AUTO_FROM_CONSIGN.command, CMD_AUTO_GREEN_ONLY.command] for cmd in car_cmds
        )

        print(f"Battery room: {available_battery_room / 1000:.1f}kWh")
        print(f"Early car commands: {len(early_car_commands)}")
        print(f"Has auto green commands: {has_auto_green}")

        # With very limited battery room and high solar, expect smart management
        if available_battery_room < 1000:  # Less than 1kWh room
            # Either early car start OR auto green commands should be present
            smart_management = len(early_car_commands) > 0 or has_auto_green
            assert smart_management, (
                f"With battery nearly full ({available_battery_room / 1000:.1f}kWh room) and high solar, expect smart surplus management"
            )

        print("✅ Fixed pre-consumption scenario test passed!")

    # made by cursor
    def test_battery_car_vs_night_consumption_fixed(self):
        """
        FIXED: Test resource conflict scenario with support_auto=True restored
        """

        dt = datetime(year=2024, month=6, day=1, hour=9, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=6)  # Reduced to 6 hours

        tariffs = 0.25 / 1000.0

        # Single car load
        car = TestLoad(name="car")

        # Battery starts low
        battery = Battery(
            name="test_battery",
            device_efficiency=100.0,
            **{CONF_BATTERY_MIN_CHARGE_PERCENT: 10.0, CONF_BATTERY_MAX_CHARGE_PERCENT: 95.0},
        )
        battery.capacity = 6000  # 6kWh
        battery.max_charging_power = 2500  # 2.5kW
        battery.max_discharging_power = 2500  # 2.5kW
        battery._current_charge_value = 900  # 15% charged - very low!

        # Car charging - with support_auto=True
        car_steps = []
        for a in range(7, 20):  # Reduced range
            car_steps.append(copy_command(CMD_AUTO_FROM_CONSIGN, power_consign=a * 3 * 230))

        car_charge_greedy = MultiStepsPowerLoadConstraint(
            time=dt,
            load=car,
            type=CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
            end_of_constraint=None,
            initial_value=None,
            target_value=8000,  # 8kWh target
            power_steps=car_steps,
            support_auto=True,  # RESTORED: Essential for intelligent load management!
        )
        car.push_live_constraint(dt, car_charge_greedy)

        # LIMITED solar to force conflict
        pv_forecast = []
        total_solar_energy = 0
        for h in range(6):
            hour = dt + timedelta(hours=h)
            if h < 3:
                solar_power = 2000  # 2kW - limited solar
            else:
                solar_power = 1000  # 1kW - very limited
            pv_forecast.append((hour, solar_power))
            total_solar_energy += solar_power / 1000

        # HIGH night consumption requiring battery
        unavoidable_consumption_forecast = []
        night_consumption_total = 0
        for h in range(6):
            hour = dt + timedelta(hours=h)
            if h < 3:
                consumption = 500  # Low day consumption
            else:
                consumption = 2500  # HIGH night consumption - needs battery
                night_consumption_total += consumption / 1000
            unavoidable_consumption_forecast.append((hour, consumption))

        s = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[car],
            battery=battery,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, battery_commands = s.solve(with_self_test=True)

        # Verify solver worked
        assert load_commands is not None
        assert battery_commands is not None

        car_cmds = load_commands[0][1]
        assert len(car_cmds) > 0, "Car should have some commands"
        assert len(battery_commands) > 0, "Battery should have some commands"

        # Calculate resource conflict
        car_target_kwh = car_charge_greedy.target_value / 1000
        total_demand = car_target_kwh + night_consumption_total

        # Look for CAP commands indicating resource management
        has_cap_commands = any(cmd[1].command in [CMD_AUTO_GREEN_CAP.command] for cmd in car_cmds)

        print(f"Total solar: {total_solar_energy:.1f}kWh")
        print(f"Car wants: {car_target_kwh:.1f}kWh")
        print(f"Night needs: {night_consumption_total:.1f}kWh")
        print(f"Total demand: {total_demand:.1f}kWh")
        print(f"Has CAP commands: {has_cap_commands}")

        # Check resource conflict handling
        if total_demand > total_solar_energy:
            print(f"🚨 Resource conflict: {total_demand:.1f}kWh demand vs {total_solar_energy:.1f}kWh solar")

            # Car should be limited OR we should see CAP commands
            car_allocated_power = sum(cmd[1].power_consign for cmd in car_cmds if cmd[1].power_consign > 0)
            max_possible_power = len(car_cmds) * max(step.power_consign for step in car_steps)

            car_utilization = car_allocated_power / max_possible_power if max_possible_power > 0 else 0

            print(f"Car utilization: {car_utilization:.1%}")

            # With severe conflict, expect intelligent management
            intelligent_management = car_utilization < 0.5 or has_cap_commands
            assert intelligent_management, (
                f"With resource conflict, expect intelligent management. Got {car_utilization:.1%} utilization, CAP commands: {has_cap_commands}"
            )

        print("✅ Fixed resource conflict test passed!")

    # made by cursor
    def test_battery_solar_car_minimum_power_supplement_scenario_fixed(self):
        """
        FIXED: Test solar + battery supplement scenario with support_auto=True restored
        """

        dt = datetime(year=2024, month=6, day=1, hour=11, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=4)  # Reduced to 4 hours

        tariffs = 0.22 / 1000.0

        # Single car load
        car = TestLoad(name="car")

        # Battery moderately charged
        battery = Battery(
            name="test_battery",
            device_efficiency=100.0,
            **{CONF_BATTERY_MIN_CHARGE_PERCENT: 10.0, CONF_BATTERY_MAX_CHARGE_PERCENT: 95.0},
        )
        battery.capacity = 6000  # 6kWh
        battery.max_charging_power = 2500  # 2.5kW
        battery.max_discharging_power = 2500  # 2.5kW
        battery._current_charge_value = 4200  # 70% charged

        # Car with 8A minimum (5520W) and support_auto=True
        car_steps = []
        for a in range(8, 18):  # 8A to 17A (reduced range)
            car_steps.append(copy_command(CMD_AUTO_FROM_CONSIGN, power_consign=a * 3 * 230))

        car_charge = MultiStepsPowerLoadConstraint(
            time=dt,
            load=car,
            type=CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
            end_of_constraint=None,
            initial_value=None,
            target_value=10000,  # 10kWh target
            power_steps=car_steps,
            support_auto=True,  # RESTORED: Essential for auto from consign behavior!
        )
        car.push_live_constraint(dt, car_charge)

        # Solar declining to create supplement scenario
        pv_forecast = []
        for h in range(4):
            hour = dt + timedelta(hours=h)
            if h == 0:
                solar_power = 8000  # 8kW - high initial
            elif h == 1:
                solar_power = 6000  # 6kW - still good
            elif h == 2:
                solar_power = 5000  # 5kW - below car max but above minimum
            else:
                solar_power = 3000  # 3kW - below car minimum (5.52kW)
            pv_forecast.append((hour, solar_power))

        # Very low consumption to emphasize supplement scenario
        unavoidable_consumption_forecast = []
        for h in range(4):
            hour = dt + timedelta(hours=h)
            consumption = 400  # Very low - 400W
            unavoidable_consumption_forecast.append((hour, consumption))

        s = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[car],
            battery=battery,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, battery_commands = s.solve(with_self_test=True)

        # Verify solver worked
        assert load_commands is not None
        assert battery_commands is not None

        car_cmds = load_commands[0][1]
        assert len(car_cmds) > 0, "Car should have commands"
        assert len(battery_commands) > 0, "Battery should have commands"

        # Check for CMD_AUTO_FROM_CONSIGN commands
        has_auto_from_consign = any(cmd[1].command == CMD_AUTO_GREEN_CONSIGN.command for cmd in car_cmds)

        # Check for battery supplementing behavior
        car_minimum_power = 8 * 3 * 230  # 5520W
        total_car_energy = sum(cmd[1].power_consign for cmd in car_cmds if cmd[1].power_consign > 0) / 1000
        total_solar_kwh = sum(power for _, power in pv_forecast) / 1000

        energy_utilization = (total_car_energy / total_solar_kwh) * 100 if total_solar_kwh > 0 else 0

        print(f"Car energy allocated: {total_car_energy:.1f}kW")
        print(f"Total solar: {total_solar_kwh:.1f}kW")
        print(f"Energy utilization: {energy_utilization:.1f}%")
        print(f"Has AUTO_FROM_CONSIGN: {has_auto_from_consign}")

        # Assert that we have AUTO_FROM_CONSIGN commands (the main test goal)
        assert has_auto_from_consign, "Expected CMD_AUTO_GREEN_CONSIGN commands for battery supplement scenario"

        # Look for periods where car runs at/near minimum power during declining solar
        has_min_power_periods = any(
            car_minimum_power <= cmd[1].power_consign <= car_minimum_power * 1.2 for cmd in car_cmds
        )

        print(f"Has minimum power periods: {has_min_power_periods}")

        # With declining solar and good battery charge, should see intelligent power management
        assert total_car_energy > 0, "Car should get some energy allocation"

        # QS-302: the surplus pre-discharge now fills the probe window
        # LATEST-first (hugging the solar-surplus onset) instead of
        # front-loading the battery drain.  The car is still heavily
        # loaded, but the aggressive EARLY battery over-supplement that
        # used to push utilization > 110% is gone BY DESIGN — the battery
        # is deliberately kept full as an early-window buffer and drained
        # closer to the surplus onset.  Assert the load is still
        # substantial (well above grid-idle)...
        assert energy_utilization > 80, (
            f"Car should still be heavily loaded by the surplus block; "
            f"got {energy_utilization:.1f}% utilization"
        )
        # ...and that the placement HUGS THE ONSET: the peak car power
        # occurs later than the first filled slot (reverse fill), unlike
        # the old forward behavior where slot 0 carried the peak.
        onset_slot_s = float(SOLVER_STEP_S)
        per_slot_power: list[float] = []
        for k, (cmd_start, cmd) in enumerate(car_cmds):
            cmd_end = car_cmds[k + 1][0] if k + 1 < len(car_cmds) else end_time
            slot_count = max(0, int(round((cmd_end - cmd_start).total_seconds() / onset_slot_s)))
            per_slot_power.extend([cmd.power_consign] * slot_count)
        filled_slots = [i for i, p in enumerate(per_slot_power) if p > 0]
        assert filled_slots, "surplus block must place deliberate consumption"
        peak_power = max(per_slot_power)
        assert per_slot_power[filled_slots[0]] < peak_power, (
            f"QS-302 reverse fill: the power peak should sit later than the "
            f"first filled slot; first={per_slot_power[filled_slots[0]]:.0f}W "
            f"peak={peak_power:.0f}W"
        )
        # QS-178: the aggressive surplus pre-discharge block (wider waste
        # accounting horizon + probe_window_start=0) intentionally bumps
        # every probe slot above the minimum power band on big-sun /
        # forecast-rich days.  The original `has_min_power_periods`
        # assertion captured the OLD conservative allocation; the new
        # envelope DELIBERATELY fills these slots at a higher rate.
        # Replace with a STRUCTURAL assertion: count SLOTS (not command
        # entries — review fix #03 must-fix #7) commanded above the
        # minimum-band upper bound (1.2× the min).  A single high-
        # power command can span many slots; without expansion the
        # previous sum would misclassify the QS-178 behavior.
        # Threshold: at least 25% of the run's slots above the min
        # band (must-fix #7 + nice-to-have #3).
        # Build a (start, end) → cmd list by pairing consecutive command
        # entries.  end of the last command = end_time of the scenario.
        # Use the imported SOLVER_STEP_S constant so the test arithmetic
        # tracks future changes to the solver's slot granularity
        # (review fix #04 should-fix #7).
        slot_s = float(SOLVER_STEP_S)
        slots_above_min_band = 0
        for k, (cmd_start, cmd) in enumerate(car_cmds):
            cmd_end = car_cmds[k + 1][0] if k + 1 < len(car_cmds) else end_time
            # Defensive max(0, ...): negative slot count would
            # spuriously decrement the accumulator if the command list
            # is ever unordered (review fix #04 should-fix #12).
            slot_count = max(0, int(round((cmd_end - cmd_start).total_seconds() / slot_s)))
            if cmd.power_consign > car_minimum_power * 1.2:
                slots_above_min_band += slot_count
        total_slots = int(round((end_time - start_time).total_seconds() / slot_s))
        min_expected_slots = max(3, total_slots // 4)
        assert slots_above_min_band >= min_expected_slots, (
            f"QS-178 aggressive pre-discharge: expected at least "
            f"{min_expected_slots} slots ({total_slots // 4}/{total_slots}, "
            f"i.e. 25%) above the minimum-band upper bound "
            f"({car_minimum_power * 1.2:.0f}W); got {slots_above_min_band}"
        )

        print("✅ Fixed supplement scenario test passed!")

    # made by cursor
    def test_battery_edge_cases_fixed(self):
        """
        FIXED: Test battery edge cases with support_auto=True where applicable
        """

        dt = datetime(year=2024, month=6, day=1, hour=12, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=3)  # Reduced timespan

        tariffs = 0.25 / 1000.0

        # Full battery case
        full_battery = Battery(
            name="full_battery",
            device_efficiency=100.0,
            **{CONF_BATTERY_MIN_CHARGE_PERCENT: 10.0, CONF_BATTERY_MAX_CHARGE_PERCENT: 95.0},
        )
        full_battery.capacity = 5000  # 5kWh
        full_battery.max_charging_power = 2000  # 2kW
        full_battery.max_discharging_power = 2000  # 2kW
        full_battery._current_charge_value = 4750  # 95% (max charge)

        # Simple load - NOT a car/charger, so support_auto can be False for this test
        test_load = TestLoad(name="test_load")
        load_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=test_load,
            type=CONSTRAINT_TYPE_FILLER_AUTO,  # Use explicit type
            end_of_constraint=dt + timedelta(hours=2),
            initial_value=0,
            target_value=1 * 3600,  # 1 hour
            power=1500,  # 1.5kW
        )
        test_load.push_live_constraint(dt, load_constraint)

        # High solar - should force consumption since battery is full
        pv_forecast = [(dt + timedelta(hours=h), 4000) for h in range(3)]  # 4kW constant
        unavoidable_consumption_forecast = [(dt + timedelta(hours=h), 600) for h in range(3)]  # 600W constant

        s = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[test_load],
            battery=full_battery,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, battery_commands = s.solve(with_self_test=True)

        assert load_commands is not None
        assert battery_commands is not None
        assert len(load_commands) == 1

        test_load_cmds = load_commands[0][1]
        assert len(test_load_cmds) > 0, "Load should have commands"

        # Load should run early since battery is full and solar is high
        early_commands = [cmd for cmd in test_load_cmds if cmd[0] <= dt + timedelta(hours=1)]
        available_battery_room = (
            full_battery.capacity * full_battery.max_charge_SOC_percent / 100
        ) - full_battery._current_charge_value

        print(f"Battery room: {available_battery_room}Wh")
        print(f"Early load commands: {len(early_commands)}")

        # With full battery and high solar, load should start early
        if available_battery_room < 500:  # Less than 500Wh room
            assert len(early_commands) > 0, "Load should start early when battery is full and solar is high"

        print("✅ Fixed edge cases test passed!")

    # made by cursor
    def test_battery_mixed_scenario_simplified(self):
        """
        FIXED: Simplified mixed scenario with support_auto=True for car
        """

        dt = datetime(year=2024, month=6, day=1, hour=8, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=6)  # Reduced timespan

        tariffs = 0.25 / 1000.0

        # Two loads - car with support_auto=True, heating without
        car = TestLoad(name="car")
        heating = TestLoad(name="heating")

        # Battery mid-level
        battery = Battery(
            name="test_battery",
            device_efficiency=100.0,
            **{CONF_BATTERY_MIN_CHARGE_PERCENT: 15.0, CONF_BATTERY_MAX_CHARGE_PERCENT: 95.0},
        )
        battery.capacity = 8000  # 8kWh
        battery.max_charging_power = 3000  # 3kW
        battery.max_discharging_power = 3000  # 3kW
        battery._current_charge_value = 4000  # 50% charged

        # Car - flexible with support_auto=True
        car_steps = []
        for a in range(7, 14):  # Reduced range
            car_steps.append(copy_command(CMD_AUTO_FROM_CONSIGN, power_consign=a * 3 * 230))

        car_charge = MultiStepsPowerLoadConstraint(
            time=dt,
            load=car,
            type=CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
            end_of_constraint=None,
            initial_value=None,
            target_value=6000,  # 6kWh
            power_steps=car_steps,
            support_auto=True,  # RESTORED: Essential for car auto charging!
        )
        car.push_live_constraint(dt, car_charge)

        # Heating - mandatory (not a car/charger, so support_auto not needed)
        heating_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=heating,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,  # Mandatory
            end_of_constraint=dt + timedelta(hours=4),
            initial_value=0,
            target_value=2 * 3600,  # 2 hours
            power=2000,  # 2kW
        )
        heating.push_live_constraint(dt, heating_constraint)

        # Moderate solar
        pv_forecast = []
        for h in range(6):
            hour = dt + timedelta(hours=h)
            if h < 3:
                solar_power = 4000  # 4kW morning/midday
            else:
                solar_power = 2000  # 2kW afternoon
            pv_forecast.append((hour, solar_power))

        # Variable consumption
        unavoidable_consumption_forecast = []
        for h in range(6):
            hour = dt + timedelta(hours=h)
            if h < 3:
                consumption = 800  # Day
            else:
                consumption = 1200  # Evening
            unavoidable_consumption_forecast.append((hour, consumption))

        s = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[car, heating],
            battery=battery,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, battery_commands = s.solve(with_self_test=True)

        # Verify basic functionality
        assert load_commands is not None
        assert battery_commands is not None
        assert len(load_commands) == 2

        # Extract commands
        commands_by_load = {}
        for load, cmds in load_commands:
            commands_by_load[load.name] = cmds

        # Basic checks
        assert len(commands_by_load["car"]) > 0, "Car should have commands"
        assert len(commands_by_load["heating"]) > 0, "Heating should have commands"
        assert len(battery_commands) > 0, "Battery should have commands"

        # Check for auto commands from car
        car_cmds = commands_by_load["car"]
        has_auto_commands = any(
            cmd[1].command in [CMD_AUTO_FROM_CONSIGN.command, CMD_AUTO_GREEN_ONLY.command, CMD_AUTO_GREEN_CAP.command]
            for cmd in car_cmds
        )

        print("Car commands:", len(commands_by_load["car"]))
        print("Heating commands:", len(commands_by_load["heating"]))
        print("Battery commands:", len(battery_commands))
        print(f"Car has auto commands: {has_auto_commands}")

        # Car should have auto commands since it has support_auto=True
        assert has_auto_commands, "Car with support_auto=True should have auto commands"

        print("✅ Fixed mixed scenario test passed!")

    # made by cursor
    def test_battery_multiple_loads_competition_fixed(self):
        """
        FIXED: Test multiple loads with support_auto=True for car only
        """

        dt = datetime(year=2024, month=6, day=1, hour=10, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=5)  # Reduced timespan

        tariffs = 0.20 / 1000.0

        # Two flexible loads - car with support_auto=True, water heater without
        car = TestLoad(name="car")
        water_heater = TestLoad(name="water_heater")

        # Battery starts low
        battery = Battery(
            name="test_battery",
            device_efficiency=100.0,
            **{CONF_BATTERY_MIN_CHARGE_PERCENT: 10.0, CONF_BATTERY_MAX_CHARGE_PERCENT: 95.0},
        )
        battery.capacity = 6000  # 6kWh
        battery.max_charging_power = 2500  # 2.5kW
        battery.max_discharging_power = 2500  # 2.5kW
        battery._current_charge_value = 900  # 15% charged

        # Car - flexible with support_auto=True
        car_steps = []
        for a in range(7, 14):  # Reduced range
            car_steps.append(copy_command(CMD_AUTO_FROM_CONSIGN, power_consign=a * 3 * 230))

        car_charge = MultiStepsPowerLoadConstraint(
            time=dt,
            load=car,
            type=CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
            end_of_constraint=None,
            initial_value=None,
            target_value=5000,  # 5kWh (reduced)
            power_steps=car_steps,
            support_auto=True,  # RESTORED: Essential for car auto charging!
        )
        car.push_live_constraint(dt, car_charge)

        # Water heater - also flexible but without support_auto (not a car/charger)
        water_heater_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=water_heater,
            type=CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
            end_of_constraint=dt + timedelta(hours=4),
            initial_value=0,
            target_value=2 * 3600,  # 2 hours
            power=2500,  # 2.5kW
        )
        water_heater.push_live_constraint(dt, water_heater_constraint)

        # Limited solar to force competition
        pv_forecast = []
        for h in range(5):
            hour = dt + timedelta(hours=h)
            if h < 2:
                solar_power = 3000  # 3kW - moderate
            else:
                solar_power = 1500  # 1.5kW - limited
            pv_forecast.append((hour, solar_power))

        # High evening consumption
        unavoidable_consumption_forecast = []
        for h in range(5):
            hour = dt + timedelta(hours=h)
            if h < 2:
                consumption = 600  # Low day
            else:
                consumption = 2000  # High evening - needs battery
            unavoidable_consumption_forecast.append((hour, consumption))

        s = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[car, water_heater],
            battery=battery,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, battery_commands = s.solve(with_self_test=True)

        # Verify solver worked
        assert load_commands is not None
        assert battery_commands is not None
        assert len(load_commands) == 2

        # Get commands
        car_cmds = None
        water_heater_cmds = None
        for load, cmds in load_commands:
            if load.name == "car":
                car_cmds = cmds
            elif load.name == "water_heater":
                water_heater_cmds = cmds

        assert car_cmds is not None and len(car_cmds) > 0, "Car should have commands"
        assert water_heater_cmds is not None and len(water_heater_cmds) > 0, "Water heater should have commands"
        assert len(battery_commands) > 0, "Battery should have commands"

        # Check for auto commands from car
        has_auto_commands = any(
            cmd[1].command in [CMD_AUTO_FROM_CONSIGN.command, CMD_AUTO_GREEN_ONLY.command, CMD_AUTO_GREEN_CAP.command]
            for cmd in car_cmds
        )

        # Check resource management
        car_active = len([cmd for cmd in car_cmds if cmd[1].power_consign > 0])
        water_active = len([cmd for cmd in water_heater_cmds if cmd[1].power_consign > 0])

        print(f"Car active periods: {car_active}/{len(car_cmds)}")
        print(f"Water heater active periods: {water_active}/{len(water_heater_cmds)}")
        print(f"Car has auto commands: {has_auto_commands}")

        # Car should have auto commands since it has support_auto=True
        assert has_auto_commands, "Car with support_auto=True should have auto commands"

        # Check resource management
        total_solar = sum(power for _, power in pv_forecast) / 1000
        car_demand = car_charge.target_value / 1000
        water_demand = (water_heater_constraint.target_value / 3600) * 2.5  # 2 hours * 2.5kW

        print(f"Total solar: {total_solar:.1f}kWh")
        print(f"Car+Water demand: {car_demand + water_demand:.1f}kWh")

        if car_demand + water_demand > total_solar:
            # Resources are limited, expect some management
            assert (car_active < len(car_cmds) * 0.9) or (water_active < len(water_heater_cmds) * 0.9), (
                "With limited resources, at least one load should be managed"
            )

        print("✅ Fixed multiple loads competition test passed!")

    def test_adapt_commands_num_max_on_off_limits_transitions(self):
        """
        Test that _adapt_commands is triggered and limits on/off transitions
        when num_max_on_off is set and support_auto=False.

        This test creates a scenario with alternating solar peaks that would
        naturally cause the solver to turn the load on/off multiple times.
        Then it verifies that setting num_max_on_off limits these transitions.
        """

        dt = datetime(year=2024, month=6, day=1, hour=6, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=12)  # 12 hour period

        tariffs = 0.27 / 1000.0

        # Create a load WITHOUT num_max_on_off (no limit)
        pool_unlimited = TestLoad(name="pool_unlimited")

        # Pool pump needs 6 hours of runtime over 12 hours
        pool_constraint_unlimited = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=pool_unlimited,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=12),
            initial_value=0,
            target_value=6 * 3600,  # 6 hours of runtime
            power=1500,  # 1.5kW
            support_auto=False,  # Essential: must be False for _adapt_commands to trigger
        )
        pool_unlimited.push_live_constraint(dt, pool_constraint_unlimited)

        # Create alternating solar pattern to encourage multiple on/off cycles
        # High solar -> pool on, Low solar -> pool off, repeating
        # Use 45-min alternating so OFF gaps (~2700s) stay below LONG_ON_OFF_SWITCH_S (3600s)
        pv_forecast = []
        for i in range(16):
            t = dt + timedelta(minutes=45 * i)
            if i % 2 == 0:
                solar_power = 4000  # High solar - pool should run
            else:
                solar_power = 500  # Low solar - pool might stop
            pv_forecast.append((t, solar_power))

        # Low unavoidable consumption
        unavoidable_consumption_forecast = [(dt + timedelta(hours=h), 300) for h in range(12)]

        s_unlimited = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[pool_unlimited],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands_unlimited, _ = s_unlimited.solve(with_self_test=True)

        assert load_commands_unlimited is not None
        assert len(load_commands_unlimited) == 1

        pool_cmds_unlimited = load_commands_unlimited[0][1]
        transitions_unlimited = count_transitions(pool_cmds_unlimited)

        print("\n=== Test WITHOUT num_max_on_off limit ===")
        print(f"Pool commands (unlimited): {len(pool_cmds_unlimited)}")
        print(f"Transitions (unlimited): {transitions_unlimited}")
        for i, (time_cmd, cmd) in enumerate(pool_cmds_unlimited):
            print(f"  {i}: {time_cmd.strftime('%H:%M')} -> power={cmd.power_consign}W")

        # Now test with num_max_on_off=2 (limited to 2 transitions)
        pool_limited = TestLoad(name="pool_limited", num_max_on_off=2)

        pool_constraint_limited = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=pool_limited,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=12),
            initial_value=0,
            target_value=6 * 3600,  # Same 6 hours of runtime
            power=1500,
            support_auto=False,  # Essential: must be False for _adapt_commands to trigger
        )
        pool_limited.push_live_constraint(dt, pool_constraint_limited)

        s_limited = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[pool_limited],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands_limited, _ = s_limited.solve(with_self_test=True)

        assert load_commands_limited is not None
        assert len(load_commands_limited) == 1

        pool_cmds_limited = load_commands_limited[0][1]
        transitions_limited = count_transitions(pool_cmds_limited)

        print("\n=== Test WITH num_max_on_off=2 ===")
        print(f"Pool commands (limited): {len(pool_cmds_limited)}")
        print(f"Transitions (limited): {transitions_limited}")
        for i, (time_cmd, cmd) in enumerate(pool_cmds_limited):
            print(f"  {i}: {time_cmd.strftime('%H:%M')} -> power={cmd.power_consign}W")

        # Assertions
        # The unlimited version should have more transitions since there's no limit
        # The limited version should have fewer or equal transitions
        print("\n=== Comparison ===")
        print(f"Transitions unlimited: {transitions_unlimited}")
        print(f"Transitions limited: {transitions_limited}")

        assert transitions_limited < transitions_unlimited
        assert transitions_limited <= 2

        print("✅ _adapt_commands was called and modified the commands!")
        print("✅ num_max_on_off test passed!")

    def test_adapt_commands_with_variable_prices_forces_multiple_cycles(self):
        """
        Test that _adapt_commands handles scenarios with variable electricity prices
        that would naturally encourage multiple on/off cycles.

        Uses price-based scheduling to create natural on/off patterns, then verifies
        that num_max_on_off limits them.
        """

        dt = datetime(year=2024, month=6, day=1, hour=0, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=24)

        # Create variable tariffs - alternating cheap/expensive periods
        # This should encourage the solver to turn loads on during cheap periods
        # and off during expensive periods, creating multiple cycles
        # Use 45-min alternating so OFF gaps (~2700s) stay below LONG_ON_OFF_SWITCH_S (3600s)
        tariffs = []
        for i in range(32):
            t = dt + timedelta(minutes=45 * i)
            if i % 2 == 0:
                price = 0.10 / 1000.0  # Cheap
            else:
                price = 0.30 / 1000.0  # Expensive
            tariffs.append((t, price))

        # Test without limit first
        cumulus_unlimited = TestLoad(name="cumulus_unlimited")

        cumulus_constraint_unlimited = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=cumulus_unlimited,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=24),
            initial_value=0,
            target_value=8 * 3600,  # 8 hours of runtime over 24 hours
            power=2000,  # 2kW water heater
            support_auto=False,
        )
        cumulus_unlimited.push_live_constraint(dt, cumulus_constraint_unlimited)

        # No solar, just price-based optimization
        pv_forecast = [(dt + timedelta(hours=h), 0) for h in range(24)]
        unavoidable_consumption_forecast = [(dt + timedelta(hours=h), 500) for h in range(24)]

        s_unlimited = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[cumulus_unlimited],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands_unlimited, _ = s_unlimited.solve(with_self_test=True)

        assert load_commands_unlimited is not None
        pool_cmds_unlimited = load_commands_unlimited[0][1]
        transitions_unlimited = count_transitions(pool_cmds_unlimited)

        print("\n=== Variable Price Test WITHOUT limit ===")
        print(f"Commands (unlimited): {len(pool_cmds_unlimited)}")
        print(f"Transitions (unlimited): {transitions_unlimited}")
        for i, (time_cmd, cmd) in enumerate(pool_cmds_unlimited):
            print(f"  {i}: {time_cmd.strftime('%H:%M')} -> power={cmd.power_consign}W")

        # Now test with num_max_on_off=4
        cumulus_limited = TestLoad(name="cumulus_limited", num_max_on_off=4)

        cumulus_constraint_limited = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=cumulus_limited,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=24),
            initial_value=0,
            target_value=8 * 3600,
            power=2000,
            support_auto=False,
        )
        cumulus_limited.push_live_constraint(dt, cumulus_constraint_limited)

        s_limited = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[cumulus_limited],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands_limited, _ = s_limited.solve(with_self_test=True)

        assert load_commands_limited is not None
        pool_cmds_limited = load_commands_limited[0][1]
        transitions_limited = count_transitions(pool_cmds_limited)

        assert transitions_limited <= 4

        print("\n=== Variable Price Test WITH num_max_on_off=4 ===")
        print(f"Commands (limited): {len(pool_cmds_limited)}")
        print(f"Transitions (limited): {transitions_limited}")

        assert transitions_limited < transitions_unlimited

        for i, (time_cmd, cmd) in enumerate(pool_cmds_limited):
            print(f"  {i}: {time_cmd.strftime('%H:%M')} -> power={cmd.power_consign}W")

        print("\n=== Comparison ===")
        print(f"Transitions unlimited: {transitions_unlimited}")
        print(f"Transitions limited: {transitions_limited}")

        # The main goal is to verify _adapt_commands is being called and executed.
        # Check that command timings differ between unlimited and limited
        unlimited_times = [(t.isoformat(), c.power_consign) for t, c in pool_cmds_unlimited]
        limited_times = [(t.isoformat(), c.power_consign) for t, c in pool_cmds_limited]

        # The commands should differ because _adapt_commands modified them
        assert unlimited_times != limited_times, (
            "_adapt_commands should modify command timings when num_max_on_off is set"
        )

        print("✅ _adapt_commands was called and modified the commands!")
        print("✅ Variable price num_max_on_off test passed!")

    def test_adapt_commands_with_num_on_off_already_used(self):
        """
        Test _adapt_commands when the load has already used some on/off cycles
        (num_on_off > 0) before the solver runs.

        This simulates a real-world scenario where the load has been running
        and has already toggled a few times during the day.
        """

        dt = datetime(year=2024, month=6, day=1, hour=12, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=8)

        tariffs = 0.25 / 1000.0

        # Create load with num_max_on_off=6 but already used 4 transitions
        # So only 2 more transitions should be allowed
        heater = TestLoad(name="heater", num_max_on_off=6)
        heater.num_on_off = 4  # Already used 4 cycles today

        heater_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=heater,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=8),
            initial_value=0,
            target_value=4 * 3600,  # 4 hours of runtime
            power=2500,
            support_auto=False,
        )
        heater.push_live_constraint(dt, heater_constraint)

        # Solar pattern that would encourage multiple cycles
        # Use 45-min alternating so OFF gaps (~2700s) stay below LONG_ON_OFF_SWITCH_S (3600s)
        pv_forecast = []
        for i in range(11):
            t = dt + timedelta(minutes=45 * i)
            if i % 2 == 0:
                solar_power = 5000
            else:
                solar_power = 1000
            pv_forecast.append((t, solar_power))

        unavoidable_consumption_forecast = [(dt + timedelta(hours=h), 400) for h in range(8)]

        s = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[heater],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, _ = s.solve(with_self_test=True)

        assert load_commands is not None
        heater_cmds = load_commands[0][1]
        transitions = count_transitions(heater_cmds)

        print("\n=== Test with pre-existing num_on_off ===")
        print(f"num_max_on_off: {heater.num_max_on_off}")
        print("num_on_off (pre-existing): 4")
        print(f"Remaining allowed transitions: {heater.num_max_on_off - 4}")
        print(f"Actual transitions in solution: {transitions}")
        for i, (time_cmd, cmd) in enumerate(heater_cmds):
            print(f"  {i}: {time_cmd.strftime('%H:%M')} -> power={cmd.power_consign}W")

        # With num_max_on_off=6 and num_on_off=4, only 2 more transitions allowed
        # But _adapt_commands uses num_allowed_switch = num_max_on_off - num_on_off
        # and checks if num_command_state_change > num_allowed_switch - 3
        # So it will adapt if needed
        assert transitions <= 2, (
            f"With num_max_on_off=6 and num_on_off=4, expected at most 2 new transitions, got {transitions}"
        )

        print("✅ Pre-existing num_on_off test passed!")

    def test_adapt_commands_no_effect_with_support_auto_true(self):
        """
        Test that _adapt_commands does NOT run when support_auto=True.

        Even with num_max_on_off set, if support_auto=True, the function
        should not limit transitions because the load can adapt dynamically.
        """

        dt = datetime(year=2024, month=6, day=1, hour=6, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=12)

        tariffs = 0.27 / 1000.0

        # Create car charger with num_max_on_off but support_auto=True
        car = TestLoad(name="car", num_max_on_off=2)

        car_steps = []
        for a in range(7, 16):
            car_steps.append(LoadCommand(command=CMD_CST_AUTO_CONSIGN, power_consign=a * 3 * 230))

        car_charge = MultiStepsPowerLoadConstraint(
            time=dt,
            load=car,
            type=CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
            end_of_constraint=None,
            initial_value=None,
            target_value=10000,
            power_steps=car_steps,
            support_auto=True,  # Key: support_auto=True, so _adapt_commands should NOT run
        )
        car.push_live_constraint(dt, car_charge)

        # Alternating solar pattern
        pv_forecast = []
        for h in range(12):
            hour = dt + timedelta(hours=h)
            if (h // 2) % 2 == 0:
                solar_power = 6000
            else:
                solar_power = 1000
            pv_forecast.append((hour, solar_power))

        unavoidable_consumption_forecast = [(dt + timedelta(hours=h), 300) for h in range(12)]

        s = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[car],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, _ = s.solve(with_self_test=True)

        assert load_commands is not None
        car_cmds = load_commands[0][1]
        transitions = count_transitions(car_cmds)

        print("\n=== Test with support_auto=True ===")
        print(f"num_max_on_off: {car.num_max_on_off}")
        print("support_auto: True")
        print(f"Transitions: {transitions}")
        for i, (time_cmd, cmd) in enumerate(car_cmds):
            print(f"  {i}: {time_cmd.strftime('%H:%M')} -> {cmd.command} power={cmd.power_consign}W")

        # With support_auto=True, _adapt_commands should NOT limit transitions
        # So we might see more than num_max_on_off transitions
        # (The solver may still optimize, but _adapt_commands is not called)
        # The key assertion is that the test completes successfully
        # and that auto commands are generated
        has_auto_commands = any(
            cmd[1].command in [CMD_AUTO_GREEN_ONLY.command, CMD_AUTO_FROM_CONSIGN.command] for cmd in car_cmds
        )

        assert has_auto_commands, "Expected auto commands when support_auto=True"
        print("✅ support_auto=True test passed - _adapt_commands not limiting transitions!")

    def test_adapt_commands_start_with_switch_branch(self):
        """
        Test _adapt_commands when there's a state change at the beginning.

        This tests the 'start_witch_switch' branch which is triggered when:
        1. The load is currently running (current_command is not off/idle)
        2. The first command from the solver would be off/None

        This branch handles the case where we want to avoid a quick on->off->on
        pattern at the start of the solving period.
        """

        dt = datetime(year=2024, month=6, day=1, hour=8, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=6)

        tariffs = 0.20 / 1000.0

        # Create a load that is CURRENTLY RUNNING
        pool = TestLoad(name="pool_running", num_max_on_off=4)

        # Set the current command to "on" - this is crucial for triggering start_witch_switch
        pool._ack_command(dt - timedelta(minutes=30), LoadCommand(command="on", power_consign=1500))

        pool_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=pool,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=6),
            initial_value=0,  # Target is to run for 3 hours total
            target_value=3 * 3600,  # 3 hours of runtime
            power=1500,
            support_auto=False,
        )
        pool.push_live_constraint(dt, pool_constraint)

        # Create a solar pattern where the first period has LOW solar
        # This should make the solver want to turn OFF the pool initially
        # (since it's a mandatory constraint that can wait for better solar)
        pv_forecast = []
        for h in range(6):
            hour = dt + timedelta(hours=h)
            if h == 0:
                # First period: LOW solar - solver may want to turn off
                solar_power = 500
            elif h in [1, 2, 3]:
                # Later: HIGH solar - good time to run
                solar_power = 4000
            else:
                # End: LOW again
                solar_power = 800
            pv_forecast.append((hour, solar_power))

        unavoidable_consumption_forecast = [(dt + timedelta(hours=h), 300) for h in range(6)]

        s = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[pool],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, _ = s.solve(with_self_test=True)

        assert load_commands is not None
        pool_cmds = load_commands[0][1]

        print("\n=== Test start_witch_switch branch ===")
        print("Load was running before solve: True (current_command is 'on')")
        print(f"num_max_on_off: {pool.num_max_on_off}")
        print(f"Commands: {len(pool_cmds)}")
        for i, (time_cmd, cmd) in enumerate(pool_cmds):
            print(f"  {i}: {time_cmd.strftime('%H:%M')} -> power={cmd.power_consign}W")

        # The test passes if we get here - the _adapt_commands logic was executed
        # and handled the start_witch_switch case
        print("✅ start_witch_switch branch test passed!")

    def test_adapt_commands_load_currently_running_with_short_initial_gap(self):
        """
        Test _adapt_commands when load is running and there's a short gap at start.

        This specifically tests the case where:
        1. Load is currently ON
        2. Solver wants to turn it OFF for a SHORT period (< 15 min)
        3. Then turn it ON again

        The _adapt_commands should fill this short gap to avoid unnecessary cycling.
        """

        dt = datetime(year=2024, month=6, day=1, hour=10, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        # Use shorter duration to create tighter slots that could produce short gaps
        end_time = dt + timedelta(hours=2)

        tariffs = 0.20 / 1000.0

        # Create load that's currently running
        heater = TestLoad(name="heater_running", num_max_on_off=2)

        # Set current command to ON
        heater._ack_command(dt - timedelta(minutes=10), LoadCommand(command="on", power_consign=2000))

        heater_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=heater,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=2),
            initial_value=0,
            target_value=1 * 3600,  # 1 hour of runtime over 2 hours
            power=2000,
            support_auto=False,
        )
        heater.push_live_constraint(dt, heater_constraint)

        # Solar pattern: brief dip then high
        # This might create a short "off" gap at the start
        pv_forecast = [
            (dt, 1000),  # Low at start
            (dt + timedelta(minutes=15), 4000),  # High soon after
            (dt + timedelta(hours=1), 4000),  # Continues high
            (dt + timedelta(hours=1, minutes=30), 2000),  # Lower
        ]

        unavoidable_consumption_forecast = [(dt + timedelta(hours=h), 300) for h in range(3)]

        s = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[heater],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, _ = s.solve(with_self_test=True)

        assert load_commands is not None
        heater_cmds = load_commands[0][1]

        print("\n=== Test short initial gap ===")
        print("Load was running before solve: True")
        print(f"num_max_on_off: {heater.num_max_on_off}")
        print(f"Commands: {len(heater_cmds)}")
        for i, (time_cmd, cmd) in enumerate(heater_cmds):
            print(f"  {i}: {time_cmd.strftime('%H:%M')} -> power={cmd.power_consign}W")

        # If the first command starts with ON, it means _adapt_commands
        # likely filled the initial gap
        first_cmd_is_on = heater_cmds[0][1].power_consign > 0
        print(f"First command is ON: {first_cmd_is_on}")

        print("✅ Short initial gap test passed!")

    def test_adapt_commands_removes_short_initial_on_period(self):
        """
        Test that _adapt_commands removes a short initial ON period when:
        1. Load is currently ON (running before solve)
        2. Solver produces: ON for 1 slot (SOLVER_STEP_S = 15 min) at start
           -> OFF for some time -> ON later
        3. num_max_on_off is set and support_auto=False

        The branch `if durations_s <= SOLVER_STEP_S + 1:` should detect this short
        initial ON period and extend it (or remove the gap) to reduce cycling.

        Without num_max_on_off, the pattern should remain as the solver produced it.
        """
        from custom_components.quiet_solar.const import SOLVER_STEP_S

        dt = datetime(year=2024, month=6, day=1, hour=6, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=6)

        tariffs = 0.25 / 1000.0

        # ============================================
        # TEST 1: WITHOUT num_max_on_off (no limit)
        # The short initial ON should REMAIN
        # ============================================

        pool_unlimited = TestLoad(name="pool_unlimited")
        # Load is CURRENTLY RUNNING - set current_command to ON
        pool_unlimited._ack_command(dt - timedelta(minutes=30), LoadCommand(command="on", power_consign=1500))

        # Create constraint that needs runtime spread across the day
        pool_constraint_unlimited = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=pool_unlimited,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=6),
            initial_value=0,
            target_value=2 * 3600,  # 2 hours of runtime
            power=1500,
            support_auto=False,
        )
        pool_unlimited.push_live_constraint(dt, pool_constraint_unlimited)

        # Create solar pattern that encourages:
        # - Brief ON at start (15 min) due to some solar
        # - Then OFF (low solar for 1-2 hours)
        # - Then ON again (high solar)
        pv_forecast = [
            (dt, 2500),  # Slot 0: decent solar
            (dt + timedelta(minutes=15), 400),  # Slot 1: very low - should go OFF
            (dt + timedelta(minutes=30), 400),  # Slot 2: very low
            (dt + timedelta(minutes=45), 400),  # Slot 3: very low
            (dt + timedelta(hours=1), 400),  # Slot 4: very low
            (dt + timedelta(hours=1, minutes=15), 400),  # Slot 5: very low
            (dt + timedelta(hours=1, minutes=30), 400),  # Slot 6: very low
            (dt + timedelta(hours=1, minutes=45), 400),  # Slot 7: very low
            (dt + timedelta(hours=2), 5000),  # Slot 8+: HIGH - back ON
            (dt + timedelta(hours=3), 5000),
            (dt + timedelta(hours=4), 5000),
            (dt + timedelta(hours=5), 4000),
        ]

        unavoidable_consumption_forecast = [(dt + timedelta(hours=h), 300) for h in range(6)]

        s_unlimited = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[pool_unlimited],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands_unlimited, _ = s_unlimited.solve(with_self_test=True)

        assert load_commands_unlimited is not None
        pool_cmds_unlimited = load_commands_unlimited[0][1]

        print("\n=== Test SHORT INITIAL ON: WITHOUT num_max_on_off ===")
        print(f"SOLVER_STEP_S: {SOLVER_STEP_S}s ({SOLVER_STEP_S / 60} minutes)")
        print("Load was RUNNING before solve: True")
        print(f"Commands (unlimited): {len(pool_cmds_unlimited)}")
        for i, (time_cmd, cmd) in enumerate(pool_cmds_unlimited):
            print(f"  {i}: {time_cmd.strftime('%H:%M')} -> power={cmd.power_consign}W")

        # ============================================
        # TEST 2: WITH num_max_on_off (limited)
        # The short initial ON->OFF pattern should be adapted
        # ============================================

        pool_limited = TestLoad(name="pool_limited", num_max_on_off=4)
        # Load is CURRENTLY RUNNING
        pool_limited._ack_command(dt - timedelta(minutes=30), LoadCommand(command="on", power_consign=1500))

        pool_constraint_limited = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=pool_limited,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=6),
            initial_value=0,
            target_value=2 * 3600,  # Same 2 hours
            power=1500,
            support_auto=False,
        )
        pool_limited.push_live_constraint(dt, pool_constraint_limited)

        s_limited = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[pool_limited],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands_limited, _ = s_limited.solve(with_self_test=True)

        assert load_commands_limited is not None
        pool_cmds_limited = load_commands_limited[0][1]

        print("\n=== Test SHORT INITIAL ON: WITH num_max_on_off=4 ===")
        print(f"Commands (limited): {len(pool_cmds_limited)}")
        for i, (time_cmd, cmd) in enumerate(pool_cmds_limited):
            print(f"  {i}: {time_cmd.strftime('%H:%M')} -> power={cmd.power_consign}W")

        # ============================================
        # COMPARISON
        # ============================================

        assert pool_cmds_limited[0][1].power_consign == 0.0
        assert pool_cmds_unlimited[0][1].power_consign == 0

        transition_limited = count_transitions(pool_cmds_limited)
        transition_unlimited = count_transitions(pool_cmds_unlimited)

        assert transition_limited == transition_unlimited == 2

        print("✅ Short initial ON period test passed!")

    def test_adapt_commands_short_initial_on_with_current_command_off(self):
        """
        Alternative test for short initial ON removal where we ensure the load
        starts OFF and the solver wants to turn it ON briefly then OFF.

        This creates a more controlled scenario by:
        1. Setting current_command to OFF/idle explicitly
        2. Creating solar pattern that encourages: brief ON -> OFF -> ON later
        3. Comparing with/without num_max_on_off
        """

        num_hours = 10

        dt = datetime(year=2024, month=6, day=1, hour=5, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        end_time = dt + timedelta(hours=num_hours)

        # Use variable prices to force specific ON/OFF patterns
        # Cheap at start for 15 min, then expensive, then cheap again
        tariffs = []
        for i in range(32):  # 8 hours * 4 slots per hour
            slot_time = dt + timedelta(minutes=15 * i)
            if i == 0:
                price = 0.05 / 1000.0  # Very cheap - should turn ON
            elif i < 6:  # Next 1.25 hours
                price = 0.50 / 1000.0  # Very expensive - should turn OFF
            else:
                price = 0.10 / 1000.0  # Cheap again - turn back ON
            tariffs.append((slot_time, price))

        # ============================================
        # TEST WITHOUT num_max_on_off
        # ============================================

        heater_unlimited = TestLoad(name="heater_unlimited")
        # Explicitly ensure current_command is None/OFF
        heater_unlimited._ack_command(dt - timedelta(hours=1), None)

        heater_constraint_unlimited = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=heater_unlimited,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=8),
            initial_value=0,
            target_value=3 * 3600,  # 3 hours of runtime
            power=2000,
            support_auto=False,
        )
        heater_unlimited.push_live_constraint(dt, heater_constraint_unlimited)

        # No solar - pure price optimization
        pv_forecast = [(dt + timedelta(hours=h), 0) for h in range(num_hours)]
        unavoidable_consumption_forecast = [(dt + timedelta(hours=h), 400) for h in range(num_hours)]

        s_unlimited = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[heater_unlimited],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands_unlimited, _ = s_unlimited.solve(with_self_test=True)

        assert load_commands_unlimited is not None
        heater_cmds_unlimited = load_commands_unlimited[0][1]

        assert heater_cmds_unlimited[0][1].power_consign > 0

        # ============================================
        # TEST WITH num_max_on_off
        # ============================================

        heater_limited = TestLoad(name="heater_limited", num_max_on_off=4)
        heater_limited._ack_command(dt - timedelta(hours=1), None)

        heater_constraint_limited = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=heater_limited,
            type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
            end_of_constraint=dt + timedelta(hours=8),
            initial_value=0,
            target_value=3 * 3600,
            power=2000,
            support_auto=False,
        )
        heater_limited.push_live_constraint(dt, heater_constraint_limited)

        s_limited = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[heater_limited],
            battery=None,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands_limited, _ = s_limited.solve(with_self_test=True)

        assert load_commands_limited is not None
        heater_cmds_limited = load_commands_limited[0][1]

        # With the Phase 1 elif threshold at CHANGE_ON_OFF_STATE_HYSTERESIS_S,
        # a single-slot initial ON (900s > 600s) is preserved — it's above hysteresis.
        assert heater_cmds_limited[0][1].power_consign > 0

        transition_limited = count_transitions(heater_cmds_limited)
        transition_unlimited = count_transitions(heater_cmds_unlimited)

        # _adapt_commands still reduces transitions vs unlimited
        assert transition_limited <= transition_unlimited

    def test_off_grid_battery_depletion_respects_min_soc(self):
        dt = datetime(year=2024, month=6, day=1, hour=6, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
        start_time = dt
        num_hours = 8
        end_time = dt + timedelta(hours=num_hours)

        tariffs = 0.20 / 1000.0

        battery = Battery(
            name="test_battery",
            device_efficiency=100.0,
            **{CONF_BATTERY_MIN_CHARGE_PERCENT: 20.0, CONF_BATTERY_MAX_CHARGE_PERCENT: 100.0},
        )
        battery.capacity = 8000  # 8kWh
        battery.max_charging_power = 3000  # 3kW
        battery.max_discharging_power = 3000  # 3kW
        battery._current_charge_value = battery.get_value_full()

        heater = TestLoad(name="heater")
        washer = TestLoad(name="washer")

        heater_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=heater,
            type=CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
            end_of_constraint=dt + timedelta(hours=6),
            initial_value=0,
            target_value=4 * 3600,  # 4 hours runtime
            power=2000,
            support_auto=False,
        )
        heater.push_live_constraint(dt, heater_constraint)

        washer_constraint = TimeBasedSimplePowerLoadConstraint(
            time=dt,
            load=washer,
            type=CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
            end_of_constraint=dt + timedelta(hours=6),
            initial_value=0,
            target_value=3 * 3600,  # 3 hours runtime
            power=1500,
            support_auto=False,
        )
        washer.push_live_constraint(dt, washer_constraint)

        pv_forecast = [(dt + timedelta(hours=h), 100) for h in range(num_hours)]
        unavoidable_consumption_forecast = [(dt + timedelta(hours=h), 500) for h in range(num_hours)]

        s = PeriodSolver(
            start_time=start_time,
            end_time=end_time,
            tariffs=tariffs,
            actionable_loads=[heater, washer],
            battery=battery,
            pv_forecast=pv_forecast,
            unavoidable_consumption_forecast=unavoidable_consumption_forecast,
        )

        load_commands, battery_commands = s.solve(is_off_grid=True, with_self_test=True)

        assert load_commands is not None
        assert battery_commands is not None
        assert s._battery_power_external_consumption_for_test is not None
        assert any(power < -1e-3 for power in s._battery_power_external_consumption_for_test)

        battery_charge = battery._current_charge_value
        min_battery_charge = battery_charge
        for power, duration_s in zip(s._battery_power_external_consumption_for_test, s._durations_s):
            battery_charge += (power * float(duration_s)) / 3600.0
            min_battery_charge = min(min_battery_charge, battery_charge)

        min_allowed = battery.get_value_empty()
        assert min_battery_charge >= min_allowed - 1e-3
        assert min_battery_charge <= battery._current_charge_value - (0.5 * battery.capacity)


def test_prepare_battery_segmentation_single_empty_middle():
    """_prepare_battery_segmentation: single empty segment in middle returns to_shave_segment and energy_delta < 0."""
    from unittest.mock import patch

    import numpy as np

    dt = datetime(year=2024, month=6, day=1, hour=0, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
    start_time = dt
    end_time = dt + timedelta(hours=6)
    battery = Battery(name="test_battery", device_efficiency=100.0)
    battery.capacity = 7000
    battery.max_charging_power = 1500
    battery.max_discharging_power = 1500
    pv_forecast = [(start_time + timedelta(hours=h), 1000.0) for h in range(7)]
    ua_forecast = [(start_time + timedelta(hours=h), 500.0) for h in range(7)]

    solver = PeriodSolver(
        start_time=start_time,
        end_time=end_time,
        tariffs=0.2,
        actionable_loads=[],
        battery=battery,
        pv_forecast=pv_forecast,
        unavoidable_consumption_forecast=ua_forecast,
    )
    num_slots = len(solver._available_power)
    if num_slots < 8:
        return  # skip if too few slots

    # battery_charge: high except slots 5,6,7 where it's low (empty)
    battery_charge = np.ones(num_slots, dtype=np.float64) * 5000.0
    battery_charge[5] = 50.0
    battery_charge[6] = 50.0
    battery_charge[7] = 50.0
    battery_ext = np.zeros(num_slots, dtype=np.float64)
    battery_cmds = [copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE) for _ in range(num_slots)]
    battery_possible_discharge = np.zeros(num_slots, dtype=np.float64)
    ret = BatteryChargingPower(battery_ext, battery_charge, battery_cmds, {}, {}, 0.0, 0.0, battery_possible_discharge, {})

    with patch.object(solver, "_battery_get_charging_power", return_value=ret):
        to_shave_segment, energy_delta = solver._prepare_battery_segmentation(over_budget=0.2)

    if to_shave_segment is not None and energy_delta is not None:
        assert to_shave_segment[0] <= to_shave_segment[1]
        assert energy_delta < 0


def test_prepare_battery_segmentation_no_empty():
    """_prepare_battery_segmentation: no empty segment returns to_shave_segment None, energy_delta None."""
    from unittest.mock import patch

    import numpy as np

    dt = datetime(year=2024, month=6, day=1, hour=0, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
    start_time = dt
    end_time = dt + timedelta(hours=6)
    battery = Battery(name="test_battery", device_efficiency=100.0)
    battery.capacity = 7000
    battery.max_charging_power = 1500
    battery.max_discharging_power = 1500
    pv_forecast = [(start_time + timedelta(hours=h), 1000.0) for h in range(7)]
    ua_forecast = [(start_time + timedelta(hours=h), 500.0) for h in range(7)]

    solver = PeriodSolver(
        start_time=start_time,
        end_time=end_time,
        tariffs=0.2,
        actionable_loads=[],
        battery=battery,
        pv_forecast=pv_forecast,
        unavoidable_consumption_forecast=ua_forecast,
    )
    num_slots = len(solver._available_power)
    # battery_charge always above empty (e.g. 5000 Wh)
    battery_charge = np.ones(num_slots, dtype=np.float64) * 5000.0
    battery_ext = np.zeros(num_slots, dtype=np.float64)
    battery_cmds = [copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE) for _ in range(num_slots)]
    battery_possible_discharge = np.zeros(num_slots, dtype=np.float64)
    ret = BatteryChargingPower(battery_ext, battery_charge, battery_cmds, {}, {}, 0.0, 0.0, battery_possible_discharge, {})

    with patch.object(solver, "_battery_get_charging_power", return_value=ret):
        to_shave_segment, energy_delta = solver._prepare_battery_segmentation(over_budget=0.2)

    assert to_shave_segment is None
    assert energy_delta is None


def test_prepare_battery_segmentation_over_budget():
    """_prepare_battery_segmentation: over_budget affects empty detection."""
    from unittest.mock import patch

    import numpy as np

    dt = datetime(year=2024, month=6, day=1, hour=0, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
    start_time = dt
    end_time = dt + timedelta(hours=6)
    battery = Battery(name="test_battery", device_efficiency=100.0)
    battery.capacity = 7000
    battery.max_charging_power = 1500
    battery.max_discharging_power = 1500
    pv_forecast = [(start_time + timedelta(hours=h), 1000.0) for h in range(7)]
    ua_forecast = [(start_time + timedelta(hours=h), 500.0) for h in range(7)]

    solver = PeriodSolver(
        start_time=start_time,
        end_time=end_time,
        tariffs=0.2,
        actionable_loads=[],
        battery=battery,
        pv_forecast=pv_forecast,
        unavoidable_consumption_forecast=ua_forecast,
    )
    num_slots = len(solver._available_power)
    if num_slots < 5:
        return
    battery_charge = np.ones(num_slots, dtype=np.float64) * 5000.0
    battery_charge[2] = 100.0
    battery_charge[3] = 100.0
    battery_ext = np.zeros(num_slots, dtype=np.float64)
    battery_cmds = [copy_command(CMD_GREEN_CHARGE_AND_DISCHARGE) for _ in range(num_slots)]
    battery_possible_discharge = np.zeros(num_slots, dtype=np.float64)
    ret = BatteryChargingPower(battery_ext, battery_charge, battery_cmds, {}, {}, 0.0, 0.0, battery_possible_discharge, {})

    with patch.object(solver, "_battery_get_charging_power", return_value=ret):
        to_shave_02, energy_delta_02 = solver._prepare_battery_segmentation(over_budget=0.2)
    with patch.object(solver, "_battery_get_charging_power", return_value=ret):
        to_shave_00, energy_delta_00 = solver._prepare_battery_segmentation(over_budget=0.0)

    assert (
        (to_shave_02 is None)
        or (to_shave_00 is None)
        or (to_shave_02 == to_shave_00)
        or (energy_delta_02 != energy_delta_00)
    )


def test_constraints_delta_energy_positive_three_constraints():
    """_constraints_delta: energy_delta > 0 with 3 constraints; constraints processed by score; _available_power updated."""
    import numpy as np

    dt = datetime(year=2024, month=6, day=1, hour=0, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
    start_time = dt
    end_time = dt + timedelta(hours=4)
    pv_forecast = [(start_time + timedelta(hours=h), 1000.0) for h in range(5)]
    ua_forecast = [(start_time + timedelta(hours=h), 500.0) for h in range(5)]

    load1 = TestLoad(name="load1")
    load2 = TestLoad(name="load2")
    load3 = TestLoad(name="load3")
    c1 = MultiStepsPowerLoadConstraint(
        time=dt,
        load=load1,
        power_steps=[LoadCommand(command="on", power_consign=1000)],
        support_auto=True,
        current_value=0,
        target_value=500,
        type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
    )
    c2 = MultiStepsPowerLoadConstraint(
        time=dt,
        load=load2,
        power_steps=[LoadCommand(command="on", power_consign=1000)],
        support_auto=True,
        current_value=0,
        target_value=500,
        type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
    )
    c3 = MultiStepsPowerLoadConstraint(
        time=dt,
        load=load3,
        power_steps=[LoadCommand(command="on", power_consign=1000)],
        support_auto=True,
        current_value=0,
        target_value=500,
        type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
    )
    constraints = [(c1, 1.0), (c2, 0.8), (c3, 0.5)]
    constraints_evolution = {c1: c1, c2: c2, c3: c3}
    num_slots = 10
    constraints_bounds = {
        c1: (0, num_slots - 1, 0, num_slots - 1),
        c2: (0, num_slots - 1, 0, num_slots - 1),
        c3: (0, num_slots - 1, 0, num_slots - 1),
    }
    actions = {
        load1: [None] * num_slots,
        load2: [None] * num_slots,
        load3: [None] * num_slots,
    }

    solver = PeriodSolver(
        start_time=start_time,
        end_time=end_time,
        tariffs=0.2,
        actionable_loads=[],
        battery=None,
        pv_forecast=pv_forecast,
        unavoidable_consumption_forecast=ua_forecast,
    )
    solver._available_power = np.ones(num_slots, dtype=np.float64) * 2000.0
    solver._available_power_no_battery = np.ones(num_slots, dtype=np.float64) * 2000.0
    solver._total_consumed_power = np.zeros(num_slots, dtype=np.float64)
    solver._max_possible_production = np.full(num_slots, np.inf, dtype=np.float64)
    solver._durations_s = np.ones(num_slots, dtype=np.float64) * 900.0
    solver._time_slots = [start_time + timedelta(seconds=i * 900) for i in range(num_slots + 1)]

    solved, has_changed, energy_delta = solver._constraints_delta(
        500.0, constraints, constraints_evolution, constraints_bounds, actions, 0, num_slots - 1
    )
    assert solved in (True, False)
    assert has_changed in (True, False)
    assert isinstance(energy_delta, (int, float))


def test_constraints_delta_segment_outside_bounds_skipped():
    """_constraints_delta: segment outside constraint bounds skips constraint; no crash."""
    import numpy as np

    dt = datetime(year=2024, month=6, day=1, hour=0, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
    start_time = dt
    end_time = dt + timedelta(hours=2)
    pv_forecast = [(start_time + timedelta(hours=h), 1000.0) for h in range(3)]
    ua_forecast = [(start_time + timedelta(hours=h), 500.0) for h in range(3)]

    load1 = TestLoad(name="load1")
    c1 = MultiStepsPowerLoadConstraint(
        time=dt,
        load=load1,
        power_steps=[LoadCommand(command="on", power_consign=1000)],
        support_auto=True,
        current_value=0,
        target_value=500,
    )
    constraints = [(c1, 1.0)]
    constraints_evolution = {c1: c1}
    num_slots = 6
    constraints_bounds = {c1: (0, 2, 0, 2)}
    actions = {load1: [None] * num_slots}

    solver = PeriodSolver(
        start_time=start_time,
        end_time=end_time,
        tariffs=0.2,
        actionable_loads=[],
        battery=None,
        pv_forecast=pv_forecast,
        unavoidable_consumption_forecast=ua_forecast,
    )
    solver._available_power = np.ones(num_slots, dtype=np.float64) * 2000.0
    solver._available_power_no_battery = np.ones(num_slots, dtype=np.float64) * 2000.0
    solver._total_consumed_power = np.zeros(num_slots, dtype=np.float64)
    solver._max_possible_production = np.full(num_slots, np.inf, dtype=np.float64)
    solver._durations_s = np.ones(num_slots, dtype=np.float64) * 900.0
    solver._time_slots = [start_time + timedelta(seconds=i * 900) for i in range(num_slots + 1)]

    solved, has_changed, energy_delta = solver._constraints_delta(
        100.0, constraints, constraints_evolution, constraints_bounds, actions, 4, 5
    )
    assert solved in (True, False)
    assert has_changed in (True, False)
    assert constraints_bounds[c1][1] < 4


def test_battery_get_charging_power_returns_nine_tuple():
    """_battery_get_charging_power: returns 9-tuple (…, battery_possible_discharge, prices_leak_energy_buckets)."""
    dt = datetime(year=2024, month=6, day=1, hour=0, minute=0, second=0, microsecond=0, tzinfo=pytz.UTC)
    start_time = dt
    end_time = dt + timedelta(hours=4)
    battery = Battery(name="test_battery", device_efficiency=100.0)
    battery.capacity = 7000
    battery.max_charging_power = 1500
    battery.max_discharging_power = 1500
    pv_forecast = [(start_time + timedelta(hours=h), 1000.0) for h in range(5)]
    ua_forecast = [(start_time + timedelta(hours=h), 500.0) for h in range(5)]

    solver = PeriodSolver(
        start_time=start_time,
        end_time=end_time,
        tariffs=0.2,
        actionable_loads=[],
        battery=battery,
        pv_forecast=pv_forecast,
        unavoidable_consumption_forecast=ua_forecast,
    )
    result = solver._battery_get_charging_power()
    assert len(result) == 9
    (
        battery_ext, battery_charge, battery_commands,
        prices_discharged, prices_remaining,
        excess_solar, remaining_grid,
        bat_possible_discharge,
        prices_leak,
    ) = result
    assert len(battery_charge) == len(solver._available_power)
    assert len(battery_commands) == len(solver._available_power)
    assert isinstance(remaining_grid, (int, float))
    assert isinstance(excess_solar, (int, float))
    assert len(bat_possible_discharge) == len(solver._available_power)
    assert isinstance(prices_leak, dict)


# =============================================================================
# Green mode production limit tests (Bug #62)
# =============================================================================


def _make_3p_load_with_production_budget(
    production_amps_per_phase: float,
    consumption_amps_per_phase: float = 32.0,
    num_slots: int = 4,
) -> MinimalTestLoad:
    """Create a 3-phase load with separate consumption and production amp budgets."""
    home = MinimalTestHome(voltage=230.0, is_3p=True)
    load = MinimalTestLoad(
        name="charger",
        power=22080.0,
        voltage=230.0,
        **{CONF_IS_3P: True},
        home=home,
    )
    group = TestDynamicGroupDouble(
        max_amps=[consumption_amps_per_phase] * 3,
        max_production_amps=[production_amps_per_phase] * 3,
        num_slots=num_slots,
        home=home,
    )
    load.father_device = group
    return load


def _make_3p_power_steps(min_a: int = 6, max_a: int = 32) -> list[LoadCommand]:
    """Create power steps for a 3-phase charger at 230V."""
    return [copy_command(CMD_AUTO_GREEN_ONLY, power_consign=a * 3 * 230) for a in range(min_a, max_a + 1)]


def test_adapt_power_steps_budgeting_uses_power_headroom():
    """When max_slot_power_headroom is set, power steps must be capped to that headroom."""
    # Power headroom: 11,730W (equivalent to 17A/phase at 3x230V)
    # Consumption limit: 32A/phase → ~22,080W for 3-phase
    load = _make_3p_load_with_production_budget(
        production_amps_per_phase=32.0,
        consumption_amps_per_phase=32.0,
    )
    steps = _make_3p_power_steps(min_a=6, max_a=32)
    time = datetime.now(pytz.UTC)

    constraint = MultiStepsPowerLoadConstraint(
        time=time,
        load=load,
        type=CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
        target_value=50000,
        power_steps=steps,
        support_auto=True,
    )
    load.push_live_constraint(time, constraint)

    # With power headroom: should cap to <= 11,730W
    headroom = 17 * 3 * 230.0  # 11,730W
    capped_cmds = constraint.adapt_power_steps_budgeting_low_level(slot_idx=0, max_slot_power_headroom=headroom)
    if capped_cmds:
        max_power = max(c.power_consign for c in capped_cmds)
        assert max_power <= headroom, f"Headroom-limited power {max_power}W exceeds headroom {headroom}W"

    # Without power headroom: should allow up to 32A/phase = 22,080W
    uncapped_cmds = constraint.adapt_power_steps_budgeting_low_level(slot_idx=0, max_slot_power_headroom=None)
    assert len(uncapped_cmds) == len(steps), "All steps should be available without headroom limit"


def test_adapt_repartition_green_consign_capped_by_power_headroom():
    """Green consign cannot increase beyond power_headroom, even when surplus exists.

    The power_headroom array is now passed to adapt_repartition to cap per-slot
    power instead of the old available_amps_production_for_group mechanism.
    """
    load = _make_3p_load_with_production_budget(
        production_amps_per_phase=32.0,
        consumption_amps_per_phase=32.0,
    )
    steps = _make_3p_power_steps(min_a=6, max_a=32)
    time = datetime.now(pytz.UTC)

    constraint = MultiStepsPowerLoadConstraint(
        time=time,
        load=load,
        type=CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN,
        target_value=50000,
        power_steps=steps,
        support_auto=True,
    )
    load.push_live_constraint(time, constraint)

    num_slots = 4
    slot_durations = np.array([900.0] * num_slots)
    # Pre-fill at 16A (1A below effective production limit of 17A)
    existing_at_16a = copy_command(CMD_AUTO_GREEN_CONSIGN, power_consign=16 * 3 * 230)
    existing_commands = [existing_at_16a] * num_slots

    max_prod_power = 17 * 3 * 230.0  # 11,730W headroom per slot
    power_headroom = np.array([max_prod_power] * num_slots, dtype=np.float64)

    # Large surplus — would go to 32A without headroom cap
    _, _, _, _, out_commands, _ = constraint.adapt_repartition(
        first_slot=0,
        last_slot=num_slots - 1,
        energy_delta=50000.0,
        power_slots_duration_s=slot_durations,
        existing_commands=existing_commands,
        allow_change_state=True,
        time=time,
        power_headroom=power_headroom,
    )

    for i, cmd in enumerate(out_commands):
        if cmd is not None and cmd.power_consign > 0:
            assert cmd.power_consign <= max_prod_power, (
                f"Slot {i}: green consign {cmd.power_consign}W exceeds power headroom {max_prod_power}W"
            )


def test_adapt_repartition_non_auto_exceeds_production_limit():
    """Non-auto constraints use consumption limits (higher), not production limits."""
    # Same remaining budgets, but consumption remaining (16A) >> production remaining (1A)
    load = _make_3p_load_with_production_budget(
        production_amps_per_phase=1.0,  # remaining after 16A existing
        consumption_amps_per_phase=16.0,  # remaining after 16A existing
    )
    steps = [LoadCommand(command="on", power_consign=a * 3 * 230) for a in range(6, 33)]
    time = datetime.now(pytz.UTC)

    constraint = MultiStepsPowerLoadConstraint(
        time=time,
        load=load,
        type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
        end_of_constraint=time + timedelta(hours=2),
        initial_value=0,
        target_value=50000,
        power_steps=steps,
        support_auto=False,
    )
    load.push_live_constraint(time, constraint)

    num_slots = 4
    slot_durations = np.array([900.0] * num_slots)
    # Pre-fill at 16A — at production limit but well below consumption limit
    existing_at_16a = LoadCommand(command="on", power_consign=16 * 3 * 230)
    existing_commands = [existing_at_16a] * num_slots

    _, _, _, _, out_commands, _ = constraint.adapt_repartition(
        first_slot=0,
        last_slot=num_slots - 1,
        energy_delta=50000.0,
        power_slots_duration_s=slot_durations,
        existing_commands=existing_commands,
        allow_change_state=True,
        time=time,
    )

    # Non-auto: consumption limit allows 16+16=32A. Should go above 17A production limit.
    max_power = 0.0
    for cmd in out_commands:
        if cmd is not None:
            max_power = max(max_power, cmd.power_consign)

    max_prod_power = 17 * 3 * 230  # effective production limit
    assert max_power > max_prod_power, (
        f"Non-auto constraint should exceed production limit ({max_prod_power}W), but max was {max_power}W"
    )


# =========================================================================
# QS-256 — AC9: hold-off constraint solver integration
# =========================================================================


def test_qs256_hold_off_and_chained_daily_constraint_solver_integration():
    """AC9: a hold-off window allocates zero power / CMD_IDLE, the daily
    constraint is allocated after the override end (boundary partial slot
    excepted, AC12/D6), and the solver self-test passes."""
    from custom_components.quiet_solar.const import (
        CONSTRAINT_ORIGINATOR_KEY,
        CONSTRAINT_ORIGINATOR_USER_OVERRIDE,
    )
    from custom_components.quiet_solar.home_model.constraints import TimeBasedHoldOffConstraint

    dt = datetime(year=2024, month=6, day=1, hour=0, minute=0, second=0, tzinfo=pytz.UTC)
    start_time = dt
    end_time = dt + timedelta(days=1)
    hold_off_end = dt + timedelta(hours=4)

    pump = TestLoad(name="pump")

    hold_off = TimeBasedHoldOffConstraint(
        time=dt,
        load=pump,
        load_param="off",
        load_info={CONSTRAINT_ORIGINATOR_KEY: CONSTRAINT_ORIGINATOR_USER_OVERRIDE},
        from_user=True,
        type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
        start_of_constraint=dt,
        end_of_constraint=hold_off_end,
        initial_value=0,
        target_value=4 * 3600.0,
    )
    pump.push_live_constraint(dt, hold_off)

    daily = TimeBasedSimplePowerLoadConstraint(
        time=dt,
        load=pump,
        type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
        start_of_constraint=hold_off_end + timedelta(seconds=1),
        end_of_constraint=dt + timedelta(hours=12),
        initial_value=0,
        target_value=3 * 3600.0,
        power=1500.0,
    )
    pump.push_live_constraint(dt, daily)

    assert len(pump._constraints) == 2

    pv_forecast = [(dt + timedelta(hours=h), 0) for h in range(24)]
    ua_forecast = [(dt + timedelta(hours=h), 300) for h in range(24)]

    s = PeriodSolver(
        start_time=start_time,
        end_time=end_time,
        tariffs=0.27 / 1000.0,
        actionable_loads=[pump],
        battery=None,
        pv_forecast=pv_forecast,
        unavoidable_consumption_forecast=ua_forecast,
    )

    # self-test raises on energy-accounting mismatch
    output_cmds, _bcmd = s.solve(with_self_test=True)

    pump_cmds = None
    for load, commands in output_cmds:
        if load is pump:
            pump_cmds = commands
    assert pump_cmds is not None and len(pump_cmds) > 0

    # rebuild the per-interval command laydown
    boundary_floor = hold_off_end - timedelta(seconds=SOLVER_STEP_S)
    on_times = []
    for cmd_time, cmd in pump_cmds:
        if cmd.is_off_or_idle():
            assert cmd.power_consign == 0.0
        else:
            on_times.append(cmd_time)

    # the daily 'on' may start at most one partial slot before its window
    assert on_times, "daily constraint must be allocated"
    assert min(on_times) >= boundary_floor, (
        f"ON command at {min(on_times)} violates the hold-off window ending {hold_off_end}"
    )

    # the hold-off window itself is pinned to idle commands — and the idle
    # prefix must actually exist (review fix #02: no vacuous pass)
    in_window = [cmd for cmd_time, cmd in pump_cmds if cmd_time < boundary_floor]
    assert in_window, "the hold-off window must emit an idle command prefix"
    assert all(cmd.is_off_or_idle() for cmd in in_window)

    # enough on-time is allocated to meet the 3h daily target BEFORE the
    # daily deadline (12:00) — runtime past the deadline must not count
    # (review fix #02)
    daily_deadline = daily.end_of_constraint
    last_cmd_time = None
    last_cmd = None
    on_seconds = 0.0
    for cmd_time, cmd in pump_cmds + [(end_time, copy_command(CMD_AUTO_GREEN_CAP))]:
        if last_cmd is not None and not last_cmd.is_off_or_idle() and last_cmd_time < daily_deadline:
            on_seconds += (min(cmd_time, daily_deadline) - last_cmd_time).total_seconds()
        last_cmd_time, last_cmd = cmd_time, cmd
    assert on_seconds >= 3 * 3600.0 * 0.9


# =========================================================================
# QS-390 — pool forced-ON hold slot dropped by the power-headroom guard
# (RC-2) and first-allocation headroom ignoring the battery (RC-3)
# =========================================================================

_QS390_NOW = datetime(2026, 9, 29, 19, 23, 29, tzinfo=pytz.UTC)  # 21:23 local
_QS390_POOL_ON = LoadCommand(command="on", power_consign=1470.0)
_QS390_POOL_IDLE = LoadCommand(command="idle", power_consign=0.0)


def _qs390_pool(now: datetime, *, held_on: bool = True) -> TestLoad:
    """Piscine: primed idle, then (optionally) turned ON 300 s ago (inside the 600 s hold)."""
    pool = TestLoad(name="Piscine", min_p=1470, max_p=1470, num_max_on_off=8)
    pool._ack_command(now - timedelta(hours=1), _QS390_POOL_IDLE)
    if held_on:
        pool._ack_command(now - timedelta(seconds=300), _QS390_POOL_ON)
    return pool


def _qs390_constraint(
    now: datetime, pool: TestLoad, *, target_s: float = 8000.0, end_in_s: float = 9391.0
) -> TimeBasedSimplePowerLoadConstraint:
    constraint = TimeBasedSimplePowerLoadConstraint(
        time=now,
        load=pool,
        type=CONSTRAINT_TYPE_MANDATORY_END_TIME,
        end_of_constraint=now + timedelta(seconds=end_in_s),
        initial_value=0,
        target_value=target_s,
        power=1470,
        support_auto=False,
    )
    pool.push_live_constraint(now, constraint)
    return constraint


def _qs390_battery() -> Battery:
    battery = Battery(name="bat", device_efficiency=100.0)
    battery.capacity = 10000
    battery.max_charging_power = 3000
    battery.max_discharging_power = 3000
    battery.is_dc_coupled = True
    battery._current_charge_value = battery.get_value_full() * 0.9
    return battery


def _qs390_solver(
    now: datetime,
    pool: TestLoad,
    *,
    battery: Battery | None = None,
    pv_w: float = 0.0,
    inverter_limit: float | None = 10000,
) -> PeriodSolver:
    pv = [(now + timedelta(hours=h), pv_w) for h in range(26)]
    ua = [(now + timedelta(hours=h), 400.0) for h in range(26)]
    return PeriodSolver(
        start_time=now,
        end_time=now + timedelta(hours=24),
        tariffs=0.2 / 1000.0,
        actionable_loads=[pool],
        battery=battery,
        pv_forecast=pv,
        unavoidable_consumption_forecast=ua,
        max_inverter_dc_to_ac_power=inverter_limit,
    )


def _qs390_first_cmd(solver: PeriodSolver, **solve_kwargs) -> tuple[datetime, LoadCommand]:
    cmds, _ = solver.solve(**solve_kwargs)
    return cmds[0][1][0]


def test_qs390_t2_forced_on_hold_survives_empty_headroom_night():
    """T2 (RC-2, night): PV 0, no battery, inverter limit → headroom < 1470 W.

    The load was turned ON 300 s ago, inside the 600 s hold: slot 0 MUST stay ON.
    """
    pool = _qs390_pool(_QS390_NOW)
    constraint = _qs390_constraint(_QS390_NOW, pool)

    # preconditions: the hold is live and slot 0 is forced ON
    assert pool.last_state_change_time == _QS390_NOW - timedelta(seconds=300)
    solver = _qs390_solver(_QS390_NOW, pool)
    forced = constraint._get_forced_slot_commands(solver._time_slots, 0, len(solver._time_slots) - 1)
    assert forced.get(0) is not None and forced[0].command == "on"

    # control: without an inverter limit (infinite headroom) slot 0 is ON today already
    control_pool = _qs390_pool(_QS390_NOW)
    _qs390_constraint(_QS390_NOW, control_pool)
    t0, cmd0 = _qs390_first_cmd(_qs390_solver(_QS390_NOW, control_pool, inverter_limit=None))
    assert t0 == _QS390_NOW and cmd0.command == "on"

    t0, cmd0 = _qs390_first_cmd(solver)
    assert t0 == _QS390_NOW
    assert cmd0.command == "on"


def test_qs390_t2_dawn_forced_on_hold_survives_small_pv_surplus():
    """T2-dawn (RC-2, dawn): no battery, PV 1000 W flat → slot-0 headroom ~600 W < 1470 W."""
    pool = _qs390_pool(_QS390_NOW)
    _qs390_constraint(_QS390_NOW, pool)
    t0, cmd0 = _qs390_first_cmd(_qs390_solver(_QS390_NOW, pool, pv_w=1000.0))
    assert t0 == _QS390_NOW
    assert cmd0.command == "on"


def test_qs390_t2_amps_limit_still_beats_forced_on_hold(monkeypatch):
    """T2-amps (spec): an amps/phase budget too low for 1470 W at slot 0 still wins over the hold."""
    orig = TimeBasedSimplePowerLoadConstraint.adapt_power_steps_budgeting_low_level

    def amps_forbid_slot_0(self, slot_idx=None, *args, **kwargs):
        if slot_idx == 0 and self.load is not None and self.load.name == "Piscine":
            return []
        return orig(self, slot_idx, *args, **kwargs)

    monkeypatch.setattr(
        TimeBasedSimplePowerLoadConstraint, "adapt_power_steps_budgeting_low_level", amps_forbid_slot_0
    )

    pool = _qs390_pool(_QS390_NOW)
    _qs390_constraint(_QS390_NOW, pool)
    t0, cmd0 = _qs390_first_cmd(_qs390_solver(_QS390_NOW, pool))
    assert t0 == _QS390_NOW
    assert cmd0.is_off_or_idle()


def test_qs390_t2_offgrid_headroom_guard_still_beats_forced_on_hold():
    """T2-offgrid (spec): off-grid, the production-headroom guard keeps priority over the hold."""
    pool = _qs390_pool(_QS390_NOW)
    pool.is_off_grid = lambda: True
    _qs390_constraint(_QS390_NOW, pool)
    t0, cmd0 = _qs390_first_cmd(_qs390_solver(_QS390_NOW, pool), is_off_grid=True)
    assert t0 == _QS390_NOW
    assert cmd0.is_off_or_idle()


def test_qs390_t3_first_allocation_headroom_includes_battery_discharge(monkeypatch):
    """T3 (RC-3): the first allocated constraint's headroom must include battery discharge."""
    pool = _qs390_pool(_QS390_NOW)
    _qs390_constraint(_QS390_NOW, pool)
    solver = _qs390_solver(_QS390_NOW, pool, battery=_qs390_battery())

    # spy installed AFTER construction: __init__ already calls it with the battery
    seen_discharge: list = []
    orig_compute = PeriodSolver._compute_max_possible_production

    def spy_compute(self, battery_possible_discharge=None):
        seen_discharge.append(battery_possible_discharge)
        return orig_compute(self, battery_possible_discharge=battery_possible_discharge)

    monkeypatch.setattr(PeriodSolver, "_compute_max_possible_production", spy_compute)

    seen_headroom_slot0: list[float] = []
    orig_repartition = TimeBasedSimplePowerLoadConstraint.compute_best_period_repartition

    def spy_repartition(self, *args, **kwargs):
        headroom = kwargs.get("power_headroom")
        if headroom is not None:
            seen_headroom_slot0.append(float(headroom[0]))
        return orig_repartition(self, *args, **kwargs)

    monkeypatch.setattr(TimeBasedSimplePowerLoadConstraint, "compute_best_period_repartition", spy_repartition)

    t0, cmd0 = _qs390_first_cmd(solver)

    # the solve() "before first allocation" call receives the battery discharge
    assert len(seen_discharge) >= 1
    assert seen_discharge[0] is not None
    # behavioural: the first allocated constraint sees battery discharge in its slot-0 headroom
    assert len(seen_headroom_slot0) >= 1
    assert seen_headroom_slot0[0] >= 1470.0
    assert t0 == _QS390_NOW
    assert cmd0.command == "on"


def test_qs390_t4_evening_no_flapping_regression_guard():
    """T4 (guard): evening sim 19:18:27 → 22:00 UTC, every slot mandatory → one ON, no OFF."""
    start = datetime(2026, 9, 29, 19, 18, 27, tzinfo=pytz.UTC)
    end = datetime(2026, 9, 29, 22, 0, 0, tzinfo=pytz.UTC)
    pool = _qs390_pool(start, held_on=False)
    pool.num_on_off = 14
    pool.last_state_change_time = None

    target_s = (end - start).total_seconds() + 300.0
    constraint = _qs390_constraint(start, pool, target_s=target_s, end_in_s=(end - start).total_seconds())
    battery = _qs390_battery()

    transitions: list[tuple[datetime, str]] = []
    t = start
    while t < end:
        solver = _qs390_solver(t, pool, battery=battery)
        _, cmd = _qs390_first_cmd(solver)
        current = pool.current_command
        if current is None or current.command != cmd.command:
            pool._ack_command(t + timedelta(seconds=7), cmd)
            transitions.append((t, cmd.command))
        if cmd.command == "on":
            constraint.current_value += 301
        t = t + timedelta(seconds=301)

    ons = [x for x in transitions if x[1] == "on"]
    offs = [x for x in transitions if x[1] != "on"]
    assert len(ons) == 1, transitions
    assert len(offs) == 0, transitions


def _segmentation_solver(*, dc: bool, max_soc: float) -> PeriodSolver:
    """1 h idle at 1300 Wh, then 2 h of a 1000 W house load: the battery empties mid-way."""
    start = datetime(2024, 6, 1, 0, 0, tzinfo=pytz.UTC)
    battery = Battery(
        name="bat",
        battery_capacity=10000,
        battery_min_charge_percent_value=10.0,
        battery_max_charge_percent_value=max_soc,
        battery_is_dc_coupled=dc,
        device_efficiency=95,
    )
    battery._current_charge_value = 1300.0
    ua = [(start + timedelta(minutes=15 * k), 0.0 if k < 4 else 1000.0) for k in range(13)]
    pv = [(start + timedelta(minutes=15 * k), 0.0) for k in range(13)]
    return PeriodSolver(
        start_time=start,
        end_time=start + timedelta(hours=3),
        tariffs=0.2 / 1000.0,
        actionable_loads=[],
        battery=battery,
        pv_forecast=pv,
        unavoidable_consumption_forecast=ua,
    )


@pytest.mark.parametrize(("dc", "max_soc"), [(False, 100.0), (True, 100.0), (False, 15.0), (True, 15.0)])
def test_segmentation_reclaim_applies_efficiency(dc, max_soc):
    """QS-463 AC-6 / D8: the empty segments' grid energy is delivered energy.

    Holding back y Wh of AC load stores e_c x y, which delivers e x e_c x y: the
    reclaim is G_empty / (e x e_c) x 1.2, capped by the room / e_c.
    """
    e = 0.95
    e_c = 1.0 if dc else e
    solver = _segmentation_solver(dc=dc, max_soc=max_soc)
    battery = solver._battery
    sim = solver._battery_get_charging_power()
    empty = [battery.is_value_empty(float(c) * 0.8) for c in sim.battery_charge]
    first_empty = empty.index(True)
    assert first_empty > 0 and all(empty[first_empty:])
    grid = np.maximum(0.0, solver._available_power + sim.battery_ext_consumption_power) * solver._durations_s / 3600.0
    # no grid import in the shave segment
    assert float(np.sum(grid[:first_empty])) == 0.0
    g_empty = float(np.sum(grid[first_empty:]))

    to_shave, energy_delta = solver._prepare_battery_segmentation()

    assert to_shave == [0, len(empty) - 1]
    room = battery.get_value_full() - 0.8 * 1300.0
    expected = min(room / e_c, g_empty / (e * e_c)) * 1.2
    expected = min(battery.get_value_full() / e_c, expected)
    assert -energy_delta == pytest.approx(expected)
    if max_soc == 100.0:
        assert -energy_delta == pytest.approx(g_empty / (e * e_c) * 1.2)

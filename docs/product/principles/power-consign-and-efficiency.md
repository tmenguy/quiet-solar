---
title: Power consign and efficiency
slug: power-consign-and-efficiency
kind: principle
last_verified: 2026-12-15
---

# Power consign and efficiency — the consign is the house's power

## TL;DR

Every command's `power_consign` — a load's, a car's, the battery's — is
the power **seen by the house**: what the device draws from the home, or
gives back to it. A device's efficiency never changes its consign; it
applies only where energy is converted into the device's own stored
quantity or target (a car's `%` SOC, a boiler's energy, the battery's
stored charge).

## When you need this principle

- Writing or reading a `LoadCommand.power_consign` anywhere (solver,
  charger budgeting, the HA command mapping).
- Adding an efficiency to a device, or a new conversion between energy
  and a device target.
- Reasoning about the house's power balance, the amps budget or the
  solar budget from planned commands.

## Core idea

The house balance, the amps budget and the solar budget all add up the
consigns of the commands: they must all be in the same unit, the power
at the house's meter side. The efficiency is the device's business, at
the boundary between that power and what the device keeps:

- **Loads and cars**: the consign is the power drawn from the house;
  `AbstractDevice.efficiency_factor` (`home_model/load.py`) only converts
  the energy into the target value, in
  `convert_target_value_to_energy` / `convert_energy_to_target_value`
  (`home_model/constraints.py`). A car charging at 7 kW has a 7 kW
  consign, and its SOC rises by `7 kW / efficiency_factor`.
- **The battery** (QS-463 D12): a non-forced command's consign is the
  external power of the slot — on an AC-coupled battery its house-side
  intake (charging) or `−` its delivery (discharging); on a DC-coupled
  one charging, the DC-bus charge (clamped PV plus AC intake, stored as
  is), discharging, `−` the delivery. The one-way efficiency `e` only
  converts that power into stored charge: a delivery of `x` costs `x / e`
  stored, an AC intake of `x` stores `e · x`. A forced charge's consign is
  the total external charge power (QS-457 D7).

## Concrete implications

- `QSBattery` (`ha_model/battery.py`) and the chargers' solar budget
  (`ha_model/charger.py`) read the battery's consign as the power it
  takes from / gives to the house, with no efficiency correction.
- A solver heuristic that turns a consign into energy kept by the device
  applies the efficiency there, not in the consign.

## Common mistakes

- Writing the stored (cell-side) power into a battery consign: the house
  balance and every HA reader would be off by the efficiency.
- Applying an efficiency twice: once in the consign and again in the
  target conversion.

## See also

- [../concepts/home-model-battery.md](../concepts/home-model-battery.md)
  — the battery's lossy flows.
- [../concepts/solver.md](../concepts/solver.md) — the battery
  simulation that sets the consigns.
- [../concepts/load-base.md](../concepts/load-base.md) — where
  `efficiency_factor` lives.

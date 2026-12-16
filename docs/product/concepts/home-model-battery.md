---
title: Battery (home_model)
slug: home-model-battery
kind: concept
covers:
  - custom_components/quiet_solar/home_model/battery.py
last_verified: 2026-12-15
---

# Battery (home_model) — pure-domain charge/discharge model

## TL;DR

`home_model/battery.py` is the pure-Python battery model used by the
solver. It computes safe charge / discharge power respecting SOC
bounds, inverter power limits, and DC-coupled awareness (whether the
battery shares an inverter with PV). It is **independent of HA** —
the HA-facing `QSBattery` lives in `ha_model/battery.py`
([ha-battery.md](ha-battery.md)). The split exists so the solver can
reason about batteries in unit tests without any HA dependency.

## When you need this concept

- Modifying the solver's battery optimisation step.
- Adding a new battery topology (e.g., AC-coupled vs DC-coupled).
- Changing how SOC bounds, charge/discharge power, or efficiency
  factor in.
- Writing tests that exercise battery logic without HA fixtures.

## Core idea

The model exposes battery state and safe-action queries:

- **SOC bounds**: floor and ceiling expressed as percentages; the
  model refuses to charge above the ceiling or discharge below the
  floor.
- **Power limits**: charge and discharge are clamped to the inverter's
  rated limits, separately.
- **DC-coupled awareness**: when the battery shares an inverter with
  the PV array, charging from PV avoids the AC↔DC round-trip — the
  model exposes this so the solver can prefer DC-coupled charging
  during PV surplus windows.

The solver calls into this model during step 3 of the allocation
algorithm (battery optimisation to minimise grid imports).

### Outage discharge floor (QS-349)

`min_discharging_power` is the opt-in **outage safety floor** — the
minimum discharge power the battery always keeps available even under a
discharge-limiting command. It is a `Battery.__init__` kwarg populated
from `CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE` (default `0` = today's
behaviour; a `None`/non-numeric/non-finite value from a corrupt entry is
coerced via the shared `coerce_finite_float` — used by both the domain
model and the HA bridge, review-fix #04 U9 — to a finite default for the
floor, both maxes, the capacity, and the SOC percentages (U8); booleans
are rejected as corrupt too (review-fix #07 X7), and a negative max is
clamped to 0 so it cannot drag the floor negative — review-fix #02 R6,
review-fix #03 T6, review-fix #04 U8). Coerced values are also
range-clamped (review-fix #05 V3): `capacity >= 0`, SOC percentages to
`[0, 100]` with
`min_charge_SOC_percent <= max_charge_SOC_percent` enforced — a
finite-but-nonsense entry (negative capacity, percent 150, min > max) is
the same hand-edited threat as a non-numeric one. At init
it is clamped once to `[0, max_discharging_power]` and rounded
(`float(round(...))`) — the round keeps the floor integer for an integer
max, and is followed by a re-clamp to `max_discharging_power` so a floor
that rounds up past a fractional configured max cannot break the
`floor <= max` invariant (review-fix #05 V4); the floor may then be
fractional when the max is (e.g. 1499.5 — test-pinned). Write/probe
consistency is owned by the shared `_number_entity_target` helper in the
HA bridge, not by integrality here (review-fix #08 Y8). The solver reads
this attribute
to model the floor's discharge during `CMD_GREEN_CHARGE_ONLY` slots (see
[solver.md](solver.md)).

### Grid charge physics and defaults (QS-457)

- `efficiency` defaults to `BATTERY_DEFAULT_EFFICIENCY_PERCENT` (95) — the
  **one-way** charge/discharge efficiency `e` (round trip `e²`).
- **Lossy flows** (QS-463 D1), applied once on every flow that crosses an
  AC/DC conversion: a delivery of `x` to the house costs `x / e` stored; a
  grid intake `x` stores `e · x`; an **AC-coupled** solar intake (surplus PV,
  forced or not) stores `e · x`; on a **DC-coupled** hybrid, PV reaching the
  battery (surplus, the inverter clamp, the PV leg of a forced charge) is
  stored as is. The PV inverter's own loss is already in the AC solar
  forecast. `solar_charge_efficiency` is that solar factor `e_c` (`1` DC,
  `e` AC).
- **Bounds** (D3): power limits (`max_charging_power`,
  `max_discharging_power`, inverter limits) bound the **external** power
  (AC side, or the DC bus with the clamp); the SOC bounds bound the
  **stored** energy. Near full the external intake is back-solved
  (`room / e_c`, the clamp first); near empty the delivery is `e ×` what is
  left.
- `get_charger_power(...)` returns (stored charging power, external
  consumption power, possible discharge); the possible discharge is the
  **deliverable** power `min(max_discharging_power, e × left / duration)`
  (D4). At `efficiency = 100` every result is the lossless one.
- `charge_from_grid` is `False` in the domain model; `QSBattery` overrides
  it (usable number + switch ON).
- `get_forced_charger_power(...)` is the pure physics of
  `CMD_FORCE_CHARGE(P)` (P = **total** charge power, no discharge):
  AC-coupled stores PV surplus first then grid (PV beyond P still serves
  the house); DC hybrid feeds only the battery (the house is 100 % grid,
  `P < PV` curtails, `P ≥ PV` adds grid up to the inverter). The grid leg is
  stored with `e`, the PV leg with `e` on an AC-coupled battery and as is on
  a DC hybrid (D1); a near-full battery back-solves the lossy legs.
- `grid_charge_quantum_w` — planned grid-charge granularity (50 W here).
- **Phase fallback** (D10): before `super().__init__`, a missing `CONF_IS_3P`
  follows `home.configured_3p`, and a missing `CONF_MONO_PHASE` on a
  single-phase battery of a single-phase home follows the home's phase (on a
  3-phase home it takes phase 1 with a warning — never a random phase); a
  `None` value counts as absent; a configured value always wins.

## Key types / structures

- `Battery` — dataclass-style domain object. Holds SOC, capacity,
  charge/discharge power limits, DC-coupled flag.
- Safe-charge / safe-discharge helpers — clamp to SOC bounds +
  inverter limits.

## Common mistakes

- Implementing battery logic in `ha_model/battery.py` that should
  live in this file. Anything that doesn't need HA APIs belongs in
  `home_model/`.
- Forgetting the DC-coupled distinction when reasoning about
  efficiency: an AC-coupled battery stores solar with `e` (AC → DC),
  a DC-coupled one stores its PV as is; both lose `e` on a grid charge
  and on every discharge.
- Mixing stored and external energy: the solver's discharged buckets
  and the possible discharge are delivered (external) energy, the
  charge trajectory is stored energy.
- Ignoring SOC bounds when computing "available capacity". The solver
  must use the *usable* range, not the nominal capacity.

## See also

- [ha-battery.md](ha-battery.md) — the HA-side `QSBattery`.
- [solver.md](solver.md) — calls into this model during battery
  optimisation.
- [../principles/two-layer-boundary.md](../principles/two-layer-boundary.md)
  — why this file is HA-free.
- [../use-cases/cheap-grid-charging.md](../use-cases/cheap-grid-charging.md)
  — battery + tariff interaction.

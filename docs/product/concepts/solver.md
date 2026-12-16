---
title: PeriodSolver
slug: solver
kind: concept
covers:
  - custom_components/quiet_solar/home_model/solver.py
last_verified: 2026-12-15
---

# PeriodSolver

## TL;DR

`PeriodSolver` is the strategic optimization engine. It creates
15-minute time slots aligned with constraint boundaries and tariff
changes (`SOLVER_STEP_S = 900`), then allocates power across all
loads simultaneously. The allocation hierarchy is strict: people's
needs first → then autonomy, judged over the whole forecast → then cost,
at equal autonomy. The solver returns a command timeline `(load, [(time,
LoadCommand)])` — strategic by design; the tactical charger budgeting
layer (`charger-budgeting.md`) may override.

## When you need this concept

- Improving the allocation algorithm (within the existing input/output
  contract — see "Solver Optimization Strategy" in
  architecture.md).
- Debugging "the plan looked wrong yesterday" issues.
- Adding a new constraint tier or scoring axis.
- Working on a feature where the solver and charger budgeting
  interact (e.g., car charging during a tariff transition).

## Core idea

The solver runs **event-driven with a 5-minute fallback**: it
re-evaluates when constraints change or device state changes (which
reset `_last_solve_done`), and as a safety net it re-runs every 5
minutes even when nothing has changed.

Allocation algorithm:

1. Create time slots and power slots from the PV forecast +
   unavoidable consumption.
2. Allocate mandatory constraints in priority order (`MANDATORY_AS_FAST_AS_POSSIBLE`
   first, then `MANDATORY_END_TIME`, then `BEFORE_BATTERY_GREEN`).
3. Optimize battery charge/discharge to minimize grid imports.
4. Allocate filler constraints (`FILLER`, then `FILLER_AUTO`) using
   remaining surplus.
5. Return the command timeline.

Within each tier, constraints are ordered by score; ties broken by
constraint-specific criteria (e.g., deadline proximity).

### Lossy battery simulation (QS-463)

`_battery_get_charging_power` simulates the battery with one physics,
`Battery.get_charger_power` / `get_forced_charger_power`, which apply the
one-way efficiency `e` on every flow that crosses an AC/DC conversion
(D1, see [home-model-battery.md](home-model-battery.md)): a delivery `x`
costs `x / e` stored, a grid or AC solar intake `x` stores `e · x`, DC PV
(clamp, hybrid surplus) is stored as is. There is no lossless variant and
no per-caller efficiency keyword. Its outputs mix two units:

- `battery_charge` is **stored** Wh;
- `prices_discharged_energy_buckets`, `prices_leak_energy_buckets` and
  the `limited_discharge_per_price` budgets are Wh **delivered** to the
  house (D5) — they are compared with grid energy, and holding `x`
  delivered back at a cheap price keeps `x / e` stored, which delivers
  exactly `x` at the expensive price;
- `battery_possible_discharge` is the **deliverable** power (D4), added
  to PV production by `_compute_max_possible_production`;
- a non-forced command's `power_consign` is the **external** power (D12,
  [../principles/power-consign-and-efficiency.md](../principles/power-consign-and-efficiency.md)):
  the house-side intake or `−` delivery, the DC-bus charge on a charging
  DC-coupled battery.

The heuristics that convert stored energy into energy seen by the house
apply `e` in that conversion (D2):

- segmentation (`_prepare_battery_segmentation`, D8): the empty
  segments' grid energy is energy to deliver, so the reclaim it asks is
  `G_empty / (e · e_c)` (`e_c = e` AC-coupled, `1` DC-coupled — holding
  back `y` Wh of AC load stores `e_c · y`, which delivers `e · e_c · y`);
  the shave segment's own import stays 1:1; the room caps are divided by
  `e_c`;
- Layer-3 floor guard (`_constraints_delta`, D7): the trajectory and the
  floor handed to `adapt_repartition` are **deliverable** (`× e`), so an
  extra load of `x` Wh counts as a drain of `x / e` stored — an upper
  bound of the real drain, whatever the slot's battery state;
- off-grid depletion and the surplus pre-discharge drain budget
  (`_battery_drain_budget_wh`, D9): `e ×` their stored amount, since
  loads spend them.
- surplus pre-discharge refill shrink (`_refill_demand_wh`, D13): the
  battery-drained part of the spent energy needs `1 / (e · e_c)` times as
  much later surplus to refill; the in-window solar part is repaid 1:1.

At `efficiency = 100` every result is the lossless one (D11).

### Discharge floor modelling (QS-349)

`_battery_get_charging_power` models the battery's **outage safety
floor** F (`Battery.min_discharging_power`, default 0). During a
`CMD_GREEN_CHARGE_ONLY` slot the available power is capped at F
(`min(available_power, F)`) rather than 0, so a demand slot still
discharges up to F. Each discharging slot's energy splits into an
**incompressible leak** `leak_i = min(discharge, F × duration)` — which
flows even when the slot is flipped to green-charge-only — and a
**compressible remainder** the price-bucket optimizer may move between
buckets. Both are **delivered** energy (QS-463 D5; `F` is an external
power): the leak's stored cost is `leak_i / e`. Pass 1 returns `prices_leak_energy_buckets` as the 9th field of
the `BatteryChargingPower` NamedTuple (review-fix #02 R8 — the production
call sites unpack by name, so a future field does not require touching
them; positional test constructions/asserts, being a tuple, still pin
the arity by design; every field is precisely typed —
`list[LoadCommand | None]` commands, `dict[float, float]` price buckets —
so mypy catches call-site misuse, review-fix #08 Y7); the
allocation pass subtracts the leak from the discharged buckets **once**
before its revisiting loop (via the single-call helper
`_leak_normalize_discharged_buckets` — subtracting inside the loop would
double-count on cheap-bucket revisits), so only compressible energy is
redistributed. The flip site keeps the leak — `F × duration` delivered,
`F × duration / e` stored (`charged_energy = max(charged_energy, −leak_i / e)`,
stored power `≥ −F / e`, consign `≥ −F`) — and debits the budget
**post-clamp** in delivered energy: a flipped slot's surviving delivery is
exactly the leak, so it consumes no budget and the residual stays
available for later same-price slots. At F = 0 every leak
is 0 and the whole flip site (condition, clamp, debit) reduces
algebraically to the pre-QS-349 behaviour. Off-grid solves are unaffected — off-grid
tariffs are flat, a single price bucket, so the allocation short-circuits
and no `CMD_GREEN_CHARGE_ONLY` is issued. **Documented residual**: during
`CMD_FORCE_CHARGE`, if the battery saturates or the inverter derates
mid-slot, hardware may discharge up to F for the slot's remainder —
unmodelled, bounded by `F × remainder` (≤ F/4 Wh per 15-min slot).
**Latent-trap note (review-fix #04 U10)**: the returned
`prices_remaining_grid_energy_buckets` / `remaining_grid_energy` report
*dispatch-relative* grid energy (a flipped `CMD_GREEN_CHARGE_ONLY` demand
slot uses the F-capped `available_power`, understating its physical grid
import by `net_load − F`). Harmless today (pass-1 decision inputs are
flip-free; the allocation loop re-adds removed energy explicitly), but a
future reader of the final rebinds must re-derive the physical residual
before consuming those buckets from a flipped-command call.

### Off-peak grid charge (QS-457)

`solve()` emits `CMD_FORCE_CHARGE` only through `_plan_grid_charge`, run
**last** — after the surplus pre-discharge, right before the final battery
recompute — and only when `battery.charge_from_grid` (number usable and the
QS switch ON), the battery charge is known, not off-grid, and at least two
prices. It is an analytical
pass, not a constraint: for each off-peak window (a maximal run of
lowest-price slots, processed chronologically on a running result list) it
simulates a **hold baseline** (the window as `CMD_GREEN_CHARGE_ONLY`) on the
plain simulation — the same lossy physics as the published trajectory
(QS-463 D6; `e` = one-way efficiency) — finds the **deficits** of the peak slots up to the
next window (grid import, profitable `p_low < e·p`, battery empty, default
command), caps each by the discharge headroom (`max_discharging_power`, and
`inv − pv` for a DC battery with an inverter limit) minus what the emptying
slot already delivered, and transfers stored energy `n_k = c_k / e` capped by
the forward battery room `min(full − charge)` — so a battery solar will fill
before the peak is not grid-charged. Hybrid (DC) PV displacement comes first
(sunny slots forced at `ceil_q(pv × 1.1)`, latest-first; an AC slot's base is
its hold's external intake `ceil_q(max(0, s_i) / e)`, so a forced slot never
stores less than its hold — D6), then grid
(profitable only when `p_low < e²·p`), water-filled at one constant level
over the window and quantised to `battery.grid_charge_quantum_w` (a held
floor's free credit only counts for slots actually forced — credited slots
rounding below the quantum are dropped so the level concentrates); per-slot
totals are capped by `max_charging_power` and the amps budget left by the
loads (`_grid_charge_amps_caps`, from the battery's father or home). A window
with nothing forced keeps its original commands. The forced consign is the
**total** charge power: the simulator now keeps it (no rewrite) and models
it with `Battery.get_forced_charger_power` (AC: PV surplus first then grid;
DC hybrid: the house is 100 % grid). A battery-only solve still prepares the
amps budget from `battery.home`. The pass and the published trajectory
share one simulation, so the published trajectory ends the peak it was
sized for at the empty level, within the quantisation tolerance.

On forecast-proven big-sun days the solver runs an aggressive surplus
pre-discharge that deliberately over-consumes to free battery headroom
for tomorrow's surplus. That placement fills latest-first
(`adapt_repartition(..., fill_order_reverse=True)`) so the deliberate
depletion hugs the solar-surplus onset — keeping the battery full as a
buffer through the early night instead of draining it at "now".

This step adds no grid import before the end of its window (QS-602).
`_constraints_delta` bounds each placement (`_pre_discharge_limits`,
recomputed after every placement):

- per slot, by what the battery delivers there on top of the sun: its
  possible discharge, capped by the inverter limit, or only the outage
  floor when the battery is held (`CMD_GREEN_CHARGE_ONLY`). A load whose
  lowest power is above that gets nothing from the step in that slot;
- by the lowest charge from the slot to the end of the window, not to the
  load's own last slot: a load that ends early leaves the house enough
  charge until the sun is back.

## Key types / structures

- `PeriodSolver.solve()` — the entry point. Inputs: constraints,
  tariffs, PV forecast, battery state, loads. Output: command
  timeline.
- `SOLVER_STEP_S = 900` — discretisation step (15 minutes). Lives
  in `const.py`. **Do not touch.**
- `_last_solve_done` — timestamp guarding the 5-minute fallback;
  reset by constraint/state changes for event-driven re-evaluation.

## Lifecycle / sequence

```text
update_loads() cycle (~7s)
  ↓
update_loads_constraints()           ← constraints pushed here
  ↓
check_loads_commands()               ← ACK validation
  ↓
solver re-evaluation needed?
  YES (event or 5-min fallback) ↓
    PeriodSolver.solve()
      → command timeline
  ↓
launch commands (max 1/load/cycle, amp budget checked)
```

## Common mistakes

- Changing `SOLVER_STEP_S` — breaks every test assumption and every
  time-aligned constraint.
- Adding logic outside the solver that depends on a specific
  allocation order. The solver's contract is the timeline, not the
  intermediate decisions.
- Modifying the solver's input/output contract — see the
  "Decision 3: Solver Optimization Strategy" boundary.
- Forgetting that the **tactical charger budgeting may override** the
  solver's plan. The solver decides "charge at 7kW"; the budgeting
  layer may deliver 5kW because of a circuit constraint.

## See also

- [constraints.md](constraints.md) — the demand language the solver
  consumes.
- [commands.md](commands.md) — the action language the solver
  produces.
- [charger-budgeting.md](charger-budgeting.md) — the tactical layer
  that overrides.
- [../principles/strategic-tactical-control.md](../principles/strategic-tactical-control.md)
  — why the split exists.
- [../principles/event-driven-with-fallback.md](../principles/event-driven-with-fallback.md)
  — the re-evaluation trigger model.

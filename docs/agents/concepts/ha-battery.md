---
title: QSBattery (ha_model)
slug: ha-battery
kind: concept
covers:
  - custom_components/quiet_solar/ha_model/battery.py
  - custom_components/quiet_solar/ha_model/ha_utils.py
last_verified: 2026-12-03
---

# QSBattery (ha_model) — HA-facing battery integration

## TL;DR

`QSBattery` is the HA-side battery class. It inherits
`HADeviceMixin` plus the pure-domain `home_model/battery.py` model
([home-model-battery.md](home-model-battery.md)) and translates the
solver's `LoadCommand`s into HA service calls: set max-charge /
max-discharge **power** via HA number entities and, for an off-peak grid
charge (QS-457), write the **grid-charge power number** (see "Grid charge"
below). For discharge-limiting commands,
`_command_to_values` emits the **outage safety floor**
(`min_discharging_power`, default `0`; QS-349) as the HA
`max_discharging_power` value written to the `max_discharge_number`
entity — `CMD_GREEN_CHARGE_ONLY` and `CMD_FORCE_CHARGE` write the floor
instead of a hard `0` (a nonzero floor *limits* discharge, it does not
disable it; the domain `Battery.max_discharging_power` attribute is
unchanged). The number-entity machinery itself is **not**
battery-specific: it lives in the shared
[`ha_model/ha_utils.py`](../../../custom_components/quiet_solar/ha_model/ha_utils.py)
`NumberEntityTargeter` (review-fix #10 AA2 — QSBattery owns one instance
and keeps only thin wrappers `_discharge_number_target` /
`_charge_number_target` plus its command semantics). The `_command_to_values`
mapping additionally emits `max_discharging_power_snap_up`, so the write and
the probe read the snap direction from the single command-authority instead of
re-deriving it (AA1). Writes go through `NumberEntityTargeter.target`, which
maps the W value to the entity's unit/min/max/step so the write, the read-back,
and the probe agree (kW-denominated or stepped entities otherwise never
confirm — eternal retry). It applies the domain clamp too, so a consign
above `max_charging_power` confirms at the clamped value (review-fix #03
T2). Snap direction is safety-directed: the discharge **floor** snaps
**up** (a minimum is never lowered to 0), while a **maximum** — the
max-discharge restore and the charge limit — snaps **down** (a limit is
never raised past its configured cap; review-fix #01 S2, #02 R1/R5, #03
T1/T3). **Snap-policy priority** (review-fix #04 U1/U2): the safety floor
(`domain_min`) still wins **upward** and the configured hardware max
(`domain_max`) wins **downward** even after the step snap — so a floor is
never snapped below itself and a max is never snapped above the configured
limit, accepting a non-step-aligned write at either bound (HA core
validates min/max, not step alignment). Non-numeric **or** mutually
inconsistent (`min > max`) entity attributes are treated as absent
(review-fix #03 T7 / #04 U6). A landed value that diverges from the
request — in **either** direction (an entity `min` forcing more, or an
entity `max` forcing less than the safety floor) — is
logged once per distinct `(entity, landed, direction, request)` in a
**bounded** latch — the oldest entry is evicted at the cap, so varying
solver consigns against a pinned entity cannot grow it forever
(review-fix #03 T8 / #04 U3/U5 / #06 W3 / #07 X4). While the number
entity is `unknown`/`unavailable` the write
is skipped (logged at info — the grid-charge number may already be
written, so the half-applied command stays visible on default installs,
#07 X8 / #08 Y5)
and retried next cycle,
so a momentarily-unavailable kW entity
never gets a raw-W write (U4). The max-power getters return `None` on
any unparsable **or non-finite** reading (an `"inf"` state must not
escape as `OverflowError`, #07 X2). Because the U1/U2 policy can write a
non-step-aligned value at a domain bound, the **probe** uses a step-aware
comparison: a step-**aligned** write can only be echoed exactly (any
non-equal reading is stale/foreign — e.g. a swallowed restore write must
not be falsely confirmed), while a non-aligned write accepts a read-back
strictly **less than** one entity step from the expected landed value
when a step is advertised (a step-quantizing integration echoes a
step-neighbour, which is always < one step away); no advertised step
means exact equality, and a zero reading never confirms a non-zero
landed value even inside the step window (it would silently zero a
safety floor or cap, U7). Alignment is judged in the **value domain**
(an absolute ratio epsilon misreads large value / tiny step pairs, #07
X6), and a **corrupt step is treated as absent** under one shared rule in
`_entity_step` — denormal-tiny (< 1e-6 W, `value / step` would overflow
and crash ceil/round), wider than the calling **leg's** configured domain
max (passed explicitly by the caller, never derived from the entity id —
the same entity may back both legs, #09 Z3), or a
non-finite W conversion — across the snap, echo-match and warn paths
(#07 X5 / #08 Y1/Y2): the probe then requires exact matching (so a
reading above the configured hardware max never confirms, #08 Y3), the
write passes through raw, and the divergence warning falls back to the
~1 W tolerance instead of being silently suppressed by an inf-wide step.
A corrupt-but-finite entity bound whose W conversion overflows (e.g. a
1e306 kW `min`) is treated as absent for the landed **expectation**,
which falls back to the domain-clamped request instead of raising
`OverflowError` (#09 Z1) — the write itself still honours the entity's
hard bound.
The write-skip check
in the setters shares this
same comparison, so a quantized echo does not re-issue the write every
cycle (no write/re-quantize churn) — this device-echo tolerance is
distinct from the divergence-warning tolerance (review-fix #05 V1 / #06
W1). The probe is a pure read and never emits the divergence warning
(V6); the warning tolerance is direction-aware — a shortfall on the
snap-up path is always surfaced because ceil cannot legitimately land
below the request (V2), and in the snap direction a divergence reaching a
**full** step warns too, since a real snap always moves strictly less
than one step (W2). A confirmed probe clears only the confirmed entity's
*resolved* latch entries — those whose landed value differs from the
**expected landed value** the probe just confirmed (not from the raw
reading: an echo-confirm reads a step-neighbour, #07 X3) — so a
recurring divergence warns again while a still-current one
stays latched (V5/W3); a clear with **no** expected landed value
(`None`) is a no-op — it would otherwise wipe the entity's whole latch
(#09 Z2). There is no discharge-enable
switch and no SOC-setpoint number. It attaches HA state probes for SOC
(`charge_percent_sensor`) and the combined charge/discharge power
sensor so the solver always sees fresh state.

## When you need this concept

- Integrating a new battery vendor (e.g., a new inverter brand).
- Changing how SOC / power are read from HA entities.
- Modifying the max-power numbers / grid-charge power number wiring.
- Debugging "the battery isn't following the plan" issues.

## Core idea

The `HADeviceMixin` bridge pattern: `QSBattery` extends both
`HADeviceMixin` and the domain `Battery` class. State flows in
through `HADeviceMixin.add_to_history()` (SOC, power, capacity-derived
signals); commands flow out through `execute_command()` →
`hass.services.async_call(...)`. The probe-update cycle handles
external state changes: if a human changes the inverter settings
externally, `probe_if_command_set()` reads the HA entities and returns
whether the currently-expected command is actually in effect —
`bool | None`, where `None` means a *configured* entity's state could
not be read (HA cold start, inverter offline), i.e. "inconclusive",
not "command absent". Unconfigured entities are excluded from the
check entirely — `_command_to_values` nulls their expected value, so
they match vacuously (a fully-unconfigured battery probes `True`, not
`None`). `QSBattery` has no
`external_user_initiated_state`; that attribute belongs to
`AbstractLoad`, which `QSBattery` does not inherit from.

## Key types / structures

- `QSBattery(HADeviceMixin, Battery)` — the bridge class.
- `execute_command(time, command)` — maps `LoadCommand` →
  `hass.services.async_call(number/switch)`.
- `probe_if_command_set(time, command)` — reads HA entity state to
  verify command landed.
- HA entities wired: **probed** — `charge_percent_sensor` (SOC) and
  `charge_discharge_sensor` (combined power); **read on demand** —
  `max_charge_number` + `max_discharge_number` (max-power numbers) and
  `grid_charge_power_number`, bare entity IDs read via `hass.states.get`
  and never entering the probe/history machinery.

## Grid charge (QS-457)

- **Number, not switch** (D3): `CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER`
  → `grid_charge_power_number`. A value in W starts a forced charge, 0 stops
  it; its state must drop to 0 when the device charge ends and its `min`
  must be 0. The legacy `battery_charge_from_grid_switch` key is popped and
  ignored (debug log) — QS never drives a switch.
- **Validity** (D16, evaluated lazily; QS-491 D6): `min > 0` → invalid,
  never written (it cannot stop a charge); a `max` below one quantum
  (`BATTERY_GRID_CHARGE_POWER_QUANTUM_W`) → `stop_only`: never plans a charge,
  only 0 is written (error logged once for either); unknown / unavailable →
  `unusable` (info logged once). The log latch re-arms when the status
  changes. `charge_from_grid` is True only on a number `ok`.
- **Ownership** (QS-491 D1 / D2): QS owns the number whenever it is
  configured and not invalid — every battery command asserts a value on it,
  whatever the switch says, and a different reading is QS's to correct (a
  manual value is overwritten while the home drives the battery; a manual
  charge needs a home mode that does not drive it). `_command_to_values`
  gives `grid_charge_power`: `None` on a number missing or invalid; `0.0` on
  `stop_only` under every command; on `ok` or `unusable`, the consign under
  `CMD_FORCE_CHARGE` with the switch ON, else `0.0`. An unusable number is
  still asserted: the probe answers `None`, the command is not acked and the
  standard invalid-probe give-up (10 probes) applies — the next solve
  launches it again (info logs only). A number reporting `unknown` until its
  first write is `unusable` the same way: every battery command then cycles
  through that give-up. A negative reading on a signed number is now
  overwritten with 0 (QS-457 F-039 reversed).
- **Switch** (D9; QS-491 D7): `qs_battery_grid_charge_off_peak` (created only
  with a number, ON by default, restored). A toggle, outside restore, only
  forces the next solve: with it OFF the solver plans no force charge and
  every command asserts 0, so the stop rides on the next slot-0 command, or
  on the in-flight command re-probed against 0.
- **Read-back guard** (QS-491 D3): a reading is trusted only when QS never
  wrote the number or its last write is at least
  `BATTERY_GRID_CHARGE_READBACK_GRACE_S` (30 s) old
  (`_grid_charge_reading_trusted`, a clock stepped back counts as trusted).
  An untrusted reading never confirms (the probe answers `False`) and never
  skips a write (`set_grid_charge_power` skips only on a trusted matching
  reading). The grace covers a device echo of ~10 s and ends before the
  first relaunch rung (50 s).
- **Mapping** (D7): `CMD_FORCE_CHARGE(P)` → discharge floor, max-charge =
  `max_charging_power` (wide open), then `P` to the grid number (snap down,
  write time stamped) **last**. A grid value of 0 is written **first**. The
  probe compares the landed value; a 0 reading never confirms a charge.
- **Unload** (F-020; QS-491 D8): `schedule_grid_charge_release` (from
  `QSHome.remove_device`) is a best-effort single write of 0 on a number
  `ok` or `stop_only`, whatever the switch — made only when the home drives
  the battery or a release is pending, so a manual charge started in a
  non-driving mode survives a reload.
- **Quantum** (D15): `grid_charge_quantum_w = max(50 W, number step)`.
- **Chargers** (D8): during a force charge,
  `get_current_battery_asked_change_for_outside_production_system()`
  returns 0 — a forced charge is not a solar budget.
- **Re-check** (QS-491 D4, replaces QS-457's D14 re-probe):
  `probe_if_current_command_still_set` is the battery's hook of the pipeline
  re-check — grid leg only (the limit numbers are not re-checked): expected
  `None` → still set; a charge on a full battery → still set (an unknown SOC
  is not full); unreadable → `None`; untrusted → still set; else the
  landed-value comparison. The home re-launches the confirmed command on a
  mismatch (see [qs-home-orchestrator.md](qs-home-orchestrator.md)): a
  device charge that ended early is written again, a hand-set value is
  corrected, a late echo of a stopped charge is stopped. A number that
  never complies climbs the standard ladder to the lost-control clock
  (`unresponsive_since`, one "Lost control of load" ERROR per episode; no
  notification for a battery), then is re-written every 300 s. A
  short-lived device-side charge is recommended (safe if QS stops).
- **Release** (QS-491 D5): in the home modes that do not drive the battery
  (`off`, `sensors only`, `charger only`, `no solar no battery`) the home
  releases it once (`CMD_IDLE`: 0 on the grid number, limits back to max)
  when QS has something to undo — see
  [qs-home-orchestrator.md](qs-home-orchestrator.md). A release whose
  `CMD_IDLE` never confirms (a limit number that refuses) keeps climbing the
  ladder (300 s writes, one lost-control ERROR per episode).

## Lifecycle

```text
Config flow → QSBattery created → attach HA probes
  ↓
update_states() reads HA → updates Battery SOC, power
  ↓
solver computes LoadCommand
  ↓
execute_command() → hass.services.async_call(...)
  ↓
probe_if_command_set() observes state change → acked
```

## Common mistakes

- Adding battery logic in `ha_model/battery.py` that doesn't need
  HA. It belongs in `home_model/battery.py`.
- Calling `hass.services.async_call` synchronously. All HA I/O is
  async; blocking calls freeze the event loop.
- Forgetting to attach a probe for a state quiet-solar needs to
  trust. If the SOC sensor isn't wired, the solver plans on stale
  data.

## See also

- [home-model-battery.md](home-model-battery.md) — the pure-domain
  counterpart.
- [ha-device-mixin.md](ha-device-mixin.md) — the bridge layer.
- [commands.md](commands.md) — the action language `execute_command`
  consumes.
- [../use-cases/solar-surplus-allocation.md](../use-cases/solar-surplus-allocation.md)
  — surplus → battery charging end-to-end.

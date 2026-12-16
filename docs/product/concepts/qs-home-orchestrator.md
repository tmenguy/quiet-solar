---
title: QSHome (orchestrator)
slug: qs-home-orchestrator
kind: concept
covers:
  - custom_components/quiet_solar/ha_model/home.py
last_verified: 2026-12-03
---

# QSHome — the orchestrator

## TL;DR

`QSHome` extends `QSDynamicGroup` (which extends `HADeviceMixin` +
`AbstractDevice`) and sits at the root of the dynamic-group tree.
`QSDataHandler` drives three async cycles against it: state polling
(~4s), load management (~7s), forecast refresh (~30s). The load
management cycle is where the solver runs, ACKs are checked, and
commands are launched. `QSHome` also owns the `QSHomeMode` state
(NORMAL / OFF_GRID / FORCED_OFF_GRID) and routes household-member
notifications.

## When you need this concept

- Touching the orchestration cycles (state polling, load management,
  forecast refresh).
- Working on `QSHomeMode` transitions (e.g., grid outage detection).
- Modifying notification routing.
- Anything that affects multiple device types at once.

## Core idea

Three cycles, three responsibilities:

- **State polling (~4s)** — `update_all_states()` reads HA entities
  into history, refreshes forecasts.
- **Load management (~7s)** — `update_loads()` updates constraints,
  checks command ACKs, triggers solver if needed, launches commands
  (max 1 per load per cycle, amp budget checked).
- **Forecast refresh (~30s)** — solar forecast provider polling
  (Solcast / OpenMeteo).

**Launch gates (QS-457)**: the battery command is popped (oldest due, one
per cycle) and **amps-gated like a load** (`_battery_gate`): delta =
amps(new power) − amps(reference), the power being the grid-charge power the
command really asserts (`battery.commanded_grid_charge_power`: the consign of a
`CMD_FORCE_CHARGE` with the switch ON on a number `ok` or `unusable`, else 0 —
QS-491) and
the reference the **measured** grid-charge
reading while the current command is a force charge. A delta ≤ 0 on every
phase skips the gate; a refused command is dropped with a `FORBID` warning
(the next solve re-emits slot 0). An accepted positive delta starts the load
loop's `delta_amps`. The load loop's gate is live (D13): the
`is_delta_current_acceptable` tuple is unpacked, a delta ≤ 0 (or a 0 W
command) skips it, and a refused command is dropped without becoming the
reference for the next due one.

**Re-check (QS-491 D4)**, replacing QS-457's D14 re-probe: with no battery
command due, `_launch_battery_command` asks
`battery.is_current_command_still_set(time)` (the pipeline's re-check, see
[load-base.md](load-base.md)); on `False` the confirmed command goes through
the amps gate with `warn=False` (a refusal logs at debug, not a warning
every cycle) and is re-launched with `launch_command(..., recheck=True)`,
then climbs the standard ladder and escalation. No code outside
`home_model/load.py` calls `probe_if_command_set` / `execute_command`.

**Release in non-driving home modes (QS-491 D5)**: in `off` / `sensors only`
`update_loads` runs `_release_battery` right before its early return (no
off-grid gate: these modes never reach `finish_off_grid_switch`); in
`charger only` / `no solar no battery` (`self.battery is None`) it runs at the
battery block. `_release_battery` acts only when QS has something to undo:
a non-idle in-flight, stacked or confirmed command of the physical battery
— or, after an invalid-probe give-up, its `prev_command` — sets
`_battery_release_pending`. While set, the in-flight non-idle command is
dropped (`drop_running_command`: rung and lost-control clock go with it),
`launch_command(CMD_IDLE, recheck=True)` is called (absorbed, stack cleared,
when a `CMD_IDLE` is already in flight) and `check_and_relaunch_command`
runs. The marker clears once `CMD_IDLE` is confirmed with nothing in flight
or stacked — QS then touches nothing more — whenever the battery block of a
driving mode runs, and when the battery is removed or disabled
(`remove_device`: a pending release never carries over to the next battery).
A battery QS never commanded, a disabled battery and `home_mode is None` are
never touched. Errors are logged, never raised. `remove_device` writes
nothing to a removed or disabled battery (D8).

Each cycle is guarded by an `asyncio.Lock` to prevent re-entrance.
The locks are independent (state polling and load management can
overlap their *non-locked* sections), but a single cycle can't run
twice concurrently — important when HA's scheduler fires faster
than the cycle completes.

`QSHomeMode` is a state machine:

- `NORMAL` — default; full optimisation.
- `OFF_GRID` — grid outage detected (sensor dropped to 0W);
  emergency consumption reduction and broadcast to all mobile apps.
- `FORCED_OFF_GRID` — admin-pinned off-grid (used for maintenance).

## Key types / structures

- `QSHome(QSDynamicGroup)` — orchestrator class.
- `QSHomeMode` — `NORMAL` / `OFF_GRID` / `FORCED_OFF_GRID`.
- `update_all_states()` — the 4s cycle.
- `update_loads()` — the 7s cycle.
- `check_loads_commands(time)` — a **thin driver** (QS-304). It builds
  the device list (battery + loads, or chargers only in
  `HOME_MODE_CHARGER_ONLY`), calls
  `load.check_and_relaunch_command(time)` per device inside a per-load
  `try/except` for fault isolation, and aggregates `all_ok`. It holds
  **no** ladder arithmetic: probing, the saturating backoff, the
  lost-control escalation and the supersession throttle all live in
  `home_model/load.py`. It no longer logs a per-cycle ERROR for a
  device that will not converge — that is one ERROR on entry and one
  INFO on recovery, in the pure layer.

  Two responsibilities it does keep, both load-bearing:
  - **A raising load falsifies `all_ok`.** The per-load `except` logs
    and continues, but also sets `all_ok = False`: a load whose cycle
    raised is not confirmed-good, and reporting OK let
    `finish_off_grid_switch` complete with an unlanded command.

- **Doc-OK (QS-349)**: transition gating
  (`_switch_to_off_grid_launched`, `finish_off_grid_switch`) is
  unchanged. QS-349 only reorders battery-restore ahead of load shedding
  *within* `async_set_off_grid_mode` and moves the off-grid broadcast to
  a background task — the gate arithmetic and the confirmed-command
  contract above are untouched (see
  [off-grid-mode.md](off-grid-mode.md)). (Review-fix #03 T12 was a
  comment-only fix here — no behaviour change.)

- `_state_lock`, `_loads_lock` — `asyncio.Lock` guards.
- Public registry accessors — `get_car_by_name(name)`,
  `get_person_by_name(name)`, `get_heat_pumps()`. Callers outside
  `QSHome` should prefer these over reaching into the private
  `_cars` / `_persons` / `_heat_pumps` lists. Accessors return
  snapshot copies so external code cannot mutate the home's
  registry; the canonical mutation surface stays `add_device` /
  `remove_device`.

## Lifecycle

```text
QSDataHandler.async_setup_entry()
  → creates QSHome
  → registers async_track_time_interval for the 3 cycles
  → QSHome.async_init()
  → cycles start firing

per cycle:
  acquire lock → do work → release lock
```

## Common mistakes

- Adding a fourth cycle. Three is the design contract — anything
  that needs more frequent updates should hook into state polling.
- Sharing state between cycles without a lock. The locks are per-
  cycle; cross-cycle shared mutable state is a footgun.
- Blocking inside a cycle (sync I/O, long compute). All work must
  be async or routed through `hass.async_add_executor_job()`.
- Putting relaunch/backoff logic back into `check_loads_commands`. It
  would be untestable without Home Assistant and invisible to
  `QSBattery`; keep it in `AbstractDevice` (QS-304).
- Testing `check_loads_commands` or `update_loads` with a `MagicMock`
  load. The per-load `except` swallows the resulting `TypeError`, so
  the test passes while exercising nothing — use
  `tests.factories.attach_minimal_load_to_home`.
- Hard-coding the cycle intervals — they live in `const.py`.

## Dashboard sections — init-time auto-include

`QSHome.__init__` deterministically builds `self.dashboard_sections`
on every load:

1. Read every `CONF_DASHBOARD_SECTION_NAME_<i>` /
   `CONF_DASHBOARD_SECTION_ICON_<i>` slot from `config_entry.data`
   into an in-memory list. Slot names go through
   `extract_name_and_index_from_dashboard_section_option` so the
   `"#N - <name>"` prefix is stripped consistently (no substring
   heuristic, no mis-strip on section names containing `" - "`).
2. **Auto-include**: walk `DASHBOARD_DEFAULT_SECTIONS` (the bundled
   defaults — `cars`, `climates`, `pools`, `water_boilers`,
   `radiators`, `others`, `settings`); for each entry missing from
   the list AND not listed in `CONF_DASHBOARD_SECTIONS_USER_REMOVED`,
   append it. Runtime-only — `config_entry.data` is NOT modified, so
   the user's persisted slot layout stays user-owned.
3. Run `_normalize_dashboard_sections_order` so bundled defaults
   appear in canonical const order regardless of the persisted slot
   ordering. Custom user sections (names not in
   `DASHBOARD_DEFAULT_SECTIONS_DICT`) are preserved at the tail in
   their original relative order.

This replaces the pre-QS-195 `_maybe_migrate_missing_default_section`
per-device mechanism. Why the swap:

- The previous approach mutated `dashboard_sections` lazily as each
  device was added, which created in-memory-vs-persisted divergence
  AND a per-device timing dependency on the home being constructed
  first. Silent early-returns (5+ different guards) could prevent
  the migration from firing under conditions that were hard to
  diagnose.
- The init-time approach runs once, deterministically, before any
  device is added. The dashboard YAML, the home options form, and
  every device's section dropdown read the same `home.dashboard_sections`
  list, so all three surfaces are always consistent.

Users still have an opt-out: list a section name in
`CONF_DASHBOARD_SECTIONS_USER_REMOVED` on the home config entry and
the init-time auto-include skips it (no UI for this — it's a
power-user knob for the rare case of deliberately removing a bundled
default).

The complementary tier-1 diagnostic lives in
`home_model/load.py:dashboard_section`: if a device's requested
section can't be resolved (e.g. a typo, a now-removed custom
section), a single `_LOGGER.warning` surfaces the device and the
unresolved section so the issue can be diagnosed from HA logs.

## See also

- [dynamic-group-tree.md](dynamic-group-tree.md) — the topology
  `QSHome` roots.
- [off-grid-mode.md](off-grid-mode.md) — the `OFF_GRID` path.
- [notification-routing.md](notification-routing.md) — who gets
  notified about what.
- [solver.md](solver.md) — runs inside the load management cycle.
- [config-and-setup-flow.md](config-and-setup-flow.md) — how
  `QSDataHandler` brings `QSHome` to life.
- [../principles/event-driven-with-fallback.md](../principles/event-driven-with-fallback.md)
  — the 5-minute fallback timer logic.

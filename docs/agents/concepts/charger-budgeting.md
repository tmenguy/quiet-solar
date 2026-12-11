---
title: Charger Dynamic Budgeting
slug: charger-budgeting
kind: concept
covers:
  - custom_components/quiet_solar/ha_model/charger.py
last_verified: 2026-12-11
---

# Charger Dynamic Budgeting — the tactical layer

## TL;DR

`ha_model/charger.py` is **trust-critical**: it's where the solver's
strategic plan meets physical reality. The charger budgeting layer
operates in 45-second adaptation windows (`CHARGER_ADAPTATION_WINDOW_S`),
manages per-phase amp distribution across multiple chargers on the
same circuit, and **can override the solver** when amp budgets
conflict. Phase switching (1P↔3P), staged transitions, and dampening
(real-power measurement) all live here. A bug in the solver makes a
bad plan; a bug here trips a breaker.

**Log levels (QS-306).** The QS-306-touched per-cycle status lines in this
file are now DEBUG, or emitted at INFO only on change (or after 900 s);
**other INFO sites in this file are unchanged** — notably the start/stop
keepers and the `budgeting_algorithm_minimize_diffs` lines, which were
deliberately left out of scope. Behavior is unchanged: only log levels and
log frequency moved.

The available-power line compares against a 100 W deadband, with three
deliberate exceptions: a sign flip (export ↔ import) logs **when either side
is at least the deadband** — the floor matters, because an unbounded flip term
makes near-zero dither log every cycle — and a stuck-at-`NaN` or
stuck-at-`inf` sensor counts as *unchanged*, so a broken sensor cannot
re-inflate the log to the full cycle rate. `detach_car()` does **not** touch the
log-on-change state (QS-342 review #03 / D2): it sits on the churn path itself, so
wiping there dropped the key on every allocation change and made the throttle a
no-op in production — and it is redundant, because every key is either
car-qualified or carries the car name as its value. A disabled charger's
group-level key is still evicted so a re-enable is always announced. `QSChargerGeneric` extends
`_has_state_to_reset()` (see [load-base.md](load-base.md)) because its reset
override destroys the user-initiated `do_force_next_charge` /
`do_next_charge_time` flags.

## When you need this concept

- Implementing or modifying any charger behaviour
  (`QSChargerGeneric`, `QSChargerOCPP`, `QSChargerWallbox`).
- Touching the dynamic-group budgeting tree (see
  [dynamic-group-tree.md](dynamic-group-tree.md)).
- Working on phase switching, dampening, or adaptation-window logic.
- Anything that could affect physical safety — circuit limits,
  breaker margins, max amp per phase.

## Core idea

The budgeting algorithm (`budgeting_algorithm_minimize_diffs`):

1. **Priority check**: if the highest-priority charger isn't charging
   but a lower one is, trigger a reset allocation.
2. **Prepare budgets**: either keep current amps (minimise
   transitions) or reset to minimum (rebalance). A reset also budgets
   the minimum phase count. `apply_budgets` does not apply that count to
   a charger that stays stopped (QS-448): it draws nothing, and switching
   a stopped car from 3 phases to 1 would block the group during the
   switch, then hold it on one phase for the 30-min
   `TIME_OK_BETWEEN_CHANGING_CHARGER_PHASES` spacing. A charger that starts
   or is stopped still gets its budgeted phase count.
3. **Shave mandatory**: if the minimum amps still exceed the group
   limit, stop the lowest-score chargers first.
4. **Shave current**: try phase switching (1P→3P) for lower-score
   chargers before reducing amps.
5. **Smart allocation loop**: iteratively adjust each charger's
   budget toward the power target while respecting all constraints.
   Two rules apply to increases only, and never stop a running car on a
   normal pass (QS-448):
   - **Battery reservation in a mixed group**: while the battery asks for
     charge (`battery_asked_charge > 0`), an after-battery charger may
     only start or grow on the surplus beyond that ask. Before-battery
     chargers keep the full budget. On a normal pass a running
     after-battery charger is not shrunk to give the battery its share;
     a reset does shrink it, down to 0 A when the surplus beyond the ask
     does not cover its minimum, because it rebuilds budgets through the
     increase branch.
   - **Start block while the bump car is locked off**: an after-battery
     car that is really not charging may not start while a higher-score
     bump car is in its OFF→ON lockout (`possible_amps == [0]`), or it
     would hold its own lockout against the bump car. This has no battery
     or group condition, and it needs the bump car to stay listed (see the
     cooldown step in the lifecycle below).

Then `apply_budget_strategy()`:

- For large changes, **stage** across two cycles: phase 1 reduces
  decreasing chargers (frees up amps), phase 2 increases other
  chargers next cycle (already validated safe).
- `remaining_budget_to_apply` persists between cycles to complete
  phase 2.

## Key types / structures

- `QSChargerGeneric` — base class. Power ramping, phase switching,
  budgeting state machine.
- `QSChargerOCPP` — OCPP variant. Adds transaction handling.
- `QSChargerWallbox` — Wallbox variant. Maps vendor status enums.
- `QSChargerGroup` — aggregates chargers on the same circuit.
- `QSChargerStatus` — per-charger state (amps, phases, real power,
  adaptation state).
- `charge_score` — per-charger priority. Higher = wins budget
  conflicts first. It has a +1 000 000 command-forced tier for chargers
  that cannot go below a minimum because of their command. A green charger
  that only cannot stop yet because of its ON→OFF hysteresis is **not**
  command-forced and ranks by its real priority; the one exception is a
  green consign with battery discharge, which keeps the tier even while
  locked (QS-448). "Forced" has the same meaning in the non-converging
  members section below.
- **before battery / after battery** — `QSChargerStatus.is_before_battery`,
  from `compute_is_before_battery`. A before-battery charger may use the
  power the solver planned for the battery. An after-battery charger may
  not. After battery does not mean lower priority: a before-battery
  constraint on `GREEN_CAP` counts as after battery, so a mandatory car can
  be after battery and still outrank a bump car.
- **mixed group** — a budgeting list holding at least one before-battery
  charger. The group's budget is then the full surplus, battery share
  included (`all_after is False`), even if that charger is stopped and
  locked. Only an all-after list has the ask subtracted from its budget.
- `CHARGER_ADAPTATION_WINDOW_S = 45` — stability requirement before
  rebalancing.
- `CHARGER_STATE_REFRESH_INTERVAL_S = 14` — state-polling cadence.

### Car↔charger allocation tie-break (QS-342)

`QSChargerGeneric.get_best_car` runs a greedy per-charger allocation over
all plugged chargers: each charger scores every car (`get_car_score`) and
the loop repeatedly assigns the best remaining (charger, car) pair. Two
QS-342 facts to internalise:

- **Score tiers (QS-416, option C).** `get_car_score` stacks five
  non-overlapping tiers, most significant first: **proximity** (car GPS
  ≤ `CAR_CHARGER_PROXIMITY_RADIUS_M` = 10 m) → **plug sensor**
  (`plug_bump`: 5 for a real `on`, 2 for the instant-check fallback, else 1
  as a *replacement* bonus when ≤ `CAR_CHARGER_PLUG_PROXY_RADIUS_M` = 3 m —
  never added to an `on`) → **`sync_ok`** (car and charger plugged within
  20 min of each other, sensor `on` only) → **fine distance** (`dist_bump`)
  → **fine sync** (`plug_time_bump`, +1 for an incumbent attached > 20 min;
  that +1 never counts as `sync_ok`). Each sub-score stays strictly below
  its span (`CAR_SCORE_*_SPAN`), so a weaker tier can never outweigh a
  stronger one: a car `on` within 10 m beats a car `off` at ≤ 3 m, and a
  plug-synced car beats a closer unsynced one. The manual selection scores
  `CAR_SCORE_MAX`, above any computed score.
- **Exact score ties are a NORMAL operating case.** The distance bump is
  quantised in **0.5 m buckets** over 50 m (deliberate — car GPS jitters by
  metres; finer resolution would make the allocation flap with noise).
  Cars sleeping in their usual spots between two wallboxes have the same
  higher tiers and tie *every night*. Never "fix" a tie by sharpening the
  distance resolution.
- **Ties are resolved by a deterministic cascade**, evaluated over ALL
  (charger, car) pairs at the max remaining score (not just each charger's
  list head): **regret → stickiness → stable (charger name, car name)
  order**. Regret = the pair's score minus the car's best score on any
  *other unassigned* charger (no alternative → 0, i.e. regret = own score);
  it is recomputed at every greedy iteration, skipping already-assigned
  chargers (their score lists are stale by design). Stickiness prefers the
  charger the car is currently attached to, so symmetric steady states
  don't swap-flap. The stable order assumes **unique device names**
  (enforced de facto by HA config-entry titles).

**Steal semantics:** an attached car is displaced *only* by a strictly
higher score, or by an **equal score with strictly higher regret** — the
latter is required so a crossed pairing (leftover of the pre-fix
ping-pong) recovers to the regret-consistent allocation. Any attachment
state matching a regret-consistent allocation is a fixed point. The
attached car's score is its **floor** (below), so a challenger must beat
the incumbent's *best moment since attach*, not its current reading.

**Attached-car floor (QS-416 — replaces the 1-hour lock).** The attached
car never scores below its best computed score since its attach
(`_attached_car_best_score`, cleared by `detach_car` — every unplug, car
change, user car selection and clean-and-reset). It applies even when the
computed score is 0 (car API asleep at night), never to the manual
selection, the invited-car `-1` path, or a car scored on another charger.
There is no absolute lock any more: a wrong car attached for hours is
displaced as soon as a strictly better proof shows up. The floor is
**persisted** with the charger (`STORAGE_KEY_ATTACHED_CAR_BEST_SCORE_*`:
car name, floor, `saved_at`, the car's plug reading at the save), moved to
the boot slot by `device_post_home_init`, and restored by the first
`attach_car` of the **same** car inside the boot window (120 s, like
`_boot_car`) — unless an **`on` → `off` transition** of the car plug
sensor is seen since `saved_at` (positive proof of an unplug during the
shutdown, `_car_unplugged_since`: a valid `off` at/after `saved_at` whose
previous valid reading — the saved reading when known, else the last
valid sample before `saved_at` — is `on`). A bare `off` proves nothing:
the boot poll re-stamps a sensor stuck at `off` with the boot time.
`unavailable` / `unknown` holes do not block; a `saved_at` in the future
of the attach — clock behind — refuses too. Only the **live** floor of the attached car is ever saved,
stamped with the save `time` (`update_to_be_saved_extra_device_info(data,
time)`); a pending restored value is never re-written — it lives in memory
until the matching attach, so saves before that attach do not lose it, but
a 2nd restart inside the boot window does (accepted risk). The same
positive-proof check (`_car_unplugged_since`) guards a persisted **user
car pin** on the car attached to that charger during the boot window
(`STORAGE_KEY_USER_PIN_SAVED_AT` / `STORAGE_KEY_USER_PIN_PLUG_STATE`, only
stamped for an attached pin — a pre-selection arms no guard,
`_lift_boot_user_pin_if_car_unplugged` at the top of `_compute_best_car`
and of the unplugged branch of `check_load_activity_and_constraints`, for
a charger unplugged at boot; see `user-override.md`). `_compute_best_car` skips a car pinned on an
enabled, inactive charger that still holds it, and never takes such a car
as its boot car.

**Known limitations:**

- *Plug-time correlation is dead after an HA restart for plug sessions
  already active before the restart*: car plug probes are
  recorder-bootstrapped (3 days) but the charger's synthetic
  `is_there_a_car_plugged` probe is in-memory-only since restart, so for a
  pre-restart session the compared durations never realign and
  `plug_time_bump` is structurally 0 exactly when it is needed. A session
  that starts *after* the restart has both clocks aligned and is
  unaffected. Follow-up:
  <https://github.com/tmenguy/quiet-solar/issues/344>.
- *Residual failure mode — unhysteresised quantisation edges.* (1) The
  0.5 m `dist_bump` bucket edge: a car GPS-jittering across it produces
  alternating **strict-score** winners that no tie-break sees; since
  QS-416 it only decides between cars with the same proximity, plug and
  `sync_ok` tiers. (2) The ≤ 3 m edge now only decides *eligibility* of a
  car whose sensor is not `on` (replacement plug bonus). (3) The new 10 m
  proximity edge flips the top tier for a challenger whose GPS oscillates
  around 10 m; for the incumbent the floor absorbs it. Steal-margin
  hysteresis stays out of scope until observed in the field.

`get_car_score` logs its decomposition at INFO-on-change keyed on the
quantised tuple `(proximity_bump, plug_bump, sync_ok, plug_time_bump,
dist_bump, floored)` only (the raw pre-floor score rides along as payload) — a
deliberate INFO exception to the QS-306 volume rules, because this line is
what makes allocation incidents diagnosable without a recorder-DB
forensic session.

**How the throttle works** (`LogOnChangeMixin.log_info_on_change`).
Per key the helper remembers the recently-*observed* values (each flagged
with whether it was actually shown) and emits a value the first time it is
seen, suppressing it while it is still remembered (`_RELOG_UNCHANGED_AFTER_S`, 900 s, which doubles as the
per-value TTL). On top of that each key carries a budget of
`_LOG_VALUES_PER_WINDOW` (4) emissions per window; further distinct values
are counted and disclosed as a single
`[+n further change(s) not shown in the last 900s]` line when the window
rolls. Both halves are load-bearing:

- **Dedup by value** kills oscillation. An A→B→A flap across a
  quantisation edge emits A once and B once per window and then goes
  quiet, so volume is `O(distinct states per window)` rather than
  `O(transitions)`.
- **The per-key budget** kills drift, which dedup cannot touch: a value
  creeping by one quantum per cycle (GPS drifting 0.55 m per ~7 s cycle)
  is a *new* value every cycle, so dedup alone satisfies "not the same
  stuff over and over" literally while leaving volume effectively
  unbounded. Capping the remembered-value map bounds memory, not volume.

**Volume bound.** Per key: **≤ budget + 1 lines per 900 s**, and this is
*data-independent* — oscillation, monotone drift and a held-constant value
all behave the same. Allocation keys use the default budget of 4 (so 5
lines per 900 s, ≈ 0.33/min); the two **telemetry** sites —
`dyn_handle`'s available-power line and the SoC callback — use
`_LOG_TELEMETRY_VALUES_PER_WINDOW` (12) instead. That exception is
deliberate (review #04 / B12+B13): the default budget assumes many distinct
values per window means churn, which is true for allocation keys and false
for telemetry, whose values advance during entirely normal operation (a
charging battery's Wh/%, a home crossing between import and export). With
the default those sites sat in permanent overflow during a normal charge
and dropped real operational events. Keys are `N·M`
(`get_car_score`) + `N` (the merged `get_best_car` winner line) + `N`
(`detach_from_other_charger`) + `2N` (`update_value_callback_soc`) +
`N + 1` (group), so the **aggregate** is ≤ `5·(N·M + 5N + 1)` per 900 s.
For N=3, M=4 that is ≤ 140 lines per 900 s ≈ 13 400/day worst case and
~2 400/day in steady state. The `2N` SoC term uses the telemetry budget, so the aggregate is
`5·(N·M + 3N + 1) + 13·2N`. Completeness holds for distinct states: only
budget *overflow* loses detail, and it is disclosed as a count.

The disclosure line is static text keyed by the throttle key — never the
caller's own message and arguments — and carries **both** the number of
distinct changes dropped and the number of dedup-suppressed repeats. That
repeat count preserves the incident's defining signal: without it a key
pinned at the 7 s cycle rate and one genuinely changing every few minutes
produce identical logs, and #342 was diagnosed from the volume being
visibly absurd.

Two caveats on "never silent":

- The disclosure is flushed by the **next call on the same key**. If a key
  goes quiet for good — charger unplugged, device disabled, car removed, HA
  restart — the final window's counts are lost. This is reachable on the
  incident path itself. Accepted rather than fixed: a flush hook would put
  logging concerns back into charger lifecycle control flow, and
  cross-session banking is what rounds #01–#03 proved unworkable.
- The window roll uses `abs()` on the elapsed time, so a caller alternating
  between two timestamps 900 s apart would roll the window every call and
  defeat the budget. Not reachable at any current call site (all pass a
  monotonically advancing `event_time`), but the "data-independent" claim
  assumes a sane clock.

`time` is normalised to UTC on entry, so a caller mixing naive and aware
datetimes under one key can neither raise nor escape the bound.

The log-on-change state deliberately **survives `detach_car()`**. There is
no session-boundary wipe, and none should be reintroduced: `detach_car()`
sits on the churn path itself (every change of the `get_best_car` value
routes through it), so wiping there dropped the key and made the throttle a
no-op in production. It is also redundant — every key is either
car-qualified (`get_car_score:{car}`) or carries the car name as its
*value* (`get_best_car`), so no key can name a stale car. The per-session
anchors are `update_power_steps`' attach line and the unplug WARNING.

A consequence (review #04 / C7): `_log_on_change_state` keys are now never
pruned, so renaming a car or charger orphans its old keys for the lifetime
of the process. Bounded by config churn — a handful of small tuples — so it
is recorded rather than fixed.

**Historical note (do not re-invent).** Review rounds #01–#03 of QS-342
each tried a *time floor* on changed values (`_CHANGED_RELOG_MIN_INTERVAL_S`,
60 s) plus a "banked suppressed-change" counter, and each round fixed the
previous round's defect while introducing the next. A time floor is
structurally incapable of completeness — any state whose whole lifetime
fits inside the window is unobservable — and the bank counted *calls*
rather than *states*, so it over-reported a held change, under-reported an
oscillation, and was destroyed outright by the `detach_car()` wipe. The
incident was never "changes happened too fast"; it was **the same value
repeated 17 791 times**, which is why the correct primitive is
de-duplication by value.

### Charge-origin tagging & `get_charge_type()` (QS-274)

Constraints carry their origin in `load_info[CONSTRAINT_ORIGINATOR_KEY]`
so the UI can distinguish *where* a charge target came from. Creation
sites stamp named constants from `const.py`:

- **manual finish time** → `CONSTRAINT_ORIGINATOR_MANUAL`
- **calendar/agenda** → `CONSTRAINT_ORIGINATOR_AGENDA` (value is exactly
  `"agenda"`, an invariant — persisted pre-QS-274 calendar constraints
  must still match)
- **person forecast** → `CONSTRAINT_ORIGINATOR_PERSON`, stamped
  *alongside* the existing `{"person": <name>}` matching key (do not
  drop that key — `_match_ct` cleanup relies on it)
- **force/override** → `CONSTRAINT_ORIGINATOR_USER_OVERRIDE` (pre-existing)

`QSChargerGeneric.get_charge_type(return_charge_errors=True)` returns
`(type, constraint)`:

- **as-fast branch:** `user_override` originator →
  `CAR_CHARGE_TYPE_MANUAL_AS_FAST_AS_POSSIBLE`, else
  `CAR_CHARGE_TYPE_AS_FAST_AS_POSSIBLE`.
- **deadline branch (precedence):** `"person"` key →
  `CAR_CHARGE_TYPE_PERSON_AUTOMATED` (person-first, keeps legacy
  `{"person": name}`-only constraints working); `elif` agenda originator
  → `CAR_CHARGE_TYPE_CALENDAR`; `else` → `CAR_CHARGE_TYPE_MANUAL`
  (untagged / `load_info=None`). The `ct.load_info and …` guard is
  mandatory to avoid `None.get(...)`.
- **`return_charge_errors=False`** skips the Faulted / No Power / Not
  Plugged short-circuits and returns the underlying type — used by the
  origin context line so a charger-error string never leaks into it.

`CAR_CHARGE_TYPE_SCHEDULE` was removed entirely; the unrelated
`WallboxChargerStatus.SCHEDULED` hardware status is a different concept
and is untouched. The `CONSTRAINT_ORIGINATOR_MANUAL/PERSON` stamps are
written for coherence/forward-compat — detection keys off the `"person"`
key and the `else`, so they are not read by `get_charge_type()` itself.

### A faulted charger leaves the solver and the budgeting group (QS-346)

`is_charger_faulted(time)` (membership of the unfiltered status in
`_unknown_state_vals` = `{STATE_UNKNOWN, STATE_UNAVAILABLE}` + the
per-type unknown values, e.g. OCPP `Faulted`/`Unavailable`) is the "a
human has to take care of it" predicate. While it holds, a charger is
removed from budgeting at **two** layers:

- **Strategic** — `QSChargerGeneric.is_load_active(time)` returns `False`
  (overriding the base "enabled and has constraints"), so the charger
  drops out of `active_loads` and the solver stops *updating* its
  constraint.
- **Tactical** — `QSChargerGroup.ensure_correct_state` skips a faulted
  charger in the same guard that skips a disabled one
  (`qs_enable_device is False or is_charger_faulted(time)`), so it never
  reaches `actionable_chargers` / `budgeting_algorithm_minimize_diffs`.

The **car and its constraint stay attached** — that is the only surface
that renders the fault red on the car card, and there is no charger
card. `is_load_active=False` only stops the solver touching the
constraint; nothing detaches. On recovery both layers revert and the
retained constraint resumes toward its target (no energy moved during
the fault, so resuming is correct — no stale-constraint handling).
"Stop commanding" needs no extra gate: with `is_load_active=False` the
loop issues `CMD_IDLE`, and on a faulted charger `check_charge_state`
returns `None`, so `_ensure_correct_state` lands in the *not charging /
don't want to charge → do nothing* branch — zero low-level commands.

**OCPP addition (QS-376).** `QSChargerOCPP.is_charger_faulted` also
returns `True` when `_is_charge_control_unavailable_while_plugged(time)`
holds: the raw HA state of the `charge_control` switch is `unavailable`
while the raw status is a plugged, **not-charging** value (`Preparing`,
`Finishing`, `EVConnected`, `Reserved` — a charging charger never leaves
the group). lbbrhzn/ocpp v0.12.0 holds that transaction-bound switch
unavailable when it cannot attribute a `StopTransaction`. In that case
the status itself is valid, so `check_charge_state` answers `False` (not
`None`); the `CMD_IDLE` probe (`probe_if_command_set`) sets the target to
`False`, and `_ensure_correct_state` again reaches the *do nothing*
branch. The QS-346 alert uses an OCPP-specific text
(`_charger_fault_message`, overridable per charger type).

### Non-converging members (QS-376, QS-381)

`QSChargerGroup.ensure_correct_state` returns no actionable charger as
soon as one member is not in its expected state. A charger whose start
never takes effect (retries exhausted, never reports enabled) used to
block the whole group forever. Three pieces now contain it:

- **Isolation (F1)** — `QSChargerGeneric.is_start_stuck(time)` = target
  `True`, `is_charge_enabled` not `True`, and
  `_expected_charge_state.can_launch()` `False`. Such a member is skipped
  (logged once under `start_stuck:<name>`) instead of returning `[]`, and
  its expected amps are accumulated into `_isolated_reserved_amps`.
  Every group current check goes through
  `_is_current_acceptable[_and_diff]`, which adds that reservation to
  both the new and the estimated amps, so the others are never given
  amps the isolated charger may still draw if its start lands late. The
  reservation only limits the growth of the others and never forces a
  member below its minimum: if the members' floor amps plus the
  reservation do not fit, `_do_prepare_and_shave_budgets` releases it
  for that cycle before anything is shaved. It only covers the
  charger-group budget: a non-charger load in the same dynamic group
  checks `is_delta_current_acceptable` directly.
  The *want to stop but still charging* direction keeps blocking the
  group (#386).
- **Re-arm through the group (F2)** — in the start branch of
  `_ensure_correct_state`, once `CHARGER_START_RETRY_REARM_S` (15 min)
  has passed since the last launch, the target goes back to `False` and
  is settled in the same call. The charger rejoins as an idle member; a
  new start comes only from `apply_budgets` (`set(True)` resets the retry
  counter). For green commands this waits for the usual 10 min off→on
  spacing. A forced command (consign / `CMD_ON` / price, and a green consign
  with battery discharge) never offers 0 A,
  so its next budget pass restarts it: ~20:20 rounds instead of ~30:20.
  In both cases ~5:20 of a round blocks the group (the launch window plus
  the adaptation window).
- **OCPP nudge (F4)** — `_on_charger_fault_cycle(time)` runs in
  `check_load_activity_and_constraints` right after the QS-346 machine
  (no-op by default). `QSChargerOCPP` sends a connector-less
  `ocpp.trigger_custom_message StatusNotification` while the charge
  control is held unavailable: on the first detection, then at most every
  `CHARGER_OCPP_STATUS_NUDGE_S` (5 min). The charger answers for every
  connector, which releases the OCPP hold.

The other checks of `_ensure_correct_state` that can keep a member not in its
expected state are bounded or contained too (QS-381):

- **Phase switch that never follows** — after 4 `set_charging_num_phases`
  launches plus their `STATE_CMD_TIME_BETWEEN_RETRY_S` retry delay (about
  3:16 on a 7 s cycle), the observed `current_num_phases` is adopted as the
  expected phase count (WARNING log) and the group is unblocked on the next
  cycle. Budgeting reads the expected phase count, so it then budgets from
  reality. The adoption restarts the 30 min
  `TIME_OK_BETWEEN_CHANGING_CHARGER_PHASES` spacing, which gates the phase
  offer of non-consign commands. Consign commands pick phases in
  `get_consign_amps_values` without that 30 min gate, so on a *real* reading they
  can ask for the switch again right away (#388); on a **phantom** reading the
  consign path no longer offers the other count either — it keeps `[current]` and
  clamps the amps to the current-phase steps (QS-381 fix #05), because a phantom
  switch can never succeed. If the switch finally flips *after* the adoption
  (tracked by `_phases_adopted_at`), the expected count follows the observed
  value instead of re-driving the switch back (which would register a spurious
  reboot). The follow window counts from the **original** adoption — a follow
  never refreshes `_phases_adopted_at` — so a flapping switch cannot hold the
  window open forever; past the 30 min window a flip takes the normal launch
  path (re-driven toward the still-expected count). A phantom reading (a missing,
  `unknown` or `unavailable` switch reads a hard-coded 3) is never *followed* —
  `_has_real_phase_reading()` gates only the **follow branch** (QS-381 fix #03) —
  but it still falls through to the normal launch / adoption path and is *adopted*
  once the launch retries run out, exactly like a real `off` reading. Adopting the
  phantom 3 is bounded and safe (it over-counts per-phase current, which is
  conservative), so a permanently unavailable switch no longer blocks the group
  forever. The **phase offer** is also gated on a real reading: `get_stable_dynamic_charge_status`
  offers `[1, 3]` only when `_has_real_phase_reading()` (QS-381 fix #04) — otherwise
  a dead switch would be asked for 1 phase again the moment the 30 min spacing
  expires, repeating the 4-launch adoption cycle every 30 min without end; it is
  offered only `[current]` instead. Chargers without a phase switch always have a
  real reading, so they are unaffected. Once the adoption window has expired,
  `_phases_adopted_at` is cleared in `_ensure_correct_state` so "an adoption is live"
  is literally true only inside the window; a D1 re-adoption inside a live window
  keeps the **original** stamp (it never re-opens the window, QS-381 fix #04). A
  genuine new budget phase request clears the adoption — the budget entry point is
  `set_expected_num_active_phases`, which drops `_phases_adopted_at` whenever the
  requested value actually changes — so a real switch is launched again.
  `apply_budgets` routes a phase count through that entry point only when the budget
  actually asks for a phase change, comparing the budgeted count against the **live**
  expected count (via the public `expected_num_active_phases` accessor, not the frozen
  snapshot — so a budget applied after the expected count changed underneath is never
  silently skipped), and a `check_charger_state` replay of a **stale** split-budget
  snapshot is dropped (`charger.is_phase_snapshot_stale(cs)`). Since QS-381 fix #05
  staleness is **TIME-based**, not value-based: while an adoption is live, a snapshot is
  stale only when its `snapshot_time` predates the latest *observation-side* phase change
  (`_phases_observed_change_at`, stamped on the D1 adoption, every follow in
  `_follow_observed_num_phases`, and the idle-path set while an adoption is live). This
  drops the genuinely stale replays (fix #03's
  follow-after-snapshot and fix #04's 3->1 split) but no longer drops a **fresh**
  post-adoption split budget — which is field-for-field identical to the stale one
  (current 3 / budget 1) yet must land, so an unrelated charger's amps increase in the
  same replay is not starved. `_is_phase_adoption_live(time)` is the single "adoption is
  live" predicate shared by the window-expiry clear, the follow gate, and the idle-path
  stamp.
- **Amps mismatch while charging** — keeps blocking the group, by design
  (circuit safety: the member may draw more than its budget). It is not
  silent: amps changes are never counted with `register_launch`, so the
  set-point is re-sent on every cycle and the block ends as soon as the
  charger follows. A set-point that stays below the budget (#387) and the stop
  direction (#386) are follow-ups.
- **Requested reboot that never happens** — `check_if_reboot_happened` is
  awaited, and the wait is bounded by `CHARGER_REBOOT_WAIT_TIMEOUT_S` (10 min)
  in both `_ensure_correct_state` and the `check_load_activity_and_constraints`
  guard (`_is_reboot_wait_expired` / `_give_up_reboot_wait`, WARNING log). No
  charger can arm a reboot wait today (no reboot button is configurable).
- **Start-stuck member behind one of those checks** — the group still calls
  its `ensure_correct_state` every cycle, so once the earlier check clears in
  bounded time, the F2 re-arm runs (QS-376 review EC9).

**Zero-power alert arms from the first start launch (QS-379).** The "no power
being delivered to the car" check (SOC callback) needs
`_expected_charge_state.last_ping_time_success`. `QSStateCmd.register_launch`
now sets it to the launch time when it is still `None`. Retries do not move it,
and the first `success()` overwrites it with the success time, so a confirmed
start is checked from its success as before. A start that never takes effect,
on any charger type, is checked ~10 min after its first launch, before the F2
re-arm. The household is notified once per stuck episode:
`possible_charge_error_start_time` survives the re-arm, and the car card keeps
showing `CAR_CHARGE_NO_POWER_ERROR` until a check sees power.

The episode is bounded so the latch cannot outlive the stuck start (QS-379
review-fix #01, corrected in #02). `_update_no_power_episode` tracks how long QS
has not wanted charge (`_expected_charge_state.value is not True`, a missing
command object counting as "not wanting"); once that exceeds
`CHARGER_NO_POWER_EPISODE_END_S` the latch is cleared, so the card recovers and a
genuinely new stuck start later in the same plug session notifies again. It runs
from **`check_load_activity_and_constraints`** — the real per-load path
`Home.update_loads_constraints` drives for every load regardless of
`is_load_active` or whether the SOC callback fires (review-fix #02 M1). That is
every load-management cycle *except* while the home is OFF / SENSORS_ONLY
(`update_loads_constraints` returns early) and *except* the boot / pending-reboot
early returns inside `check_load_activity_and_constraints`, so the episode clock is
frozen in those states rather than advancing (review-fix #03 N1). The earlier
placement in `ensure_correct_state` only ran while the constraint was unmet and
the load active, so once the constraint ended or was met the latch lived until
unplug, and one stuck group member starved the rest. A **faulted** charger does
not clear the latch on this path (a fault need not flip the target False); the
FAULTED card simply outranks NO_POWER for display in `get_charge_type`
(review-fix #03 N1).
The threshold is set **one re-check window above the off→on re-arm spacing**
(`TIME_OK_BETWEEN_CHANGING_CHARGER_STATE_FROM_OFF_TO_ON_S`): after a start-stuck
charger is re-armed through the group (`set(False)`), the soonest the group may
re-set `True` is that spacing, so the latch survives a normal F2 re-arm driven
cycle-by-cycle and is only dropped when the charger is left genuinely idle ("next
morning"). The end-of-episode clock is reset whenever a fresh latch is set and in
`reset()`, so a stale timestamp cannot clear a new latch on its first not-wanted
cycle (review-fix #02 S5). A genuine swap of one **real** car for a **different
real** car (`attach_car`, compared by car *name* so a config-reload refresh of the
same car is not a swap, and ignoring transitions to/from the per-charger default
generic car) clears the latch and re-arms the zero-power reference so the new car
gets its own window; pure allocation churn (detach/re-attach of the same car)
keeps it (review-fix #02 S4).

Fault recovery does not chase the QS-346 fault alert with a zero-power one
(QS-379 review-fix #01, tightened in #02). The SOC callback is gated off while a
charger is faulted (`is_load_active=False`), so `last_ping_time_success` freezes
and would be stale the instant the charger recovers. The fault state machine
records when a **real** fault last cleared (`_charger_fault_cleared_at`, only for
a fault that held at least `CHARGER_FAULT_NOTIFY_DEBOUNCE_S` — a sub-debounce
`unavailable`/`unknown` status blip no longer refreshes the grace, so a stuck
charger with a flaky status entity is still alerted on schedule, review-fix #02
S2). While the charger is in a real fault or a real fault cleared less than one
window ago, the zero-power check skips and re-arms the reference **to the recovery
time** (`max(last_ping_time_success, _charger_fault_cleared_at)`, review-fix #02
S3) — not to `now`, which could push the next check a whole F2 round later — so
the restarted charger's first real check lands exactly one full window after
recovery. A still-faulted charger gets no zero-power alert at all, because
`is_load_active=False` skips the SOC callback — only the QS-346 fault alert is
sent, so there is no double alert.

**Stopped-asking ≠ charged when the SOC is trusted and far below target
(QS-403).** `is_car_charged` used to force `result = target_charge` as soon as
`is_car_stopped_asking_current()` was True (`SuspendedEV` for 1200 s). A car
that stops drawing power because it is faulty, not full, then had its constraint
COMPLETED (SOC callback) or its person constraint removed
(`_person_constraint_ends_this_cycle`). The force is now skipped for a percent
target when a car is attached, its SOC sensor is not distrusted
(`is_soc_sensor_distrusted()`), it is not in SOC estimation mode (a
manual-override estimate is not sensor-backed), and `target - current_charge >
CHARGER_CHECK_REAL_POWER_MIN_SOC_DIFF_PERCENT`: the normal SOC evaluation
decides instead. A `None` charge (idle/off command in the SOC callback) is
judged on the raw SOC sensor (same 30 min unavailability tolerance as the
callback's sensor read), so the forced target cannot complete the constraint through that
path. The comparison is a strict `>`, unlike the zero-power check's `>=`, so
95 % for a 100 % target still counts as charged. Energy targets, a distrusted SOC,
estimation mode, and a missing car keep the legacy force. Known limit: the guard
trusts the sensor *status*, not the value's origin, so a calculus value fed in
place of the sensor is treated as trusted.
`_probe_and_enforce_stopped_charge_command_state` is unchanged: QS still stops
the charge, it just no longer claims the target is reached. The zero-power
notification now also suggests unplugging and re-plugging the car.

**The "zero power" fallback needs an offer of current (QS-538).**
`is_car_stopped_asking_current(time, for_duration=20 min)` asks the charger
status first ("car refuses": OCPP `SuspendedEV`, Wallbox `WAITING_FOR_CAR`) over
`for_duration`. Without a status (or without status history) it used to fall back
on "charge enabled + zero power over the window" — but `is_charge_enabled` ignores
`for_duration` without a status and reads the pause switch *now*: right after a
resume following a Quiet Solar pause it saw "switch on + zero average power" (the
pause) and concluded "the car stopped", for every target, which closed the
constraint and made the stop probe cut the charger again. The fallback is now
consulted only when `_is_charge_offered_for(time, for_duration)`: Quiet Solar has
offered current without interruption for the whole window. `_charge_offered_since`
is posed (if `None`) by `_ensure_correct_state`'s steady "charge allowed and
wanted" branch, whatever `probe_only` — a car that refuses from the start
(`SuspendedEV`, `WAITING_FOR_CAR`, switch on at 0 W) counts as allowed. It is
cleared by every change of `_expected_charge_state` (all go through
`_set_expected_charge_state`: the budget in both directions, the QS-376 re-arm,
the stop probe), by `_reset_state_machine()` / `reset()`, by the unplug block of
`check_load_activity_and_constraints` (outside `if self.car:`: a charger whose car
was taken elsewhere runs no `reset()`), and by the "not allowed but wanted"
branch when `is_charge_enabled is False` (not on a brief unknown `None`). A
charger-side outage interrupts it too (review F-006): the "unavailable" early
return of `ensure_correct_state`, the group skipping a disabled or faulted
charger, the wait for a requested reboot, and a charge state unknown for at least
`CHARGER_OFFER_MAX_UNKNOWN_STATE_S` (60 s, `const.py`) over consecutive reads.
`_track_unknown_charge_state` runs first in `_ensure_correct_state` — before the state
reset, reboot-wait and phase checks, since an outage can blank the phase switch too
— and a stretch of more than 60 s without any read restarts its clock, so two
separate short blips never add up.
Two
exceptions: the stop probe's cut **because the car stopped** keeps it
(`keep_offer=True`), since the SOC callback of the same cycle — possibly after
`stop_charge()`, whose switch stop is not blocking — must still see the stop; and
a car reattribution without unplug (`detach_car()` / `attach_car()`) keeps it
(D8: the tracker describes the charger; reattributions are frequent). The status
path never reads the tracker.

**End of a >= 100 % target in the running charge (QS-538).** A percent target of
100 % or more is capped at `min(current_charge, 99)` (the constraint is met only
at 99.5 %), so a 100 % reading alone never closes it. The SOC callback calls
`is_car_charged(..., strict_full_target=True)`; it closes on path 1 (stopped
asking for 20 min, with the QS-403 guard) or on the fast path
`_is_full_car_stopped_asking_current`: a car attached, a trusted reading (not
`is_soc_sensor_distrusted()`, not `is_in_soc_estimation_mode()`), a raw SOC
sensor at >= 100 % (`get_car_charge_percent_raw_sensor(time, tolerance_seconds=30
* 60)`, not `current_charge`, which the callback bounds by the calculus above
99 %) and `is_car_stopped_asking_current(time,
for_duration=CHARGER_CHECK_REAL_POWER_WINDOW_S) is True`, unless `current_charge`
is more than `CHARGER_CHECK_REAL_POWER_MIN_SOC_DIFF_PERCENT` below the target: the
QS-403 margin wins over a raw 100 % from the fast path's 10 min on, not only once the
guard itself runs on the 20 min path (the constraint then stays open, until its
deadline or the unplug when the car draws nothing). The trust test is `_trusted_soc_car`, shared with the guard; the
raw read uses `CHARGER_RAW_SOC_TOLERANCE_S` (30 min, `const.py`). Without a trusted
reading there is no fast path: only the 20 min path ends it. `result_calculus`
is out of the decision (the parameter is gone; the callback still computes and
logs it). The other callers keep their rules: the agenda removal
(`check_load_activity_and_constraints`) `>= 98 %` read and zero power for 10 min,
`_person_constraint_ends_this_cycle` its 1.2 % tolerance; only their path 1 sees
the offer-gated fallback. Known limit: an OCPP charger that, full,
stays in `Finishing` instead of `SuspendedEV` is no longer closed in the running
charge until its deadline or the unplug.

### The filler is artificial: tagged, rebuilt on any chain change (QS-431)

The best-effort chain the charger appends after the real constraints (filler /
solar priority, no deadline, `from_user=False`) is tagged
`{CONSTRAINT_ORIGINATOR_KEY: CONSTRAINT_ORIGINATOR_FILLER}`
(`QSChargerGeneric._is_filler_constraint`; an untagged, non-user, no-deadline
constraint persisted before the tag counts too). It starts where the real chain
ends, so it is only valid for that chain: `check_load_activity_and_constraints`
snapshots the real (non-filler) constraints at cycle start
(`_non_filler_constraints_signature`: shape only — load param, type, target, end;
no object identity) and,
when the cycle changed them (removed, pushed, retargeted, moved), drops every filler
(`_drop_filler_constraints`) right before the best-effort block, which rebuilds it
from the current chain. A kept filler kept a stale start (e.g. the target of a
removed person constraint), and `push_live_constraint`'s same-end carry-over could
then copy it into the rebuilt constraint and complete it at push (QS-431 incident:
bump while a person constraint was live → "COMPLETED 44 % best effort", car never
charged). A cycle whose real constraints keep their shape keeps the same filler
object (no churn; `stable_name` ignores the start) — including a cycle where the
agenda constraint is rebuilt with the live SOC as its start: a replaced
constraint of the same shape is no change. Known limits:
- changes made by `update_live_constraints` between cycles (ASAP promotion, a
  completed or removed constraint) happen outside the cycle's snapshot and are
  not detected — the filler keeps its start until a later cycle changes the
  chain;
- the end is part of the shape: a drift of the person `next_usage_time` moves
  the person constraint's end, so the filler is rebuilt on each such cycle (a
  debug log line, no notification — the end is a genuine input of the chain,
  so no time tolerance is applied);
- an *active* energy-target filler loses its accumulated `current_value` when
  it is rebuilt.

### Person-constraint precedence on a user-frozen car (QS-431)

`check_load_activity_and_constraints` suppresses the person constraint on a
user-frozen car (`QSCar.is_user_frozen()`): the person block's removal branch
runs (the filler rule above then rebuilds the chain from the real SOC). The #48
ASAP escape now retargets a person ASAP only when the car is frozen **and** has a
target marker; a boot-replayed marker no longer lowers it (met → silent drop →
re-push loop). The person block updates a live person constraint's target only
when the **rounded** % changes, with an asymmetric hysteresis: a rise always
rewrites (the rounded target is never below the rounded need — no met → ack →
re-push round trip; the raw target may sit up to just under 1 % on either side
within one rounded bucket, or less than 0.5 % above the need across a bucket
boundary), a fall needs the need to have moved by at least
0.5 % too. Sub-percent
drift does not change the notified state, and a need jittering around a .5
boundary flips it at most once per crossing.

### The plug-state rescue no longer needs a currently-attached car (QS-346)

`Faulted` ∈ `_unknown_state_vals`, so a faulted charger's own plug probe
answers `None` and the only compensating path is the car's own plug
sensor. Historically that path required `self.car` — but a
`qs_device_clean_and_reset` detaches the car, and with `self.car is None`
the rescue was disabled, trapping the charger in an absorbing "no car /
not plugged" state. `_last_attached_car` breaks the cycle:
`detach_car()` records the car it detaches (unconditionally, inside its
`self.car is not None` block), and `_check_plugged_val` consults it when
no car is attached — but **only while that car is not homed to another
charger** (`_last_attached_car.charger is None`), so a car re-homed to
charger B never makes charger A report itself plugged. A **physical
unplug clears the memory** (in the `is_not_plugged` branch of
`check_load_activity_and_constraints`, after the `if self.car:` block),
so a replug on a still-faulted charger does not re-attach on stale
memory — the charger correctly stops appearing available until its
status recovers.

The **fault alert reuses that same trust discriminator** (QS-346):
`_notify_charger_fault` names (and routes to the person of) a remembered
car **only while `_last_attached_car.charger is None`**, so charger A's
"unplug and replug" alert never blames a car that has since re-homed to
charger B — it falls back to the charger-only "please check the charger"
text instead. The two channels — the per-person charger override and the
household broadcast — are **failure-isolated** (each in its own
`try/except`): one raising can neither suppress the other nor block the
caller's `_charger_fault_notified` latch, so a transient notify error
cannot make the same episode re-alert every cycle.

## Lifecycle / sequence (one update cycle)

```text
All chargers stable for 45s? → dampening update (measure real power)
  ↓
Detect transitions (single charger change → record power delta)
  ↓
Budget reset opportunity? (20-min timeout or HP charger waiting)
  ↓
Fix D cooldown: skip chargers within 45s of their last amp change
  (only a real current change on a charging charger arms the 45-s cooldown;
  a charger stopped or being stopped never does, so it stays listed)
  ↓
budgeting_algorithm_minimize_diffs()
  → priority check → prepare budgets → shave mandatory → shave current
  → smart allocation loop (iterative, phase limits)
  ↓
apply_budget_strategy()
  IF large change: phase 1 (reduce first) → phase 2 (next cycle)
  ELSE: apply directly
```

## Common mistakes

- Changing budgeting logic without integration tests that simulate
  multi-charger rebalancing sequences over time. Unit tests on a
  single charger miss the trust-critical interactions.
- Bypassing the dynamic-group tree's recursive validation. A leaf
  charger can pass its local check while violating the parent
  group's circuit limit.
- Skipping the staged-transition split for "small" changes that
  turn out to overshoot per-phase limits in transient. Apply
  staging whenever the change crosses a phase boundary.
- Treating `charge_score` as a tiebreaker. It's the primary ranking
  for budget conflicts. It does not beat pass order though: on a normal
  pass, `allow_state_changes = [False, True]` lets a running car's +1 A win
  before any start, whatever the score, and only a reset overrides that.
- Expecting amps commands to run out of retries. Amps changes have no
  retry limit (`_expected_amperage` is never counted), by design: a
  set-point change does not wear the charger. Only on/off and
  phase-switch commands run out of retries.

## See also

- [dynamic-group-tree.md](dynamic-group-tree.md) — the topology
  budgeting walks.
- [solver.md](solver.md) — the strategic layer that produces the
  plan this layer may override.
- [../principles/strategic-tactical-control.md](../principles/strategic-tactical-control.md)
  — why the split exists.
- [../use-cases/magali-plugs-in-car.md](../use-cases/magali-plugs-in-car.md)
  — the magic-moment use case this layer enables.
- [car-soc-estimation.md](car-soc-estimation.md) — `constraint_update_value_callback_soc`
  is the **sole writer** of the car's float SOC accumulator (QS-243); while
  the car is estimating it bypasses the raw sensor and seeds the constraint
  from the effective estimate instead of a forced `0.0`. **QS-281** hoisted the
  `accumulate_soc_delta` call to exactly one per **percent** callback so the
  accumulator advances during a **healthy** charge too (return discarded on the
  non-estimating branch — the constraint value is byte-identical). The hoist is
  guarded on `is_target_percent`: the energy-mode callback never advances the
  SOC accumulator, so there is no phantom delta even if the
  `can_use_charge_percent_constraints()` ⇒ capacity coupling is ever loosened.
  It drives the
  accumulator through the car's public `soc_integration_cursor` /
  `accumulate_soc_delta` accessors (no underscore reach-in), and gates the
  zero-power hardware-fault check on `car.is_soc_sensor_distrusted()` (stale /
  no-sensor) — **not** on the broad estimation flag, so a manual override on a
  healthy car still gets fault detection. The estimate is reset on the
  genuine-plug-in branch (`do_full_reset`) and the unplug edge; a boot re-attach
  preserves it (reboot survival).

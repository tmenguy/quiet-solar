---
title: Person & trip prediction
slug: person-trip-prediction
kind: concept
covers:
  - custom_components/quiet_solar/ha_model/person.py
  - custom_components/quiet_solar/ha_model/car.py
last_verified: 2026-12-14
---

# Person, Car, and trip prediction

## TL;DR

`QSPerson` (`ha_model/person.py`) tracks presence and predicts trips
from GPS and historical mileage (a count-capped ring of the last 90
mileage records; boot-time recorder backfill is a separate 30-day
window). `QSCar`
(`ha_model/car.py`) tracks SOC, charger assignment, and a custom
power→amperage lookup table per car. The two together produce the
constraints behind the "Magali plugs in her car" magic moment: the
prediction-derived constraint targets a SOC that lets the car cover
tomorrow's predicted trips with margin.

## When you need this concept

- Modifying trip prediction, mileage estimation, or the retention /
  backfill windows.
- Adding a new car model with non-linear charging curves.
- Working on person-car allocation (which car belongs to which
  person).
- Touching SOC tracking or dampening on the car side.

## Core idea

**Person side**:

- GPS-based presence detection (home / away / commuting).
- Mileage history (count cap of 90 records via
  `MAX_PERSON_MILEAGE_HISTORICAL_DATA_RECORDS`, sensor-attribute restored;
  boot-time recorder backfill uses the separate
  `PERSON_HISTORY_BACKFILL_DAYS = 30` so a larger retention never
  inflates the per-day recorder queries) → **outlier-resistant**
  per-weekday guess → next-day prediction. The retention is a count cap,
  not an age cutoff: with gap days the ring may span more than 90
  calendar days.
- **Per-weekday guess** (`_get_best_week_day_guess`): walk the history
  most-recent-first, same weekday only, **skip outliers**, and take the
  **max mileage** and **earliest leave time** of the last
  `PERSON_MILEAGE_NUM_GOOD_SAMPLES = 2` non-outlier records. Outlier
  records contribute neither mileage nor leave time. A weekday whose
  records are all outliers (possible on a sparse bucket, under the home
  threshold) predicts nothing for that weekday (QS-565): a lone one-off
  long trip never becomes a mandatory charge.
- **Outlier detection** (`_is_mileage_outlier` / `_is_suspicious_mileage`):
  a record is *suspicious* when it exceeds its threshold. The **person
  threshold** applies when the leave-one-out bucket holds at least
  `PERSON_MILEAGE_MIN_SAMPLES_FOR_OUTLIER_DETECTION = 4` samples:
  `mileage > PERSON_MILEAGE_OUTLIER_FACTOR (2.0) ×` its **leave-one-out**
  `statistics.median` same-weekday baseline (interpolated median; the
  record under test is excluded by its day key) **and**
  `mileage > PERSON_MILEAGE_OUTLIER_MIN_KM (80 km)` (absolute floor —
  rejecting normal km for a low-mileage person under-charges, the worse
  failure mode). On a sparser bucket (3 samples or fewer: sparse /
  cold-start data) the **home threshold** applies instead (QS-565): each
  *other* person of the home holding at least
  `PERSON_MILEAGE_MIN_RECORDS_FOR_HOME_THRESHOLD = 5` records (all
  weekdays) gives `max(80 km, 2.0 × median of all their mileages)`; the
  home threshold is the **min** of these, and 80 km when no other person
  qualifies (or the person has no home). The person's own records never
  count in the home threshold, but they can raise it: a person holding at
  least 5 records in total uses `max(home threshold, max(80 km, 2.0 ×
  median of all their own mileages))`, so a regular long commute is not
  an outlier of its own history (QS-565 review). On a sparse bucket, a
  record above that threshold is still kept when it agrees, within
  `PERSON_MILEAGE_RECURRENCE_TOLERANCE` (20%), with another record of
  the bucket: a repeated trip is a habit, whatever its age (so the
  window rule of the rescue below only matters on dense buckets).
  Trade-off: two similar one-off long trips on the same weekday are
  kept. A new record drops every person's cached forecast (the home
  threshold reads it), and at boot the forecasts are computed once
  every person is restored (`QSHome.finish_setup`).
- **Live-pattern recurrence rescue**: a suspicious record is kept only
  when it is one of the **2 most recent** records of its weekday bucket
  and that last-2 pair is a *live pattern* — BOTH suspicious, mutually
  similar (`abs(older − newest) ≤ PERSON_MILEAGE_RECURRENCE_TOLERANCE
  (0.2) × max(older, newest)` — a **symmetric** denominator matching the
  "mutually similar" wording), within
  `PERSON_MILEAGE_RECURRENCE_WINDOW_DAYS = 21` days of each other
  (inclusive), **and** the pair's newest record itself within that same
  window of the prediction time (*now*). The recency-vs-now clause stops
  a dead habit — two similar long trips then that weekday goes
  driving-silent (no records are ever written for zero-mileage days) —
  from predicting stale ~400 km indefinitely; the prediction reverts to
  the non-outlier records once the pair ages past the window. This keeps
  a genuine weekly far commute while rejecting a one-off. A single normal
  day in the bucket breaks liveness and reverts the prediction
  immediately (minority regime).
- **Documented trade-offs**: the *first* occurrence of a new recurring
  long trip is rejected (bounded to one mispredicted week, until the
  second occurrence makes the pattern live); non-weekly / alternating /
  monthly cadences are rejected (calendar integration is the fix, a
  separate story); out-and-back weekend round trips cannot self-validate
  because corroboration is same-weekday only. In the **majority regime**
  (a habit that dominates the bucket) the leave-one-out median itself
  rises, the records stop being suspicious, and the prediction decays
  over a few weeks after the habit ends — the immediate-reversion
  guarantee applies to the minority regime only.

**Car side**:

- SOC tracking via HA entity (manufacturer-specific). The trip-prediction
  read goes through the unified effective-SOC accessor
  `get_car_charge_percent`, which returns an **estimate** (manual override or
  charged-energy interpolation) when the SOC API is failed / inaccurate /
  absent — see [car-soc-estimation.md](car-soc-estimation.md).
- Charger assignment: which charger this car is plugged into. A manual
  charger assignment is trusted over a wrongly-"away" tracker (the car is
  kept managed via inferred home/plug flags). The override is reconciled
  tri-state against the raw reads — affirmative positives drop it, an explicit
  contradiction holds it, and a transient `unavailable`/`None` read holds the
  current state (no flicker-drop, including across a SOC-stale recovery cycle) —
  but it is still bounded by the raw-tracker
  departure auto-reset ceiling (`CAR_NOT_HOME_AUTO_RESET_S`, 15 min), and a
  user Force-Not-Stale selection drops it immediately (live presence truth
  wins) — see the manual-trust ceiling note in
  [car-soc-estimation.md](car-soc-estimation.md).
- Person allocation: which person owns this car (drives prediction
  targeting). The daily notification for an *uncovered* car sets a
  **time-boxed system person hold** (`QSCar.hold_forecasted_person_until`) —
  not a user pin — that allocation honours (`get_pinned_person_name`) until
  the announced `predicted_leave_time`, then it expires. The hold is cleared
  on expiry, on conversion to a user pin (a genuine user tap), on a user
  person change, on unplug / reset, and when the held person is unauthorized
  (QS-353). Because it is *not* user-originated, the car freeze never promotes
  a system/person-derived target to user intent.
- Custom power → amperage table per car: different cars accept
  different voltage / phase combinations differently.

The two compose: `QSPerson.predict_next_trip()` returns a distance →
`QSCar.distance_to_kWh()` converts → constraint `target = current +
prediction_kWh + margin` is pushed for the car's charger.

## Key types / structures

- `QSPerson(HADeviceMixin, AbstractDevice)` — person tracking class.
- `QSCar(HADeviceMixin, AbstractLoad)` — car class. Inherits constraint
  surface from `AbstractLoad`.
- 90-record mileage ring (count cap, sensor-attribute restored;
  serialized payload stays under the recorder's 16 KB attribute limit —
  guarded by a permanent test).
- Custom power-to-amperage lookup table on `QSCar`.
- `QSCar.get_car_person_readable_forecast_mileage(for_small_standalone=True)`
  — raw forecast string (`"<Person>: <km>km <date>"`); backs the
  `qs_car_person_forecast` sensor. The default `for_small_standalone=True`
  keeps the compact widget date form (`HH:MM` / `%m-%d %H:%M`) for that
  sensor and all other direct callers; QS-278 added the parameter so the
  origin line can request the normal form. Unchanged by QS-274.
- `QSCar.get_car_charge_origin_readable_string()` (QS-274) — the
  origin-responsive context line backing the new `qs_car_charge_origin`
  sensor. Pure / sync-safe: reads
  `self.charger.get_charge_type(return_charge_errors=False)` and the live
  `current_forecasted_person`. QS-278: every date-bearing branch renders
  with the **normal** `get_readable_date_string` formatting —
  `today HH:MM` / `tomorrow HH:MM` / `%Y-%m-%d %H:%M` — not the compact
  `for_small_standalone` form. Returns `"Calendar · <date>"`,
  `"Manually set to <date>"`, or the two as-fast strings for those origins;
  for the person-automated, no-charger and any-other-type cases it
  delegates to `get_car_person_readable_forecast_mileage(for_small_standalone=False)`
  — i.e. the person line `"<Person>: <forecast>"` with the leave time in
  the same normal form (including `"<Person>: No forecast"` when there is no
  prediction) or `"No forecasted person"` when no person is attached. Every
  branch stays single-line; far-out (>~24h) targets/leave times render the
  full `%Y-%m-%d %H:%M` date on one line. This is the single source of
  truth for the car card's origin context row.

## Lifecycle

```text
GPS reading → presence state → trip detection
  ↓
Trip ended → distance recorded → mileage ring updated
  ↓
Daily notification (uncovered car) → system person hold set until the
  announced leave time (honoured by allocation, not user intent, QS-353)
  ↓
Next cycle: predict_next_trip() → distance_to_kWh()
  ↓
push_live_constraint(target_SOC, load_info={originator: "prediction"})
  ↓
Solver allocates → charger executes → SOC reaches target → constraint
  completes
  ↓
Person re-allocated away / covered / need met → person constraint removed
  → car's next-charge target restored to the user's choice, else the car
  default (QS-352). Also cleared on unplug while a person constraint is
  live; realigned before a force/timed session and on the same-cycle
  agenda constraint.
```

## Common mistakes

- Treating the mileage ring as authoritative for the first few days
  after install. Cold-start predictions are deliberately
  conservative.
- Hard-coding a power → amperage curve. Each car model has its own;
  the lookup table on `QSCar` is the single source of truth.
- Forgetting `load_info={originator: "prediction"}` on
  prediction-derived constraints. Without it, the user can't tell
  why the constraint exists.
- Confusing person-car allocation with car-charger assignment. They
  are independent: a person can own multiple cars; a car can be
  plugged into any charger.
- Pushing a person constraint on a **user-frozen car** (QS-431). Any
  genuine user action on a car (target %, solar bump, charge now, timed
  charge, clean constraints, picking the person or the charger on the
  car card) sets `user_frozen` in its user-originated store
  (`QSCar.is_user_frozen()`). A frozen car gets **no** automatic person
  constraint: `_person_constraint_ends_this_cycle` returns True, so a
  live non-ASAP person constraint is removed (the filler chained behind
  it is rebuilt from the real SOC — see charger-budgeting) and none is
  pushed.
  The person need is still **computed** — it keeps driving allocation
  and the "trip not covered" notifications. Explicit consequence:
  **pinning a person on a car disables that car's person-trip charging
  until unplug / reset** (or the pin is taken by another car). The
  freeze survives restarts. It ends at an unplug HA sees live, and at
  the reset button of the car card or of the charger card (both also drop the forecasted person, the
  system hold and the charge targets, and re-run the allocation). An HA restart replay, the QS-353 system
  hold and the charger-card car pick do **not** freeze. A person
  constraint already ASAP at freeze time runs to completion, retargeted
  to the user's target marker if any. **Documented limitation:** an
  unplug made while HA is down is not detected for the freeze (the
  QS-416 boot guard lifts only the car↔charger pins), so the car stays
  frozen until the next live unplug or a reset — accepted by the user,
  not to be fixed ("yes 1. : I don't care it will never really happen ,
  document it , it is very hard to properly fix, so don't fix it").
  **Documented limitations (review fix #05):** the live unplug ends the
  freeze only for the **attached** car — a frozen car detached from its
  charger first (charger-card "no car" pick, `CHANGE CONNECTED CAR`
  detach) stays frozen, with no automatic person constraint on its next
  session, until a car-card or charger-card reset (or the departure
  auto-reset, for a car with a tracker); and selecting the person already
  shown does not count as a user action (no change), so re-picking the
  forecasted person after a restart does not freeze — any other user
  action does. Accepted by the user, not to be fixed ("don't fix",
  2026-10-27).

## See also

- [constraints.md](constraints.md) — the prediction creates a
  constraint.
- [user-override.md](user-override.md) — what happens when the
  prediction is wrong.
- [notification-routing.md](notification-routing.md) — per-person
  notifications.
- [../use-cases/magali-plugs-in-car.md](../use-cases/magali-plugs-in-car.md)
  — end-to-end magic moment.
- [../personas/magali.md](../personas/magali.md) — the user behind
  the prediction.

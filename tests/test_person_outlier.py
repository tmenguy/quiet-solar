"""Outlier-resistant trip-prediction tests (QS-298).

These exercise ``QSPerson._is_mileage_outlier`` and the reworked
``QSPerson._get_best_week_day_guess`` directly by building
``historical_mileage_data`` tuples with full control over the weekday
buckets. Tuples are ``(day, mileage_km, leave_time, weekday)`` in local
time, date-ordered ascending — the same schema the ingestion path
produces.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timedelta
from unittest.mock import patch

import pytz
from homeassistant.core import HomeAssistant
from pytest_homeassistant.common import MockConfigEntry

from custom_components.quiet_solar.const import (
    CONF_PERSON_PERSON_ENTITY,
    DOMAIN,
    MAX_PERSON_MILEAGE_HISTORICAL_DATA_RECORDS,
    PERSON_MILEAGE_MIN_RECORDS_FOR_HOME_THRESHOLD,
    PERSON_MILEAGE_NUM_GOOD_SAMPLES,
    PERSON_MILEAGE_OUTLIER_FACTOR,
    PERSON_MILEAGE_OUTLIER_MIN_KM,
    PERSON_MILEAGE_RECURRENCE_WINDOW_DAYS,
)
from custom_components.quiet_solar.ha_model.home import QSHome
from custom_components.quiet_solar.ha_model.person import QSPerson

# Reference weekdays (2026-01-01 is a Thursday).
WED = datetime(2026, 1, 7, 12, 0, tzinfo=pytz.UTC)  # Wednesday
TUE = datetime(2026, 1, 6, 12, 0, tzinfo=pytz.UTC)  # Tuesday
FRI = datetime(2026, 1, 9, 12, 0, tzinfo=pytz.UTC)  # Friday
SUN = datetime(2026, 1, 11, 12, 0, tzinfo=pytz.UTC)  # Sunday


def _make_home(hass: HomeAssistant) -> QSHome:
    hass.data.setdefault(DOMAIN, {})
    config_entry = MockConfigEntry(domain=DOMAIN, data={"name": "Test Home"}, title="Test Home")
    return QSHome(hass=hass, config_entry=config_entry, name="Test Home")


def _make_person(hass: HomeAssistant, home: QSHome | None = None, name: str = "Test Person", **overrides) -> QSPerson:
    """Build a person; pass ``home`` to put several persons in the same home."""
    if home is None:
        home = _make_home(hass)
    slug = name.lower().replace(" ", "_")
    return QSPerson(
        hass=hass,
        home=home,
        config_entry=None,
        name=name,
        **{CONF_PERSON_PERSON_ENTITY: f"person.{slug}", **overrides},
    )


def _add_home_person(hass: HomeAssistant, home: QSHome, name: str, mileages: list[float]) -> QSPerson:
    """Add another person to ``home`` holding one record per mileage, on consecutive days.

    Their home threshold is ``max(80, 2.0 x median(mileages))`` once they hold
    at least 5 records.
    """
    person = _make_person(hass, home=home, name=name)
    base = datetime(2026, 9, 1, 7, 0, tzinfo=pytz.UTC)
    entries = []
    for i, km in enumerate(mileages):
        day = base + timedelta(days=i)
        entries.append((day, float(km), day.replace(hour=8), day.weekday()))
    _set_history(person, entries)
    home._persons.append(person)
    return person


def _record(day: datetime, km: float, leave_hour: int = 8, leave_minute: int = 0):
    """Build one record on ``day``."""
    leave = day.replace(hour=leave_hour, minute=leave_minute)
    return (day, float(km), leave, day.weekday())


def _entry(base: datetime, weeks: int, km: float, leave_hour: int = 8):
    """Build one same-weekday record ``weeks`` after ``base``."""
    day = base + timedelta(weeks=weeks)
    leave = day.replace(hour=leave_hour, minute=0)
    return (day, float(km), leave, day.weekday())


def _set_history(person: QSPerson, entries: list) -> None:
    person.historical_mileage_data = sorted(entries, key=lambda e: e[0])


def _recent_now(person: QSPerson, days_after: int = 1) -> datetime:
    """A prediction time just after the most recent stored record."""
    last = max(e[0] for e in person.historical_mileage_data)
    return last + timedelta(days=days_after)


def test_one_off_long_trip_rejected(hass: HomeAssistant) -> None:
    """AC 1: a single 400 km record among ~12 weeks of 30-60 km days is
    rejected; prediction is the max of the last 2 non-outlier records."""
    person = _make_person(hass)
    entries = [_entry(WED, w, 30 + (w % 2) * 30) for w in range(11)]  # 30 / 60 km
    entries.append(_entry(WED, 11, 400.0))  # one-off last week
    _set_history(person, entries)

    mileage, leave = person._get_best_week_day_guess(WED.weekday(), _recent_now(person))
    assert mileage is not None and mileage <= 60.0
    assert leave is not None


def test_live_recurring_weekly_long_trip_kept(hass: HomeAssistant) -> None:
    """AC 2 (minority regime): last 2 same-weekday records both ~400 km on
    consecutive weeks, within tolerance, with a normal-day majority → kept."""
    person = _make_person(hass)
    entries = [_entry(WED, w, 40.0) for w in range(6)]
    entries.append(_entry(WED, 6, 400.0))
    entries.append(_entry(WED, 7, 390.0))  # newest, within 20% of 400
    _set_history(person, entries)

    mileage, _leave = person._get_best_week_day_guess(WED.weekday(), _recent_now(person))
    assert mileage is not None and mileage >= 390.0


def test_pattern_stop_reverts_prediction_immediately(hass: HomeAssistant) -> None:
    """AC 2: a normal day landing after a live pattern reverts at once."""
    person = _make_person(hass)
    entries = [_entry(WED, w, 40.0) for w in range(6)]
    entries.append(_entry(WED, 6, 400.0))
    entries.append(_entry(WED, 7, 390.0))
    entries.append(_entry(WED, 8, 40.0))  # normal day breaks liveness
    _set_history(person, entries)

    mileage, _leave = person._get_best_week_day_guess(WED.weekday(), _recent_now(person))
    assert mileage is not None and mileage <= 60.0


def test_live_pattern_requires_recency_relative_to_now(hass: HomeAssistant) -> None:
    """S1: a live pair is only rescued while its newest record is within the
    recurrence window of *now* — a dead habit stops predicting."""
    person = _make_person(hass)
    entries = [_entry(WED, w, 40.0) for w in range(6)]
    entries.append(_entry(WED, 6, 400.0))
    entries.append(_entry(WED, 7, 390.0))
    _set_history(person, entries)
    newest_day = entries[-1][0]

    # (a) recent now → rescued
    mileage_recent, _ = person._get_best_week_day_guess(WED.weekday(), newest_day + timedelta(days=3))
    assert mileage_recent is not None and mileage_recent >= 390.0

    # (c) exactly at the window boundary → inclusive → still rescued
    mileage_boundary, _ = person._get_best_week_day_guess(
        WED.weekday(), newest_day + timedelta(days=PERSON_MILEAGE_RECURRENCE_WINDOW_DAYS)
    )
    assert mileage_boundary is not None and mileage_boundary >= 390.0

    # (b) one day past the window → stale → rejected, reverts to normal
    mileage_stale, _ = person._get_best_week_day_guess(
        WED.weekday(), newest_day + timedelta(days=PERSON_MILEAGE_RECURRENCE_WINDOW_DAYS + 1)
    )
    assert mileage_stale is not None and mileage_stale <= 60.0


def test_different_weekday_big_record_does_not_corroborate(hass: HomeAssistant) -> None:
    """AC 2: a big record on a different weekday never rescues an outlier."""
    person = _make_person(hass)
    entries = [_entry(WED, w, 40.0) for w in range(6)]
    entries.append(_entry(WED, 6, 400.0))  # one-off Wednesday
    # a big Tuesday record that must not corroborate the Wednesday one-off
    entries += [_entry(TUE, w, 40.0) for w in range(6)]
    entries.append(_entry(TUE, 6, 400.0))
    _set_history(person, entries)

    mileage, _leave = person._get_best_week_day_guess(WED.weekday(), _recent_now(person))
    assert mileage is not None and mileage <= 60.0


def test_out_and_back_weekend_trip_rejected(hass: HomeAssistant) -> None:
    """AC 3: a one-off ~200 km Friday-out / Sunday-back trip is rejected on
    both weekdays (different buckets cannot corroborate)."""
    person = _make_person(hass)
    entries = []
    for base in (FRI, SUN):
        entries += [_entry(base, w, 40.0) for w in range(6)]
        entries.append(_entry(base, 6, 200.0))
    _set_history(person, entries)
    now = _recent_now(person)

    fri_mileage, _ = person._get_best_week_day_guess(FRI.weekday(), now)
    sun_mileage, _ = person._get_best_week_day_guess(SUN.weekday(), now)
    assert fri_mileage is not None and fri_mileage <= 60.0
    assert sun_mileage is not None and sun_mileage <= 60.0


def test_absolute_floor_keeps_normal_trip_for_low_mileage_person(hass: HomeAssistant) -> None:
    """AC 4: a 40 km record for a ~10 km-median person is not an outlier."""
    person = _make_person(hass)
    entries = [_entry(WED, w, 10.0) for w in range(6)]
    entries.append(_entry(WED, 6, 40.0))  # 4x median but under the 80 km floor
    _set_history(person, entries)

    mileage, _leave = person._get_best_week_day_guess(WED.weekday(), _recent_now(person))
    assert mileage == 40.0


def test_sparse_weekday_bucket_uses_home_threshold(hass: HomeAssistant) -> None:
    """QS-565 AC-7: 3 leave-one-out samples → home threshold; exactly 4 → the
    person's leave-one-out median.

    Sparse: no other person in the home, so the home threshold is the 80 km
    floor: the 400 km record is an outlier, and its 05:00 departure is ignored.
    Dense: the person threshold applies, not the home threshold — a 150 km
    record over a 100 km median is kept (150 <= 2.0 x 100), although it is
    above the 80 km floor.
    """
    person = _make_person(hass)

    # 4 records total → LOO others for the 400 record = 3 → home threshold.
    sparse = [_entry(WED, w, 40.0, leave_hour=8) for w in range(3)] + [_entry(WED, 3, 400.0, leave_hour=5)]
    _set_history(person, sparse)
    mileage_sparse, leave_sparse = person._get_best_week_day_guess(WED.weekday(), _recent_now(person))
    assert mileage_sparse == 40.0
    assert leave_sparse is not None and leave_sparse.hour == 8

    # 5 records total → LOO others = 4 → person threshold → 400 rejected, and
    # its 05:00 leave time is ignored (falls back to the good 08:00 records).
    dense = [_entry(WED, w, 40.0, leave_hour=8) for w in range(4)] + [_entry(WED, 4, 400.0, leave_hour=5)]
    _set_history(person, dense)
    mileage_on, leave_on = person._get_best_week_day_guess(WED.weekday(), _recent_now(person))
    assert mileage_on == 40.0
    assert leave_on is not None and leave_on.hour == 8

    # Dense bucket, record above the home threshold but under the person one.
    dense_high = [_entry(WED, w, 100.0) for w in range(4)] + [_entry(WED, 4, 150.0)]
    _set_history(person, dense_high)
    target = dense_high[-1]
    assert person._is_suspicious_mileage(target, person.historical_mileage_data) is False
    mileage_high, _ = person._get_best_week_day_guess(WED.weekday(), _recent_now(person))
    assert mileage_high == 150.0


def test_median_interpolated_on_even_bucket(hass: HomeAssistant) -> None:
    """AC 5 / QS-565 AC-9: baseline uses statistics.median (interpolated) — on
    an even leave-one-out bucket [40,40,400,400] the baseline is 220, so the
    limit is 2.0 x 220 = 440: a 430 km record is NOT an outlier, a 441 km
    record is. A non-interpolated median (40 or 400) would classify at least
    one of them differently. Each target is tested in its own history."""
    person = _make_person(hass)
    others = [
        _entry(WED, 0, 40.0),
        _entry(WED, 1, 40.0),
        _entry(WED, 2, 400.0),
        _entry(WED, 3, 400.0),
    ]

    below = _entry(WED, 4, 430.0)
    _set_history(person, others + [below])
    assert person._is_mileage_outlier(below, person.historical_mileage_data, _recent_now(person)) is False

    above = _entry(WED, 4, 441.0)
    _set_history(person, others + [above])
    assert person._is_mileage_outlier(above, person.historical_mileage_data, _recent_now(person)) is True


def test_older_suspicious_record_never_rescued(hass: HomeAssistant) -> None:
    """Design §2 step 3 truth table: rescue only applies to the last 2 bucket
    records; an older suspicious record is always an outlier."""
    person = _make_person(hass)
    entries = [
        _entry(WED, 0, 40.0),
        _entry(WED, 1, 400.0),  # older big pair (consecutive + similar)
        _entry(WED, 2, 400.0),
        _entry(WED, 3, 40.0),
        _entry(WED, 4, 40.0),  # last 2 are normal
    ]
    _set_history(person, entries)

    older_big = entries[1]
    assert person._is_mileage_outlier(older_big, person.historical_mileage_data, _recent_now(person)) is True


def test_first_occurrence_rejected_pattern_live_after_second(hass: HomeAssistant) -> None:
    """AC 6: first occurrence of a new recurring trip rejected; second
    occurrence within 21 days makes the pattern live and kept."""
    person = _make_person(hass)
    normals = [_entry(WED, w, 40.0) for w in range(5)]

    _set_history(person, normals + [_entry(WED, 5, 400.0)])
    mileage_first, _ = person._get_best_week_day_guess(WED.weekday(), _recent_now(person))
    assert mileage_first is not None and mileage_first <= 60.0

    _set_history(person, normals + [_entry(WED, 5, 400.0), _entry(WED, 6, 400.0)])
    mileage_second, _ = person._get_best_week_day_guess(WED.weekday(), _recent_now(person))
    assert mileage_second == 400.0


def test_recurrence_tolerance_exceeded_rejects(hass: HomeAssistant) -> None:
    """AC 6: a 400/250 last-2 pair fails the similarity test → both rejected.

    Symmetric denominator: 150 > 0.2 * max(400, 250) = 80 → still rejected.
    """
    person = _make_person(hass)
    entries = [_entry(WED, w, 40.0) for w in range(5)]
    entries.append(_entry(WED, 5, 400.0))
    entries.append(_entry(WED, 6, 250.0))  # |400-250|=150 > 0.2*400=80
    _set_history(person, entries)

    mileage, _ = person._get_best_week_day_guess(WED.weekday(), _recent_now(person))
    assert mileage is not None and mileage <= 60.0


def test_recurrence_window_exceeded_rejects(hass: HomeAssistant) -> None:
    """AC 6: window is inclusive at exactly 21 days; 28 days apart rejects."""
    assert PERSON_MILEAGE_RECURRENCE_WINDOW_DAYS == 21
    person = _make_person(hass)
    normals = [_entry(WED, w, 40.0) for w in range(5)]

    # exactly 21 days apart (3 weeks) → inclusive → live pattern kept
    _set_history(person, normals + [_entry(WED, 5, 400.0), _entry(WED, 8, 400.0)])
    mileage_in, _ = person._get_best_week_day_guess(WED.weekday(), _recent_now(person))
    assert mileage_in == 400.0

    # 28 days apart (4 weeks) → outside window → rejected
    _set_history(person, normals + [_entry(WED, 5, 400.0), _entry(WED, 9, 400.0)])
    mileage_out, _ = person._get_best_week_day_guess(WED.weekday(), _recent_now(person))
    assert mileage_out is not None and mileage_out <= 60.0


def test_rescue_only_validates_last_two_records(hass: HomeAssistant) -> None:
    """N8 / N5: the live-pattern rescue validates exactly ``bucket[-2:]``.

    A third, distinct most-recent record must not change the rescue decision
    for the pair — the rescue only ever inspects the last two records, which
    is why it is coupled to ``PERSON_MILEAGE_NUM_GOOD_SAMPLES == 2`` (kept as a
    tripwire below). Here the live pair is rescued whether or not an older
    third big record precedes it, proving the third record is inert.
    """
    person = _make_person(hass)
    normals = [_entry(WED, w, 40.0) for w in range(5)]  # weeks 0-4
    live_pair = [_entry(WED, 6, 400.0), _entry(WED, 7, 390.0)]

    # Baseline: just normals + the live pair → rescued (~400 km kept).
    _set_history(person, normals + live_pair)
    now = _recent_now(person)
    baseline_pair = person._is_mileage_outlier(live_pair[-1], person.historical_mileage_data, now)
    assert baseline_pair is False
    assert person._get_best_week_day_guess(WED.weekday(), now)[0] >= 390.0

    # Add a distinct older big record BEFORE the pair (week 5): the newest
    # record's rescue decision is unchanged (rescue inspects only bucket[-2:]).
    with_third = normals + [_entry(WED, 5, 500.0)] + live_pair
    _set_history(person, with_third)
    now = _recent_now(person)
    assert person._is_mileage_outlier(live_pair[-1], person.historical_mileage_data, now) is False
    assert person._get_best_week_day_guess(WED.weekday(), now)[0] >= 390.0

    # Tripwire: the rescue's pair semantics are tied to this tunable.
    assert PERSON_MILEAGE_NUM_GOOD_SAMPLES == 2


def test_leave_time_ignores_outlier_records(hass: HomeAssistant) -> None:
    """AC 1 (leave-time half): an outlier contributes neither mileage nor
    leave time — the predicted leave time is the earliest of the good ones."""
    person = _make_person(hass)
    entries = [_entry(WED, w, 40.0, leave_hour=8 + (w % 2)) for w in range(6)]  # 08:00 / 09:00
    entries.append(_entry(WED, 6, 400.0, leave_hour=5))  # anomalous early departure
    _set_history(person, entries)

    mileage, leave = person._get_best_week_day_guess(WED.weekday(), _recent_now(person))
    assert mileage is not None and mileage <= 60.0
    assert leave is not None and leave.hour == 8  # never the 05:00 outlier


def test_add_to_mileage_history_rejects_non_finite_and_non_positive(hass: HomeAssistant) -> None:
    """N7: the single choke point drops NaN / inf / <= 0 mileage on both the
    live and restore paths, and detection still works on valid records."""
    person = _make_person(hass)
    day = datetime(2026, 1, 1, 6, 0, tzinfo=pytz.UTC)
    person.add_to_mileage_history(day, math.nan, day + timedelta(hours=8))
    person.add_to_mileage_history(day + timedelta(days=1), math.inf, day + timedelta(hours=8))
    person.add_to_mileage_history(day + timedelta(days=2), -5.0, day + timedelta(hours=8))
    person.add_to_mileage_history(day + timedelta(days=3), 0.0, day + timedelta(hours=8))
    assert person.historical_mileage_data == []

    # valid records still ingested and outlier detection still functions
    entries = [_entry(WED, w, 40.0) for w in range(5)] + [_entry(WED, 5, 400.0)]
    _set_history(person, entries)
    mileage, _ = person._get_best_week_day_guess(WED.weekday(), _recent_now(person))
    assert mileage == 40.0  # the one-off 400 is rejected


async def test_serialized_history_90_records_under_recorder_limit(hass: HomeAssistant) -> None:
    """AC 8 (char., permanent guard): the real serialized sensor payload for
    90 records stays under the recorder's 16 KB attribute limit."""
    person = _make_person(hass)
    day = datetime(2026, 1, 1, 6, 30, 15, tzinfo=pytz.UTC)
    for i in range(MAX_PERSON_MILEAGE_HISTORICAL_DATA_RECORDS):
        d = day + timedelta(days=i)
        person.add_to_mileage_history(d, 123.45, d + timedelta(hours=13, minutes=27))

    assert len(person.serializable_historical_data) == 90

    # Build the payload via the real serializer so the guard tracks any future
    # attribute added to the sensor surface.
    _state, attributes = person.get_person_mileage_serialized_prediction()
    await hass.async_block_till_done()
    assert len(attributes["historical_data"]) == 90
    payload = json.dumps(attributes)
    assert len(payload) < 16 * 1024


def test_restored_old_records_survive_when_initialized(hass: HomeAssistant) -> None:
    """AC 7 (restart half, char.): a serialize→restore round-trip preserves
    records older than the backfill window, reproduces the prediction, and the
    parsed instants are identical (offset preserved); an initialized person
    never triggers recompute."""
    person = _make_person(hass, person_authorized_cars=["Car A"])
    day = datetime(2026, 1, 1, 6, 0, tzinfo=pytz.UTC)
    for i in range(MAX_PERSON_MILEAGE_HISTORICAL_DATA_RECORDS):
        d = day + timedelta(days=i)
        person.add_to_mileage_history(d, 40.0 + (i % 3) * 5.0, d + timedelta(hours=8 + (i % 2)))

    serialized = list(person.serializable_historical_data)
    assert len(serialized) == 90
    now = _recent_now(person)
    original = person._get_best_week_day_guess(WED.weekday(), now)

    restored = _make_person(hass, person_authorized_cars=["Car A"])
    for e in serialized:
        # mirror device_post_home_init parsing (offset preserved)
        rec_day = datetime.fromisoformat(e["day"]).astimezone(tz=pytz.UTC)
        rec_leave = datetime.fromisoformat(e["leave_time"]).astimezone(tz=pytz.UTC)
        restored.add_to_mileage_history(rec_day, float(e["mileage"]), rec_leave)

    assert len(restored.historical_mileage_data) == len(person.historical_mileage_data)
    # instants preserved (aware equality compares the underlying instant)
    assert [e[0] for e in restored.historical_mileage_data] == [e[0] for e in person.historical_mileage_data]
    assert restored._get_best_week_day_guess(WED.weekday(), now) == original

    restored.has_been_initialized = True
    assert restored.should_recompute_history(datetime.now(tz=pytz.UTC)) is False


# --- QS-565: home threshold for sparse weekday buckets -----------------------

MON_2026_08_10 = datetime(2026, 8, 10, 6, 0, tzinfo=pytz.UTC)  # Monday
MON_2026_10_19 = datetime(2026, 10, 19, 6, 0, tzinfo=pytz.UTC)  # Monday
MON_2026_12_14_NOW = datetime(2026, 12, 14, 1, 0, tzinfo=pytz.UTC)  # Monday night


def test_sparse_person_one_off_long_trip_rejected_by_home_threshold(hass: HomeAssistant) -> None:
    """QS-565 AC-1 (Brice's case): a person with 3 records in total, whose
    Monday bucket is 24 km then a one-off 508 km trip, predicts 24 km on
    Monday — the other persons of the home set a 80 km home threshold."""
    home = _make_home(hass)
    _add_home_person(hass, home, "Arthur", [55.0, 58.0, 61.0, 64.0, 70.0, 75.0, 40.0])  # 2 x 61 = 122
    _add_home_person(hass, home, "Magali", [20.0, 30.0, 37.0, 40.0, 45.0])  # exactly 5 → 80
    _add_home_person(hass, home, "Thomas", [10.0, 20.0, 30.0, 40.0, 57.0, 60.0])  # 80
    brice = _make_person(hass, home=home, name="Brice")
    home._persons.append(brice)

    one_off = _record(MON_2026_10_19, 508.0, leave_hour=8, leave_minute=45)
    _set_history(
        brice,
        [
            _record(MON_2026_08_10, 24.0, leave_hour=8, leave_minute=45),
            one_off,
            _record(datetime(2026, 9, 2, 6, 0, tzinfo=pytz.UTC), 30.0),  # a Wednesday
        ],
    )

    mileage, leave = brice._get_best_week_day_guess(0, now=MON_2026_12_14_NOW)
    assert mileage == 24.0
    assert leave is not None and (leave.hour, leave.minute) == (8, 45)

    bucket = [e for e in brice.historical_mileage_data if e[3] == 0]
    assert brice._is_mileage_outlier(one_off, bucket, MON_2026_12_14_NOW) is True


def test_home_threshold_floor_without_qualifying_person(hass: HomeAssistant) -> None:
    """QS-565 AC-2: with no other person, or only persons holding 4 records
    (one under the bar), the home threshold is the 80 km floor."""
    person = _make_person(hass)
    bucket_90 = [_entry(WED, 0, 20.0), _entry(WED, 1, 90.0)]
    bucket_79 = [_entry(WED, 0, 20.0), _entry(WED, 1, 79.0)]

    # No other person in the home.
    assert person._is_suspicious_mileage(bucket_90[-1], bucket_90) is True
    assert person._is_suspicious_mileage(bucket_79[-1], bucket_79) is False

    # Other persons with exactly 4 records each: were they counted, the home
    # threshold would be 2.0 x 200 = 400 and the 90 km record would be kept.
    _add_home_person(hass, person.home, "Four A", [200.0] * 4)
    _add_home_person(hass, person.home, "Four B", [300.0] * 4)
    assert person._is_suspicious_mileage(bucket_90[-1], bucket_90) is True
    assert person._is_suspicious_mileage(bucket_79[-1], bucket_79) is False


def test_home_threshold_floor_without_home(hass: HomeAssistant) -> None:
    """QS-565 D5: a person with no home uses the 80 km floor."""
    person = _make_person(hass)
    person.home = None
    bucket = [_entry(WED, 0, 20.0), _entry(WED, 1, 90.0)]
    assert person._is_suspicious_mileage(bucket[-1], bucket) is True
    assert person._is_suspicious_mileage(bucket[0], bucket) is False


def test_home_threshold_is_min_of_other_persons_excluding_self(hass: HomeAssistant) -> None:
    """QS-565 AC-3: the home threshold is the min of the other persons'
    thresholds (160 and 120 km here, both above the floor), and the tested
    person's own records never count."""
    home = _make_home(hass)
    _add_home_person(hass, home, "High", [80.0] * 6)  # 2 x 80 = 160
    _add_home_person(hass, home, "Low", [60.0] * 5)  # exactly 5 records, 2 x 60 = 120
    person = _make_person(hass, home=home, name="Tested")
    home._persons.append(person)

    sparse_130 = [_entry(WED, 0, 130.0)]
    sparse_100 = [_entry(WED, 0, 100.0)]
    assert person._is_suspicious_mileage(sparse_130[0], sparse_130) is True  # min = 120, not 160
    assert person._is_suspicious_mileage(sparse_100[0], sparse_100) is False  # floor 80 < 100 <= 120

    # The tested person holds 5 records in total, all-weekday median 10 →
    # own threshold 80. Were it included, the min would be 80 and the 100 km
    # record would be suspicious.
    own = [_entry(TUE, w, 10.0) for w in range(4)] + [_entry(WED, 0, 100.0)]
    _set_history(person, own)
    assert len(person.historical_mileage_data) == 5  # the qualifying bar, exactly
    wed_bucket = [e for e in person.historical_mileage_data if e[3] == WED.weekday()]
    assert person._is_suspicious_mileage(wed_bucket[0], wed_bucket) is False


def test_agreeing_trips_kept_under_sparse_threshold(hass: HomeAssistant) -> None:
    """QS-565 AC-4 (D9): on a sparse bucket, two trips above the threshold
    that agree within the recurrence tolerance are kept whatever their age;
    a pair beyond the tolerance is dropped."""
    person = _make_person(hass)  # alone: threshold 80 km
    pair = [_entry(WED, 0, 300.0), _entry(WED, 1, 290.0)]
    _set_history(person, pair)
    newest_day = pair[-1][0]

    mileage, _ = person._get_best_week_day_guess(WED.weekday(), newest_day + timedelta(days=3))
    assert mileage == 300.0

    # Stale relative to now: still a repeated trip, still kept.
    stale_now = newest_day + timedelta(days=PERSON_MILEAGE_RECURRENCE_WINDOW_DAYS + 1)
    assert person._get_best_week_day_guess(WED.weekday(), stale_now)[0] == 300.0

    # Far apart from each other: kept too.
    far_pair = [_entry(WED, 0, 300.0), _entry(WED, 4, 290.0)]
    _set_history(person, far_pair)
    assert person._get_best_week_day_guess(WED.weekday(), _recent_now(person))[0] == 300.0

    # Beyond the 20% tolerance (|300 - 200| > 0.2 x 300): both outliers.
    split_pair = [_entry(WED, 0, 300.0), _entry(WED, 1, 200.0)]
    _set_history(person, split_pair)
    assert person._get_best_week_day_guess(WED.weekday(), _recent_now(person)) == (None, None)


def test_one_record_bucket_above_home_threshold_predicts_nothing(hass: HomeAssistant) -> None:
    """QS-565 AC-5 / D1: a lone suspicious record has no pair to rescue it:
    it is an outlier, and its weekday gets no prediction (no crash)."""
    person = _make_person(hass)
    lone = _entry(WED, 0, 300.0)
    _set_history(person, [lone])
    now = _recent_now(person)

    assert person._is_mileage_outlier(lone, person.historical_mileage_data, now) is True
    assert person._get_best_week_day_guess(WED.weekday(), now) == (None, None)


def test_outlier_constants() -> None:
    """QS-565 AC-6: the tuned outlier constants."""
    assert PERSON_MILEAGE_OUTLIER_FACTOR == 2.0
    assert PERSON_MILEAGE_OUTLIER_MIN_KM == 80.0
    assert PERSON_MILEAGE_MIN_RECORDS_FOR_HOME_THRESHOLD == 5


def test_sparse_bucket_own_threshold_keeps_habitual_long_commute(hass: HomeAssistant) -> None:
    """QS-565 review F-001: on a sparse bucket, a person holding at least 5
    records in total uses max(home threshold, own all-weekday threshold) —
    a regular 100 km commuter keeps the commute in a home whose threshold is
    the 80 km floor."""
    person = _make_person(hass)  # alone in the home: home threshold = 80 km
    mondays = [_entry(MON_2026_08_10, w, km) for w, km in enumerate([100.0, 100.0, 100.0, 20.0])]
    tuesday = _entry(MON_2026_08_10 + timedelta(days=1), 0, 100.0)

    # 5 records in total, all-weekday median 100 → own threshold 200 km.
    _set_history(person, mondays + [tuesday])
    mileage, _ = person._get_best_week_day_guess(0, _recent_now(person))
    assert mileage == 100.0  # last 2 Mondays are (100, 20)

    # A 100 then 130 km pair, beyond the rescue's 20% tolerance, is kept too.
    pair = [_entry(MON_2026_08_10, 0, 100.0), _entry(MON_2026_08_10, 1, 130.0)]
    others = [_entry(MON_2026_08_10 + timedelta(days=1), w, 100.0) for w in range(3)]
    _set_history(person, pair + others)
    mileage_pair, _ = person._get_best_week_day_guess(0, _recent_now(person))
    assert mileage_pair == 130.0


def test_sparse_bucket_own_threshold_needs_five_records(hass: HomeAssistant) -> None:
    """QS-565 review F-001: the person's own threshold applies from 5 records
    in total. A Monday [100, 20] (100 agrees with no other Monday) with
    100 km Tuesdays: with 4 records the 80 km floor flags the 100 km Monday,
    with 5 the own threshold (200 km) keeps it."""
    person = _make_person(hass)
    mondays = [_entry(MON_2026_08_10, 0, 100.0), _entry(MON_2026_08_10, 1, 20.0)]
    tuesdays = [_entry(MON_2026_08_10 + timedelta(days=1), w, 100.0) for w in range(3)]

    _set_history(person, mondays + tuesdays[:2])  # 4 records
    assert person._get_best_week_day_guess(0, _recent_now(person))[0] == 20.0

    _set_history(person, mondays + tuesdays)  # 5 records
    assert person._get_best_week_day_guess(0, _recent_now(person))[0] == 100.0


def test_sparse_bucket_keeps_minority_long_commute(hass: HomeAssistant) -> None:
    """QS-565 review F-015 (D9): a hybrid commuter (120 km Tue/Thu, 15 km the
    other days) keeps the commute on a sparse weekday: the 120 km trips agree
    with each other, though the own threshold stays at the 80 km floor."""
    person = _make_person(hass)
    tue = MON_2026_08_10 + timedelta(days=1)
    thu = MON_2026_08_10 + timedelta(days=3)
    entries = []
    for w in range(4):
        for offset in (0, 2, 4, 5):  # Mon, Wed, Fri, Sat
            entries.append(_entry(MON_2026_08_10 + timedelta(days=offset), w, 15.0))
        entries.append(_entry(thu, w, 120.0))
    entries += [_entry(tue, w, 120.0) for w in range(3)] + [_entry(tue, 3, 10.0)]  # last Tuesday short
    _set_history(person, entries)

    assert person._get_best_week_day_guess(tue.weekday(), _recent_now(person))[0] == 120.0
    stale_now = _recent_now(person, days_after=25)
    assert person._get_best_week_day_guess(thu.weekday(), stale_now)[0] == 120.0


def test_sparse_threshold_computed_once_per_guess(hass: HomeAssistant) -> None:
    """QS-565 review F-011: the sparse threshold depends on neither the record
    nor the bucket, so one weekday guess computes it once."""
    person = _make_person(hass)
    _set_history(person, [_entry(WED, w, km) for w, km in enumerate([20.0, 90.0, 30.0, 300.0])])
    with patch.object(QSPerson, "_sparse_mileage_threshold", autospec=True, return_value=80.0) as spy:
        person._get_best_week_day_guess(WED.weekday(), _recent_now(person))
    assert spy.call_count == 1

    # A dense bucket never needs it.
    _set_history(person, [_entry(WED, w, 40.0) for w in range(6)])
    with patch.object(QSPerson, "_sparse_mileage_threshold", autospec=True, return_value=80.0) as spy:
        person._get_best_week_day_guess(WED.weekday(), _recent_now(person))
    assert spy.call_count == 0


def test_new_record_invalidates_every_person_forecast(hass: HomeAssistant) -> None:
    """QS-565 review F-014: a new record changes the other persons' home
    threshold, so it drops every person's cached forecast, not only its own."""
    home = _make_home(hass)
    a = _add_home_person(hass, home, "A", [45.0] * 5)
    b = _add_home_person(hass, home, "B", [20.0])
    now = datetime(2026, 9, 20, 3, 55, tzinfo=pytz.UTC)
    a.update_person_forecast(now)
    b.update_person_forecast(now)
    assert b._last_request_prediction_time == now

    day = datetime(2026, 9, 20, 4, 0, tzinfo=pytz.UTC)
    a.add_to_mileage_history(day, 30.0, day + timedelta(hours=4))

    assert a._last_request_prediction_time is None
    assert b._last_request_prediction_time is None

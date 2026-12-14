import logging
import math
import statistics
from bisect import bisect_left
from datetime import datetime, timedelta
from datetime import time as dt_time
from operator import itemgetter
from typing import Any

import pytz
from homeassistant.const import STATE_UNAVAILABLE, STATE_UNKNOWN, Platform

from ..const import (
    CONF_MOBILE_APP,
    CONF_MOBILE_APP_URL,
    CONF_PERSON_AUTHORIZED_CARS,
    CONF_PERSON_NOTIFICATION_TIME,
    CONF_PERSON_PERSON_ENTITY,
    CONF_PERSON_PREFERRED_CAR,
    CONF_PERSON_TRACKER,
    DEVICE_STATUS_CHANGE_NOTIFY,
    MAX_PERSON_MILEAGE_HISTORICAL_DATA_RECORDS,
    PERSON_MILEAGE_MIN_RECORDS_FOR_HOME_THRESHOLD,
    PERSON_MILEAGE_MIN_SAMPLES_FOR_OUTLIER_DETECTION,
    PERSON_MILEAGE_NUM_GOOD_SAMPLES,
    PERSON_MILEAGE_OUTLIER_FACTOR,
    PERSON_MILEAGE_OUTLIER_MIN_KM,
    PERSON_MILEAGE_RECURRENCE_TOLERANCE,
    PERSON_MILEAGE_RECURRENCE_WINDOW_DAYS,
    PERSON_NO_FORECAST_STRING,
    PERSON_NOTIFY_REASON_CHANGED_CAR,
    PERSON_NOTIFY_REASON_DAILY_CHARGER_CONSTRAINTS,
    PERSON_NOTIFY_REASON_DAILY_REMINDER_FOR_CAR_NO_CHARGER,
    CONF_TYPE_NAME_QSPerson,
)
from ..ha_model.device import HADeviceMixin
from ..home_model.constraints import (
    LoadConstraint,
    MultiStepsPowerLoadConstraintChargePercent,
    get_readable_date_string,
)
from ..home_model.load import AbstractDevice
from .car import QSCar

_LOGGER = logging.getLogger(__name__)

FORECAST_AUTO_REFRESH_RATE_S = 30 * 60  # 1 hours


class QSPerson(HADeviceMixin, AbstractDevice):
    """
    Class to track a person's location, home status, and daily driving distance.
    This is used to predict charging needs for the next day.
    """

    conf_type_name = CONF_TYPE_NAME_QSPerson

    def __init__(self, **kwargs):
        self.person_entity_id = kwargs.pop(CONF_PERSON_PERSON_ENTITY, None)
        self.person_tracker_id = kwargs.pop(CONF_PERSON_TRACKER, None)

        # Extract authorized cars list, preferred car, and notification time from config
        self.authorized_cars = []
        self.preferred_car = None
        self.notification_time = None

        self.authorized_cars: list[str] = kwargs.pop(CONF_PERSON_AUTHORIZED_CARS, [])
        self.preferred_car: str | None = kwargs.pop(CONF_PERSON_PREFERRED_CAR, None)
        self.notification_time: str | None = kwargs.pop(CONF_PERSON_NOTIFICATION_TIME, None)
        self.notification_dt_time: dt_time | None = None
        if self.notification_time is not None:
            self.notification_dt_time = dt_time.fromisoformat(self.notification_time)

        if self.preferred_car is not None and self.preferred_car not in self.authorized_cars:
            self.authorized_cars.append(self.preferred_car)

        self.mobile_app = kwargs.pop(CONF_MOBILE_APP, None)
        self.mobile_app_url = kwargs.pop(CONF_MOBILE_APP_URL, None)
        if self.mobile_app_url is None or len(self.mobile_app_url) == 0:
            self.mobile_app_url = None
        elif self.mobile_app_url == "/":
            self.mobile_app_url = None
        elif self.mobile_app_url[0] != "/":
            self.mobile_app_url = f"/{self.mobile_app_url}"

        mobile_app = self.mobile_app
        mobile_app_url = self.mobile_app_url

        super().__init__(**kwargs)

        self.mobile_app = mobile_app
        self.mobile_app_url = mobile_app_url

        # everything is in local time, not UTC
        self.historical_mileage_data: list[tuple[datetime, float, datetime, int]] = []
        self.serializable_historical_data: list[dict] = []
        self.predicted_mileage: float | None = None
        self.predicted_leave_time: datetime | None = None

        self.has_been_initialized = False
        self._last_request_prediction_time: datetime | None = None

        self._last_forecast_notification_call_time: datetime | None = None

        # Attach state probes
        self.attach_ha_state_to_probe(self.person_entity_id, is_numerical=False)

    def get_tracker_id(self) -> str | None:
        if self.person_tracker_id is not None:
            return self.person_tracker_id
        else:
            return self.person_entity_id

    def should_recompute_history(self, time: datetime) -> bool:

        if self.authorized_cars is None or len(self.authorized_cars) == 0:
            return False

        return not self.has_been_initialized

    def add_to_mileage_history(self, day: datetime, mileage: float, leave_time: datetime) -> None:

        if leave_time is None:
            _LOGGER.warning("add_to_mileage_history: Leave time not provided for person %s", self.name)
            return

        # Single choke point for both the live and restore paths: reject
        # non-finite (NaN/inf) or non-positive mileage. A NaN would make the
        # outlier baseline median undefined; a negative would flip the
        # magnitude test — both silently corrupt detection.
        if not math.isfinite(mileage) or mileage <= 0:
            _LOGGER.warning("add_to_mileage_history: rejecting invalid mileage %s for person %s", mileage, self.name)
            return

        day = day.replace(tzinfo=pytz.UTC).astimezone(tz=None)
        leave_time = leave_time.replace(tzinfo=pytz.UTC).astimezone(tz=None)
        week_day = day.weekday()

        if len(self.historical_mileage_data) == 0:
            self.historical_mileage_data = [(day, mileage, leave_time, week_day)]
        elif day > self.historical_mileage_data[-1][0]:
            self.historical_mileage_data.append((day, mileage, leave_time, week_day))
        else:
            insert_idx = bisect_left(self.historical_mileage_data, day, key=itemgetter(0))

            if (
                insert_idx < len(self.historical_mileage_data)
                and insert_idx >= 0
                and self.historical_mileage_data[insert_idx][0] == day
            ):
                # update existing entry
                self.historical_mileage_data[insert_idx] = (day, mileage, leave_time, week_day)
                return

            self.historical_mileage_data.insert(insert_idx, (day, mileage, leave_time, week_day))

        while True:
            if (
                len(self.historical_mileage_data) > MAX_PERSON_MILEAGE_HISTORICAL_DATA_RECORDS
            ):  # count cap: keep at most MAX_PERSON_MILEAGE_HISTORICAL_DATA_RECORDS records
                self.historical_mileage_data.pop(0)
            else:
                break

        # Every person's sparse threshold reads this history (QS-565): drop
        # every cached forecast of the home, not only this person's.
        self._last_request_prediction_time = None
        if self.home:
            for person in self.home._persons:
                person._last_request_prediction_time = None

        serialized_hist_data = []
        for entry in self.historical_mileage_data:
            serialized_hist_data.append(
                {"day": entry[0].isoformat(), "mileage": entry[1], "leave_time": entry[2].isoformat()}
            )
        self.serializable_historical_data = serialized_hist_data

    @staticmethod
    def _all_weekdays_mileage_threshold(person: QSPerson) -> float | None:
        """Return ``person``'s all-weekday threshold, ``None`` below the record bar.

        ``max(PERSON_MILEAGE_OUTLIER_MIN_KM, PERSON_MILEAGE_OUTLIER_FACTOR x
        median of all their mileages)``, once ``person`` holds at least
        ``PERSON_MILEAGE_MIN_RECORDS_FOR_HOME_THRESHOLD`` records.
        """
        mileages = [e[1] for e in person.historical_mileage_data]
        if len(mileages) < PERSON_MILEAGE_MIN_RECORDS_FOR_HOME_THRESHOLD:
            return None
        return max(PERSON_MILEAGE_OUTLIER_MIN_KM, PERSON_MILEAGE_OUTLIER_FACTOR * statistics.median(mileages))

    def _home_mileage_threshold(self) -> float:
        """Return the min of the other persons' all-weekday thresholds.

        Only the other persons of the home holding enough records count; it is
        ``PERSON_MILEAGE_OUTLIER_MIN_KM`` when none qualifies or the person
        has no home.
        """
        thresholds: list[float] = []
        if self.home:
            for person in self.home._persons:
                if person is self:
                    continue
                threshold = self._all_weekdays_mileage_threshold(person)
                if threshold is not None:
                    thresholds.append(threshold)
        return min(thresholds, default=PERSON_MILEAGE_OUTLIER_MIN_KM)

    def _sparse_mileage_threshold(self) -> float:
        """Return the threshold of a sparse bucket: the home threshold, raised
        to the person's own all-weekday threshold when they hold enough records
        (a regular long commute is never an outlier of its own history)."""
        home_threshold = self._home_mileage_threshold()
        own_threshold = self._all_weekdays_mileage_threshold(self)
        if own_threshold is None:
            return home_threshold
        return max(home_threshold, own_threshold)

    def _bucket_sparse_threshold(self, bucket: list[tuple[datetime, float, datetime, int]]) -> float | None:
        """Return ``_sparse_mileage_threshold`` when ``bucket`` is small enough
        for its records to need it, ``None`` otherwise (computed once per walk)."""
        if len(bucket) > PERSON_MILEAGE_MIN_SAMPLES_FOR_OUTLIER_DETECTION:
            return None
        return self._sparse_mileage_threshold()

    def _is_suspicious_mileage(
        self,
        entry: tuple[datetime, float, datetime, int],
        bucket: list[tuple[datetime, float, datetime, int]],
        sparse_threshold: float | None = None,
    ) -> bool:
        """Return True when ``entry`` is far above its same-weekday norm.

        The person threshold applies when at least
        ``PERSON_MILEAGE_MIN_SAMPLES_FOR_OUTLIER_DETECTION`` other samples
        remain in the bucket: the baseline is their leave-one-out
        ``statistics.median`` (``entry`` excluded by its day key), and the
        record is suspicious above ``PERSON_MILEAGE_OUTLIER_FACTOR`` x baseline
        and above ``PERSON_MILEAGE_OUTLIER_MIN_KM``. On a sparser bucket the
        record is suspicious above the sparse threshold (``sparse_threshold``,
        computed when not given) unless it agrees, within
        ``PERSON_MILEAGE_RECURRENCE_TOLERANCE``, with another record of the
        bucket: a trip repeated on this weekday is a habit, not a one-off.
        """
        entry_day = entry[0]
        others = [e[1] for e in bucket if e[0] != entry_day]
        if len(others) < PERSON_MILEAGE_MIN_SAMPLES_FOR_OUTLIER_DETECTION:
            if sparse_threshold is None:
                sparse_threshold = self._sparse_mileage_threshold()
            if entry[1] <= sparse_threshold:
                return False
            return not any(
                abs(entry[1] - km) <= PERSON_MILEAGE_RECURRENCE_TOLERANCE * max(entry[1], km) for km in others
            )
        baseline = statistics.median(others)
        return entry[1] > PERSON_MILEAGE_OUTLIER_FACTOR * baseline and entry[1] > PERSON_MILEAGE_OUTLIER_MIN_KM

    def _is_mileage_outlier(
        self,
        entry: tuple[datetime, float, datetime, int],
        bucket: list[tuple[datetime, float, datetime, int]],
        now: datetime,
        sparse_threshold: float | None = None,
    ) -> bool:
        """Return True when ``entry`` should be excluded from the prediction.

        ``bucket`` is the same-weekday record list (built once by the caller);
        ``now`` is the local prediction time. A record is an outlier when it is
        suspicious (``_is_suspicious_mileage``: the person threshold when the
        bucket is dense enough, the sparse threshold otherwise) unless it is
        rescued by the live-pattern recurrence rule: rescue applies only
        to the 2 most recent records of the weekday bucket, and only when BOTH
        are suspicious, mutually similar, within
        ``PERSON_MILEAGE_RECURRENCE_WINDOW_DAYS`` of each other, AND the newest
        of the pair is itself within that window of ``now`` (a dead habit
        produces no records and must not keep predicting). ``sparse_threshold``
        is the caller's ``_bucket_sparse_threshold(bucket)``, computed here when
        not given.
        """
        if sparse_threshold is None:
            sparse_threshold = self._bucket_sparse_threshold(bucket)
        if not self._is_suspicious_mileage(entry, bucket, sparse_threshold):
            return False

        # Under the home threshold a lone record can be suspicious: with no
        # pair there is no rescue. The rescue validates exactly a pair; this
        # is tied to PERSON_MILEAGE_NUM_GOOD_SAMPLES == 2 (guarded in tests).
        if len(bucket) < 2:
            return True
        older, newest = bucket[-2], bucket[-1]
        # The rescue only ever applies to the 2 most recent bucket records.
        # Day keys are unique, so membership is tested by day key.
        last_two_days = {older[0], newest[0]}
        if entry[0] not in last_two_days:
            return True  # older suspicious record, never rescued

        if not (
            self._is_suspicious_mileage(newest, bucket, sparse_threshold)
            and self._is_suspicious_mileage(older, bucket, sparse_threshold)
        ):
            return True  # the last-2 pair is not a live pattern

        # Symmetric similarity: normalize by the larger of the pair.
        if abs(older[1] - newest[1]) > PERSON_MILEAGE_RECURRENCE_TOLERANCE * max(older[1], newest[1]):
            return True  # not mutually similar

        # Ordering is enforced at ingestion (ascending, unique day keys), so
        # newest[0] >= older[0] and now >= newest[0] in the normal case.
        if (newest[0].date() - older[0].date()).days > PERSON_MILEAGE_RECURRENCE_WINDOW_DAYS:
            return True  # too far apart to be a live pattern

        if (now.date() - newest[0].date()).days > PERSON_MILEAGE_RECURRENCE_WINDOW_DAYS:
            return True  # pair is stale relative to now — habit likely stopped

        return False  # rescued: a live recurring long trip

    def _get_best_week_day_guess(
        self, week_day: int, now: datetime | None = None
    ) -> tuple[float | None, dt_time | None]:
        """Get the best guess for mileage and leave time for a given weekday.

        Walks the same-weekday bucket most-recent-first, skipping outliers,
        until ``PERSON_MILEAGE_NUM_GOOD_SAMPLES`` good records are collected.
        Prediction is the max mileage and earliest leave time of the good
        records (outliers contribute neither); a bucket whose records are all
        outliers gives ``(None, None)``. ``now`` (local time) gates the
        live-pattern recurrence recency check; it defaults to the current
        local time.
        """
        if now is None:
            now = datetime.now(tz=pytz.UTC).astimezone(tz=None)

        bucket = [e for e in self.historical_mileage_data if e[3] == week_day]
        sparse_threshold = self._bucket_sparse_threshold(bucket)

        best_mileage = None
        best_leave_time = None

        num_good = 0
        for entry in reversed(bucket):
            if self._is_mileage_outlier(entry, bucket, now, sparse_threshold):
                continue

            num_good += 1
            if best_mileage is None or entry[1] > best_mileage:
                best_mileage = entry[1]
            if best_leave_time is None or entry[2].time() < best_leave_time:
                best_leave_time = entry[2].time()

            if num_good >= PERSON_MILEAGE_NUM_GOOD_SAMPLES:
                break

        return best_mileage, best_leave_time

    def _compute_person_next_need(self, time: datetime) -> tuple[datetime | None, float | None]:

        local_time = time.replace(tzinfo=pytz.UTC).astimezone(tz=None)

        today_week_day = local_time.weekday()
        tomorrow_week_day = (today_week_day + 1) % 7

        # all below is in local time
        predicted_mileage_today, predicted_leave_time_today = self._get_best_week_day_guess(
            today_week_day, now=local_time
        )
        predicted_mileage_tomorrow, predicted_leave_time_tomorrow = self._get_best_week_day_guess(
            tomorrow_week_day, now=local_time
        )

        self.predicted_leave_time = None
        self.predicted_mileage = None

        if predicted_mileage_today is None and predicted_mileage_tomorrow is None:
            if len(self.historical_mileage_data) > 0:
                _LOGGER.warning("_compute_person_next_need: EMPTY PREDICTED_TIME for %s", self.name)
        else:
            if predicted_leave_time_today is not None:
                today_leave_time = (
                    datetime.combine(local_time.date(), predicted_leave_time_today, tzinfo=None)
                    .replace(tzinfo=None)
                    .astimezone(tz=pytz.UTC)
                )
            else:
                today_leave_time = None

            if today_leave_time is not None and today_leave_time > time:
                self.predicted_leave_time = today_leave_time
                self.predicted_mileage = predicted_mileage_today
            elif predicted_leave_time_tomorrow is not None:
                tomorrow_leave_time = (
                    datetime.combine(local_time.date() + timedelta(days=1), predicted_leave_time_tomorrow, tzinfo=None)
                    .replace(tzinfo=None)
                    .astimezone(tz=pytz.UTC)
                )

                self.predicted_leave_time = tomorrow_leave_time
                self.predicted_mileage = predicted_mileage_tomorrow

        if self.predicted_leave_time is not None:
            _LOGGER.info(
                f"_compute_person_next_need: for {self.name} mileage: {self.predicted_mileage}km at {self.predicted_leave_time.time().isoformat()}"
            )

        return self.predicted_leave_time, self.predicted_mileage

    def get_authorized_cars(self) -> list[QSCar]:

        ret = []
        for car_name in self.authorized_cars:
            car = self.home.get_car_by_name(car_name)
            if car is not None and isinstance(car, QSCar):
                ret.append(car)
        return ret

    def get_preferred_car(self) -> QSCar | None:
        """Get the preferred car for this person, if set."""
        if self.preferred_car is None:
            return None

        car = self.home.get_car_by_name(self.preferred_car)
        if car is not None and isinstance(car, QSCar):
            return car

        return None

    def device_post_home_init(self, time: datetime):
        # should happen after the person config entry setup and all
        # so we should have read the person entity id from config and restaured its values from history

        super().device_post_home_init(time)

        sensor_entity = self.ha_entities.get("person_mileage_prediction")
        if sensor_entity is None:
            return

        sensor_entity_id = sensor_entity.entity_id

        current_state = self.hass.states.get(sensor_entity_id)

        if current_state is None or current_state.state in [STATE_UNKNOWN, STATE_UNAVAILABLE]:
            current_attributes = None
        else:
            current_attributes = current_state.attributes

        if current_attributes is None:
            self.historical_mileage_data = []
            self.predicted_mileage = None
            self.predicted_leave_time = None
        else:
            self.historical_mileage_data = []

            entries = current_attributes.get("historical_data", [])
            for e in entries:
                try:
                    day_str = e.get("day", None)
                    mileage = e.get("mileage", None)
                    leave_time_str = e.get("leave_time", None)

                    if day_str is None or mileage is None or leave_time_str is None:
                        _LOGGER.warning("device_post_home_init: QSPerson %s error in saved data %s", self.name, e)
                        continue

                    # Keep the serialized offset: aware isoformat strings map
                    # to the correct instant across TZ / DST changes; naive
                    # legacy strings still fall back to system-local (unchanged
                    # behavior).
                    day = datetime.fromisoformat(day_str).astimezone(tz=pytz.UTC)
                    leave_time = datetime.fromisoformat(leave_time_str).astimezone(tz=pytz.UTC)

                    self.add_to_mileage_history(day, float(mileage), leave_time)
                except Exception as ex:
                    _LOGGER.warning(
                        f"device_post_home_init: QSPerson {self.name} error parsing historical entry {e} : {ex}",
                        exc_info=True,
                        stack_info=True,
                    )

            str_hist_data = ""
            for day, mileage, leave_time, week_day in self.historical_mileage_data:
                if leave_time is None:
                    str_hist_data += f"[{day},{mileage},NONE,{week_day}] "
                else:
                    str_hist_data += f"[{day.date().isoformat()},{mileage},{leave_time.time().isoformat()},{week_day}] "

            local_time = time.replace(tzinfo=pytz.UTC).astimezone(tz=None)
            today_week_day = local_time.weekday()
            tomorrow_week_day = (today_week_day + 1) % 7
            _LOGGER.info(
                f"device_post_home_init: QSPerson {self.name} td/tw {today_week_day}/{tomorrow_week_day}: hist_data {str_hist_data}"
            )

            # recompute those, no need to read

            # self.predicted_mileage = current_attributes.get("predicted_mileage", None)
            # self.predicted_leave_time = current_attributes.get("predicted_leave_time", None)
            # if self.predicted_leave_time is not None:
            #    self.predicted_leave_time = datetime.fromisoformat(self.predicted_leave_time)

            # The forecast is computed by QSHome.finish_setup once every person is
            # restored: it reads the other persons' histories (QS-565).

            self.has_been_initialized = current_attributes.get("has_been_initialized", False)
            if len(self.historical_mileage_data) != 0:
                self.has_been_initialized = True

            if self.has_been_initialized is False:
                _LOGGER.warning("device_post_home_init: QSPerson %s: no initialization need compute", self.name)

    def update_person_forecast(
        self, time: datetime | None = None, force_update: bool = False
    ) -> tuple[datetime | None, float | None]:
        if time is None:
            time = datetime.now(tz=pytz.UTC)
        if (
            self._last_request_prediction_time is None
            or (time - self._last_request_prediction_time).total_seconds() > FORECAST_AUTO_REFRESH_RATE_S
            or (self.predicted_leave_time is not None and self.predicted_leave_time < time)
            or force_update
        ):
            self._compute_person_next_need(time)
            self._last_request_prediction_time = time

        return self.predicted_leave_time, self.predicted_mileage

    def get_forecast_readable_string(self, time: datetime | None = None, for_small_standalone: bool = True) -> str:
        """Get a human-readable string of the person's forecast.

        ``for_small_standalone`` (default ``True``) selects the leave-time date
        formatting passed to ``get_readable_date_string``. The default preserves
        every existing direct caller on the compact widget form (``HH:MM`` /
        ``%m-%d %H:%M``); the car-card origin line passes ``False`` to get the
        normal ``today HH:MM`` / ``tomorrow HH:MM`` / ``%Y-%m-%d %H:%M`` form.
        """
        self.update_person_forecast(time)

        if self.predicted_mileage is None or self.predicted_leave_time is None:
            return PERSON_NO_FORECAST_STRING
        else:
            return f"{int(self.predicted_mileage)}km {get_readable_date_string(self.predicted_leave_time, for_small_standalone=for_small_standalone, allow_cr=False)}"

    async def notify_of_forecast_if_needed(
        self,
        time: datetime | None = None,
        notify_reason: str = PERSON_NOTIFY_REASON_DAILY_REMINDER_FOR_CAR_NO_CHARGER,
        user_ct: LoadConstraint | None = None,
        force_ct: LoadConstraint | None = None,
        person_ct: LoadConstraint | None = None,
    ):
        """Notify the user of the forecasted mileage."""
        if self.mobile_app is None:
            return  # no mobile app configured

        if time is None:
            time = datetime.now(tz=pytz.UTC).astimezone(tz=None)

        today_notify_utc = None
        title = None
        message = None
        predicted_car = None
        daily_notification = False

        if self.notification_dt_time and self._last_forecast_notification_call_time is not None:
            local_time = time.replace(tzinfo=pytz.UTC).astimezone(tz=None)
            today_notify_utc = (
                datetime.combine(local_time.date(), self.notification_dt_time, tzinfo=None)
                .replace(tzinfo=None)
                .astimezone(tz=pytz.UTC)
            )
            daily_notification = (
                self._last_forecast_notification_call_time < today_notify_utc and time >= today_notify_utc
            )

        for car in self.home._cars:
            if car.current_forecasted_person is not None:
                if car.current_forecasted_person.name == self.name:
                    predicted_car = car
                    break

        charger = None
        if predicted_car is not None:
            charger = predicted_car.charger

        do_notify = False

        if notify_reason == PERSON_NOTIFY_REASON_DAILY_REMINDER_FOR_CAR_NO_CHARGER:
            do_notify = daily_notification and charger is None
        elif notify_reason == PERSON_NOTIFY_REASON_DAILY_CHARGER_CONSTRAINTS:
            do_notify = daily_notification and charger is not None
        elif notify_reason == PERSON_NOTIFY_REASON_CHANGED_CAR:
            do_notify = True

        if do_notify:
            self.update_person_forecast(time)

            for car in self.home._cars:
                if car.current_forecasted_person is not None:
                    if car.current_forecasted_person.name == self.name:
                        predicted_car = car
                        break

            if message is None and title is None:
                # send notification
                if self.predicted_mileage is None or self.predicted_leave_time is None:
                    if predicted_car is None:
                        title = "No Prediction for you for tomorrow!"
                        message = "Check in your Home Assistant to see which car you need."
                    else:
                        title = f"{predicted_car.name}: No Prediction for you for tomorrow"
                        message = "Check in your Home Assistant to see if there is what you need."
                else:
                    prediction_time = get_readable_date_string(self.predicted_leave_time)

                    if predicted_car is None:
                        title = "No allocated car !"
                        message = f"Tomorrow, you are predicted to drive {int(self.predicted_mileage)}km, leaving: {prediction_time}."
                    else:
                        is_covered, current_soc, needed_soc, diff_energy = (
                            predicted_car.get_adapt_target_percent_soc_to_reach_range_km(
                                self.predicted_mileage, self.predicted_leave_time
                            )
                        )

                        if is_covered:
                            title = f"{predicted_car.name}: OK, it is already ready!"
                            message = (
                                f"You are predicted to drive {int(self.predicted_mileage)}km, leaving: {prediction_time}.\n"
                                f" The {predicted_car.name} current charge is {current_soc:.0f}%, and should cover your trip."
                            )

                        else:
                            usable_ct = None
                            if force_ct is not None:
                                usable_ct = force_ct
                            elif user_ct is not None:
                                usable_ct = user_ct

                            ct_target_soc = None
                            if usable_ct is not None and isinstance(
                                usable_ct, MultiStepsPowerLoadConstraintChargePercent
                            ):
                                ct_target_soc = usable_ct.target_value

                            # QS-353 A′: announce a system decision by placing a
                            # time-boxed *system* hold on the car until the leave
                            # time — not a user pin, so the freeze never promotes
                            # the person minimum to user intent.
                            leave_time = self.predicted_leave_time  # non-None here by construction (D3)
                            if leave_time is not None and (
                                person_ct is not None or force_ct is not None or user_ct is not None
                            ):
                                predicted_car.hold_forecasted_person_until(leave_time)

                            car_curr_str = ""
                            if current_soc is not None:
                                car_curr_str = f"The {predicted_car.name} current charge is {current_soc:.0f}%, "
                            else:
                                car_curr_str = f"The {predicted_car.name} current charge is UNKNOWN, "

                            if ct_target_soc is not None:
                                if (
                                    needed_soc is not None and ct_target_soc < needed_soc
                                ) or usable_ct.end_of_constraint > self.predicted_leave_time:
                                    title = f"{predicted_car.name}: BEWARE it has a scheduled charge that WON'T cover your trip!"
                                    message = (
                                        f"You are predicted to drive {int(self.predicted_mileage)}km, leaving: {prediction_time} , so need a {needed_soc}% charge\n"
                                        f"{car_curr_str}the scheduled charge will get it at {ct_target_soc:.0f}% : {get_readable_date_string(usable_ct.end_of_constraint)}"
                                    )

                                else:
                                    title = f"{predicted_car.name}: OK it has a scheduled charge that works!"
                                    message = (
                                        f"You are predicted to drive {int(self.predicted_mileage)}km, leaving: {prediction_time}.\n"
                                        f"{car_curr_str}the scheduled charge will get it at {ct_target_soc:.0f}%, it will cover your trip."
                                    )

                            else:
                                if needed_soc is not None:
                                    needed_soc_str = f"{needed_soc:.0f}%"
                                else:
                                    needed_soc_str = "UNKNOWN"

                                if person_ct is not None:
                                    if (
                                        needed_soc is not None and person_ct.target_value >= needed_soc
                                    ) and person_ct.end_of_constraint <= self.predicted_leave_time:
                                        title = f"{predicted_car.name}: Check it, I'll charge it for you!"
                                        message = (
                                            f"You are predicted to drive {int(self.predicted_mileage)}km, leaving: {prediction_time}.\n"
                                            f"{car_curr_str}I will charge it to {needed_soc_str} to cover your trip."
                                        )
                                    else:
                                        title = f"{predicted_car.name}: BEWARE check what I've done"
                                        message = (
                                            f"You are predicted to drive {int(self.predicted_mileage)}km, leaving: {prediction_time}.\n"
                                            f"{car_curr_str}Charge it to {needed_soc_str} to cover your trip."
                                        )
                                else:
                                    title = f"{predicted_car.name}: BEWARE your trip is not covered"
                                    message = (
                                        f"You are predicted to drive {int(self.predicted_mileage)}km, leaving: {prediction_time}.\n"
                                        f"{car_curr_str}Charge it to {needed_soc_str} to cover your trip."
                                    )

            if message is not None and title is not None:
                _LOGGER.info(
                    f"notify_of_forecast_if_needed: Notifying person {self.name} :reason {notify_reason} {title} / {message}"
                )
                await self.on_device_state_change(
                    time, device_change_type=DEVICE_STATUS_CHANGE_NOTIFY, title=title, message=message
                )

        self._last_forecast_notification_call_time = time

    def get_person_mileage_serialized_prediction(self) -> tuple[Any | None, dict | None]:
        """Predict the person's mileage for the next day."""
        state_value = self.get_forecast_readable_string()

        self.hass.create_task(
            self.notify_of_forecast_if_needed(),
            name="QSPerson notify_of_forecast task in get_person_mileage_serialized_prediction",
        )

        serialized_leave_time = None
        if self.predicted_leave_time is not None:
            serialized_leave_time = self.predicted_leave_time.replace(tzinfo=pytz.UTC).astimezone(tz=None).isoformat()

        return state_value, {
            "historical_data": self.serializable_historical_data,
            "predicted_mileage": self.predicted_mileage,
            "predicted_leave_time": serialized_leave_time,
            "has_been_initialized": self.has_been_initialized,
        }

    def get_platforms(self):
        """Return the platforms that this device supports."""
        parent = super().get_platforms()
        parent = set(parent)
        parent.update([Platform.SENSOR])
        return list(parent)

    @property
    def dashboard_sort_string_in_type(self) -> str:
        """Sort string for dashboard display."""
        return "AAA"

    def reset(self, keep_commands=False):
        """Reset the device state."""
        super().reset(keep_commands=keep_commands)

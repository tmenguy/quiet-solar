SOLVER_STEP_S = 900  # 15 minutes

# Ring buffer resolution (15-minute grid)
NUM_INTERVAL_PER_HOUR = 4
INTERVALS_MN = 60 // NUM_INTERVAL_PER_HOUR  # 15 minutes
NUM_INTERVALS_PER_DAY = 24 * NUM_INTERVAL_PER_HOUR  # 96

MAX_POSSIBLE_AMPERAGE = 64

DOMAIN = "quiet_solar"
MANUFACTURER = "QuietSolarAbstraction"
DEFAULT_ATTRIBUTION = f"Data provided by {MANUFACTURER}"
DATA_HANDLER = "quiet_solar_data_handler"
DATA_DEVICE_IDS = "quiet_solar_device_ids"
DATA_SKIP_RELOAD_ENTRY_IDS = "quiet_solar_skip_reload_entry_ids"

# Persisted per-device storage payload keys (read/written by
# `use_saved_extra_device_info` / `update_to_be_saved_extra_device_info` in
# home_model/load.py and ha_model/charger.py). The values are part of the on-disk storage format —
# NEVER change them without a storage migration (review fix QS-256#05).
STORAGE_KEY_NUM_ON_OFF = "num_on_off"
STORAGE_KEY_CURRENT_COMMAND = "current_command"
STORAGE_KEY_LAST_STATE_CHANGE_TIME = "last_state_change_time"
STORAGE_KEY_LAST_CHECK_UPDATE = "last_check_update"
STORAGE_KEY_USER_ORIGINATED = "_user_originated"
STORAGE_KEY_EXTERNAL_USER_INITIATED_STATE = "external_user_initiated_state"
STORAGE_KEY_EXTERNAL_USER_INITIATED_STATE_TIME = "external_user_initiated_state_time"
STORAGE_KEY_ASKED_FOR_RESET_TIME = "asked_for_reset_user_initiated_state_time"
STORAGE_KEY_ASKED_FOR_RESET_FIRST_CMD_RESET_DONE = "asked_for_reset_user_initiated_state_time_first_cmd_reset_done"
# QS-416: the attached car's persisted score floor (charger side).
STORAGE_KEY_ATTACHED_CAR_BEST_SCORE_CAR_NAME = "attached_car_best_score_car_name"
STORAGE_KEY_ATTACHED_CAR_BEST_SCORE = "attached_car_best_score"
STORAGE_KEY_ATTACHED_CAR_BEST_SCORE_SAVED_AT = "attached_car_best_score_saved_at"
# QS-416 review fix #03 R3-1: the attached car's plug-sensor reading at the save
# ("on" / "off" / None): an "on" here, then a valid "off" after the save, proves an unplug.
STORAGE_KEY_ATTACHED_CAR_BEST_SCORE_PLUG_STATE = "attached_car_best_score_plug_state"
# QS-416: save time of the charger's user car pin (USER_ORIGINATED_CAR_NAME): the
# boot guard lifts the pin on an unplug of the pinned car (an "on" -> "off") since then.
STORAGE_KEY_USER_PIN_SAVED_AT = "user_pin_saved_at"
# QS-416 review fix #03 R3-1: the pinned car's plug-sensor reading at the save.
STORAGE_KEY_USER_PIN_PLUG_STATE = "user_pin_plug_state"

DEVICE_TYPE = "device_type"

CONF_TYPE_NAME_QSHome = "home"
CONF_TYPE_NAME_QSBattery = "battery"
CONF_TYPE_NAME_QSSolar = "solar"
CONF_TYPE_NAME_QSChargerOCPP = "charger_ocpp"
CONF_TYPE_NAME_QSChargerWallbox = "charger_wallbox"
CONF_TYPE_NAME_QSChargerGeneric = "charger_generic"
CONF_TYPE_NAME_QSCar = "car"
CONF_TYPE_NAME_QSPerson = "person"
CONF_TYPE_NAME_QSPool = "pool"
CONF_TYPE_NAME_QSOnOffDuration = "on_off_duration"
CONF_TYPE_NAME_QSClimateDuration = "climate"
CONF_TYPE_NAME_QSDynamicGroup = "dynamic_group"
CONF_TYPE_NAME_QSHeatPump = "heat_pump"
CONF_TYPE_NAME_QSRadiator = "radiator"
CONF_TYPE_NAME_QSWaterBoiler = "water_boiler"
CONF_TYPE_NAME_HADeviceMixin = "ha_device_mixin"


COMMAND_BASED_POWER_SENSOR = "command_based_power_sensor"
HOME_CONSUMPTION_SENSOR = "home_consumption_sensor"
HOME_NON_CONTROLLED_CONSUMPTION_SENSOR = "home_non_controlled_consumption_sensor"
HOME_AVAILABLE_POWER_SENSOR = "home_available_power_sensor"
GRID_CONSUMPTION_SENSOR = "grid_consumption_sensor"

DASHBOARD_NUM_SECTION_MAX = 8

DASHBOARD_DEFAULT_SECTIONS = [
    ("cars", "mdi:car"),
    ("climates", "mdi:home-thermometer"),
    ("pools", "mdi:pool"),
    ("water_boilers", "mdi:water-boiler"),
    ("radiators", "mdi:radiator"),
    ("others", "mdi:home"),
    ("settings", "mdi:cog-outline"),
]
DASHBOARD_DEFAULT_SECTIONS_DICT = {v[0]: v[1] for v in DASHBOARD_DEFAULT_SECTIONS}
DASHBOARD_NO_SECTION = "Not in dashboard"
DASHBOARD_DEVICE_SECTION_TRANSLATION_KEY = "dashboard_device_section"

LOAD_TYPE_DASHBOARD_DEFAULT_SECTION = {
    CONF_TYPE_NAME_QSHome: "settings",
    CONF_TYPE_NAME_QSBattery: "settings",
    CONF_TYPE_NAME_QSSolar: "settings",
    "charger": None,
    CONF_TYPE_NAME_QSChargerOCPP: None,
    CONF_TYPE_NAME_QSChargerWallbox: None,
    CONF_TYPE_NAME_QSChargerGeneric: None,
    CONF_TYPE_NAME_QSPerson: "settings",
    CONF_TYPE_NAME_QSCar: "cars",
    CONF_TYPE_NAME_QSPool: "pools",
    CONF_TYPE_NAME_QSWaterBoiler: "water_boilers",
    CONF_TYPE_NAME_QSOnOffDuration: "others",
    CONF_TYPE_NAME_QSClimateDuration: "climates",
    CONF_TYPE_NAME_QSDynamicGroup: None,
    CONF_TYPE_NAME_QSHeatPump: "climates",
    CONF_TYPE_NAME_QSRadiator: "radiators",
}


CONF_DASHBOARD_SECTION_NAME = "dashboard_section_name"
CONF_DASHBOARD_SECTION_ICON = "dashboard_section_icon"
# N7: list of bundled default sections the user has explicitly opted
# out of (removed from their customised list). The QS-194
# `_maybe_migrate_missing_default_section` helper honours this set so
# a user-deliberate removal isn't silently re-added every time a
# device of that type is added.
CONF_DASHBOARD_SECTIONS_USER_REMOVED = "dashboard_sections_user_removed"


CONF_POWER = "power"
CONF_ACCURATE_POWER_SENSOR = "accurate_power_sensor"
CONF_PHASE_1_AMPS_SENSOR = "phase_1_amps_sensor"
CONF_PHASE_2_AMPS_SENSOR = "phase_2_amps_sensor"
CONF_PHASE_3_AMPS_SENSOR = "phase_3_amps_sensor"

CONF_SWITCH = "switch"
CONF_SELECT = "select"
CONF_CALENDAR = "calendar"
CONF_IS_3P = "device_is_3p"
CONF_MONO_PHASE = "device_mono_phase"
CONF_LOAD_IS_BOOST_ONLY = "load_is_boost_only"
CONF_DEVICE_EFFICIENCY = "device_efficiency"
CONF_DEVICE_DYNAMIC_GROUP_NAME = "dynamic_group_name"
CONF_NUM_MAX_ON_OFF = "num_max_on_off"
CONF_DEVICE_DASHBOARD_SECTION = "device_dashboard_section"
CONF_DEVICE_TO_PILOT_NAME = "device_to_pilot_name"

CONF_HOME_VOLTAGE = "home_voltage"

CONF_GRID_POWER_SENSOR = "grid_active_power_sensor"
CONF_GRID_POWER_SENSOR_INVERTED = "grid_active_power_sensor_inverted"

CONF_SOLAR_INVERTER_ACTIVE_POWER_SENSOR = "inverter_active_power_sensor"
CONF_SOLAR_INVERTER_INPUT_POWER_SENSOR = "inverter_input_power_sensor"
CONF_SOLAR_FORECAST_PROVIDER = "solar_forecast_provider"
CONF_SOLAR_FORECAST_PROVIDERS = "solar_forecast_providers"
CONF_SOLAR_PROVIDER_DOMAIN = "provider_domain"
CONF_SOLAR_PROVIDER_NAME = "provider_name"
CONF_SOLAR_PROVIDER_MODE_KEY = "solar_provider_mode"
SOLAR_PROVIDER_MODE_AUTO = "auto"
SOLAR_FORECAST_STALE_THRESHOLD_S = 6 * 3600

CAR_API_STALE_THRESHOLD_S = 6 * 3600
CAR_SOC_STALE_THRESHOLD_S = 3600
CAR_NOT_HOME_AUTO_RESET_S = 15 * 60  # 15 minutes — auto-reset car state after confirmed departure
# QS-538: a charger's charge state (`is_charge_enabled`) unknown for this long is an
# outage: it interrupts the offer of current that gates the "zero power" fallback of
# `is_car_stopped_asking_current`. A shorter blip keeps the offer.
CHARGER_OFFER_MAX_UNKNOWN_STATE_S = 60
# QS-538: how old a car's raw SOC sensor reading may be when the charger judges a
# charge target on it (the SOC callback's sensor read uses the same 30 min).
CHARGER_RAW_SOC_TOLERANCE_S = 30 * 60
# QS-564: charger-status entries more than this before the last one are frozen into the kept
# charge runs; a cycle's own writes (same time again, a time a little older) land after them.
CHARGER_STATUS_RUNS_SETTLE_S = 60
SOLAR_ORCHESTRATOR_REPROBE_CYCLES = 5
CONF_SOLAR_MAX_OUTPUT_POWER_VALUE = "solar_max_output_power_value"
CONF_SOLAR_MAX_PHASE_AMPS = "solar_max_phase_amps"

CONF_BATTERY_CHARGE_DISCHARGE_SENSOR = "battery_charge_discharge_sensor"
CONF_BATTERY_CHARGE_PERCENT_SENSOR = "battery_charge_percent_sensor"
CONF_BATTERY_CHARGE_FROM_GRID_SWITCH = "battery_charge_from_grid_switch"  # legacy key, popped and ignored (QS-457)
CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER = "battery_charge_from_grid_power_number"
CONF_BATTERY_CAPACITY = "battery_capacity"
CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE = "battery_max_discharge_power_value"
CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE = "battery_min_discharge_power_value"
CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER = "battery_max_discharge_power_number"
CONF_BATTERY_MAX_CHARGE_POWER_VALUE = "battery_max_charge_power_value"
CONF_BATTERY_MAX_CHARGE_POWER_NUMBER = "battery_max_charge_power_number"
CONF_BATTERY_MIN_CHARGE_PERCENT = "battery_min_charge_percent_value"
CONF_BATTERY_MAX_CHARGE_PERCENT = "battery_max_charge_percent_value"
CONF_BATTERY_IS_DC_COUPLED = "battery_is_dc_coupled"

CONF_CLIMATE = "climate"
CONF_CLIMATE_HVAC_MODE_ON = "climate_hvac_on"
CONF_CLIMATE_HVAC_MODE_OFF = "climate_hvac_off"


CONF_DYN_GROUP_MAX_PHASE_AMPS = "dyn_group_max_phase_amps"

CONF_CHARGER_MAX_CHARGE = "charger_max_charge"
CONF_CHARGER_MIN_CHARGE = "charger_min_charge"

CONF_CHARGER_CONSUMPTION = "charger_consumption"
CONF_DEFAULT_CAR_CHARGE = "default_car_charge"
CONF_MINIMUM_OK_CAR_CHARGE = "minimum_ok_car_charge"
CONF_CHARGER_LATITUDE = "charger_latitude"
CONF_CHARGER_LONGITUDE = "charger_longitude"

CONF_CHARGER_DEVICE_OCPP = "charger_device_ocpp"
CONF_CHARGER_DEVICE_WALLBOX = "charger_device_wallbox"

CONF_CHARGER_PLUGGED = "charger_plugged"
CONF_CHARGER_MAX_CHARGING_CURRENT_NUMBER = "charger_max_charging_current_number"
CONF_CHARGER_PAUSE_RESUME_SWITCH = "charger_pause_resume_switch"
CONF_CHARGER_CHARGING_CURRENT_SENSOR = "charger_charging_current_sensor"

CONF_CHARGER_THREE_TO_ONE_PHASE_SWITCH = "charger_three_to_one_phase_switch"
CONF_CHARGER_REBOOT_BUTTON = "charger_reboot_button"

CONF_CHARGER_STATUS_SENSOR = "charger_status_sensor"

CHARGER_NO_CAR_CONNECTED = "No car connected"
FORCE_CAR_NO_CHARGER_CONNECTED = "Force Car not connected"
FORCE_CAR_NO_PERSON_ATTACHED = "Force no person for car"
CHARGE_TIME_CONSTRAINTS_CLEARED = "constraints_cleared"

# User-originated marker keys — persisted in stored user-originated state,
# values must remain exactly "charger_name" / "car_name"
USER_ORIGINATED_CHARGER_NAME = "charger_name"
USER_ORIGINATED_CAR_NAME = "car_name"
# user-originated override keys (values must match the strings QSCar already uses)
USER_ORIGINATED_CHARGE_TARGET_PERCENT = "charge_target_percent"
USER_ORIGINATED_FORCE_CHARGE = "force_charge"
USER_ORIGINATED_CHARGE_TIME = "charge_time"
# QS-431: set on a car by any genuine user action (never by an entity restore replay);
# a frozen car gets no automatic person constraint until the store is cleared
USER_ORIGINATED_USER_FROZEN = "user_frozen"

CONF_CAR_TRACKER = "car_tracker"
CONF_CAR_PLUGGED = "car_plugged"
CONF_CAR_CHARGE_PERCENT_SENSOR = "car_charge_percent_sensor"
CONF_CAR_CHARGE_PERCENT_MAX_NUMBER = "car_charge_percent_max_number"
CONF_CAR_CHARGE_PERCENT_MAX_NUMBER_STEPS = "car_charge_percent_max_number_steps"
CONF_CAR_IS_INVITED = "car_is_invited"
CONF_CAR_BATTERY_CAPACITY = "car_battery_capacity"
CONF_CAR_CHARGER_MIN_CHARGE = "car_charger_min_charge"
CONF_CAR_CHARGER_MAX_CHARGE = "car_charger_max_charge"
CONF_CAR_CUSTOM_POWER_CHARGE_VALUES = "car_use_custom_power_charge_values"
CONF_CAR_IS_CUSTOM_POWER_CHARGE_VALUES_3P = "car_is_custom_power_charge_values_3p"
CONF_CAR_ODOMETER_SENSOR = "car_odometer_sensor"
CONF_CAR_ESTIMATED_RANGE_SENSOR = "car_estimated_range_sensor"
CONF_MOBILE_APP = "mobile_app_for_notifications"
CONF_MOBILE_APP_URL = "mobile_app_url"

CONF_PERSON_PERSON_ENTITY = "person_person_entity"
CONF_PERSON_TRACKER = "person_tracker"
CONF_PERSON_AUTHORIZED_CARS = "person_authorized_cars"
CONF_PERSON_PREFERRED_CAR = "person_preferred_car"
CONF_PERSON_NOTIFICATION_TIME = "person_notification_time"

CONF_POOL_TEMPERATURE_SENSOR = "pool_temperature_sensor"
CONF_POOL_IS_PUMP_VARIABLE_SPEED = "pool_is_pump_variable_speed"
CONF_WATER_BOILER_TEMPERATURE_SENSOR = "water_boiler_temperature_sensor"

CONF_POOL_WINTER_IDX = 0
CONF_POOL_DEFAULT_IDX = 4
POOL_TEMP_STEPS = [[-100, 10, 2], [10, 12, 4], [12, 16, 7], [16, 24, 12], [24, 27, 14], [27, 30, 20], [30, 99, 24]]


SOLCAST_SOLAR_DOMAIN = "solcast_solar"
OPEN_METEO_SOLAR_DOMAIN = "open_meteo_solar_forecast"
FORECAST_SOLAR_DOMAIN = "forecast_solar"

SENSOR_HOME_AVAILABLE_EXTRA_POWER = "qs_home_extra_available_power"
SENSOR_HOME_CONSUMPTION_POWER = "qs_home_consumption_power"
SENSOR_HOME_NON_CONTROLLED_CONSUMPTION_POWER = "qs_home_non_controlled_consumption_power"
FULL_HA_SENSOR_HOME_NON_CONTROLLED_CONSUMPTION_POWER = "sensor." + SENSOR_HOME_NON_CONTROLLED_CONSUMPTION_POWER
SENSOR_LOAD_CURRENT_COMMAND = "qs_load_current_command_sensor"
SENSOR_LOAD_OVERRIDE_STATE = "qs_load_override_state_sensor"
OVERRIDE_STATE_NO_OVERRIDE = "NO OVERRIDE"
OVERRIDE_STATE_ASKED_FOR_RESET = "ASKED FOR RESET OVERRIDE"
OVERRIDE_STATE_PREFIX = "Override: "
CONSTRAINT_ORIGINATOR_KEY = "originator"
CONSTRAINT_ORIGINATOR_USER_OVERRIDE = "user_override"
CONSTRAINT_ORIGINATOR_MANUAL = "manual"
CONSTRAINT_ORIGINATOR_AGENDA = "agenda"
CONSTRAINT_ORIGINATOR_PERSON = "person"
# QS-431: the charger's artificial best-effort chain (filler / solar priority after the
# real constraints): dropped and rebuilt whenever another constraint of the car changes
CONSTRAINT_ORIGINATOR_FILLER = "filler"
# load_info key carrying the forecasted-person name on a person constraint.
# Wire value stays "person" for back-compat with persisted/restored constraints.
CONSTRAINT_FORECASTED_PERSON_KEY = "person"
# Sentinel string returned by QSPerson.get_forecast_readable_string() when there
# is no mileage / leave-time prediction. Defined as a constant where it is
# produced (person.py) so the literal is not duplicated.
PERSON_NO_FORECAST_STRING = "No forecast"

SENSOR_LOAD_BEST_POWER_VALUE = "qs_load_best_power_value"
SENSOR_CONSTRAINT_SENSOR = "qs_constraint_sensor"
SENSOR_CONSTRAINT_SENSOR_VALUE = "qs_constraint_sensor_value"
SENSOR_CONSTRAINT_SENSOR_ENERGY = "qs_constraint_sensor_energy"
SENSOR_CONSTRAINT_SENSOR_COMPLETION = "qs_constraint_sensor_completion"
SENSOR_CONSTRAINT_SENSOR_CHARGE = "qs_constraint_sensor_charge"
SENSOR_CONSTRAINT_SENSOR_ON_OFF = "qs_constraint_sensor_on_off"
SENSOR_CONSTRAINT_SENSOR_CLIMATE = "qs_constraint_sensor_climate"
SENSOR_CONSTRAINT_SENSOR_RADIATOR = "qs_constraint_sensor_radiator"
SENSOR_CONSTRAINT_SENSOR_POOL = "qs_constraint_sensor_pool"
SENSOR_CONSTRAINT_SENSOR_NEXT_OR_CURRENT_START = "qs_next_or_current_constraint_start_time"
SENSOR_CONSTRAINT_SENSOR_NEXT_OR_CURRENT_END = "qs_next_or_current_constraint_end_time"

SENSOR_CAR_SOC_PERCENT = "qs_car_soc_percent"
SENSOR_CAR_BEST_ESTIMATED_SOC_PERCENT = "qs_car_best_estimated_soc_percent"
SENSOR_CAR_CHARGE_TYPE = "qs_car_charge_type"
SENSOR_CAR_CHARGE_TIME = "qs_car_charge_time"
SENSOR_CAR_PERSON_FORECAST = "qs_car_person_forecast"
SENSOR_CAR_CHARGE_ORIGIN = "qs_car_charge_origin"
# EV autonomy/efficiency sensors
SENSOR_CAR_ESTIMATED_RANGE_KM = "qs_car_estimated_range_km"
SENSOR_CAR_AUTONOMY_TO_TARGET_SOC_KM = "qs_car_autonomy_to_target_soc_km"

SENSOR_PERSON_MILEAGE_PREDICTION_KM = "qs_person_mileage_prediction_km"

SENSOR_BISTATE_CURRENT_DURATION_H = "qs_bistate_current_duration_h"
SENSOR_BISTATE_CURRENT_ON_H = "qs_bistate_current_on_h"

BINARY_SENSOR_PILOTED_DEVICE_ACTIVATED = "qs_piloted_device_activated"
BINARY_SENSOR_CAR_USE_CHARGE_PERCENT_CONSTRAINTS = "qs_car_use_charge_percent_constraints"
BINARY_SENSOR_HOME_IS_OFF_GRID = "qs_home_is_off_grid"
BINARY_SENSOR_HOME_REAL_OFF_GRID = "qs_home_real_off_grid"
BINARY_SENSOR_HOME_PERSISTENCE_HEALTH = "qs_home_persistence_health"
BINARY_SENSOR_SOLAR_FORECAST_OK = "qs_solar_forecast_ok"
BINARY_SENSOR_CAR_API_OK = "qs_car_api_ok"
BINARY_SENSOR_CAR_IS_STALE = "qs_car_is_stale"
BINARY_SENSOR_CAR_IS_SOC_ESTIMATED = "qs_car_is_soc_estimated"
# QS-319: the per-EPISODE lost-control latch, as a PROBLEM binary sensor on every
# commandable load. Exposes `has_unacknowledged_lost_control`, NOT the per-command
# `is_uncontrollable`, which flickers False every time the command slot empties.
BINARY_SENSOR_LOAD_LOST_CONTROL = "qs_load_lost_control"

SENSOR_SOLAR_FORECAST_AGE = "qs_solar_forecast_age"
SENSOR_SOLAR_FORECAST_SCORE_PREFIX = "qs_solar_forecast_score_"
SENSOR_SOLAR_FORECAST_DAMPENED_SCORE_PREFIX = "qs_solar_forecast_dampened_score_"
SENSOR_SOLAR_ACTIVE_PROVIDER = "qs_solar_active_provider"

SELECT_SOLAR_PROVIDER_MODE = "qs_solar_provider_mode"
SELECT_CAR_STALE_MODE = "qs_car_stale_mode"
CAR_STALE_MODE_AUTO = "auto"
CAR_STALE_MODE_FORCE_STALE = "force_stale"
CAR_STALE_MODE_FORCE_NOT_STALE = "force_not_stale"

QSForecastHomeNonControlledSensors = {
    "qs_no_control_forecast_now": 0,
    "qs_no_control_forecast_15mn": 15 * 60,
    "qs_no_control_forecast_30mn": 30 * 60,
    "qs_no_control_forecast_1h": 60 * 60,
    "qs_no_control_forecast_3h": 3 * 60 * 60,
    "qs_no_control_forecast_6h": 6 * 60 * 60,
}

QSForecastSolarSensors = {
    "qs_solar_forecast_15mn": 15 * 60,
    "qs_solar_forecast_1h": 3600,
    "qs_solar_forecast_4h": 4 * 3600,
    "qs_solar_forecast_8h": 8 * 3600,
    "qs_solar_forecast_12h": 12 * 3600,
    "qs_solar_forecast_18h": 18 * 3600,
    "qs_solar_forecast_24h": 24 * 3600,
}

CONF_OFF_GRID_ENTITY = "off_grid_entity"
CONF_OFF_GRID_STATE_VALUE = "off_grid_state_value"
CONF_OFF_GRID_INVERTED = "off_grid_inverted"

CONF_HOME_START_OFF_PEAK_RANGE_1 = "home_start_off_peak_range_1"
CONF_HOME_END_OFF_PEAK_RANGE_1 = "home_end_off_peak_range_1"
CONF_HOME_START_OFF_PEAK_RANGE_2 = "home_start_off_peak_range_2"
CONF_HOME_END_OFF_PEAK_RANGE_2 = "home_end_off_peak_range_2"
CONF_HOME_PEAK_PRICE = "home_peak_price"
CONF_HOME_OFF_PEAK_PRICE = "home_off_peak_price"


BUTTON_HOME_RESET_HISTORY = "qs_home_reset_history"
BUTTON_HOME_LIGHT_RESET_HISTORY = "qs_home_light_reset_history"
BUTTON_HOME_SERIALIZE_FOR_DEBUG = "qs_home_serialize_for_debug"
BUTTON_HOME_GENERATE_YAML_DASHBOARD = "qs_home_generate_yaml_dashboard"
BUTTON_HOME_RECOMPUTE_PEOPLE_HISTORICAL_DATA = "qs_home_recompute_people_historical_data"

BUTTON_SOLAR_RECOMPUTE_FORECAST_SCORES = "qs_solar_recompute_forecast_scores"
BUTTON_SOLAR_COMPUTE_DAMPENING_1DAY = "qs_solar_compute_dampening_1day"
BUTTON_SOLAR_COMPUTE_DAMPENING_7DAY = "qs_solar_compute_dampening_7day"
BUTTON_SOLAR_RESET_DAMPENING = "qs_solar_reset_dampening"

SWITCH_CAR_NEXT_CHARGE_FULL = "qs_next_car_charge_full"
SWITCH_CAR_BUMP_SOLAR_CHARGE_PRIORITY = "qs_bump_solar_charge_priority"
BUTTON_CAR_NEXT_CHARGE_FORCE_NOW = "qs_next_car_charge_force_now"
BUTTON_CAR_NEXT_CHARGE_ADD_DEFAULT = "qs_next_car_charge_add_default"
BUTTON_CAR_RESET_SOC_ESTIMATE = "qs_car_reset_soc_estimate"

NUMBER_CAR_MANUAL_SOC_PERCENT = "qs_car_manual_soc_percent"


BUTTON_LOAD_MARK_CURRENT_CONSTRAINT_DONE = "qs_load_mark_current_constraint_done"
BUTTON_LOAD_RESET_OVERRIDE_STATE = "qs_load_reset_override_state"

BUTTON_DEVICE_CLEAN_AND_RESET = "qs_device_clean_and_reset"
BUTTON_DEVICE_CLEAN_COMMAND_AND_CONSTRAINTS = "qs_device_clean_command_and_constraints"

SWITCH_BEST_EFFORT_GREEN_ONLY = "qs_best_effort_green_only"
SWITCH_ENABLE_DEVICE = "qs_enable_device"
SWITCH_BATTERY_GRID_CHARGE_OFF_PEAK = "qs_battery_grid_charge_off_peak"

SELECT_OFF_GRID_MODE = "off_grid_mode"
OFF_GRID_MODE_AUTO = "off_grid_mode_auto"
OFF_GRID_MODE_FORCE_OFF_GRID = "off_grid_mode_force_off_grid"
OFF_GRID_MODE_FORCE_ON_GRID = "off_grid_mode_force_on_grid"

HA_CONSTRAINT_SENSOR_HISTORY = "qs_stored_constraints"
HA_CONSTRAINT_SENSOR_LAST_EXECUTED_CONSTRAINT = "qs_last_executed_constraint"
HA_CONSTRAINT_SENSOR_LOAD_INFO = "qs_stored_load_info"
FLOATING_PERIOD_S = 30 * 3600


# better for serialization that using an IntEnum
CONSTRAINT_TYPE_MANDATORY_AS_FAST_AS_POSSIBLE = 9
CONSTRAINT_TYPE_MANDATORY_END_TIME = 7
CONSTRAINT_TYPE_BEFORE_BATTERY_GREEN = 5
CONSTRAINT_TYPE_FILLER = 3
CONSTRAINT_TYPE_FILLER_AUTO = 1

DEVICE_STATUS_CHANGE_CONSTRAINT = "change_constraint"
DEVICE_STATUS_CHANGE_CONSTRAINT_COMPLETED = "change_constraint_completed"
DEVICE_STATUS_CHANGE_ERROR = "device_error"
DEVICE_STATUS_CHANGE_NOTIFY = "device_notify"

# QS-319: the mobile-app `data.tag` prefix for "Quiet Solar lost control of X"
# pushes. HA's mobile-app notify platform treats `tag` as a replace-key on both
# Android and iOS, so a stable per-load tag collapses the series into a single
# notification whose timestamp updates. Suffixed with the load's `device_id`, which
# is config-derived and therefore stable across restarts. Deliberately scoped to
# lost-control pushes only — a generic per-type tag would also collapse unrelated
# constraint notifications.
NOTIFICATION_TAG_LOST_CONTROL_PREFIX = "qs_lost_control_"

CAR_CHARGE_TYPE_NOT_PLUGGED = "Not Plugged"
CAR_CHARGE_TYPE_FAULTED = "Faulted"
CAR_CHARGE_NO_POWER_ERROR = "No Power To Car"
CAR_CHARGE_TYPE_NOT_CHARGING = "Not Charging"
CAR_CHARGE_TYPE_TARGET_MET = "Target Met"
CAR_CHARGE_TYPE_AS_FAST_AS_POSSIBLE = "As Fast As Possible"
CAR_CHARGE_TYPE_MANUAL_AS_FAST_AS_POSSIBLE = "Manual As Fast As Possible"
CAR_CHARGE_TYPE_SOLAR_PRIORITY_BEFORE_BATTERY = "Solar Priority"
CAR_CHARGE_TYPE_SOLAR_AFTER_BATTERY = "Solar"
CAR_CHARGE_TYPE_UNKNOWN = "Unknown"
CAR_CHARGE_TYPE_PERSON_AUTOMATED = "Person Automated"
CAR_CHARGE_TYPE_MANUAL = "Manual"
CAR_CHARGE_TYPE_CALENDAR = "Calendar"

CAR_EFFICIENCY_KM_PER_KWH = "car_efficiency_km_per_kwh"

CAR_HARD_WIRED_CHARGER = "Hard Wired Charger"

MAX_POWER_INFINITE = 1e12
MAX_AMP_INFINITE = 1e12

SOLAR_WASTE_CONFIDENCE_FACTOR = 0.7
# Empirically chosen; covers typical day-ahead PV forecast nMAE range
# (~15-25 % under clear-sky, larger under cloud cover per industry
# benchmarks).  Halving would over-trigger; doubling would leave most
# surplus unaddressed.  Revisit after field deployment.

SOLAR_WASTE_SAFETY_MARGIN_FRACTION = 0.1
# Safety margin above the battery's empty SOC, expressed as a fraction
# of usable capacity.  10 % absorbs a typical pre-dawn UA bump (~500 W ×
# 2 h = 1 kWh on a 10 kWh battery = 10 %) plus a single small mandatory
# load slip.  Initial default pending tuning.

SOLAR_WASTE_TRIGGER_THRESHOLD_WH = 500
# Below this expected waste the surplus block can't usefully redistribute
# energy — comparable to the smallest meaningfully-controllable load
# (1.5 kW water heater × ~20 min).  Round number, initial default pending
# tuning.

SOLAR_DUSK_THRESHOLD_W = 100
# Below typical house base load — used by the dusk-finder to decide
# when solar production is effectively zero.

SOLAR_DUSK_EARLIEST_LOCAL_HOUR = 15
# 3 PM local — earliest plausible dusk for high-latitude winters.
# Module-load invariant: a typo (e.g., 25) would silently disable
# dusk detection forever, so we validate the range here and log an
# error on misconfiguration (rather than asserting — survives `-O`
# and matches the project's no-assert-in-production-code policy).
# if not 0 <= SOLAR_DUSK_EARLIEST_LOCAL_HOUR <= 23:
#    _LOGGER.error(
#        "SOLAR_DUSK_EARLIEST_LOCAL_HOUR=%s must be in [0, 23]; "
#       "dusk detection may be silently disabled until this is fixed",
#        SOLAR_DUSK_EARLIEST_LOCAL_HOUR,
#    )

SOLAR_DUSK_SUSTAIN_S = 90 * 60
# 90 min sustained low-pv to commit dusk (filters cloud transients).

MAX_PERSON_MILEAGE_HISTORICAL_DATA_RECORDS = 90  # count cap: max mileage records retained
PERSON_HISTORY_BACKFILL_DAYS = 30  # boot-time recorder backfill depth in days

# Outlier-resistant trip prediction tunables (defaults chosen in planning, not
# user-validated — see docs/product/concepts/person-trip-prediction.md).
PERSON_MILEAGE_OUTLIER_FACTOR = 2.0
PERSON_MILEAGE_OUTLIER_MIN_KM = 80.0
PERSON_MILEAGE_RECURRENCE_WINDOW_DAYS = 21
PERSON_MILEAGE_RECURRENCE_TOLERANCE = 0.2
PERSON_MILEAGE_MIN_SAMPLES_FOR_OUTLIER_DETECTION = 4
# Records (all weekdays) another person needs to count in the home threshold.
PERSON_MILEAGE_MIN_RECORDS_FOR_HOME_THRESHOLD = 5
PERSON_MILEAGE_NUM_GOOD_SAMPLES = 2

PERSON_NOTIFY_REASON_DAILY_CHARGER_CONSTRAINTS = "charger_constraints"
PERSON_NOTIFY_REASON_DAILY_REMINDER_FOR_CAR_NO_CHARGER = "daily_reminder_no_charger_car"
PERSON_NOTIFY_REASON_CHANGED_CAR = "changed_car"

# Person↔car allocation cost-matrix tunables (all in Wh — car_battery_capacity
# is configured in Wh and diff_energy is computed in Wh in car.py).
#
# The cost matrix is a strictly ordered set of offsets; every value below is an
# *absolute* tie-break (never E_max-relative), so that neither the pass-1 nor
# the pass-2 reshuffle can corrupt the real-energy total the gate compares. The
# two base epsilons are kept strictly distinct (PLUGGED < PASS1) so a preferred
# covered-plugged cell never *ties* a non-preferred covered-unplugged cell in
# pass 1 (a tie would make the pick depend on car-list order — QS-351 review-fix
# #02 SF-A). The plugged nudge applies to EVERY no-need branch (covered -3 AND
# the no/far-future-forecast -1 and data-error -2 sentinels), so a person who
# needs no charging always prefers an unplugged car (QS-351 review-fix #03 N-4).
#
# Cost of a cell (base, before the per-pass preferred penalty), with n = persons:
#   covered, unplugged        : 0.0
#   covered, plugged          : PLUGGED_COVERED_CAR_PENALTY_WH        (0.25)
#   real need                 : diff_energy in (0, E_max]
#   -1/-2 sentinel, unplugged : E_max + 1.0
#   -1/-2 sentinel, plugged   : E_max + 1.0 + PLUGGED_COVERED_CAR_PENALTY_WH
# Pass 1 adds PASS1 to non-preferred cells; pass 2 adds
#   PASS2_offset = n*(E_max + 1.0 + PLUGGED) + PASS2_PREFERRED_CAR_OFFSET_EPS_WH.
# Relations that must hold for ALL E_max >= 0 and ALL n >= 1:
#   (i)   PLUGGED (0.25) < PASS1 (0.5); and PASS2_offset dominates the
#         *aggregate* base spread so pass 2 maximises preferred-car count.
#         Hungarian minimises TOTAL cost. Two perfect matchings can differ in
#         all n assigned cells, so the base cost of one assignment exceeds
#         another's by at most n*(max_base - min_base) = n*(E_max + 1.0 + PLUGGED)
#         = n*M (max_base = a plugged sentinel E_max + 1.0 + PLUGGED, min_base =
#         a covered unplugged cell 0). PASS2_offset = n*M + eps therefore exceeds
#         the whole base spread by exactly the margin eps = 1.0 Wh for every
#         n >= 1, E_max >= 0 (e.g. n == 2, E_max == 0: offset 3.5 > n*M = 2.5),
#         so swapping in one more preferred match (which saves one PASS2_offset)
#         always beats any base saving — pass 2 provably returns a
#         maximum-preferred assignment. (The earlier per-cell form
#         n*E_max + 1.0 + eps only dominated ONE cell's spread and left preferred
#         matches on the table at small E_max — QS-351 review-fix #03 SF-1
#         corrected by #05 SF-1, path A; the "(n-1)" multiplier once written here
#         was itself an off-by-one, #06 SF-1.)
#         Forbidden pairs: an assignment using a 0.0 (unauthorised) cell costs
#         >= maxi_val (>= 1e12), while any fully legitimate assignment costs at
#         most n*((E_max + 1.0 + PLUGGED) + PASS2_offset) = n*((n+1)*M + eps)
#         << 1e12 for realistic n, E_max, so the 1e12 floor (not the
#         (E_max + 1.0)*(1 + max(m, n)) branch, which is smaller) is what keeps
#         unauthorised pairs out; the break-even is E_max per car ~ 5e11 Wh.
#   (ii)  n * (PASS1 + PLUGGED) < PREFERRED_CAR_ENERGY_THRESHOLD_WH for any
#         realistic n (0.75·n < 1000 holds up to n <= 1333): both epsilons apply
#         to a non-preferred covered-plugged cell, so their *sum* is the
#         per-person corruption bound on total_energy_optimal. The pass-1 bias is
#         a pure ordering tie-break and can never move a per-person real need from
#         below to above the gate threshold (QS-351 review-fix #01 finding 1,
#         #02 NTH-A). It is NOT an energy bias; keep it a sub-need epsilon.
#   (iii) the summed epsilon (0.75 Wh) is below any real charging need that can
#         *act*: a real diff_energy < 0.75 Wh means a needed-vs-current SOC gap
#         < 75/capacity %, which QSChargerGeneric.is_car_charged (the
#         accept_bigger_tolerance=True branch) absorbs before any charge
#         constraint is created — so the boundary inversion "tiny real need
#         ordered below a covered plugged car" is downstream-harmless
#         (QS-351 review-fix #01 finding 3, #02 NTH-D).
PREFERRED_CAR_ENERGY_THRESHOLD_WH = 1000.0
PASS1_PREFERRED_CAR_PENALTY_WH = 0.5
PLUGGED_COVERED_CAR_PENALTY_WH = 0.25
# Absolute epsilon added on top of the aggregate-spread pass-2 offset
# n*(E_max + 1.0 + PLUGGED) so it *strictly* dominates for all n >= 1 and
# E_max >= 0 (see relation (i)).
PASS2_PREFERRED_CAR_OFFSET_EPS_WH = 1.0
FAR_FUTURE_FORECAST_THRESHOLD_S = 24 * 3600

CHANGE_ON_OFF_STATE_HYSTERESIS_S = max(10 * 60, SOLVER_STEP_S // 2)
LONG_ON_OFF_SWITCH_S = max(6 * CHANGE_ON_OFF_STATE_HYSTERESIS_S, max(4 * SOLVER_STEP_S, 3600))


# QS-457: off-peak grid charge of the battery through CMD_FORCE_CHARGE
BATTERY_DEFAULT_EFFICIENCY_PERCENT = 95.0  # one-way charge / discharge efficiency
BATTERY_GRID_CHARGE_POWER_QUANTUM_W = 50.0  # grid-charge power granularity
BATTERY_HYBRID_PV_MARGIN = 0.1  # DC hybrid: forced power >= PV x (1 + margin), never curtail
BATTERY_GRID_CHARGE_READBACK_GRACE_S = 30  # QS-491 D3: a grid-charge reading younger than this after a write is stale

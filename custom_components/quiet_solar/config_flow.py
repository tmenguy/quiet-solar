import logging
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import voluptuous as vol
from awesomeversion import AwesomeVersion
from homeassistant import config_entries
from homeassistant.components.binary_sensor import DOMAIN as BINARY_SENSOR_DOMAIN
from homeassistant.components.calendar import DOMAIN as CALENDAR_DOMAIN
from homeassistant.components.climate import DOMAIN as CLIMATE_DOMAIN
from homeassistant.components.device_tracker import DOMAIN as DEVICE_TRACKER_DOMAIN
from homeassistant.components.notify import DOMAIN as NOTIFY_DOMAIN
from homeassistant.components.number import DOMAIN as NUMBER_DOMAIN
from homeassistant.components.person import DOMAIN as PERSON_DOMAIN
from homeassistant.components.sensor import DOMAIN as SENSOR_DOMAIN
from homeassistant.components.switch import DOMAIN as SWITCH_DOMAIN
from homeassistant.config_entries import (
    ConfigEntry,
    ConfigFlowResult,
    OptionsFlow,
)
from homeassistant.const import (
    ATTR_UNIT_OF_MEASUREMENT,
    CONF_NAME,
    PERCENTAGE,
    UnitOfElectricCurrent,
    UnitOfElectricPotential,
    UnitOfEnergy,
    UnitOfLength,
    UnitOfPower,
    UnitOfTemperature,
    UnitOfTime,
)
from homeassistant.const import __version__ as HAVERSION
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers import config_validation as cv
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import selector
from homeassistant.helpers.selector import SelectOptionDict, SelectSelector, SelectSelectorConfig, SelectSelectorMode

from . import async_reload_quiet_solar
from .const import (
    BATTERY_DEFAULT_EFFICIENCY_PERCENT,
    CONF_ACCURATE_POWER_SENSOR,
    CONF_BATTERY_CAPACITY,
    CONF_BATTERY_CHARGE_DISCHARGE_SENSOR,
    CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER,
    CONF_BATTERY_CHARGE_PERCENT_SENSOR,
    CONF_BATTERY_IS_DC_COUPLED,
    CONF_BATTERY_MAX_CHARGE_PERCENT,
    CONF_BATTERY_MAX_CHARGE_POWER_NUMBER,
    CONF_BATTERY_MAX_CHARGE_POWER_VALUE,
    CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER,
    CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE,
    CONF_BATTERY_MIN_CHARGE_PERCENT,
    CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE,
    CONF_CALENDAR,
    CONF_CAR_BATTERY_CAPACITY,
    CONF_CAR_CHARGE_PERCENT_MAX_NUMBER,
    CONF_CAR_CHARGE_PERCENT_MAX_NUMBER_STEPS,
    CONF_CAR_CHARGE_PERCENT_SENSOR,
    CONF_CAR_CHARGER_MAX_CHARGE,
    CONF_CAR_CHARGER_MIN_CHARGE,
    CONF_CAR_CUSTOM_POWER_CHARGE_VALUES,
    CONF_CAR_ESTIMATED_RANGE_SENSOR,
    CONF_CAR_IS_CUSTOM_POWER_CHARGE_VALUES_3P,
    CONF_CAR_ODOMETER_SENSOR,
    CONF_CAR_PLUGGED,
    CONF_CAR_TRACKER,
    CONF_CHARGER_DEVICE_OCPP,
    CONF_CHARGER_DEVICE_WALLBOX,
    CONF_CHARGER_LATITUDE,
    CONF_CHARGER_LONGITUDE,
    CONF_CHARGER_MAX_CHARGE,
    CONF_CHARGER_MAX_CHARGING_CURRENT_NUMBER,
    CONF_CHARGER_MIN_CHARGE,
    CONF_CHARGER_PAUSE_RESUME_SWITCH,
    CONF_CHARGER_PLUGGED,
    CONF_CHARGER_THREE_TO_ONE_PHASE_SWITCH,
    CONF_CLIMATE,
    CONF_CLIMATE_HVAC_MODE_OFF,
    CONF_CLIMATE_HVAC_MODE_ON,
    CONF_DASHBOARD_SECTION_ICON,
    CONF_DASHBOARD_SECTION_NAME,
    CONF_DEFAULT_CAR_CHARGE,
    CONF_DEVICE_DASHBOARD_SECTION,
    CONF_DEVICE_DYNAMIC_GROUP_NAME,
    CONF_DEVICE_EFFICIENCY,
    CONF_DEVICE_TO_PILOT_NAME,
    CONF_DYN_GROUP_MAX_PHASE_AMPS,
    CONF_GRID_POWER_SENSOR,
    CONF_GRID_POWER_SENSOR_INVERTED,
    CONF_HOME_END_OFF_PEAK_RANGE_1,
    CONF_HOME_END_OFF_PEAK_RANGE_2,
    CONF_HOME_OFF_PEAK_PRICE,
    CONF_HOME_PEAK_PRICE,
    CONF_HOME_START_OFF_PEAK_RANGE_1,
    CONF_HOME_START_OFF_PEAK_RANGE_2,
    CONF_HOME_VOLTAGE,
    CONF_IS_3P,
    CONF_LOAD_IS_BOOST_ONLY,
    CONF_MINIMUM_OK_CAR_CHARGE,
    CONF_MOBILE_APP,
    CONF_MOBILE_APP_URL,
    CONF_MONO_PHASE,
    CONF_NUM_MAX_ON_OFF,
    CONF_OFF_GRID_ENTITY,
    CONF_OFF_GRID_INVERTED,
    CONF_OFF_GRID_STATE_VALUE,
    CONF_PERSON_AUTHORIZED_CARS,
    CONF_PERSON_NOTIFICATION_TIME,
    CONF_PERSON_PERSON_ENTITY,
    CONF_PERSON_PREFERRED_CAR,
    CONF_PERSON_TRACKER,
    CONF_PHASE_1_AMPS_SENSOR,
    CONF_PHASE_2_AMPS_SENSOR,
    CONF_PHASE_3_AMPS_SENSOR,
    CONF_POOL_TEMPERATURE_SENSOR,
    CONF_POWER,
    CONF_SOLAR_FORECAST_PROVIDER,
    CONF_SOLAR_FORECAST_PROVIDERS,
    CONF_SOLAR_INVERTER_ACTIVE_POWER_SENSOR,
    CONF_SOLAR_INVERTER_INPUT_POWER_SENSOR,
    CONF_SOLAR_MAX_OUTPUT_POWER_VALUE,
    CONF_SOLAR_MAX_PHASE_AMPS,
    CONF_SWITCH,
    CONF_WATER_BOILER_TEMPERATURE_SENSOR,
    DASHBOARD_DEFAULT_SECTIONS,
    DASHBOARD_DEVICE_SECTION_TRANSLATION_KEY,
    DASHBOARD_NO_SECTION,
    DASHBOARD_NUM_SECTION_MAX,
    DATA_HANDLER,
    DEVICE_TYPE,
    DOMAIN,
    FORECAST_SOLAR_DOMAIN,
    LOAD_TYPE_DASHBOARD_DEFAULT_SECTION,
    OPEN_METEO_SOLAR_DOMAIN,
    POOL_TEMP_STEPS,
    SOLCAST_SOLAR_DOMAIN,
    CONF_TYPE_NAME_QSHome,
)
from .entity import LOAD_NAMES
from .ha_model.battery import QSBattery
from .ha_model.bistate_transport import get_hvac_modes
from .ha_model.car import QSCar
from .ha_model.charger import QSChargerGeneric, QSChargerOCPP, QSChargerWallbox
from .ha_model.climate_controller import QSClimateDuration
from .ha_model.dynamic_group import QSDynamicGroup
from .ha_model.heat_pump import QSHeatPump
from .ha_model.home import QSHome
from .ha_model.on_off_duration import QSOnOffDuration
from .ha_model.person import QSPerson
from .ha_model.pool import QSPool
from .ha_model.radiator import QSRadiator
from .ha_model.solar import QSSolar
from .ha_model.water_boiler import QSWaterBoiler
from .home_model.load import map_section_selected_name_in_section_list

_LOGGER = logging.getLogger(__name__)

LOAD_TYPES_MENU = {
    QSHome.conf_type_name: None,
    QSBattery.conf_type_name: None,
    QSSolar.conf_type_name: None,
    "charger": {
        QSChargerOCPP.conf_type_name: None,
        QSChargerGeneric.conf_type_name: None,
        QSChargerWallbox.conf_type_name: None,
    },
    QSCar.conf_type_name: None,
    QSPerson.conf_type_name: None,
    QSPool.conf_type_name: None,
    QSWaterBoiler.conf_type_name: None,
    QSOnOffDuration.conf_type_name: None,
    QSClimateDuration.conf_type_name: None,
    QSRadiator.conf_type_name: None,
    QSDynamicGroup.conf_type_name: None,
    QSHeatPump.conf_type_name: None,
}


def _filter_quiet_solar_entities(hass: HomeAssistant, entity_ids: list[str]) -> list[str]:
    """Filter out entities from the quiet_solar integration."""
    entity_reg = er.async_get(hass)
    filtered_entities = []

    for entity_id in entity_ids:
        entity_entry = entity_reg.async_get(entity_id)
        # If entity is not in registry or platform is not quiet_solar, include it
        if entity_entry is None or entity_entry.platform != DOMAIN:
            filtered_entities.append(entity_id)

    return filtered_entities


def selectable_power_entities(hass: HomeAssistant, domains=None) -> list:
    """Return an entity selector which compatible entities."""

    if domains is None:
        ALLOWED_DOMAINS = [SENSOR_DOMAIN]
    else:
        ALLOWED_DOMAINS = domains
    entities = [
        ent.entity_id
        for ent in hass.states.async_all(ALLOWED_DOMAINS)
        if ent.attributes.get(ATTR_UNIT_OF_MEASUREMENT) in UnitOfPower and ent.domain in ALLOWED_DOMAINS
    ]

    return _filter_quiet_solar_entities(hass, entities)


def selectable_amps_entities(hass: HomeAssistant, domains=None) -> list:
    """Return an entity selector which compatible entities."""

    if domains is None:
        ALLOWED_DOMAINS = [SENSOR_DOMAIN]
    else:
        ALLOWED_DOMAINS = domains
    entities = [
        ent.entity_id
        for ent in hass.states.async_all(ALLOWED_DOMAINS)
        if ent.attributes.get(ATTR_UNIT_OF_MEASUREMENT) in UnitOfElectricCurrent and ent.domain in ALLOWED_DOMAINS
    ]
    return _filter_quiet_solar_entities(hass, entities)


def selectable_calendar_entities(hass: HomeAssistant, domains=None) -> list:
    """Return an entity selector which compatible entities."""

    if domains is None:
        ALLOWED_DOMAINS = [CALENDAR_DOMAIN]
    else:
        ALLOWED_DOMAINS = domains
    entities = [ent.entity_id for ent in hass.states.async_all(ALLOWED_DOMAINS) if ent.domain in ALLOWED_DOMAINS]

    return _filter_quiet_solar_entities(hass, entities)


def selectable_temperature_entities(
    hass: HomeAssistant,
) -> list:
    """Return an entity selector which compatible entities."""

    ALLOWED_DOMAINS = [SENSOR_DOMAIN]
    entities = [
        ent.entity_id
        for ent in hass.states.async_all(ALLOWED_DOMAINS)
        if ent.attributes.get(ATTR_UNIT_OF_MEASUREMENT) in UnitOfTemperature and ent.domain in ALLOWED_DOMAINS
    ]
    return _filter_quiet_solar_entities(hass, entities)


def selectable_percent_sensor_entities(
    hass: HomeAssistant,
) -> list:
    """Return an entity selector which compatible entities."""

    ALLOWED_DOMAINS = [SENSOR_DOMAIN]
    entities = [
        ent.entity_id
        for ent in hass.states.async_all(ALLOWED_DOMAINS)
        if ent.attributes.get(ATTR_UNIT_OF_MEASUREMENT) == PERCENTAGE and ent.domain in ALLOWED_DOMAINS
    ]
    return _filter_quiet_solar_entities(hass, entities)


def selectable_length_sensor_entities(
    hass: HomeAssistant,
) -> list:
    """Return sensor entities with unit of length."""

    ALLOWED_DOMAINS = [SENSOR_DOMAIN]
    entities = [
        ent.entity_id
        for ent in hass.states.async_all(ALLOWED_DOMAINS)
        if ent.attributes.get(ATTR_UNIT_OF_MEASUREMENT) in UnitOfLength and ent.domain in ALLOWED_DOMAINS
    ]
    return _filter_quiet_solar_entities(hass, entities)


def selectable_percent_number_entities(
    hass: HomeAssistant,
) -> list:
    """Return an entity selector which compatible entities."""

    ALLOWED_DOMAINS = [NUMBER_DOMAIN]
    entities = [
        ent.entity_id
        for ent in hass.states.async_all(ALLOWED_DOMAINS)
        if ent.attributes.get(ATTR_UNIT_OF_MEASUREMENT) == PERCENTAGE and ent.domain in ALLOWED_DOMAINS
    ]
    return _filter_quiet_solar_entities(hass, entities)


def _get_reset_selector_entity_name(key: str):
    return f"{key}_qs_reset_selector"


def _get_entity_key_from_selector_key(key: str):
    if key.endswith("_qs_reset_selector"):
        return key.replace("_qs_reset_selector", "")
    return None


class QSFlowHandlerMixin(config_entries.ConfigEntryBaseFlow if TYPE_CHECKING else object):
    """Common methods for Quiet Solar config flows."""

    # The optional marker keys rendered in the most recent form. Captured by
    # `async_show_form` so the save sites can tell a field the user CLEARED
    # (rendered but omitted from the submission) apart from a field that was
    # never on the form. Initialized per-instance in each concrete handler's
    # `__init__` (annotation-only here — no shared mutable class state); a form
    # is always rendered before any submit/merge in real usage, and the
    # empty-set initial value keeps the additive-merge behavior intact for any
    # code path that saves without a prior render.
    _last_optional_keys: set[str]

    @abstractmethod
    def is_creation_flow(self) -> bool:
        """Return True if this is a creation flow, False if it is an options flow."""

    def async_show_form(
        self,
        *,
        step_id: str | None = None,
        data_schema: vol.Schema | None = None,
        errors: dict[str, str] | None = None,
        description_placeholders: Mapping[str, str] | None = None,
        last_step: bool | None = None,
        preview: str | None = None,
    ) -> ConfigFlowResult:
        """Record the rendered optional keys, then defer to Home Assistant.

        Capturing the optional markers on every render lets the save sites
        distinguish a deliberately-cleared optional field (rendered but omitted
        from the submission) from a field that was never part of the form.
        Without it the additive merge would silently re-persist a stale value,
        so clearing the ✕ on an optional selector never stuck. Flow-agnostic:
        the creation flow simply never consults the captured set.
        """
        keys: set[str] = set()
        if data_schema is not None:
            # Every QS optional marker wraps a bare `CONF_*` string in
            # `marker.schema`, so the wrapped key is captured directly.
            keys = {marker.schema for marker in data_schema.schema if isinstance(marker, vol.Optional)}
        self._last_optional_keys = keys
        return super().async_show_form(
            step_id=step_id,
            data_schema=data_schema,
            errors=errors,
            description_placeholders=description_placeholders,
            last_step=last_step,
            preview=preview,
        )

    def _cleared_optional_keys(self, submitted: dict) -> set[str]:
        """Return optional keys rendered in the last form but omitted from
        the submission — i.e. the fields the user actively cleared."""
        return {key for key in self._last_optional_keys if key not in submitted}

    def _merge_with_cleared(self, base: dict, submitted: dict) -> dict:
        """Additive merge of `submitted` onto `base`, dropping cleared fields.

        Flow-agnostic: the merge `base` (the persisted data being extended) is
        passed in explicitly rather than read from `config_entry`, so both the
        terminal save and the multi-pass intermediate persists can reuse it.
        Runtime-only keys (e.g. `measured_power`, `measured_charge_*`) that
        never appear in the form schema are preserved, while an optional field
        the user cleared (rendered but omitted) actually disappears instead of
        being re-persisted from the stale `base`.
        """
        merged = dict(base)
        merged.update(submitted)
        for key in self._cleared_optional_keys(submitted):
            merged.pop(key, None)
        return merged

    def add_entity_selector(self, sc_dict, key, is_required, entity_list=None, domain=None):

        default = self.config_entry.data.get(key)

        if default is None:
            if is_required:
                key_sc = vol.Required(key)
            else:
                key_sc = vol.Optional(key)
        else:
            if is_required:
                key_sc = vol.Required(key, description={"suggested_value": default})
            else:
                key_sc = vol.Optional(key, description={"suggested_value": default})

        if entity_list:
            vals_sc = selector.EntitySelector(selector.EntitySelectorConfig(include_entities=entity_list))
        else:
            if domain:
                vals_sc = selector.EntitySelector(selector.EntitySelectorConfig(domain=domain))
            else:
                vals_sc = selector.EntitySelector()

        sc_dict[key_sc] = vals_sc

        # no need anymore .... solved by not doing default ... but description={"suggested_value": default}
        # if is_required is False:
        #    key_sc = vol.Optional(_get_reset_selector_entity_name(key), default=False, msg="Reset the entity selector", description="Reset the entity selector")
        #    sc_dict[key_sc] = cv.boolean

    def get_common_schema(
        self,
        type,
        add_power_value_selector=None,
        add_load_power_sensor=False,
        add_load_power_sensor_mandatory=False,
        add_calendar=False,
        add_boost_only=False,
        add_mobile_app=False,
        add_efficiency_selector=False,
        add_is_3p=False,
        add_max_phase_amps_selector=None,
        add_power_group_selector=False,
        add_max_on_off=False,
        add_amps_sensors=False,
        add_phase_number=False,
        efficiency_default: float = 100,
        is_3p_default: bool = False,
    ) -> tuple[dict, dict]:

        default_name = self.config_entry.data.get(CONF_NAME)

        placeholders = {}

        if default_name is None:
            sc = {
                vol.Required(CONF_NAME): cv.string,
            }
        else:
            sc = {
                vol.Required(CONF_NAME, default=default_name): cv.string,
            }

        default_section = LOAD_TYPE_DASHBOARD_DEFAULT_SECTION.get(type)

        if default_section is not None:
            data_handler = self.hass.data.get(DOMAIN, {}).get(DATA_HANDLER)
            home: QSHome | None = None
            if data_handler and data_handler.home:
                home = data_handler.home

            options_raw_list = None
            if home is not None and home.dashboard_sections is not None and len(home.dashboard_sections) > 0:
                # The live home owns the authoritative section list:
                # `QSHome.__init__` already ensures every bundled
                # `DASHBOARD_DEFAULT_SECTIONS` entry (minus
                # `CONF_DASHBOARD_SECTIONS_USER_REMOVED`) is included
                # in canonical order, so the device-side dropdown
                # naturally has every bundled section available
                # without any per-step augmentation.
                options_raw_list = list(home.dashboard_sections)

            if options_raw_list is None:
                options_raw_list = list(DASHBOARD_DEFAULT_SECTIONS)

            # ok we want a section for those ones
            good_value = self.config_entry.data.get(CONF_DEVICE_DASHBOARD_SECTION, default_section)
            found_idx, options = map_section_selected_name_in_section_list(
                section_stored_name=good_value, section_list=options_raw_list, compute_options=True
            )

            if found_idx is None:
                good_value = DASHBOARD_NO_SECTION
            else:
                good_value = options[found_idx + 1]

            dashboard_section = {
                vol.Required(CONF_DEVICE_DASHBOARD_SECTION, default=good_value): selector.SelectSelector(
                    SelectSelectorConfig(
                        options=options,
                        mode=SelectSelectorMode.DROPDOWN,
                        translation_key=DASHBOARD_DEVICE_SECTION_TRANSLATION_KEY,
                    )
                )
            }
            sc.update(dashboard_section)

        if add_power_group_selector:
            data_handler = self.hass.data.get(DOMAIN, {}).get(DATA_HANDLER)
            if data_handler.home is not None and len(data_handler.home._all_dynamic_groups) > 1:
                # ok we can add it there is more than the home in the list
                # we will allow to select in the list of dynamic groups names
                default_group: str = "HOME"
                group_name_list: list[str] = []
                for group in data_handler.home._all_dynamic_groups:
                    if isinstance(group, QSHome):
                        default_group = f"default home root - {group.name}"
                    else:
                        if default_name == group.name and type == QSDynamicGroup.conf_type_name:
                            # do not add yourself...
                            pass
                        else:
                            group_name_list.append(group.name)
                if len(group_name_list) > 0:
                    options = [default_group]
                    options.extend(group_name_list)

                    sc.update(
                        {
                            vol.Required(
                                CONF_DEVICE_DYNAMIC_GROUP_NAME,
                                default=self.config_entry.data.get(CONF_DEVICE_DYNAMIC_GROUP_NAME, default_group),
                            ): SelectSelector(
                                SelectSelectorConfig(
                                    options=options,
                                    mode=SelectSelectorMode.DROPDOWN,
                                )
                            )
                        }
                    )

        if add_is_3p:
            sc.update(
                {
                    vol.Optional(CONF_IS_3P, default=self.config_entry.data.get(CONF_IS_3P, is_3p_default)): cv.boolean,
                }
            )

        if add_phase_number:
            sc.update(
                {
                    vol.Optional(
                        CONF_MONO_PHASE, description={"suggested_value": self.config_entry.data.get(CONF_MONO_PHASE)}
                    ): selector.NumberSelector(
                        selector.NumberSelectorConfig(min=1, max=3, step=1, mode=selector.NumberSelectorMode.BOX)
                    )
                }
            )

        if add_boost_only:
            sc.update(
                {
                    vol.Optional(
                        CONF_LOAD_IS_BOOST_ONLY, default=self.config_entry.data.get(CONF_LOAD_IS_BOOST_ONLY, False)
                    ): cv.boolean,
                }
            )

        if add_max_on_off:
            sc.update(
                {
                    vol.Optional(
                        CONF_NUM_MAX_ON_OFF,
                        description={"suggested_value": self.config_entry.data.get(CONF_NUM_MAX_ON_OFF)},
                    ): selector.NumberSelector(
                        selector.NumberSelectorConfig(
                            min=1,
                            step=1,
                            mode=selector.NumberSelectorMode.BOX,
                        )
                    ),
                }
            )

        if add_power_value_selector:
            sc.update(
                {
                    vol.Required(
                        CONF_POWER,
                        description={
                            "suggested_value": self.config_entry.data.get(CONF_POWER, add_power_value_selector)
                        },
                    ): selector.NumberSelector(
                        selector.NumberSelectorConfig(
                            min=0,
                            step=1,
                            mode=selector.NumberSelectorMode.BOX,
                            unit_of_measurement=UnitOfPower.WATT,
                        )
                    )
                }
            )

            measured = self.config_entry.data.get(f"measured_{CONF_POWER}")
            if measured is not None:
                placeholders[f"measured_{CONF_POWER}"] = f"{int(measured)} W"
            else:
                placeholders[f"measured_{CONF_POWER}"] = "-- W"

        if add_max_phase_amps_selector:
            sc.update(
                {
                    vol.Optional(
                        CONF_DYN_GROUP_MAX_PHASE_AMPS,
                        description={
                            "suggested_value": self.config_entry.data.get(
                                CONF_DYN_GROUP_MAX_PHASE_AMPS, add_max_phase_amps_selector
                            )
                        },
                    ): selector.NumberSelector(
                        selector.NumberSelectorConfig(
                            min=0,
                            step=1,
                            mode=selector.NumberSelectorMode.BOX,
                            unit_of_measurement=UnitOfElectricCurrent.AMPERE,
                        )
                    )
                }
            )

        if add_load_power_sensor:
            power_entities = selectable_power_entities(self.hass)
            if len(power_entities) > 0:
                self.add_entity_selector(
                    sc, CONF_ACCURATE_POWER_SENSOR, add_load_power_sensor_mandatory, entity_list=power_entities
                )

        if add_amps_sensors:
            amps_entities = selectable_amps_entities(self.hass)

            if len(amps_entities) > 0:
                self.add_entity_selector(sc, CONF_PHASE_1_AMPS_SENSOR, False, entity_list=amps_entities)
                self.add_entity_selector(sc, CONF_PHASE_2_AMPS_SENSOR, False, entity_list=amps_entities)
                self.add_entity_selector(sc, CONF_PHASE_3_AMPS_SENSOR, False, entity_list=amps_entities)

        if add_efficiency_selector:
            sc.update(
                {
                    vol.Optional(
                        CONF_DEVICE_EFFICIENCY,
                        description={
                            "suggested_value": self.config_entry.data.get(CONF_DEVICE_EFFICIENCY, efficiency_default)
                        },
                    ): selector.NumberSelector(
                        selector.NumberSelectorConfig(
                            min=1,
                            max=100,
                            step=1,
                            mode=selector.NumberSelectorMode.BOX,
                            unit_of_measurement=PERCENTAGE,
                        )
                    )
                }
            )

        if add_calendar:
            entities = selectable_calendar_entities(self.hass)
            if len(entities) > 0:
                self.add_entity_selector(sc, CONF_CALENDAR, False, entity_list=entities)

        if add_mobile_app:
            options = []
            # hass.services.has_service("notify", "mobile_app_loaded_late")
            for service_name in self.hass.services.async_services_for_domain(NOTIFY_DOMAIN):
                if "mobile" in service_name:
                    options.append(service_name)

            if options:
                default = self.config_entry.data.get(CONF_MOBILE_APP)

                if default:
                    keysc = vol.Optional(CONF_MOBILE_APP, description={"suggested_value": default})
                else:
                    keysc = vol.Optional(CONF_MOBILE_APP)

                sc.update(
                    {
                        keysc: SelectSelector(
                            SelectSelectorConfig(
                                options=options,
                                mode=SelectSelectorMode.DROPDOWN,
                            )
                        )
                    }
                )

                default = self.config_entry.data.get(CONF_MOBILE_APP_URL)
                if default is None:
                    sc.update(
                        {
                            vol.Optional(CONF_MOBILE_APP_URL): cv.string,
                        }
                    )
                else:
                    sc.update(
                        {
                            vol.Optional(CONF_MOBILE_APP_URL, description={"suggested_value": default}): cv.string,
                        }
                    )

        return sc, placeholders

    def get_all_charger_schema_base(self, type, add_load_power_sensor_mandatory) -> tuple[dict, dict]:

        sc, placeholders = self.get_common_schema(
            type=type,
            add_load_power_sensor=True,
            add_load_power_sensor_mandatory=add_load_power_sensor_mandatory,
            add_calendar=False,
            add_efficiency_selector=False,
            add_is_3p=True,
            add_power_group_selector=True,
            add_phase_number=True,
        )

        default = self.config_entry.data.get(CONF_CHARGER_LATITUDE)
        if default is None:
            sc.update(
                {
                    vol.Optional(CONF_CHARGER_LATITUDE): vol.Maybe(vol.Coerce(float)),
                }
            )
        else:
            sc.update(
                {
                    vol.Optional(CONF_CHARGER_LATITUDE, description={"suggested_value": default}): vol.Maybe(
                        vol.Coerce(float)
                    ),
                }
            )

        default = self.config_entry.data.get(CONF_CHARGER_LONGITUDE)
        if default is None:
            sc.update(
                {
                    vol.Optional(CONF_CHARGER_LONGITUDE): vol.Maybe(vol.Coerce(float)),
                }
            )
        else:
            sc.update(
                {
                    vol.Optional(CONF_CHARGER_LONGITUDE, description={"suggested_value": default}): vol.Maybe(
                        vol.Coerce(float)
                    ),
                }
            )

        sc.update(
            {
                vol.Optional(
                    CONF_CHARGER_MAX_CHARGE,
                    description={"suggested_value": self.config_entry.data.get(CONF_CHARGER_MAX_CHARGE, 32)},
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=1,
                        step=1,
                        mode=selector.NumberSelectorMode.BOX,
                        unit_of_measurement=UnitOfElectricCurrent.AMPERE,
                    )
                ),
                vol.Optional(
                    CONF_CHARGER_MIN_CHARGE,
                    description={"suggested_value": self.config_entry.data.get(CONF_CHARGER_MIN_CHARGE, 6)},
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=1,
                        step=1,
                        mode=selector.NumberSelectorMode.BOX,
                        unit_of_measurement=UnitOfElectricCurrent.AMPERE,
                    )
                ),
            }
        )
        return sc, placeholders

    @abstractmethod
    async def async_entry_next(self, data, type):
        """Handle the next step based on user input."""
        data[DEVICE_TYPE] = type
        self.clean_data(data)
        return await self._async_entry_next(data)

    @abstractmethod
    async def _async_entry_next(self, data):
        """Handle the next step based on user input."""

    def clean_data(self, data):
        to_be_removed = []
        for k, v in data.items():
            if v is None:
                to_be_removed.append(k)
            else:
                key_to_be_reset = _get_entity_key_from_selector_key(k)
                if key_to_be_reset:
                    if v:
                        to_be_removed.append(key_to_be_reset)
                    data[k] = False
        for k in to_be_removed:
            data.pop(k)

    def get_entry_title(self, data):

        type = data.get(DEVICE_TYPE, None)
        if type is None:
            name = "unknown"
        else:
            name = LOAD_NAMES.get(type, "unknown")

        return f"{name}: {data.get(CONF_NAME, 'device')}"

    async def async_step_home(self, user_input=None):

        TYPE = QSHome.conf_type_name
        if user_input is not None:
            # do some stuff to update
            r = await self.async_entry_next(user_input, TYPE)
            return r

        sc_dict, placeholders = self.get_common_schema(
            type=TYPE, add_is_3p=True, add_max_phase_amps_selector=54, add_amps_sensors=True, add_load_power_sensor=True
        )

        sc_dict.update(
            {
                vol.Optional(
                    CONF_HOME_VOLTAGE,
                    description={"suggested_value": self.config_entry.data.get(CONF_HOME_VOLTAGE, 230)},
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=1,
                        step=1,
                        mode=selector.NumberSelectorMode.BOX,
                        unit_of_measurement=UnitOfElectricPotential.VOLT,
                    )
                )
            }
        )

        power_entities = selectable_power_entities(self.hass)
        if len(power_entities) > 0:
            self.add_entity_selector(sc_dict, CONF_GRID_POWER_SENSOR, False, entity_list=power_entities)
            sc_dict.update(
                {
                    vol.Optional(
                        CONF_GRID_POWER_SENSOR_INVERTED,
                        default=self.config_entry.data.get(CONF_GRID_POWER_SENSOR_INVERTED, False),
                    ): cv.boolean,
                }
            )

        self.add_entity_selector(
            sc_dict, CONF_OFF_GRID_ENTITY, False, domain=[SENSOR_DOMAIN, BINARY_SENSOR_DOMAIN, SWITCH_DOMAIN]
        )

        sc_dict.update(
            {
                vol.Optional(
                    CONF_OFF_GRID_STATE_VALUE,
                    description={"suggested_value": self.config_entry.data.get(CONF_OFF_GRID_STATE_VALUE, "")},
                ): cv.string,
                vol.Optional(
                    CONF_OFF_GRID_INVERTED, default=self.config_entry.data.get(CONF_OFF_GRID_INVERTED, False)
                ): cv.boolean,
            }
        )

        sc_dict.update(
            {
                vol.Required(
                    CONF_HOME_PEAK_PRICE,
                    description={"suggested_value": self.config_entry.data.get(CONF_HOME_PEAK_PRICE, 0.27)},
                ): float,
                vol.Required(
                    CONF_HOME_OFF_PEAK_PRICE,
                    description={"suggested_value": self.config_entry.data.get(CONF_HOME_OFF_PEAK_PRICE, 0.2068)},
                ): float,
                vol.Required(
                    CONF_HOME_START_OFF_PEAK_RANGE_1,
                    description={
                        "suggested_value": self.config_entry.data.get(CONF_HOME_START_OFF_PEAK_RANGE_1, "00:00:00")
                    },
                ): selector.TimeSelector(),
                vol.Required(
                    CONF_HOME_END_OFF_PEAK_RANGE_1,
                    description={
                        "suggested_value": self.config_entry.data.get(CONF_HOME_END_OFF_PEAK_RANGE_1, "00:00:00")
                    },
                ): selector.TimeSelector(),
                vol.Required(
                    CONF_HOME_START_OFF_PEAK_RANGE_2,
                    description={
                        "suggested_value": self.config_entry.data.get(CONF_HOME_START_OFF_PEAK_RANGE_2, "00:00:00")
                    },
                ): selector.TimeSelector(),
                vol.Required(
                    CONF_HOME_END_OFF_PEAK_RANGE_2,
                    description={
                        "suggested_value": self.config_entry.data.get(CONF_HOME_END_OFF_PEAK_RANGE_2, "00:00:00")
                    },
                ): selector.TimeSelector(),
            }
        )

        # BH (post-QS-195): slot defaults come from the LIVE
        # `home.dashboard_sections`, which `QSHome.__init__` populates
        # with every bundled default in `DASHBOARD_DEFAULT_SECTIONS`
        # (minus `CONF_DASHBOARD_SECTIONS_USER_REMOVED`) plus any
        # custom user sections, in canonical const order. Reading from
        # the live list (instead of by-index against stale persisted
        # slot keys) eliminates the QS-195 "multiple times others"
        # bug AND surfaces newly-introduced bundled sections (e.g.
        # `water_boilers`, `radiators`) for users whose persisted
        # config pre-dates those releases. Falling back to const
        # defaults only applies when no home is available (very early
        # flow state, brand-new install).
        sections_source: list[tuple[str, str]] = list(DASHBOARD_DEFAULT_SECTIONS)
        data_handler = self.hass.data.get(DOMAIN, {}).get(DATA_HANDLER)
        if data_handler is not None and data_handler.home is not None and data_handler.home.dashboard_sections:
            sections_source = list(data_handler.home.dashboard_sections)

        for i in range(0, DASHBOARD_NUM_SECTION_MAX):
            key_section_name = f"{CONF_DASHBOARD_SECTION_NAME}_{i}"
            key_section_icon = f"{CONF_DASHBOARD_SECTION_ICON}_{i}"

            default_section_name: str | None = None
            default_section_icon: str | None = None
            if i < len(sections_source):
                default_section_name = sections_source[i][0]
                default_section_icon = sections_source[i][1]

            sc_dict.update(
                {
                    vol.Optional(
                        key_section_name,
                        description={"suggested_value": default_section_name},
                    ): cv.string,
                    vol.Optional(
                        key_section_icon,
                        description={"suggested_value": default_section_icon},
                    ): cv.string,
                }
            )

        schema = vol.Schema(sc_dict)

        return self.async_show_form(step_id=TYPE, data_schema=schema, description_placeholders=placeholders)

    async def async_step_solar(self, user_input=None):

        TYPE = QSSolar.conf_type_name
        from .const import CONF_SOLAR_PROVIDER_DOMAIN, CONF_SOLAR_PROVIDER_NAME

        if user_input is not None:
            # Convert multi-select domain list to provider dicts with auto-names

            domain_list = user_input.pop(CONF_SOLAR_FORECAST_PROVIDERS, None)
            if domain_list:
                domain_labels = {
                    SOLCAST_SOLAR_DOMAIN: "Solcast",
                    OPEN_METEO_SOLAR_DOMAIN: "Open-Meteo",
                    FORECAST_SOLAR_DOMAIN: "Forecast.Solar",
                }
                providers = []
                for domain in domain_list:
                    label = domain_labels.get(domain, domain)
                    providers.append({CONF_SOLAR_PROVIDER_DOMAIN: domain, CONF_SOLAR_PROVIDER_NAME: label})
                user_input[CONF_SOLAR_FORECAST_PROVIDERS] = providers
            # Remove old single-provider key if present
            user_input.pop(CONF_SOLAR_FORECAST_PROVIDER, None)

            r = await self.async_entry_next(user_input, TYPE)
            return r

        sc_dict, placeholders = self.get_common_schema(type=TYPE, add_amps_sensors=True)

        power_entities = selectable_power_entities(self.hass)
        if len(power_entities) > 0:
            self.add_entity_selector(
                sc_dict, CONF_SOLAR_INVERTER_ACTIVE_POWER_SENSOR, False, entity_list=power_entities
            )
            self.add_entity_selector(sc_dict, CONF_SOLAR_INVERTER_INPUT_POWER_SENSOR, False, entity_list=power_entities)

        solcast_entries = self.hass.data.get(SOLCAST_SOLAR_DOMAIN, {})
        options = []
        if solcast_entries:
            options.append(SelectOptionDict(value=SOLCAST_SOLAR_DOMAIN, label="Solcast"))

        open_solar_entries = self.hass.data.get(OPEN_METEO_SOLAR_DOMAIN, {})
        if open_solar_entries:
            options.append(SelectOptionDict(value=OPEN_METEO_SOLAR_DOMAIN, label="Open Meteo Forecast"))

        forecast_solar_entries = self.hass.config_entries.async_entries(FORECAST_SOLAR_DOMAIN)
        if forecast_solar_entries:
            options.append(SelectOptionDict(value=FORECAST_SOLAR_DOMAIN, label="Forecast.Solar"))

        if options:
            # Multi-select: store as list of selected domains
            raw_providers = self.config_entry.data.get(CONF_SOLAR_FORECAST_PROVIDERS)
            available_domains = {opt["value"] for opt in options}
            if raw_providers is not None:
                # New format is list of dicts; extract domain strings for the selector
                default = [p[CONF_SOLAR_PROVIDER_DOMAIN] if isinstance(p, dict) else p for p in raw_providers]
                default = [d for d in default if d in available_domains]
            else:
                # Migration: convert old single-provider to list
                old_single = self.config_entry.data.get(CONF_SOLAR_FORECAST_PROVIDER)
                default = [old_single] if old_single else None

            if default:
                keysc = vol.Optional(CONF_SOLAR_FORECAST_PROVIDERS, description={"suggested_value": default})
            else:
                keysc = vol.Optional(CONF_SOLAR_FORECAST_PROVIDERS)

            sc_dict.update(
                {
                    keysc: SelectSelector(
                        SelectSelectorConfig(
                            options=options,
                            mode=SelectSelectorMode.LIST,
                            multiple=True,
                        )
                    )
                }
            )

        # Additional solar plant parameters
        default = self.config_entry.data.get(CONF_SOLAR_MAX_OUTPUT_POWER_VALUE)
        if default:
            sc_key = vol.Optional(CONF_SOLAR_MAX_OUTPUT_POWER_VALUE, description={"suggested_value": default})
        else:
            sc_key = vol.Optional(CONF_SOLAR_MAX_OUTPUT_POWER_VALUE)

        sc_dict[sc_key] = selector.NumberSelector(
            selector.NumberSelectorConfig(
                min=0,
                mode=selector.NumberSelectorMode.BOX,
                unit_of_measurement=UnitOfPower.WATT,
            )
        )

        default = self.config_entry.data.get(CONF_SOLAR_MAX_PHASE_AMPS)
        if default:
            sc_key = vol.Optional(CONF_SOLAR_MAX_PHASE_AMPS, description={"suggested_value": default})
        else:
            sc_key = vol.Optional(CONF_SOLAR_MAX_PHASE_AMPS)

        sc_dict[sc_key] = selector.NumberSelector(
            selector.NumberSelectorConfig(
                min=0,
                step=1,
                mode=selector.NumberSelectorMode.BOX,
                unit_of_measurement=UnitOfElectricCurrent.AMPERE,
            )
        )

        schema = vol.Schema(sc_dict)

        return self.async_show_form(step_id=TYPE, data_schema=schema, description_placeholders=placeholders)

    async def async_step_charger_generic(self, user_input=None):

        TYPE = QSChargerGeneric.conf_type_name
        if user_input is not None:
            # do sotme stuff to update
            r = await self.async_entry_next(user_input, TYPE)
            return r

        sc_dict, placeholders = self.get_all_charger_schema_base(type=TYPE, add_load_power_sensor_mandatory=True)
        self.add_entity_selector(sc_dict, CONF_CHARGER_PLUGGED, True, domain=[BINARY_SENSOR_DOMAIN])
        self.add_entity_selector(sc_dict, CONF_CHARGER_MAX_CHARGING_CURRENT_NUMBER, True, domain=[NUMBER_DOMAIN])
        self.add_entity_selector(sc_dict, CONF_CHARGER_PAUSE_RESUME_SWITCH, True, domain=[SWITCH_DOMAIN])
        self.add_entity_selector(sc_dict, CONF_CHARGER_THREE_TO_ONE_PHASE_SWITCH, False, domain=[SWITCH_DOMAIN])

        schema = vol.Schema(sc_dict)

        return self.async_show_form(step_id=TYPE, data_schema=schema, description_placeholders=placeholders)

    async def async_step_charger_ocpp(self, user_input=None):

        TYPE = QSChargerOCPP.conf_type_name
        if user_input is not None:
            # do sotme stuff to update
            r = await self.async_entry_next(user_input, TYPE)
            return r

        sc_dict, placeholders = self.get_all_charger_schema_base(type=TYPE, add_load_power_sensor_mandatory=False)

        default = self.config_entry.data.get(CONF_CHARGER_DEVICE_OCPP)
        if default is None:
            key_sc = vol.Required(CONF_CHARGER_DEVICE_OCPP)
        else:
            key_sc = vol.Required(CONF_CHARGER_DEVICE_OCPP, description={"suggested_value": default})

        sc_dict[key_sc] = selector.DeviceSelector(selector.DeviceSelectorConfig(integration="ocpp"))
        schema = vol.Schema(sc_dict)

        return self.async_show_form(step_id=TYPE, data_schema=schema, description_placeholders=placeholders)

    async def async_step_charger_wallbox(self, user_input=None):

        TYPE = QSChargerWallbox.conf_type_name
        if user_input is not None:
            # do sotme stuff to update
            r = await self.async_entry_next(user_input, TYPE)
            return r
        sc_dict, placeholders = self.get_all_charger_schema_base(type=TYPE, add_load_power_sensor_mandatory=False)

        default = self.config_entry.data.get(CONF_CHARGER_DEVICE_WALLBOX)
        if default is None:
            key_sc = vol.Required(CONF_CHARGER_DEVICE_WALLBOX)
        else:
            key_sc = vol.Required(CONF_CHARGER_DEVICE_WALLBOX, description={"suggested_value": default})

        sc_dict[key_sc] = selector.DeviceSelector(selector.DeviceSelectorConfig(integration="wallbox"))
        schema = vol.Schema(sc_dict)

        return self.async_show_form(step_id=TYPE, data_schema=schema, description_placeholders=placeholders)

    async def async_step_battery(self, user_input=None):

        TYPE = QSBattery.conf_type_name
        errors: dict[str, str] = {}

        # QS-457 D10: the 3-phase default follows the home's CONFIGURED flag
        data_handler = self.hass.data.get(DOMAIN, {}).get(DATA_HANDLER)
        home = data_handler.home if data_handler is not None else None
        home_3p = bool(home.configured_3p) if home is not None else False

        if user_input is not None:
            # the domain model clamps the floor anyway, but surface a clear error
            # when the user asks for a floor ABOVE the maximum discharge power.
            # floor == max is deliberately allowed: it degenerates to always
            # discharging up to the max (CMD_GREEN_CHARGE_ONLY behaves like
            # CMD_GREEN_CHARGE_AND_DISCHARGE), a legitimate "never limit" choice.
            floor = user_input.get(CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE)
            max_discharge = user_input.get(CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE)
            if floor is not None and max_discharge is not None and float(floor) > float(max_discharge):
                errors[CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE] = "min_discharge_above_max"
            battery_3p = bool(user_input.get(CONF_IS_3P, False))
            battery_phase = user_input.get(CONF_MONO_PHASE)
            if home_3p:
                # a single-phase battery on a 3-phase home must say which phase it is on
                if not battery_3p and battery_phase is None:
                    errors[CONF_MONO_PHASE] = "battery_phase_required"
            elif home is not None:
                # a single-phase home only budgets its own phase (not configurable, follows the
                # home at runtime): a 3-phase battery or an explicit phase would never fit (F-013)
                if battery_3p:
                    errors[CONF_IS_3P] = "battery_phase_mismatch"
                elif battery_phase is not None:
                    errors[CONF_MONO_PHASE] = "battery_phase_mismatch"
            if not errors:
                r = await self.async_entry_next(user_input, TYPE)
                return r

        sc_dict, placeholders = self.get_common_schema(
            type=TYPE,
            add_efficiency_selector=True,
            efficiency_default=BATTERY_DEFAULT_EFFICIENCY_PERCENT,
            add_is_3p=True,
            is_3p_default=home_3p,
            add_phase_number=True,
        )

        sc_dict.update(
            {
                vol.Optional(
                    CONF_BATTERY_IS_DC_COUPLED, default=self.config_entry.data.get(CONF_BATTERY_IS_DC_COUPLED, False)
                ): cv.boolean,
            }
        )

        power_entities = selectable_power_entities(self.hass)
        if len(power_entities) > 0:
            self.add_entity_selector(sc_dict, CONF_BATTERY_CHARGE_DISCHARGE_SENSOR, False, entity_list=power_entities)

        number_entites = selectable_power_entities(self.hass, domains=[NUMBER_DOMAIN])
        if len(number_entites) > 0:
            self.add_entity_selector(
                sc_dict, CONF_BATTERY_MAX_DISCHARGE_POWER_NUMBER, False, entity_list=number_entites
            )
            self.add_entity_selector(sc_dict, CONF_BATTERY_MAX_CHARGE_POWER_NUMBER, False, entity_list=number_entites)
            self.add_entity_selector(
                sc_dict, CONF_BATTERY_CHARGE_FROM_GRID_POWER_NUMBER, False, entity_list=number_entites
            )

        percent_entities = selectable_percent_sensor_entities(self.hass)
        if len(percent_entities) > 0:
            self.add_entity_selector(sc_dict, CONF_BATTERY_CHARGE_PERCENT_SENSOR, False, entity_list=percent_entities)

        sc_dict.update(
            {
                vol.Required(
                    CONF_BATTERY_CAPACITY,
                    description={"suggested_value": self.config_entry.data.get(CONF_BATTERY_CAPACITY, 0)},
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=1,
                        mode=selector.NumberSelectorMode.BOX,
                        unit_of_measurement=UnitOfEnergy.WATT_HOUR,
                    )
                ),
                vol.Required(
                    CONF_BATTERY_MIN_CHARGE_PERCENT,
                    description={"suggested_value": self.config_entry.data.get(CONF_BATTERY_MIN_CHARGE_PERCENT, 0)},
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0,
                        max=100,
                        step=1,
                        mode=selector.NumberSelectorMode.BOX,
                        unit_of_measurement=PERCENTAGE,
                    )
                ),
                vol.Required(
                    CONF_BATTERY_MAX_CHARGE_PERCENT,
                    description={"suggested_value": self.config_entry.data.get(CONF_BATTERY_MAX_CHARGE_PERCENT, 100)},
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0,
                        max=100,
                        step=1,
                        mode=selector.NumberSelectorMode.BOX,
                        unit_of_measurement=PERCENTAGE,
                    )
                ),
                vol.Required(
                    CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE,
                    description={
                        "suggested_value": self.config_entry.data.get(CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE, 0)
                    },
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0,
                        mode=selector.NumberSelectorMode.BOX,
                        unit_of_measurement=UnitOfPower.WATT,
                    )
                ),
                vol.Required(
                    CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE,
                    description={
                        "suggested_value": self.config_entry.data.get(CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE, 0)
                    },
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0,
                        mode=selector.NumberSelectorMode.BOX,
                        unit_of_measurement=UnitOfPower.WATT,
                    )
                ),
                vol.Required(
                    CONF_BATTERY_MAX_CHARGE_POWER_VALUE,
                    description={"suggested_value": self.config_entry.data.get(CONF_BATTERY_MAX_CHARGE_POWER_VALUE, 0)},
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0,
                        mode=selector.NumberSelectorMode.BOX,
                        unit_of_measurement=UnitOfPower.WATT,
                    )
                ),
            }
        )

        schema = vol.Schema(sc_dict)

        return self.async_show_form(
            step_id=TYPE, data_schema=schema, description_placeholders=placeholders, errors=errors
        )

    async def async_step_car(self, user_input=None):

        orig_dampening = self.config_entry.data.get(CONF_CAR_CUSTOM_POWER_CHARGE_VALUES, False)

        TYPE = QSCar.conf_type_name
        do_force_dampening = False

        min_charge = self.config_entry.data.get(CONF_CAR_CHARGER_MIN_CHARGE, 6)
        max_charge = self.config_entry.data.get(CONF_CAR_CHARGER_MAX_CHARGE, 32)

        if user_input is not None:
            if "force_dampening" in user_input:
                do_force_dampening = True
            else:
                # do some stuff to update
                new_dampening = user_input.get(CONF_CAR_CUSTOM_POWER_CHARGE_VALUES, False)
                user_input[DEVICE_TYPE] = TYPE

                # Check if we need to regenerate dampening fields
                charge_values_changed = (
                    user_input.get(CONF_CAR_CHARGER_MIN_CHARGE, 0) != min_charge
                    or user_input.get(CONF_CAR_CHARGER_MAX_CHARGE, 0) != max_charge
                )

                # Only force dampening redisplay if:
                # 1. Dampening is being newly enabled, OR
                # 2. Dampening was already enabled AND charge values changed (need new range)
                need_dampening_redisplay = (orig_dampening is False and new_dampening is True) or (
                    orig_dampening is True and new_dampening is True and charge_values_changed
                )

                if need_dampening_redisplay:
                    # Preserve runtime-saved measured values while dropping any
                    # optional field the user cleared in this (Pass 1) form —
                    # `_last_optional_keys` still reflects the just-submitted
                    # schema, so the clear can't be revived by Pass 2 (QS-251).
                    merged = self._merge_with_cleared(self.config_entry.data, user_input)
                    self.hass.config_entries.async_update_entry(self.config_entry, data=merged)
                    return await self.async_step_car({"force_dampening": True})

                r = await self.async_entry_next(user_input, TYPE)
                return r

        sc_dict, placeholders = self.get_common_schema(
            type=TYPE, add_calendar=True, add_mobile_app=False, add_efficiency_selector=True
        )

        # sc_dict.update(
        #    {
        #        vol.Optional(CONF_CAR_IS_INVITED, default=self.config_entry.data.get(CONF_CAR_IS_INVITED, False)):
        #            cv.boolean,
        #    }
        # )

        self.add_entity_selector(sc_dict, CONF_CAR_PLUGGED, False, domain=[BINARY_SENSOR_DOMAIN])
        self.add_entity_selector(sc_dict, CONF_CAR_TRACKER, False, domain=[DEVICE_TRACKER_DOMAIN])

        percent_entities = selectable_percent_sensor_entities(self.hass)
        if len(percent_entities) > 0:
            self.add_entity_selector(sc_dict, CONF_CAR_CHARGE_PERCENT_SENSOR, False, entity_list=percent_entities)

        num_percent_entity = selectable_percent_number_entities(self.hass)
        if len(num_percent_entity) > 0:
            self.add_entity_selector(sc_dict, CONF_CAR_CHARGE_PERCENT_MAX_NUMBER, False, entity_list=num_percent_entity)
            if (
                self.config_entry.data.get(CONF_CAR_CHARGE_PERCENT_MAX_NUMBER_STEPS) is None
                or self.config_entry.data.get(CONF_CAR_CHARGE_PERCENT_MAX_NUMBER_STEPS) == ""
            ):
                sc_dict.update(
                    {
                        vol.Optional(CONF_CAR_CHARGE_PERCENT_MAX_NUMBER_STEPS): cv.string,
                    }
                )

            else:
                sc_dict.update(
                    {
                        vol.Optional(
                            CONF_CAR_CHARGE_PERCENT_MAX_NUMBER_STEPS,
                            description={
                                "suggested_value": self.config_entry.data.get(
                                    CONF_CAR_CHARGE_PERCENT_MAX_NUMBER_STEPS, ""
                                )
                            },
                        ): cv.string,
                    }
                )

        # Odometer sensor: only length units
        length_entities = selectable_length_sensor_entities(self.hass)
        if len(length_entities) > 0:
            self.add_entity_selector(sc_dict, CONF_CAR_ODOMETER_SENSOR, False, entity_list=length_entities)

        # Estimated range sensor: only length units
        if len(length_entities) > 0:
            self.add_entity_selector(sc_dict, CONF_CAR_ESTIMATED_RANGE_SENSOR, False, entity_list=length_entities)

        sc_dict.update(
            {
                vol.Optional(
                    CONF_CAR_BATTERY_CAPACITY,
                    description={"suggested_value": self.config_entry.data.get(CONF_CAR_BATTERY_CAPACITY, 0)},
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=1,
                        mode=selector.NumberSelectorMode.BOX,
                        unit_of_measurement=UnitOfEnergy.WATT_HOUR,
                    )
                ),
                vol.Optional(
                    CONF_CAR_CHARGER_MIN_CHARGE,
                    description={"suggested_value": self.config_entry.data.get(CONF_CAR_CHARGER_MIN_CHARGE, 6)},
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=1,
                        step=1,
                        mode=selector.NumberSelectorMode.BOX,
                        unit_of_measurement=UnitOfElectricCurrent.AMPERE,
                    )
                ),
                vol.Optional(
                    CONF_CAR_CHARGER_MAX_CHARGE,
                    description={"suggested_value": self.config_entry.data.get(CONF_CAR_CHARGER_MAX_CHARGE, 32)},
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=1,
                        step=1,
                        mode=selector.NumberSelectorMode.BOX,
                        unit_of_measurement=UnitOfElectricCurrent.AMPERE,
                    )
                ),
                vol.Optional(
                    CONF_DEFAULT_CAR_CHARGE,
                    description={"suggested_value": int(self.config_entry.data.get(CONF_DEFAULT_CAR_CHARGE, 100))},
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0,
                        max=100,
                        step=1,
                        mode=selector.NumberSelectorMode.BOX,
                        unit_of_measurement=PERCENTAGE,
                    )
                ),
                vol.Optional(
                    CONF_MINIMUM_OK_CAR_CHARGE,
                    description={"suggested_value": int(self.config_entry.data.get(CONF_MINIMUM_OK_CAR_CHARGE, 30))},
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0,
                        max=100,
                        step=1,
                        mode=selector.NumberSelectorMode.BOX,
                        unit_of_measurement=PERCENTAGE,
                    )
                ),
                vol.Optional(
                    CONF_CAR_CUSTOM_POWER_CHARGE_VALUES,
                    default=self.config_entry.data.get(CONF_CAR_CUSTOM_POWER_CHARGE_VALUES, False),
                ): cv.boolean,
            }
        )

        if do_force_dampening is True or orig_dampening is True:
            sc_dict[
                vol.Optional(
                    CONF_CAR_IS_CUSTOM_POWER_CHARGE_VALUES_3P,
                    default=self.config_entry.data.get(CONF_CAR_IS_CUSTOM_POWER_CHARGE_VALUES_3P, False),
                )
            ] = cv.boolean

            for a in range(int(min_charge), int(max_charge) + 1):
                sc_dict[
                    vol.Optional(
                        f"charge_{a}", description={"suggested_value": self.config_entry.data.get(f"charge_{a}")}
                    )
                ] = selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0,
                        step=1,
                        mode=selector.NumberSelectorMode.BOX,
                        unit_of_measurement=UnitOfPower.WATT,
                    )
                )

        schema = vol.Schema(sc_dict)

        home_voltage = 230
        for entry in self.hass.config_entries.async_entries(DOMAIN):
            if entry.data.get(DEVICE_TYPE) == CONF_TYPE_NAME_QSHome:
                home_voltage = entry.data.get(CONF_HOME_VOLTAGE, 230)
                break

        is_3p = self.config_entry.data.get(CONF_CAR_IS_CUSTOM_POWER_CHARGE_VALUES_3P, False)
        phase_mult = 3 if is_3p else 1

        for a in range(1, 33):
            theoretical = int(home_voltage * a * phase_mult)
            placeholders[f"theoretical_charge_{a}"] = f"{theoretical} W"

            measured = self.config_entry.data.get(f"measured_charge_{a}")
            if measured is not None:
                placeholders[f"measured_charge_{a}"] = f"{int(measured)} W"
            else:
                placeholders[f"measured_charge_{a}"] = "-- W"

        return self.async_show_form(step_id=TYPE, data_schema=schema, description_placeholders=placeholders)

    async def async_step_person(self, user_input=None):
        """Configure a QSPerson instance."""
        TYPE = QSPerson.conf_type_name

        if user_input is not None:
            # Process user input
            user_input[DEVICE_TYPE] = TYPE
            r = await self.async_entry_next(user_input, TYPE)
            return r

        sc_dict, placeholders = self.get_common_schema(type=TYPE, add_mobile_app=True)

        # Person entity selector
        person_entities = [ent.entity_id for ent in self.hass.states.async_all([PERSON_DOMAIN])]

        if len(person_entities) > 0:
            self.add_entity_selector(sc_dict, CONF_PERSON_PERSON_ENTITY, True, entity_list=person_entities)
        else:
            # No person entities available
            return self.async_abort(reason="no_person_entities")

        self.add_entity_selector(sc_dict, CONF_PERSON_TRACKER, False, domain=[DEVICE_TRACKER_DOMAIN])

        # Get list of available cars from the data handler
        # Exclude invited cars (guest cars) as they shouldn't be assigned to specific people
        data_handler = self.hass.data.get(DOMAIN, {}).get(DATA_HANDLER)
        car_options = []
        if data_handler and data_handler.home:
            cars = getattr(data_handler.home, "_cars", [])
            # Only include cars that are not invited (guest) cars
            car_options = [car.name for car in cars if not getattr(car, "car_is_invited", False)]

        # Authorized cars - multi-select
        if car_options:
            default_authorized = self.config_entry.data.get(CONF_PERSON_AUTHORIZED_CARS, [])
            sc_dict.update(
                {
                    vol.Optional(
                        CONF_PERSON_AUTHORIZED_CARS, description={"suggested_value": default_authorized}
                    ): selector.SelectSelector(
                        selector.SelectSelectorConfig(
                            options=car_options,
                            multiple=True,
                            mode=selector.SelectSelectorMode.DROPDOWN,
                        )
                    )
                }
            )

            # Preferred car - single select from authorized cars
            default_preferred = self.config_entry.data.get(CONF_PERSON_PREFERRED_CAR)
            if default_preferred:
                sc_dict.update(
                    {
                        vol.Optional(
                            CONF_PERSON_PREFERRED_CAR, description={"suggested_value": default_preferred}
                        ): selector.SelectSelector(
                            selector.SelectSelectorConfig(
                                options=car_options,
                                mode=selector.SelectSelectorMode.DROPDOWN,
                            )
                        )
                    }
                )
            else:
                sc_dict.update(
                    {
                        vol.Optional(CONF_PERSON_PREFERRED_CAR): selector.SelectSelector(
                            selector.SelectSelectorConfig(
                                options=car_options,
                                mode=selector.SelectSelectorMode.DROPDOWN,
                            )
                        )
                    }
                )

        # Notification time - time selector for daily notification
        default_time = self.config_entry.data.get(CONF_PERSON_NOTIFICATION_TIME)
        if default_time:
            sc_dict.update(
                {
                    vol.Optional(
                        CONF_PERSON_NOTIFICATION_TIME, description={"suggested_value": default_time}
                    ): selector.TimeSelector()
                }
            )
        else:
            sc_dict.update({vol.Optional(CONF_PERSON_NOTIFICATION_TIME): selector.TimeSelector()})

        schema = vol.Schema(sc_dict)

        return self.async_show_form(step_id=TYPE, data_schema=schema, description_placeholders=placeholders)

    async def async_step_heat_pump(self, user_input=None):
        """Configure a QSHeatPump instance."""
        TYPE = QSHeatPump.conf_type_name

        if user_input is not None:
            # Process user input
            user_input[DEVICE_TYPE] = TYPE
            r = await self.async_entry_next(user_input, TYPE)
            return r

        sc_dict, placeholders = self.get_common_schema(
            type=TYPE,
            add_power_value_selector=2000,
            add_load_power_sensor=True,
            add_is_3p=True,
            add_power_group_selector=True,
            add_max_on_off=True,
            add_amps_sensors=True,
            add_phase_number=True,
        )

        schema = vol.Schema(sc_dict)

        return self.async_show_form(step_id=TYPE, data_schema=schema, description_placeholders=placeholders)

    async def async_step_pool(self, user_input=None):

        TYPE = QSPool.conf_type_name
        if user_input is not None:
            # do some stuff to update
            for min_temp, max_temp, default in POOL_TEMP_STEPS:
                if user_input.get(f"water_temp_{max_temp}", -1) == -1:
                    user_input[f"water_temp_{max_temp}"] = default

            r = await self.async_entry_next(user_input, TYPE)
            return r

        sc_dict, placeholders = self.get_common_schema(
            type=TYPE,
            add_power_value_selector=1500,
            add_load_power_sensor=True,
            add_calendar=False,
            add_power_group_selector=True,
            add_max_on_off=True,
        )

        self.add_entity_selector(sc_dict, CONF_SWITCH, True, domain=[SWITCH_DOMAIN])

        temperature_entities = selectable_temperature_entities(self.hass)
        if len(temperature_entities) > 0:
            self.add_entity_selector(sc_dict, CONF_POOL_TEMPERATURE_SENSOR, True, entity_list=temperature_entities)

        for min_temp, max_temp, default in POOL_TEMP_STEPS:
            sc_dict[
                vol.Optional(
                    f"water_temp_{max_temp}",
                    description={"suggested_value": self.config_entry.data.get(f"water_temp_{max_temp}", default)},
                )
            ] = selector.NumberSelector(
                selector.NumberSelectorConfig(
                    min=-1,
                    step=1,
                    max=24,
                    mode=selector.NumberSelectorMode.BOX,
                    unit_of_measurement=UnitOfTime.HOURS,
                )
            )

        schema = vol.Schema(sc_dict)

        return self.async_show_form(step_id=TYPE, data_schema=schema, description_placeholders=placeholders)

    async def async_step_water_boiler(self, user_input=None):
        """Configure a QSWaterBoiler instance.

        Mirror of async_step_on_off_duration — keep both schemas in
        lock-step. Water boiler intentionally inherits the same field
        set, plus an optional water-tank temperature sensor.
        """
        TYPE = QSWaterBoiler.conf_type_name

        # S1: `self.config_entry` may not yet exist during the INITIAL
        # creation flow. The `hasattr` guard restores the safety net.
        stored_temp_sensor = (
            self.config_entry.data.get(CONF_WATER_BOILER_TEMPERATURE_SENSOR)
            if hasattr(self, "config_entry") and self.config_entry is not None
            else None
        )

        if user_input is not None:
            # QS-251 — the generic clear-on-absence path in the options-flow
            # terminal save now drops a cleared `CONF_WATER_BOILER_TEMPERATURE_SENSOR`
            # (the field was rendered but omitted from the submission), so the
            # former per-field `setdefault("")` band-aid is no longer needed.
            # `QSWaterBoiler.__init__`'s WF-3 still normalises a stored `""` to
            # `None` for any pre-existing entry.
            return await self.async_entry_next(user_input, TYPE)

        sc_dict, placeholders = self.get_common_schema(
            type=TYPE,
            add_power_value_selector=1500,
            add_load_power_sensor=True,
            add_calendar=True,
            add_boost_only=True,
            add_power_group_selector=True,
            add_max_on_off=True,
        )

        self.add_entity_selector(sc_dict, CONF_SWITCH, True, domain=[SWITCH_DOMAIN])

        # Surface the field even when no live temperature entities remain, so
        # a previously-configured sensor that HA has since dropped is still
        # shown (with the stored id in the selector) and the user can replace
        # or clear it — clearing then persists via the generic clear-on-absence
        # path (QS-251).
        temperature_entities = selectable_temperature_entities(self.hass)
        entity_list = list(temperature_entities)
        if stored_temp_sensor and stored_temp_sensor not in entity_list:
            entity_list.append(stored_temp_sensor)
        if entity_list:
            self.add_entity_selector(
                sc_dict,
                CONF_WATER_BOILER_TEMPERATURE_SENSOR,
                False,
                entity_list=entity_list,
            )

        schema = vol.Schema(sc_dict)

        return self.async_show_form(step_id=TYPE, data_schema=schema, description_placeholders=placeholders)

    async def async_step_on_off_duration(self, user_input=None):

        TYPE = QSOnOffDuration.conf_type_name
        if user_input is not None:
            # do sotme stuff to update
            r = await self.async_entry_next(user_input, TYPE)
            return r

        sc_dict, placeholders = self.get_common_schema(
            type=TYPE,
            add_power_value_selector=1000,
            add_load_power_sensor=True,
            add_calendar=True,
            add_boost_only=True,
            add_power_group_selector=True,
            add_max_on_off=True,
        )

        self.add_entity_selector(sc_dict, CONF_SWITCH, True, domain=[SWITCH_DOMAIN])

        schema = vol.Schema(sc_dict)

        return self.async_show_form(step_id=TYPE, data_schema=schema, description_placeholders=placeholders)

    async def async_step_climate(self, user_input=None):

        TYPE = QSClimateDuration.conf_type_name

        if user_input is not None:
            # do some stuff to update
            if "force_climate" in user_input:
                pass
            else:
                orig_climate_entity = self.config_entry.data.get(CONF_CLIMATE)
                if (
                    user_input.get(CONF_CLIMATE) != orig_climate_entity
                    or user_input.get(CONF_CLIMATE_HVAC_MODE_OFF) is None
                    or user_input.get(CONF_CLIMATE_HVAC_MODE_ON) is None
                ):
                    # we need to force to come back to reselect the hvac modes.
                    # Preserve runtime-saved measured values while dropping any
                    # optional field the user cleared in this (Pass 1) form so
                    # the clear survives the Pass 2 re-render (QS-251).
                    merged = self._merge_with_cleared(self.config_entry.data, user_input)
                    self.config_entry.data = merged
                    return await self.async_step_climate({"force_climate": True})

                r = await self.async_entry_next(user_input, TYPE)
                return r

        sc_dict, placeholders = self.get_common_schema(
            type=TYPE,
            add_power_value_selector=1000,
            add_load_power_sensor=True,
            add_calendar=True,
            add_boost_only=True,
            add_power_group_selector=True,
            add_max_on_off=True,
        )

        self.add_entity_selector(sc_dict, CONF_CLIMATE, True, domain=[CLIMATE_DOMAIN])

        climate_entity = self.config_entry.data.get(CONF_CLIMATE)

        if climate_entity is not None:
            hvac_modes = get_hvac_modes(self.hass, climate_entity)

            sc_dict.update(
                {
                    vol.Required(
                        CONF_CLIMATE_HVAC_MODE_OFF, default=self.config_entry.data.get(CONF_CLIMATE_HVAC_MODE_OFF)
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=hvac_modes,
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    )
                }
            )
            sc_dict.update(
                {
                    vol.Required(
                        CONF_CLIMATE_HVAC_MODE_ON, default=self.config_entry.data.get(CONF_CLIMATE_HVAC_MODE_ON)
                    ): SelectSelector(
                        SelectSelectorConfig(
                            options=hvac_modes,
                            mode=SelectSelectorMode.DROPDOWN,
                        )
                    )
                }
            )

        # Get list of available heat pumps from the data handler.
        # BH-C — use the canonical `QSHome.get_heat_pumps()` accessor
        # (added by M3) rather than the legacy `_heat_pumps` private
        # attribute lookup.
        data_handler = self.hass.data.get(DOMAIN, {}).get(DATA_HANDLER)
        heat_pump_options = []
        if data_handler and data_handler.home:
            heat_pump_options = [hp.name for hp in data_handler.home.get_heat_pumps()]

        if heat_pump_options:
            default_heat_pump = self.config_entry.data.get(CONF_DEVICE_TO_PILOT_NAME)
            if default_heat_pump:
                sc_dict.update(
                    {
                        vol.Optional(
                            CONF_DEVICE_TO_PILOT_NAME, description={"suggested_value": default_heat_pump}
                        ): selector.SelectSelector(
                            selector.SelectSelectorConfig(
                                options=heat_pump_options,
                                mode=selector.SelectSelectorMode.DROPDOWN,
                            )
                        )
                    }
                )
            else:
                sc_dict.update(
                    {
                        vol.Optional(CONF_DEVICE_TO_PILOT_NAME): selector.SelectSelector(
                            selector.SelectSelectorConfig(
                                options=heat_pump_options,
                                mode=selector.SelectSelectorMode.DROPDOWN,
                            )
                        )
                    }
                )

        schema = vol.Schema(sc_dict)

        return self.async_show_form(step_id=TYPE, data_schema=schema, description_placeholders=placeholders)

    def _persist_radiator_pass1(self, cleaned: dict) -> None:
        """Merge Pass 1 input into `self.config_entry.data` so Pass 2
        renders all fields with the user's choices.

        Same pattern as the car flow's `force_dampening` path: write
        the merged dict via `async_update_entry` for real options-flow
        entries, or directly into the FakeConfigEntry's `data` for the
        creation flow. Pass 2's form-render then reads `config_entry.data`
        as usual and every field (name, dashboard, power, …) gets the
        right default — no per-field plumbing. The merge drops any optional
        field the user cleared in this (Pass 1) form so the clear survives
        the Pass 2 re-render (QS-251).
        """
        merged = self._merge_with_cleared(self.config_entry.data, cleaned)
        if isinstance(self.config_entry, FakeConfigEntry):
            # Creation flow — direct assignment is safe; the entry
            # is not persisted until `async_create_entry` runs.
            self.config_entry.data = merged
        else:
            # Options flow — go through the canonical update path.
            self.hass.config_entries.async_update_entry(self.config_entry, data=merged)

    def _add_radiator_entity_selector(self, sc_dict: dict, key: str, domain: str, suggestion: str | None) -> None:
        """B1 review-fix — entity selector with a Pass 1 → Pass 2 suggestion.

        `add_entity_selector` doesn't expose a `suggested_value` knob, so
        the radiator step plumbs it through here. When `suggestion` is
        empty, the field renders as the standard optional selector
        (current behaviour preserved).
        """
        if suggestion:
            sc_dict[vol.Optional(key, description={"suggested_value": suggestion})] = selector.EntitySelector(
                selector.EntitySelectorConfig(domain=[domain])
            )
        else:
            sc_dict[vol.Optional(key)] = selector.EntitySelector(selector.EntitySelectorConfig(domain=[domain]))

    def _stale_radiator_backing_keys(self, keep_climate: bool) -> tuple[str, ...]:
        """Return the keys that must NOT survive a radiator save.

        AC-13 / N13 + B2 review-fix — `_async_entry_next` merges
        submitted data into `config_entry.data` additively, so a
        switch ↔ climate swap would leave both backings alive after
        the reload. Returning the stale-key list lets the radiator
        save path bypass that merge in a SINGLE `async_update_entry`
        call (rather than the previous double-write).
        """
        if keep_climate:
            return (CONF_SWITCH,)
        return (CONF_CLIMATE, CONF_CLIMATE_HVAC_MODE_ON, CONF_CLIMATE_HVAC_MODE_OFF)

    async def _async_save_radiator_entry(
        self, cleaned: dict, keep_climate: bool, extra_stale_keys: tuple[str, ...] = ()
    ):
        """Persist the radiator entry with stale-backing keys removed (single write).

        B2 + E2 review-fix — bypasses `_async_entry_next` so the
        switch ↔ climate swap (and the orphan-heat-pump cleanup) goes
        through ONE `async_update_entry` instead of two. The single
        write fires options-update listeners once and avoids races
        with the reload hook.

        `extra_stale_keys` carries fields the radiator-specific
        validation decided to retire (e.g. `CONF_DEVICE_TO_PILOT_NAME`
        when the persisted heat-pump name no longer exists, per E2).
        """
        TYPE = QSRadiator.conf_type_name
        cleaned[DEVICE_TYPE] = TYPE
        self.clean_data(cleaned)

        if isinstance(self.config_entry, FakeConfigEntry):
            # Creation flow — `async_create_entry` is the single write.
            u_id = f"Quiet Solar: {cleaned.get(CONF_NAME, 'device')} {cleaned.get(DEVICE_TYPE, 'unknown')}"
            await self.async_set_unique_id(u_id)
            return self.async_create_entry(title=self.get_entry_title(cleaned), data=cleaned)

        # Options flow — compute the desired final data ourselves so we
        # can EXCLUDE the stale-backing keys from the merge (which
        # `_async_entry_next` would otherwise carry over additively).
        # QS-251 — fold the generic "rendered-but-cleared" optional keys into
        # the stale set so a cleared optional radiator field (e.g. the pilot
        # dropdown) is dropped instead of re-merged from `config_entry.data`.
        stale_keys = (
            self._stale_radiator_backing_keys(keep_climate)
            + tuple(extra_stale_keys)
            + tuple(self._cleared_optional_keys(cleaned))
        )
        merged = {k: v for k, v in self.config_entry.data.items() if k not in stale_keys}
        merged.update(cleaned)

        self.hass.config_entries.async_update_entry(
            self.config_entry,
            data=merged,
            options=self.config_entry.options,
            title=self.get_entry_title(merged),
        )
        await async_reload_quiet_solar(self.hass, except_for_entry_id=self.config_entry.entry_id)
        return self.async_create_entry(title=None, data={})

    async def async_step_radiator(self, user_input=None):

        if user_input is not None:
            # BH8 — the previous `force_radiator_climate` sentinel was
            # eliminated; Pass 2 now renders via `_async_show_radiator_form`
            # directly from the re-prompt branch below.
            # M4/M5 + N6 — normalise entities through truthy/strip so XOR
            # and transport-selection paths agree (empty / whitespace
            # entity ids are treated as absent).
            climate_raw = user_input.get(CONF_CLIMATE)
            switch_raw = user_input.get(CONF_SWITCH)
            climate_entity = climate_raw.strip() if isinstance(climate_raw, str) else climate_raw
            switch_entity = switch_raw.strip() if isinstance(switch_raw, str) else switch_raw

            # AC-6 exactly-one-backing validation (cross-field XOR)
            if bool(climate_entity) == bool(switch_entity):
                # EH4 — pass the just-rejected payload so the re-render
                # pre-fills the user's selections; they don't have to
                # re-pick everything from scratch.
                return await self._async_show_radiator_form(
                    errors={"base": "exactly_one_backing_required"},
                    pending=user_input,
                )

            # QS-251 — the pilot dropdown is a plain `vol.Optional` selector,
            # so the generic "rendered-but-omitted → cleared" path in
            # `_async_save_radiator_entry` now removes a deliberately-cleared
            # `CONF_DEVICE_TO_PILOT_NAME` (matching how `async_step_climate`
            # treats its fields). The former bespoke `explicit_pilot_clear`
            # sentinel machinery is gone. The orphan-pilot cleanup
            # (`_radiator_orphan_pilot_keys`, all heat pumps deleted — a case
            # the generic mechanism cannot see) and the submitted-name
            # revalidation below are kept.

            # N8 + EH-D — drop empty/None values from the merged dict
            # so downstream `key in dict` checks see the canonical
            # shape. For string-valued fields, normalise
            # whitespace-only entries to "empty" (a user pasting "  "
            # into `CONF_NAME` shouldn't persist as a meaningful value
            # — same policy already applied to entity-id fields).
            def _strip_or_keep(v):
                if isinstance(v, str):
                    return v.strip()
                return v

            cleaned = {k: _strip_or_keep(v) for k, v in user_input.items() if _strip_or_keep(v) not in (None, "")}
            if climate_entity:
                cleaned[CONF_CLIMATE] = climate_entity
                cleaned.pop(CONF_SWITCH, None)
            else:
                cleaned[CONF_SWITCH] = switch_entity
                cleaned.pop(CONF_CLIMATE, None)
                # Climate-only fields must not survive into a
                # switch-backed entry — they belong to a backing
                # that is no longer in effect.
                cleaned.pop(CONF_CLIMATE_HVAC_MODE_ON, None)
                cleaned.pop(CONF_CLIMATE_HVAC_MODE_OFF, None)

            # E2 — when the user submits without picking a new heat
            # pump but the persisted name is stale, drop the orphan
            # reference so it doesn't reappear on the next edit.
            extra_stale_keys = self._radiator_orphan_pilot_keys(cleaned)

            # EH-B — re-validate the SUBMITTED heat-pump name against the
            # LIVE heat-pumps list. `_radiator_orphan_pilot_keys` only
            # catches the PERSISTED-name case; if the heat pump was
            # deleted between Pass 1 and the final submit (slow user,
            # parallel admin action, Pass 2 re-prompt with cached pick),
            # the submitted name itself could be stale.
            submitted_pilot = cleaned.get(CONF_DEVICE_TO_PILOT_NAME)
            if submitted_pilot:
                data_handler = self.hass.data.get(DOMAIN, {}).get(DATA_HANDLER)
                live_names: set[str] = set()
                if data_handler and data_handler.home is not None:
                    live_names = {hp.name for hp in data_handler.home.get_heat_pumps()}
                if submitted_pilot not in live_names:
                    return await self._async_show_radiator_form(
                        errors={CONF_DEVICE_TO_PILOT_NAME: "piloted_heat_pump_unknown"},
                        pending=cleaned,
                    )

            if climate_entity:
                hvac_modes = get_hvac_modes(self.hass, climate_entity)
                # S7 — empty hvac_modes means we cannot render a usable
                # form; surface the error rather than block the user.
                if not hvac_modes:
                    return await self._async_show_radiator_form(
                        errors={"base": "climate_capabilities_unavailable"},
                        pending=cleaned,
                    )
                # EH2 — a single-mode `hvac_modes` (e.g. `["heat"]`)
                # cannot represent a meaningful ON/OFF pair; surface
                # the error rather than save an unsatisfiable config.
                if len(hvac_modes) < 2:
                    return await self._async_show_radiator_form(
                        errors={"base": "climate_modes_insufficient"},
                        pending=cleaned,
                    )

                persisted_on = user_input.get(CONF_CLIMATE_HVAC_MODE_ON)
                persisted_off = user_input.get(CONF_CLIMATE_HVAC_MODE_OFF)

                # EH1 — both HVAC modes provided AND equal means the
                # device would never toggle (every `set_hvac_mode`
                # would emit the same value). Surface the error
                # before we reach `need_reprompt` or save.
                if persisted_on and persisted_off and persisted_on == persisted_off:
                    return await self._async_show_radiator_form(
                        errors={CONF_CLIMATE_HVAC_MODE_OFF: "hvac_modes_must_differ"},
                        pending=cleaned,
                    )

                # S6 — re-prompt whenever the persisted HVAC mode
                # value is missing or no longer in the entity's
                # current `hvac_modes` list (vendor firmware update
                # dropped it). The mode-membership check subsumes
                # the older "climate entity changed" branch — a new
                # climate entity with the same HVAC modes legitimately
                # keeps the persisted selection.
                need_reprompt = (
                    not persisted_on
                    or not persisted_off
                    or persisted_on not in hvac_modes
                    or persisted_off not in hvac_modes
                )
                if need_reprompt:
                    # Persist the Pass 1 input so the Pass 2 form
                    # picks up every field (name, dashboard, power,
                    # calendar, …) via `config_entry.data` — same
                    # pattern as the car / climate flows. Direct
                    # assignment works for FakeConfigEntry (creation);
                    # `async_update_entry` for real options-flow
                    # entries.
                    self._persist_radiator_pass1(cleaned)
                    # BH8 — render the form directly rather than
                    # re-entering the step with a sentinel kwarg.
                    return await self._async_show_radiator_form()

                # B2 + AC-13 / N13 — final submission via a single
                # `async_update_entry` write (no more double-write).
                return await self._async_save_radiator_entry(
                    cleaned, keep_climate=True, extra_stale_keys=extra_stale_keys
                )

            # Switch-backed final submission — no HVAC dropdowns needed.
            return await self._async_save_radiator_entry(cleaned, keep_climate=False, extra_stale_keys=extra_stale_keys)

        return await self._async_show_radiator_form()

    def _radiator_orphan_pilot_keys(self, cleaned: dict) -> tuple[str, ...]:
        """E2 review-fix — return `(CONF_DEVICE_TO_PILOT_NAME,)` when stale.

        If the persisted `CONF_DEVICE_TO_PILOT_NAME` is no longer in the
        home's heat-pump list AND the user's current submission does NOT
        re-pick a heat pump, retire the orphan reference so it doesn't
        reappear on the next edit. The radiator form already surfaces a
        `piloted_heat_pump_unknown` warning via B4; this purge is the
        complementary mutation that actually clears the persisted key
        once the user moves past the warning.
        """
        if cleaned.get(CONF_DEVICE_TO_PILOT_NAME):
            # User re-picked a heat pump — keep whatever they chose.
            return ()
        persisted = self.config_entry.data.get(CONF_DEVICE_TO_PILOT_NAME)
        if not persisted:
            return ()
        data_handler = self.hass.data.get(DOMAIN, {}).get(DATA_HANDLER)
        if not data_handler or data_handler.home is None:
            return ()
        # BH-C — `get_heat_pumps()` is part of the public `QSHome` API
        # (added by M3). The previous `getattr(..., "_heat_pumps", [])`
        # fallback was dead defensive code that contradicted the in-diff
        # comment "use the canonical accessor instead of `_heat_pumps`".
        names = {hp.name for hp in data_handler.home.get_heat_pumps()}
        if persisted in names:
            return ()
        return (CONF_DEVICE_TO_PILOT_NAME,)

    async def _async_show_radiator_form(self, errors=None, pending=None):
        """Render the radiator form (extracted so we can re-render on error).

        `pending` lets the caller pre-fill the form with a just-rejected
        user submission. The radiator step writes Pass 1 input into
        `self.config_entry.data` (via `async_update_entry` for real
        options-flow entries, or direct assignment for FakeConfigEntry
        during creation) BEFORE redirecting to Pass 2 — same pattern
        as the car / climate flows. That way `get_common_schema`'s
        defaults pick up every Pass 1 field (name, dashboard, power,
        calendar, …) without per-field plumbing.
        """
        TYPE = QSRadiator.conf_type_name

        sc_dict, placeholders = self.get_common_schema(
            type=TYPE,
            add_power_value_selector=1000,
            add_load_power_sensor=True,
            add_calendar=True,
            add_boost_only=True,
            add_power_group_selector=True,
            add_max_on_off=True,
        )

        # EH4 — when a validation error fires (XOR, hvac_modes_must_differ,
        # …) we get the just-rejected `user_input` as `pending`. It
        # takes precedence over the persisted entry data for that
        # single re-render so the user sees their own selections.
        explicit_pending: dict = pending or {}

        # QS-251 review-fix #02 — on a validation-error re-render the rejected
        # `pending` IS the user's submission, so an optional field they cleared
        # is absent (or None/"") in it. Without this, `_suggest` would fall
        # back to the still-persisted stale value and re-prefill the selector;
        # the user fixing the unrelated backing error then resubmits the
        # revived value and the clear is silently lost. Treat such keys as
        # cleared and suppress the `config_entry.data` fallback so the field
        # renders empty. Only the error re-render passes `pending`; the initial
        # render and the Pass 2 re-render (`pending is None`) keep the
        # persisted-value prefill — Pass 2 already dropped cleared keys from
        # `config_entry.data` via `_persist_radiator_pass1`.
        cleared_on_rerender: set[str] = set()
        if pending is not None:
            cleared_on_rerender = {key for key in self._last_optional_keys if explicit_pending.get(key) in (None, "")}

        def _suggest(key: str):
            if key in cleared_on_rerender:
                return None
            return explicit_pending.get(key) or self.config_entry.data.get(key)

        # B1 — Pass 2 form pre-fills the entity selectors with the
        # values the user picked in Pass 1 (already written to
        # `config_entry.data` by the submit handler before redirecting
        # here).
        switch_suggestion = _suggest(CONF_SWITCH)
        climate_suggestion = _suggest(CONF_CLIMATE)
        self._add_radiator_entity_selector(sc_dict, CONF_SWITCH, domain=SWITCH_DOMAIN, suggestion=switch_suggestion)
        self._add_radiator_entity_selector(sc_dict, CONF_CLIMATE, domain=CLIMATE_DOMAIN, suggestion=climate_suggestion)

        climate_entity = climate_suggestion

        if climate_entity:
            hvac_modes = get_hvac_modes(self.hass, climate_entity)

            # EH2 — render the HVAC dropdowns ONLY when at least two
            # modes are available; a single-mode entity (or empty list)
            # cannot represent a meaningful ON/OFF pair. The form-level
            # error in the submit handler steers the user to back out.
            if hvac_modes and len(hvac_modes) >= 2:
                # Suggested default for ON: "heat" if available, else first non-"off" mode.
                existing_on = _suggest(CONF_CLIMATE_HVAC_MODE_ON)
                if existing_on and existing_on in hvac_modes:
                    suggested_on = existing_on
                elif "heat" in hvac_modes:
                    suggested_on = "heat"
                else:
                    non_off = [m for m in hvac_modes if m != "off"]
                    suggested_on = non_off[0] if non_off else hvac_modes[0]

                # S13 — `suggested_off` must be in `hvac_modes` or
                # voluptuous will reject the schema. Prefer "off", fall
                # back to any mode containing "off", finally the last mode.
                existing_off = _suggest(CONF_CLIMATE_HVAC_MODE_OFF)
                if existing_off and existing_off in hvac_modes:
                    suggested_off = existing_off
                elif "off" in hvac_modes:
                    suggested_off = "off"
                else:
                    off_like = [m for m in hvac_modes if "off" in m.lower()]
                    suggested_off = off_like[0] if off_like else hvac_modes[-1]

                # EH2 — if both suggestions coincide (e.g. a two-mode
                # `["heat", "fan_only"]` whose off-like fallback happens
                # to land on the same value), nudge `suggested_off` to
                # ANY other mode so the rendered form doesn't ship two
                # identical defaults the user has to manually correct.
                if suggested_on == suggested_off:
                    alt = next((m for m in hvac_modes if m != suggested_on), None)
                    if alt is not None:
                        suggested_off = alt

                sc_dict[vol.Required(CONF_CLIMATE_HVAC_MODE_OFF, default=suggested_off)] = SelectSelector(
                    SelectSelectorConfig(options=hvac_modes, mode=SelectSelectorMode.DROPDOWN)
                )
                sc_dict[vol.Required(CONF_CLIMATE_HVAC_MODE_ON, default=suggested_on)] = SelectSelector(
                    SelectSelectorConfig(options=hvac_modes, mode=SelectSelectorMode.DROPDOWN)
                )

        # Heat-pump piloting dropdown — shown when at least one heat pump exists.
        # M3 + BH-C — use the canonical `QSHome.get_heat_pumps()` accessor.
        # The previous `getattr(home, "_heat_pumps", [])` fallback was dead
        # defensive code: `get_heat_pumps()` is part of the public `QSHome`
        # API and `data_handler.home`'s presence is the only branch worth
        # guarding.
        data_handler = self.hass.data.get(DOMAIN, {}).get(DATA_HANDLER)
        heat_pump_options: list[str] = []
        if data_handler and data_handler.home is not None:
            heat_pump_options = [hp.name for hp in data_handler.home.get_heat_pumps()]

        merged_errors: dict[str, str] = dict(errors) if errors else {}

        if heat_pump_options:
            # EH-A — heat-pump default flows through the same
            # `explicit_pending` → `pending_buffer` → `config_entry.data`
            # priority chain as the entity selectors (B1 + EH4). Without
            # this, a heat-pump pick from Pass 1 vanishes from the form
            # on any Pass 2 re-render or validation-error re-render.
            default_heat_pump = _suggest(CONF_DEVICE_TO_PILOT_NAME)
            # S8 + B4 — if the persisted heat-pump name no longer
            # exists, drop the suggested value and surface a
            # field-specific error to the user. Using
            # `errors[CONF_DEVICE_TO_PILOT_NAME]` instead of
            # `errors["base"]` so a co-occurring XOR error (under
            # `"base"`) doesn't mask the heat-pump warning.
            if default_heat_pump and default_heat_pump not in heat_pump_options:
                merged_errors[CONF_DEVICE_TO_PILOT_NAME] = "piloted_heat_pump_unknown"
                default_heat_pump = None

            if default_heat_pump:
                sc_dict[vol.Optional(CONF_DEVICE_TO_PILOT_NAME, description={"suggested_value": default_heat_pump})] = (
                    selector.SelectSelector(
                        selector.SelectSelectorConfig(
                            options=heat_pump_options,
                            mode=selector.SelectSelectorMode.DROPDOWN,
                        )
                    )
                )
            else:
                sc_dict[vol.Optional(CONF_DEVICE_TO_PILOT_NAME)] = selector.SelectSelector(
                    selector.SelectSelectorConfig(
                        options=heat_pump_options,
                        mode=selector.SelectSelectorMode.DROPDOWN,
                    )
                )

        schema = vol.Schema(sc_dict)

        return self.async_show_form(
            step_id=TYPE,
            data_schema=schema,
            description_placeholders=placeholders,
            errors=merged_errors or None,
        )

    async def async_step_dynamic_group(self, user_input=None):

        TYPE = QSDynamicGroup.conf_type_name
        if user_input is not None:
            # do somestuff to update
            r = await self.async_entry_next(user_input, TYPE)
            return r

        sc_dict, placeholders = self.get_common_schema(
            type=TYPE,
            add_load_power_sensor=True,
            add_is_3p=True,
            add_max_phase_amps_selector=32,
            add_power_group_selector=True,
            add_amps_sensors=True,
        )

        schema = vol.Schema(sc_dict)

        return self.async_show_form(step_id=TYPE, data_schema=schema, description_placeholders=placeholders)


@dataclass
class FakeConfigEntry:
    data = {}
    options = {}


class QSFlowHandler(QSFlowHandlerMixin, config_entries.ConfigFlow, domain=DOMAIN):
    VERSION = 1
    MINOR_VERSION = 1

    def __init__(self):
        """Initialize Quiet Solar config flow."""
        super().__init__()
        self.config_entry: FakeConfigEntry | None | ConfigEntry = FakeConfigEntry()
        # Per-instance init — no shared mutable class state (see mixin).
        self._last_optional_keys = set()

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: ConfigEntry,
    ) -> OptionsFlow:
        """Get the options flow for this handler."""
        return QSOptionsFlowHandler(config_entry)

    def is_creation_flow(self) -> bool:
        return True

    async def async_step_user(self, user_input=None):
        """initial step (menu) for user initiated flows"""

        possible_menus = [QSHome.conf_type_name]
        data_handler = self.hass.data.get(DOMAIN, {}).get(DATA_HANDLER)
        if data_handler is not None:
            if data_handler.home is not None:
                possible_menus = [t for t in LOAD_TYPES_MENU if t != QSHome.conf_type_name]
                if data_handler.home.physical_battery is not None:
                    possible_menus.remove(QSBattery.conf_type_name)
                if data_handler.home.physical_solar_plant is not None:
                    possible_menus.remove(QSSolar.conf_type_name)

        return self.async_show_menu(
            step_id="user",
            menu_options=possible_menus,
        )

    # async def async_step_reconfigure(self, user_input: dict | None = None):
    #    """Step when user reconfigures the integration."""
    #
    #    self.config_entry = self.hass.config_entries.async_get_entry(
    #        self.context["entry_id"]
    #    )
    #    if self.config_entry is None:
    #        return self.async_create_entry(title="", data={})
    #    type = self.config_entry.data.get(DEVICE_TYPE)
    #    if type is None:
    #        return self.async_create_entry(title="", data={})
    #
    #
    #    step_name = f"async_step_{type}"
    #
    #    return await getattr(self, step_name)( user_input=user_input)

    async def async_step_charger(self, user_input=None):

        return self.async_show_menu(
            step_id="charger",
            menu_options=[t for t in LOAD_TYPES_MENU["charger"]],
        )

    async def _async_entry_next(self, data):
        """Handle the next step based on user input."""
        u_id = f"Quiet Solar: {data.get(CONF_NAME, 'device')} {data.get(DEVICE_TYPE, 'unknown')}"
        await self.async_set_unique_id(u_id)
        return self.async_create_entry(title=self.get_entry_title(data), data=data)


# Version threshold for config_entry setting in options flow
# See: https://github.com/home-assistant/core/pull/129562

HA_OPTIONS_FLOW_VERSION_THRESHOLD = "2024.11.99"


class QSOptionsFlowHandler(QSFlowHandlerMixin, OptionsFlow):
    VERSION = 1
    MINOR_VERSION = 1

    def __init__(self, config_entry: ConfigEntry) -> None:
        """Initialize Quiet Solar options flow."""
        super().__init__()

        if AwesomeVersion(HAVERSION) < HA_OPTIONS_FLOW_VERSION_THRESHOLD:
            self.config_entry = config_entry

        self._errors = {}
        # Per-instance init — no shared mutable class state (see mixin).
        self._last_optional_keys = set()

    def is_creation_flow(self) -> bool:
        return False

    async def _async_entry_next(self, data):
        """Handle the next step based on user input."""
        # Merge with existing data to preserve runtime-saved measured values
        # (e.g. measured_power, measured_charge_X, measured_car_custom_power_charge_values)
        # while dropping optional fields the user cleared in the form — a
        # cleared key is absent from `data`, so a plain additive merge would
        # re-persist the stale value (QS-251).
        merged = self._merge_with_cleared(self.config_entry.data, data)
        self.hass.config_entries.async_update_entry(
            self.config_entry, data=merged, options=self.config_entry.options, title=self.get_entry_title(merged)
        )

        # always reset everything to be sure all is well set
        await async_reload_quiet_solar(self.hass, except_for_entry_id=self.config_entry.entry_id)

        return self.async_create_entry(title=None, data={})

    async def async_step_init(self, user_input=None) -> ConfigFlowResult:
        """Manage the options."""

        type = self.config_entry.data.get(DEVICE_TYPE)
        if type is None:
            return self.async_create_entry(title=None, data={})

        step_name = f"async_step_{type}"

        return await getattr(self, step_name)(user_input=user_input)

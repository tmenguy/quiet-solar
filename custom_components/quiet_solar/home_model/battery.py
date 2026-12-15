import logging
import math

from ..const import (
    BATTERY_DEFAULT_EFFICIENCY_PERCENT,
    BATTERY_GRID_CHARGE_POWER_QUANTUM_W,
    CONF_BATTERY_CAPACITY,
    CONF_BATTERY_IS_DC_COUPLED,
    CONF_BATTERY_MAX_CHARGE_PERCENT,
    CONF_BATTERY_MAX_CHARGE_POWER_VALUE,
    CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE,
    CONF_BATTERY_MIN_CHARGE_PERCENT,
    CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE,
    CONF_DEVICE_EFFICIENCY,
    CONF_IS_3P,
    CONF_MONO_PHASE,
    MAX_POWER_INFINITE,
)
from ..home_model.load import AbstractDevice

_LOGGER = logging.getLogger(__name__)


def coerce_finite_float(value, default: float | None) -> float | None:
    """Coerce a value to a finite float, falling back to `default` (may be None).

    The single finite-float coercion for the battery layers (U9): the domain
    model uses it with a numeric default (corrupt config → default); the HA
    bridge uses it with ``default=None`` to treat a non-numeric entity
    attribute as absent. Tolerates ``null``, non-numeric strings, and non-finite
    values (``"nan"`` / ``"inf"``) so a bad entry degrades gracefully instead
    of crashing device setup or poisoning the solver with NaN. Booleans are
    rejected too (X7): ``float(True) == 1.0`` would otherwise turn a corrupt
    ``true`` into 1 W / 1 % instead of the default.
    """
    if isinstance(value, bool):
        return default
    try:
        result = float(value)
    except TypeError, ValueError:
        return default
    if not math.isfinite(result):
        return default
    return result


def _coerce_float(value, default: float) -> float:
    """Domain-model coercion — always returns a finite float (numeric default)."""
    return coerce_finite_float(value, default)  # type: ignore[return-value]


class Battery(AbstractDevice):
    def __init__(self, **kwargs):

        # coerce corrupt-entry values (U8) and clamp them to sane ranges (V3):
        # a finite-but-nonsense value (negative capacity, percent 150, min > max)
        # is the same hand-edited threat model as a non-numeric one.
        self.capacity = max(0.0, _coerce_float(kwargs.pop(CONF_BATTERY_CAPACITY, 7000), 7000))
        # clamp the max operands to >= 0 so a corrupt negative max cannot drag the
        # floor clamp below 0 (a negative safety floor would emit out-of-range) — T6
        self.max_discharging_power = max(
            0.0, _coerce_float(kwargs.pop(CONF_BATTERY_MAX_DISCHARGE_POWER_VALUE, 1500), 1500)
        )
        self.max_charging_power = max(0.0, _coerce_float(kwargs.pop(CONF_BATTERY_MAX_CHARGE_POWER_VALUE, 1500), 1500))
        self.min_charge_SOC_percent = min(
            100.0, max(0.0, _coerce_float(kwargs.pop(CONF_BATTERY_MIN_CHARGE_PERCENT, 0.0), 0.0))
        )
        self.max_charge_SOC_percent = min(
            100.0, max(0.0, _coerce_float(kwargs.pop(CONF_BATTERY_MAX_CHARGE_PERCENT, 100.0), 100.0))
        )
        # enforce min <= max so headroom math (get_charger_power) cannot go negative
        self.min_charge_SOC_percent = min(self.min_charge_SOC_percent, self.max_charge_SOC_percent)
        self.is_dc_coupled = kwargs.pop(CONF_BATTERY_IS_DC_COUPLED, False)
        # opt-in outage safety floor — the minimum discharge power the battery
        # always keeps available (default 0 keeps today's behaviour). Tolerate a
        # null / non-numeric value from a hand-edited / corrupt config entry.
        configured_min_discharging_power = _coerce_float(kwargs.pop(CONF_BATTERY_MIN_DISCHARGE_POWER_VALUE, 0.0), 0.0)

        # QS-457 D5b: one-way charge / discharge efficiency, 95 % when not configured
        kwargs.setdefault(CONF_DEVICE_EFFICIENCY, BATTERY_DEFAULT_EFFICIENCY_PERCENT)

        # QS-457 D10: runtime phase fallback for entries saved before the battery
        # step had phase selectors — follow the home's CONFIGURED 3-phase flag and,
        # for a single-phase battery on a single-phase home, the home's phase (same
        # process, so it matches the home's budget). A configured value always wins.
        # A single-phase battery without a phase on a 3-phase home (home reconfigured
        # after the battery was saved) gets a deterministic phase 1, never a random one.
        home = kwargs.get("home")
        if home is not None:
            if kwargs.get(CONF_IS_3P) is None:
                kwargs[CONF_IS_3P] = bool(home.configured_3p)
            if kwargs.get(CONF_MONO_PHASE) is None and not kwargs[CONF_IS_3P]:
                if home.configured_3p:
                    _LOGGER.warning(
                        "Battery %s: single-phase on a 3-phase home without a phase, assuming phase 1;"
                        " set its phase in the battery settings",
                        kwargs.get("name"),
                    )
                    kwargs[CONF_MONO_PHASE] = 1
                else:
                    kwargs[CONF_MONO_PHASE] = int(home.mono_phase_index) + 1

        super().__init__(**kwargs)

        self._current_charge_value = None
        self.max_soc = self.max_charge_SOC_percent / 100.0  # %percentage of battery capacity between 0 and 1
        self.min_soc = self.min_charge_SOC_percent / 100.0
        self.min_charging_power = 0.0
        # one-time init clamp to [0, max_discharging_power]. The round keeps the
        # floor integer for an integer max; the re-clamp AFTER the round (V4)
        # preserves floor <= max when max itself is fractional — the floor may
        # then be fractional too (Y8: e.g. 1499.5, test-pinned). Write/probe
        # consistency is owned by the shared _number_entity_target helper, not
        # by integrality here.
        self.min_discharging_power = min(
            float(round(min(max(0.0, configured_min_discharging_power), self.max_discharging_power))),
            self.max_discharging_power,
        )

    @property
    def current_charge(self) -> float | None:
        return self._current_charge_value

    @property
    def charge_from_grid(self) -> bool:
        return False

    @property
    def grid_charge_quantum_w(self) -> float:
        """Granularity of a planned grid-charge power (QS-457 D15)."""
        return BATTERY_GRID_CHARGE_POWER_QUANTUM_W

    def get_forced_charger_power(
        self,
        power_consign: float,
        available_power: float,
        solar_production: float,
        clamped_over_dc_power: float,
        max_inverter_dc_to_ac_power: float | None,
        duration_s: float,
        current_charge: float | None,
    ) -> tuple[float, float, float]:
        """Physics of a CMD_FORCE_CHARGE(P) slot (QS-457 D7 / D7c).

        ``power_consign`` is the TOTAL battery charge power, no discharge.

        - AC-coupled: the battery takes P, PV surplus first, then the grid; PV
          beyond P still serves the house / export.
        - DC-coupled hybrid: the inverter serves only the battery — the house is
          100 % grid; P < PV curtails PV, P >= PV stores all PV and P - PV comes
          from the grid, bounded by the inverter.

        The grid leg is stored with the one-way efficiency ``e``; the PV leg
        is stored with ``e`` on an AC-coupled battery (AC -> DC) and as is on
        a DC-coupled one (QS-463 D1). The room to full bounds the stored
        power, the external legs back-solved when it binds. Returns (stored
        charging power, external consumption power, possible discharge = 0).
        """
        if current_charge is None:
            current_charge = self.current_charge if self.current_charge is not None else 0.0

        e = self.one_way_efficiency
        e_pv = self.solar_charge_efficiency
        inv = float(max_inverter_dc_to_ac_power) if max_inverter_dc_to_ac_power is not None else float("inf")
        room = max(0.0, (self.get_value_full() - current_charge) * 3600.0 / duration_s)

        if self.is_dc_coupled:
            p_eff = max(0.0, min(float(power_consign), self.max_charging_power, solar_production + inv))
            pv_part = min(p_eff, solar_production)
        else:
            p_eff = max(0.0, min(float(power_consign), self.max_charging_power))
            pv_part = min(p_eff, max(0.0, -available_power))
        grid = p_eff - pv_part

        if e_pv * pv_part + e * grid > room:
            if room <= e_pv * pv_part:
                pv_part = room / e_pv
                grid = 0.0
            else:
                grid = (room - e_pv * pv_part) / e

        stored = e_pv * pv_part + e * grid
        if self.is_dc_coupled:
            # the house sees no PV (pv - pv_part is curtailed), grid import = house + grid
            ext = grid + solar_production - clamped_over_dc_power
        else:
            ext = pv_part + grid

        return stored, ext, 0.0

    @property
    def one_way_efficiency(self) -> float:
        """One-way charge / discharge efficiency e, as a fraction (QS-457 D5b, QS-463 D1)."""
        return self.efficiency / 100.0

    @property
    def solar_charge_efficiency(self) -> float:
        """Efficiency of a solar charge: 1 on a DC-coupled battery, e on an AC-coupled one (QS-463 D1)."""
        if self.is_dc_coupled:
            return 1.0
        return self.one_way_efficiency

    def get_charger_power(
        self,
        available_power: float,
        clamped_over_dc_power: float,
        max_inverter_dc_to_ac_power: float | None,
        duration_s: float,
        current_charge: float | None = None,
        solar_production: float = 0.0,
    ) -> tuple[float, float, float]:
        """Physics of a non-forced battery slot, with the one-way efficiency (QS-463).

        ``available_power`` = ua + p - pv + cp (non-controllable load, load
        power, solar production, clamped DC power ``cp``).

        With ``e = efficiency / 100`` (D1): delivering ``x`` to the house
        costs ``x / e`` of stored energy; an AC intake ``x`` stores ``e·x`` on
        an AC-coupled battery and ``x`` on a DC-coupled one; the DC clamp is
        stored as is. The power limits bound the external (AC-side, or DC-bus
        with the clamp) power, the SOC bounds the stored energy (D3).

        Returns (stored charging power, external consumption power,
        deliverable possible discharge — D4).
        """
        if current_charge is None:
            current_charge = self.current_charge if self.current_charge is not None else 0.0

        e = self.one_way_efficiency
        e_c = self.solar_charge_efficiency

        inverter_ac_limit = (
            float(max_inverter_dc_to_ac_power) if max_inverter_dc_to_ac_power is not None else float("inf")
        )

        # For DC-coupled, PV and battery share the inverter: discharge limited by remaining capacity
        discharge_inverter_limit = inverter_ac_limit
        if self.is_dc_coupled and max_inverter_dc_to_ac_power is not None:
            discharge_inverter_limit = max(0.0, inverter_ac_limit - solar_production)

        battery_ac_out = 0.0
        battery_ac_in = 0.0

        if available_power > 0.0:
            battery_ac_out = min(self.max_discharging_power, min(available_power, discharge_inverter_limit))
        else:
            battery_ac_in = min(self.max_charging_power, min(0.0 - available_power, inverter_ac_limit))

        # external DC-bus intake bounded by max_charging_power, the clamp first
        # (stored as is); only its AC part loses (1 - e_c)
        battery_dc_in = min(self.max_charging_power, clamped_over_dc_power + battery_ac_in)
        ac_part_in = battery_dc_in - min(self.max_charging_power, clamped_over_dc_power)

        charging_power = battery_dc_in - (1.0 - e_c) * ac_part_in - battery_ac_out / e

        # stored bounds: the room to full, and what is left above empty
        stored_room = max(0.0, (self.get_value_full() - current_charge) * 3600 / duration_s)
        stored_left = max(0.0, (current_charge - self.get_value_empty()) * 3600 / duration_s)
        possible_discharge = min(self.max_discharging_power, e * stored_left)

        # external flows back-solved from the stored bounds (D3)
        battery_ac_in = min(
            battery_ac_in,
            max(0.0, min(self.max_charging_power - clamped_over_dc_power, (stored_room - clamped_over_dc_power) / e_c)),
        )
        battery_ac_out = min(battery_ac_out, possible_discharge)

        if charging_power > 0:
            charging_power = min(charging_power, stored_room)
        else:
            charging_power = max(charging_power, -possible_discharge / e)

        return charging_power, battery_ac_in - battery_ac_out, possible_discharge

    def is_value_full(self, energy_value_wh: float | None) -> bool:
        if energy_value_wh is None:
            return False
        return energy_value_wh >= self.get_value_full()

    def get_value_full(self):
        return self.max_soc * self.capacity

    def is_value_empty(self, energy_value_wh: float | None) -> bool:
        if energy_value_wh is None:
            return True
        return energy_value_wh <= self.get_value_empty()

    def get_value_empty(self):
        return self.min_soc * self.capacity

    def get_available_energy(self):
        current_charge = self.current_charge

        if current_charge is None:
            return 0.0

        return max(0.0, (current_charge - (self.min_soc * self.capacity)))

    def battery_get_current_possible_max_discharge_power(self) -> float:

        current_charge = self.current_charge

        # unknown ... return max discharge by default
        if current_charge is None:
            return self.max_discharging_power

        if self.is_value_empty(current_charge):
            return 0.0

        max_discharge = self.get_max_discharging_power()

        if max_discharge is None:
            return self.max_discharging_power

        if max_discharge == 0.0:
            return 0.0

        return max_discharge

    def get_max_discharging_power(self) -> float | None:
        if self.max_discharging_power == MAX_POWER_INFINITE:
            return None
        return self.max_discharging_power

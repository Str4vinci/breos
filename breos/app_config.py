"""Configuration and resource resolution for the public App facade."""

from __future__ import annotations

import difflib
import math
import os
import re
import warnings
from copy import deepcopy
from dataclasses import dataclass, fields, replace
from datetime import date, datetime, timedelta
from functools import partial
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterable, Mapping, Sequence
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

from breos.config_schema import (
    Checker,
    Choice,
    TableSpec,
    anything,
    boolean,
    choice,
    got,
    integer,
    list_of,
    mapping_of,
    number,
    optional,
    shown,
    table,
    text,
    unknown_keys_message,
)
from breos.constants import (
    BATTERY_COUPLINGS,
    DEFAULT_CHARGE_EFFICIENCY,
    DEFAULT_DISCHARGE_EFFICIENCY,
    DEFAULT_EOL_PERCENTAGE,
    DEFAULT_INDOOR_CEILING_C,
    DEFAULT_INDOOR_COUPLING_ALPHA,
    DEFAULT_INDOOR_FLOOR_C,
    DEFAULT_INDOOR_MODEL_ENABLED,
    DEFAULT_INDOOR_SETPOINT_C,
    DEFAULT_MAX_SOC,
    DEFAULT_MIN_SOC,
    DEFAULT_POWER_LIMIT_C_RATE,
    DEFAULT_REPLACEMENT_MIN_REMAINING_YEARS,
    DEGRADATION_ENGINES,
    REPLACEMENT_DECISIONS,
    RESOLUTIONS,
    SKIPPED_REPLACEMENT_ACTIONS,
    default_power_limit_c_rate,
)
from breos.degradation.history import MAX_CYCLES_PER_DAY, BatteryHistory
from breos.degradation.native import CALENDAR_PARAMETERS, CYCLE_PARAMETERS, check_resistance_fade_model
from breos.degradation.profiles import ENABLED_BLAST_MODEL_KEYS, SECOND_LIFE_BLAST_MODEL
from breos.economics import (
    COST_CONFIG_KEY_TO_PARAM,
    DEFAULT_DISCOUNT_RATE,
    DEFAULT_INFLATION_RATE,
    DEFAULT_INVERTER_LIFETIME_YEARS,
    NEVER_REPLACED,
    SIZE_PRICE_UNITS,
    CostParams,
    ExportTax,
    calculate_costs,
    default_amount_cost_keys,
    price_for_system,
    size_prices,
    split_size_prices,
)
from breos.electrical import (
    DEFAULT_CONDUCTOR_TEMP_C,
    MOUNTING_TEMPERATURE_RISE_C,
    ArrayMounting,
    ElectricalEnvironment,
    ElectricalSetup,
    PVString,
    cable_summary,
    check_topology,
    string_model_problems,
)
from breos.emissions import EmissionsParams
from breos.equipment import InverterSpec, MpptSpec
from breos.execution import (
    DEFAULT_EXECUTION_BACKEND,
    EXECUTION_BACKENDS,
    config_has_battery,
    resolve_execution_backend,
    validate_requested_backend,
)
from breos.holidays import NAMED_HOLIDAY_CALENDARS
from breos.inverter import AcCable, InverterConversion, inverter_ac_capacity_w
from breos.load_profiles import PROFILE_UNITS, resolve_profile_key, validate_profile_options
from breos.nasa_power import WEATHER_PROVIDERS, check_weather_year
from breos.price_file import PriceSeries
from breos.pv.decomposition import DECOMPOSITION_MODELS
from breos.pv.horizon import normalise_horizon_profile
from breos.pv.mismatch import DEFAULT_BYPASS_DIODE_VOLTAGE_V
from breos.pv.model_options import PER_ARRAY_MODEL_OPTION_KEYS, is_valid_albedo, normalise_model_name
from breos.pv.shading import ShadingTable
from breos.pv.temperature import validate_temperature_inputs
from breos.pv.tracker_shading import MAX_TRACKERS_PER_DIRECTION, DualAxisLayout
from breos.pv_modules import DEFAULT_MODULE, MODULES, PVModuleParams, catalogue_snapshot, get_module
from breos.resources import load_config_json
from breos.smart_charging import (
    DECISION_BOUNDARIES,
    DECISION_BOUNDARY_KEY,
    DEFAULT_PUBLICATION_DELAY_HOURS,
    FORECAST_FILES_KEY,
    FORECAST_KEY,
    FORECASTS,
    OVERLAP_POLICIES,
    PLANNER_KEYS,
    PLANNER_MODES,
    PLANNER_SETTINGS,
    PUBLICATION_DELAY_KEY,
    SMART_CHARGING_MODES,
    TARGET_INTERVAL_KEY,
    TARGET_INTERVALS,
    WEAR_COST_KEY,
    SmartChargingSpec,
    check_charge_windows,
    check_export_periods,
    check_mode_settings,
    check_monthly_targets,
    check_overlap_policy,
    check_period_overlap,
    check_target_interval,
)
from breos.solar import (
    BIFACIAL_MODELS,
    DEFAULT_BIFACIAL_MODEL,
    DEFAULT_DIFFUSE_IAM,
    DEFAULT_IAM_MODEL,
    DEFAULT_PEREZ_MODEL,
    DEFAULT_SOLAR_POSITION,
    DEFAULT_TEMPERATURE_MODEL,
    DEFAULT_TRANSPOSITION_MODEL,
    DIFFUSE_IAM_METHODS,
    IAM_MODELS,
    PEREZ_MODELS,
    SOLAR_POSITION_METHODS,
    SURFACE_TYPES,
    TEMPERATURE_MODELS,
    TRANSPOSITION_MODELS,
    estimate_optimal_tilt,
    resolve_pvwatts_losses,
)
from breos.solar import default_azimuth as default_azimuth_fn
from breos.tariffs import (
    BOUNDARY_POLICIES,
    DEFAULT_CURRENCY,
    FLAT_SYSTEM_SCHEDULE,
    SCHEDULE_CYCLES,
    AnnualNetworkCredit,
    ExportSpec,
    ReferenceTariffSpec,
    ScheduleDefinition,
    TariffPrices,
    TariffSchedule,
    TariffSpec,
    available_tariff_schedules,
    check_currency,
    get_schedule_definition,
    parse_schedule_definition,
    price_file_tariff,
    run_currency,
    schedule_resolution_minutes,
    storage_export_margins,
    validate_season_prices,
)
from breos.utils import get_hours_per_step, warn_caller
from breos.vehicle.config import VEHICLE_TABLE, VehicleConfig, validate_vehicle
from breos.vehicle.export import vehicle_export_warnings
from breos.weather import (
    BATTERY_LOCATIONS,
    IRRADIANCE_RESAMPLING_POLICIES,
    check_battery_location,
    validate_irradiance_resampling,
)

if TYPE_CHECKING:
    from breos.financing import Loan, Support

_NO_DEFAULT = object()


def _fraction(check: Checker) -> Checker:
    """``check``, whose range error says a rate is a fraction when the value looks like a percentage."""

    def checked(value: Any, where: str) -> Any:
        try:
            return check(value, where)
        except ValueError as exc:
            if isinstance(value, Real) and not isinstance(value, bool) and 1 <= abs(float(value)) < math.inf:
                raise ValueError(f"{exc} (rates are fractions: 0.05 means 5 %)") from None
            raise

    return checked


# Checks several keys share: a growth or discount rate, and an efficiency.
_RATE = _fraction(number(minimum=-1, maximum=1, min_exclusive=True, max_exclusive=True))


def _inverter_lifetime(value: Any, where: str) -> int | str:
    """Whole years, at least 1, or ``"never"`` (ADR 0003 E15)."""
    if value == NEVER_REPLACED:
        return NEVER_REPLACED
    try:
        return integer(minimum=1, whole_floats=True)(value, where)
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"'{where}' must be a whole number of years, at least 1, or \"never\"{got(value)}") from None


def _inverter_lifetime_argument(value: str) -> int | str:
    """The command line's text as a whole number, where it is one."""
    return int(value) if value.strip().lstrip("-").isdigit() else value


_EFFICIENCY = number(minimum=0, maximum=1, min_exclusive=True)
_EFFICIENCY_OR_NONE = number(minimum=0, maximum=1, min_exclusive=True, allow_none=True)
_TRACKING_MODES = ("fixed", "single_axis", "dual_axis")


def _count(value: Any, where: str) -> int:
    """A whole number of at least 1, such as a module count."""
    if not _is_int(value) or value < 1:
        kind = "" if _is_int(value) else "a whole number "
        raise ValueError(f"'{where}' must be {kind}>= 1{got(value)}")
    return value


def _module_key(value: Any, where: str) -> str:
    """A key of the PV module catalogue, read when checked, so a module added at run time counts."""
    if value not in MODULES:
        raise ValueError(f"Unknown PV module {value!r} for '{where}'. Available: {', '.join(sorted(MODULES))}")
    return value


def _albedo(value: Any, where: str) -> float:
    """A ground reflectance in [0, 1]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not is_valid_albedo(value):
        raise ValueError(f"'{where}' must be a number between 0 and 1")
    return float(value)


def _angle(low: float, high: float) -> Checker:
    return number(minimum=low, maximum=high, allow_none=True)


def _dual_axis_layout(value: Any, where: str) -> dict[str, Any]:
    return DUAL_AXIS_LAYOUT_TABLE.validate(value, where)


# The PV keys an array may set as well as the top level, checked alike in
# both places. None leaves a key unset, except where noted.
_PV_CHECKS: dict[str, Checker] = {
    "tilt": _angle(0, 90),
    "azimuth": _angle(0, 360),
    # Not optional: the top level always resolves a mode. An array takes optional(...).
    "tracking": choice(_TRACKING_MODES, case_insensitive=False),
    "axis_tilt": _angle(0, 90),
    "axis_azimuth": _angle(0, 360),
    "max_angle": _angle(0, 90),
    # A string such as "no" is truthy and would leave backtracking on.
    "backtrack": optional(boolean),
    "cross_axis_tilt": _angle(-90, 90),
    "dual_axis_max_tilt": _angle(0, 90),
    "dual_axis_layout": optional(_dual_axis_layout),
    "temperature_model": choice(TEMPERATURE_MODELS),
    # gcr feeds the infinite_sheds view factors and the backtracking schedule;
    # pvlib takes any ratio and quietly computes a different rotation.
    "gcr": number(minimum=0, maximum=1, min_exclusive=True),
    "transposition_model": optional(choice(TRANSPOSITION_MODELS)),
    "albedo": optional(_albedo),
    "surface_type": optional(choice(SURFACE_TYPES, case_insensitive=False)),
    "model_perez": optional(choice(PEREZ_MODELS, case_insensitive=False)),
    # None reads as "none", as the model name does.
    "bifacial_model": optional(choice(BIFACIAL_MODELS)),
    "pvrow_height": number(minimum=0, min_exclusive=True, allow_none=True),
    "pvrow_pitch": number(minimum=0, min_exclusive=True, allow_none=True),
}


@dataclass(frozen=True)
class AppConfigField:
    """Declarative metadata for one public App configuration key.

    Scientific constraints intentionally remain in the focused validators
    below. This registry owns the mechanical contract that would otherwise
    drift across defaults, the allowed-key list, CLI arguments, and CLI
    override propagation.

    ``doc`` describes the key in the generated configuration key reference
    (``tools/generate_config_docs.py``). ``default_doc`` replaces the default
    shown there when the value alone would mislead: a required key, or a
    table that is unset by default.

    ``cli_help`` puts the key on the command line. Its flag is the key with
    hyphens; set ``cli_flags`` only for another spelling or an alias.

    ``summary`` is the key's ``"section.name"`` place in the resolved-config
    summary that ``breos validate-config`` and ``breos run --dry-run`` print.
    Only the runner sections have none.

    ``check`` checks the value on its own, after the ``normalizer``; it is
    not written back. Rules that span keys stay in the validators. A
    :func:`~breos.config_schema.choice` check also gives ``cli_choices``.

    ``affects_inputs=False`` marks a key that does not reach
    :func:`breos.app_inputs.prepare_simulation_inputs`, directly or through
    the resolved location, orientation, tracking, arrays or module: it feeds
    dispatch, degradation, valuation, emissions or the backend, which run
    later, so the input cache leaves it out. Each such key is pinned by a
    test that changes it and compares the prepared inputs. The default is
    True, so a new key is part of the cache key until shown not to matter.

    ``revalue`` marks a price key that :meth:`breos.App.revalue` may change.
    ``exclusive_with`` names a key that sets the same thing, so one config
    layer may set only one of the two; a later layer that sets this key drops
    the other (:func:`override_config`).
    """

    default: Any = _NO_DEFAULT
    cli_flags: tuple[str, ...] = ()
    cli_type: Callable[[str], Any] | None = None
    cli_choices: tuple[str, ...] | None = None
    cli_help: str | None = None
    normalizer: Callable[[Any], Any] | None = None
    doc: str = ""
    default_doc: str | None = None
    summary: str | None = None
    check: Checker | None = None
    affects_inputs: bool = True
    revalue: bool = False
    exclusive_with: str | None = None

    def __post_init__(self) -> None:
        if self.cli_choices is None and isinstance(self.check, Choice):
            object.__setattr__(self, "cli_choices", self.check.options)

    @property
    def has_default(self) -> bool:
        return self.default is not _NO_DEFAULT


def _lower(value: Any) -> Any:
    return value.lower() if isinstance(value, str) and value else value


def _upper(value: Any) -> Any:
    return value.upper() if isinstance(value, str) and value else value


def _underscored(value: Any) -> Any:
    return value.replace("-", "_") if isinstance(value, str) and value else value


def _whole_number_text(value: Any) -> Any:
    return int(value) if isinstance(value, str) and value.isdecimal() else value


def _path_string(value: Any) -> str | None:
    return str(value) if value is not None else None


def _model_key(value: Any) -> Any:
    return value.strip().lower().replace("-", "_") if isinstance(value, str) else value


CALENDAR_MODELS: tuple[str, ...] = tuple(CALENDAR_PARAMETERS)


def check_calendar_model(value: Any, where: str) -> str:
    """Return a calendar aging model name as the aging model looks it up.

    The App and the optimizer both store the returned spelling, so a name
    that passes here cannot fail in ``_get_degradation_params``.
    """
    key = _model_key(value)
    if not isinstance(key, str) or key not in CALENDAR_MODELS:
        raise ValueError(f"'{where}' must be one of: {', '.join(CALENDAR_MODELS)}")
    return key


CYCLE_MODELS: tuple[str, ...] = tuple(CYCLE_PARAMETERS)


def check_cycle_model(value: Any, where: str) -> str:
    """Return a cycle aging model name as the aging model looks it up; see :func:`check_calendar_model`."""
    key = _model_key(value)
    if not isinstance(key, str) or key not in CYCLE_MODELS:
        raise ValueError(f"'{where}' must be one of: {', '.join(CYCLE_MODELS)}")
    return key


APP_CONFIG_FIELDS: dict[str, AppConfigField] = {
    # CLI-exposed fields are kept in parser display order. Required inputs have
    # no default; argparse still leaves them optional so --config can supply
    # them, and the existing App validators remain the source of required-key
    # errors.
    "location": AppConfigField(
        cli_help="Location preset key, for example 'porto'.",
        normalizer=_lower,
        doc=(
            'Preset key (e.g. `"porto"`, `"berlin"`) or `{"latitude": ..., "longitude": ..., "timezone": ...}`. See '
            "[Custom location](configuration.md#custom-location)"
        ),
        default_doc="*required*",
        summary="location.key",
    ),
    "n_modules": AppConfigField(
        cli_type=int,
        cli_help="Number of PV modules.",
        doc="Number of PV modules",
        default_doc="*required unless `pv_arrays` is set*",
        summary="pv.n_modules",
    ),
    "annual_consumption_kwh": AppConfigField(
        check=number(minimum=0, min_exclusive=True),
        cli_type=float,
        cli_help="Annual electricity demand in kWh.",
        doc="Annual electricity demand (kWh)",
        default_doc="*required*",
        summary="load.annual_consumption_kwh",
    ),
    "battery_kwh": AppConfigField(
        affects_inputs=False,
        check=number(minimum=0),
        default=0.0,
        cli_type=float,
        cli_help="Battery capacity in kWh.",
        doc=(
            "Nominal battery capacity in kWh (`0` = no battery). The SOC window sets the usable share; see [Battery "
            "capacity and the SOC window](configuration.md#battery-capacity-and-the-soc-window)"
        ),
        summary="battery.capacity_kwh",
    ),
    "battery_max_charge_power_w": AppConfigField(
        affects_inputs=False,
        check=number(minimum=0, allow_none=True),
        default=None,
        cli_type=float,
        cli_help="Maximum DC power entering the battery charge path in W (default: unlimited).",
        doc=(
            "Maximum DC power entering the battery charge path. `None` leaves it unlimited; with both absolute limits "
            "unset a DC-coupled battery runs at the default `battery_power_limit_c_rate`"
        ),
        summary="battery.max_charge_power_w",
    ),
    "battery_max_discharge_power_w": AppConfigField(
        affects_inputs=False,
        check=number(minimum=0, allow_none=True),
        default=None,
        cli_type=float,
        cli_help="Maximum battery AC power delivered to load in W (default: unlimited).",
        doc=(
            "Maximum battery AC power delivered to load. `None` leaves it unlimited; with both absolute limits unset "
            "a DC-coupled battery runs at the default `battery_power_limit_c_rate`"
        ),
        summary="battery.max_discharge_power_w",
    ),
    "battery_power_limit_c_rate": AppConfigField(
        affects_inputs=False,
        check=number(minimum=0, min_exclusive=True, allow_none=True, allow_inf=True),
        default=None,
        cli_type=float,
        cli_help=(
            "Symmetric charge and discharge limit on the stored energy as a multiple of capacity, "
            f"for example 1.0 for 1 C (default: {DEFAULT_POWER_LIMIT_C_RATE:g} for a DC-coupled battery "
            "without an absolute limit; inf for none). Scales with battery_kwh; a finite rate cannot be "
            "combined with battery_max_charge_power_w or battery_max_discharge_power_w, which replace the default."
        ),
        doc=(
            "Charge and discharge limit on the stored energy, as a multiple of capacity (1.0 = 1 C). It scales with "
            f"`battery_kwh`. Unset, a DC-coupled battery is limited to {DEFAULT_POWER_LIMIT_C_RATE:g} C, the "
            "continuous rating of most home batteries, unless `battery_max_charge_power_w` or "
            "`battery_max_discharge_power_w` replaces it; an AC-coupled battery is limited by its inverter. "
            "`inf` removes the limit. A finite rate cannot be combined with the two absolute limits"
        ),
        summary="battery.power_limit_c_rate",
    ),
    "battery_coupling": AppConfigField(
        check=choice(BATTERY_COUPLINGS, case_insensitive=False),
        default="dc",
        cli_help="Battery topology: 'dc' for a hybrid inverter, 'ac' for a battery inverter of its own.",
        doc=(
            '`"dc"` for a hybrid inverter that PV and the battery share, `"ac"` for a battery with its own '
            'bidirectional inverter on the AC bus beside the PV inverter. With `"ac"` the `inverter_*` keys '
            "describe the PV inverter only"
        ),
        summary="battery.coupling",
    ),
    "battery_inverter_ac_rating_kw": AppConfigField(
        exclusive_with="battery_inverter_kw_per_kwh",
        check=number(minimum=0, min_exclusive=True, allow_none=True),
        default=None,
        cli_type=float,
        cli_help="AC-coupled battery inverter's AC rating in kW.",
        doc=(
            "The AC-coupled battery inverter's AC rating in kW: its AC output discharging and AC input charging. "
            'With `battery_coupling = "ac"` and a battery, set this or `battery_inverter_kw_per_kwh`'
        ),
        summary="battery.inverter_ac_rating_kw",
    ),
    "battery_inverter_kw_per_kwh": AppConfigField(
        exclusive_with="battery_inverter_ac_rating_kw",
        check=number(minimum=0, min_exclusive=True, allow_none=True),
        default=None,
        cli_type=float,
        cli_help="AC-coupled battery inverter's AC rating per kWh of nominal battery capacity.",
        doc=(
            "The AC-coupled battery inverter's AC rating per kWh of nominal capacity, so a capacity sweep keeps one "
            "ratio. Instead of `battery_inverter_ac_rating_kw`"
        ),
        summary="battery.inverter_kw_per_kwh",
    ),
    "battery_inverter_efficiency": AppConfigField(
        check=_EFFICIENCY_OR_NONE,
        default=None,
        cli_type=float,
        cli_help="AC-coupled battery inverter's nominal efficiency (no default).",
        doc=(
            "The AC-coupled battery inverter's nominal efficiency, from a source for the product. It has no default "
            'and is required with `battery_coupling = "ac"` and a battery. Both directions use the PVWatts '
            "part-load curve; the charging direction is an assumption"
        ),
        summary="battery.inverter_efficiency",
    ),
    "battery_inverter_lifetime_years": AppConfigField(
        revalue=True,
        check=optional(_inverter_lifetime),
        default=None,
        cli_type=_inverter_lifetime_argument,
        cli_help="Whole years after which an AC-coupled battery's inverter is replaced, or 'never' (default: with the battery).",
        doc=(
            'Whole years after which the AC-coupled battery\'s inverter is replaced on its own, or `"never"`; a battery '
            "replacement then prices the pack alone. `None` replaces the inverter with the battery"
        ),
        summary="battery.inverter_lifetime_years",
    ),
    "battery_replacement_cost": AppConfigField(
        revalue=True,
        check=number(minimum=0, allow_none=True),
        default=None,
        cli_type=float,
        cli_help="Whole price of one battery replacement at t = 0 (default: calculated from the costs).",
        doc=(
            "The whole price of one battery replacement at t = 0. `None` prices the pack at `storage_cost_per_kwh`, "
            'adds `battery_replacement_cost_fixed` and, with `battery_coupling = "ac"`, the battery inverter. The '
            "terminal credit stays the pack's"
        ),
        summary="economics.battery_replacement_cost",
    ),
    "cost_preset": AppConfigField(
        revalue=True,
        affects_inputs=False,
        default=None,
        cli_help="Cost preset key, for example 'residential-pt'.",
        normalizer=_underscored,
        doc=(
            "Cost preset key from the packaged defaults; see [Packaged options](options.md#cost-presets). `None` uses "
            "the {py:class}`~breos.economics.CostParams` defaults"
        ),
        summary="economics.cost_preset",
    ),
    "currency": AppConfigField(
        revalue=True,
        affects_inputs=False,
        default=None,
        cli_help="ISO 4217 code of the run's money, for example 'USD' (default: the tariff's, else EUR).",
        normalizer=_upper,
        doc=(
            'ISO 4217 code of the run\'s money, such as `"USD"`. Every money input must be in it, and every money '
            "output is; BREOS does not convert. Unset, the run takes the `[tariff]` currency, else EUR. A run in "
            "another currency than EUR gives its costs in that currency; see [Currency](configuration.md#currency)"
        ),
        default_doc='*the `[tariff]` currency, else `"EUR"`*',
        summary="economics.currency",
    ),
    "emissions_country": AppConfigField(
        affects_inputs=False,
        default=None,
        cli_help="Country code for emissions, for example 'pt'.",
        normalizer=_upper,
        doc=(
            'Country code for CO2 calculations (`"PT"`, `"DE"`, `"ES"`, ...); see [Packaged '
            "options](options.md#emissions-factors)"
        ),
        summary="emissions.country",
    ),
    "pv_module": AppConfigField(
        check=optional(_module_key),
        default=None,
        cli_help="PV module catalogue key.",
        doc="Module key from the built-in catalogue. `None` uses `Trina_TSM_460NEG9R28`, a 460 W home panel",
        summary="pv.module",
    ),
    "load_profile": AppConfigField(
        default="demandlib_h0",
        cli_help="Load profile key; see 'breos list load-profiles'.",
        doc=(
            "Load profile key; see [Load profiles](configuration.md#load-profiles) and [Packaged "
            "options](options.md#load-profiles)"
        ),
        summary="load.load_profile",
    ),
    "rlp_directory": AppConfigField(
        default=None,
        cli_type=Path,
        cli_help="Directory containing licensed external RLP CSV files.",
        normalizer=_path_string,
        doc="Directory containing licensed external RLP CSVs for non-bundled load profiles",
        summary="load.rlp_directory",
    ),
    "load_profile_file": AppConfigField(
        default=None,
        cli_type=Path,
        cli_help=(
            "Load-profile CSV to read instead of the key's filename pattern; required for 'custom'. "
            "A relative path is taken inside rlp_directory when that is set."
        ),
        normalizer=_path_string,
        doc=(
            'Load-profile CSV to read instead of the key\'s filename pattern; required for `load_profile = "custom"`. '
            "A relative path is taken inside `rlp_directory` when that is set"
        ),
        summary="load.load_profile_file",
    ),
    "load_profile_column": AppConfigField(
        default=None,
        cli_help="For load_profile 'custom': the CSV column holding the load, if the file has several.",
        doc=(
            'For `load_profile = "custom"` only: the CSV column holding the load, if the file has several. Refused '
            "for any other profile"
        ),
        summary="load.load_profile_column",
    ),
    "load_profile_unit": AppConfigField(
        default=None,
        cli_choices=PROFILE_UNITS,
        cli_help="For load_profile 'custom': W or kW (mean power per row), or Wh or kWh (energy per row).",
        doc=(
            'Required for `load_profile = "custom"`, and refused for any other profile: `W` or `kW` (mean power per '
            "row), or `Wh` or `kWh` (energy per row)"
        ),
        summary="load.load_profile_unit",
    ),
    "tilt": AppConfigField(
        check=_PV_CHECKS["tilt"],
        default=None,
        cli_type=float,
        cli_help="PV tilt angle in degrees.",
        doc="Tilt angle (degrees). `None` estimates it from the latitude",
        summary="pv.tilt",
    ),
    "azimuth": AppConfigField(
        check=_PV_CHECKS["azimuth"],
        default=None,
        cli_type=float,
        cli_help="PV surface azimuth in degrees.",
        doc="Surface azimuth (degrees). `None` faces the equator: 180 in the northern hemisphere",
        summary="pv.azimuth",
    ),
    "transposition_model": AppConfigField(
        check=_PV_CHECKS["transposition_model"],
        default=DEFAULT_TRANSPOSITION_MODEL,
        cli_flags=("--transposition-model", "--sky-model"),
        cli_choices=tuple(TRANSPOSITION_MODELS),
        cli_help="Sky-diffusion model for POA transposition (default: perez).",
        doc=(
            "Sky-diffusion model used to project GHI/DHI/DNI onto the plane of array; see [Sky-diffusion "
            "model](configuration.md#sky-diffusion-transposition-model)"
        ),
        summary="pv.transposition_model",
    ),
    "albedo": AppConfigField(
        check=_PV_CHECKS["albedo"],
        default=None,
        cli_type=float,
        cli_help="Ground reflectance 0-1 (default: pvlib 0.25). Excludes --surface-type.",
        doc=(
            "Ground reflectance (0-1) for the ground-diffuse component; `None` uses pvlib's 0.25 default. Mutually "
            "exclusive with `surface_type`"
        ),
        summary="pv.albedo",
    ),
    "surface_type": AppConfigField(
        check=_PV_CHECKS["surface_type"],
        default=None,
        cli_choices=tuple(SURFACE_TYPES),
        cli_help="Named ground cover mapped to an albedo (alternative to --albedo).",
        doc="Named ground cover mapped to an albedo; an alternative to `albedo`",
        summary="pv.surface_type",
    ),
    "model_perez": AppConfigField(
        check=_PV_CHECKS["model_perez"],
        default=DEFAULT_PEREZ_MODEL,
        cli_flags=("--perez-model",),
        cli_choices=tuple(PEREZ_MODELS),
        cli_help="Perez coefficient set (only used with --transposition-model perez).",
        doc='Perez coefficient set; only used when `transposition_model = "perez"`',
        summary="pv.model_perez",
    ),
    "irradiance_resampling": AppConfigField(
        default="auto",
        cli_choices=IRRADIANCE_RESAMPLING_POLICIES,
        cli_help=(
            "Hourly irradiance to 15 minutes: auto conserves interval means; clear_sky reconstructs instant samples; "
            "quadrature derives GHI from one-minute DNI and DHI."
        ),
        doc=(
            'Hourly-to-15-minute irradiance policy: `"auto"` conserves declared interval means and uses '
            '`"clear_sky"` otherwise. `"clear_sky_energy_conserving"` requires interval-mean weather metadata. '
            "Each component is conserved independently; no GHI/DNI/DHI closure is enforced. "
            '`"quadrature"` derives GHI from DNI and DHI in every one-minute sample and averages the samples '
            "into quarter-hours, conserving interval-mean DNI and DHI"
        ),
        summary="simulation.irradiance_resampling",
    ),
    "irradiance_decomposition": AppConfigField(
        check=optional(choice(DECOMPOSITION_MODELS)),
        default=None,
        cli_choices=DECOMPOSITION_MODELS,
        cli_help="Estimate DNI/DHI from GHI with this pvlib model when the weather has GHI only.",
        doc=(
            "pvlib model that estimates DNI and DHI from GHI when the weather has GHI only; DHI follows from "
            'closure. `"erbs_driesse"` is the recommended choice. Weather that already has DNI and DHI is used as '
            "supplied; unset, GHI-only weather is an error"
        ),
        summary="simulation.irradiance_decomposition",
    ),
    "timeseries_pv_stages": AppConfigField(
        check=boolean,
        default=False,
        doc=(
            "Add the weather, plane-of-array irradiance, cell temperature and DC loss stages to "
            "`App.timeseries()`, one column each per step. They telescope to `PV_DC`. See "
            "[PV stages per step](interpreting-results.md#pv-stages-per-step)"
        ),
        summary="simulation.timeseries_pv_stages",
    ),
    "solar_position": AppConfigField(
        check=choice(SOLAR_POSITION_METHODS),
        default=DEFAULT_SOLAR_POSITION,
        cli_help=(
            "Where within each timestep the sun position is evaluated (default: auto, which reads the "
            "weather metadata and falls back to interval-start with a warning when it has no time basis)."
        ),
        doc=(
            'Where within each timestep the sun position is evaluated. `"weather"` reads the representative-time '
            "offset from content-bound weather metadata, including provider offsets for instantaneous irradiance "
            "and left- or right-labelled interval means, and raises when the metadata has no `radiation_time_basis`. "
            '`"auto"` is `"weather"` when the metadata states a `radiation_time_basis` and `"interval-start"`, '
            'with a warning, when it does not. `"interval-start"` takes the sun at the step label (the default '
            'before 0.8.0) and `"mid-interval"` half a timestep later'
        ),
        summary="pv.solar_position",
    ),
    "iam_model": AppConfigField(
        check=choice(IAM_MODELS),
        default=DEFAULT_IAM_MODEL,
        cli_help="Beam incidence-angle modifier (default: ashrae, historical compatibility).",
        doc=(
            'Beam incidence-angle modifier. `"physical"` uses pvlib\'s physical optics model and `"martin_ruiz"` its '
            "empirical model; the Ashrae default preserves historical results"
        ),
        summary="pv.iam_model",
    ),
    "diffuse_iam": AppConfigField(
        # None reads as "none": the PV model resolves the name with str().
        check=optional(choice(DIFFUSE_IAM_METHODS)),
        default=DEFAULT_DIFFUSE_IAM,
        cli_choices=tuple(DIFFUSE_IAM_METHODS),
        cli_help=(
            "Whether IAM is also applied to the diffuse POA components. 'marion' weighs sky- and "
            "ground-diffuse with the view-factor-integrated selected IAM model (default); 'none' applies IAM to beam only."
        ),
        doc=(
            'Whether the incidence-angle modifier also applies to the diffuse POA components. `"marion"` weighs sky- '
            "and ground-diffuse with the view-factor-integrated selected IAM model (Marion 2017); `none` applies "
            "IAM to beam only, a known ~0.5-1% overestimate"
        ),
        summary="pv.diffuse_iam",
    ),
    "temperature_model": AppConfigField(
        check=_PV_CHECKS["temperature_model"],
        default=DEFAULT_TEMPERATURE_MODEL,
        cli_help=(
            "Cell-temperature model / mounting preset. The pvsyst-* and sapm-* presets use documented "
            "mounting coefficients; noct-sam additionally requires sourced module NOCT and efficiency "
            "metadata (not yet bundled). Default: faiman, open rack."
        ),
        doc=(
            'Cell-temperature model and mounting preset. `"pvsyst-*"` and `"sapm-*"` use documented mounting '
            'coefficients; `"noct-sam"` needs sourced module NOCT and efficiency metadata, which no bundled module '
            "has yet. The default is Faiman, open rack. A `pv_arrays` entry may set its own"
        ),
        summary="pv.temperature_model",
    ),
    "bifacial_model": AppConfigField(
        check=_PV_CHECKS["bifacial_model"],
        default=DEFAULT_BIFACIAL_MODEL,
        cli_choices=tuple(BIFACIAL_MODELS),
        cli_help=(
            "Rear-irradiance model (default: none; infinite_sheds requires bifacial module metadata and row geometry)."
        ),
        doc=(
            'Rear-irradiance model. `"none"` is front-only production; `"infinite_sheds"` needs sourced module '
            "bifaciality plus `gcr`, `pvrow_height` and `pvrow_pitch`"
        ),
        summary="pv.bifacial_model",
    ),
    "pvrow_height": AppConfigField(
        check=_PV_CHECKS["pvrow_height"],
        default=None,
        cli_type=float,
        cli_help="PV row center height above ground; use the same unit as --pvrow-pitch.",
        doc=(
            'Height of the PV row center above ground; required by `"infinite_sheds"`, in the same unit as '
            "`pvrow_pitch`"
        ),
        summary="pv.pvrow_height",
    ),
    "pvrow_pitch": AppConfigField(
        check=_PV_CHECKS["pvrow_pitch"],
        default=None,
        cli_type=float,
        cli_help="Distance between PV rows; use the same unit as --pvrow-height.",
        doc='Distance between adjacent PV rows; required by `"infinite_sheds"`, in the same unit as `pvrow_height`',
        summary="pv.pvrow_pitch",
    ),
    "gcr": AppConfigField(
        check=_PV_CHECKS["gcr"],
        default=0.35,
        cli_type=float,
        cli_help="PV row ground coverage ratio (default: 0.35).",
        doc=(
            "Ground coverage ratio, the row width over the row spacing, for single-axis tracking and "
            "infinite-sheds bifacial geometry"
        ),
        summary="pv.gcr",
    ),
    "resolution": AppConfigField(
        check=choice(RESOLUTIONS, case_insensitive=False),
        default="h",
        cli_help="Simulation time resolution.",
        doc="Simulation time resolution",
        summary="load.resolution",
    ),
    "projection_years": AppConfigField(
        affects_inputs=False,
        check=_count,
        default=20,
        cli_type=int,
        cli_help="Economic projection horizon.",
        doc="Economic projection horizon in years",
        summary="economics.projection_years",
    ),
    "inflation_rate": AppConfigField(
        revalue=True,
        affects_inputs=False,
        check=_RATE,
        default=DEFAULT_INFLATION_RATE,
        cli_type=float,
        cli_help=(
            "General annual inflation. Import energy, the fixed charge and O&M escalate at it unless "
            "their own rate is set, and replacement prices inflate at it."
        ),
        doc=(
            "General annual inflation (nominal). Import energy, the fixed charge and O&M escalate at it unless their "
            "own rate is set; replacement prices inflate at it"
        ),
        summary="economics.inflation_rate",
    ),
    # ADR 0003 E2: separate escalators. None inherits inflation_rate, so a run
    # that sets none of them prices exactly as before.
    "import_price_escalation": AppConfigField(
        revalue=True,
        affects_inputs=False,
        check=optional(_RATE),
        default=None,
        cli_type=float,
        cli_help="Annual escalation of the import price and the fixed charge. Default: inflation_rate.",
        doc="Annual escalation of the import price and the fixed charge; `None` uses `inflation_rate`",
        summary="economics.import_price_escalation",
    ),
    "om_escalation": AppConfigField(
        revalue=True,
        affects_inputs=False,
        check=optional(_RATE),
        default=None,
        cli_type=float,
        cli_help="Annual escalation of O&M costs. Default: inflation_rate.",
        doc="Annual escalation of O&M costs; `None` uses `inflation_rate`",
        summary="economics.om_escalation",
    ),
    "replacement_cost_learning": AppConfigField(
        revalue=True,
        affects_inputs=False,
        check=_fraction(number(minimum=0, maximum=1, max_exclusive=True)),
        default=0.0,
        cli_type=float,
        cli_help="Annual fall in the battery replacement price, on top of inflation. Default 0.",
        doc=(
            "Annual fall in the battery replacement price on top of inflation: a swap at `t` years costs `C0 × (1 + "
            "inflation_rate)^t × (1 − learning)^t`. It does not lower the price of an AC-coupled battery's inverter"
        ),
        summary="economics.replacement_cost_learning",
    ),
    "sell_price_inflation": AppConfigField(
        revalue=True,
        affects_inputs=False,
        check=_RATE,
        default=0.0,
        cli_type=float,
        cli_help="Annual inflation of the grid export (sell) price. Default 0.",
        doc="Annual escalation of the grid export (sell) price",
        summary="economics.sell_price_inflation",
    ),
    "export_emissions_factor_gco2_kwh": AppConfigField(
        affects_inputs=False,
        check=number(minimum=0, allow_none=True),
        default=None,
        cli_type=float,
        cli_help="Exported-generation displacement factor in gCO2/kWh (default: grid avoided factor).",
        doc=(
            "Displacement factor for exported PV, in gCO2/kWh. `None` uses the preset's avoided-grid factor and "
            "reports that fallback"
        ),
        summary="emissions.export_factor_gco2_kwh",
    ),
    "discount_rate": AppConfigField(
        revalue=True,
        affects_inputs=False,
        check=_RATE,
        default=DEFAULT_DISCOUNT_RATE,
        cli_type=float,
        cli_help="Discount rate for NPV calculations.",
        doc="Nominal discount rate for NPV",
        summary="economics.discount_rate",
    ),
    "pv_degradation_rate": AppConfigField(
        # An array with age_years starts degraded at this rate.
        check=_fraction(number(minimum=0, maximum=1, max_exclusive=True)),
        default=0.005,
        cli_type=float,
        cli_help="Annual compound PV degradation rate; year 1 has none unless an array sets age_years.",
        doc=(
            "Annual PV degradation rate, compounded and counted from the start of each year, so year 1 has none "
            "unless an array sets `age_years`; see [Module aging](../api/pv.md#module-aging)"
        ),
        summary="pv.degradation_rate",
    ),
    "calendar_model": AppConfigField(
        affects_inputs=False,
        default="naumann_lam_field_calibrated_v3",
        cli_help="Battery calendar aging model.",
        normalizer=_model_key,
        doc=(
            "Battery calendar aging model. The default, the v3 field calibration, is fitted to laboratory storage "
            "tests and to five home systems together; with the ending `_low` or `_high` it has the rate of the slowest "
            "or the fastest of those homes. "
            '`"lfp_lab"` is fitted to the laboratory tests alone, with `"lfp_lab_low"` and `"lfp_lab_high"` for the '
            'slowest and the fastest cell type and `"lfp_lab_xu"` for another equation. '
            '`"naumann_lam_field_calibrated_v2"` was the default in 0.9 and 0.10, and '
            '`"naumann_lam_field_calibrated_v1"`, also without its version, before 0.9; see '
            "[Checking a result with a second model]"
            "(../api/degradation-models.md#checking-a-result-with-a-second-model)"
        ),
        summary="battery.calendar_model",
    ),
    "cycle_model": AppConfigField(
        affects_inputs=False,
        default="naumann",
        cli_help="Battery cycle aging model.",
        normalizer=_model_key,
        doc=(
            'Battery cycle aging model of the native engine. `"naumann"` grows with the square root of the full '
            'cycles and less for shallow ones; `"naumann_throughput"` has no credit for shallow cycles and '
            '`"naumann_linear"` takes more after about 1400 full cycles, and less before; see '
            "[Cycle ageing](../api/degradation-models.md#cycle-ageing)"
        ),
        summary="battery.cycle_model",
    ),
    "degradation_engine": AppConfigField(
        affects_inputs=False,
        default="native",
        cli_choices=DEGRADATION_ENGINES,
        cli_help="Battery degradation engine (default: native Naumann/Lam).",
        doc='`"native"` keeps Naumann/Lam; `"blast"` opts into a vendored BLAST cell model',
        summary="battery.degradation_engine",
    ),
    "blast_model": AppConfigField(
        affects_inputs=False,
        default=None,
        cli_help="Stable BLAST battery-model key; requires --degradation-engine blast.",
        doc='Stable BLAST model key; required with `degradation_engine = "blast"` and invalid with the native engine',
        summary="battery.blast_model",
    ),
    "inverter_efficiency": AppConfigField(
        affects_inputs=False,
        check=_EFFICIENCY,
        default=0.96,
        cli_type=float,
        cli_help="Inverter efficiency.",
        doc="Nominal inverter efficiency used by the PVWatts part-load curve",
        summary="inverter.efficiency",
    ),
    "inverter_loading_ratio": AppConfigField(
        exclusive_with="inverter_ac_rating_kw",
        affects_inputs=False,
        default=1.25,
        cli_type=float,
        cli_help="DC/AC oversizing ratio.",
        doc=(
            "DC/AC oversizing ratio; also sets the inverter AC rating that clips production and that CAPEX "
            "prices. Not with `inverter_ac_rating_kw`"
        ),
        summary="inverter.loading_ratio",
    ),
    "inverter_ac_rating_kw": AppConfigField(
        exclusive_with="inverter_loading_ratio",
        affects_inputs=False,
        check=number(minimum=0, min_exclusive=True, allow_none=True),
        default=None,
        cli_type=float,
        cli_help="Absolute inverter AC rating in kW, instead of --inverter-loading-ratio.",
        doc=(
            "Absolute inverter AC rating in kW, instead of `inverter_loading_ratio`: it clips production and "
            "CAPEX prices it. Not with `inverter_loading_ratio`"
        ),
        summary="inverter.ac_rating_kw",
    ),
    "inverter_lifetime_years": AppConfigField(
        revalue=True,
        affects_inputs=False,
        check=_inverter_lifetime,
        default=DEFAULT_INVERTER_LIFETIME_YEARS,
        cli_type=_inverter_lifetime_argument,
        cli_help="Whole years after which the PV or hybrid inverter is replaced, or 'never'. Default 15.",
        doc=(
            "Whole years after which the PV or hybrid inverter is replaced at its year-0 price with inflation, while "
            'at least one project year is left; `"never"` leaves replacements out. An AC-coupled battery\'s inverter is '
            "replaced with the battery instead"
        ),
        summary="inverter.lifetime_years",
    ),
    "inverters": AppConfigField(
        default=None,
        doc=(
            "Specified inverters, checked with `pv_strings` against `electrical_environment`; see "
            "[`[[inverters]]`](#inverters). Their summed `nominal_power_w` replaces `inverter_loading_ratio` and "
            "`inverter_ac_rating_kw`. Set with `pv_strings` and `electrical_environment`"
        ),
        summary="inverter.specs",
    ),
    "pv_strings": AppConfigField(
        default=None,
        doc=(
            "String topology: which modules of which array connect to which inverter input; see "
            "[`[[pv_strings]]`](#pv_strings). Set with `inverters` and `electrical_environment`"
        ),
        summary="inverter.strings",
    ),
    "electrical_environment": AppConfigField(
        default=None,
        doc=(
            "Design temperatures and mounting for the string check; see "
            "[`[electrical_environment]`](#electrical_environment). Set with `inverters` and `pv_strings`"
        ),
        summary="inverter.electrical_environment",
    ),
    "ac_cable": AppConfigField(
        default=None,
        doc=(
            "The AC cable from the inverter to the meter, whose I²R loss the dispatch takes from the inverter's "
            "output; see [`[ac_cable]`](#ac_cable) and [AC cable](configuration.md#ac-cable)"
        ),
        summary="inverter.ac_cable",
    ),
    "electrical_fidelity": AppConfigField(
        check=choice(("aggregate", "string"), case_insensitive=False),
        default="aggregate",
        normalizer=_lower,
        doc=(
            'How energy depends on the string topology: `"aggregate"` ignores it; `"string"` applies each MPPT '
            "input's voltage, current and power limits, the inverter's power limit and its start-up voltage. "
            '`"string"` needs `inverters`, `pv_strings` and '
            "`electrical_environment`, a wiring without structural errors, and one inverter, or several with no "
            'battery or an AC-coupled one (`battery_coupling = "ac"`)'
        ),
        summary="inverter.electrical_fidelity",
    ),
    "start_date": AppConfigField(
        default="2023-01-01",
        cli_help="First simulated day: 1 January of the study year, YYYY-01-01.",
        doc=(
            "1 January of the study year, `YYYY-01-01`. The App simulates that year, or the `period` window in it. "
            "Monte Carlo does not use it for the load or weather; its `target_year` sets the study year"
        ),
        summary="load.start_date",
    ),
    # The [period] table (#242). Omitted: the whole calendar year of start_date.
    "period": AppConfigField(
        doc=(
            "Simulate only the window from `start` to `end`, local dates in the year of `start_date`, `end` "
            "exclusive. The window runs once: energy and year-1 money cover the window, and lifetime economics are "
            "`None`. See "
            "[`[period]`](#period) and [Simulate part of a year](configuration.md#simulate-part-of-a-year)"
        ),
        default_doc="*unset*",
        summary="simulation.period",
    ),
    # The [tariff] table (ADR 0002). Omitted: flat prices from the cost preset.
    "tariff": AppConfigField(
        revalue=True,
        affects_inputs=False,
        default=None,
        doc=(
            "Time-of-use import and export prices on a bundled or custom schedule, replacing the flat "
            "`costs.electricity_cost`, "
            "`costs.electricity_sold_cost` and `costs.daily_power_cost`; see [`[tariff]`](#tariff) and [Time-of-use "
            "tariffs](configuration.md#time-of-use-tariffs)"
        ),
        default_doc="*unset*",
        summary="economics.tariff",
    ),
    "reference_tariff": AppConfigField(
        revalue=True,
        affects_inputs=False,
        default=None,
        doc=(
            "What the household would pay without the system: an import price, by period or flat, and a fixed "
            "charge, independent of the system's `[tariff]`. Unset, the no-system baseline is priced at the "
            "system's own prices; see [`[reference_tariff]`](#reference_tariff) and [No-system reference "
            "tariff](configuration.md#no-system-reference-tariff)"
        ),
        default_doc="*unset*",
        summary="economics.reference_tariff",
    ),
    # The [export] table (ADR 0010). Omitted: no store exports from storage.
    "export": AppConfigField(
        revalue=True,
        affects_inputs=False,
        doc=(
            'Storage export prices (for the vehicle in `"v2g"` mode or the stationary battery) and site connection '
            "limits. `prices` needs a `[tariff]` and is required when a store names `export_periods`. PV exported "
            "directly keeps `tariff.export_prices`. The sizing optimizer supports stationary battery export and site "
            "connection limits. Energy community participants with PV support stationary battery export. "
            "Community sites support connection limits. Load-only community households can set an import limit and "
            "an optional power factor, which needs a limit. See [`[export]`](#export)"
        ),
        default_doc="*unset*",
    ),
    "terminal_value": AppConfigField(
        revalue=True,
        default=None,
        doc=(
            "Optional estimate of the final battery pack's residual value from its capacity health; see "
            "[`[terminal_value]`](#terminal_value) and "
            "[Estimated battery residual value](configuration.md#estimated-battery-residual-value)"
        ),
        default_doc="*unset (basis = none)*",
        summary="economics.terminal_value",
    ),
    "support": AppConfigField(
        affects_inputs=False,
        revalue=True,
        default=None,
        doc=(
            "List of grants, refunds and tax credits, each a `[[support]]` table; see [`[[support]]`](#support) and "
            "[Support and loans](configuration.md#support-and-loans)"
        ),
        default_doc="*unset*",
        summary="economics.support",
    ),
    "loan": AppConfigField(
        affects_inputs=False,
        revalue=True,
        default=None,
        doc="A loan for the system; see [`[loan]`](#loan) and [Support and loans](configuration.md#support-and-loans)",
        default_doc="*unset*",
        summary="economics.loan",
    ),
    # Without a default, so other runs' records do not gain an empty key.
    "export_tax": AppConfigField(
        affects_inputs=False,
        revalue=True,
        doc=(
            "A yearly tax on the income from export; see [`[export_tax]`](#export_tax) and "
            "[Tax on export income](configuration.md#tax-on-export-income)"
        ),
        default_doc="*unset*",
        summary="economics.export_tax",
    ),
    "tariff_change": AppConfigField(
        affects_inputs=False,
        revalue=True,
        default=None,
        doc=(
            "List of later tariffs, each a `[[tariff_change]]` table with the project year it starts in; see "
            "[`[[tariff_change]]`](#tariff_change) and "
            "[Change the tariff in a later year](configuration.md#change-the-tariff-in-a-later-year)"
        ),
        default_doc="*unset*",
        summary="economics.tariff_change",
    ),
    # Without a default, so other runs' records do not gain an empty key.
    "tariff_option": AppConfigField(
        affects_inputs=False,
        revalue=True,
        doc=(
            "List of tariffs on offer, each a `[[tariff_option]]` table; every project year is billed at the cheapest. "
            "See [`[[tariff_option]]`](#tariff_option) and "
            "[Take the cheapest tariff each year](configuration.md#take-the-cheapest-tariff-each-year)"
        ),
        default_doc="*unset*",
        summary="economics.tariff_option",
    ),
    # The [smart_charging] table (ADR 0002). Omitted: greedy self-consumption.
    "smart_charging": AppConfigField(
        affects_inputs=False,
        default=None,
        doc=(
            "Battery dispatch by tariff period: grid charging toward a fixed target or, experimentally, a daily "
            "planned target in the listed charge periods, or discharge only in the listed periods; see "
            "[`[smart_charging]`](#smart_charging) and [Smart charging](configuration.md#smart-charging)"
        ),
        default_doc="*unset*",
        summary="battery.smart_charging",
    ),
    "vehicle": AppConfigField(
        doc="Vehicle equipment, prices and schedule for App and paired Monte Carlo households. See [vehicle](#vehicle)",
        affects_inputs=False,
        revalue=True,
        default_doc="*unset*",
    ),
    "weather_file": AppConfigField(
        exclusive_with="weather_source",
        default=None,
        cli_type=Path,
        cli_help=(
            "One-year weather CSV to simulate, instead of the weather/ cache or a PVGIS fetch. "
            "A relative path is taken from the working directory."
        ),
        normalizer=_path_string,
        doc=(
            "One-year weather CSV (or gzip-compressed `.csv.gz`) to simulate, in the layout of the cached "
            "`weather/` files, instead of the `weather/` cache or a PVGIS fetch. Any filename and any location "
            "work. A relative path is taken from the working directory. The file's path and SHA-256 digest are "
            "recorded under `provenance.weather`; see [Run offline with cached "
            "weather](../how-to/offline-weather.md#name-the-weather-file)"
        ),
        summary="simulation.weather_file",
    ),
    "weather_source": AppConfigField(
        exclusive_with="weather_file",
        default=None,
        cli_help=(
            "Source part of the cached weather/<location>_tmy_*_<source>.csv (or .csv.gz) file to use when several "
            "TMY files exist for the location preset, for example 'pvgis-sarah3'."
        ),
        doc=(
            "Source part of the cached `weather/<location>_tmy_<years>_<source>.csv` (or gzip-compressed `.csv.gz`) "
            'file to load, e.g. `"pvgis-sarah3"`. Needed only when several TMY files exist for a location preset; see '
            "[Run offline with cached weather](../how-to/offline-weather.md)"
        ),
        summary="simulation.weather_source",
    ),
    "weather_provider": AppConfigField(
        default="pvgis",
        normalizer=_lower,
        check=choice(WEATHER_PROVIDERS),
        cli_help="Service that supplies the weather when no local file is used.",
        doc=(
            '`"pvgis"` uses a matching file in `weather/`, or else fetches a typical year from PVGIS. `"nasa-power"` '
            "reads no local file and fetches from NASA POWER, for use when PVGIS is not available. Its sunlight grid "
            "is coarser and it has no terrain shading; see "
            "[When PVGIS is not available](../how-to/offline-weather.md#when-pvgis-is-not-available)"
        ),
        summary="simulation.weather_provider",
    ),
    "weather_year": AppConfigField(
        default="typical",
        check=check_weather_year,
        normalizer=_whole_number_text,
        cli_help="Year of NASA POWER weather: 'typical', 'nearest-average' or a year such as 2019.",
        doc=(
            'Year of NASA POWER weather. `"typical"` joins the most typical month of each kind from 2005 to 2023 '
            '(ISO 15927-4), `"nearest-average"` takes the one real year with sunlight nearest to their average, and a '
            'number such as `2019` takes that year. PVGIS supplies `"typical"` only'
        ),
        summary="simulation.weather_year",
    ),
    "costs": AppConfigField(
        revalue=True,
        affects_inputs=False,
        doc="Cost overrides layered over the selected preset and the built-in defaults; see [`[costs]`](#costs)",
        default_doc="*unset*",
        summary="economics.costs",
    ),
    "pv_arrays": AppConfigField(
        default=None,
        doc=(
            "List of arrays, each with at least `modules`; other keys inherit from the top level. The array module "
            "total replaces "
            "`n_modules`; see [`[[pv_arrays]]`](#pv_arrays)"
        ),
        summary="pv.arrays",
    ),
    "tracking": AppConfigField(
        check=_PV_CHECKS["tracking"],
        default="fixed",
        doc="Tracking mode",
        summary="pv.tracking",
    ),
    "axis_tilt": AppConfigField(
        check=_PV_CHECKS["axis_tilt"],
        default=0.0,
        doc="Single-axis tracker axis tilt (degrees)",
        summary="pv.axis_tilt",
    ),
    "axis_azimuth": AppConfigField(
        check=_PV_CHECKS["axis_azimuth"],
        default=None,
        doc="Tracker axis azimuth (degrees). `None` sets it from the latitude",
        summary="pv.axis_azimuth",
    ),
    "max_angle": AppConfigField(
        check=_PV_CHECKS["max_angle"],
        default=60.0,
        doc="Single-axis tracker maximum rotation angle (degrees)",
        summary="pv.max_angle",
    ),
    "backtrack": AppConfigField(
        check=_PV_CHECKS["backtrack"],
        default=True,
        doc="Whether single-axis trackers backtrack to avoid row shading. When false, the rows shade each other",
        summary="pv.backtrack",
    ),
    "cross_axis_tilt": AppConfigField(
        check=_PV_CHECKS["cross_axis_tilt"],
        default=0.0,
        doc="Cross-axis terrain slope for single-axis tracking (degrees)",
        summary="pv.cross_axis_tilt",
    ),
    "dual_axis_max_tilt": AppConfigField(
        check=_PV_CHECKS["dual_axis_max_tilt"],
        default=90.0,
        doc="Maximum panel tilt for dual-axis tracking (degrees)",
        summary="pv.dual_axis_max_tilt",
    ),
    "dual_axis_layout": AppConfigField(
        check=_PV_CHECKS["dual_axis_layout"],
        default=None,
        doc=(
            "Size and spacing of the dual-axis trackers, which then shade each other; see "
            "[`[dual_axis_layout]`](#dual_axis_layout). `None` is one tracker alone"
        ),
        summary="pv.dual_axis_layout",
    ),
    # The BatteryConfig defaults, so the App and the optimizer, which leaves
    # unset battery settings to BatteryConfig, resolve the same window.
    "battery_min_soc": AppConfigField(
        affects_inputs=False,
        default=DEFAULT_MIN_SOC,
        doc="Battery SOC floor, as a fraction of nominal SOH-derated capacity",
        summary="battery.min_soc",
    ),
    "battery_max_soc": AppConfigField(
        affects_inputs=False,
        default=DEFAULT_MAX_SOC,
        doc="Battery SOC ceiling, on the same basis as `battery_min_soc`",
        summary="battery.max_soc",
    ),
    "battery_eol_percentage": AppConfigField(
        affects_inputs=False,
        check=number(minimum=0, maximum=1, min_exclusive=True, max_exclusive=True),
        default=DEFAULT_EOL_PERCENTAGE,
        doc=(
            "SOH fraction at which the battery reaches end of life: it is replaced, or, when the replacement is "
            "skipped, kept or retired"
        ),
        summary="battery.eol_percentage",
    ),
    "battery_initial_soh": AppConfigField(
        affects_inputs=False,
        check=number(minimum=0, maximum=1, min_exclusive=True),
        default=1.0,
        doc=(
            "State of health at which the first battery starts, as a fraction: 0.8 is a used battery with 80 % of "
            "`battery_kwh` left. Must be above `battery_eol_percentage`. Its past is one repeated day, see "
            "[`[battery_history]`](#battery_history). `battery_replacement_soh` sets a used replacement. Has no effect with "
            "`battery_kwh = 0`"
        ),
        summary="battery.initial_soh",
    ),
    "battery_replacement_soh": AppConfigField(
        affects_inputs=False,
        check=number(minimum=0, maximum=1, min_exclusive=True),
        default=1.0,
        doc=(
            "State of health of the battery that replaces a worn one, as a fraction: 1.0 is a new battery, 0.8 a used "
            "one of the same `battery_kwh`. Below 1 it must be above `battery_eol_percentage` and needs "
            "`battery_replacement_cost`. Its past is the same day as for `battery_initial_soh`"
        ),
        summary="battery.replacement_soh",
    ),
    "battery_history": AppConfigField(
        affects_inputs=False,
        default=None,
        doc=(
            "What a used battery did before the project. `None` uses the reference day. Only with "
            "`battery_initial_soh` or `battery_replacement_soh` below 1. See [`[battery_history]`](#battery_history)"
        ),
        summary="battery.history",
    ),
    "battery_lifetime_years": AppConfigField(
        affects_inputs=False,
        check=_inverter_lifetime,
        default=NEVER_REPLACED,
        cli_type=_inverter_lifetime_argument,
        cli_help="Whole years after which the battery is replaced even if its capacity is still good, or 'never' (default).",
        doc=(
            "Whole years after which the battery is at its end of life, even above `battery_eol_percentage`; whichever "
            'limit comes first counts. `"never"` leaves the decision to capacity alone. See '
            "[Battery age limit](configuration.md#battery-age-limit)"
        ),
        summary="battery.lifetime_years",
    ),
    "battery_enable_replacement": AppConfigField(
        affects_inputs=False,
        check=boolean,
        default=True,
        doc=(
            "Whether a battery that reaches end of life is replaced. `false` skips every replacement: the battery "
            "keeps ageing below its threshold, or is retired, as `battery_skipped_replacement_action` says. See "
            "[Running without replacement](configuration.md#running-without-replacement)"
        ),
        summary="battery.enable_replacement",
    ),
    "battery_allow_terminal_replacement": AppConfigField(
        affects_inputs=False,
        check=boolean,
        default=True,
        doc=(
            "Whether a battery that reaches end of life in the horizon's final degradation period is replaced. That "
            "period ends on the last simulated step: the last whole day, a trailing partial day, or a span shorter "
            "than a day. `false` skips only that replacement and its cost; the period is still aged. See "
            "[Battery replacement at the end of the horizon]"
            "(configuration.md#battery-replacement-at-the-end-of-the-horizon)"
        ),
        summary="battery.allow_terminal_replacement",
    ),
    "battery_replacement_min_remaining_years": AppConfigField(
        affects_inputs=False,
        check=number(minimum=0),
        default=DEFAULT_REPLACEMENT_MIN_REMAINING_YEARS,
        doc=(
            "Fewest project years a replacement battery must have left to serve. A battery that reaches end of "
            "life with less than this left before the end of the horizon is not replaced; it keeps ageing below "
            "its end-of-life threshold. `0` replaces at every end of life. See "
            "[Battery replacement at the end of the horizon]"
            "(configuration.md#battery-replacement-at-the-end-of-the-horizon)"
        ),
        summary="battery.replacement_min_remaining_years",
    ),
    "battery_replacement_delay_to": AppConfigField(
        affects_inputs=False,
        check=number(minimum=0, maximum=1, min_exclusive=True, max_exclusive=True, allow_none=True),
        default=None,
        doc=(
            'Lowest health, as a fraction, to which `battery_replacement_decision = "economic"` may delay a '
            "replacement. It then also tries a replacement at every 0.05 of health from `battery_eol_percentage` "
            "down to this value, which takes longer. `None` replaces at the threshold or not at all. See "
            "[Delaying a replacement](configuration.md#delaying-a-replacement)"
        ),
        summary="battery.replacement_delay_to",
    ),
    "battery_skipped_replacement_action": AppConfigField(
        affects_inputs=False,
        check=choice(SKIPPED_REPLACEMENT_ACTIONS, case_insensitive=False),
        default="keep",
        doc=(
            'What happens to a battery whose end-of-life replacement is skipped. `"keep"` leaves it in service '
            'below its threshold until its state of health reaches 0, when it is retired; `"retire"` switches it '
            "off, and the project finishes PV-only. Applies only when "
            "`battery_enable_replacement`, `battery_replacement_min_remaining_years` or "
            "`battery_allow_terminal_replacement` skips a swap. See "
            "[Retiring the battery instead of keeping it](configuration.md#retiring-the-battery-instead-of-keeping-it)"
        ),
        summary="battery.skipped_replacement_action",
    ),
    "battery_replacement_decision": AppConfigField(
        affects_inputs=False,
        check=choice(REPLACEMENT_DECISIONS, case_insensitive=False),
        default="threshold",
        doc=(
            'How an end-of-life replacement is decided. `"threshold"` replaces the battery whenever its health '
            'crosses `battery_eol_percentage`, unless a guard skips it. `"economic"` also compares, at each '
            "crossing, replacing it with keeping or retiring it, over the rest of the horizon with perfect "
            "foresight, and takes the alternative with the highest NPV. It runs the projection about twice per "
            "threshold replacement more. See "
            "[Deciding replacement on economics](configuration.md#deciding-replacement-on-economics)"
        ),
        summary="battery.replacement_decision",
    ),
    "battery_rte": AppConfigField(
        affects_inputs=False,
        check=_EFFICIENCY_OR_NONE,
        default=None,
        doc=(
            "Battery round-trip efficiency, split evenly across charge and discharge; `None` is "
            f"{DEFAULT_CHARGE_EFFICIENCY * DEFAULT_DISCHARGE_EFFICIENCY:.2f}"
        ),
        summary="battery.round_trip_efficiency",
    ),
    "enable_resistance_fade": AppConfigField(
        affects_inputs=False,
        check=boolean,
        default=False,
        doc=(
            "Grow the battery's internal resistance as it ages (Naumann). The charge and discharge losses grow "
            "in proportion to the resistance, treating the whole loss as ohmic. Native engine only: it cannot "
            'be combined with `degradation_engine = "blast"` or `calendar_model = "lfp_lab_xu"`'
        ),
        summary="battery.enable_resistance_fade",
    ),
    "pv_loss_overrides": AppConfigField(
        default=None,
        doc='Per-component overrides (percent) for the fixed PVWatts system losses, e.g. `{"shading": 0.0}`',
        summary="pv.pv_loss_overrides",
    ),
    "horizon_profile": AppConfigField(
        default=None,
        doc=(
            "Far-horizon profile as `[[azimuth_deg, elevation_deg], ...]`. Points are circularly interpolated; direct "
            "beam is removed while the sun is on or below the terrain line. Needs weather explicitly marked as "
            "unshaded"
        ),
        summary="pv.horizon_profile",
    ),
    "battery_temperature": AppConfigField(
        default="weather",
        doc=(
            'Battery temperature used for degradation: `"weather"`, a fixed temperature in °C, or a timestamped CSV '
            "path. The indoor model then remaps it unless `battery_indoor_model` disables it or the battery is outdoors"
        ),
        summary="battery.temperature",
    ),
    "battery_location": AppConfigField(
        check=choice(BATTERY_LOCATIONS, case_insensitive=False),
        default="indoors",
        cli_help="Where the battery stands: 'indoors' (default) or 'outdoors_shade', at the weather's air temperature.",
        doc=(
            'Where the battery stands. `"indoors"` buffers the outdoor temperature as `battery_indoor_model` says; '
            '`"outdoors_shade"` takes the weather\'s air temperature as it is. See '
            "[Battery temperature and location](configuration.md#battery-temperature-and-location)"
        ),
        summary="battery.location",
    ),
    "battery_indoor_model": AppConfigField(
        default=None,
        doc=(
            "Indoor-temperature model settings. `None` applies the default indoor buffering to a battery indoors; `{enabled = false}` uses "
            "`battery_temperature` without remapping. See [`[battery_indoor_model]`](#battery_indoor_model)"
        ),
        summary="battery.indoor_model",
    ),
    "execution_backend": AppConfigField(
        default=DEFAULT_EXECUTION_BACKEND,
        cli_choices=EXECUTION_BACKENDS,
        cli_help=(
            "How the time-step loops run. 'auto' runs 'numba' when Numba is installed and "
            "'python' otherwise; 'python' is the numerical reference; 'numba' is the optional "
            "compiled path that reproduces it bit for bit, except for strings with module shading, "
            'and needs the extra: pip install "breos[fast]".'
        ),
        doc=(
            'How the time-step loops run. `"auto"` runs `"numba"` when Numba is installed and `"python"` '
            'otherwise; `"python"` is the numerical reference; `"numba"` is the optional compiled path and needs '
            '`pip install "breos[fast]"`. The compiled path reproduces the reference bit for bit, '
            "except with `module_shading`: see [Numba and module shading]"
            "(../how-to/sky-model-and-horizon.md#numba-and-module-shading)"
        ),
        summary="simulation.execution_backend",
    ),
    # Runner sections are accepted by App resolution so each workflow can use
    # the same base config validation. The CLI validates their own structure.
    "montecarlo": AppConfigField(
        doc=(
            "Monte Carlo study controls, read by `breos montecarlo`; see [Monte "
            "Carlo](monte-carlo.md#configure-a-study)"
        ),
        default_doc="*unset*",
    ),
    "sweep": AppConfigField(
        doc="Parameter grid, read by `breos sweep`; see [Run a parameter sweep](../how-to/parameter-sweep.md)",
        default_doc="*unset*",
    ),
}

# The flag of a command-line key is the key with hyphens, unless the field spells its own.
for _key, _field in APP_CONFIG_FIELDS.items():
    if _field.cli_help is not None and not _field.cli_flags:
        object.__setattr__(_field, "cli_flags", ("--" + _key.replace("_", "-"),))

DEFAULTS: dict[str, Any] = {name: field.default for name, field in APP_CONFIG_FIELDS.items() if field.has_default}

# Everything at the top level must be registered so typos (e.g.
# ``batery_kwh``) fail loudly instead of being silently dropped by defaults.
ALLOWED_CONFIG_KEYS: frozenset[str] = frozenset(APP_CONFIG_FIELDS)

# Cost override keys use the preset-catalog vocabulary; ``breos.economics``
# translates them to CostParams for App and the lower-level helper alike.
COST_OVERRIDE_KEYS: frozenset[str] = frozenset(COST_CONFIG_KEY_TO_PARAM)
_plain_price = number(minimum=0)


def _price_or_sizes(value: Any, where: str) -> Any:
    """One price per unit, or a list of ``[size, price]`` pairs."""
    return size_prices(value, where) if isinstance(value, (list, tuple)) else _plain_price(value, where)


COSTS_TABLE = TableSpec(
    "costs",
    keys={key: _price_or_sizes if key in SIZE_PRICE_UNITS else _plain_price for key in COST_OVERRIDE_KEYS},
    docs={
        "electricity_cost": "Flat import price, per kWh at year-1 prices",
        "electricity_sold_cost": "Flat export price, per kWh at year-1 prices",
        "daily_power_cost": "Fixed grid-connection charge per day, at year-1 prices",
        "module_cost_per_w": "PV module price per W of module rating",
        "storage_cost_per_kwh": (
            "Battery price per kWh of nominal capacity; also the t = 0 price of each replacement, unless "
            "`battery_replacement_cost` sets one; a number, or [prices by size](configuration.md#prices-that-depend-on-the-size)"
        ),
        "inverter_cost_per_kw_hybrid": (
            'Hybrid inverter price per kW of AC rating, for a DC-coupled system with a battery (`battery_coupling = "dc"`)'
            "; a number, or [prices by size](configuration.md#prices-that-depend-on-the-size)"
        ),
        "inverter_cost_per_kw_simple": (
            'PV inverter price per kW of AC rating, for a PV-only system and, with `battery_coupling = "ac"`, for '
            "the PV inverter whether or not there is a battery; a number, or [prices by size](configuration.md#prices-that-depend-on-the-size)"
        ),
        "battery_inverter_cost_per_kw": (
            'An AC-coupled battery inverter\'s price per kW of its AC rating, required with `battery_coupling = "ac"` '
            "and a battery; paid again at each battery replacement. It has no default; 0 states that another price, "
            "such as `storage_cost_per_kwh`, already includes it; a number, or [prices by size](configuration.md#prices-that-depend-on-the-size)"
        ),
        "inverter_cost_fixed": (
            "The part of the price of each PV or hybrid inverter that does not depend on its size, added to the price "
            "per kW; paid for each of `[[inverters]]`, and again when that inverter is replaced"
        ),
        "battery_inverter_cost_fixed": (
            "The part of the price of an AC-coupled battery's own inverter that does not depend on its size, added to "
            "`battery_inverter_cost_per_kw`; refused with a DC-coupled battery"
        ),
        "inverter_replacement_labour": (
            "Labour for each inverter replaced at the end of its own life, at t = 0 prices. Not paid at the first "
            "installation, nor for a battery inverter replaced with its battery"
        ),
        "installation_cost_per_module": "Installation cost per PV module",
        "installation_cost_per_kwp": (
            "Installation cost per kWp of modules, added to the cost per module. For a quote per installed kWp, set "
            "`module_cost_per_w` and the costs per module to 0 and leave out the inverter, which BREOS prices apart; a number, or [prices by size](configuration.md#prices-that-depend-on-the-size)"
        ),
        "installation_cost_pv": (
            "Fixed PV installation cost, whatever the number of modules; not paid by a system without modules"
        ),
        "installation_cost_battery": (
            "Fixed battery installation cost, for a system with a battery. A battery replacement does not repeat it; "
            "see `battery_replacement_cost_fixed`"
        ),
        "battery_replacement_cost_fixed": (
            "The part of the price of a battery replacement that does not depend on its size, such as labour, at t = 0 "
            "prices; added to the pack, and not lowered by `replacement_cost_learning`. Not read with "
            "`battery_replacement_cost`, which is the whole price"
        ),
        "other_cost_per_module": "Other cost per PV module, such as cabling",
        "other_costs": "Fixed other initial cost",
        "land_cost": "Land cost, part of the initial investment",
        "maintenance_cost_per_panel": "O&M cost per PV module per year, at year-1 prices",
        "maintenance_cost": "Fixed O&M cost per year, at year-1 prices",
        "operation_cost": "Further operation cost per year, at year-1 prices",
    },
)


def _check_indoor_temperature_band(model: dict[str, Any], where: str) -> None:
    # A bound left out takes its default, which the other must respect too.
    floor, ceiling = model.get("floor_c"), model.get("ceiling_c")
    floor_text = (
        f"'{where}.floor_c' ({floor:g})" if floor is not None else f"the default floor_c ({DEFAULT_INDOOR_FLOOR_C:g})"
    )
    ceiling_text = (
        f"'{where}.ceiling_c' ({ceiling:g})"
        if ceiling is not None
        else f"the default ceiling_c ({DEFAULT_INDOOR_CEILING_C:g})"
    )
    floor = DEFAULT_INDOOR_FLOOR_C if floor is None else floor
    ceiling = DEFAULT_INDOOR_CEILING_C if ceiling is None else ceiling
    if floor > ceiling:
        raise ValueError(f"{floor_text} must not exceed {ceiling_text}")


INDOOR_MODEL_TABLE = TableSpec(
    "battery_indoor_model",
    keys={
        "enabled": boolean,
        "setpoint_c": number(),
        "coupling_alpha": number(minimum=0, maximum=1),
        "floor_c": number(),
        "ceiling_c": number(),
    },
    check=_check_indoor_temperature_band,
    kind=(
        "table with the optional keys enabled, setpoint_c, coupling_alpha, floor_c and ceiling_c, such as "
        "battery_indoor_model = { enabled = false }"
    ),
    docs={
        "enabled": (
            "Remap the resolved `battery_temperature` (weather, fixed or CSV) to an indoor battery temperature "
            f"(default `{str(DEFAULT_INDOOR_MODEL_ENABLED).lower()}`). `false` uses `battery_temperature` as given"
        ),
        "setpoint_c": f"Indoor comfort midpoint in °C (default {DEFAULT_INDOOR_SETPOINT_C:g})",
        "coupling_alpha": (
            "Share of the input temperature in the indoor one, from 0 (fully insulated) to 1 (no buffering): "
            f"`alpha × input + (1 − alpha) × setpoint_c` (default {DEFAULT_INDOOR_COUPLING_ALPHA:g})"
        ),
        "floor_c": f"Lowest indoor temperature in °C (default {DEFAULT_INDOOR_FLOOR_C:g})",
        "ceiling_c": f"Highest indoor temperature in °C (default {DEFAULT_INDOOR_CEILING_C:g}); not below `floor_c`",
    },
)


def _check_history_soc(table: dict[str, Any], where: str) -> None:
    history = BatteryHistory(**table)
    if history.cycles_per_day > 0 and history.min_soc >= history.max_soc:
        raise ValueError(
            f"'{where}.min_soc' ({history.min_soc:g}) must be below '{where}.max_soc' ({history.max_soc:g}); "
            "a battery that was only stored has cycles_per_day = 0 and rests at max_soc"
        )


BATTERY_HISTORY_TABLE = TableSpec(
    "battery_history",
    keys={
        "temperature": number(),
        "min_soc": number(minimum=0, maximum=1),
        "max_soc": number(minimum=0, maximum=1),
        "cycles_per_day": number(minimum=0, maximum=MAX_CYCLES_PER_DAY),
    },
    check=_check_history_soc,
    docs={
        "temperature": f"Battery temperature in °C (default {BatteryHistory.temperature:g})",
        "min_soc": f"State of charge at the bottom of each cycle (default {BatteryHistory.min_soc:g})",
        "max_soc": (
            f"State of charge at the top of each cycle, and between cycles (default {BatteryHistory.max_soc:g})"
        ),
        "cycles_per_day": (
            f"Cycles between `max_soc` and `min_soc` per day, from 0 to {MAX_CYCLES_PER_DAY} "
            f"(default {BatteryHistory.cycles_per_day:g}). 0.5 is one cycle every second day; 0 is a battery that "
            "was only stored, at `max_soc`"
        ),
    },
)


def _period_date(value: Any, where: str) -> date:
    # TOML and Python give dates; JSON and the CLI give ISO strings. A window
    # starts and ends at local midnight, so a time of day is refused.
    if isinstance(value, datetime):
        raise TypeError(f"'{where}' must be a date such as 2025-06-01, not a date and time")
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value)
        except ValueError as exc:
            raise ValueError(f"'{where}' must be an ISO date such as 2025-06-01, got {value!r}") from exc
    raise TypeError(f"'{where}' must be a date such as 2025-06-01")


def _check_period_order(table: dict[str, Any], where: str) -> None:
    if not table["start"] < table["end"]:
        raise ValueError(
            f"'{where}.start' ({table['start'].isoformat()}) must be before '{where}.end' "
            f"({table['end'].isoformat()}); the end date is exclusive, so a one-day window ends the next day"
        )


PERIOD_TABLE = TableSpec(
    "period",
    keys={"start": _period_date, "end": _period_date},
    required=frozenset({"start", "end"}),
    check=_check_period_order,
    docs={
        "start": "First simulated day, a date in the year of `start_date`. The window starts at its local midnight",
        "end": (
            "Day after the last simulated day: the window ends at its local midnight, so `end` is exclusive. At "
            "most 1 January of the next year"
        ),
    },
)


@dataclass(frozen=True)
class SimulationPeriod:
    """The window a ``period`` config simulates, from ``start`` to ``end`` exclusive.

    Both are civil dates in ``timezone``, the location's IANA zone (the #180
    calendar contract): the window starts at local midnight of ``start`` and
    ends at local midnight of ``end``, whatever clock the weather is on.
    """

    start: date
    end: date
    timezone: str

    @property
    def start_time(self) -> pd.Timestamp:
        """The instant the window starts, local midnight of ``start``."""
        return _local_midnight(self.start, self.timezone)

    @property
    def end_time(self) -> pd.Timestamp:
        """The instant the window ends, local midnight of ``end``; not simulated."""
        return _local_midnight(self.end, self.timezone)

    @property
    def days(self) -> int:
        """Civil days in the window, which the fixed charge is billed on."""
        return (self.end - self.start).days

    def record(self) -> dict[str, Any]:
        """A JSON-safe description of the window, for results and provenance."""
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "end_exclusive": True,
            "timezone": self.timezone,
            "days": self.days,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat(),
            # The window runs once, whatever projection_years says.
            "projection_years_used": 1,
        }


def _local_midnight(day: date, timezone: str) -> pd.Timestamp:
    # A zone that springs forward at midnight has no 00:00 that day, and one
    # that falls back at midnight has two; the day starts at the earliest
    # instant that exists.
    return pd.Timestamp(day).tz_localize(timezone, nonexistent="shift_forward", ambiguous=True)


def _validate_period(cfg: dict[str, Any]) -> None:
    """Check a [period] against the year of ``start_date``, and store its dates as ISO strings."""
    if cfg.get("period") is None:
        return
    table = PERIOD_TABLE.validate(cfg["period"])
    start, end = table["start"], table["end"]
    year = date.fromisoformat(cfg["start_date"]).year
    if start.year != year or end > date(year + 1, 1, 1):
        raise ValueError(
            f"'period' ({start.isoformat()} to {end.isoformat()}) must lie in {year}, the year of start_date: "
            f"'period.start' on or after {year}-01-01 and 'period.end' on or before {year + 1}-01-01. "
            f"Set start_date = '{start.year}-01-01' to simulate a window in {start.year}."
        )
    if (start, end) == (date(year, 1, 1), date(year + 1, 1, 1)):
        raise ValueError(
            f"'period' covers the whole of {year}; remove it. Without 'period' the App simulates the whole "
            "calendar year of start_date and its lifetime economics."
        )
    cfg["period"] = {"start": start.isoformat(), "end": end.isoformat()}


def _path(value: Any, where: str) -> str:
    """A file path, as a string or a path object; returned as a string."""
    return os.fspath(value) if isinstance(value, os.PathLike) else text(value, where)


def _price_paths(value: Any, where: str) -> tuple[Any, ...]:
    """The [[montecarlo.price_path]] tables as PricePath objects."""
    from breos.montecarlo import PricePath

    if isinstance(value, Mapping):
        raise TypeError(f"'{where}' must be a list of tables: write [[montecarlo.price_path]]")
    return tuple(PricePath(**table) for table in list_of(PRICE_PATH_TABLE.validate)(value, where))


PRICE_PATH_TABLE = TableSpec(
    "price_path",
    keys={
        "price": choice(("import", "export")),
        "years": list_of(integer(minimum=2), min_length=1),
        "central": list_of(number(minimum=0), min_length=1),
        "low": list_of(number(minimum=0), min_length=1),
        "high": list_of(number(minimum=0), min_length=1),
        "source": text,
    },
    required=frozenset({"price", "years", "central"}),
)


# The [montecarlo] table: the MonteCarloSettings fields, checked for type
# and range before the settings are made. MonteCarloSettings makes the
# range checks again for Python callers, with those that span settings
# (max_load_scale >= min_load_scale, the weather years); run_montecarlo
# checks what needs the App config.
MONTECARLO_TABLE = TableSpec(
    "montecarlo",
    keys={
        "weather_file": _path,
        "n_runs": integer(minimum=1),
        "years_per_run": optional(integer(minimum=1)),
        "load_uncertainty": number(minimum=0),
        "load_distribution": choice(("normal", "uniform")),
        "target_year": integer(),
        "weather_start_year": optional(integer()),
        "weather_end_year": optional(integer()),
        "seed": optional(integer(minimum=0)),
        "min_load_scale": number(minimum=0),
        "max_load_scale": number(allow_none=True),
        "collect_yearly": boolean,
        "n_procs": integer(minimum=1),
        "execution_backend": optional(choice(EXECUTION_BACKENDS)),
        "model_uncertainty_pct": number(minimum=0, allow_none=True),
        "import_price_uncertainty": number(minimum=0, allow_none=True),
        "export_price_uncertainty": number(minimum=0, allow_none=True),
        "price_correlation": number(minimum=-1, maximum=1, allow_none=True),
        "load_level_uncertainty": number(minimum=0, allow_none=True),
        "import_price_growth_uncertainty": number(minimum=0, allow_none=True),
        "investment_uncertainty": number(minimum=0, maximum=1, allow_none=True),
        "om_uncertainty": number(minimum=0, maximum=1, allow_none=True),
        "price_path": _price_paths,
    },
)


def validate_montecarlo_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """The checked ``[montecarlo]`` table, empty when the config has none.

    Run before runner setup or weather access, so a typo is reported first.
    """
    if "montecarlo" not in cfg:
        return {}
    return MONTECARLO_TABLE.validate(cfg["montecarlo"])


@dataclass(frozen=True)
class TariffChange:
    """The system's tariff and battery control from a project year on (ADR 0002 A21)."""

    from_year: int
    tariff: TariffSpec
    # None for greedy self-consumption.
    smart_charging: SmartChargingSpec | None


@dataclass(frozen=True)
class TariffOption:
    """A tariff on offer from one project year to another, both included (ADR 0002 A24)."""

    name: str
    tariff: TariffSpec
    from_year: int
    until_year: int


@dataclass(frozen=True)
class ResolvedAppConfig:
    """Config values resolved to runtime objects used by the App pipeline."""

    cfg: dict[str, Any]
    lat: float
    lon: float
    timezone: str
    loc_key: str | None
    pv_arrays: list[dict[str, Any]]
    pv_array_modules: tuple[PVModuleParams, ...]
    pv_params: PVModuleParams
    # Catalogue key of ``pv_params`` (the first array's module with pv_arrays),
    # which App accepts back as ``pv_module``; ``pv_params.Name`` is a display
    # name and is not.
    pv_module_key: str
    avg_module_power_w: float
    system_kwp: float
    tilt: float
    azimuth: float
    tracking: str
    axis_azimuth: float
    # AC nameplate that clips dispatch, sized like the inverter CAPEX: the DC
    # peak over inverter_loading_ratio, or inverter_ac_rating_kw. Every
    # consumer reads this one value: the dispatch, CAPEX and the reports.
    inverter_ac_capacity_w: float | None
    # The configured [tariff], or None for flat prices.
    tariff: TariffSpec | None
    # The configured [smart_charging], or None for greedy self-consumption.
    smart_charging: SmartChargingSpec | None
    cost_params: CostParams
    emissions_params: EmissionsParams | None
    # The currency of every money input and output (run_currency).
    currency: str
    # The execution_backend the config asked for, "auto" by default. cfg holds
    # the backend that runs, "python" or "numba"; provenance records both.
    requested_execution_backend: str
    # The configured [period], or None for the whole calendar year of start_date.
    period: SimulationPeriod | None = None
    # The configured [reference_tariff], or None: the no-system baseline is
    # then priced at the system's own prices.
    reference_tariff: ReferenceTariffSpec | None = None
    # The specified inverters, strings and site with their check, or None
    # without a string topology.
    electrical: ElectricalSetup | None = None
    ac_cable: AcCable | None = None
    # The inverter's efficiency curve and AC cable as the dispatch runs them,
    # or None for the PVWatts curve and no cable.
    inverter_conversion: InverterConversion | None = None
    # The module catalogue when the configuration was resolved
    # (:func:`breos.pv_modules.catalogue_snapshot`): every field above that
    # names or describes a module was taken from it.
    module_catalogue: str = ""
    # An AC-coupled battery's own inverter rating (W), resolved against the
    # nominal capacity, or None for a DC-coupled or PV-only system.
    battery_inverter_ac_capacity_w: float | None = None
    vehicle: VehicleConfig | None = None
    # The configured [export]: the prices of export from storage, or None.
    export: ExportSpec | None = None
    # The configured [[tariff_change]] tables, by rising year.
    tariff_changes: tuple[TariffChange, ...] = ()
    # The configured [[tariff_option]] tables, in their order.
    tariff_options: tuple[TariffOption, ...] = ()
    # The prices per unit read from [costs] price lists, by key; cost_params holds them as numbers.
    size_prices: Mapping[str, Mapping[str, Any]] | None = None


#: What a configuration holds beside tables and lists.
_PLAIN_TYPES = frozenset({float, int, str, bool, type(None)})


def is_plain_list(value: Any) -> bool:
    """Whether ``value`` is a list or tuple of plain numbers and texts only: a shading table has thousands of them."""
    return type(value) in (list, tuple) and _PLAIN_TYPES.issuperset(map(type, value))


def copy_config(value: Any) -> Any:
    """A deep copy of a configuration, much faster than :func:`copy.deepcopy` where it holds long lists of numbers."""
    if is_plain_list(value):
        return type(value)(value)
    if type(value) is dict:
        return {key: copy_config(child) for key, child in value.items()}
    if type(value) is list:
        return [copy_config(child) for child in value]
    return deepcopy(value)


def normalize_config_keys(config: dict[str, Any]) -> dict[str, Any]:
    """Return a copy with hyphens changed to underscores in every table key.

    TOML and JSON input, Python mappings, and CLI overrides all pass through
    this normalization before schema validation. Reject collisions rather
    than silently picking whichever spelling happened to be visited last.
    """
    if not isinstance(config, dict):
        raise TypeError("'config' must be a dict")

    def normalize_value(value: Any, path: str) -> Any:
        if isinstance(value, dict):
            normalized: dict[str, Any] = {}
            for key, child in value.items():
                if not isinstance(key, str):
                    raise TypeError(f"Configuration table '{path}' must use string keys")
                normalized_key = key.replace("-", "_")
                if normalized_key in normalized:
                    raise ValueError(
                        f"Duplicate config key '{normalized_key}' in '{path}' after replacing hyphens with underscores"
                    )
                child_path = f"{path}.{normalized_key}" if path else normalized_key
                normalized[normalized_key] = normalize_value(child, child_path)
            return normalized
        if is_plain_list(value):
            return type(value)(value)
        if isinstance(value, list):
            return [normalize_value(child, f"{path}[{index}]") for index, child in enumerate(value)]
        if isinstance(value, tuple):
            return tuple(normalize_value(child, f"{path}[{index}]") for index, child in enumerate(value))
        return value

    return normalize_value(config, "")


def merge_defaults(config: dict[str, Any]) -> dict[str, Any]:
    """Apply user values over the global defaults."""
    return {**DEFAULTS, **config}


def default_module_key() -> str:
    """Return the catalog key used when a config names no PV module."""
    return DEFAULT_MODULE


# Tracker geometry, inherited by every tracking array that does not set it.
_TRACKER_GEOMETRY_KEYS = (
    "axis_tilt",
    "axis_azimuth",
    "max_angle",
    "backtrack",
    "cross_axis_tilt",
    "dual_axis_max_tilt",
    "dual_axis_layout",
)


def _check_dual_axis_layout(table: dict[str, Any], where: str) -> None:
    try:
        DualAxisLayout(**table)
    except ValueError as error:
        raise ValueError(f"'{where}': {error}") from None


_TRACKERS_IN_LINE = integer(minimum=1)
_POSITIVE_LENGTH = number(minimum=0, min_exclusive=True)
DUAL_AXIS_LAYOUT_TABLE = TableSpec(
    "dual_axis_layout",
    keys={
        "width_m": _POSITIVE_LENGTH,
        "height_m": _POSITIVE_LENGTH,
        "trackers_east_west": _TRACKERS_IN_LINE,
        "trackers_north_south": _TRACKERS_IN_LINE,
        "spacing_east_west_m": _POSITIVE_LENGTH,
        "spacing_north_south_m": _POSITIVE_LENGTH,
    },
    required=frozenset({"width_m", "height_m"}),
    check=_check_dual_axis_layout,
    docs={
        "width_m": "Horizontal edge of one tracker's panel area (m). Required",
        "height_m": "Edge of the panel area that rises when the tracker tilts (m). Required",
        "trackers_east_west": f"Trackers in an east-west line, 1 to {MAX_TRACKERS_PER_DIRECTION} (default 1)",
        "trackers_north_south": f"Trackers in a north-south line, 1 to {MAX_TRACKERS_PER_DIRECTION} (default 1)",
        "spacing_east_west_m": (
            "Distance between tracker centres, east to west (m), at least the longer edge of a tracker. "
            "Required with more than one tracker in that direction"
        ),
        "spacing_north_south_m": (
            "Distance between tracker centres, north to south (m), at least the longer edge of a tracker. "
            "Required with more than one tracker in that direction"
        ),
    },
)
# Per-array overrides of electrical_environment for the string check.
_PV_ARRAY_MOUNTING_KEYS = tuple(f.name for f in fields(ArrayMounting))
_PV_ARRAY_KEYS = frozenset(
    (
        "modules",
        "module",
        "tilt",
        "azimuth",
        "tracking",
        *_TRACKER_GEOMETRY_KEYS,
        *PER_ARRAY_MODEL_OPTION_KEYS,
        *_PV_ARRAY_MOUNTING_KEYS,
        "shading",
        "age_years",
    )
)


def _check_albedo_or_surface(settings: Mapping[str, Any], where: str) -> None:
    prefix = f"{where}." if where else ""
    if settings.get("albedo") is not None and settings.get("surface_type") is not None:
        raise ValueError(f"Set either '{prefix}albedo' or '{prefix}surface_type', not both.")


def _shading_table(value: Any, where: str) -> Any:
    """``value``, if it is a valid near-shading table; an error names ``where``."""
    if not isinstance(value, Mapping):
        raise ValueError(f"'{where}' must be a table of azimuth_deg, elevation_deg and beam_shaded_fraction")
    try:
        ShadingTable.from_mapping(value)
    except ValueError as error:
        raise ValueError(f"'{where}': {error}") from None
    return value


PV_ARRAY_TABLE = TableSpec(
    "pv_arrays[i]",
    keys={
        **dict.fromkeys(_PV_ARRAY_KEYS, anything),
        **{key: optional(check) for key, check in _PV_CHECKS.items()},
        # An array that sets these must give a value.
        "temperature_model": _PV_CHECKS["temperature_model"],
        "gcr": _PV_CHECKS["gcr"],
        "modules": _count,
        "module": optional(_module_key),
        "shading": _shading_table,
        "age_years": number(minimum=0),
    },
    check=_check_albedo_or_surface,
    docs={
        "modules": "Number of PV modules in this array, at least 1",
        "module": "Module catalogue key for this array; inherits `pv_module`",
        "age_years": (
            "Age of this array's modules at the start of the simulation, in years; it starts degraded by "
            "`pv_degradation_rate` compounded over this age. Default 0"
        ),
        # Every other key is its top-level namesake, for this array only.
        **{
            key: f"`{key}` for this array; inherits the top-level value"
            for key in ("tilt", "azimuth", "tracking", *_TRACKER_GEOMETRY_KEYS, *PER_ARRAY_MODEL_OPTION_KEYS)
        },
        "mounting": "String-check mounting for this array; inherits `electrical_environment.mounting`",
        "hot_cell_temp_c": "Hottest cell temperature (°C) for this array's strings, instead of any mounting rise",
        "cold_operating_cell_temp_c": (
            "Coldest cell temperature while producing (°C) for this array's strings, instead of any mounting rise"
        ),
        "shading": (
            "Near-shading table: `azimuth_deg`, `elevation_deg`, `beam_shaded_fraction` (one row per elevation) "
            "and optional `sky_view_factor`; every array or none"
        ),
    },
)


INVERTER_TABLE = TableSpec(
    "inverters[i]",
    keys={
        **dict.fromkeys((f.name for f in fields(InverterSpec)), anything),
        "lifetime_years": optional(_inverter_lifetime),
    },
    required=frozenset({"nominal_power_w"}),
    docs={
        "nominal_power_w": "AC nameplate (W)",
        "inverter_efficiency": (
            "Efficiency fraction. When every inverter sets it, their nameplate-weighted mean replaces "
            "`inverter_efficiency`"
        ),
        "is_hybrid": "Whether the inverter also connects a battery; metadata",
        "charges_battery": (
            "Whether this inverter's PV may charge an AC-coupled battery; `false` for an older inverter beside a "
            "hybrid one. Default `true`. See [An inverter that does not charge the battery]"
            "(configuration.md#an-inverter-that-does-not-charge-the-battery)"
        ),
        "max_dc_voltage_v": "Maximum DC input voltage (V), or `inf` for none",
        "max_dc_power_w": "Maximum PV generator power the manufacturer permits (W), or `inf` for none",
        "recommended_dc_power_w": "Recommended PV generator power (W), or `inf` for none",
        "min_mppt_voltage_v": "Lower end of the MPPT voltage range (V), or 0 for none",
        "max_mppt_voltage_v": "Upper end of the MPPT voltage range (V), or `inf` for none",
        "startup_voltage_v": "Start-up voltage (V), or 0 for none",
        "mppts": "One table per MPPT input, in datasheet order; see [`mppts`](#mppts)",
        "isc_comparison_factor": (
            "Multiplier the manufacturer applies to the array's STC Isc before comparing it with an input's "
            "short-circuit rating, at least 1; 1 where Isc is compared as it is. Unset is reported as missing"
        ),
        "max_short_circuit_current_a": (
            "Maximum array short-circuit current over all inputs (A), or `inf` for none; checked when set"
        ),
        "max_usable_dc_power_w": (
            "DC power the inverter converts over all inputs (W), or `inf` for none; string-level energy applies it"
        ),
        "efficiency_curve": (
            "Measured efficiency against AC output, replacing the single efficiency: `output_fraction` (AC "
            "output over the nameplate, increasing), `efficiency` (one row per DC voltage) and `voltages_v` "
            "(one per row, increasing; optional with one row). See "
            "[Inverter efficiency curve](configuration.md#inverter-efficiency-curve)"
        ),
        "temperature_derating": (
            "Allowed AC output against ambient: `ambient_temp_c` (°C, increasing) and `max_output_fraction` "
            "(of the nameplate). See [Inverter efficiency curve](configuration.md#inverter-efficiency-curve)"
        ),
        "night_consumption_w": (
            "What the inverter draws from the AC bus while it converts nothing (W), as its datasheet states; "
            "PV surplus after the house load serves it before charging or export, and only the remainder is imported. "
            "Unset, it is not modelled. See [Inverter efficiency curve](configuration.md#inverter-efficiency-curve)"
        ),
        "ac_cable": (
            "The inverter's own AC cable, with the keys of [`[ac_cable]`](#ac_cable); with several inverters it "
            "needs string-level energy, and `[ac_cable]` is then the run they share. See "
            "[Several inverters](configuration.md#several-inverters)"
        ),
        "lifetime_years": (
            'Whole years after which this inverter is replaced, or `"never"`, instead of '
            "`inverter_lifetime_years`. It pays its share of the price per kW by AC nameplate, and its own fixed price"
        ),
    },
)

MPPT_TABLE = TableSpec(
    "inverters[i].mppts[j]",
    keys=dict.fromkeys((f.name for f in fields(MpptSpec)), anything),
    docs={
        "max_input_current_a": "Maximum operating input current (A), or `inf` for none",
        "max_short_circuit_current_a": "Maximum array short-circuit current (A), or `inf` for none",
        "max_strings": "Strings the input takes in parallel",
        "max_string_input_current_a": (
            "Maximum operating current of each string connection (A), or `inf` for none; checked when set"
        ),
        "max_string_short_circuit_current_a": (
            "Maximum short-circuit current of each string connection (A), or `inf` for none; checked when set"
        ),
        "max_dc_power_w": "Maximum PV generator power on the input (W), or `inf` for none; checked when set",
        "max_usable_dc_power_w": ("DC power the input converts (W), or `inf` for none; string-level energy applies it"),
    },
)

PV_STRING_TABLE = TableSpec(
    "pv_strings[i]",
    keys=dict.fromkeys((f.name for f in fields(PVString)), anything),
    required=frozenset({"inverter", "mppt", "array", "modules"}),
    docs={
        "inverter": "0-based position of the inverter in `inverters`",
        "mppt": "0-based position of the input in that inverter's `mppts`",
        "array": "0-based position of the array in `pv_arrays`; 0 without `pv_arrays`",
        "modules": "Modules in series in each string",
        "parallel": "Identical strings in parallel on the input; 1 by default",
        "cable_length_m": (
            "One-way length (m) of each string's cable to the inverter input; with `cable_cross_section_mm2`, "
            "the cable's resistance replaces the flat `wiring` loss. Give it on every string or none"
        ),
        "cable_cross_section_mm2": "Conductor cross-section (mm²) of each string's cable",
        "conductor": 'Cable conductor, `"copper"` or `"aluminium"`; `"copper"` by default',
        "module_shading": (
            "Each module's own shading, for string-level energy: `azimuth_deg`, `elevation_deg` and `modules`, "
            "one entry per module in series order with a whole-module `beam_shaded_fraction` or one `substrings` "
            "table per bypass diode of the module (its `bypass_diodes`, 3 by default); every string of an array "
            "or none"
        ),
    },
)

ELECTRICAL_ENVIRONMENT_TABLE = TableSpec(
    "electrical_environment",
    keys=dict.fromkeys((f.name for f in fields(ElectricalEnvironment)), anything),
    required=frozenset({"min_design_temp_c", "max_ambient_temp_c"}),
    docs={
        "min_design_temp_c": (
            "Extreme annual minimum ambient (°C) on the basis the jurisdiction or manufacturer requires; cold Voc "
            "is taken at it"
        ),
        "max_ambient_temp_c": "Hottest design ambient (°C)",
        "hot_cell_temp_c": "Hottest cell temperature (°C), instead of `max_ambient_temp_c` plus the mounting rise",
        "cold_operating_cell_temp_c": (
            "Coldest cell temperature while producing (°C), instead of `min_design_temp_c` plus the mounting rise"
        ),
        "bifacial_rear_irradiance_w_m2": "Rear irradiance behind 1000 W/m² front for a bifacial design Isc; 135",
        "inverter_ambient_temp_c": (
            "The inverter's ambient (°C) for its `temperature_derating`, for an inverter indoors; unstated, the "
            "weather's air temperature applies"
        ),
        "bypass_diode_voltage_v": (
            "Forward voltage (V) of the modules' bypass diodes, for `module_shading`; "
            f"{DEFAULT_BYPASS_DIODE_VOLTAGE_V:g} V is assumed, and reported as assumed, when unstated"
        ),
        "conductor_temp_c": (
            "Operating temperature (°C) of the string cables' conductors; "
            f"{DEFAULT_CONDUCTOR_TEMP_C:g} °C is assumed, and reported as assumed, when unstated"
        ),
        "mounting": (
            "Module mounting, which sets the screening cell temperature rise: "
            + ", ".join(f'`"{key}"` ({rise:g} °C)' for key, rise in MOUNTING_TEMPERATURE_RISE_C.items())
            + '; `"tilted_rack"` by default'
        ),
    },
)

AC_CABLE_TABLE = TableSpec(
    "ac_cable",
    keys=dict.fromkeys((f.name for f in fields(AcCable)), anything),
    required=frozenset({"length_m", "cross_section_mm2", "phases", "voltage_v"}),
    docs={
        "length_m": "One-way length (m) from the inverter to the meter",
        "cross_section_mm2": "Cross-section (mm²) of each conductor",
        "phases": "1 or 3",
        "voltage_v": "Grid voltage (V): line to neutral for 1 phase, line to line for 3",
        "conductor": '`"copper"` or `"aluminium"`; `"copper"` by default',
        "power_factor": "The inverter's power factor; 1 by default",
        "conductor_temp_c": (
            "Operating temperature (°C) of the conductors; "
            f"{DEFAULT_CONDUCTOR_TEMP_C:g} °C is assumed, and reported as assumed, when unstated"
        ),
    },
)

_ELECTRICAL_KEYS = ("inverters", "pv_strings", "electrical_environment")


# Upper limits that may be unbounded. JSON has no infinity, so "inf" states it.
_UNBOUNDED_FIELDS = frozenset(
    {
        "max_dc_voltage_v",
        "max_dc_power_w",
        "max_mppt_voltage_v",
        "recommended_dc_power_w",
        "max_input_current_a",
        "max_short_circuit_current_a",
        "max_string_input_current_a",
        "max_string_short_circuit_current_a",
        "max_usable_dc_power_w",
    }
)


def _built(cls: Callable[..., Any], table: dict[str, Any], where: str) -> Any:
    """Construct a dataclass from a checked table, naming the table in a refusal."""
    table = {
        key: math.inf if key in _UNBOUNDED_FIELDS and isinstance(value, str) and value.lower() == "inf" else value
        for key, value in table.items()
    }
    try:
        return cls(**table)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'{where}': {exc}") from exc


def _electrical_inputs(
    cfg: Mapping[str, Any],
) -> tuple[tuple[InverterSpec, ...], tuple[PVString, ...], ElectricalEnvironment] | None:
    """Validate the three string-topology keys and build their objects, or None when unset."""
    present = [key for key in _ELECTRICAL_KEYS if cfg.get(key) is not None]
    if not present:
        return None
    if len(present) < len(_ELECTRICAL_KEYS):
        missing = ", ".join(f"'{key}'" for key in _ELECTRICAL_KEYS if key not in present)
        raise ValueError(f"'inverters', 'pv_strings' and 'electrical_environment' go together; set {missing}")
    for key in ("inverters", "pv_strings"):
        if not isinstance(cfg[key], (list, tuple)):
            raise TypeError(f"'{key}' must be a list of tables")
    if not cfg["inverters"]:
        raise ValueError("'inverters' needs at least one inverter")
    inverters = []
    for i, entry in enumerate(cfg["inverters"]):
        table = INVERTER_TABLE.validate(entry, f"inverters[{i}]")
        if table.get("mppts") is not None:
            if not isinstance(table["mppts"], (list, tuple)):
                raise TypeError(f"'inverters[{i}].mppts' must be a list of tables")
            table["mppts"] = tuple(
                _built(MpptSpec, MPPT_TABLE.validate(mppt, f"inverters[{i}].mppts[{j}]"), f"inverters[{i}].mppts[{j}]")
                for j, mppt in enumerate(table["mppts"])
            )
        if table.get("ac_cable") is not None:
            cable = AC_CABLE_TABLE.validate(table["ac_cable"], f"inverters[{i}].ac_cable")
            _built(AcCable, cable, f"inverters[{i}].ac_cable")
            table["ac_cable"] = cable
        inverters.append(_built(InverterSpec, table, f"inverters[{i}]"))
    strings = tuple(
        _built(PVString, PV_STRING_TABLE.validate(entry, f"pv_strings[{i}]"), f"pv_strings[{i}]")
        for i, entry in enumerate(cfg["pv_strings"])
    )
    environment = _built(
        ElectricalEnvironment,
        ELECTRICAL_ENVIRONMENT_TABLE.validate(cfg["electrical_environment"]),
        "electrical_environment",
    )
    return tuple(inverters), strings, environment


def _nameplate_efficiency(inverters: Sequence[InverterSpec]) -> float | None:
    """The nameplate-weighted mean efficiency, as the aggregate model has one inverter; None when none states one."""
    known = [(i.nominal_power_w, i.inverter_efficiency) for i in inverters if i.inverter_efficiency is not None]
    if not known:
        return None
    if len(known) < len(inverters):
        raise ValueError("Give every entry of 'inverters' an inverter_efficiency, or none")
    return sum(p * e for p, e in known) / sum(p for p, _ in known)


def _check_electrical_sizing(config: Mapping[str, Any]) -> None:
    """Specified inverters size the AC side; refuse the keys that would size it differently.

    A result's ``resolved_config`` records the rating and efficiency that its inverters imply,
    and must replay, so the same values are accepted.
    """
    if config.get("inverters") is None:
        return
    if config.get("inverter_loading_ratio") is not None:
        raise ValueError("'inverters' sets the AC rating from their nameplates; remove 'inverter_loading_ratio'")
    rating, efficiency = config.get("inverter_ac_rating_kw"), config.get("inverter_efficiency")
    if rating is None and efficiency is None:
        return
    electrical = _electrical_inputs(config)
    assert electrical is not None
    if rating is not None and rating != sum(inverter.nominal_power_w for inverter in electrical[0]) / 1000:
        raise ValueError("'inverters' sets the AC rating from their nameplates; remove 'inverter_ac_rating_kw'")
    stated = _nameplate_efficiency(electrical[0])
    if efficiency is not None and stated is not None and efficiency != stated:
        raise ValueError("'inverters' set their own efficiency; remove 'inverter_efficiency'")


def _validate_bifacial_settings(
    model: Any,
    module: Any,
    pvrow_height: Any,
    pvrow_pitch: Any,
    where: str = "",
) -> None:
    """Validate opt-in bifacial module metadata and row geometry.

    Shares its predicates with :mod:`breos.pv.model_options` but reports them
    against config keys. ``pvrow_*`` geometry is required only for an active
    rear-side model. ``gcr`` is range-checked with the other PV settings,
    because tracking reads it without bifacial modeling.
    """
    prefix = f"{where}." if where else ""
    if normalise_model_name(model) == "none":
        return

    module_key = module or default_module_key()
    if module_key in MODULES and MODULES[module_key].bifaciality is None:
        raise ValueError(
            f"'{prefix}bifacial_model=infinite_sheds' requires bifaciality metadata for PV module {module_key!r}"
        )
    if pvrow_height is None:
        raise ValueError(f"'{prefix}pvrow_height' is required when bifacial_model='infinite_sheds'")
    if pvrow_pitch is None:
        raise ValueError(f"'{prefix}pvrow_pitch' is required when bifacial_model='infinite_sheds'")


def _check_fields(cfg: Mapping[str, Any]) -> None:
    """Check each top-level value its registry entry gives a ``check`` for; values are left as given."""
    for key, field in APP_CONFIG_FIELDS.items():
        if field.check is not None and key in cfg:
            field.check(cfg[key], key)


@dataclass(frozen=True)
class ValidatedSpecs:
    """What :func:`validate_config` builds while it checks, for the resolver to keep."""

    tariff: TariffSpec | None
    reference_tariff: ReferenceTariffSpec | None
    smart_charging: SmartChargingSpec | None
    currency: str
    vehicle: VehicleConfig | None = None
    export: ExportSpec | None = None
    tariff_options: tuple[TariffOption, ...] = ()


def check_location_keys(location: Mapping[str, Any], where: str) -> None:
    """Refuse a key that a coordinate table does not take."""
    # A result's resolved_config records the location with its preset key, or None, and must replay.
    extra = sorted(str(key) for key in location if key not in ("latitude", "longitude", "timezone", "preset"))
    if extra:
        names = ", ".join(f"'{where}.{key}'" for key in extra)
        raise ValueError(
            f"Unknown key{'s' if len(extra) > 1 else ''} {names}. A [{where}] table takes only latitude, longitude "
            "and timezone; BREOS looks up the altitude itself"
        )


def validate_config(cfg: dict[str, Any]) -> ValidatedSpecs:
    """Validate user-facing App config before resolving derived values."""
    has_arrays = _validate_structure_and_location(cfg)
    _refuse_dc_battery_inverter_keys(cfg)
    _check_fields(cfg)
    _validate_pv_and_inverter(cfg, has_arrays)
    _validate_time_and_weather(cfg)
    priced_by_time = any(cfg.get(key) is not None for key in ("tariff", "reference_tariff", "tariff_option"))
    timezone = resolve_location(cfg)[2] if priced_by_time else ""
    tariff_spec, reference_spec, currency, options = _validate_pricing(cfg, timezone)
    _validate_battery_and_degradation(cfg)
    _validate_battery_coupling(cfg)
    _validate_period(cfg)
    smart_charging, vehicle, export = resolve_tariff_controls(cfg, tariff_spec)
    _validate_replacement_decision(cfg)
    _electrical_inputs(cfg)
    if cfg["electrical_fidelity"] == "string" and cfg.get("inverters") is None:
        raise ValueError("electrical_fidelity = 'string' needs 'inverters', 'pv_strings' and 'electrical_environment'")
    return ValidatedSpecs(tariff_spec, reference_spec, smart_charging, currency, vehicle, export, options)


def check_replacement_delay(delay_to: float | None, *, economic: bool, eol_percentage: float, where: str) -> None:
    """A delay needs the economic decision, and a health below the threshold (ADR 0003 E18)."""
    if delay_to is None:
        return
    if not economic:
        raise ValueError(f"{where} needs the replacement decision 'economic', which decides whether a delay pays")
    if not delay_to < eol_percentage:
        raise ValueError(f"{where} must be below the end-of-life threshold, {eol_percentage:g}; got {delay_to:g}")


def _validate_replacement_decision(cfg: dict[str, Any]) -> None:
    """The economic replacement decision prices one building's whole lifetime (ADR 0003 E14)."""
    check_replacement_delay(
        cfg["battery_replacement_delay_to"],
        economic=cfg["battery_replacement_decision"] == "economic",
        eol_percentage=cfg["battery_eol_percentage"],
        where="'battery_replacement_delay_to'",
    )
    if cfg["battery_replacement_decision"] != "economic":
        return
    if cfg["battery_lifetime_years"] != NEVER_REPLACED:
        raise ValueError(
            "'battery_lifetime_years' cannot be combined with 'battery_replacement_decision' = 'economic': the ageing "
            "model covers capacity only, so keeping a battery past its age limit would look free"
        )
    if cfg.get("period") is not None:
        raise ValueError(
            "'battery_replacement_decision' = 'economic' needs the lifetime economics, which a [period] window "
            "does not price"
        )
    if "vehicle" in cfg:
        raise ValueError("'battery_replacement_decision' = 'economic' is not supported with [vehicle] yet")


def _validate_pricing(
    cfg: dict[str, Any], timezone: str, read: Mapping[str, PriceSeries] | None = None
) -> tuple[TariffSpec | None, ReferenceTariffSpec | None, str, tuple[TariffOption, ...]]:
    """Resolve prices and currency for both new Apps and revaluation."""
    _validate_economics(cfg)
    options = _resolve_tariff_options(cfg, timezone)
    tariff_spec = resolve_tariff_spec(cfg, timezone, read)
    pricing = options[0].tariff if options else tariff_spec
    currency = run_currency(cfg["currency"], pricing.prices.currency if pricing is not None else None)
    reference_spec = resolve_reference_tariff_spec(cfg, timezone, currency)
    check_cost_currency(
        currency,
        given=cfg.get("costs") or {},
        preset=cfg.get("cost_preset"),
        tariff=pricing is not None,
        # Not config_has_battery: the SOC limits it reads are checked only
        # below, and a bad one must fail there, by its key.
        battery=cfg["battery_kwh"] * 1000 > 1,
        coupling=cfg["battery_coupling"],
    )
    return tariff_spec, reference_spec, currency, options


def resolve_tariff_controls(
    cfg: dict[str, Any], tariff_spec: TariffSpec | None, battery_key: str = "battery_kwh"
) -> tuple[SmartChargingSpec | None, VehicleConfig | None, ExportSpec | None]:
    """Resolve dispatch controls and storage export for App or an adapted optimizer config."""
    vehicle = None
    if "vehicle" in cfg:
        periods = tuple(tariff_spec.definition.schedule.periods) if tariff_spec is not None else None
        vehicle = validate_vehicle(cfg["vehicle"], periods=periods, montecarlo="montecarlo" in cfg)
        smart = cfg.get("smart_charging")
        if isinstance(smart, Mapping) and str(smart.get("mode")).strip().lower() == "daily_persistence":
            raise ValueError("'smart_charging.mode' = 'daily_persistence' is not supported with [vehicle]")
    smart_charging = resolve_smart_charging_spec(cfg, tariff_spec, battery_key)
    export = _validate_export(cfg, tariff_spec, vehicle, smart_charging)
    if tariff_spec is not None and tariff_spec.price_series is not None and vehicle is not None:
        raise ValueError("'tariff.price_file' is not supported with [vehicle]")
    if smart_charging is not None and smart_charging.target_interval == "hour":
        if export is not None and export.site_import_limit_kva is not None:
            # The hourly plan knows no unserved load.
            raise ValueError("'smart_charging.target_interval' = 'hour' is not supported with a site import limit")
    if smart_charging is not None and smart_charging.charge_periods and smart_charging.export_periods:
        assert tariff_spec is not None and export is not None
        battery_rte = cfg["battery_rte"]
        if battery_rte is None:
            battery_rte = DEFAULT_CHARGE_EFFICIENCY * DEFAULT_DISCHARGE_EFFICIENCY
        if smart_charging.battery_coupling == "ac":
            efficiency = battery_rte * cfg["battery_inverter_efficiency"] ** 2
        else:
            assert smart_charging.grid_charge_efficiency is not None
            # [[inverters]] replace the top-level efficiency, but only later in the resolution.
            electrical = _electrical_inputs(cfg)
            stated = None if electrical is None else _nameplate_efficiency(electrical[0])
            inverter_efficiency = cfg["inverter_efficiency"] if stated is None else stated
            efficiency = battery_rte * smart_charging.grid_charge_efficiency * inverter_efficiency
        margins = storage_export_margins(
            tariff_spec, export, smart_charging.export_periods, smart_charging.charge_periods, efficiency
        )
        if margins and not any(row.margin > 0.0 for row in margins):
            warnings.warn(
                "No pair of smart_charging.export_periods and smart_charging.charge_periods has a positive margin. "
                f"The stationary battery's nominal round-trip efficiency is {efficiency:.6g}. "
                "See provenance.smart_charging.export_margin_table for the year-one prices and margins",
                UserWarning,
                stacklevel=5,
            )
        smart_charging = replace(smart_charging, export_margins=margins)
    return smart_charging, vehicle, export


def _validate_export(
    cfg: dict[str, Any],
    tariff_spec: TariffSpec | None,
    vehicle: VehicleConfig | None,
    smart_charging: SmartChargingSpec | None,
) -> ExportSpec | None:
    """Check ``[export]`` against the tariff and the stores that export in it (ADR 0010 G7), and warn."""
    vehicle_periods = vehicle.export_periods if vehicle is not None else ()
    battery_periods = smart_charging.export_periods if smart_charging is not None else ()
    exporting = tuple(
        (key, periods)
        for key, periods in (("vehicle", vehicle_periods), ("smart_charging", battery_periods))
        if periods
    )
    table = EXPORT_TABLE.validate(cfg["export"]) if cfg.get("export") is not None else {}
    if "prices" not in table and exporting:
        key = exporting[0][0]
        raise ValueError(
            f"'{key}.export_periods' needs '[export].prices', the price of energy exported from storage; it "
            "has no default. Repeat the tariff's export prices there to sell at them"
        )
    if cfg.get("export") is None:
        return None
    site_keys = {"site_import_limit_kva", "site_export_limit_kva"}
    if "site_power_factor" in table and not site_keys.intersection(table):
        raise ValueError("'export.site_power_factor' needs a site import or export limit")
    if "prices" not in table:
        if not site_keys.intersection(table):
            raise ValueError("'[export]' needs prices or a site connection limit")
        return ExportSpec({}, **table)
    if tariff_spec is None:
        raise ValueError(
            "'[export]' needs a [tariff]: its prices name tariff periods, and a run without one cannot export "
            "from storage"
        )
    definition = tariff_spec.definition
    _check_price_list(definition, table["prices"], "export.prices", complete=False)
    if not exporting:
        raise ValueError(
            "'[export]' prices export from storage, but no store names export_periods. Configure export periods "
            "for the vehicle or stationary battery, or remove [export]"
        )
    export = ExportSpec(**table)
    by_season = export.is_seasonal
    for key, periods in exporting:
        for period in periods:
            seasons = (
                [s for s in definition.season_names if period in definition.season_periods(s)] if by_season else [None]
            )
            unpriced = [season for season in seasons if export.price(period, season) is None]
            if unpriced:
                where = f" in season(s) {', '.join(str(season) for season in unpriced)}" if by_season else ""
                raise ValueError(
                    f"'{key}.export_periods' names {period}, which '[export].prices' does not price{where}. Price "
                    "every export period, or give 'all'"
                )
    charging = smart_charging.charge_periods if smart_charging is not None else ()
    both = sorted(set(vehicle_periods) & set(charging))
    if both:
        raise ValueError(
            f"A period cannot be in both vehicle.export_periods and smart_charging.charge_periods: {', '.join(both)}. "
            "At the meter the vehicle would in effect charge the home battery (ADR 0010 G2)"
        )
    if vehicle is not None:
        both = sorted(set(battery_periods) & set(vehicle.charge_periods))
        if both:
            raise ValueError(
                "A period cannot be in both smart_charging.export_periods and vehicle.charge_periods: "
                f"{', '.join(both)}. At the meter the home battery would in effect charge the vehicle (ADR 0010 G2)"
            )
        smart = cfg.get("smart_charging")
        limit = smart.get("grid_import_limit_w") if isinstance(smart, Mapping) else None
        for message in vehicle_export_warnings(vehicle, tariff_spec, export, grid_import_limit_w=limit):
            warnings.warn(message, UserWarning, stacklevel=5)
    return export


def _tariff_study_date(value: Any, where: str) -> date:
    # TOML and Python give dates; JSON and the CLI give ISO strings.
    return value.date() if isinstance(value, datetime) else _period_date(value, where)


def _month(value: Any, where: str) -> int:
    month = integer(minimum=1)(value, where)
    if month > 12:
        raise ValueError(f"'{where}' must be a month from 1 through 12")
    return month


def _holiday_dates(value: Any, where: str) -> Any:
    """Holiday dates by year; the parser checks the dates, this the four-digit year keys TOML gives."""
    if not isinstance(value, Mapping) or not value:
        raise TypeError(f"'{where}' must map years to lists of ISO dates")
    for year in value:
        if not (isinstance(year, str) and re.fullmatch(r"\d{4}", year)) or year == "0000":
            raise ValueError(f"'{where}' keys must be four-digit years from 0001 through 9999, not {year!r}")
    return value


# The keys a [tariff].custom_schedule allows. Their values are checked by
# breos.tariffs.parse_schedule_definition; these tables refuse unknown keys,
# which the parser ignores, and lowercase the selectors. A rule's season is
# checked against the schedule's own seasons in _custom_schedule.
_CUSTOM_RULE_TABLE = TableSpec(
    "custom_schedule.rules[i]",
    keys={"days": choice(("all", "saturday", "sunday", "weekday")), "season": anything, "intervals": anything},
    required=frozenset({"days", "season", "intervals"}),
)


def _custom_rules(value: Any, where: str) -> list[dict[str, Any]]:
    if not isinstance(value, (list, tuple)) or not value:
        raise TypeError(f"'{where}' must be a non-empty list")
    return [_CUSTOM_RULE_TABLE.validate(rule, f"{where}[{position}]") for position, rule in enumerate(value)]


_CUSTOM_HOLIDAYS_TABLE = TableSpec(
    "custom_schedule.holidays",
    keys={
        "day_type": choice(("saturday", "sunday", "weekday")),
        "dates": _holiday_dates,
        "calendar": choice(tuple(sorted(NAMED_HOLIDAY_CALENDARS))),
        "source": text,
    },
    required=frozenset({"day_type"}),
)
_CUSTOM_SCHEDULE_TABLE = TableSpec(
    "custom_schedule",
    keys={
        "identifier": text,
        "version": text,
        "timezone": text,
        "cycle": choice(tuple(sorted(SCHEDULE_CYCLES))),
        "periods": anything,
        "rules": _custom_rules,
        "source": text,
        "source_url": text,
        "note": text,
        "effective_from": anything,
        "effective_to": anything,
        "holidays": optional(table(_CUSTOM_HOLIDAYS_TABLE)),
        "seasons": optional(mapping_of(text, list_of(_month, min_length=1))),
    },
    required=frozenset({"identifier", "version", "timezone", "cycle", "periods", "rules"}),
)


def _custom_schedule(value: Any, where: str) -> ScheduleDefinition:
    """Check the App's strict nested shape, then build the schedule with the shared parser."""
    raw = _CUSTOM_SCHEDULE_TABLE.validate(value, where)
    seasons = raw.get("seasons")
    selectors = ("all", *sorted(seasons)) if seasons else ("all", "dst", "standard")
    for position, rule in enumerate(raw["rules"]):
        rule["season"] = choice(selectors)(rule["season"], f"{where}.rules[{position}].season")
    identifier = raw.pop("identifier")
    return parse_schedule_definition(identifier, raw, where=where)


def _selected_schedule(table: Mapping[str, Any]) -> ScheduleDefinition:
    if "custom_schedule" in table:
        return table["custom_schedule"]
    return get_schedule_definition(table["schedule"])


def _check_tariff_prices(table: dict[str, Any], where: str) -> None:
    if "price_file" in table:
        other = sorted(set(table) - {"price_file", "currency", "fixed_charge_per_day"})
        if other:
            raise ValueError(
                f"'{where}.price_file' gives the price of every step; remove {', '.join(f'{where}.{key}' for key in other)}"
            )
        return
    missing = [key for key in ("import_prices", "export_prices") if key not in table]
    if missing:
        raise ValueError(f"'{where}' needs {', '.join(f'{where}.{key}' for key in missing)}, or a price_file")
    if ("schedule" in table) == ("custom_schedule" in table):
        message = f"'{where}' must set exactly one of 'schedule' or 'custom_schedule'"
        if "schedule" not in table:
            message += (
                f". [{where}] is for time-of-use prices; for one flat price, remove it and set "
                "costs.electricity_cost, costs.electricity_sold_cost and costs.daily_power_cost"
            )
        raise ValueError(message)
    _check_period_prices(table, where, ("import_prices", "export_prices"))
    _check_network_credit_periods(table, where)


def _check_period_prices(table: dict[str, Any], where: str, names: tuple[str, ...]) -> None:
    definition = _selected_schedule(table)
    for name in names:
        _check_price_list(definition, table[name], f"{where}.{name}")


def _check_price_list(
    definition: ScheduleDefinition, prices: Mapping[str, Any], where: str, *, complete: bool = True
) -> None:
    """Check a price list against a schedule: by period, or by month season and period.

    ``complete=False`` lets a period or season go unpriced, for a list that
    prices only some periods, such as ``[export].prices``.
    """
    schedule = definition.schedule
    periods = set(schedule.periods)
    nested = [isinstance(value, Mapping) for value in prices.values()]
    if any(nested) and not all(nested):
        raise ValueError(
            f"'{where}' mixes prices and season tables. Give every entry as a period price, or every "
            "entry as a table of period prices for one month season."
        )
    if nested and all(nested):
        validate_season_prices(definition, prices, where, complete=complete)
        return
    given = set(prices)
    unknown = sorted(given - periods - {"all"})
    if unknown:
        raise ValueError(
            f"'{where}' has period(s) {', '.join(unknown)} that schedule {schedule.identifier!r} "
            f"does not have. Its periods: {', '.join(sorted(periods))}; 'all' prices every period."
        )
    missing = sorted(periods - given) if "all" not in given else []
    if missing and complete:
        raise ValueError(
            f"'{where}' has no price for {', '.join(missing)}. Price every period of "
            f"{schedule.identifier!r}, or give 'all'."
        )


_PERIOD_PRICES = mapping_of(text, number(minimum=0))


def _price_entry(value: Any, where: str) -> Any:
    """A period's price, or, for a schedule with month seasons, one season's period prices."""
    if isinstance(value, Mapping):
        return _PERIOD_PRICES(value, where)
    return number(minimum=0)(value, where)


# Prices by period, or by month season and then period; a sweep can address
# either level (tariff.import_prices.peak, tariff.import_prices.winter.peak).
_PRICE_LIST = mapping_of(text, _price_entry, depth=2)

ANNUAL_NETWORK_CREDIT_TABLE = TableSpec(
    "annual_network_credit",
    keys={
        "amount_per_year": number(minimum=0),
        "network_fixed_per_year": number(minimum=0),
        "network_import_prices": _PRICE_LIST,
    },
    required=frozenset({"amount_per_year", "network_fixed_per_year", "network_import_prices"}),
    docs={
        "amount_per_year": "Annual reduction of the household's network charges, at year-1 prices; an explicit 0 is valid",
        "network_fixed_per_year": (
            "Network part of the fixed charge per year, gross, at year-1 prices: at most 365 days of "
            "`fixed_charge_per_day`, and never added to it. An explicit 0 is valid"
        ),
        "network_import_prices": (
            "Network part of the import price per kWh, gross, by period name, in the shape of `import_prices`; "
            "`all` prices every period. At most the period's import price, and never added to it"
        ),
    },
)


def _network_credit(table: Mapping[str, Any]) -> AnnualNetworkCredit | None:
    """The annual network credit a validated [tariff] or [reference_tariff] table sets, or None."""
    credit = table.get("annual_network_credit")
    if credit is None:
        return None
    return AnnualNetworkCredit(**credit)


def _check_network_credit_periods(table: dict[str, Any], where: str) -> None:
    # The network prices name the schedule's periods, as the import prices do.
    if "annual_network_credit" in table:
        credit = {**table, **table["annual_network_credit"]}
        _check_period_prices(credit, f"{where}.annual_network_credit", ("network_import_prices",))


TARIFF_TABLE = TableSpec(
    "tariff",
    keys={
        "schedule": choice(available_tariff_schedules()),
        "custom_schedule": _custom_schedule,
        "currency": check_currency,
        "price_file": text,
        "import_prices": _PRICE_LIST,
        "export_prices": _PRICE_LIST,
        "fixed_charge_per_day": number(minimum=0),
        "boundary_policy": choice(tuple(sorted(BOUNDARY_POLICIES))),
        "study_date": _tariff_study_date,
        "annual_network_credit": table(ANNUAL_NETWORK_CREDIT_TABLE),
    },
    required=frozenset({"currency"}),
    check=_check_tariff_prices,
    docs={
        "schedule": (
            "Bundled schedule key, which fixes the periods in local civil time; see "
            "[Bundled schedules](../api/tariffs.md#bundled-schedules). Set one of this, `custom_schedule` and `price_file`"
        ),
        "custom_schedule": (
            "Inline schedule definition with `identifier`, `version`, `timezone`, `cycle`, `periods`, and `rules`, "
            "and optional calendar-month `seasons`; set one of this, `schedule` and `price_file`. See "
            "[Custom App schedules](../api/tariffs.md#custom-app-schedules)"
        ),
        "currency": (
            "ISO 4217 code of the prices, such as `EUR`. It is the run's currency unless the top-level `currency` "
            "is set, which it must then equal; BREOS does not convert"
        ),
        "price_file": (
            "CSV file with a price for each hour or quarter hour, in place of a schedule and period prices; see "
            "[Hourly prices from a file](configuration.md#hourly-prices-from-a-file). `breos.App` only"
        ),
        "import_prices": (
            "Import price per kWh by period name, at year-1 prices; `all` prices every period. With month seasons, "
            "a table of period prices for every season instead"
        ),
        "export_prices": (
            "Export price per kWh by period name, at year-1 prices; `all` prices every period. With month seasons, "
            "a table of period prices for every season instead"
        ),
        "fixed_charge_per_day": "Fixed charge per day, at year-1 prices (default 0)",
        "boundary_policy": (
            "How a period boundary inside a step is handled. `strict`, the default, refuses it. One of "
            + ", ".join(f"`{policy}`" for policy in sorted(BOUNDARY_POLICIES))
        ),
        "study_date": "A date in the schedule's effective window, needed when the simulated year is outside it",
        "annual_network_credit": (
            "Annual network credit of the system household, capped at its own network charges; see "
            "[`annual_network_credit`](#annual_network_credit)"
        ),
    },
)
EXPORT_TABLE = TableSpec(
    "export",
    keys={
        "prices": _PRICE_LIST,
        "site_import_limit_kva": number(minimum=0, min_exclusive=True),
        "site_export_limit_kva": number(minimum=0),
        "site_power_factor": number(minimum=0, maximum=1, min_exclusive=True),
    },
    docs={
        "site_import_limit_kva": "Absolute site import rating in kVA. Omit for unlimited import",
        "site_export_limit_kva": (
            "Absolute site export rating in kVA. Zero disables export. Load-only community households refuse this key"
        ),
        "site_power_factor": "Power factor used to convert site ratings to W. Defaults to 1",
        "prices": (
            "Price per kWh of energy exported from storage, by tariff period name, at year-1 prices; `all` prices "
            "every period. With month seasons, a table of period prices per season instead. Not negative. Only the "
            "periods a store names in `export_periods` need a price; there is no default"
        ),
    },
)
# Flat-price cost keys a tariff replaces; setting both would price energy twice.
_TARIFF_REPLACES_COSTS = ("electricity_cost", "electricity_sold_cost", "daily_power_cost")


def _validate_tariff(cfg: dict[str, Any]) -> tuple[dict[str, Any], ScheduleDefinition | None]:
    table = TARIFF_TABLE.validate(cfg["tariff"])
    clashing = sorted(key for key in _TARIFF_REPLACES_COSTS if key in (cfg.get("costs") or {}))
    if clashing:
        raise ValueError(
            f"A [tariff] sets the energy prices and the fixed charge, so {', '.join(f'costs.{k}' for k in clashing)} "
            "would price them twice. Remove them, or remove [tariff]."
        )
    if "price_file" in table:
        return table, None
    schedule = _selected_schedule(table)
    _check_schedule_resolution(cfg, schedule)
    return table, schedule


def _check_schedule_resolution(cfg: dict[str, Any], schedule: ScheduleDefinition) -> None:
    step_minutes = int(get_hours_per_step(cfg["resolution"]) * 60)
    # The clock changes of the study year count; the optimizer's adapted config
    # has no start_date, and classifying its index checks them instead.
    start = cfg.get("start_date")
    years = None if start is None else ((start if isinstance(start, date) else date.fromisoformat(start)).year,)
    required = schedule_resolution_minutes(schedule, years)
    if required % step_minutes:
        fitting = [freq for freq in ("h", "15min") if required % int(get_hours_per_step(freq) * 60) == 0]
        remedy = (
            f'use resolution = "{fitting[0]}"' if fitting else f"App offers no step that divides {required} minutes"
        )
        identifier = schedule.schedule.identifier
        raise ValueError(
            f"Schedule {identifier!r} needs steps that divide {required} minutes, which "
            f"{cfg['resolution']!r} steps do not; {remedy}."
        )


def _check_schedule_timezone(schedule: ScheduleDefinition, timezone: str) -> None:
    metadata = schedule.schedule
    if metadata.timezone != timezone:
        raise ValueError(
            f"Schedule {metadata.identifier!r} is defined in {metadata.timezone} civil time, but the "
            f"location's timezone is {timezone}. BREOS does not move a schedule to another zone."
        )


def _flat_tariff(table: Mapping[str, Any], timezone: str) -> dict[str, Any]:
    """A [tariff] table without a schedule, as one price all day."""
    return {**table, "custom_schedule": {**FLAT_SYSTEM_SCHEDULE, "timezone": timezone}}


def resolve_tariff_spec(
    cfg: dict[str, Any], timezone: str, read: Mapping[str, PriceSeries] | None = None
) -> TariffSpec | None:
    """Validate and build a tariff for App or an adapted optimizer config.

    ``cfg`` supplies ``tariff``, ``resolution``, optional ``costs`` and, from
    App, ``start_date``, whose year's clock changes count toward the
    resolution. Keeping the price-conflict and resolution checks here gives
    both entry points the same validation before they run the PV model.
    A price file that ``read`` holds, by its path, is not read again.
    """
    if cfg["tariff"] is None:
        return None
    if (
        cfg.get("tariff_change")
        and isinstance(cfg["tariff"], dict)
        and not {"schedule", "custom_schedule", "price_file"} & cfg["tariff"].keys()
    ):
        # The project moves from or to a flat tariff.
        cfg = {**cfg, "tariff": _flat_tariff(cfg["tariff"], timezone)}
    table, schedule = _validate_tariff(cfg)
    if schedule is None:
        return price_file_tariff(
            table["price_file"],
            currency=table["currency"],
            fixed_charge_per_day=table.get("fixed_charge_per_day", 0.0),
            timezone=timezone,
            series=(read or {}).get(table["price_file"]),
        )
    _check_schedule_timezone(schedule, timezone)
    prices = TariffPrices(
        currency=table["currency"],
        import_prices=table["import_prices"],
        export_prices=table["export_prices"],
        fixed_charge_per_day=table.get("fixed_charge_per_day", 0.0),
        identifier="config",
        version="1",
        annual_network_credit=_network_credit(table),
    )
    return TariffSpec(
        schedule=schedule,
        prices=prices,
        boundary_policy=table.get("boundary_policy", "strict"),
        study_date=table.get("study_date"),
    )


def _check_prices_or_flat(table: dict[str, Any], where: str) -> None:
    if "schedule" in table and "custom_schedule" in table:
        raise ValueError(f"'{where}' sets both 'schedule' and 'custom_schedule'; set one, or neither for a flat price")
    # A reference tariff has no export prices.
    names = tuple(name for name in ("import_prices", "export_prices") if name in table)
    if "schedule" in table or "custom_schedule" in table:
        _check_period_prices(table, where, names)
        _check_network_credit_periods(table, where)
        return
    for name in names:
        if set(table[name]) != {"all"} or isinstance(table[name].get("all"), Mapping):
            raise ValueError(
                f"'{where}' has no schedule, so it is one flat price: set '{where}.{name}' = {{ all = <price> }}, "
                "or set a schedule or custom_schedule"
            )
    network = (table.get("annual_network_credit") or {}).get("network_import_prices")
    if network is not None and (set(network) != {"all"} or isinstance(network.get("all"), Mapping)):
        raise ValueError(
            f"'{where}' has no schedule, so its network price is flat too: set "
            f"'{where}.annual_network_credit.network_import_prices' = {{ all = <price> }}"
        )
    scheduled = sorted(key for key in ("boundary_policy", "study_date") if key in table)
    if scheduled:
        raise ValueError(
            f"{', '.join(f'{where}.{key}' for key in scheduled)} applies to a schedule, and '{where}' has none"
        )


TARIFF_OPTION_TABLE = TableSpec(
    "tariff_option",
    {
        "name": text,
        "from_year": integer(minimum=1),
        "until_year": integer(minimum=1),
        **{key: check for key, check in TARIFF_TABLE.keys.items() if key != "price_file"},
    },
    required=frozenset({"name", "currency", "import_prices", "export_prices"}),
    check=_check_prices_or_flat,
    docs={
        **{key: doc for key, doc in TARIFF_TABLE.docs.items() if key != "price_file"},
        "name": "Name of the offer in the results, different from the others",
        "from_year": "First project year in which the offer can be taken (default 1)",
        "until_year": "Last project year in which it can be taken (default `projection_years`)",
        "schedule": (
            "Bundled schedule key; see [Bundled schedules](../api/tariffs.md#bundled-schedules). Set this, "
            "`custom_schedule`, or neither for one flat price"
        ),
        "custom_schedule": (
            "Inline schedule definition, in the shape of `tariff.custom_schedule`; set this, `schedule`, or neither "
            "for one flat price"
        ),
        "currency": "ISO 4217 code of the prices, the same for every offer; BREOS does not convert",
        "annual_network_credit": (
            "Annual network credit of each household on this offer, capped at its own network charges; see "
            "[`annual_network_credit`](#annual_network_credit)"
        ),
    },
)


def _resolve_tariff_options(cfg: dict[str, Any], timezone: str) -> tuple[TariffOption, ...]:
    """Check and build the [[tariff_option]] tables, the offers each project year takes the cheapest of."""
    entries = cfg.get("tariff_option")
    if entries is None:
        return ()
    if isinstance(entries, Mapping):
        raise TypeError("'tariff_option' must be a list of tables: write [[tariff_option]], not [tariff_option]")
    entries = list_of(_a_table, min_length=1)(entries, "tariff_option")
    smart, export = cfg.get("smart_charging"), cfg.get("export")
    unsupported = {
        "[tariff]": cfg["tariff"] is not None,
        "[[tariff_change]]": bool(cfg.get("tariff_change")),
        # A battery that follows a tariff's periods needs a simulation for each tariff.
        "[smart_charging]": isinstance(smart, Mapping) and str(smart.get("mode")).strip().lower() != "disabled",
        "[export].prices": isinstance(export, Mapping) and bool(export.get("prices")),
        "[vehicle]": cfg.get("vehicle") is not None,
        "a [period] window": cfg.get("period") is not None,
        "battery_replacement_decision = 'economic'": cfg.get("battery_replacement_decision") == "economic",
    }
    for name, used in unsupported.items():
        if used:
            raise ValueError(f"'tariff_option' is not supported with {name}")
    years = cfg["projection_years"]
    options: list[TariffOption] = []
    checked: list[dict[str, Any]] = []
    for position, entry in enumerate(entries, start=1):
        where = f"tariff_option {position}"
        table = TARIFF_OPTION_TABLE.validate(entry, where)
        first, last = table.get("from_year", 1), table.get("until_year", years)
        if not first <= last <= years:
            raise ValueError(
                f"'{where}' is on offer from year {first} to year {last}; give years in order, within the project "
                f"of {years} years"
            )
        if any(table["name"] == option.name for option in options):
            raise ValueError(f"'{where}': another offer is also named {table['name']!r}")
        tariff = {key: value for key, value in entry.items() if key not in ("name", "from_year", "until_year")}
        if not {"schedule", "custom_schedule"} & tariff.keys():
            tariff = _flat_tariff(tariff, timezone)
        try:
            spec = resolve_tariff_spec({**cfg, "tariff": tariff}, timezone)
            assert spec is not None
            if options:
                run_currency(options[0].tariff.prices.currency, spec.prices.currency)
        except (ValueError, TypeError) as error:
            raise type(error)(f"'{where}': {error}") from error
        options.append(TariffOption(table["name"], spec, first, last))
        # Plain values, so that the record of the run replays.
        plain: dict[str, Any] = {key: table[key] for key in ("from_year", "until_year", "study_date") if key in table}
        checked.append({**entry, **plain})
    for year in range(1, years + 1):
        if not any(option.from_year <= year <= option.until_year for option in options):
            raise ValueError(f"'tariff_option': no tariff is on offer in project year {year}")
    cfg["tariff_option"] = checked
    return tuple(options)


REFERENCE_TARIFF_TABLE = TableSpec(
    "reference_tariff",
    keys={
        "schedule": choice(available_tariff_schedules()),
        "custom_schedule": _custom_schedule,
        "currency": check_currency,
        "import_prices": _PRICE_LIST,
        "fixed_charge_per_day": number(minimum=0),
        "boundary_policy": choice(tuple(sorted(BOUNDARY_POLICIES))),
        "study_date": _tariff_study_date,
        "import_price_escalation": _RATE,
        "annual_network_credit": table(ANNUAL_NETWORK_CREDIT_TABLE),
    },
    required=frozenset({"currency", "import_prices", "fixed_charge_per_day"}),
    check=_check_prices_or_flat,
    docs={
        "schedule": (
            "Bundled schedule key of the reference; see [Bundled schedules](../api/tariffs.md#bundled-schedules). "
            "Set this, `custom_schedule`, or neither for one flat price"
        ),
        "custom_schedule": (
            "Inline schedule definition of the reference, in the shape of `tariff.custom_schedule`; set this, "
            "`schedule`, or neither for one flat price"
        ),
        "currency": (
            "ISO 4217 code of the prices. Must be the run's currency: `currency`, else the `[tariff]` currency, "
            "else EUR"
        ),
        "import_prices": (
            "Import price per kWh by period name, at year-1 prices; `all` prices every period. With month seasons, "
            "a table of period prices for every season instead. Without a schedule, only `all`"
        ),
        "fixed_charge_per_day": "Fixed charge per day without the system, at year-1 prices; an explicit 0 is valid",
        "boundary_policy": (
            "How a period boundary inside a step is handled, as in `tariff.boundary_policy`; needs a schedule"
        ),
        "study_date": "A date in the schedule's effective window, as in `tariff.study_date`; needs a schedule",
        "import_price_escalation": (
            "Annual escalation of the reference energy and fixed charge. Default: the system's import escalation"
        ),
        "annual_network_credit": (
            "Annual network credit of the no-system household, capped at its own network charges, in the shape of "
            "[`annual_network_credit`](#annual_network_credit). Without a schedule, "
            "`network_import_prices = { all = <price> }`"
        ),
    },
)


def resolve_reference_tariff_spec(cfg: dict[str, Any], timezone: str, currency: str) -> ReferenceTariffSpec | None:
    """Validate and build the no-system reference tariff for App or an adapted optimizer config.

    ``cfg`` supplies ``reference_tariff`` and ``resolution``, and from App
    ``start_date``, as :func:`resolve_tariff_spec` reads them. ``currency``
    is the run's (:func:`~breos.tariffs.run_currency`): the reference must be
    in it, since BREOS does not convert.
    """
    if cfg.get("reference_tariff") is None:
        return None
    table = REFERENCE_TARIFF_TABLE.validate(cfg["reference_tariff"])
    if table["currency"] != currency:
        raise ValueError(
            f"'reference_tariff.currency' is {table['currency']}, but the run is in {currency}. BREOS does not "
            f"convert currencies: give the reference prices in {currency}."
        )
    schedule: ScheduleDefinition | None = None
    if "schedule" in table or "custom_schedule" in table:
        schedule = _selected_schedule(table)
        _check_schedule_resolution(cfg, schedule)
        _check_schedule_timezone(schedule, timezone)
    prices = TariffPrices(
        currency=table["currency"],
        import_prices=table["import_prices"],
        # The no-system household exports nothing.
        export_prices={"all": 0.0},
        fixed_charge_per_day=table["fixed_charge_per_day"],
        identifier="reference",
        version="1",
        annual_network_credit=_network_credit(table),
    )
    return ReferenceTariffSpec(
        prices=prices,
        schedule=schedule,
        boundary_policy=table.get("boundary_policy", "strict"),
        study_date=table.get("study_date"),
        import_price_escalation=table.get("import_price_escalation"),
    )


def _check_smart_charging_keys(table: dict[str, Any], where: str, coupling: str = "dc") -> None:
    check_overlap_policy(table["mode"], table.get("overlap_policy", "reject"))
    check_mode_settings(table["mode"], [key for key in table if key != "mode"], coupling, table.get(FORECAST_KEY))
    if table["mode"] != "disabled":
        check_period_overlap(
            table.get("charge_periods", ()), table["discharge_periods"], table.get("overlap_policy", "reject")
        )
        check_export_periods(
            table.get("export_periods", ()),
            table.get("export_min_soc"),
            table.get("charge_periods", ()),
            table["discharge_periods"],
        )


def _target_fraction(value: Any, where: str) -> Any:
    """One grid-charge target, or one for each month."""
    check = number(minimum=0, maximum=1)
    if isinstance(value, (list, tuple)):
        return list(check_monthly_targets(list_of(check)(value, where)))
    return check(value, where)


SMART_CHARGING_TABLE = TableSpec(
    "smart_charging",
    keys={
        "mode": choice(SMART_CHARGING_MODES),
        "overlap_policy": choice(OVERLAP_POLICIES),
        "target_usable_fraction": _target_fraction,
        "charge_periods": list_of(text, min_length=1),
        "discharge_periods": list_of(text, min_length=1),
        "export_periods": list_of(text, min_length=1),
        "export_min_soc": number(minimum=0, maximum=1),
        "grid_charge_efficiency": number(minimum=0, maximum=1, min_exclusive=True),
        # None, as well as omitting the key, leaves site import unlimited.
        "grid_import_limit_w": number(minimum=0, min_exclusive=True, allow_none=True),
        **{name: integer(minimum=minimum) for name, (_default, minimum) in PLANNER_SETTINGS.items()},
        WEAR_COST_KEY: number(minimum=0),
        DECISION_BOUNDARY_KEY: choice(DECISION_BOUNDARIES),
        TARGET_INTERVAL_KEY: choice(TARGET_INTERVALS),
        FORECAST_KEY: choice(FORECASTS),
        FORECAST_FILES_KEY: list_of(text, min_length=1),
        PUBLICATION_DELAY_KEY: number(minimum=0),
    },
    required=frozenset({"mode"}),
    check=_check_smart_charging_keys,
    docs={
        "overlap_policy": (
            "Default `reject`: charge and discharge periods must be disjoint. `hold_target` (`fixed_target` and "
            "`daily_persistence`) uses the grid target as the discharge floor on overlapping steps. Above it the "
            "battery may discharge; below it the grid may charge; PV may charge above it. Under "
            "`daily_persistence` the floor is each day's planned target, and 0 on a day with no grid target; with "
            '`target_interval = "hour"` each hour has its own floor'
        ),
        "mode": (
            "`fixed_target` charges from the grid toward a fixed target; `daily_persistence` (experimental, not in "
            "Monte Carlo) plans each day's target; `discharge_only` discharges only in `discharge_periods` and never "
            "charges from the grid; `disabled` is greedy self-consumption"
        ),
        "target_usable_fraction": (
            "Grid-charging target as a fraction of the usable window: 0 is `battery_min_soc`, 1 is "
            "`battery_max_soc`. One number, or a list of twelve, January to December. `fixed_target` only"
        ),
        "forecast_horizon_days": (
            f"`daily_persistence` only: civil days the planner looks ahead, today included; under "
            f"`charge_window_start`, the windows that start within that many days. An integer of at "
            f"least {PLANNER_SETTINGS['forecast_horizon_days'][1]}; default "
            f'{PLANNER_SETTINGS["forecast_horizon_days"][0]}. At most 2 with `target_interval = "hour"`, and 1 with '
            "`tariff.price_file`"
        ),
        "target_levels": (
            f"`daily_persistence` only: candidate targets, evenly spaced from 0 to 1 of the usable window. An "
            f"integer of at least {PLANNER_SETTINGS['target_levels'][1]} (one level selects target 0), or 2 with "
            f'`target_interval = "hour"`; default {PLANNER_SETTINGS["target_levels"][0]}'
        ),
        "soc_states": (
            f"`daily_persistence` only: stored-energy grid points of the planner's value function. An integer of "
            f"at least {PLANNER_SETTINGS['soc_states'][1]}; default {PLANNER_SETTINGS['soc_states'][0]}. "
            'Not with `target_interval = "hour"`'
        ),
        WEAR_COST_KEY: (
            "`daily_persistence` only: a planning weight, in the tariff's currency per kWh of DC energy the "
            "battery discharges, that the planner adds to each day's cost. Not a degradation model: realised "
            "ageing still comes from the battery model. At least 0; default 0"
        ),
        DECISION_BOUNDARY_KEY: (
            "`daily_persistence` only: when the planner decides a target. `civil_day` (default) decides one per "
            "civil day at local midnight; `charge_window_start` decides one per charge window at its start, held "
            "until the next window starts. A window is a run of consecutive steps in `charge_periods`; it may "
            "cross midnight or span a weekend. Needs a tariff period outside `charge_periods`"
        ),
        TARGET_INTERVAL_KEY: (
            "`daily_persistence` only: how long one target holds. `day` (default) plans one per civil day or charge "
            "window; `hour` plans a reserve and a grid target for each hour, all at local midnight, on the last ten "
            "days at once. Use it with every period in both period lists and "
            '`overlap_policy = "hold_target"`, so that each hour can charge, hold or discharge. '
            "Not with `charge_window_start` or a site import limit"
        ),
        FORECAST_KEY: (
            "`daily_persistence` only (experimental): what the planner forecasts PV with. `persistence` (default) "
            "repeats the day before the decision; `weather` reads day-ahead forecast weather from "
            f"`{FORECAST_FILES_KEY}` and takes, for each planned step, the youngest forecast published before "
            "the decision, keeping persistence beyond the last lead; `perfect` plans on the run's own PV, load "
            "and temperature, a perfect-information reference no controller can have. Load and temperature are "
            'persistence under `persistence` and `weather`. With `target_interval = "hour"`, persistence is the last '
            "ten days at once, and `weather` adds the errors of its last 28 days"
        ),
        FORECAST_FILES_KEY: (
            f'`{FORECAST_KEY} = "weather"` only: forecast weather files, the first for lead day 1 (the values '
            "forecast at least one day before their valid hour), the next for lead day 2, and so on, each in "
            "the layout of `weather_file` and on the same year. A relative path is taken from the working "
            "directory"
        ),
        PUBLICATION_DELAY_KEY: (
            f'`{FORECAST_KEY} = "weather"` only: hours between a forecast\'s nominal issue (its valid hour less '
            "one day per lead day) and the first decision that may use it. At least 0; default "
            f"{DEFAULT_PUBLICATION_DELAY_HOURS:g}"
        ),
        "charge_periods": "Tariff periods in which the grid may charge the battery. Not with `discharge_only`",
        "discharge_periods": (
            "Tariff periods in which the battery may discharge to the load; overlap needs `hold_target`. Under "
            "`discharge_only` the battery holds its charge in every other period"
        ),
        "export_periods": (
            "Tariff periods in which the stationary battery can export. Requires `fixed_target` or `discharge_only` "
            "and a price for each export period in `[export].prices`. Supported for community participants with PV"
        ),
        "export_min_soc": (
            "Stationary battery SOC floor during export. Defaults to `battery_min_soc` in App and `battery.min_soc` "
            "in sizing optimization. Supported for community participants with PV"
        ),
        "grid_charge_efficiency": (
            "AC-to-DC conversion efficiency of the grid-charging path, before the battery's own charge efficiency. "
            'No default. Not with `discharge_only`, nor with `battery_coupling = "ac"`, whose battery inverter '
            "converts grid charge at `battery_inverter_efficiency`"
        ),
        "grid_import_limit_w": (
            "Site import limit in W for grid charging, which may import up to the limit minus the load's import. "
            "Load import is never cut. Unset is unlimited. Not with `discharge_only`. With `[vehicle]`, "
            'also accepted without a stationary battery alongside `mode = "disabled"`; stationary instructions stay disabled'
        ),
    },
)
# The same table for an AC-coupled battery, which refuses grid_charge_efficiency.
AC_SMART_CHARGING_TABLE = replace(SMART_CHARGING_TABLE, check=partial(_check_smart_charging_keys, coupling="ac"))


def smart_charging_table(coupling: str) -> TableSpec:
    """The [smart_charging] table for a battery with ``coupling``."""
    return AC_SMART_CHARGING_TABLE if coupling == "ac" else SMART_CHARGING_TABLE


TERMINAL_VALUE_TABLE = TableSpec(
    "terminal_value",
    {"basis": choice(("none", "battery_health_fraction"))},
    docs={
        "basis": 'Accounting sensitivity: `"none"` (default) or `"battery_health_fraction"`. Inherits the resolved '
        "replacement-pack price and physical `battery_eol_percentage`; introduces no separate threshold. "
        "No resale value, PV, inverter or stored-energy credit; projected optimization ignores this table.",
    },
)


def _check_support(table: dict[str, Any], where: str) -> None:
    from breos.financing import Support

    Support(**table)


def _check_loan(table: dict[str, Any], where: str) -> None:
    from breos.financing import Loan

    Loan(**table)


_ABOVE_ZERO = number(minimum=0, min_exclusive=True)
SUPPORT_TABLE = TableSpec(
    "support",
    {
        "share": number(minimum=0, maximum=1, min_exclusive=True),
        "amount": _ABOVE_ZERO,
        "cap": _ABOVE_ZERO,
        "paid_in_years": list_of(integer(minimum=0), min_length=1),
    },
    check=_check_support,
    docs={
        "share": "Size as a fraction of `total_investment`. Set this or `amount`",
        "amount": "Size in the currency of the run",
        "cap": "The most this support can be, in the currency of the run",
        "paid_in_years": "The year ends at which it is paid in equal parts; `0` is day one. Default `[0]`",
    },
)
LOAN_TABLE = TableSpec(
    "loan",
    {
        "share": number(minimum=0, maximum=1, min_exclusive=True),
        "amount": _ABOVE_ZERO,
        "rate": number(minimum=0),
        "years": integer(minimum=1),
    },
    required=frozenset({"rate", "years"}),
    check=_check_loan,
    docs={
        "share": "Size as a fraction of `total_investment`. Set this or `amount`",
        "amount": "Size in the currency of the run",
        "rate": "Effective interest rate for one year, as a fraction, not adjusted for inflation",
        "years": "Number of equal yearly payments, the first one year after day one",
    },
)


def _check_export_tax(table: dict[str, Any], where: str) -> None:
    ExportTax(**table)


EXPORT_TAX_TABLE = TableSpec(
    "export_tax",
    {
        "rate": number(minimum=0, maximum=1, min_exclusive=True),
        "free_income": number(minimum=0),
    },
    required=frozenset({"rate"}),
    check=_check_export_tax,
    docs={
        "rate": "Tax on one unit of taxable export income, as a fraction. Where only a part of the income counts, "
        "multiply the tax rate by that part",
        "free_income": "Yearly export income without tax, in the currency of the run. It does not grow with "
        "inflation. Default `0`",
    },
)


def configured_export_tax(cfg: Mapping[str, Any]) -> ExportTax | None:
    """The export tax of a validated config, None without one."""
    return ExportTax(**cfg["export_tax"]) if cfg.get("export_tax") else None


def _a_table(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"'{where}' must be a table")
    return dict(value)


# The two tables inside are checked with the run's battery and time zone, by _resolve_tariff_changes.
TARIFF_CHANGE_TABLE = TableSpec(
    "tariff_change",
    {"from_year": integer(minimum=2), "tariff": _a_table, "smart_charging": _a_table},
    required=frozenset({"from_year", "tariff"}),
    docs={
        "from_year": "First project year on this tariff, from 2 to `projection_years`; each change later than the last",
        "tariff": "The keys of [`[tariff]`](#tariff), at year-1 prices. Without `schedule` and `custom_schedule` it is "
        "one flat price",
        "smart_charging": "The keys of [`[smart_charging]`](#smart_charging) from that year, on the periods of this "
        "tariff. Required when the battery used smart charging until then",
    },
)


# The nested tables of an App config, by top-level key. ``pv_arrays``,
# ``support``, ``tariff_change`` and ``tariff_option`` are lists of tables and are not here: a sweep or
# merge cannot address one entry.
NESTED_TABLE_SPECS: Mapping[str, TableSpec] = {
    "costs": COSTS_TABLE,
    "battery_indoor_model": INDOOR_MODEL_TABLE,
    "battery_history": BATTERY_HISTORY_TABLE,
    "tariff": TARIFF_TABLE,
    "reference_tariff": REFERENCE_TARIFF_TABLE,
    "export": EXPORT_TABLE,
    "terminal_value": TERMINAL_VALUE_TABLE,
    "loan": LOAN_TABLE,
    "export_tax": EXPORT_TAX_TABLE,
    "smart_charging": SMART_CHARGING_TABLE,
    "vehicle": VEHICLE_TABLE,
    "period": PERIOD_TABLE,
    "dual_axis_layout": DUAL_AXIS_LAYOUT_TABLE,
    "electrical_environment": ELECTRICAL_ENVIRONMENT_TABLE,
    "ac_cable": AC_CABLE_TABLE,
}


def _checked_smart_charging(
    value: Any,
    schedule: TariffSchedule | None,
    battery_kwh: float,
    battery_key: str = "battery_kwh",
    coupling: str = "dc",
) -> dict[str, Any]:
    """Check a [smart_charging] table against the configured tariff schedule and battery.

    ``battery_key`` names the setting ``battery_kwh`` came from, for the error.
    ``coupling`` selects the table: an AC-coupled battery refuses
    ``grid_charge_efficiency`` where a DC-coupled one needs it (ADR 0004 C7).
    """
    table = smart_charging_table(coupling).validate(value)
    mode = table["mode"]
    if mode == "disabled":
        return table
    if schedule is None:
        raise ValueError(
            f"'smart_charging.mode' = '{mode}' needs a [tariff]: its charge and discharge periods are tariff periods"
        )
    if not battery_kwh > 0:
        raise ValueError(f"'smart_charging.mode' = '{mode}' needs a battery; set {battery_key} > 0")
    periods = schedule.periods
    for name in ("charge_periods", "discharge_periods", "export_periods"):
        unknown = sorted(set(table.get(name, ())) - set(periods))
        if unknown:
            raise ValueError(
                f"'smart_charging.{name}' has period(s) {', '.join(unknown)} that schedule {schedule.identifier!r} "
                f"does not have. Its periods: {', '.join(sorted(periods))}."
            )
    check_target_interval(table.get(TARGET_INTERVAL_KEY), table.get(DECISION_BOUNDARY_KEY))
    check_charge_windows(table.get(DECISION_BOUNDARY_KEY), table.get("charge_periods", ()), periods)
    for index, path in enumerate(table.get(FORECAST_FILES_KEY, ())):
        if not Path(path).is_file():
            raise FileNotFoundError(f"smart_charging.{FORECAST_FILES_KEY}[{index}] not found: {path}")
    return table


def _price_file_smart_charging(value: Any) -> Any:
    """The [smart_charging] table of a run on a price file, with the settings that such a file fixes."""
    if not isinstance(value, Mapping) or str(value.get("mode")).strip().lower() == "disabled":
        return value
    if str(value.get("mode")).strip().lower() not in PLANNER_MODES:
        raise ValueError(
            "'smart_charging.mode' must be 'daily_persistence' or 'disabled' with tariff.price_file: the other modes "
            "follow named tariff periods"
        )
    # Prices are known a day ahead, so a plan ends with the day it is made for.
    fixed = {
        "charge_periods": ["all"],
        "discharge_periods": ["all"],
        "overlap_policy": "hold_target",
        TARGET_INTERVAL_KEY: "hour",
        DECISION_BOUNDARY_KEY: "civil_day",
        "forecast_horizon_days": 1,
    }
    other = sorted(key for key, setting in fixed.items() if key in value and value[key] != setting)
    if other:
        raise ValueError(
            f"tariff.price_file plans every hour of one day; remove {', '.join(f'smart_charging.{key}' for key in other)}"
        )
    return {**value, **fixed}


def resolve_smart_charging_spec(
    cfg: dict[str, Any], tariff_spec: TariffSpec | None, battery_key: str = "battery_kwh"
) -> SmartChargingSpec | None:
    """Validate and build a smart-charging spec for App or an adapted optimizer config.

    ``cfg`` supplies ``smart_charging`` and ``battery_kwh``; ``tariff_spec``
    is what :func:`resolve_tariff_spec` returned for the same config, whose
    periods the charge and discharge periods must name. ``battery_key`` is
    the setting the error names when ``battery_kwh`` is zero.
    """
    if cfg.get("smart_charging") is None:
        return None
    value = cfg["smart_charging"]
    # With [vehicle], the disabled mode also takes the site limit (ADR 0005
    # decision 18). The vehicle runner reads it from cfg.
    if "vehicle" in cfg and isinstance(value, Mapping) and str(value.get("mode")).strip().lower() == "disabled":
        if "grid_import_limit_w" in value:
            SMART_CHARGING_TABLE.keys["grid_import_limit_w"](
                value["grid_import_limit_w"], "smart_charging.grid_import_limit_w"
            )
            value = {key: item for key, item in value.items() if key != "grid_import_limit_w"}
    if tariff_spec is not None and tariff_spec.price_series is not None:
        value = _price_file_smart_charging(value)
    schedule = tariff_spec.definition.schedule if tariff_spec is not None else None
    coupling = cfg.get("battery_coupling", "dc")
    table = _checked_smart_charging(value, schedule, cfg["battery_kwh"], battery_key, coupling)
    if table["mode"] == "disabled":
        return SmartChargingSpec(mode="disabled")
    export_periods = tuple(dict.fromkeys(table.get("export_periods", ())))
    export_min_soc = None
    if export_periods:
        battery_min = cfg.get("battery_min_soc", DEFAULT_MIN_SOC)
        battery_max = cfg.get("battery_max_soc", DEFAULT_MAX_SOC)
        export_min_soc = table.get("export_min_soc", battery_min)
        if not battery_min <= export_min_soc <= battery_max:
            raise ValueError("'smart_charging.export_min_soc' must be between 'battery_min_soc' and 'battery_max_soc'")
    return SmartChargingSpec(
        mode=table["mode"],
        overlap_policy=table.get("overlap_policy", "reject"),
        target_usable_fraction=table.get("target_usable_fraction"),
        # A period named twice is still one period.
        charge_periods=tuple(dict.fromkeys(table.get("charge_periods", ()))),
        discharge_periods=tuple(dict.fromkeys(table["discharge_periods"])),
        export_periods=export_periods,
        export_min_soc=export_min_soc,
        grid_charge_efficiency=table.get("grid_charge_efficiency"),
        grid_import_limit_w=table.get("grid_import_limit_w"),
        # Omitted planner settings take the planner's defaults, which the
        # spec then records.
        **{name: table[name] for name in PLANNER_KEYS if name in table},
        battery_coupling=coupling,
    )


def check_custom_location(loc: Mapping[str, Any], where: str) -> None:
    """Refuse a location table without a usable latitude, longitude and timezone."""
    for field in ("latitude", "longitude", "timezone"):
        if field not in loc:
            near = difflib.get_close_matches(field, [str(key) for key in loc], n=1, cutoff=0.6)
            found = f" (found '{where}.{near[0]}': a misspelling?)" if near else ""
            raise ValueError(f"Custom location must include '{field}'{found}")
    check_location_keys(loc, where)
    number(minimum=-90, maximum=90)(loc["latitude"], f"{where}.latitude")
    number(minimum=-180, maximum=180)(loc["longitude"], f"{where}.longitude")
    if not isinstance(loc["timezone"], str):
        raise TypeError(f"'{where}.timezone' must be an IANA timezone string")
    try:
        ZoneInfo(loc["timezone"])
    except (ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"Unknown IANA timezone: {loc['timezone']!r}") from exc


def _validate_structure_and_location(cfg: dict[str, Any]) -> bool:
    """Validate top-level keys, required inputs, and location structure."""
    if "community" in cfg:
        raise ValueError(
            "This is an energy community config ([community] table), and breos run and App simulate one "
            "building. Run it from Python with breos.Community(config).simulate()."
        )
    unknown = {key: value for key, value in cfg.items() if key not in ALLOWED_CONFIG_KEYS}
    if unknown:
        raise ValueError(unknown_keys_message(unknown, ALLOWED_CONFIG_KEYS, noun="config key"))

    validate_montecarlo_config(cfg)

    for key in ("location", "annual_consumption_kwh"):
        if key not in cfg:
            raise ValueError(f"Missing required config key: '{key}'")

    has_arrays = bool(cfg.get("pv_arrays"))
    if not has_arrays and "n_modules" not in cfg:
        raise ValueError("Missing required config key: 'n_modules'")

    loc = cfg["location"]
    if isinstance(loc, dict):
        check_custom_location(loc, "location")
    elif not isinstance(loc, str):
        raise TypeError("'location' must be a string key or a dict with latitude/longitude/timezone")

    _validate_load_profile(cfg)

    return has_arrays


def _validate_load_profile(cfg: dict[str, Any]) -> None:
    """Make the profile key canonical and check the options that go with it.

    The file itself is resolved when the profile is loaded.
    """
    cfg["load_profile"] = resolve_profile_key(cfg["load_profile"])
    validate_profile_options(cfg["load_profile"], cfg["load_profile_column"], cfg["load_profile_unit"])
    if cfg["load_profile"] == "custom" and cfg["load_profile_file"] is None:
        raise ValueError("load_profile 'custom' needs load_profile_file, the CSV to read.")


def _validate_pv_and_inverter(cfg: dict[str, Any], has_arrays: bool) -> None:
    """Validate PV sizing, array geometry, sky models, and inverter inputs."""
    if not has_arrays:
        _count(cfg["n_modules"], "n_modules")
    _check_albedo_or_surface(cfg, "")
    if has_arrays:
        if not isinstance(cfg["pv_arrays"], list):
            raise TypeError("'pv_arrays' must be a list")
        # A model option or mounting key set to None inherits the top-level
        # value, so every check below and the simulation see it as unset.
        inheriting = (*PER_ARRAY_MODEL_OPTION_KEYS, *_PV_ARRAY_MOUNTING_KEYS)
        cfg["pv_arrays"] = [
            {k: v for k, v in arr.items() if not (k in inheriting and v is None)} if isinstance(arr, Mapping) else arr
            for arr in cfg["pv_arrays"]
        ]
        for i, arr in enumerate(cfg["pv_arrays"]):
            if isinstance(arr, Mapping) and "charges_battery" in arr:
                raise ValueError(
                    f"'pv_arrays[{i}].charges_battery' is not a key: an array can feed several inverters. Set "
                    "'charges_battery' on the inverter, in '[[inverters]]'"
                )
            PV_ARRAY_TABLE.validate(arr, f"pv_arrays[{i}]")
            if "modules" not in arr:
                raise ValueError(f"'pv_arrays[{i}].modules' must be >= 1")
            module = arr.get("module") or cfg.get("pv_module")
            mounting_keys = [key for key in _PV_ARRAY_MOUNTING_KEYS if key in arr]
            if mounting_keys and cfg.get("electrical_environment") is None:
                raise ValueError(
                    f"'pv_arrays[{i}].{mounting_keys[0]}' applies to the string check; "
                    "set 'inverters', 'pv_strings' and 'electrical_environment'"
                )
            _validate_bifacial_settings(
                arr.get("bifacial_model", cfg["bifacial_model"]),
                module or default_module_key(),
                arr.get("pvrow_height", cfg["pvrow_height"]),
                arr.get("pvrow_pitch", cfg["pvrow_pitch"]),
                where=f"pv_arrays[{i}]",
            )
        by_modules = _module_shaded_arrays(cfg)
        for i, arr in enumerate(cfg["pv_arrays"]):
            if "shading" in arr and i in by_modules:
                raise ValueError(
                    f"'pv_arrays[{i}]' has a 'shading' table and strings with 'module_shading'; its modules' "
                    "shading sets its irradiance, so give one or the other"
                )
        total = sum(arr["modules"] for arr in cfg["pv_arrays"])
        if cfg.get("n_modules") is not None and cfg["n_modules"] != total:
            raise ValueError(
                f"'n_modules' is {cfg['n_modules']!r}, but 'pv_arrays' has {total} modules, which set the count. "
                "Drop 'n_modules' or change the arrays' 'modules'"
            )
        shaded = ["shading" in arr or i in by_modules for i, arr in enumerate(cfg["pv_arrays"])]
        if any(shaded) and not all(shaded):
            raise ValueError(
                f"'pv_arrays[{shaded.index(False)}]' has no 'shading' table. Give every array a shading table "
                "or strings with module_shading, or none; an unshaded array takes an all-zero table"
            )
    if not has_arrays:
        _validate_bifacial_settings(
            cfg["bifacial_model"],
            cfg.get("pv_module") or default_module_key(),
            cfg["pvrow_height"],
            cfg["pvrow_pitch"],
        )
    if (
        cfg["inverter_ac_rating_kw"] is None
        and cfg.get("inverters") is None
        and _finite_real(cfg["inverter_loading_ratio"], "inverter_loading_ratio") <= 0
    ):
        raise ValueError("'inverter_loading_ratio' must be > 0")


def _module_shaded_arrays(cfg: Mapping[str, Any]) -> set[int]:
    """The arrays some string gives ``module_shading`` for, from the raw ``pv_strings``."""
    strings = cfg.get("pv_strings") or []
    return {
        entry["array"]
        for entry in strings
        if isinstance(entry, Mapping) and entry.get("module_shading") is not None and _is_int(entry.get("array"))
    }


def _validate_time_and_weather(cfg: dict[str, Any]) -> None:
    """Validate simulation horizon, resolution, and solar-model selections."""
    start_date = cfg["start_date"]
    # datetime subclasses date, so it is excluded before the date case.
    if isinstance(start_date, date) and not isinstance(start_date, datetime):
        start_date = start_date.isoformat()
        cfg["start_date"] = start_date
    elif not isinstance(start_date, str):
        raise TypeError("'start_date' must be an ISO date string or datetime.date (YYYY-MM-DD)")
    try:
        start = date.fromisoformat(start_date)
    except ValueError as exc:
        raise ValueError("'start_date' must be a valid ISO date (YYYY-MM-DD)") from exc
    if (start.month, start.day) != (1, 1):
        raise ValueError(
            f"'start_date' must be 1 January of the study year, got {cfg['start_date']!r}. BREOS simulates "
            f"whole calendar years: weather, load and every projected year start on 1 January, so use "
            f"'{start.year}-01-01'. To simulate part of the year, set [period]."
        )
    cfg["irradiance_resampling"] = validate_irradiance_resampling(cfg["irradiance_resampling"])
    cfg["irradiance_decomposition"] = optional(choice(DECOMPOSITION_MODELS))(
        cfg["irradiance_decomposition"], "irradiance_decomposition"
    )
    _validate_weather_source(cfg)
    _validate_weather_file(cfg)
    _validate_weather_provider(cfg)
    cfg["horizon_profile"] = normalise_horizon_profile(cfg["horizon_profile"])
    cfg["bifacial_model"] = normalise_model_name(cfg["bifacial_model"])
    overrides = cfg.get("pv_loss_overrides")
    if overrides is not None:
        if not isinstance(overrides, dict):
            raise TypeError("'pv_loss_overrides' must be a dict of loss component percentages")
        for name, value in overrides.items():
            number(minimum=0, maximum=100)(value, f"pv_loss_overrides[{name!r}]")
        # Resolve the component names here so a typo cannot survive App
        # construction and fail after a TMY weather request.
        resolve_pvwatts_losses(overrides)


def _validate_weather_source(cfg: dict[str, Any]) -> None:
    """Check ``weather_source`` can name a cached TMY file for a location preset.

    The value is matched against the ``<source>`` part of
    ``<location>_tmy_<years>_<source>.csv`` in the ``weather/`` cache, which
    only location presets consult; coordinate-dict locations always fetch.
    Whether a matching file exists is checked when the weather is loaded.
    """
    source = cfg["weather_source"]
    if source is None:
        return
    if not isinstance(source, str) or re.fullmatch(r"[\w-]+", source) is None:
        raise ValueError(
            "'weather_source' must be the source part of a cached weather filename, such as "
            f"'pvgis-sarah3' (letters, digits, '_' or '-'), got {source!r}"
        )
    if isinstance(cfg["location"], dict):
        raise ValueError(
            "'weather_source' selects a cached weather file by location preset key; "
            "coordinate-dict locations have no cache key and always fetch PVGIS weather"
        )


def _validate_weather_file(cfg: dict[str, Any]) -> None:
    """Check ``weather_file`` names an existing file, and is not combined with ``weather_source``.

    A relative path is taken from the working directory, as for the other
    path keys. The file is read when the weather is loaded.
    """
    weather_file = cfg["weather_file"]
    if weather_file is None:
        return
    if cfg["weather_source"] is not None:
        raise ValueError(
            "'weather_file' names the weather file directly, and 'weather_source' selects one from the "
            "weather/ cache; set one of them"
        )
    if not Path(weather_file).is_file():
        raise FileNotFoundError(f"weather_file not found: {weather_file}")


def _validate_weather_provider(cfg: dict[str, Any]) -> None:
    """Refuse a provider next to a local file, and a ``weather_year`` PVGIS cannot supply."""
    if cfg["weather_provider"] == "pvgis":
        if cfg["weather_year"] != "typical":
            raise ValueError("'weather_year' needs weather_provider = 'nasa-power'; PVGIS supplies a typical year only")
        return
    for key in ("weather_file", "weather_source"):
        if cfg[key] is not None:
            raise ValueError(f"'weather_provider' fetches weather, and '{key}' reads a local file; set one of them")


def _validate_economics(cfg: dict[str, Any]) -> None:
    """Validate financial and optional export-emissions inputs."""
    if cfg["terminal_value"] is not None:
        cfg["terminal_value"] = TERMINAL_VALUE_TABLE.validate(cfg["terminal_value"])
        cfg["terminal_value"].setdefault("basis", "none")
    if cfg["support"] is not None:
        if isinstance(cfg["support"], Mapping):
            raise TypeError("'support' must be a list of tables: write [[support]], not [support]")
        cfg["support"] = list_of(SUPPORT_TABLE.validate)(cfg["support"], "support")
    if cfg["tariff_change"] is not None:
        if isinstance(cfg["tariff_change"], Mapping):
            raise TypeError("'tariff_change' must be a list of tables: write [[tariff_change]], not [tariff_change]")
        cfg["tariff_change"] = list_of(TARIFF_CHANGE_TABLE.validate)(cfg["tariff_change"], "tariff_change")
    if cfg["loan"] is not None:
        cfg["loan"] = LOAN_TABLE.validate(cfg["loan"])
    if cfg.get("export_tax") is not None:
        cfg["export_tax"] = {"free_income": 0.0, **EXPORT_TAX_TABLE.validate(cfg["export_tax"])}
        for key in ("vehicle", "period"):
            if cfg.get(key) is not None:
                raise ValueError(f"'export_tax' is not supported with [{key}] yet")
    if "costs" in cfg:
        COSTS_TABLE.validate(cfg["costs"])
    if cfg["currency"] is not None:
        cfg["currency"] = check_currency(cfg["currency"], "currency")


def _validate_battery_and_degradation(cfg: dict[str, Any]) -> None:
    """Validate battery dispatch and explicit degradation-engine selection."""
    min_soc = _finite_real(cfg["battery_min_soc"], "battery_min_soc")
    max_soc = _finite_real(cfg["battery_max_soc"], "battery_max_soc")
    if not 0 <= min_soc < max_soc <= 1:
        percent = " (they are fractions: 0.1 means 10 %)" if max(min_soc, max_soc) > 1 else ""
        raise ValueError(
            "'battery_min_soc' and 'battery_max_soc' must satisfy 0 <= min < max <= 1; "
            f"got {shown(cfg['battery_min_soc'])} and {shown(cfg['battery_max_soc'])}{percent}"
        )
    c_rate = cfg["battery_power_limit_c_rate"]
    if c_rate is not None and c_rate != math.inf and not (isinstance(c_rate, str) and c_rate.lower() == "inf"):
        if cfg["battery_max_charge_power_w"] is not None or cfg["battery_max_discharge_power_w"] is not None:
            raise ValueError(
                "'battery_power_limit_c_rate' limits both directions from capacity; do not also "
                "set 'battery_max_charge_power_w' or 'battery_max_discharge_power_w'"
            )
    battery_temperature = cfg["battery_temperature"]
    if isinstance(battery_temperature, Real) and not isinstance(battery_temperature, bool):
        _finite_real(battery_temperature, "battery_temperature")
    elif not isinstance(battery_temperature, str):
        raise TypeError("'battery_temperature' must be 'weather', a CSV path, or a finite temperature")
    elif battery_temperature.lower() != "weather" and not Path(battery_temperature).is_file():
        raise FileNotFoundError(f"battery_temperature file not found: {battery_temperature}")
    if cfg["battery_indoor_model"] is not None:
        INDOOR_MODEL_TABLE.validate(cfg["battery_indoor_model"])
    check_battery_location(cfg["battery_location"], battery_temperature, cfg["battery_indoor_model"], "battery_")
    if cfg["battery_history"] is not None:
        cfg["battery_history"] = BATTERY_HISTORY_TABLE.validate(cfg["battery_history"])
    used = False
    for key in ("battery_initial_soh", "battery_replacement_soh"):
        # A plain float, since NumPy numbers of another precision compare equal to it.
        soh = cfg[key] = float(cfg[key])
        if soh == 1:
            continue
        used = True
        if soh <= cfg["battery_eol_percentage"]:
            raise ValueError(
                f"'{key}' ({soh:g}) must be above 'battery_eol_percentage' ({cfg['battery_eol_percentage']:g})"
            )
        if cfg["blast_model"] == SECOND_LIFE_BLAST_MODEL:
            raise ValueError(
                f"blast_model = '{SECOND_LIFE_BLAST_MODEL}' already starts as a used battery; leave out "
                f"'{key}' and give the capacity left today as 'battery_kwh'"
            )
    if cfg["battery_history"] is not None and not used:
        raise ValueError(
            "'battery_history' describes a used battery; it needs 'battery_initial_soh' or "
            "'battery_replacement_soh' below 1"
        )
    _check_used_replacement_price(cfg)
    check_calendar_model(cfg["calendar_model"], "calendar_model")
    check_cycle_model(cfg["cycle_model"], "cycle_model")
    cfg["battery_replacement_min_remaining_years"] = float(cfg["battery_replacement_min_remaining_years"])

    # Validated through breos.execution so App and Monte Carlo cannot disagree
    # about which names exist. "auto" is kept here and resolved once, in
    # resolve_app_config, so a community's shared settings keep the request.
    cfg["execution_backend"] = validate_requested_backend(cfg["execution_backend"])

    degradation_engine = str(cfg["degradation_engine"]).strip().lower()
    if degradation_engine not in DEGRADATION_ENGINES:
        raise ValueError(f"'degradation_engine' must be one of: {', '.join(DEGRADATION_ENGINES)}")
    cfg["degradation_engine"] = degradation_engine

    if degradation_engine == "native":
        check_resistance_fade_model(cfg["calendar_model"], bool(cfg["enable_resistance_fade"]))
    if degradation_engine == "blast":
        if cfg["battery_kwh"] <= 0:
            raise ValueError("'degradation_engine=blast' requires 'battery_kwh' > 0")
        if "montecarlo" in cfg:
            raise ValueError("'degradation_engine=blast' is not supported with Monte Carlo yet")
        if cfg["enable_resistance_fade"]:
            raise ValueError("'degradation_engine=blast' cannot be combined with 'enable_resistance_fade'")
        if cfg["blast_model"] not in ENABLED_BLAST_MODEL_KEYS:
            available = ", ".join(ENABLED_BLAST_MODEL_KEYS)
            raise ValueError(f"Unknown blast_model {cfg['blast_model']!r}. Available: {available}")
    elif cfg["blast_model"] is not None:
        raise ValueError("'blast_model' requires 'degradation_engine=blast'; native degradation remains the default")


# An AC-coupled battery's own inverter (ADR 0004 C2): "dc" refuses them all.
BATTERY_INVERTER_KEYS: tuple[str, ...] = (
    "battery_inverter_ac_rating_kw",
    "battery_inverter_kw_per_kwh",
    "battery_inverter_efficiency",
    "battery_inverter_lifetime_years",
)
BATTERY_INVERTER_COST_KEYS: tuple[str, ...] = ("battery_inverter_cost_per_kw", "battery_inverter_cost_fixed")


def _check_used_replacement_price(cfg: Mapping[str, Any]) -> None:
    """A used replacement needs a price of its own, and with a residual value one without an inverter in it."""
    if cfg["battery_replacement_soh"] == 1:
        return
    if cfg["battery_replacement_cost"] is None:
        raise ValueError(
            "'battery_replacement_soh' below 1 needs 'battery_replacement_cost', the price of that used battery"
        )
    if (
        (cfg["terminal_value"] or {}).get("basis", "none") != "none"
        and cfg["battery_coupling"] == "ac"
        and cfg["battery_inverter_lifetime_years"] is None
    ):
        raise ValueError(
            "a residual value with 'battery_replacement_soh' below 1 needs 'battery_inverter_lifetime_years' "
            "for an AC-coupled battery, so that 'battery_replacement_cost' prices the battery alone"
        )


def _refuse_dc_battery_inverter_keys(cfg: Mapping[str, Any]) -> None:
    """A DC-coupled battery has no inverter of its own, so its keys are refused before their values are checked."""
    if cfg["battery_coupling"] != "dc":
        return
    given = [key for key in BATTERY_INVERTER_KEYS if cfg[key] is not None]
    costs = cfg.get("costs")
    if isinstance(costs, Mapping):
        given += [f"costs.{key}" for key in BATTERY_INVERTER_COST_KEYS if key in costs]
    if given:
        raise ValueError(
            f"{', '.join(repr(key) for key in given)} describe an AC-coupled battery's own inverter; "
            "set battery_coupling = 'ac' or remove them"
        )


def _validate_battery_coupling(cfg: dict[str, Any]) -> None:
    """Validate the battery topology and an AC-coupled battery's inverter (ADR 0004 C2, C9).

    ``"dc"`` refuses the battery inverter keys and its price, so no setting
    is silently ignored; :func:`_refuse_dc_battery_inverter_keys` does that
    first, in :func:`validate_config`. ``"ac"`` with a battery needs one rating key and
    the efficiency; without a battery it takes them and needs neither, so a
    capacity sweep from 0 keeps one config. Its price is checked when the
    costs resolve, since a preset could carry it.
    """
    coupling = cfg["battery_coupling"]
    if cfg["battery_inverter_ac_rating_kw"] is not None and cfg["battery_inverter_kw_per_kwh"] is not None:
        raise ValueError(
            "'battery_inverter_ac_rating_kw' and 'battery_inverter_kw_per_kwh' both size the battery inverter; "
            "set one of them"
        )
    efficiency = cfg["battery_inverter_efficiency"]
    if coupling == "ac" and config_has_battery(cfg):
        if cfg["battery_inverter_ac_rating_kw"] is None and cfg["battery_inverter_kw_per_kwh"] is None:
            raise ValueError(
                "An AC-coupled battery needs its inverter's rating: set 'battery_inverter_ac_rating_kw' or "
                "'battery_inverter_kw_per_kwh'"
            )
        if efficiency is None:
            raise ValueError(
                "An AC-coupled battery needs 'battery_inverter_efficiency', from a source for the product; "
                "it has no default"
            )


def battery_inverter_ac_capacity_w(cfg: Mapping[str, Any]) -> float | None:
    """An AC-coupled battery's inverter rating in W, or None without one.

    ``battery_inverter_kw_per_kwh`` resolves against the nominal capacity, so
    the rating is fixed for the project (ADR 0004 C2).
    """
    if cfg["battery_coupling"] != "ac" or not config_has_battery(cfg):
        return None
    if cfg["battery_inverter_ac_rating_kw"] is not None:
        return float(cfg["battery_inverter_ac_rating_kw"]) * 1000
    return float(cfg["battery_inverter_kw_per_kwh"]) * float(cfg["battery_kwh"]) * 1000


def _is_int(value: Any) -> bool:
    """Return whether *value* is an integer, excluding booleans."""
    return isinstance(value, int) and not isinstance(value, bool)


# A finite number, returned as float.
_finite_real = number()


def resolve_location(cfg: dict[str, Any]) -> tuple[float, float, str, str | None]:
    """Resolve a location preset or custom coordinate dict."""
    loc = cfg["location"]
    if isinstance(loc, str):
        locations = load_config_json("locations.json")
        if loc not in locations:
            available = ", ".join(sorted(locations))
            near = difflib.get_close_matches(loc, sorted(locations), n=1, cutoff=0.6)
            hint = f" (did you mean '{near[0]}'?)" if near else ""
            raise ValueError(
                f"Unknown location '{loc}'{hint}. Available: {available}, or a [location] table with latitude, "
                "longitude and timezone"
            )
        loc_data = locations[loc]
        return loc_data["latitude"], loc_data["longitude"], loc_data["timezone"], loc
    return loc["latitude"], loc["longitude"], loc["timezone"], None


def resolve_orientation(cfg: dict[str, Any], lat: float) -> tuple[float, float, float]:
    """Return the top-level tilt, azimuth and tracker axis azimuth.

    An unset angle is derived from the latitude: the tilt by
    :func:`estimate_optimal_tilt`, both azimuths toward the equator. The PV
    arrays inherit the same values.
    """
    tilt = cfg["tilt"] if cfg["tilt"] is not None else estimate_optimal_tilt(lat)
    azimuth = cfg["azimuth"] if cfg["azimuth"] is not None else default_azimuth_fn(lat)
    axis_azimuth = cfg["axis_azimuth"] if cfg["axis_azimuth"] is not None else default_azimuth_fn(lat)
    return tilt, azimuth, axis_azimuth


def normalise_pv_arrays(
    arrays: list[dict[str, Any]] | None,
    cfg: dict[str, Any],
    *,
    tilt: float,
    azimuth: float,
    axis_azimuth: float,
) -> list[dict[str, Any]]:
    """Apply App-level PV defaults to each configured PV array.

    ``tilt``, ``azimuth`` and ``axis_azimuth`` are the top-level values from
    :func:`resolve_orientation`.
    """
    if not arrays:
        return []

    default_module = cfg["pv_module"] or default_module_key()

    # Tracker settings are inherited from the top level like module, tilt and
    # azimuth, before the PV model's own fallbacks for an array without them.
    tracker_defaults = {key: cfg[key] for key in ("tracking", *_TRACKER_GEOMETRY_KEYS)}
    tracker_defaults["axis_azimuth"] = axis_azimuth

    normalized: list[dict[str, Any]] = []
    for arr in arrays:
        array_tilt, array_azimuth, tracking = (arr.get(key) for key in ("tilt", "azimuth", "tracking"))
        entry = {
            "modules": int(arr["modules"]),
            "module": arr.get("module") or default_module,
            "tilt": float(tilt if array_tilt is None else array_tilt),
            "azimuth": float(azimuth if array_azimuth is None else array_azimuth),
            "tracking": tracker_defaults["tracking"] if tracking is None else tracking,
        }
        if entry["tracking"] != "fixed":
            for key in _TRACKER_GEOMETRY_KEYS:
                value = arr.get(key)
                value = tracker_defaults[key] if value is None else value
                if key != "dual_axis_layout" or value is not None:
                    entry[key] = value
        # A key set to None inherits the top-level value, as tilt does.
        for key in (*PER_ARRAY_MODEL_OPTION_KEYS, *_PV_ARRAY_MOUNTING_KEYS, "shading"):
            if arr.get(key) is not None:
                entry[key] = arr[key]
        if "age_years" in arr:
            entry["age_years"] = float(arr["age_years"])
        normalized.append(entry)
    return normalized


def _plain_shading(value: Mapping[str, Any]) -> dict[str, Any]:
    """A validated shading table as plain lists of floats, as the result echoes it."""
    table = ShadingTable.from_mapping(value)
    plain: dict[str, Any] = {
        "azimuth_deg": list(table.azimuth_deg),
        "elevation_deg": list(table.elevation_deg),
        "beam_shaded_fraction": [list(row) for row in table.beam_shaded_fraction],
    }
    if table.sky_view_factor_stated:
        plain["sky_view_factor"] = table.sky_view_factor
    return plain


def resolve_pv_system(
    cfg: dict[str, Any], *, tilt: float, azimuth: float, axis_azimuth: float
) -> tuple[list[dict[str, Any]], tuple[PVModuleParams, ...], str, PVModuleParams, int, float, float]:
    """Resolve PV module, array, and system sizing details.

    ``tilt``, ``azimuth`` and ``axis_azimuth`` are the top-level values from
    :func:`resolve_orientation`, which the arrays inherit.

    The module is returned twice: as its catalogue key and as its parameters.
    """
    pv_arrays = normalise_pv_arrays(cfg["pv_arrays"], cfg, tilt=tilt, azimuth=azimuth, axis_azimuth=axis_azimuth)
    array_modules = tuple(get_module(arr["module"]) for arr in pv_arrays)
    if pv_arrays:
        n_modules = sum(arr["modules"] for arr in pv_arrays)
        total_power_w = sum(arr["modules"] * module.Mpp for arr, module in zip(pv_arrays, array_modules, strict=True))
        avg_module_power_w = total_power_w / n_modules
        system_kwp = total_power_w / 1000
        module_name, pv_params = pv_arrays[0]["module"], array_modules[0]
    else:
        n_modules = cfg["n_modules"]
        module_name = default_module_key() if cfg["pv_module"] is None else cfg["pv_module"]
        pv_params = get_module(module_name)
        avg_module_power_w = pv_params.Mpp
        system_kwp = n_modules * pv_params.Mpp / 1000
    return pv_arrays, array_modules, module_name, pv_params, n_modules, avg_module_power_w, system_kwp


def validate_temperature_module_metadata(
    temperature_model: str,
    pv_arrays: list[dict[str, Any]],
    array_modules: tuple[PVModuleParams, ...],
    pv_params: PVModuleParams,
) -> None:
    """Validate any module metadata required by the selected thermal model.

    Array configurations may name different modules and thermal models, so SAM
    NOCT needs each array checked during App config resolution rather than
    failing after weather loading. The thermal kernel repeats this validation
    for direct solar calls.
    """
    if not pv_arrays:
        validate_temperature_inputs(
            normalise_model_name(temperature_model), pv_params.Module_Efficiency, pv_params.NOCT
        )
    for arr, module in zip(pv_arrays, array_modules, strict=True):
        model = normalise_model_name(arr.get("temperature_model", temperature_model))
        validate_temperature_inputs(model, module.Module_Efficiency, module.NOCT)


def check_cost_currency(
    currency: str,
    *,
    given: Iterable[str],
    preset: str | None = None,
    tariff: bool,
    battery: bool | None,
    coupling: str = "dc",
    where: str = "[costs]",
) -> None:
    """Refuse cost inputs that are not in the run's ``currency``.

    BREOS does not convert, and never relabels an amount: a cost preset must
    be in the run's currency, and in a run whose currency is not EUR every
    cost the run prices with whose :class:`~breos.economics.CostParams`
    default is a EUR amount must be given, in ``given`` (the cost keys set
    explicitly) or by a preset in that currency. Defaults of zero are zero in
    any currency and stay. ``tariff``, ``battery`` and ``coupling`` select the
    keys the run prices with (:func:`~breos.economics.default_amount_cost_keys`).

    Raises:
        ValueError: If the preset's currency differs, or a EUR default would be read.
    """
    supplied = set(given)
    if preset:
        costs_db = load_config_json("costs.json")
        if preset not in costs_db:
            raise ValueError(f"Unknown cost preset '{preset}'. Available: {', '.join(sorted(costs_db))}")
        preset_currency = str(costs_db[preset]["currency"])
        if preset_currency != currency:
            raise ValueError(
                f"cost_preset '{preset}' is priced in {preset_currency}, but the run is in {currency}. BREOS does "
                f"not convert currencies: remove cost_preset and give the costs in {currency} under {where}, or "
                f"choose a cost preset in {currency}."
            )
        supplied.update(costs_db[preset])
    if currency == DEFAULT_CURRENCY:
        return
    missing = [
        key
        for key in default_amount_cost_keys(tariff=tariff, battery=battery, coupling=coupling)
        if key not in supplied
    ]
    if missing:
        raise ValueError(
            f"The run is in {currency}, but {', '.join(missing)} would come from the built-in "
            f"{DEFAULT_CURRENCY} defaults. BREOS does not convert currencies: set them in {currency} under {where}."
        )


def resolve_costs(cfg: dict[str, Any]) -> CostParams:
    """Build CostParams from packaged presets, overrides, and financial defaults.

    Preset keys override the :class:`CostParams` dataclass defaults; a key
    missing from a preset falls back to the same default used when no
    preset is configured, so the two paths cannot diverge.
    """
    params: dict[str, Any] = {}

    if cfg.get("cost_preset"):
        costs_db = load_config_json("costs.json")
        preset_key = cfg["cost_preset"]
        if preset_key not in costs_db:
            available = ", ".join(sorted(costs_db))
            raise ValueError(f"Unknown cost preset '{preset_key}'. Available: {available}")
        preset = costs_db[preset_key]
        for config_key, param_key in COST_CONFIG_KEY_TO_PARAM.items():
            if config_key in preset:
                params[param_key] = preset[config_key]

    # Explicit values are the final layer: user overrides > named preset >
    # CostParams defaults. Validation has already guaranteed this is a known,
    # finite, non-negative table.
    for config_key, value in cfg.get("costs", {}).items():
        params[COST_CONFIG_KEY_TO_PARAM[config_key]] = value

    if cfg["inverter_loading_ratio"] is not None:
        params["dc_ac_ratio"] = cfg["inverter_loading_ratio"]
    params["inflation_rate"] = cfg["inflation_rate"]
    params["sell_price_inflation"] = cfg["sell_price_inflation"]
    params["discount_rate"] = cfg["discount_rate"]
    params["pv_degradation_rate"] = cfg["pv_degradation_rate"]

    return CostParams(**split_size_prices(params))


def _priced_for_system(
    cost_params: CostParams,
    n_modules: int,
    module_power_w: float,
    battery_kwh: float,
    inverter_w: float | None,
    battery_inverter_w: float | None,
) -> dict[str, Any]:
    """The fields of :class:`ResolvedAppConfig` that hold the prices of this system."""
    priced, record = price_for_system(
        cost_params,
        n_modules=n_modules,
        module_power_w=module_power_w,
        battery_capacity_wh=battery_kwh * 1000,
        inverter_ac_capacity_w=inverter_w,
        battery_inverter_ac_capacity_w=battery_inverter_w,
    )
    return {"cost_params": priced, "size_prices": record or None}


def resolve_emissions(cfg: dict[str, Any]) -> EmissionsParams | None:
    """Resolve optional emissions preset."""
    if not cfg["emissions_country"]:
        if cfg["export_emissions_factor_gco2_kwh"] is not None:
            raise ValueError(
                "'export_emissions_factor_gco2_kwh' needs 'emissions_country', which turns emissions on; "
                "set it or drop the export factor"
            )
        return None

    emissions_db = load_config_json("emissions.json")
    key = cfg["emissions_country"]
    if key not in emissions_db:
        available = ", ".join(sorted(emissions_db))
        raise ValueError(f"Unknown emissions country '{key}'. Available: {available}")
    params = dict(emissions_db[key])
    if cfg["export_emissions_factor_gco2_kwh"] is not None:
        params["export_displacement_carbon_intensity_gco2_kwh"] = cfg["export_emissions_factor_gco2_kwh"]
    return EmissionsParams(**params)


def inverter_lifetime_arguments(cfg: Mapping[str, Any], electrical: ElectricalSetup | None) -> dict[str, Any]:
    """The inverter lives as :func:`~breos.economics.value_year_rows` takes them (ADR 0003 E15).

    Each of ``[[inverters]]`` pays its share of the inverter cost by AC rating
    and has its own ``lifetime_years``, else ``inverter_lifetime_years``.
    """
    lifetime: Any = cfg.get("inverter_lifetime_years", DEFAULT_INVERTER_LIFETIME_YEARS)
    if electrical is not None:
        total = sum(inverter.nominal_power_w for inverter in electrical.inverters)
        lifetime = [
            (i.nominal_power_w / total, lifetime if i.lifetime_years is None else i.lifetime_years)
            for i in electrical.inverters
        ]
    return {
        "inverter_lifetime_years": lifetime,
        "battery_inverter_lifetime_years": cfg.get("battery_inverter_lifetime_years"),
    }


def build_costs_dict(cfg: dict[str, Any], resolved: ResolvedAppConfig) -> dict[str, float]:
    """Build the cost-analysis input dictionary for the resolved system.

    A replacement is priced at the storage cost per kWh of the configured
    capacity, plus an AC-coupled battery's inverter (ADR 0003 E4), the price
    the optimizer uses too, unless ``battery_replacement_cost`` states the
    price of one (ADR 0004 C9).
    """
    costs = calculate_costs(
        n_modules=cfg["n_modules"],
        module_power_w=resolved.avg_module_power_w,
        battery_capacity_wh=cfg["battery_kwh"] * 1000,
        cost_params=resolved.cost_params,
        # The rating that clips production is the one CAPEX prices (#181).
        inverter_ac_capacity_w=resolved.inverter_ac_capacity_w,
        replacement_cost_each=cfg.get("battery_replacement_cost"),
        battery_coupling=cfg.get("battery_coupling", "dc"),
        battery_inverter_ac_capacity_w=resolved.battery_inverter_ac_capacity_w,
        battery_inverter_own_life=cfg.get("battery_inverter_lifetime_years") is not None,
        n_inverters=1 if resolved.electrical is None else len(resolved.electrical.inverters),
    )

    if resolved.vehicle is not None:
        costs["vehicle_charger_cost"] = float(resolved.vehicle.charger_cost or 0.0)
        costs["total_initial_cost"] += costs["vehicle_charger_cost"]
        if resolved.vehicle.mode == "v2g":
            costs["vehicle_v2g_cost"] = float(resolved.vehicle.v2g_cost or 0.0)
            costs["total_initial_cost"] += costs["vehicle_v2g_cost"]
    return costs


def support_and_loan(cfg: Mapping[str, Any]) -> tuple[list[Support], Loan | None]:
    """The support and the loan of a validated config."""
    from breos.financing import Loan, Support

    return [Support(**table) for table in cfg["support"] or ()], None if cfg["loan"] is None else Loan(**cfg["loan"])


def _resolve_tariff_changes(
    resolved: ResolvedAppConfig, read: Mapping[str, PriceSeries] | None = None
) -> tuple[TariffChange, ...]:
    """Check and build the [[tariff_change]] tables of a config that is otherwise resolved."""
    cfg = resolved.cfg
    if not cfg["tariff_change"]:
        return ()
    if resolved.tariff is None:
        raise ValueError("'tariff_change' needs a [tariff], the one the project starts with")
    unsupported = {
        "a [period] window": resolved.period is not None,
        "[vehicle]": resolved.vehicle is not None,
        "[export].prices": resolved.export is not None and bool(resolved.export.prices),
    }
    for name, used in unsupported.items():
        if used:
            raise ValueError(f"'tariff_change' is not supported with {name}")
    controlled = resolved.smart_charging is not None and resolved.smart_charging.mode != "disabled"
    changes: list[TariffChange] = []
    for position, entry in enumerate(cfg["tariff_change"], start=1):
        where = f"tariff_change {position}"
        year = entry["from_year"]
        if year > cfg["projection_years"]:
            raise ValueError(f"'{where}': from_year {year} is after the project of {cfg['projection_years']} years")
        if changes and year <= changes[-1].from_year:
            raise ValueError(f"'{where}': from_year must be later than that of the change before it")
        try:
            spec = resolve_tariff_spec({**cfg, "tariff": entry["tariff"]}, resolved.timezone, read)
            assert spec is not None
            run_currency(resolved.currency, spec.prices.currency)
            given = entry.get("smart_charging")
            if given is None and controlled:
                raise ValueError(
                    "the run uses smart charging, so say how the battery runs on the new tariff: give "
                    'smart_charging, with mode = "disabled" for self-consumption only'
                )
            control = resolve_smart_charging_spec({**cfg, "smart_charging": given}, spec)
            if resolved.electrical is not None:
                _check_charging_inverters({**cfg, "smart_charging": given}, resolved.electrical)
            if control is not None and control.export_periods:
                raise ValueError("smart_charging.export_periods is not supported")
        except (ValueError, TypeError) as error:
            raise type(error)(f"'{where}': {error}") from error
        if control is not None and control.mode == "disabled":
            control = None
        changes.append(TariffChange(year, spec, control))
        controlled = control is not None
    modes = [resolved.smart_charging, *(change.smart_charging for change in changes)]
    if any(control is not None and control.mode in PLANNER_MODES for control in modes):
        raise ValueError("'tariff_change' is not supported with smart_charging.mode = 'daily_persistence'")
    return tuple(changes)


def _completed(
    resolved: ResolvedAppConfig, read: Mapping[str, PriceSeries] | None = None, horizon: int | None = None
) -> ResolvedAppConfig:
    """``resolved`` with its tariff changes, once its support and loan are known to fit the investment.

    ``horizon`` is the number of project years, ``projection_years`` when it is None.
    """
    resolved = replace(resolved, tariff_changes=_resolve_tariff_changes(resolved, read))
    support, loan = support_and_loan(resolved.cfg)
    if support or loan is not None:
        from breos.financing import owner_payments

        # A [period] window has no lifetime to pay in, but the same investment.
        if resolved.period is not None:
            horizon = max([1, *(year for scheme in support for year in scheme.paid_in_years)])
        elif horizon is None:
            horizon = resolved.cfg["projection_years"]
        assert horizon is not None
        owner_payments(build_costs_dict(resolved.cfg, resolved)["total_initial_cost"], horizon, support, loan)
    return resolved


def resolve_period(cfg: dict[str, Any], timezone: str) -> SimulationPeriod | None:
    """The simulated window of a validated config, or None for the whole calendar year."""
    period = cfg.get("period")
    if period is None:
        return None
    return SimulationPeriod(
        start=date.fromisoformat(period["start"]), end=date.fromisoformat(period["end"]), timezone=timezone
    )


def _normalise_config_values(cfg: dict[str, Any]) -> dict[str, Any]:
    """Apply registry-owned value normalizers to config files and API input."""
    for key, field in APP_CONFIG_FIELDS.items():
        if field.normalizer is not None and key in cfg:
            cfg[key] = field.normalizer(cfg[key])
    return cfg


# Keys that set the same thing, so one config layer may set only one of them.
EXCLUSIVE_ALTERNATIVES: Mapping[str, str] = {
    key: field.exclusive_with for key, field in APP_CONFIG_FIELDS.items() if field.exclusive_with is not None
}


def override_config(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """``base`` without the alternatives of the keys ``overrides`` sets, so the override replaces them.

    Setting ``inverter_ac_rating_kw`` over a file that sets
    ``inverter_loading_ratio`` replaces the ratio, as any flag replaces the
    file's value. Both set in one layer still raise when the config resolves.
    The weather keys work the same way: a local file replaces a provider and
    its year, NASA POWER replaces a local file, and PVGIS a NASA POWER year.
    """
    dropped = {EXCLUSIVE_ALTERNATIVES[key] for key in overrides if key in EXCLUSIVE_ALTERNATIVES}
    if overrides.get("weather_file") is not None or overrides.get("weather_source") is not None:
        dropped |= {"weather_provider", "weather_year"}
    if overrides.get("weather_provider") == "nasa-power":
        dropped |= {"weather_file", "weather_source"}
    elif overrides.get("weather_provider") == "pvgis":
        dropped.add("weather_year")
    return {key: value for key, value in base.items() if key not in dropped or key in overrides}


def _check_one_inverter_sizing(config: Mapping[str, Any]) -> None:
    """``inverter_ac_rating_kw`` and ``inverter_loading_ratio`` size the same inverter; allow one."""
    if config.get("inverter_ac_rating_kw") is not None and config.get("inverter_loading_ratio") is not None:
        raise ValueError("'inverter_ac_rating_kw' and 'inverter_loading_ratio' both size the inverter; set one of them")


def _resolve_power_limit_c_rate(cfg: dict[str, Any]) -> None:
    """Write the C-rate limit the battery runs with, so the result records it and replays it.

    Unset, a DC-coupled battery without an absolute limit gets the default
    rating; "inf" (JSON has no infinity) becomes ``math.inf``.
    """
    rate = cfg["battery_power_limit_c_rate"]
    if isinstance(rate, str):
        cfg["battery_power_limit_c_rate"] = math.inf
        return
    if rate is not None:
        rate = float(rate)
        cfg["battery_power_limit_c_rate"] = rate
    if cfg["battery_kwh"]:
        cfg["battery_power_limit_c_rate"] = default_power_limit_c_rate(
            rate, cfg["battery_coupling"], cfg["battery_max_charge_power_w"], cfg["battery_max_discharge_power_w"]
        )


# Real timezones sit up to about 3 hours from the solar time of their
# longitude (western China); past this margin the zone or the longitude is
# likely wrong.
_TIMEZONE_SOLAR_MARGIN_HOURS = 3.5


def warn_timezone_far_from_longitude(longitude: float, timezone: str) -> None:
    """Warn when ``timezone``'s UTC offset is far from the solar time at ``longitude``."""
    zone = ZoneInfo(timezone)
    solar = longitude / 15.0
    # Winter and summer offsets, so daylight saving time never counts as a gap.
    offsets = [
        (datetime(2025, month, 1, 12, tzinfo=zone).utcoffset() or timedelta()).total_seconds() / 3600
        for month in (1, 7)
    ]
    gap, offset = min((abs((offset - solar + 12.0) % 24.0 - 12.0), offset) for offset in offsets)
    if gap > _TIMEZONE_SOLAR_MARGIN_HOURS:
        warn_caller(
            f"Timezone '{timezone}' (UTC{offset:+g}) is {gap:.1f} hours from the solar time at longitude "
            f"{longitude:g} (UTC{solar:+.1f}). Check location.timezone and the sign of location.longitude.",
        )


def _warn_unused_dual_axis_layout(cfg: dict[str, Any], pv_arrays: list[dict[str, Any]]) -> None:
    """Warn about each ``dual_axis_layout`` that no dual-axis array uses."""
    tracking = [arr["tracking"] for arr in pv_arrays] or [cfg["tracking"]]
    unused = [
        f"'pv_arrays[{i}].dual_axis_layout'"
        for i, arr in enumerate(cfg["pv_arrays"] or [])
        if arr.get("dual_axis_layout") is not None and tracking[i] != "dual_axis"
    ]
    if cfg["dual_axis_layout"] is not None and "dual_axis" not in tracking:
        unused.insert(0, "'dual_axis_layout'")
    for name in unused:
        warn_caller(f'{name} has no effect: it needs tracking = "dual_axis"')


def resolve_app_config(config: dict[str, Any], *, horizon: int | None = None) -> ResolvedAppConfig:
    """Merge, validate, and resolve App configuration.

    ``horizon`` is the number of project years that support may be paid in, for
    a study that does not run ``projection_years``.
    """
    module_catalogue = catalogue_snapshot()
    normalized = normalize_config_keys(config)
    _check_one_inverter_sizing(normalized)
    _check_electrical_sizing(normalized)
    cfg = merge_defaults(normalized)
    if cfg["inverter_ac_rating_kw"] is not None or cfg["inverters"] is not None:
        # An absolute rating replaces the ratio, so the ratio is reported unset.
        cfg["inverter_loading_ratio"] = None
    _normalise_config_values(cfg)
    specs = validate_config(cfg)
    _resolve_power_limit_c_rate(cfg)
    # Resolved once, before anything runs: every later reader of cfg sees
    # "python" or "numba", and the request is kept for the provenance.
    requested_execution_backend = cfg["execution_backend"]
    cfg["execution_backend"] = resolve_execution_backend(requested_execution_backend)
    tariff = specs.tariff
    if cfg.get("pv_arrays"):
        # The result echoes the tables as plain floats, whatever numbers they came as.
        cfg["pv_arrays"] = [
            {**arr, "shading": _plain_shading(arr["shading"])} if "shading" in arr else arr for arr in cfg["pv_arrays"]
        ]

    lat, lon, timezone, loc_key = resolve_location(cfg)
    warn_timezone_far_from_longitude(lon, timezone)
    tilt, azimuth, axis_azimuth = resolve_orientation(cfg, lat)
    pv_arrays, array_modules, pv_module_key, pv_params, n_modules, avg_module_power_w, system_kwp = resolve_pv_system(
        cfg, tilt=tilt, azimuth=azimuth, axis_azimuth=axis_azimuth
    )
    _warn_unused_dual_axis_layout(cfg, pv_arrays)
    validate_temperature_module_metadata(cfg["temperature_model"], pv_arrays, array_modules, pv_params)
    tracking = cfg["tracking"]

    cfg["n_modules"] = n_modules
    cost_params = resolve_costs(cfg)
    battery_inverter_w = battery_inverter_ac_capacity_w(cfg)
    _check_battery_inverter_cost(cost_params, battery_inverter_w)
    electrical = _resolve_electrical(cfg, pv_arrays, array_modules, pv_params, n_modules)
    if electrical is not None and any(string.module_shading is not None for string in electrical.strings):
        # The result echoes each module's tables as plain floats.
        cfg["pv_strings"] = [
            {**entry, "module_shading": string.module_shading.as_config()}
            if string.module_shading is not None
            else entry
            for entry, string in zip(cfg["pv_strings"], electrical.strings, strict=True)
        ]
    if electrical is not None and electrical.dc_wiring is not None:
        overrides = cfg["pv_loss_overrides"] or {}
        if "wiring" not in overrides:
            # The cables model the DC wiring. A stated wiring loss stays, as the
            # AC side's until AC cables are modelled.
            cfg["pv_loss_overrides"] = {**overrides, "wiring": 0.0}
    if any("shading" in arr for arr in pv_arrays) or _module_shaded_arrays(cfg):
        overrides = cfg["pv_loss_overrides"] or {}
        if "shading" not in overrides:
            # The tables model the near shading. A stated flat loss stays, on
            # top of them, for whatever they leave out.
            cfg["pv_loss_overrides"] = {**overrides, "shading": 0.0}
    if electrical is not None:
        cfg["inverter_ac_rating_kw"] = sum(inverter.nominal_power_w for inverter in electrical.inverters) / 1000
        stated_efficiency = _nameplate_efficiency(electrical.inverters)
        if stated_efficiency is not None:
            cfg["inverter_efficiency"] = stated_efficiency
    ac_capacity_w: float | None
    if cfg["inverter_ac_rating_kw"] is not None:
        ac_capacity_w = float(cfg["inverter_ac_rating_kw"]) * 1000
        # The ratio the rating implies, so CostParams does not keep a stale one.
        cost_params = replace(cost_params, dc_ac_ratio=n_modules * avg_module_power_w / ac_capacity_w)
    else:
        ac_capacity_w = inverter_ac_capacity_w(n_modules * avg_module_power_w, cfg["inverter_loading_ratio"])

    ac_cable = (
        None if cfg["ac_cable"] is None else _built(AcCable, AC_CABLE_TABLE.validate(cfg["ac_cable"]), "ac_cable")
    )
    cable_key = "ac_cable"
    if electrical is not None and any(inverter.ac_cable is not None for inverter in electrical.inverters):
        if len(electrical.inverters) == 1:
            # One inverter has one cable to the meter, given in either place.
            if ac_cable is not None:
                raise ValueError("Give the inverter's AC cable as '[ac_cable]' or 'inverters[0].ac_cable', not both")
            own = electrical.inverters[0].ac_cable
            assert own is not None
            cable_key = "inverters[0].ac_cable"
            ac_cable = _built(AcCable, dict(own), cable_key)
        elif electrical.fidelity != "string":
            raise ValueError(
                "An inverter's own 'ac_cable' with several inverters needs electrical_fidelity = 'string', which "
                "converts each inverter on its own"
            )
        else:
            for i, inverter in enumerate(electrical.inverters):
                if inverter.ac_cable is not None:
                    _check_ac_cable_loss(
                        AcCable(**dict(inverter.ac_cable)), float(inverter.nominal_power_w), f"inverters[{i}].ac_cable"
                    )
    if ac_cable is not None:
        _check_ac_cable_loss(ac_cable, ac_capacity_w, cable_key)
    return _completed(
        ResolvedAppConfig(
            cfg=cfg,
            lat=lat,
            lon=lon,
            timezone=timezone,
            loc_key=loc_key,
            pv_arrays=pv_arrays,
            pv_array_modules=array_modules,
            pv_params=pv_params,
            pv_module_key=pv_module_key,
            avg_module_power_w=avg_module_power_w,
            system_kwp=system_kwp,
            tilt=tilt,
            azimuth=azimuth,
            tracking=tracking,
            axis_azimuth=axis_azimuth,
            inverter_ac_capacity_w=ac_capacity_w,
            tariff=tariff,
            smart_charging=specs.smart_charging,
            vehicle=specs.vehicle,
            export=specs.export,
            **_priced_for_system(
                cost_params, n_modules, avg_module_power_w, cfg["battery_kwh"], ac_capacity_w, battery_inverter_w
            ),
            emissions_params=resolve_emissions(cfg),
            period=resolve_period(cfg, timezone),
            reference_tariff=specs.reference_tariff,
            currency=specs.currency,
            requested_execution_backend=requested_execution_backend,
            electrical=electrical,
            ac_cable=ac_cable,
            inverter_conversion=_inverter_conversion(electrical, ac_cable, array_modules or (pv_params,)),
            module_catalogue=module_catalogue,
            battery_inverter_ac_capacity_w=battery_inverter_w,
            tariff_options=specs.tariff_options,
        ),
        horizon=horizon,
    )


def _check_battery_inverter_cost(cost_params: CostParams, battery_inverter_w: float | None) -> None:
    if battery_inverter_w is not None and cost_params.battery_inverter_cost_per_kw is None:
        raise ValueError(
            "An AC-coupled battery needs '[costs] battery_inverter_cost_per_kw', the price of its own inverter per "
            "kW; BREOS has no default for it. Set 0 if another price already includes the inverter"
        )


def resolve_app_revaluation(
    original: ResolvedAppConfig, config: dict[str, Any], price_keys: Sequence[str]
) -> ResolvedAppConfig:
    """Apply merged price inputs to the original equipment and validate tariff dependencies."""
    cfg = dict(original.cfg)
    for key in price_keys:
        field = APP_CONFIG_FIELDS[key]
        if key not in config or (config[key] is None and not field.has_default):
            # A table the changes removed falls back to its default.
            if field.has_default:
                cfg[key] = field.default
            else:
                cfg.pop(key, None)
            continue
        value = config[key]
        cfg[key] = field.normalizer(value) if field.normalizer is not None else value
    _refuse_dc_battery_inverter_keys(cfg)
    for key in price_keys:
        check = APP_CONFIG_FIELDS[key].check
        if check is not None and key in config:
            check(cfg[key], key)
    # The prices this run was simulated on, even if their file has changed since.
    tariffs = (original.tariff, *(change.tariff for change in original.tariff_changes))
    read = {spec.price_series.path: spec.price_series for spec in tariffs if spec and spec.price_series}
    tariff, reference_tariff, currency, options = _validate_pricing(cfg, original.timezone, read)
    _check_used_replacement_price(cfg)
    smart_charging, vehicle, export = resolve_tariff_controls(cfg, tariff)
    cost_params = replace(resolve_costs(cfg), dc_ac_ratio=original.cost_params.dc_ac_ratio)
    _check_battery_inverter_cost(cost_params, original.battery_inverter_ac_capacity_w)
    return _completed(
        replace(
            original,
            cfg=cfg,
            tariff=tariff,
            reference_tariff=reference_tariff,
            currency=currency,
            smart_charging=smart_charging,
            vehicle=vehicle,
            export=export,
            **_priced_for_system(
                cost_params,
                cfg["n_modules"],
                original.avg_module_power_w,
                cfg["battery_kwh"],
                original.inverter_ac_capacity_w,
                original.battery_inverter_ac_capacity_w,
            ),
            tariff_options=options,
        ),
        read,
    )


def _check_ac_cable_loss(cable: AcCable, rated_w: float | None, where: str) -> None:
    """Refuse a cable that loses more than half of the inverters' rated AC power.

    Past that point more power into the cable delivers less, so one delivered
    power has two possible losses.
    """
    if cable.loss_pct_at(rated_w or 0.0) > 50.0:
        raise ValueError(
            f"'{where}' would lose more than half of the {(rated_w or 0.0) / 1000:g} kW rated AC power. "
            "Check its length_m, cross_section_mm2, phases and voltage_v"
        )


def _inverter_conversion(
    electrical: ElectricalSetup | None,
    ac_cable: AcCable | None,
    modules: tuple[PVModuleParams, ...],
) -> InverterConversion | None:
    """The efficiency curve, AC cable and night consumption the dispatch runs, or None for none of them.

    Aggregate energy reads the curve at its middle row, the nominal voltage of
    a three-row curve. String-level energy reads it at the strings' STC
    maximum power voltage, weighted by their STC power; that row stands for
    the steps without PV, and each step with PV reads its own operating
    voltage (:func:`breos.app_inputs.build_inverter_curve_row`). The night
    consumption is every inverter's that states one.

    String-level energy with several inverters converts each on its own
    (:func:`breos.app_inputs.build_inverter_units`), so there is no single
    conversion: None.
    """
    inverters = electrical.inverters if electrical is not None else ()
    if len(inverters) > 1 and electrical is not None and electrical.fidelity == "string":
        return None
    if len(inverters) > 1 and any(i.efficiency_curve or i.temperature_derating for i in inverters):
        raise ValueError(
            "An inverter efficiency_curve or temperature_derating with several inverters needs "
            f"electrical_fidelity = 'string'; {len(inverters)} are configured"
        )
    curve = inverters[0].efficiency_curve if inverters else None
    stated = [i.night_consumption_w for i in inverters if i.night_consumption_w is not None]
    night = sum(stated) if stated else None
    if curve is None and ac_cable is None and night is None:
        return None
    voltage = None
    if curve is not None and electrical is not None and electrical.fidelity == "string":
        weighted = [
            (s.modules * s.parallel * modules[s.array].Mpp, s.modules * modules[s.array].Vmp)
            for s in electrical.strings
            if s.array < len(modules)
        ]
        power = sum(p for p, _ in weighted)
        voltage = sum(p * v for p, v in weighted) / power if power > 0 else None
    return InverterConversion.build(curve, voltage_v=voltage, ac_cable=ac_cable, night_consumption_w=night)


def _check_module_shading(
    cfg: Mapping[str, Any], strings: Sequence[PVString], arrays: Sequence[tuple[PVModuleParams, int]]
) -> tuple[PVString, ...]:
    """The strings with their module shading bound to their array's module; refuse shading string energy cannot run.

    Each string's tables take its module's bypass diodes
    (:meth:`~breos.pv.shading.ModuleShading.for_module`).
    """
    shaded = [string.module_shading is not None for string in strings]
    if not any(shaded):
        return tuple(strings)
    n_arrays = len(cfg["pv_arrays"] or [])
    bound = []
    for i, string in enumerate(strings):
        if string.module_shading is not None and string.array < len(arrays):
            module = arrays[string.array][0]
            try:
                shading = string.module_shading.for_module(module.bypass_diodes, module.cell_strings_in_parallel)
            except ValueError as error:
                raise ValueError(f"'pv_strings[{i}].module_shading': {error}") from None
            problem = shading.inconsistency(module.N_Cells)
            if problem:
                raise ValueError(f"'pv_strings[{i}].module_shading': {problem}")
            string = replace(string, module_shading=shading)
        bound.append(string)
    first = shaded.index(True)
    if cfg["electrical_fidelity"] != "string":
        raise ValueError(f"'pv_strings[{first}].module_shading' needs electrical_fidelity = 'string'")
    if not n_arrays:
        raise ValueError(f"'pv_strings[{first}].module_shading' needs 'pv_arrays'")
    for array in sorted({string.array for string in strings}):
        members = [i for i, string in enumerate(strings) if string.array == array]
        flags = [shaded[i] for i in members]
        if any(flags) and not all(flags):
            raise ValueError(
                f"'pv_strings[{members[flags.index(False)]}]' has no module_shading, but another string of "
                f"array {array} does. Give every string of an array module_shading, or none"
            )
    return tuple(bound)


# The DC/AC ratio range outside which the electrical check warns, per inverter.
DC_AC_RATIO_RANGE = (0.8, 1.6)


def _resolve_electrical(
    cfg: Mapping[str, Any],
    pv_arrays: list[dict[str, Any]],
    array_modules: tuple[PVModuleParams, ...],
    pv_params: PVModuleParams,
    n_modules: int,
) -> ElectricalSetup | None:
    """Check the configured string topology against the resolved arrays, or None without one."""
    inputs = _electrical_inputs(cfg)
    if inputs is None:
        return None
    inverters, strings, environment = inputs
    arrays = [(module, arr["modules"]) for arr, module in zip(pv_arrays, array_modules, strict=True)]
    if not arrays:
        arrays = [(pv_params, n_modules)]
    mountings = [
        _built(ArrayMounting, {key: arr[key] for key in _PV_ARRAY_MOUNTING_KEYS if key in arr}, f"pv_arrays[{i}]")
        for i, arr in enumerate(pv_arrays)
    ] or None
    cabled = [string.has_cable for string in strings]
    if any(cabled) and not all(cabled):
        raise ValueError(
            "Give every 'pv_strings' entry cable_length_m and cable_cross_section_mm2, or none: the cables "
            "replace the flat 'wiring' loss for the whole system"
        )
    strings = _check_module_shading(cfg, strings, arrays)
    setup = ElectricalSetup(
        inverters,
        strings,
        environment,
        check_topology(
            arrays, inverters, strings, environment, dc_ac_ratio_range=DC_AC_RATIO_RANGE, mountings=mountings
        ),
        fidelity=cfg["electrical_fidelity"],
        dc_wiring=cable_summary(arrays, strings, environment),
    )
    if setup.fidelity == "string":
        problems = string_model_problems(setup)
        if len(inverters) > 1 and config_has_battery(cfg) and cfg["battery_coupling"] != "ac":
            problems.append(
                f"a battery beside {len(inverters)} inverters must be AC-coupled (battery_coupling = 'ac'); a "
                "DC-coupled battery sits behind one hybrid inverter"
            )
        smart_charging = cfg.get("smart_charging") or {}
        # The mode is not yet normalised here; "DAILY_PERSISTENCE" is the same mode.
        mode = str(smart_charging.get("mode")).strip().lower()
        if len(inverters) > 1 and config_has_battery(cfg) and mode in PLANNER_MODES:
            # The planner converts one forecast through one PV inverter (ADR 0004 M7).
            problems.append(
                f"smart_charging.mode = '{smart_charging['mode']}' plans with one PV inverter, not "
                f"{len(inverters)}; use mode = 'fixed_target' or 'discharge_only'"
            )
        if problems:
            raise ValueError("electrical_fidelity = 'string' cannot run: " + "; ".join(problems))
    _check_charging_inverters(cfg, setup)
    return setup


def _check_charging_inverters(cfg: Mapping[str, Any], setup: ElectricalSetup) -> None:
    """Refuse what an inverter with ``charges_battery = false`` cannot run (ADR 0004 C15)."""
    flags = [inverter.charges_battery for inverter in setup.inverters]
    if all(flags) or not config_has_battery(cfg):
        return
    if cfg["battery_coupling"] != "ac":
        raise ValueError(
            "An inverter with charges_battery = false needs an AC-coupled battery (battery_coupling = 'ac'); a "
            "DC-coupled battery charges from its hybrid inverter's PV"
        )
    if any(flags) and setup.fidelity != "string":
        raise ValueError(
            "Inverters that differ in charges_battery need electrical_fidelity = 'string', which converts each "
            "inverter on its own"
        )
    smart_charging = cfg.get("smart_charging") or {}
    mode = str(smart_charging.get("mode", "greedy")).strip().lower()
    if mode in PLANNER_MODES:
        raise ValueError(
            f"smart_charging.mode = '{smart_charging['mode']}' plans with every inverter's PV; with "
            "charges_battery = false use mode = 'fixed_target'"
        )
    connected = {string.inverter for string in setup.strings}
    charging = any(flag and i in connected for i, flag in enumerate(flags))
    target = smart_charging.get("target_usable_fraction")
    charges = (
        any(level > 0 for level in target) if isinstance(target, (list, tuple)) else target is not None and target > 0
    )
    if not charging and not (mode == "fixed_target" and charges):
        raise ValueError(
            "No connected inverter has charges_battery = true. Enable one, or configure grid charging with a "
            "positive target."
        )

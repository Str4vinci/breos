"""The optimization config: its nested tables, their defaults, and one resolver (#181, #162).

:func:`breos.optimization.optimize_system_multi_objective` and
:func:`breos.optimization.evaluate_projected_design` take a nested config
(``[location]``, ``[pv]``, ``[battery]``, ``[costs]``, ``[financials]``,
``[constraints]``, ...), not the flat App config. :func:`resolve_optimization_config`
checks it once, before any candidate is scored: every table allows a fixed set
of keys, so a misspelt or unsupported key raises instead of being ignored,
and every default the optimizer applies is filled in here, by name, rather
than inside the code that reads it. The values a key shares with the App
(the tariff, reference-tariff, export and smart-charging tables, the cost keys, the indoor model, the
projection horizon, PV degradation, inverter efficiency and the default
module) are checked and defaulted the way the App does.
"""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import fields
from numbers import Real
from typing import Any, Mapping

from breos.app_config import (
    _PV_CHECKS,
    _TRACKER_GEOMETRY_KEYS,
    APP_CONFIG_FIELDS,
    BATTERY_HISTORY_TABLE,
    BATTERY_INVERTER_COST_KEYS,
    COSTS_TABLE,
    DEFAULTS,
    EXPORT_TABLE,
    EXPORT_TAX_TABLE,
    INDOOR_MODEL_TABLE,
    LOAN_TABLE,
    REFERENCE_TARIFF_TABLE,
    SMART_CHARGING_TABLE,
    SUPPORT_TABLE,
    TARIFF_TABLE,
    TERMINAL_VALUE_TABLE,
    check_calendar_model,
    check_cost_currency,
    check_cycle_model,
    check_replacement_delay,
    default_module_key,
    smart_charging_table,
)
from breos.config_schema import (
    TableSpec,
    anything,
    boolean,
    choice,
    integer,
    list_of,
    number,
    optional,
    table,
    text,
)
from breos.constants import (
    BATTERY_COUPLINGS,
    DEFAULT_EOL_PERCENTAGE,
    DEFAULT_REPLACEMENT_MIN_REMAINING_YEARS,
    DEGRADATION_ENGINES,
    REPLACEMENT_DECISIONS,
    RESOLUTIONS,
    SKIPPED_REPLACEMENT_ACTIONS,
)
from breos.degradation.native import check_resistance_fade_model
from breos.economics import (
    DEFAULT_DISCOUNT_RATE,
    DEFAULT_INFLATION_RATE,
    NEVER_REPLACED,
    PANEL_WP_REMOVED,
    _is_calculated_price,
)
from breos.emissions import EmissionsParams
from breos.pv.decomposition import DECOMPOSITION_MODELS
from breos.pv.model_options import PV_MODEL_CONFIG_KEYS
from breos.smart_charging import PLANNER_MODES
from breos.solar import default_azimuth
from breos.tariffs import DEFAULT_CURRENCY, check_currency, run_currency
from breos.utils import warn_caller
from breos.weather import BATTERY_LOCATIONS, IRRADIANCE_RESAMPLING_POLICIES, check_battery_location

# Search defaults. They apply when [constraints] leaves a key out, and the
# resolved values are recorded in the optimizer's provenance.
DEFAULT_BUDGET = 10000.0
DEFAULT_MAX_AREA_M2 = 20.0
DEFAULT_MAX_MODULES = 60
DEFAULT_MAX_BATTERY_KWH = 30.0
DEFAULT_MIN_TILT_DEG = 10.0
DEFAULT_MAX_TILT_DEG = 90.0
DEFAULT_TILT_MARGIN_DEG = 15.0
# The search's tilt and azimuth grid, in degrees.
ORIENTATION_STEP_DEG = 5.0
DEFAULT_TIMEZONE = "UTC"
DEFAULT_RESOLUTION = "h"

# PV layouts the search can choose between (#384), in gene order. "single" is
# one array whose tilt and azimuth are searched; "east_west" is two arrays at
# azimuths 90 and 270 on one fixed tilt. A search covers "single" only unless
# [mode] layouts names more.
LAYOUTS = ("single", "east_west")
# The layout of every design of a study with [pv] tracking: the tracker turns
# the panels, so no design has a tilt or an azimuth of its own.
TRACKER_LAYOUT = "tracker"
DEFAULT_LAYOUTS = ("single",)
DEFAULT_EAST_WEST_TILT_DEG = 10.0

# NSGA-II run settings: an ``optimize_system_multi_objective`` argument, else
# the [optimization] key, else this.
DEFAULT_RUN_SETTINGS: Mapping[str, Any] = {"pop_size": 40, "n_gen": 100, "n_offsprings": None, "seed": 1}

# How the search finds its designs: NSGA-II, or a coarse grid of sizes and then
# steps to neighbouring designs, up to ``max_designs`` simulations.
SEARCH_METHODS = ("nsga2", "size_grid")
DEFAULT_SEARCH_METHOD = "nsga2"
DEFAULT_MAX_DESIGNS = 400

# Which designs the Pareto table is taken from: the non-dominated part of
# NSGA-II's last population, or of every design the search scored.
PARETO_FRONT_SOURCES = ("final_population", "all_evaluated")
DEFAULT_PARETO_FRONT = "final_population"

# Grid-neighbour polish of the front after NSGA-II: score the unscored designs
# one battery step, or one step in any gene, from the front until it stops changing.
POLISH_GENES = ("off", "battery", "all")
DEFAULT_POLISH = "off"

# What early stopping watches: pymoo's objective-space tolerance on the
# population, or the hypervolume of the front of every design scored.
EARLY_STOP_METRICS = ("objective_space", "front_hypervolume")

# A removed key raises with its replacement rather than as unknown.
_REMOVED_KEYS = {
    ("constraints", "budget_eur"): (
        "constraints.budget_eur was renamed to constraints.budget in 0.7.0; the budget is in the run's currency."
    ),
    ("costs", "panel_wp"): PANEL_WP_REMOVED,
    ("optimization", "objective_basis"): (
        "optimization.objective_basis was removed in 0.9.0: candidates are always scored over "
        "the projected lifetime. Remove the key."
    ),
}


def _integer(minimum: int) -> Any:
    """A whole number, returned as ``int``; ``20.0`` is accepted, ``20.5`` is not."""
    return integer(minimum=minimum, whole_floats=True)


positive_integer = _integer(1)


def _app_check(key: str) -> Any:
    """The App's own check of the top-level key ``key``."""
    check = APP_CONFIG_FIELDS[key].check
    if check is None:
        raise KeyError(f"App config key {key!r} has no check")
    return check


def _real(minimum: float, maximum: float) -> Any:
    """A number in range, returned as given, so an integer stays one where it is reported."""
    check = number(minimum=minimum, maximum=maximum)

    def keep(value: Any, where: str) -> Any:
        check(value, where)
        return value

    return keep


def _dc_output_scale(value: Any, where: str) -> float:
    """A DC-side yield correction, applied before dispatch; not bounded above.

    Clipping, charging and the part-load ratio all respond to it, which makes
    it the knob for a model that under-predicts measured yield.
    """
    return number(minimum=0, min_exclusive=True)(value, where)


def _ac_output_scale(value: Any, where: str) -> float:
    """An AC-side derate, applied after the inverter nameplate limit, so at most 1.

    Above 1 the inverter would deliver more than its nameplate and more AC
    than the DC entering it, and the reported inverter loss would pin at 0.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"'{where}' must be a number; got {value!r}")
    scale = float(value)
    if not math.isfinite(scale) or not 0.0 < scale <= 1.0:
        raise ValueError(
            "ac_output_scale must be finite, greater than 0 and at most 1; it is applied after "
            "the inverter nameplate limit. Use dc_output_scale to correct an under-predicting "
            "model on the DC side"
        )
    return scale


def _max_battery_kwh(value: Any, where: str) -> Any:
    """A bound for the search, which steps in whole kWh, so one below 1 kWh leaves only no battery."""
    bound = number(minimum=0)(value, where)
    if bound is not None and 0 < bound < 1:
        raise ValueError(
            f"'{where}' is {value!r}; the search steps in whole kWh, so give 0 for no battery or at least 1"
        )
    return bound


def _max_tilt(value: Any, where: str) -> Any:
    if isinstance(value, str):
        if value.strip().lower() == "adjust":
            return "adjust"
        raise ValueError(f"Unsupported {where} value: {value!r}. Use a number or 'adjust'.")
    return number(minimum=0, maximum=90)(value, where)


def _early_stop(value: Any, where: str) -> Any:
    if value is None or isinstance(value, bool):
        return value
    return EARLY_STOP_TABLE.validate(value, where)


_MODULE_PARAMS_TABLE = TableSpec(
    "pv.params",
    keys={
        **dict.fromkeys(("Mpp", "Vmp", "Imp", "Voc", "Isc"), number(minimum=0, min_exclusive=True)),
        **dict.fromkeys(("T_Pmax_pct", "T_Voc_pct", "T_Isc_pct"), number()),
        "N_Cells": _integer(1),
        "celltype": text,
    },
    # An inline module states its electrical rating; only the temperature
    # coefficients, cell count and cell type have defaults.
    required=frozenset({"Mpp", "Vmp", "Imp", "Voc", "Isc"}),
)
_DIMENSIONS_TABLE = TableSpec(
    "pv.dimensions",
    keys=dict.fromkeys(("width", "length"), number(minimum=0, min_exclusive=True)),
    required=frozenset({"width", "length"}),
)

LOCATION_TABLE = TableSpec(
    "location",
    keys={
        "latitude": number(minimum=-90, maximum=90),
        "longitude": number(minimum=-180, maximum=180),
        "timezone": text,
        "altitude": optional(number()),
        "name": anything,
    },
    required=frozenset({"latitude", "longitude"}),
)
PV_TABLE = TableSpec(
    "pv",
    keys={
        "module": optional(text),
        "params": table(_MODULE_PARAMS_TABLE),
        "dimensions": table(_DIMENSIONS_TABLE),
        "module_width_m": number(minimum=0, min_exclusive=True),
        "module_length_m": number(minimum=0, min_exclusive=True),
        "degradation_rate": number(minimum=0, maximum=1, max_exclusive=True),
        **{key: _PV_CHECKS[key] for key in ("tracking", *_TRACKER_GEOMETRY_KEYS)},
    },
)


def _soh_fraction(value: Any, where: str) -> float:
    if isinstance(value, (int, float)) and value > 1:
        raise ValueError(f"'{where}' is a fraction, so 80 % is 0.8; got {value!r}")
    return float(number(minimum=0, maximum=1, min_exclusive=True)(value, where))


BATTERY_TABLE = TableSpec(
    "battery",
    keys={
        # Forwarded to BatteryConfig, which checks the values.
        **dict.fromkeys(
            (
                "min_soc",
                "max_soc",
                "charge_efficiency",
                "discharge_efficiency",
                "standby_loss_wh",
                "eol_percentage",
                "max_charge_power_w",
                "max_discharge_power_w",
                "power_limit_c_rate",
            ),
            anything,
        ),
        "lifetime_years": _app_check("battery_lifetime_years"),
        "enable_resistance_fade": boolean,
        # Stored normalised, as App stores its top-level calendar_model.
        "calendar_model": check_calendar_model,
        "cycle_model": check_cycle_model,
        # Read by the battery temperature builder, which checks it.
        "temperature": anything,
        "indoor_model": optional(table(INDOOR_MODEL_TABLE)),
        "location": choice(BATTERY_LOCATIONS),
        "degradation_engine": choice(DEGRADATION_ENGINES),
        "blast_model": anything,
        "replacement_cost": anything,
        "replacement_cost_per_kwh": optional(number(minimum=0)),
        "enable_replacement": boolean,
        # The final period of the last project year only; earlier years
        # always replace, since the next year inherits the pack.
        "allow_terminal_replacement": boolean,
        # Measured to the end of the project, across its years.
        "replacement_min_remaining_years": number(minimum=0),
        # What a swap the two rules above skip does with the old pack.
        "skipped_replacement_action": choice(SKIPPED_REPLACEMENT_ACTIONS),
        # "economic" decides each swap on the candidate's projected NPV
        # (ADR 0003 E14); unset is "threshold".
        "replacement_decision": choice(REPLACEMENT_DECISIONS),
        "replacement_delay_to": _app_check("battery_replacement_delay_to"),
        "initial_soh": _soh_fraction,
        "replacement_soh": _soh_fraction,
        "history": optional(table(BATTERY_HISTORY_TABLE)),
        # The battery's topology, fixed for a study (ADR 0004 C2, C13), and
        # an AC-coupled battery's own inverter.
        "coupling": choice(BATTERY_COUPLINGS),
        "inverter_ac_rating_kw": optional(number(minimum=0, min_exclusive=True)),
        "inverter_kw_per_kwh": optional(number(minimum=0, min_exclusive=True)),
        "inverter_efficiency": optional(number(minimum=0, maximum=1, min_exclusive=True)),
        "inverter_lifetime_years": _app_check("battery_inverter_lifetime_years"),
    },
)
# The [battery] keys that describe an AC-coupled battery's own inverter.
BATTERY_INVERTER_KEYS = (
    "inverter_ac_rating_kw",
    "inverter_kw_per_kwh",
    "inverter_efficiency",
    "inverter_lifetime_years",
)
# What the search maximises beside grid independence: the NPV of the system, or
# the owner's, with support and a loan. In [financials], because a list of
# designs does not read [mode].
NPV_OBJECTIVES = ("projected", "financed")
FINANCIALS_TABLE = TableSpec(
    "financials",
    keys={
        # The App's checks, so the two refuse the same rates.
        **{
            key: _app_check(key)
            for key in ("inflation_rate", "sell_price_inflation", "import_price_escalation", "om_escalation")
        },
        "replacement_cost_learning": optional(_app_check("replacement_cost_learning")),
        "discount_rate": _app_check("discount_rate"),
        "inverter_lifetime_years": _app_check("inverter_lifetime_years"),
        "project_lifespan": _integer(1),
        "pv_degradation_rate": number(minimum=0, maximum=1, max_exclusive=True),
        # Flat prices, used when [costs] does not set them.
        "electricity_cost": number(minimum=0),
        "electricity_sold_cost": number(minimum=0),
        "npv_objective": choice(NPV_OBJECTIVES),
    },
)
OPTIMIZATION_COSTS_TABLE = TableSpec(
    "costs",
    keys={
        **COSTS_TABLE.keys,
        # The optimizer's inverter sizing: AC rating = DC peak / dc_ac_ratio.
        "dc_ac_ratio": number(minimum=0, min_exclusive=True),
    },
)
CONSTRAINTS_TABLE = TableSpec(
    "constraints",
    keys={
        "budget": number(minimum=0),
        # What the owner pays on day one, after support and a loan.
        "max_own_money": number(minimum=0, allow_none=True),
        "max_area_m2": number(minimum=0, min_exclusive=True),
        # A bound, not a count: the repair snaps candidates inside it.
        "max_modules": _real(1, float("inf")),
        "max_battery_kwh": _max_battery_kwh,
        "min_tilt_deg": number(minimum=0, maximum=90),
        "max_tilt_deg": _max_tilt,
        "tilt_margin_deg": number(minimum=0),
        "enforce_zeb": boolean,
    },
)


def _layouts(value: Any, where: str) -> list[str]:
    """The layouts to search, once each and in :data:`LAYOUTS` order, so the layout gene is stable."""
    named = set(list_of(choice(LAYOUTS), min_length=1)(value, where))
    return [layout for layout in LAYOUTS if layout in named]


MODE_TABLE = TableSpec(
    "mode",
    keys={
        "fixed_azimuth": optional(_real(-360, 360)),
        "layouts": _layouts,
        "east_west_tilt_deg": number(minimum=0, maximum=90),
    },
)
# The early stop's settings when [optimization.early_stop] leaves them out;
# min_gen defaults to the smaller of 20 and the generation cap, and ftol to
# EARLY_STOP_FTOL of the metric.
EARLY_STOP_DEFAULTS: Mapping[str, Any] = {
    "enabled": True,
    "metric": "objective_space",
    "period": 10,
    "n_skip": 0,
    "only_feasible": True,
}
# pymoo's tolerance on the population, or the front's growth over ``period``
# generations as a share of its hypervolume.
EARLY_STOP_FTOL: Mapping[str, float] = {"objective_space": 0.0025, "front_hypervolume": 0.001}
EARLY_STOP_TABLE = TableSpec(
    "optimization.early_stop",
    keys={
        "enabled": boolean,
        "metric": choice(EARLY_STOP_METRICS),
        "ftol": number(minimum=0, min_exclusive=True),
        "period": _integer(1),
        "n_skip": _integer(0),
        "min_gen": _integer(1),
        "only_feasible": boolean,
    },
)
OPTIMIZATION_TABLE = TableSpec(
    "optimization",
    keys={
        "early_stop": _early_stop,
        "max_designs": _integer(1),
        "method": choice(SEARCH_METHODS),
        "pareto_front": choice(PARETO_FRONT_SOURCES),
        "polish": choice(POLISH_GENES),
        "pop_size": _integer(1),
        "n_gen": _integer(1),
        "n_offsprings": optional(_integer(1)),
        "seed": _integer(0),
    },
)
SIMULATION_TABLE = TableSpec(
    "simulation",
    keys={
        "resolution": choice(RESOLUTIONS),
        "years_projection": _integer(1),
        "irradiance_resampling": choice(IRRADIANCE_RESAMPLING_POLICIES),
        "irradiance_decomposition": optional(choice(DECOMPOSITION_MODELS)),
    },
)
INVERTER_TABLE = TableSpec("inverter", keys={"efficiency": number(minimum=0, maximum=1, min_exclusive=True)})
EMISSIONS_TABLE = TableSpec(
    "emissions",
    keys={
        field.name: optional(number(minimum=0)) if field.name.endswith("_gco2_kwh") else anything
        for field in fields(EmissionsParams)
    },
)

# Every table the optimizer reads, by its top-level key. [tariff],
# [reference_tariff], [smart_charging] and [export] are the App's own tables.
OPTIMIZATION_TABLES: Mapping[str, TableSpec] = {
    "location": LOCATION_TABLE,
    "pv": PV_TABLE,
    "battery": BATTERY_TABLE,
    "costs": OPTIMIZATION_COSTS_TABLE,
    "financials": FINANCIALS_TABLE,
    "constraints": CONSTRAINTS_TABLE,
    "mode": MODE_TABLE,
    "optimization": OPTIMIZATION_TABLE,
    "simulation": SIMULATION_TABLE,
    "inverter": INVERTER_TABLE,
    "emissions": EMISSIONS_TABLE,
    "tariff": TARIFF_TABLE,
    "reference_tariff": REFERENCE_TARIFF_TABLE,
    # Accepted for shared study configs; projected objectives ignore this sensitivity.
    "terminal_value": TERMINAL_VALUE_TABLE,
    "smart_charging": SMART_CHARGING_TABLE,
    "export": EXPORT_TABLE,
    "loan": LOAN_TABLE,
    "export_tax": EXPORT_TAX_TABLE,
}


def _support(value: Any, where: str) -> list[dict[str, Any]] | None:
    """The [[support]] tables, None without one."""
    if isinstance(value, Mapping):
        raise TypeError("'support' must be a list of tables: write [[support]], not [support]")
    return None if value is None else list_of(SUPPORT_TABLE.validate)(value, where) or None


# Other top-level keys, which the optimizer reads under the App's name.
OPTIMIZATION_SCALARS: Mapping[str, Any] = {
    # The run's currency, as the App's top-level key.
    "currency": optional(check_currency),
    "support": _support,
    "pv_module": text,
    "inverter_efficiency": number(minimum=0, maximum=1, min_exclusive=True),
    "dc_output_scale": _dc_output_scale,
    "ac_output_scale": _ac_output_scale,
    **dict.fromkeys(PV_MODEL_CONFIG_KEYS, anything),
    # A tracker's row spacing, which nothing later checks for panels with one active side.
    "gcr": _PV_CHECKS["gcr"],
}


def _first_set(*values: Any, default: Any) -> Any:
    """The first of a setting's spellings that is set, in the documented order, else ``default``."""
    return next((value for value in values if value is not None), default)


def _check_blast_model(battery: Mapping[str, Any]) -> None:
    """The App's BLAST rules: a known model with the blast engine, and none without it."""
    blast_model = battery["blast_model"]
    if battery["degradation_engine"] == "blast":
        from breos.degradation.profiles import ENABLED_BLAST_MODEL_KEYS

        if blast_model not in ENABLED_BLAST_MODEL_KEYS:
            available = ", ".join(ENABLED_BLAST_MODEL_KEYS)
            raise ValueError(f"Unknown battery.blast_model {blast_model!r}. Available: {available}")
        if battery.get("enable_resistance_fade"):
            raise ValueError(
                "battery.degradation_engine = 'blast' cannot be combined with battery.enable_resistance_fade"
            )
    elif blast_model is not None:
        raise ValueError("battery.blast_model requires battery.degradation_engine = 'blast'")
    elif "calendar_model" in battery:
        check_resistance_fade_model(battery["calendar_model"], bool(battery.get("enable_resistance_fade")))


def _check_used_batteries(battery: Mapping[str, Any]) -> None:
    """The App's rules for used batteries, and one price for each replacement."""
    from breos.degradation.profiles import SECOND_LIFE_BLAST_MODEL

    used = [key for key in ("initial_soh", "replacement_soh") if battery[key] < 1]
    if battery["history"] is not None and not used:
        raise ValueError(
            "battery.history describes a used battery; it needs battery.initial_soh or battery.replacement_soh below 1"
        )
    for key in used:
        # BatteryConfig takes the threshold as text too.
        eol = float(_first_set(battery.get("eol_percentage"), default=DEFAULT_EOL_PERCENTAGE))
        if battery[key] <= eol:
            raise ValueError(f"battery.{key} ({battery[key]:g}) must be above battery.eol_percentage ({eol:g})")
        if battery["blast_model"] == SECOND_LIFE_BLAST_MODEL:
            raise ValueError(
                f"battery.blast_model = '{SECOND_LIFE_BLAST_MODEL}' already starts as a used battery; leave out "
                f"battery.{key}, and read battery_kwh as the capacity left today"
            )
    whole_price = not _is_calculated_price(battery["replacement_cost"])
    if battery["replacement_cost_per_kwh"] is not None:
        if whole_price:
            raise ValueError("set battery.replacement_cost_per_kwh or battery.replacement_cost, not both")
    elif "replacement_soh" in used and not whole_price:
        raise ValueError(
            "battery.replacement_soh below 1 needs battery.replacement_cost_per_kwh, the price of that used battery"
        )


def _check_replacement_decision(battery: Mapping[str, Any]) -> None:
    """An economic decision needs a threshold a fresh pack is above, and no age limit (ADR 0003 E14, E16)."""
    eol = battery.get("eol_percentage")
    check_replacement_delay(
        battery.get("replacement_delay_to"),
        economic=battery.get("replacement_decision") == "economic",
        eol_percentage=DEFAULT_EOL_PERCENTAGE if eol is None else float(eol),
        where="battery.replacement_delay_to",
    )
    if battery.get("replacement_decision", "threshold") != "economic":
        return
    if battery.get("lifetime_years", NEVER_REPLACED) != NEVER_REPLACED:
        raise ValueError(
            "battery.lifetime_years cannot be combined with battery.replacement_decision = 'economic': the ageing "
            "model covers capacity only, so keeping a battery past its age limit would look free"
        )
    if eol is not None and float(eol) >= 1.0:
        raise ValueError("battery.replacement_decision = 'economic' needs battery.eol_percentage below 1")


def _currency(resolved: Mapping[str, Any], *, battery_kwh: float | None = None) -> str:
    """The run's currency: ``currency``, else the tariff's, else EUR; and check the costs are in it.

    The flat energy prices count as given in ``[financials]`` as well as in
    ``[costs]``. A search whose ``constraints.max_battery_kwh`` is 0 never
    prices a battery. A fixed design's ``battery_kwh`` decides instead of
    the search bound: it prices a battery exactly when it installs one.
    """
    tariff = resolved.get("tariff")
    tariff_currency = TARIFF_TABLE.validate(tariff, "tariff")["currency"] if tariff is not None else None
    currency = run_currency(resolved.get("currency"), tariff_currency)
    financials = resolved.get("financials") or {}
    flat_prices = [key for key in ("electricity_cost", "electricity_sold_cost") if key in financials]
    max_battery = (resolved.get("constraints") or {}).get("max_battery_kwh")
    check_cost_currency(
        currency,
        given=[*resolved["costs"], *flat_prices],
        tariff=tariff is not None,
        battery=(False if max_battery == 0 else None) if battery_kwh is None else battery_kwh > 0,
        coupling=resolved["battery"]["coupling"],
    )
    return currency


def adjusted_max_tilt_deg(latitude: float, margin_deg: float) -> float:
    """The ``max_tilt_deg = "adjust"`` bound: 5° × round((|latitude| + margin) / 5), within 60–90°."""
    return float(min(max(5.0 * round((abs(float(latitude)) + float(margin_deg)) / 5.0), 60.0), 90.0))


def resolve_max_tilt_deg(constraints: Mapping[str, Any], latitude: float) -> float:
    """The search's upper tilt bound; ``"adjust"`` takes it from the latitude."""
    value = constraints["max_tilt_deg"]
    if value == "adjust":
        return adjusted_max_tilt_deg(latitude, constraints["tilt_margin_deg"])
    return float(value)


def _check_battery_coupling(battery: Mapping[str, Any], costs: Mapping[str, Any], max_battery_kwh: float) -> None:
    """Check the battery's topology and an AC-coupled battery's inverter (ADR 0004 C2, C9).

    ``"dc"`` refuses the battery inverter keys and its price, so no setting is
    silently ignored. ``"ac"`` in a search that may install a battery needs
    one rating key, the efficiency and the price, before any candidate runs.
    """
    if battery["coupling"] == "dc":
        given = [f"battery.{name}" for name in BATTERY_INVERTER_KEYS if battery[name] is not None]
        given += [f"costs.{key}" for key in BATTERY_INVERTER_COST_KEYS if key in costs]
        if given:
            raise ValueError(
                f"{', '.join(given)} describe an AC-coupled battery's own inverter; "
                "set battery.coupling = 'ac' or remove them"
            )
        return
    if battery["inverter_ac_rating_kw"] is not None and battery["inverter_kw_per_kwh"] is not None:
        raise ValueError(
            "battery.inverter_ac_rating_kw and battery.inverter_kw_per_kwh both size the battery inverter; set one"
        )
    if max_battery_kwh == 0:
        return
    if battery["inverter_ac_rating_kw"] is None and battery["inverter_kw_per_kwh"] is None:
        raise ValueError(
            "An AC-coupled battery needs its inverter's rating: set battery.inverter_ac_rating_kw or "
            "battery.inverter_kw_per_kwh"
        )
    if battery["inverter_efficiency"] is None:
        raise ValueError(
            "An AC-coupled battery needs battery.inverter_efficiency, from a source for the product; it has no default"
        )
    if "battery_inverter_cost_per_kw" not in costs:
        raise ValueError(
            "An AC-coupled battery needs costs.battery_inverter_cost_per_kw, the price of its own inverter per kW; "
            "BREOS has no default for it. Set 0 if another price already includes the inverter"
        )


def uses_daily_planner(smart_charging: Mapping[str, Any] | None) -> bool:
    """Whether a config's [smart_charging] table, spelled as the user did, plans each day."""
    return smart_charging is not None and str(smart_charging.get("mode")).strip().lower() in PLANNER_MODES


def resolve_optimization_config(config: Mapping[str, Any], *, battery_kwh: float | None = None) -> dict[str, Any]:
    """Check an optimization config and return it with every default filled in.

    The input is left unchanged. Resolving a resolved config gives it back,
    so an entry point can resolve what it is handed without knowing whether a
    caller already did.

    ``battery_kwh`` is a fixed design's installed battery. It replaces
    ``constraints.max_battery_kwh`` in the price and coupling checks, and the
    checks of what only a search reads (the budget's currency, the tilt grid)
    are skipped: a fixed design reads no ``[constraints]``.

    Raises:
        TypeError: If a table is not a mapping or a value has the wrong type.
        ValueError: If a key is unknown or removed, a required key is missing,
            or a value is out of range.

    Where two keys set one thing, the first one set wins:
    ``simulation.years_projection`` over ``financials.project_lifespan``,
    ``pv.degradation_rate`` over ``financials.pv_degradation_rate``,
    ``inverter_efficiency`` over ``inverter.efficiency``, and ``pv.module``
    over ``pv_module``.
    """
    if not isinstance(config, Mapping):
        raise TypeError("The optimization config must be a table/dict")
    if "vehicle" in config:
        raise ValueError("'[vehicle]' is not supported by the optimizer")
    simulation_table = config.get("simulation")
    if "period" in config or (isinstance(simulation_table, Mapping) and "period" in simulation_table):
        raise ValueError(
            "'period' is not supported by the optimizer: it ranks designs on their lifetime economics, which a "
            "window shorter than a year does not have. Remove 'period', or run the window with breos.App."
        )
    unknown = sorted(key for key in config if key not in OPTIMIZATION_TABLES and key not in OPTIMIZATION_SCALARS)
    if unknown:
        hint = (
            " Pass execution_backend to the function instead: the optimizer never reads it from the config."
            if "execution_backend" in unknown
            else ""
        )
        available = ", ".join(sorted({*OPTIMIZATION_TABLES, *OPTIMIZATION_SCALARS}))
        raise ValueError(f"Unknown optimization config key(s): {', '.join(unknown)}.{hint} Available: {available}")
    if "location" not in config:
        raise ValueError("The optimization config needs a [location] table with latitude and longitude")

    resolved: dict[str, Any] = {}
    for key, value in config.items():
        if key in OPTIMIZATION_SCALARS:
            resolved[key] = OPTIMIZATION_SCALARS[key](value, key)
            continue
        # An empty [emissions] table turns emissions off, as it always has;
        # an empty [tariff] or [smart_charging] is checked like any other.
        if value is None or (key == "emissions" and not value):
            resolved[key] = None
            continue
        if isinstance(value, Mapping):
            for name in value:
                if (key, name) in _REMOVED_KEYS:
                    raise ValueError(_REMOVED_KEYS[(key, name)])
        # Validation normalises values. The shared App tables are kept as
        # given and resolved by the shared App resolvers.
        if key == "smart_charging":
            # The battery's coupling decides whether grid_charge_efficiency is
            # needed or refused (ADR 0004 C7); [battery] checks the value.
            raw_battery = config.get("battery")
            raw = raw_battery.get("coupling", "dc") if isinstance(raw_battery, Mapping) else "dc"
            # Spelled as [battery] accepts it; a bad value fails there.
            coupling = raw.strip().lower() if isinstance(raw, str) else "dc"
            checked = smart_charging_table(coupling).validate(value, key)
        else:
            checked = OPTIMIZATION_TABLES[key].validate(value, key)
        if key == "smart_charging" and checked["mode"] in PLANNER_MODES:
            if checked.get("forecast") not in (None, "persistence"):
                raise ValueError("The optimizer supports only smart_charging.forecast = 'persistence'")
            engine = raw_battery.get("degradation_engine") if isinstance(raw_battery, Mapping) else None
            if str(engine).strip().lower() == "blast":
                raise ValueError(
                    "The optimizer does not support smart_charging.mode = 'daily_persistence' with "
                    "battery.degradation_engine = 'blast'"
                )
        resolved[key] = (
            deepcopy(dict(value)) if key in ("tariff", "reference_tariff", "smart_charging", "export") else checked
        )

    location = resolved["location"]
    location.setdefault("timezone", DEFAULT_TIMEZONE)
    location.setdefault("altitude", None)
    location.setdefault("name", "")

    pv = resolved["pv"] = resolved.get("pv") or {}
    financials = resolved["financials"] = resolved.get("financials") or {}
    financials.setdefault("inflation_rate", DEFAULT_INFLATION_RATE)
    financials.setdefault("sell_price_inflation", 0.0)
    financials.setdefault("discount_rate", DEFAULT_DISCOUNT_RATE)
    financials.setdefault("npv_objective", NPV_OBJECTIVES[0])
    financials.setdefault("inverter_lifetime_years", DEFAULTS["inverter_lifetime_years"])
    simulation = resolved["simulation"] = resolved.get("simulation") or {}
    inverter = resolved.pop("inverter", None) or {}

    simulation.setdefault("resolution", DEFAULT_RESOLUTION)
    simulation.setdefault("irradiance_resampling", DEFAULTS["irradiance_resampling"])
    simulation.setdefault("irradiance_decomposition", DEFAULTS["irradiance_decomposition"])
    simulation["years_projection"] = _first_set(
        simulation.get("years_projection"), financials.get("project_lifespan"), default=DEFAULTS["projection_years"]
    )
    pv["degradation_rate"] = _first_set(
        pv.get("degradation_rate"), financials.get("pv_degradation_rate"), default=DEFAULTS["pv_degradation_rate"]
    )
    pv.setdefault("tracking", DEFAULTS["tracking"])
    if pv["tracking"] != "fixed":
        # Filled in here, so the model, the provenance and a saved search have the same tracker.
        for key in _TRACKER_GEOMETRY_KEYS:
            if pv.get(key) is None:
                pv[key] = default_azimuth(location["latitude"]) if key == "axis_azimuth" else DEFAULTS[key]
    resolved["inverter_efficiency"] = _first_set(
        resolved.get("inverter_efficiency"), inverter.get("efficiency"), default=DEFAULTS["inverter_efficiency"]
    )
    module = _first_set(pv.get("module"), resolved.pop("pv_module", None), default=None)
    if "params" not in pv:
        pv["module"] = module or default_module_key()
    elif module is not None:
        raise ValueError("pv.params gives the module inline, so it is not also named; remove pv.module or pv_module")
    resolved.setdefault("dc_output_scale", 1.0)
    resolved.setdefault("ac_output_scale", 1.0)

    battery = resolved["battery"] = resolved.get("battery") or {}
    battery.setdefault("temperature", DEFAULTS["battery_temperature"])
    battery.setdefault("indoor_model", None)
    battery.setdefault("location", DEFAULTS["battery_location"])
    check_battery_location(battery["location"], battery["temperature"], battery["indoor_model"], "battery.")
    battery.setdefault("degradation_engine", "native")
    battery.setdefault("blast_model", None)
    _check_blast_model(battery)
    _check_replacement_decision(battery)
    battery.setdefault("replacement_cost", None)
    battery.setdefault("replacement_cost_per_kwh", None)
    battery.setdefault("lifetime_years", DEFAULTS["battery_lifetime_years"])
    battery.setdefault("enable_replacement", True)
    battery.setdefault("allow_terminal_replacement", True)
    battery.setdefault("replacement_min_remaining_years", DEFAULT_REPLACEMENT_MIN_REMAINING_YEARS)
    battery.setdefault("skipped_replacement_action", "keep")
    battery.setdefault("initial_soh", 1.0)
    battery.setdefault("replacement_soh", 1.0)
    battery.setdefault("history", None)
    _check_used_batteries(battery)
    battery.setdefault("coupling", "dc")
    for name in BATTERY_INVERTER_KEYS:
        battery.setdefault(name, None)
    resolved["costs"] = resolved.get("costs") or {}

    constraints = resolved["constraints"] = resolved.get("constraints") or {}
    resolved["currency"] = _currency(resolved, battery_kwh=battery_kwh)
    if battery_kwh is None and resolved["currency"] != DEFAULT_CURRENCY and "budget" not in constraints:
        raise ValueError(
            f"The run is in {resolved['currency']}, but constraints.budget would default to "
            f"{DEFAULT_BUDGET:g} {DEFAULT_CURRENCY}. BREOS does not convert currencies: set constraints.budget in "
            f"{resolved['currency']}."
        )
    if battery_kwh is None and constraints.get("max_own_money") is not None and "budget" not in constraints:
        warn_caller(
            f"constraints.max_own_money is set and constraints.budget is not, so no design may cost more than "
            f"{DEFAULT_BUDGET:g} {DEFAULT_CURRENCY} before support and loan. Set constraints.budget too"
        )
    constraints.setdefault("budget", DEFAULT_BUDGET)
    constraints.setdefault("max_own_money", None)
    constraints.setdefault("max_area_m2", DEFAULT_MAX_AREA_M2)
    constraints.setdefault("max_modules", DEFAULT_MAX_MODULES)
    constraints.setdefault("max_battery_kwh", DEFAULT_MAX_BATTERY_KWH)
    constraints.setdefault("min_tilt_deg", DEFAULT_MIN_TILT_DEG)
    constraints.setdefault("max_tilt_deg", DEFAULT_MAX_TILT_DEG)
    constraints.setdefault("tilt_margin_deg", DEFAULT_TILT_MARGIN_DEG)
    constraints.setdefault("enforce_zeb", False)
    _check_battery_coupling(
        battery, resolved["costs"], constraints["max_battery_kwh"] if battery_kwh is None else battery_kwh
    )
    max_tilt = resolve_max_tilt_deg(constraints, location["latitude"])
    if constraints["min_tilt_deg"] > max_tilt:
        raise ValueError(
            f"constraints.min_tilt_deg ({constraints['min_tilt_deg']:g}) is above the maximum tilt "
            f"({max_tilt:g}); lower it or raise constraints.max_tilt_deg"
        )

    mode = resolved["mode"] = resolved.get("mode") or {}
    mode.setdefault("fixed_azimuth", None)
    mode.setdefault("layouts", list(DEFAULT_LAYOUTS))
    mode.setdefault("east_west_tilt_deg", DEFAULT_EAST_WEST_TILT_DEG)
    if pv["tracking"] != "fixed" and (mode["fixed_azimuth"] is not None or mode["layouts"] != list(DEFAULT_LAYOUTS)):
        raise ValueError(
            f"with pv.tracking = '{pv['tracking']}' the tracker turns the panels; remove mode.fixed_azimuth and "
            "mode.layouts"
        )
    if mode["fixed_azimuth"] is not None and "single" not in mode["layouts"]:
        raise ValueError(
            "mode.fixed_azimuth sets the azimuth of the single-array layout, which mode.layouts does not "
            "search; remove mode.fixed_azimuth or add 'single' to mode.layouts"
        )
    # Only the single layout's tilt gene is on the grid; an East-West search
    # fixes its tilt, and a fixed design brings its own.
    step = ORIENTATION_STEP_DEG
    if (
        battery_kwh is None
        and pv["tracking"] == "fixed"
        and "single" in mode["layouts"]
        and math.ceil(constraints["min_tilt_deg"] / step) * step > math.floor(max_tilt / step) * step
    ):
        raise ValueError(
            f"The tilt range {constraints['min_tilt_deg']:g}–{max_tilt:g}° holds no multiple of {step:g}°, the "
            "search's tilt grid; widen constraints.min_tilt_deg or constraints.max_tilt_deg to include one"
        )

    optimization = resolved["optimization"] = resolved.get("optimization") or {}
    optimization.setdefault("early_stop", None)
    early_stop = optimization["early_stop"]
    if isinstance(early_stop, Mapping) and early_stop.get("metric") == "front_hypervolume":
        for key in ("n_skip", "only_feasible"):
            if key in early_stop:
                raise ValueError(f"optimization.early_stop.{key} applies to metric = 'objective_space' only")
    if optimization.setdefault("method", DEFAULT_SEARCH_METHOD) == "size_grid":
        _refuse_nsga2_settings(optimization)
        optimization["pareto_front"] = "all_evaluated"
    elif optimization.get("max_designs") is not None:
        raise ValueError("optimization.max_designs applies to optimization.method = 'size_grid' only")
    optimization.setdefault("pareto_front", DEFAULT_PARETO_FRONT)
    optimization.setdefault("polish", DEFAULT_POLISH)
    if optimization["polish"] != "off" and optimization["pareto_front"] != "all_evaluated":
        raise ValueError(
            "optimization.polish refines the front of every design scored; set "
            "optimization.pareto_front = 'all_evaluated' or optimization.polish = 'off'"
        )
    for key in ("emissions", "tariff", "reference_tariff", "smart_charging", "export", "support", "loan", "export_tax"):
        resolved.setdefault(key, None)
    if resolved["export_tax"]:
        resolved["export_tax"].setdefault("free_income", 0.0)
    _check_financing(resolved)
    return resolved


def _check_financing(resolved: Mapping[str, Any]) -> None:
    """Refuse support paid after the project, and the financed objective without support or a loan."""
    years = resolved["simulation"]["years_projection"]
    late = [year for scheme in resolved["support"] or () for year in scheme.get("paid_in_years", ()) if year > years]
    if late:
        raise ValueError(f"support.paid_in_years has year {min(late)}, after the project of {years} years")
    if resolved["financials"]["npv_objective"] == "financed" and not (resolved["support"] or resolved["loan"]):
        raise ValueError("financials.npv_objective = 'financed' needs [[support]] or a [loan]")


def _refuse_nsga2_settings(settings: Mapping[str, Any]) -> None:
    """Refuse what only NSGA-II reads in a size-grid search, so that no setting is ignored."""
    ignored = [key for key in DEFAULT_RUN_SETTINGS if settings.get(key) is not None]
    ignored += ["early_stop"] if settings.get("early_stop") not in (None, False) else []
    ignored += ["polish"] if settings.get("polish", "off") != "off" else []
    ignored += ["pareto_front"] if settings.get("pareto_front", "all_evaluated") != "all_evaluated" else []
    if ignored:
        raise ValueError(
            f"optimization.method = 'size_grid' does not use {', '.join(ignored)}; remove "
            f"{'them' if len(ignored) > 1 else 'it'}, or set method = 'nsga2'"
        )


def resolve_run_settings(config: Mapping[str, Any], **arguments: Any) -> dict[str, Any]:
    """The run settings of the search: each argument given, else the [optimization] key, else its default.

    Those of NSGA-II, or ``max_designs`` with ``method = "size_grid"``.

    Raises:
        ValueError: If an argument and the [optimization] key are both set and differ.
    """
    table = config.get("optimization") or {}
    if table.get("method") == "size_grid":
        _refuse_nsga2_settings(arguments)
        configured = table.get("max_designs")
        return {"max_designs": DEFAULT_MAX_DESIGNS if configured is None else configured}
    settings: dict[str, Any] = {}
    for key, default in DEFAULT_RUN_SETTINGS.items():
        argument, configured = arguments.get(key), table.get(key)
        if argument is not None and configured is not None and argument != configured:
            raise ValueError(
                f"{key} = {argument!r} was passed, but optimization.{key} = {configured!r}; set one of them"
            )
        settings[key] = argument if argument is not None else configured if configured is not None else default
    return settings

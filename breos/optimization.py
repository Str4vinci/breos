"""
Optimization module for PV system sizing and configuration.

This module provides the NSGA-II multi-objective design search
(:func:`optimize_system_multi_objective`) and the fixed-design projection
(:func:`evaluate_projected_design`) behind it.
"""

import math
import multiprocessing
import signal
import threading
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from numbers import Real
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Sequence, Tuple, Union, cast

import numpy as np
import pandas as pd

from breos._daily_persistence import DailyPersistenceController, daily_persistence_provenance
from breos._projection_money import ProjectedMoney, YearColumns, money_from_frames, projected_money
from breos._restart_file import RestartFile, pack_record, unpack_record
from breos._used_battery import UsedPack, refuse_expired_pack, used_pack
from breos.app_config import _TRACKER_GEOMETRY_KEYS, configured_export_tax
from breos.app_inputs import require_hourly_weather_on_local_hours, resample_hourly_weather
from breos.battery import AlignedSimulationInputs, BatteryConfig, align_simulation_inputs
from breos.constants import (
    DEFAULT_CHARGE_EFFICIENCY,
    DEFAULT_DISCHARGE_EFFICIENCY,
    DEFAULT_EOL_PERCENTAGE,
    DEFAULT_MAX_SOC,
    DEFAULT_MIN_SOC,
    default_power_limit_c_rate,
)
from breos.degradation.history import BatteryHistory
from breos.degradation.results import used_battery_provenance
from breos.dispatch_instructions import DispatchInstructions
from breos.economics import (
    DEFAULT_INVERTER_LIFETIME_YEARS,
    NEVER_REPLACED,
    ExportTax,
    _recorded_currency,
    calculate_costs,
    cost_analysis_projection,
    cost_params_from_config,
    price_for_system,
    price_year_rows,
    projection_rates_record,
)
from breos.emissions import EmissionsParams
from breos.execution import (
    DEFAULT_EXECUTION_BACKEND,
    aggregate_jit_cache_states,
    backend_provenance,
    is_pv_only_dispatch,
    limit_worker_threads,
    require_backend,
    resolve_execution_backend,
)
from breos.financing import (
    FinancedProjection,
    Loan,
    Support,
    fitted_financing,
    fitted_own_money,
    own_money_over,
    owner_money,
)
from breos.inverter import inverter_ac_capacity_w as inverter_ac_capacity_w_for
from breos.optimization_config import (
    EARLY_STOP_DEFAULTS,
    EARLY_STOP_FTOL,
    LAYOUTS,
    ORIENTATION_STEP_DEG,
    PV_TABLE,
    TRACKER_LAYOUT,
    positive_integer,
    resolve_max_tilt_deg,
    resolve_optimization_config,
    resolve_run_settings,
    uses_daily_planner,
)
from breos.projection import (
    END_OF_LIFE_RULE,
    ProjectionRun,
    ProjectionYear,
    RestartRecord,
    SwapPlan,
    YearBoundary,
    age_limit,
    decide_delayed_replacements,
    decide_replacements,
    first_end_of_life_metrics,
    project_years,
    restart_year,
    site_demand_kwh,
    swap_healths,
    used_pack_carry,
)
from breos.pv.decomposition import decompose_ghi, needs_decomposition, weather_step
from breos.pv.model_options import (
    DEFAULT_SOLAR_POSITION,
    PV_MODEL_DEFAULTS,
    configured_pv_model_kwargs,
    solar_position_record,
    solar_position_warning_scope,
    warn_solar_position_fallback,
)
from breos.pv.tracker_shading import DualAxisLayout
from breos.result_schema import RESULT_SCHEMA_VERSION
from breos.smart_charging import PLANNER_MODES, resolve_instructions, smart_charging_provenance
from breos.solar import (
    DEFAULT_PVWATTS_LOSSES,
    PVModuleParams,
    _apply_pvwatts_loss_series,
    calculate_pv_production_dc,
    calculate_pv_production_dc_tracking,
    resolve_pvwatts_losses,
)
from breos.tariffs import (
    DEFAULT_CURRENCY,
    ExportSpec,
    ResolvedTariff,
    reference_tariff_provenance,
    refuse_price_file,
    tariff_provenance,
)
from breos.utils import package_version, warn_caller
from breos.weather import (
    build_battery_temperature_series,
    location_indoor_model,
    relabel_right_labeled_interval_means,
    resample_to_15min,
    weather_metadata,
)


@dataclass
class OptimizationResult:
    """Result from an optimization run."""

    iterations: int
    details: Dict[str, Any]


class NoFeasibleDesignError(RuntimeError):
    """A search scored no design that meets its constraints.

    ``evaluated`` is the table of every design the search scored, as
    ``details["evaluated"]`` of a successful run.
    """

    def __init__(self, message: str, evaluated: pd.DataFrame) -> None:
        super().__init__(message)
        self.evaluated = evaluated

    def __reduce__(self) -> tuple[Any, ...]:
        # Pickled with its table, so a search run in a worker process can raise it.
        return (type(self), (str(self), self.evaluated))


@dataclass
class ProjectedDesignResult:
    """Detailed result for one fixed design evaluated over a project horizon.

    ``metrics`` contains the projected headline values used by the optimizer.
    ``yearly`` is the simulated annual energy and degradation-state ledger, and
    ``financial`` is the corresponding discounted cost ledger.
    """

    metrics: Dict[str, Any]
    yearly: pd.DataFrame
    financial: pd.DataFrame
    provenance: Dict[str, Any] = field(default_factory=dict)


def _serial_elementwise_runner(func: Callable[[Any], Any], args: list[Any]) -> list[Any]:
    """Fallback pymoo elementwise runner for single-process evaluation."""
    return [func(arg) for arg in args]


# For a module whose size and efficiency are both unknown.
DEFAULT_MODULE_AREA = 1.134 * 2.278


def _pv_params_from_config(params: Dict[str, Any]) -> PVModuleParams:
    """Build PVModuleParams from an inline config mapping."""
    defaults = {"T_Pmax_pct": -0.34, "T_Voc_pct": -0.26, "T_Isc_pct": 0.05, "N_Cells": 144}
    return PVModuleParams(**{**defaults, **params})


def _module_area(pv: Mapping[str, Any], module: PVModuleParams) -> float:
    """One module's footprint in m²: ``dimensions``, else the two flat keys, else from its power and efficiency."""
    dimensions = pv.get("dimensions") or {"width": pv.get("module_width_m"), "length": pv.get("module_length_m")}
    missing = [key for key in ("length", "width") if dimensions.get(key) is None]
    if len(missing) == 2:
        return module.Mpp / (1000.0 * module.Module_Efficiency) if module.Module_Efficiency else DEFAULT_MODULE_AREA
    if missing:
        raise ValueError(f"PV module dimensions missing required key(s): {missing[0]}")
    area = float(dimensions["width"]) * float(dimensions["length"])
    if area <= 0.0:
        # Two tiny positive sizes can still multiply to zero.
        raise ValueError(f"PV module dimensions must define a positive area, got {dimensions}")
    return area


# Battery-section keys forwarded to BatteryConfig under the same name.
_BATTERY_SPEC_KEYS = (
    "min_soc",
    "max_soc",
    "charge_efficiency",
    "discharge_efficiency",
    "standby_loss_wh",
    "eol_percentage",
    "max_charge_power_w",
    "max_discharge_power_w",
    "power_limit_c_rate",
    "calendar_model",
    "cycle_model",
    "enable_resistance_fade",
    "allow_terminal_replacement",
    "replacement_min_remaining_years",
    "skipped_replacement_action",
)


def _battery_inverter_ac_capacity_w(batt_spec: Mapping[str, Any], battery_kwh: float) -> Optional[float]:
    """A candidate's AC-coupled battery inverter rating in W, or None without one (ADR 0004 C13).

    ``inverter_kw_per_kwh`` follows the candidate's nominal capacity;
    ``inverter_ac_rating_kw`` is fixed for the study.
    """
    # The 1 Wh cutoff calculate_costs prices a battery from.
    if batt_spec.get("coupling", "dc") != "ac" or not float(battery_kwh) * 1000.0 > 1.0:
        return None
    if batt_spec.get("inverter_ac_rating_kw") is not None:
        return float(batt_spec["inverter_ac_rating_kw"]) * 1000.0
    return float(batt_spec["inverter_kw_per_kwh"]) * float(battery_kwh) * 1000.0


def _build_battery_config_from_spec(
    batt_spec: Dict[str, Any],
    nominal_energy_wh: float,
    inverter_efficiency: float = 0.96,
    initial_soh: float = 100.0,
    enable_replacement: bool = False,
    inverter_ac_capacity_w: Optional[float] = None,
    ac_output_scale: float = 1.0,
    site_import_limit_w: float = math.inf,
    site_export_limit_w: float = math.inf,
    replacement_state: Optional[Mapping[str, Any]] = None,
) -> BatteryConfig:
    """Build a BatteryConfig for optimization paths without dropping supported settings.

    Only the settings the spec names are forwarded. Everything it leaves out
    takes the :class:`BatteryConfig` default. A resolved optimizer config names
    every setting whose default there differs, such as the minimum service time
    of a replacement, so App and optimizer evaluate the same battery. An AC-coupled candidate with a battery gets its
    battery inverter; without one it runs the PV-only path either way.
    """
    configured = {key: batt_spec[key] for key in _BATTERY_SPEC_KEYS if key in batt_spec}
    battery_inverter_w = _battery_inverter_ac_capacity_w(batt_spec, nominal_energy_wh / 1000.0)
    if battery_inverter_w is not None:
        configured.update(
            coupling="ac",
            battery_inverter_ac_capacity_w=battery_inverter_w,
            battery_inverter_efficiency=batt_spec["inverter_efficiency"],
        )
    return BatteryConfig(
        nominal_energy_wh=nominal_energy_wh,
        initial_soh=initial_soh,
        lifetime_years=age_limit(batt_spec.get("lifetime_years")),
        inverter_efficiency=inverter_efficiency,
        inverter_ac_capacity_w=inverter_ac_capacity_w,
        enable_replacement=enable_replacement,
        ac_output_scale=ac_output_scale,
        site_import_limit_w=site_import_limit_w,
        site_export_limit_w=site_export_limit_w,
        replacement_state=replacement_state,
        **configured,
    )


def _pack(batt_spec: Mapping[str, Any], health_key: str) -> Optional[UsedPack]:
    """The used pack every candidate starts with (``initial_soh``) or buys (``replacement_soh``); None for a new one."""
    soh = batt_spec.get(health_key, 1.0)
    if soh == 1:
        return None
    pack = used_pack(
        soh,
        BatteryHistory(**(batt_spec.get("history") or {})),
        calendar_model=str(batt_spec.get("calendar_model", BatteryConfig.calendar_model)),
        cycle_model=str(batt_spec.get("cycle_model", BatteryConfig.cycle_model)),
        enable_resistance_fade=bool(batt_spec.get("enable_resistance_fade", False)),
        degradation_engine=batt_spec.get("degradation_engine", "native"),
        blast_model=batt_spec.get("blast_model"),
    )
    refuse_expired_pack(pack, batt_spec.get("lifetime_years"), f"battery.{health_key}", "battery.lifetime_years")
    return pack


# The projected metric each first-crossing field is reported under.
_PROJECTED_END_OF_LIFE_METRICS = {
    "first_end_of_life_years": "Projected_First_End_Of_Life_Years",
    "first_end_of_life_action": "Projected_First_End_Of_Life_Action",
    "first_end_of_life_reason": "Projected_First_End_Of_Life_Reason",
    "first_end_of_life_trigger": "Projected_First_End_Of_Life_Trigger",
    "first_end_of_life_soh_pct": "Projected_First_End_Of_Life_SOH_%",
}


def _battery_power_limit(battery: Mapping[str, Any]) -> Dict[str, Any]:
    """The power limits every candidate's battery runs with; an unbounded C-rate is written "inf"."""
    rate = battery.get("power_limit_c_rate")
    if rate is not None:
        rate = float(rate)
    rate = default_power_limit_c_rate(
        rate,
        str(battery.get("coupling", "dc")),
        battery.get("max_charge_power_w"),
        battery.get("max_discharge_power_w"),
    )
    limits = {key: battery.get(key) for key in ("max_charge_power_w", "max_discharge_power_w")}
    return {
        "power_limit_c_rate": "inf" if rate is not None and math.isinf(rate) else rate,
        **{key: None if value is None else float(value) for key, value in limits.items()},
    }


def _battery_degradation_model(battery: Mapping[str, Any]) -> Dict[str, Any]:
    """The ageing model the study scores its batteries with, for the provenance."""
    engine = str(battery.get("degradation_engine", "native"))
    return {
        "degradation_engine": engine,
        "calendar_model": str(battery.get("calendar_model", BatteryConfig.calendar_model))
        if engine == "native"
        else None,
        "cycle_model": str(battery.get("cycle_model", BatteryConfig.cycle_model)) if engine == "native" else None,
        "blast_model": battery.get("blast_model") if engine == "blast" else None,
    }


def _battery_replacement_treatment(
    battery: Mapping[str, Any], costs: Optional[Mapping[str, Any]] = None
) -> Dict[str, Any]:
    """How projected scoring treats battery replacement, for the provenance.

    ``allow_terminal_replacement`` is the configured policy for the final
    period; the earlier years' internal permission is not the user's setting.
    ``replacement_min_remaining_years`` is the configured minimum service
    time of a new pack, measured to the end of the project.
    ``enable_replacement = false`` skips every swap. An AC-coupled study
    also records its battery inverter's settings and price from ``costs``
    (ADR 0004 C14); each candidate's resolved rating is a result column.
    """
    treatment: Dict[str, Any] = {
        "method": "simulated_yearly_state_propagation",
        "description": "Projected scoring simulates every year and records actual replacement events.",
        "higher_fidelity_basis": "App multiyear SOH propagation",
        "enable_replacement": bool(battery.get("enable_replacement", True)),
        "lifetime_years": battery.get("lifetime_years", NEVER_REPLACED),
        "allow_terminal_replacement": bool(battery.get("allow_terminal_replacement", True)),
        "replacement_min_remaining_years": float(battery.get("replacement_min_remaining_years", 0.0)),
        "skipped_replacement_action": str(battery.get("skipped_replacement_action", "keep")),
        "coupling": str(battery.get("coupling", "dc")),
        "terminal_period": (
            "The final degradation period of the last project year: the elapsed one-day window of simulation "
            "steps that ends on the horizon's last step, whole or partial. It is always aged and recorded; "
            "allow_terminal_replacement = false skips only its end-of-life replacement. Every earlier period, "
            "including the close of each earlier project year, replaces as usual."
        ),
        "minimum_service": (
            "In any project year, an end-of-life replacement that would leave the new pack less than "
            "replacement_min_remaining_years of the project to serve is skipped; 0 skips none. "
            'A skipped swap keeps the old pack in service ("keep") or switches it off for the rest of the '
            'project ("retire"), as skipped_replacement_action says.'
        ),
    }
    if battery.get("replacement_decision", "threshold") == "economic":
        # Only an economic study records it, so threshold provenance is unchanged.
        treatment["replacement_decision"] = "economic"
        if battery.get("replacement_delay_to") is not None:
            treatment["replacement_delay_to"] = battery["replacement_delay_to"]
        treatment["economic_decision"] = (
            "At each end-of-life crossing a new pack is bought only if replacing gives the highest Projected_NPV "
            "of replace, keep and retire over the rest of the horizon, each alternative simulated with perfect "
            "information (ADR 0003 E14)."
        )
    if treatment["coupling"] == "ac":
        per_kwh = battery.get("inverter_kw_per_kwh")
        fixed = (costs or {}).get("battery_inverter_cost_fixed", 0.0)
        treatment["battery_inverter"] = {
            "inverter_ac_rating_kw": battery.get("inverter_ac_rating_kw"),
            "inverter_kw_per_kwh": per_kwh,
            "rating_basis": "per kWh of each candidate's nominal capacity" if per_kwh is not None else "fixed",
            "inverter_efficiency": battery.get("inverter_efficiency"),
            "inverter_lifetime_years": battery.get("inverter_lifetime_years"),
            "cost_per_kw": (costs or {}).get("battery_inverter_cost_per_kw"),
            **({"cost_fixed": fixed} if fixed else {}),
            "rating_column": "Battery_Inverter_AC_Rating_kW",
        }
    return treatment


def _summarize_projected_lifetime_metrics(yearly: Union[pd.DataFrame, YearColumns]) -> Dict[str, float]:
    """Summarize lifetime metrics from actual simulated yearly values, as a frame or by column."""
    load = np.asarray(yearly["Load_kWh"], dtype=float)
    production = np.asarray(yearly["PV_Production_kWh"], dtype=float)
    # Load a site limit leaves unserved is not independence, as in the yearly figure.
    imports = np.sum(np.asarray(yearly["Import_kWh"], dtype=float))
    if "Site_Load_Unserved_kWh" in yearly:
        imports += np.sum(np.asarray(yearly["Site_Load_Unserved_kWh"], dtype=float))
    demand = np.sum(np.asarray(site_demand_kwh(yearly), dtype=float))
    lifetime_gi = 100.0 * (1.0 - imports / demand) if demand > 0 else 0.0
    annual_gi = np.asarray(yearly["Grid_Independence_%"], dtype=float)
    total_load = float(np.sum(load))
    annual_zeb = np.divide(production, load, out=np.zeros(len(load), dtype=float), where=load > 0.0)

    return {
        "Projected_Grid_Independence_%": lifetime_gi,
        "Projected_Grid_Independence_Year1_%": float(annual_gi[0]),
        "Projected_Grid_Independence_FinalYear_%": float(annual_gi[-1]),
        "Projected_Grid_Independence_Mean_%": float(np.mean(annual_gi)),
        "Projected_Grid_Independence_Min_%": float(np.min(annual_gi)),
        "Projected_ZEB_Ratio": 0.0 if abs(total_load) < 1e-12 else float(np.sum(production)) / total_load,
        "Projected_ZEB_Ratio_Year1": float(annual_zeb[0]),
        "Projected_ZEB_Ratio_FinalYear": float(annual_zeb[-1]),
        "Projected_ZEB_Ratio_Mean": float(np.mean(annual_zeb)),
        "Projected_ZEB_Ratio_Min": float(np.min(annual_zeb)),
    }


def _projection_rates(fin_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """The ``financials`` rates and inverter life as ``cost_analysis_projection`` arguments (ADR 0003 E2, E15).

    ``fin_cfg`` is the ``financials`` table of :func:`resolve_optimization_config`,
    which checks the rates against the App's bounds and fills
    ``inflation_rate``, ``sell_price_inflation`` and ``discount_rate``; a raw
    table without them raises ``KeyError``. The escalators stay None when
    unset, so they inherit ``inflation_rate``.
    """

    def optional(key: str) -> Optional[float]:
        value = fin_cfg.get(key)
        return None if value is None else float(value)

    return {
        "inflation_rate": float(fin_cfg["inflation_rate"]),
        "sell_price_inflation": float(fin_cfg["sell_price_inflation"]),
        "import_price_escalation": optional("import_price_escalation"),
        "om_escalation": optional("om_escalation"),
        "replacement_cost_learning": optional("replacement_cost_learning") or 0.0,
        "discount_rate": float(fin_cfg["discount_rate"]),
        "inverter_lifetime_years": fin_cfg.get("inverter_lifetime_years", DEFAULT_INVERTER_LIFETIME_YEARS),
    }


def _owner_metrics(
    money: ProjectedMoney, discount_rate: float, support: Sequence[Support], loan: Optional[Loan]
) -> Dict[str, Any]:
    """A design's yearly return and, with support or a loan, the owner's own money (NaN where undefined)."""

    def owner(schemes: Sequence[Support] = (), borrowed: Optional[Loan] = None) -> FinancedProjection:
        return owner_money(
            money.investment,
            money.savings,
            money.savings_npv,
            money.replacement,
            money.replaced_at,
            discount_rate=discount_rate,
            support=schemes,
            loan=borrowed,
        )

    def number(value: Optional[float]) -> float:
        return np.nan if value is None else float(value)

    metrics: Dict[str, Any] = {"Projected_IRR": number(owner().irr)}
    if support or loan is not None:
        schemes, borrowed, support_limited, loan_limited = fitted_financing(money.investment, support, loan)
        financed = owner(schemes, borrowed)
        metrics.update(
            Projected_Financed_NPV=financed.npv,
            Projected_Financed_Payback_Year=number(financed.payback_year),
            Projected_Financed_IRR=number(financed.irr),
            Projected_Own_Money=financed.own_money,
            Projected_Support_Total=financed.support_total,
            Projected_Loan_Payment_per_Year=financed.loan_payment_per_year,
            Projected_Lowest_Cash_Balance=financed.lowest_cash_balance,
            Projected_Support_Limited=support_limited,
            Projected_Loan_Limited=loan_limited,
        )
    return metrics


def _evaluate_projected_design_metrics(
    *,
    base_dc_power: Union[pd.Series, Sequence[pd.Series], AlignedSimulationInputs],
    pv_params: PVModuleParams,
    batt_spec: Dict[str, Any],
    costs_cfg: Dict[str, Any],
    fin_cfg: Dict[str, Any],
    freq: str,
    years_projection: int,
    degradation_rate: float,
    n_modules: int,
    battery_kwh: float,
    inverter_efficiency: float,
    inverter_ac_capacity_w: Optional[float],
    align_year: Callable[[pd.Series, bool], AlignedSimulationInputs],
    emissions_params: Optional[EmissionsParams] = None,
    return_tables: bool = False,
    execution_backend: str = "python",
    ac_output_scale: float = 1.0,
    tariff: ResolvedTariff | None = None,
    instructions: DispatchInstructions | None = None,
    day_controller: DailyPersistenceController | None = None,
    reference_tariff: ResolvedTariff | None = None,
    reference_import_price_escalation: Optional[float] = None,
    currency: str = DEFAULT_CURRENCY,
    storage_export: ExportSpec | None = None,
    record_restart: bool = False,
    restart_from: tuple[RestartRecord, bool] | None = None,
    starting_pack: Optional[UsedPack] = None,
    replacement_pack: Optional[UsedPack] = None,
    support: Sequence[Support] = (),
    loan: Optional[Loan] = None,
    export_tax: Optional[ExportTax] = None,
) -> Dict[str, Any]:
    """Evaluate one design over the projected horizon using production engines.

    Every year runs as a summary from aligned inputs, as Monte Carlo runs
    its years: the same physics and the same reductions as a run with
    per-step frames, without building the frames. ``align_year(dc, has_battery)``
    aligns one year's DC output with the load and, with a battery, the
    temperature; None aligns all three with :func:`align_simulation_inputs`.

    ``base_dc_power`` is normally one weather year, repeated for every
    projected year and scaled by PV degradation. Passing a sequence of series
    instead runs a real weather sequence, one entry per projected year, so a
    study can keep observed inter-annual variability rather than repeating a
    single year. The sequence must have exactly ``years_projection`` entries.
    A one-year sequence is equivalent to passing that series directly. One
    weather year already aligned with the load and temperature is repeated in
    the same way.

    A ``reference_tariff``, resolved on the tariff's calendar, prices the
    no-system household, so ``Projected_NPV`` is the saving against it. Its
    cost escalates at ``reference_import_price_escalation``; None uses the
    ``financials`` import escalation.

    ``record_restart`` adds the projection's restart record to the metrics, as
    ``_restart_record``. ``restart_from``, the record of an earlier run of the
    same design and whether this run has another end-of-life rule, simulates
    only the years that :func:`~breos.projection.restart_year` names.
    """
    aligned_year = base_dc_power if isinstance(base_dc_power, AlignedSimulationInputs) else None
    dc_by_year: Sequence[pd.Series] = ()
    if isinstance(base_dc_power, pd.Series):
        dc_by_year = [base_dc_power] * years_projection
    elif not isinstance(base_dc_power, AlignedSimulationInputs):
        dc_by_year = list(base_dc_power)

    cost_params = cost_params_from_config(costs_cfg, fin_cfg)
    battery_inverter_w = _battery_inverter_ac_capacity_w(batt_spec, battery_kwh)
    sized_keys = sorted(cost_params.size_prices)
    cost_params, used_prices = price_for_system(
        cost_params,
        n_modules=n_modules,
        module_power_w=pv_params.Mpp,
        battery_capacity_wh=battery_kwh * 1000.0,
        battery_inverter_ac_capacity_w=battery_inverter_w,
    )
    costs = calculate_costs(
        n_modules=n_modules,
        module_power_w=pv_params.Mpp,
        battery_capacity_wh=battery_kwh * 1000.0,
        cost_params=cost_params,
        # The App's price, unless battery.replacement_cost sets one (ADR 0003 E4).
        replacement_cost_each=batt_spec.get("replacement_cost"),
        replacement_cost_per_kwh=batt_spec.get("replacement_cost_per_kwh"),
        battery_coupling=batt_spec.get("coupling", "dc"),
        battery_inverter_ac_capacity_w=battery_inverter_w,
        battery_inverter_own_life=batt_spec.get("inverter_lifetime_years") is not None,
    )
    has_battery = battery_kwh > 0.0
    # The planner needs a battery that dispatch does not treat as absent.
    plans_days = not is_pv_only_dispatch(
        battery_kwh * 1000.0,
        float(batt_spec.get("max_soc", DEFAULT_MAX_SOC)),
        float(batt_spec.get("min_soc", DEFAULT_MIN_SOC)),
    )
    battery_export = has_battery and instructions is not None and instructions.export_soc_floor is not None
    site_limited = storage_export is not None and storage_export.has_site_limit
    site_import_limit_w, site_export_limit_w = (
        (math.inf, math.inf) if storage_export is None else storage_export.site_limits_w
    )
    # Checked by resolve_optimization_config.
    degradation_engine, blast_model = batt_spec.get("degradation_engine", "native"), batt_spec.get("blast_model")
    if not has_battery:
        # Without a battery there is nothing to age, and BLAST needs a pack.
        degradation_engine, blast_model = "native", None

    def battery_config(soh_pct: float) -> BatteryConfig:
        return _build_battery_config_from_spec(
            batt_spec,
            nominal_energy_wh=battery_kwh * 1000.0,
            inverter_efficiency=inverter_efficiency,
            initial_soh=soh_pct,
            enable_replacement=bool(batt_spec.get("enable_replacement", True)) and has_battery,
            inverter_ac_capacity_w=inverter_ac_capacity_w,
            ac_output_scale=ac_output_scale,
            site_import_limit_w=site_import_limit_w,
            site_export_limit_w=site_export_limit_w,
            # A copy: the used pack is shared between candidates.
            replacement_state=None
            if replacement_pack is None or not has_battery
            else deepcopy(replacement_pack.degradation_state),
        )

    # One alignment per distinct series; a repeated weather year aligns once.
    aligned_by_series: Dict[int, AlignedSimulationInputs] = {}

    def year_inputs(year_idx: int) -> ProjectionYear:
        degradation_factor = (1.0 - float(degradation_rate)) ** year_idx
        aligned = aligned_year
        if aligned is None:
            series = dc_by_year[year_idx]
            aligned = aligned_by_series.get(id(series))
            if aligned is None:
                aligned = aligned_by_series[id(series)] = align_year(series, has_battery)
        # Scaling after alignment is exact: reindexing only selects elements.
        return ProjectionYear(
            pv_degradation_factor=degradation_factor, aligned=aligned.scaled(pv_factor=degradation_factor)
        )

    initial_carry = used_pack_carry(starting_pack) if has_battery else None
    economic = has_battery and batt_spec.get("replacement_decision", "threshold") == "economic"
    boundaries: Optional[list[YearBoundary]] = [] if economic else None
    restart = None
    if restart_from is not None:
        saved, new_rule = restart_from
        # Built, because the spec can leave the threshold out.
        battery = battery_config(100.0)
        year = restart_year(
            saved,
            min_remaining_years=battery.replacement_min_remaining_years,
            eol_percentage=battery.eol_percentage,
            lifetime_years=battery.lifetime_years,
            new_end_of_life_rule=new_rule,
        )
        restart = (saved, year)

    def run(replacement_limit: tuple[int, str] | None, swap_plan: SwapPlan | None = None) -> ProjectionRun:
        return project_years(
            years_projection,
            year_inputs,
            battery_config=battery_config,
            freq=freq,
            has_battery=has_battery,
            execution_backend=execution_backend,
            degradation_engine=degradation_engine,
            blast_model=blast_model,
            initial_carry=initial_carry,
            tariff=tariff,
            instructions=instructions if has_battery else None,
            day_controller=day_controller if plans_days else None,
            reference_tariff=reference_tariff,
            # A one-design evaluation reports its compile cost, as an App run does.
            observe_jit_per_year=return_tables,
            replacement_limit=replacement_limit,
            swap_plan=swap_plan,
            boundaries=boundaries if swap_plan is None else None,
            storage_export=storage_export,
            battery_export=battery_export,
            site_limited=site_limited,
            record_restart=record_restart,
            restart_from=restart,
            rows_only=not return_tables,
        )

    def value(projection: ProjectionRun) -> tuple[pd.DataFrame, pd.DataFrame]:
        # Priced here, as App and Monte Carlo price theirs (ADR 0003 E4, E7).
        yearly = price_year_rows(projection.yearly_df, costs)
        return yearly, cost_analysis_projection(
            yearly_summary_df=yearly,
            costs=costs,
            num_years=years_projection,
            **_projection_rates(fin_cfg),
            export_tax=export_tax,
            battery_inverter_lifetime_years=batt_spec.get("inverter_lifetime_years"),
            emissions_params=emissions_params,
            currency=currency,
            baseline_import_price_escalation=reference_import_price_escalation,
        )

    def money_of(projection: ProjectionRun) -> ProjectedMoney:
        # From the rows when they allow it; the frames give the same figures.
        money = projected_money(
            projection.year_rows,
            costs,
            **_projection_rates(fin_cfg),
            export_tax=export_tax,
            battery_inverter_lifetime_years=batt_spec.get("inverter_lifetime_years"),
            emissions_params=emissions_params,
            baseline_import_price_escalation=reference_import_price_escalation,
        )
        return money_from_frames(*value(projection.with_frame())) if money is None else money

    if economic:
        # Each swap is decided on the Projected_NPV the search optimises (ADR 0003 E14).
        delay_to = batt_spec.get("replacement_delay_to")

        def npv(branch: ProjectionRun) -> float:
            return float(money_of(branch).savings_npv[-1])

        if delay_to is None:
            projection = decide_replacements(run, npv)
        else:
            healths = swap_healths(battery_config(100.0).eol_percentage, delay_to)
            projection = decide_delayed_replacements(run, npv, healths)
    else:
        projection = run(None)
    if return_tables:
        yearly_summary_df, cost_projection = value(projection)
        money = money_from_frames(yearly_summary_df, cost_projection)
    else:
        money = money_of(projection)
    yearly = money.columns

    def at_year(name: str, position: int) -> float:
        return float(np.asarray(yearly[name])[position])

    total_replacements = projection.total_replacements
    current_soh = float(projection.carry.soh_pct)
    payback_year, payback_interpolated = money.payback_year, money.payback_year_interpolated
    metrics: Dict[str, Any] = {
        **_summarize_projected_lifetime_metrics(yearly),
        "Projected_NPV": float(money.savings_npv[-1]),
        "Projected_Payback_Year": float(payback_year) if payback_year is not None else np.nan,
        "Projected_Payback_Year_Interpolated": payback_interpolated if payback_interpolated is not None else np.nan,
        "Projected_Initial_Cost": float(costs["total_initial_cost"]),
        # Each price by size at this design's size, NaN for equipment it has not.
        **{f"Projected_Unit_Price_{key}": used_prices.get(key, {}).get("price_per_unit", np.nan) for key in sized_keys},
        # An AC-coupled study's battery inverter, per candidate (ADR 0004 C14).
        **(
            {
                "Battery_Inverter_AC_Rating_kW": float(battery_inverter_w or 0.0) / 1000.0,
                "Projected_Battery_Inverter_Cost": float(costs["battery_inverter_cost"]),
            }
            if batt_spec.get("coupling", "dc") == "ac"
            else {}
        ),
        "Projected_Replacement_Cost_T0_Prices": float(money.total_replacement_cost),
        "Projected_Inverter_Replacement_Cost_T0_Prices": float(money.total_inverter_replacement_cost),
        "Projected_Total_Replacements": int(total_replacements),
        "Projected_Final_SOH_%": float(current_soh),
        # The first end-of-life crossing (ADR 0003 E11); NaN and None without one.
        **{
            _PROJECTED_END_OF_LIFE_METRICS[name]: value
            for name, value in first_end_of_life_metrics(projection.end_of_life_events).items()
        },
        "Projected_PV_Production_Year1_kWh": at_year("PV_Production_kWh", 0),
        "Projected_PV_Production_FinalYear_kWh": at_year("PV_Production_kWh", -1),
        "Projected_PV_DC_Year1_kWh": at_year("PV_DC_Generation_kWh", 0),
        "Projected_PV_DC_FinalYear_kWh": at_year("PV_DC_Generation_kWh", -1),
        "Projected_PV_DC_Curtailed_Year1_kWh": at_year("Curtailment_DC_kWh", 0),
        "Projected_Inverter_Loss_Year1_kWh": at_year("Inverter_Loss_kWh", 0),
        "Projected_LCOE_per_kWh": float(money.lcoe_per_kwh),
        **_owner_metrics(money, float(fin_cfg["discount_rate"]), support, loan),
    }
    if storage_export is not None:
        metrics.update(
            Projected_PV_Export_Year1_kWh=at_year("PV_Export_kWh" if "PV_Export_kWh" in yearly else "Export_kWh", 0),
            Projected_Battery_Export_Year1_kWh=at_year("Battery_Export_kWh", 0)
            if "Battery_Export_kWh" in yearly
            else 0.0,
            Projected_Battery_Export_Revenue_Year1=(
                at_year("Battery_Export_Revenue", 0) if "Battery_Export_Revenue" in yearly else 0.0
            ),
        )
        if site_limited:
            metrics.update(
                Projected_Site_Load_Unserved_Year1_kWh=at_year("Site_Load_Unserved_kWh", 0),
                Projected_Site_PV_DC_Curtailed_Year1_kWh=at_year("Site_PV_DC_Curtailed_kWh", 0),
            )
    if batt_spec.get("replacement_decision", "threshold") == "economic":
        # What the threshold rule would have scored, and the projections the decision ran besides it.
        # A design without a battery has nothing to decide, but reports both: a search scores it
        # beside designs with one, and pymoo needs every metric from every candidate.
        decision = projection.replacement_decision or {
            "threshold_npv": metrics["Projected_NPV"],
            "extra_projections": 0,
        }
        metrics["Projected_Threshold_Rule_NPV"] = float(decision["threshold_npv"])
        metrics["Projected_Replacement_Decision_Projections"] = int(decision["extra_projections"]) + 1
    if money.co2_total_kg is not None and money.co2_self_consumed_kg is not None:
        metrics.update(
            Projected_CO2_Avoided_Total_kg=money.co2_total_kg,
            Projected_CO2_Avoided_SelfConsumed_kg=money.co2_self_consumed_kg,
        )
    if return_tables:
        metrics["_yearly_summary_df"] = yearly_summary_df
        metrics["_cost_projection_df"] = cost_projection
        metrics["_jit_cache_states"] = list(projection.jit_cache_states)
    if record_restart:
        metrics["_restart_record"] = projection.restart_record
    return metrics


@dataclass(frozen=True)
class _OptimizationTariff:
    """A study's resolved tariffs, smart-charging instructions and export settings."""

    # The config's resolved currency, of every money input and column.
    currency: str
    tariff: ResolvedTariff | None = None
    instructions: DispatchInstructions | None = None
    # Plans each day of each design that has a battery, in place of the instructions.
    day_controller: DailyPersistenceController | None = None
    smart_charging: Dict[str, Any] | None = None
    # The no-system reference tariff and its configured escalation (None:
    # the financials import escalation), and its provenance record.
    reference_tariff: ResolvedTariff | None = None
    reference_import_price_escalation: float | None = None
    reference_record: Dict[str, Any] | None = None
    export: ExportSpec | None = None

    def provenance(self) -> Dict[str, Any]:
        # Every money column is in this currency; BREOS does not convert.
        record: Dict[str, Any] = {
            "result_schema_version": RESULT_SCHEMA_VERSION,
            "breos_version": package_version(),
            "currency": self.currency,
        }
        if self.tariff is not None:
            year = self.tariff.index.tz_convert(self.tariff.timezone)[0].year
            record["tariff"] = tariff_provenance(self.tariff, calendar_year=year)
            if self.export is not None and self.export.prices:
                record["tariff"]["storage_export_prices"] = self.export.record()["prices"]
        if self.export is not None and self.export.has_site_limit:
            record["site_connection"] = self.export.site_limit_record()
        if self.reference_record is not None:
            record["reference_tariff"] = dict(self.reference_record)
        if self.smart_charging is not None:
            record["smart_charging"] = dict(self.smart_charging)
        return record


def _resolve_optimization_tariff(
    config: dict[str, Any],
    index: pd.DatetimeIndex,
    battery_kwh: float,
    battery_key: str = "battery_kwh",
    *,
    execution_backend: str,
) -> _OptimizationTariff:
    """Adapt the optimizer's config to the shared tariff and dispatch validation.

    ``battery_kwh`` is the largest battery the entry point can install: the
    design's for a fixed design, ``constraints.max_battery_kwh`` for a search;
    ``battery_key`` names which, for the error when it is zero.
    The instructions are resolved once, on the tariff's calendar, and replayed
    every project year, as App does; the daily planner decides anew for each
    candidate. A candidate without a battery ignores both. A ``[reference_tariff]`` is resolved on the same calendar and
    prices the no-system household of every candidate.
    """
    from breos.app_config import resolve_reference_tariff_spec, resolve_tariff_controls, resolve_tariff_spec

    timezone = config["location"]["timezone"]
    resolution = config["simulation"]["resolution"]
    spec = resolve_tariff_spec(
        {"tariff": config["tariff"], "costs": config["costs"], "resolution": resolution},
        timezone,
    )
    refuse_price_file(spec, "by the optimizer")
    reference_spec = resolve_reference_tariff_spec(
        {"reference_tariff": config.get("reference_tariff"), "resolution": resolution}, timezone, config["currency"]
    )
    battery = config["battery"]
    controls = config["smart_charging"]
    battery_window = {}
    battery_rte = None
    if controls and controls.get("export_periods"):
        battery_window = {
            "battery_min_soc": float(battery.get("min_soc", DEFAULT_MIN_SOC)),
            "battery_max_soc": float(battery.get("max_soc", DEFAULT_MAX_SOC)),
        }
        if controls.get("charge_periods"):
            battery_rte = float(battery.get("charge_efficiency", DEFAULT_CHARGE_EFFICIENCY)) * float(
                battery.get("discharge_efficiency", DEFAULT_DISCHARGE_EFFICIENCY)
            )
    smart_charging, _, export = resolve_tariff_controls(
        {
            "smart_charging": controls,
            "export": config["export"],
            "battery_kwh": battery_kwh,
            **battery_window,
            "battery_rte": battery_rte,
            "battery_coupling": battery["coupling"],
            "battery_inverter_efficiency": battery["inverter_efficiency"],
            "inverter_efficiency": config["inverter_efficiency"],
        },
        spec,
        battery_key,
    )
    tariff = spec.resolve(index, timezone) if spec is not None else None
    reference: Dict[str, Any] = {}
    if reference_spec is not None:
        reference_tariff = reference_spec.resolve(index, timezone)
        configured = reference_spec.import_price_escalation
        effective = (
            configured
            if configured is not None
            else projection_rates_record(_projection_rates(config["financials"]))["import_price_escalation"]
        )
        reference = {
            "reference_tariff": reference_tariff,
            "reference_import_price_escalation": configured,
            "reference_record": reference_tariff_provenance(
                reference_tariff,
                calendar_year=reference_tariff.index.tz_convert(reference_tariff.timezone)[0].year,
                import_price_escalation=effective,
            ),
        }
    instructions = day_controller = controls_record = None
    if smart_charging is not None and smart_charging.mode in PLANNER_MODES:
        assert tariff is not None
        day_controller = DailyPersistenceController.for_run(
            smart_charging, tariff, freq=resolution, execution_backend=execution_backend
        )
        controls_record = daily_persistence_provenance(smart_charging, tariff)
    elif smart_charging is not None:
        instructions = resolve_instructions(smart_charging, tariff)
        if instructions is not None and tariff is not None:
            controls_record = smart_charging_provenance(smart_charging, instructions, tariff)
    return _OptimizationTariff(
        tariff=tariff,
        currency=config["currency"],
        export=export,
        instructions=instructions,
        day_controller=day_controller,
        smart_charging=controls_record,
        **reference,
    )


def _site_location(location: dict[str, Any]) -> Any:
    """Build the pvlib site the optimizer simulates from a resolved [location], the way App does.

    Without an ``altitude`` key pvlib looks the elevation up from the
    coordinates, exactly as App's ``Location(lat, lon, tz=...)`` does. The
    elevation sets the air pressure behind the refraction correction of the
    solar position.
    """
    from pvlib.location import Location

    altitude = location["altitude"]
    return Location(
        float(location["latitude"]),
        float(location["longitude"]),
        tz=location["timezone"],
        altitude=None if altitude is None else float(altitude),
        name=str(location["name"]),
    )


def _prepare_study_weather(weather: pd.DataFrame, config: dict[str, Any], loc_obj: Any) -> pd.DataFrame:
    """Fill a GHI-only split and resample hourly weather, with App's helpers and policies.

    With ``simulation.irradiance_decomposition`` set, GHI-only weather gets
    DNI and DHI from that pvlib model first, at the weather's own resolution
    and with the configured ``solar_position``, as App does.

    The site's altitude is passed through, so a configured ``location.altitude``
    sets the clear-sky model as it sets the PV model; without one it is the
    same pvlib lookup App's resampling makes. Weather already at the study
    resolution is returned unchanged.
    """
    decomposition = config["simulation"].get("irradiance_decomposition")
    if decomposition is not None and needs_decomposition(weather):
        # The 15-minute resampler moves right-labelled hourly means to their
        # interval starts, where the PV model then places the sun. Relabel
        # first in that case, as App does, so the decomposition uses the
        # same sun; weather that is not resampled keeps its labels.
        resampled = str(config["simulation"]["resolution"]) == "15min" and isinstance(weather.index, pd.DatetimeIndex)
        if resampled and weather_step(cast(pd.DatetimeIndex, weather.index)) == pd.Timedelta(hours=1):
            weather = relabel_right_labeled_interval_means(weather.sort_index())
        weather = decompose_ghi(
            weather,
            loc_obj,
            decomposition,
            solar_position=config.get("solar_position", DEFAULT_SOLAR_POSITION),
        )
    return resample_hourly_weather(
        weather,
        str(config["simulation"]["resolution"]),
        latitude=loc_obj.latitude,
        longitude=loc_obj.longitude,
        resample=resample_to_15min,
        irradiance_resampling=config["simulation"]["irradiance_resampling"],
        altitude=loc_obj.altitude,
    )


def _utc_offsets(index: pd.DatetimeIndex) -> pd.TimedeltaIndex:
    """UTC offset at each weather step. Naive weather is read as UTC."""
    utc = index.tz_convert(None) if index.tz is not None else index
    return index.tz_localize(None) - utc


def _seconds_into_hour(index: pd.DatetimeIndex, timezone: Optional[str] = None) -> np.ndarray:
    """The distinct seconds past the whole hour of the stamps, on the UTC clock or on ``timezone``'s.

    A naive stamp counts as UTC, as the energy balance reads it.
    """
    aware = index if index.tz is not None else index.tz_localize("UTC")
    wall = aware.tz_convert(timezone or "UTC").tz_localize(None)
    return np.unique(np.asarray((wall - pd.Timestamp(0)) // pd.Timedelta(seconds=1), np.int64) % 3600)


def _require_load_on_weather_steps(
    tmy_data: pd.DataFrame, grid: pd.DatetimeIndex, houseload: pd.DataFrame, config: dict[str, Any]
) -> None:
    """Refuse a load profile that has no value at some of the weather's steps, before any PV model run.

    The energy balance looks the load up at each weather step, after moving it
    onto the simulated year by whole years, which keeps every stamp's position
    within its UTC hour. A step whose position no load stamp shares can never
    find a value, so the run would fail at the first scored design. Loads
    stamped on whole local hours are App's load, and get App's refusal.
    """
    if not isinstance(houseload.index, pd.DatetimeIndex) or not isinstance(grid, pd.DatetimeIndex):
        return
    if not len(houseload.index) or not len(grid):
        return
    missing = np.setdiff1d(_seconds_into_hour(grid), _seconds_into_hour(houseload.index))
    if not missing.size:
        return
    timezone = str(config["location"]["timezone"])
    if _seconds_into_hour(houseload.index, timezone).tolist() == [0]:
        # App's check reads a timezone-aware index; a naive weather stamp counts as UTC.
        weather_index = cast(pd.DatetimeIndex, tmy_data.index)
        if weather_index.tz is None:
            weather_index = weather_index.tz_localize("UTC")
        require_hourly_weather_on_local_hours(
            pd.DataFrame(index=weather_index), str(config["simulation"]["resolution"]), timezone
        )
    past = ", ".join(f"{seconds // 60}:{seconds % 60:02d}" for seconds in missing[:6].tolist())
    raise ValueError(
        f"The weather has steps at {past} (minutes:seconds) past each UTC hour, where the load profile "
        "has no value, so the load cannot be aligned with the weather. "
        "Supply a load profile stamped on the weather's steps."
    )


# The azimuths of an East-West layout: the first array faces east, the second west.
EAST_WEST_AZIMUTHS = (90.0, 270.0)


def _layout_arrays(layout: str, n_modules: int, tilt: Any, azimuth: Any) -> list[Tuple[int, Any, Any]]:
    """The arrays of one design, as ``(modules, tilt, azimuth)``.

    A ``"single"`` layout is one array. An ``"east_west"`` layout puts
    floor(n / 2) modules at azimuth 90 and the rest at 270, both at ``tilt``,
    so the extra module of an odd count faces west. This is the split of the
    exhaustive lattice the upcoming publication compares the search with. An
    empty array is dropped, as the App drops one, unless every array is empty.
    A ``"tracker"`` layout is one array whose ``tilt`` and ``azimuth`` are None.
    """
    if layout in ("single", TRACKER_LAYOUT):
        return [(int(n_modules), tilt, azimuth)]
    if layout != "east_west":
        raise ValueError(f"layout must be one of: {', '.join(LAYOUTS)}; got {layout!r}")
    east = int(n_modules) // 2
    arrays = [(east, tilt, EAST_WEST_AZIMUTHS[0]), (int(n_modules) - east, tilt, EAST_WEST_AZIMUTHS[1])]
    return [array for array in arrays if array[0] > 0] or arrays[:1]


def _layout_dc_production(
    arrays: Sequence[Tuple[int, Any, Any]], array_dc: Callable[[int, Any, Any], pd.Series]
) -> pd.Series:
    """The DC output of every array, summed as the App sums ``[[pv_arrays]]``.

    ``array_dc(modules, tilt, azimuth)`` is one array's PV model
    run. The series are added in order with ``fill_value=0``, as
    ``calculate_multi_array_production`` does, so an East-West design gives
    the App's floats.
    """
    total: Optional[pd.Series] = None
    for modules, tilt, azimuth in arrays:
        series = array_dc(modules, tilt, azimuth)
        total = series if total is None else total.add(series, fill_value=0.0)
    if total is None:
        raise ValueError("a design needs at least one PV array")
    return total


def _exact_key(value: Any) -> Any:
    """``value`` as a key that tells apart any two values a PV run could tell apart, -0.0 and 0.0 included."""
    if value is None:
        return None
    return type(value).__name__, np.float64(value).tobytes()


# The losses _apply_pvwatts_loss_series takes off in turn when a study overrides none.
_DEFAULT_LOSS_PERCENTS = tuple(float(value) for value in resolve_pvwatts_losses(None)["components_pct"].values())
# With these the PV model returns the module power it starts the losses from.
_NO_PV_LOSSES = dict.fromkeys(DEFAULT_PVWATTS_LOSSES, 0.0)


class _ArrayDcCache:
    """One module's DC power before losses, by weather frame and orientation, kept up to ``max_values`` floats.

    Designs of one search share orientations: those that differ only in
    battery size or module count share all of them.
    A pickled cache arrives empty, so a pool worker starts its own. A
    lock guards the store, for runners that score designs on threads; two
    threads may both compute a missing array, and the first stored is kept.
    """

    def __init__(self, max_values: int = 16_000_000) -> None:
        self.max_values = max_values
        self.entries: "OrderedDict[Tuple[Any, ...], pd.Series]" = OrderedDict()
        self.values = 0
        self.lock = threading.Lock()

    def __reduce__(self) -> Tuple[Any, ...]:
        return (_ArrayDcCache, (self.max_values,))

    def get(self, key: Tuple[Any, ...], compute: Callable[[], pd.Series]) -> pd.Series:
        """The series stored under ``key``, computed and stored first if it is not there."""
        with self.lock:
            series = self.entries.get(key)
            if series is not None:
                self.entries.move_to_end(key)
                return series
        series = compute()
        with self.lock:
            stored = self.entries.get(key)
            if stored is not None:
                self.entries.move_to_end(key)
                return stored
            self.entries[key] = series
            self.values += len(series)
            # The oldest go first, and a series larger than the bound is not kept.
            while self.values > self.max_values:
                _, dropped = self.entries.popitem(last=False)
                self.values -= len(dropped)
        return series


# The problem a search's pool worker scores designs with, installed once per
# worker so its study, and the study's caches, last across tasks.
_WORKER_PROBLEM: Any = None


def _initialize_search_worker(problem: Any) -> None:
    """Initialise a search pool worker: one native thread, then its copy of the problem."""
    global _WORKER_PROBLEM
    if multiprocessing.parent_process() is not None:
        # Ctrl-C reaches every process of the terminal. The parent alone handles it and stops the pool.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    limit_worker_threads()
    _WORKER_PROBLEM = problem


def _score_in_worker(task: Tuple[np.ndarray, Tuple[Any, ...], Dict[str, Any]]) -> Dict[str, Any]:
    """One design's ``out`` record, scored by the worker's own problem."""
    return _score_design(_WORKER_PROBLEM, task)


def _score_design(problem: Any, task: Tuple[np.ndarray, Tuple[Any, ...], Dict[str, Any]]) -> Dict[str, Any]:
    x, args, kwargs = task
    out: Dict[str, Any] = {}
    problem._evaluate(x, out, *args, **kwargs)
    return out


class _WorkerPoolRunner:
    """An elementwise runner that sends a pool only the design vectors.

    pymoo's ``StarmapParallelization`` pickles the problem with every task,
    and each copy arrives with an empty PV DC cache and no study calendars.
    Here every worker keeps the problem :func:`_initialize_search_worker`
    installed, so designs that share an array reuse its DC output in that
    worker. The scores do not depend on which worker computes them.
    """

    def __init__(self, pool: Any) -> None:
        self.pool = pool

    def __call__(self, f: Any, X: np.ndarray) -> list[Dict[str, Any]]:
        return list(self.pool.map(_score_in_worker, [(x, f.args, f.kwargs) for x in X]))


class _RestartFileRunner:
    """An elementwise runner that saves each new design to a restart file and restarts each saved one.

    Only the parent process calls it, so only the parent uses the file.
    Workers get and return packed records, and each call stores its new
    designs as one batch. ``pool`` is None for a search without workers.
    With ``earlier``, the file of a study with a shorter horizon or another
    end-of-life rule, a design new to ``file`` starts from its record there.
    """

    def __init__(self, file: RestartFile, pool: Any, earlier: RestartFile | None = None) -> None:
        self.file = file
        self.pool = pool
        self.earlier = earlier
        self.saved = set(file.names())
        self.saved_earlier = set() if earlier is None else set(earlier.names())
        self.n_restarted = 0

    def __call__(self, f: Any, X: np.ndarray) -> list[Dict[str, Any]]:
        # The design vector, exactly: repr gives back every bit of a float.
        names = [",".join(repr(float(value)) for value in x) for x in X]
        tasks = []
        for name, x in zip(names, X, strict=True):
            source = self.file if name in self.saved else self.earlier if name in self.saved_earlier else None
            restart = {
                "saved_record": None if source is None else source.read_packed(name),
                "record_restart": name not in self.saved,
                "new_end_of_life_rule": source is not None and source.new_end_of_life_rule,
            }
            tasks.append((x, f.args, {**f.kwargs, **restart}))
        if self.pool is None:
            records = [_score_design(f.problem, task) for task in tasks]
        else:
            records = self.pool.map(_score_in_worker, tasks)
        # Out of the records here: they stay in memory for the whole search.
        new = [
            (name, record.pop("_restart_record"))
            for name, record in zip(names, records, strict=True)
            if name not in self.saved
        ]
        self.file.write(new, used=names)
        self.n_restarted += len(names) - len(new)
        return records


@contextmanager
def _search_workers(problem: Any, n_procs: int) -> Iterator[Any]:
    """The pool that scores ``problem``'s designs, or None for one process. An error stops it at once."""
    pool = None
    runner = problem.elementwise_runner
    if n_procs > 1:
        pool = multiprocessing.Pool(n_procs, initializer=_initialize_search_worker, initargs=(problem,))
        problem.elementwise_runner = _WorkerPoolRunner(pool)
    try:
        yield pool
    except BaseException:
        if pool is not None:
            # close() and join() would first wait for the designs still in work.
            pool.terminate()
        raise
    finally:
        problem.elementwise_runner = runner
        if pool is not None:
            pool.close()
            pool.join()


# eq=False: a study is compared by identity; its frames have no truth value.
@dataclass(frozen=True, eq=False)
class _DesignStudy:
    """What every design of one study shares, resolved once: the site, weather, pricing and models.

    :class:`SolarDesignProblem` scores many designs on one study and
    :func:`evaluate_projected_design` scores one; both score through
    :meth:`score`. Nothing in it depends on the design, so a search may score
    its designs in any order, or in worker processes, from the same study.
    """

    config: Dict[str, Any]
    location: Any
    weather: pd.DataFrame
    # One prepared frame per project year, or None to repeat ``weather``.
    weather_by_year: Optional[Tuple[pd.DataFrame, ...]]
    houseload: pd.DataFrame
    pricing: _OptimizationTariff
    pv_params: PVModuleParams
    module_area_m2: float
    model_options: Mapping[str, Any]
    dc_ac_ratio: float
    emissions_params: Optional[EmissionsParams]
    # On the weather grid, which every design's PV output is indexed on.
    temperature_series: pd.Series
    battery_replacement_treatment: Dict[str, Any]
    execution_backend: str
    solar_position: Dict[str, Any]
    # The used battery every design starts with and the one it buys, computed
    # once for the study and its workers; None for a new one.
    starting_pack: Optional[UsedPack] = None
    replacement_pack: Optional[UsedPack] = None
    dc_cache: _ArrayDcCache = field(default_factory=_ArrayDcCache, repr=False)
    # The study calendar with its aligned load and temperature, keyed by
    # whether the design has a battery (a PV-only run reads 25 C).
    calendars: Dict[bool, AlignedSimulationInputs] = field(default_factory=dict, repr=False)

    @classmethod
    @solar_position_warning_scope()
    def resolve(
        cls,
        tmy_data: pd.DataFrame,
        houseload: Union[pd.DataFrame, pd.Series],
        config: Dict[str, Any],
        *,
        battery_kwh: float,
        battery_key: str = "battery_kwh",
        execution_backend: str,
        weather_by_year: Optional[Sequence[pd.DataFrame]] = None,
        resolve_solar_position: bool = False,
        installs_battery: bool = True,
    ) -> "_DesignStudy":
        """Prepare a study from a resolved config.

        ``battery_kwh`` is the largest battery the study installs, which
        decides whether smart charging may run; ``battery_key`` names it in
        the error when it is zero. ``installs_battery=False`` says that no
        design has one, whatever the limit allows.
        """
        installs_battery = installs_battery and battery_kwh > 0.0
        location = _site_location(config["location"])
        weather = _prepare_study_weather(tmy_data, config, location)
        frames = None
        if weather_by_year is not None:
            frames = tuple(_prepare_study_weather(frame, config, location) for frame in weather_by_year)
        grid = cast(pd.DatetimeIndex, frames[0].index if frames else weather.index)
        houseload = houseload.to_frame(name="Load") if isinstance(houseload, pd.Series) else houseload
        _require_load_on_weather_steps(tmy_data, grid, houseload, config)
        pricing = _resolve_optimization_tariff(
            config, grid, battery_kwh, battery_key, execution_backend=execution_backend
        )
        if frames is not None and pricing.day_controller is not None:
            raise ValueError("weather_by_year is not supported with smart_charging.mode = 'daily_persistence'")
        years = config["simulation"]["years_projection"]
        if frames is not None and len(frames) != years:
            raise ValueError(f"weather_by_year has {len(frames)} years, expected {years}")
        # Later years reuse the first year's load and temperature by position.
        if frames and len(frames) > 1:
            offsets = _utc_offsets(grid)
            for number, frame in enumerate(frames[1:], start=2):
                index = cast(pd.DatetimeIndex, frame.index)
                if len(index) != len(grid):
                    raise ValueError(
                        f"every weather_by_year frame must produce the same number of timesteps; got {len(index)} against {len(grid)}"
                    )
                # One named zone is one clock, although daylight saving starts on a different date each year.
                if str(index.tz) != str(grid.tz) and not (_utc_offsets(index) == offsets).all():
                    raise ValueError(
                        f"weather_by_year frame {number} must use the time zone of frame 1 ({grid.tz}), "
                        f"or the same UTC offsets; got {index.tz}"
                    )
        pv_cfg = config["pv"]
        if pv_cfg.get("params"):
            pv_params = _pv_params_from_config(pv_cfg["params"])
        else:
            from breos.pv_modules import get_module

            pv_params = get_module(pv_cfg["module"])
        battery = config["battery"]
        model_options = configured_pv_model_kwargs(config)
        solar_position = solar_position_record(
            model_options.get("solar_position", DEFAULT_SOLAR_POSITION),
            frames[0] if frames else weather,
            config["simulation"]["resolution"],
        )
        warn_solar_position_fallback(solar_position["requested"], solar_position["resolved"])
        # Searches share one weather frame. Resolve before sending candidates
        # to workers; a fixed design's sequence still resolves on each year.
        if resolve_solar_position:
            model_options["solar_position"] = solar_position["resolved"]
        return cls(
            config=config,
            location=location,
            weather=weather,
            weather_by_year=frames,
            # Load alignment (timezone- and DST-aware year remapping) happens
            # inside the energy balance, the code path the App uses, so the
            # load keeps its own timestamps.
            houseload=houseload,
            pricing=pricing,
            pv_params=pv_params,
            module_area_m2=_module_area(pv_cfg, pv_params),
            model_options=model_options,
            solar_position=solar_position,
            # The inverter each design pays for is the one that clips its
            # output: nameplate = DC peak / dc_ac_ratio, as App sizes it.
            dc_ac_ratio=cost_params_from_config(config["costs"], config["financials"]).dc_ac_ratio,
            emissions_params=EmissionsParams(**config["emissions"]) if config["emissions"] else None,
            # A weather sequence keeps the representative year's temperatures,
            # so they are restamped onto the sequence's calendar year rather
            # than reindexed across years, where no stamp would match.
            temperature_series=build_battery_temperature_series(
                battery["temperature"],
                grid,
                weather_df=weather,
                indoor_model=location_indoor_model(battery["location"], battery["indoor_model"]),
                align_weather_year=frames is not None,
            ),
            battery_replacement_treatment=_battery_replacement_treatment(battery, config["costs"]),
            execution_backend=execution_backend,
            starting_pack=_pack(battery, "initial_soh") if installs_battery else None,
            replacement_pack=_pack(battery, "replacement_soh") if installs_battery else None,
        )

    def dc_power(self, arrays: Sequence[Tuple[int, Any, Any]]) -> Union[pd.Series, list[pd.Series]]:
        """The DC output of a design's arrays: one series, or one per project year for a weather sequence.

        ``dc_output_scale`` is applied here, before dispatch, so charging,
        clipping and the part-load ratio all respond to it; that is why it is
        the correction to reach for when the model under-predicts.
        """
        scale = self.config["dc_output_scale"]

        def dc_for(frame: pd.DataFrame, frame_index: int) -> pd.Series:
            def array_dc(modules: int, tilt: Any, azimuth: Any) -> pd.Series:
                # Scaling and then losses is the PV model's own order, so the
                # floats are those of a run with this count.
                return _apply_pvwatts_loss_series(self._module_dc(frame, frame_index, tilt, azimuth) * modules)[1]

            series = _layout_dc_production(arrays, array_dc)
            # A copy: a stored series must not take the index set below, nor any later edit.
            return series.copy() if scale == 1.0 else series * scale

        if self.weather_by_year is None:
            return dc_for(self.weather, 0)
        # Every year must land on the same intra-year index, because the load
        # profile and the battery temperature series are aligned to it once.
        reference = dc_for(self.weather_by_year[0], 0)
        series = [reference]
        for frame_index, frame in enumerate(self.weather_by_year[1:], start=1):
            year_dc = dc_for(frame, frame_index)
            year_dc.index = reference.index
            series.append(year_dc)
        return series

    def _module_dc(self, frame: pd.DataFrame, frame_index: int, tilt: Any, azimuth: Any) -> pd.Series:
        """One module's DC output before losses, which every module count at this orientation shares."""
        pv = self.config["pv"]

        def module_dc() -> pd.Series:
            common: Dict[str, Any] = {
                "weather_data": frame,
                "location": self.location,
                "n_modules": 1,
                "pv_params": self.pv_params,
                "freq": self.config["simulation"]["resolution"],
                "loss_overrides": _NO_PV_LOSSES,
                **self.model_options,
            }
            if pv["tracking"] == "fixed":
                return calculate_pv_production_dc(tilt=tilt, surface_azimuth=azimuth, **common)
            tracker = {key: pv[key] for key in _TRACKER_GEOMETRY_KEYS}
            tracker["dual_axis_layout"] = DualAxisLayout.from_mapping(tracker["dual_axis_layout"])
            return calculate_pv_production_dc_tracking(tracking=pv["tracking"], **tracker, **common)

        return self.dc_cache.get((frame_index, _exact_key(tilt), _exact_key(azimuth)), module_dc)

    def _aligned_design(
        self, arrays: Sequence[Tuple[int, Any, Any]], has_battery: bool
    ) -> Optional[AlignedSimulationInputs]:
        """A design's aligned inputs from arrays alone, or None when :meth:`dc_power` has to build them.

        :meth:`dc_power` and :meth:`align_year` do the same operations through
        pandas, on an index that every design of a study shares. The first
        design goes through them and leaves the calendar here. So does any
        output that is not on that calendar or not finite, for the error.
        """
        calendar = self.calendars.get(has_battery)
        if self.weather_by_year is not None or calendar is None:
            return None
        total: Optional[np.ndarray] = None
        for modules, tilt, azimuth in arrays:
            module_dc = self._module_dc(self.weather, 0, tilt, azimuth)
            if module_dc.dtype != np.float64 or not module_dc.index.equals(calendar.index):
                return None
            remaining = module_dc.to_numpy() * modules
            for percent in _DEFAULT_LOSS_PERCENTS:
                remaining = remaining - remaining * (percent / 100.0)
            total = remaining if total is None else total + remaining
        scale = self.config["dc_output_scale"]
        if total is None or not np.isfinite(total).all():
            return None
        return replace(calendar, pv_dc_w=total if scale == 1.0 else total * scale)

    def align_year(self, dc: pd.Series, has_battery: bool) -> AlignedSimulationInputs:
        """One year's DC output on the study calendar; the load and temperature are aligned once per study."""
        calendar = self.calendars.get(has_battery)
        if calendar is not None and len(dc) and dc.index[0] == calendar.index[0] and dc.index[-1] == calendar.index[-1]:
            return calendar.with_pv_dc(dc)
        calendar = align_simulation_inputs(
            dc,
            self.houseload,
            self.temperature_series if has_battery else None,
            freq=self.config["simulation"]["resolution"],
        )
        # Every later design reads these arrays; none may write them.
        calendar.load_w.setflags(write=False)
        calendar.temperature_c.setflags(write=False)
        self.calendars[has_battery] = calendar
        return calendar

    def score(
        self,
        arrays: Sequence[Tuple[int, Any, Any]],
        *,
        n_modules: int,
        battery_kwh: float,
        return_tables: bool = False,
        record_restart: bool = False,
        restart_from: tuple[RestartRecord, bool] | None = None,
    ) -> Dict[str, Any]:
        """The projected metrics of one design: its arrays, module count and battery."""
        config = self.config
        aligned = self._aligned_design(arrays, battery_kwh > 0.0)
        return _evaluate_projected_design_metrics(
            execution_backend=self.execution_backend,
            base_dc_power=self.dc_power(arrays) if aligned is None else aligned,
            pv_params=self.pv_params,
            batt_spec=config["battery"],
            costs_cfg=config["costs"],
            fin_cfg=config["financials"],
            freq=config["simulation"]["resolution"],
            years_projection=int(config["simulation"]["years_projection"]),
            degradation_rate=float(config["pv"]["degradation_rate"]),
            n_modules=n_modules,
            battery_kwh=battery_kwh,
            inverter_efficiency=float(config["inverter_efficiency"]),
            inverter_ac_capacity_w=inverter_ac_capacity_w_for(n_modules * self.pv_params.Mpp, self.dc_ac_ratio),
            emissions_params=self.emissions_params,
            return_tables=return_tables,
            ac_output_scale=config["ac_output_scale"],
            tariff=self.pricing.tariff,
            instructions=self.pricing.instructions,
            day_controller=self.pricing.day_controller,
            reference_tariff=self.pricing.reference_tariff,
            reference_import_price_escalation=self.pricing.reference_import_price_escalation,
            currency=self.pricing.currency,
            align_year=self.align_year,
            starting_pack=self.starting_pack,
            replacement_pack=self.replacement_pack,
            storage_export=self.pricing.export,
            record_restart=record_restart,
            restart_from=restart_from,
            support=self.support,
            loan=self.loan,
            export_tax=configured_export_tax(self.config),
        )

    @property
    def support(self) -> list[Support]:
        return [Support(**table) for table in self.config["support"] or ()]

    @property
    def loan(self) -> Optional[Loan]:
        return None if self.config["loan"] is None else Loan(**self.config["loan"])

    def provenance(self, **extra: Any) -> Dict[str, Any]:
        """The study's provenance record; ``extra`` entries go before the battery replacement treatment."""
        config = self.config
        frames = self.weather_by_year
        engine = str((config.get("battery") or {}).get("degradation_engine", "native"))
        return {
            **self.pricing.provenance(),
            "economics": projection_rates_record(
                {**_projection_rates(config["financials"]), "export_tax": config["export_tax"]}
            ),
            **(
                {
                    "financing": {
                        "support": deepcopy(config["support"]),
                        "loan": deepcopy(config["loan"]),
                        "npv_objective": config["financials"]["npv_objective"],
                    }
                }
                if config["support"] or config["loan"]
                else {}
            ),
            "simulation": dict(config["simulation"]),
            "weather": weather_metadata(self.weather),
            "solar_position": dict(self.solar_position),
            **({"weather_by_year": [weather_metadata(frame) for frame in frames]} if frames is not None else {}),
            "battery_degradation_model": _battery_degradation_model(config.get("battery") or {}),
            "battery_power_limit": _battery_power_limit(config.get("battery") or {}),
            **used_battery_provenance(engine, self.starting_pack, self.replacement_pack),
            **extra,
            "battery_replacement_treatment": dict(self.battery_replacement_treatment),
        }


# Each weather frame computes the sun position, and an "auto" fallback warns
# once for the design, not once per frame or array.
@solar_position_warning_scope()
def evaluate_projected_design(
    tmy_data: pd.DataFrame,
    houseload: pd.DataFrame,
    config: Dict[str, Any],
    *,
    n_modules: int,
    battery_kwh: float,
    tilt: Optional[float] = None,
    azimuth: Optional[float] = None,
    layout: str = "single",
    execution_backend: str = DEFAULT_EXECUTION_BACKEND,
    weather_by_year: Optional[Sequence[pd.DataFrame]] = None,
) -> ProjectedDesignResult:
    """Evaluate one fixed PV-battery design over the projected horizon.

    This is the detailed fixed-design counterpart to projected NSGA-II
    scoring. It uses the same PV, battery, replacement, degradation, and
    economics components as :func:`optimize_system_multi_objective` and
    returns the annual source tables needed for analysis or plotting.

    Args:
        tmy_data: One-year weather DataFrame.
        houseload: One-year load profile.
        config: Nested projected-optimization configuration.
        n_modules: Installed PV module count.
        battery_kwh: Installed nominal battery capacity in kWh.
        tilt: PV surface tilt in degrees, of every array. With
            ``pv.tracking`` in the config the tracker turns the panels, so
            ``tilt``, ``azimuth`` and ``layout`` are left out.
        azimuth: PV surface azimuth in degrees, for the ``"single"`` layout.
            An East-West layout fixes its azimuths, so it takes none.
        layout: ``"single"``, one array at ``tilt`` and ``azimuth``, or
            ``"east_west"``: floor(n_modules / 2) modules at azimuth 90 and
            the rest at 270, the App's ``[[pv_arrays]]`` result for the same
            two arrays. Area, CAPEX and the inverter rating count every
            module.
        weather_by_year: Optional real weather sequence, one frame per
            projected year, replacing the repeated ``tmy_data`` year. Each
            frame is run through the same PV model, and PV degradation still
            applies by project year. ``tmy_data`` is still used for the
            battery temperature series and must remain a representative year;
            its temperatures are restamped onto the calendar year of the
            first sequence frame.
            The sequence length must equal the projected horizon. All frames
            must have the same number of steps and the first frame's time
            zone, or the same UTC offset at each step. Naive timestamps are
            treated as UTC. Later frames take the first frame's steps by
            position, so in a zone with daylight saving the clock change
            can fall a few days apart between years.
        execution_backend: ``"auto"``, ``"python"`` or ``"numba"``. The
            provenance's ``execution`` record holds the backend that ran
            (``execution_backend``) and this request
            (``requested_execution_backend``), as an App run's does. A design
            without a dispatchable battery
            (:func:`breos.execution.is_pv_only_dispatch`) also records the
            PV-only ``dispatch_path``.

    Returns:
        Projected metrics, yearly simulation ledger, and financial ledger.
    """
    # Zero modules is a valid grid corner, not an error: the exhaustive
    # lattice enumerates it so the battery-only slice is measured rather than
    # assumed dominated. It produces no PV, so its inverter rating is zero and
    # its LCOE is undefined.
    if isinstance(n_modules, bool) or not isinstance(n_modules, (int, np.integer)):
        raise ValueError("n_modules must be an integer")
    if n_modules < 0:
        raise ValueError("n_modules must be non-negative")
    if float(battery_kwh) < 0.0:
        raise ValueError("battery_kwh must be non-negative")
    resolved = resolve_optimization_config(config, battery_kwh=float(battery_kwh))
    if resolved["pv"]["tracking"] != "fixed":
        if tilt is not None or azimuth is not None or layout not in ("single", TRACKER_LAYOUT):
            raise ValueError("with pv.tracking the tracker turns the panels; do not pass a tilt, azimuth or layout")
        layout = TRACKER_LAYOUT
    elif tilt is None:
        raise ValueError("fixed panels need a tilt")
    elif layout == "single" and azimuth is None:
        raise ValueError("the single layout needs an azimuth")
    elif layout == "east_west" and azimuth is not None:
        raise ValueError("the east_west layout faces azimuths 90 and 270; do not pass an azimuth")
    elif layout not in LAYOUTS:
        raise ValueError(f"layout must be one of: {', '.join(LAYOUTS)}; got {layout!r}")
    arrays = _layout_arrays(
        layout, int(n_modules), None if tilt is None else float(tilt), None if azimuth is None else float(azimuth)
    )

    # Before the PV production model runs, not after it. Computing a year of
    # irradiance and then failing on a missing import wastes the expensive part
    # and reports the cheap problem late. The request is kept for the
    # provenance: "auto" names neither backend.
    requested_backend = execution_backend
    execution_backend = require_backend(requested_backend)

    study = _DesignStudy.resolve(
        tmy_data,
        houseload,
        resolved,
        battery_kwh=float(battery_kwh),
        execution_backend=execution_backend,
        weather_by_year=weather_by_year,
    )
    # Asked of the battery the dispatch is handed, so the record and the
    # dispatch cannot disagree about whether the design ran PV-only.
    battery = _build_battery_config_from_spec(study.config["battery"], nominal_energy_wh=float(battery_kwh) * 1000.0)
    execution = backend_provenance(
        execution_backend,
        pv_only=is_pv_only_dispatch(battery.nominal_energy_wh, battery.max_soc, battery.min_soc),
        requested=requested_backend,
    )
    raw_metrics = study.score(arrays, n_modules=int(n_modules), battery_kwh=float(battery_kwh), return_tables=True)
    yearly = raw_metrics.pop("_yearly_summary_df")
    financial = raw_metrics.pop("_cost_projection_df")
    jit_cache_states = raw_metrics.pop("_jit_cache_states", [])
    if "jit_cache" in execution:
        execution["jit_cache"] = aggregate_jit_cache_states(jit_cache_states)
    metrics = {
        "Modules": int(n_modules),
        "Battery_kWh": float(battery_kwh),
        "Tilt": np.nan if tilt is None else float(tilt),
        # An East-West design has two azimuths, which its layout names.
        "Azimuth": float(azimuth) if azimuth is not None else np.nan,
        "Layout": layout,
        **raw_metrics,
    }
    return ProjectedDesignResult(
        metrics=metrics, yearly=yearly, financial=financial, provenance=study.provenance(execution=execution)
    )


def _snap_to_grid_within_bounds(values: np.ndarray, step: float, lower: float, upper: float) -> np.ndarray:
    """Round to the nearest multiple of ``step`` that lies inside the bounds.

    Rounding alone can leave the bounds: 62.9 degrees rounds to 65 under a
    63 degree maximum. A value that rounds past a bound takes the grid point
    just inside it instead, 60 in that example.
    """
    lowest = np.ceil(lower / step) * step
    highest = np.floor(upper / step) * step
    return np.clip(np.round(values / step) * step, lowest, highest)


# pymoo is optional, so these classes exist only when it is installed; without
# it optimize_system_multi_objective raises ImportError. They subclass pymoo
# types at module level so an optimizer result that stores them pickles, which
# means ``import breos`` imports pymoo whenever it is installed.
_PYMOO_IMPORT_ERROR: Optional[ImportError] = None
try:
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.core.repair import Repair
    from pymoo.core.termination import Termination

    class _FrontHypervolumeTermination(Termination):
        """Stop once the front of every design scored stops growing.

        Each generation the front is the feasible non-dominated set of every
        design the problem has scored so far. The search stops when its
        hypervolume grew by at most ``tol`` (relative) over the last
        ``period`` generations. Both fronts are measured in the current
        front's own normalization, its ideal and nadir mapped to 0 and 1 and
        the reference point at 1.1, so the rule needs no knowledge of the
        true front.
        """

        def __init__(self, tol: float, period: int) -> None:
            super().__init__()
            self.tol = float(tol)
            self.period = int(period)
            self.front = np.empty((0, 2))
            self.n_seen = 0
            self.history: list[np.ndarray] = []

        def _update(self, algorithm):
            # problem.scored holds each design once, in the order first
            # scored, so the designs past n_seen are the ones new since the
            # last generation.
            records = list(algorithm.problem.scored.values())[self.n_seen :]
            self.n_seen += len(records)
            if records:
                objectives, feasible = _objectives_and_feasibility(records)
                candidates = np.vstack([self.front, objectives[feasible]])
                self.front = candidates[_non_dominated(candidates)]
            self.history = [*self.history, self.front][-(self.period + 1) :]
            if len(self.history) <= self.period or len(self.front) == 0:
                return 0.0
            return 1.0 if _relative_front_growth(self.history[0], self.front) <= self.tol else 0.0

    class _MinGenerationTermination(Termination):
        """Hold another termination's progress at zero until ``minimum`` generations."""

        def __init__(self, termination, minimum: int) -> None:
            super().__init__()
            self.termination = termination
            self.minimum = max(1, int(minimum))

        def _update(self, algorithm):
            progress = self.termination.update(algorithm)
            return 0.0 if algorithm.n_gen < self.minimum else progress

    class DiscreteGridRepair(Repair):
        def _do(self, problem, X, **kwargs):
            # pymoo's Repair.do passes the design matrix and writes the result
            # back onto the population. Modules and battery kWh snap to
            # integers, tilt and azimuth to 5 degrees, and the layout gene to
            # a layout index. Every column stays inside the problem bounds.
            for col, step in enumerate(problem.gene_steps):
                X[:, col] = _snap_to_grid_within_bounds(X[:, col], step, problem.xl[col], problem.xu[col])
            if problem.layout_gene is not None:
                # An East-West design does not read the single array's tilt
                # and azimuth genes. They are set to their lowest grid value,
                # so two East-West designs that differ only there are the
                # duplicates they are, and NSGA-II does not score both.
                east_west = X[:, problem.layout_gene] == problem.layouts.index("east_west")
                for col in problem.single_orientation_genes:
                    X[east_west, col] = _snap_to_grid_within_bounds(
                        problem.xl[col], problem.gene_steps[col], problem.xl[col], problem.xu[col]
                    )
            return X

    class SolarDesignProblem(ElementwiseProblem):
        def __init__(
            self,
            tmy_data: pd.DataFrame,
            houseload: pd.DataFrame,
            config: Dict[str, Any],
            *,
            elementwise_runner=None,
            execution_backend: str = DEFAULT_EXECUTION_BACKEND,
            installs_battery: bool = True,
        ):
            # Passed explicitly by the caller, never read out of ``config``.
            # Candidate scoring is the hottest loop in the package, which makes
            # it exactly the place where a silently-inherited backend would be
            # hardest to notice and hardest to attribute afterwards.
            backend = resolve_execution_backend(execution_backend)
            # Checked and defaulted once, before any model preparation: an
            # unknown key raises, and every default is in the resolved config.
            config = resolve_optimization_config(config)
            self.config = config
            constraints = config["constraints"]
            if (config["support"] or config["loan"]) and config["financials"]["npv_objective"] == "projected":
                warn_caller(
                    "Designs are ranked by their NPV without support and loan. To rank them by "
                    "Projected_Financed_NPV, set financials.npv_objective = 'financed'"
                )
            # One site, weather, schedule and price resolution per search,
            # shared by every candidate and project year.
            self.study = _DesignStudy.resolve(
                tmy_data,
                houseload,
                config,
                battery_kwh=float(constraints["max_battery_kwh"]),
                battery_key="constraints.max_battery_kwh",
                resolve_solar_position=True,
                execution_backend=backend,
                installs_battery=installs_battery,
            )

            self.fixed_azimuth = config["mode"]["fixed_azimuth"]
            # The layouts searched, in LAYOUTS order, and the fixed tilt of
            # an East-West design.
            self.layouts = tuple(config["mode"]["layouts"])
            if config["pv"]["tracking"] != "fixed":
                self.layouts = (TRACKER_LAYOUT,)
            # None in a list of designs, where each East-West design has a tilt gene of its own.
            self.east_west_tilt_deg: Optional[float] = float(config["mode"]["east_west_tilt_deg"])

            # x[0]: n_modules (1-max_modules)
            # x[1]: battery_kwh (0-max_battery_kwh)
            lower = [1, 0.0]
            upper = [constraints["max_modules"], constraints["max_battery_kwh"]]
            self.gene_steps: Tuple[float, ...] = (1.0, 1.0)
            # The genes only the single layout reads: tilt, then azimuth
            # unless it is fixed.
            self.single_orientation_genes: Tuple[int, ...] = ()
            if "single" in self.layouts:
                # x[2]: surface_tilt (min_tilt_deg-max_tilt_deg)
                lower.append(float(constraints["min_tilt_deg"]))
                upper.append(resolve_max_tilt_deg(constraints, config["location"]["latitude"]))
                if self.fixed_azimuth is None:
                    # x[3]: azimuth; the bounds depend on the hemisphere
                    if config["location"]["latitude"] >= 0:
                        lower.append(90.0)  # Search around South (180°)
                        upper.append(270.0)
                    else:
                        lower.append(-90.0)  # Search around North (0°)
                        upper.append(90.0)
                self.single_orientation_genes = tuple(range(2, len(lower)))
                self.gene_steps += (ORIENTATION_STEP_DEG,) * len(self.single_orientation_genes)
            # The last gene picks the layout when more than one is searched:
            # its value is an index into self.layouts.
            self.layout_gene: Optional[int] = None
            if len(self.layouts) > 1:
                self.layout_gene = len(lower)
                lower.append(0)
                upper.append(len(self.layouts) - 1)
                self.gene_steps += (1.0,)
            xl = np.array(lower)
            xu = np.array(upper)

            super().__init__(
                n_var=len(lower),
                n_obj=2,
                n_ieq_constr=len(_constraint_columns(constraints)),
                xl=xl,
                xu=xu,
                elementwise_runner=elementwise_runner or _serial_elementwise_runner,
            )
            # Every design scored so far, in the order first scored: the
            # design vector maps to its ``out`` record, and to the number of
            # times the search asked for it.
            self.scored: Dict[Tuple[float, ...], Dict[str, Any]] = {}
            self.score_requests: Dict[Tuple[float, ...], int] = {}

        @property
        def module_area_m2(self) -> float:
            return self.study.module_area_m2

        @property
        def npv_column(self) -> str:
            """The metric of the second objective."""
            financed = self.config["financials"]["npv_objective"] == "financed"
            return "Projected_Financed_NPV" if financed else "Projected_NPV"

        def __getstate__(self):
            # A pool cannot be pickled; the copy scores in its own process.
            # The scored designs stay in the parent.
            state = self.__dict__.copy()
            state["elementwise_runner"] = _serial_elementwise_runner
            state["scored"] = {}
            state["score_requests"] = {}
            return state

        def _evaluate_elementwise(self, X, out, *args, **kwargs):
            # Simulate each design vector once per problem. NSGA-II drops
            # duplicates within a population and its offspring only, so a
            # design it discarded and finds again would be simulated again;
            # here it takes the record of its first scoring instead. The
            # repair puts every gene on its grid, so equal designs are equal
            # floats, and a design's record depends on its vector alone.
            keys = [tuple(float(value) for value in x) for x in X]
            unscored = list(dict.fromkeys(key for key in keys if key not in self.scored))
            if unscored:
                f = self.elementwise_func(self, args, kwargs)
                records = self.elementwise_runner(f, np.array(unscored, dtype=float))
                self.scored.update(zip(unscored, records, strict=True))
            for key in keys:
                self.score_requests[key] = self.score_requests.get(key, 0) + 1

            # As pymoo's ElementwiseProblem gathers the records.
            for key in keys:
                for name, value in self.scored[key].items():
                    if out.get(name) is None:
                        out[name] = []
                    out[name].append(value)
            for name in out:
                if out[name] is not None:
                    out[name] = np.array(out[name])

        def exceeds_limits(self, x) -> bool:
            """Whether a design breaks the budget, the area or the own-money limit, known without simulating it.

            All three depend only on the module count and the battery size.
            """
            limits, battery = self.config["constraints"], self.config["battery"]
            n_modules, battery_kwh = int(round(x[0])), float(x[1])
            if n_modules * self.module_area_m2 > limits["max_area_m2"]:
                return True
            costs = calculate_costs(
                n_modules=n_modules,
                module_power_w=self.study.pv_params.Mpp,
                battery_capacity_wh=battery_kwh * 1000.0,
                cost_params=cost_params_from_config(self.config["costs"], self.config["financials"]),
                battery_coupling=battery.get("coupling", "dc"),
                battery_inverter_ac_capacity_w=_battery_inverter_ac_capacity_w(battery, battery_kwh),
            )
            investment = float(costs["total_initial_cost"])
            if investment > limits["budget"]:
                return True
            if limits["max_own_money"] is None:
                return False
            years = int(self.config["simulation"]["years_projection"])
            own_money = fitted_own_money(investment, years, self.study.support, self.study.loan)
            return own_money_over(own_money, limits["max_own_money"], investment) > 0.0

        def design_layout(self, x) -> str:
            """The layout a design vector encodes."""
            if self.layout_gene is None:
                return self.layouts[0]
            return self.layouts[int(round(x[self.layout_gene]))]

        def _evaluate(
            self, x, out, *args, record_restart=False, saved_record=None, new_end_of_life_rule=False, **kwargs
        ):
            n_modules = int(round(x[0]))
            battery_kwh = float(x[1])
            layout = self.design_layout(x)
            if layout == TRACKER_LAYOUT:
                tilt = azimuth = None
            elif layout == "east_west":
                tilt, azimuth = x[2] if self.east_west_tilt_deg is None else self.east_west_tilt_deg, None
            else:
                tilt = x[2]
                azimuth = self.fixed_azimuth if self.fixed_azimuth is not None else x[3]

            # Every array's modules: the layouts split one module count.
            projected_metrics = self.study.score(
                _layout_arrays(layout, n_modules, tilt, azimuth),
                n_modules=n_modules,
                battery_kwh=battery_kwh,
                record_restart=record_restart,
                restart_from=None if saved_record is None else (unpack_record(saved_record), new_end_of_life_rule),
            )
            out.update(projected_metrics)
            if record_restart:
                out["_restart_record"] = pack_record(out["_restart_record"])
            objective_grid_dependence = 1.0 - float(projected_metrics["Projected_Grid_Independence_%"]) / 100.0
            objective_npv = float(projected_metrics[self.npv_column])
            objective_zeb = float(projected_metrics["Projected_ZEB_Ratio"])
            out["ZEB_Ratio"] = objective_zeb
            out["Objective_Grid_Independence_%"] = float(projected_metrics["Projected_Grid_Independence_%"])
            out["Objective_NPV"] = objective_npv

            out["F"] = [objective_grid_dependence, -objective_npv]
            # Each constraint is met at or below zero. The budget gates the
            # CAPEX the result reports, so the cost a feasible design shows
            # is the cost that was checked.
            constraints = self.config["constraints"]
            investment = float(projected_metrics["Projected_Initial_Cost"])
            own_money = projected_metrics.get("Projected_Own_Money", investment)
            over = {
                "Constraint_Budget": investment - constraints["budget"],
                "Constraint_Area": n_modules * self.module_area_m2 - constraints["max_area_m2"],
                "Constraint_Own_Money": own_money_over(own_money, constraints["max_own_money"] or 0.0, investment),
                "Constraint_ZEB": 1.0 - objective_zeb,
            }
            out["G"] = [over[name] for name in _constraint_columns(constraints)]

except ImportError as exc:
    _PYMOO_IMPORT_ERROR = exc


def _objectives_and_feasibility(records: Sequence[Mapping[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    """The objective rows of scored ``out`` records, and whether each meets every constraint."""
    objectives = np.array([record["F"] for record in records], dtype=float).reshape(len(records), -1)
    constraints = np.array([record["G"] for record in records], dtype=float).reshape(len(records), -1)
    return objectives, np.all(constraints <= 0.0, axis=1)


def _non_dominated(objectives: np.ndarray) -> np.ndarray:
    """Which rows of a two-objective minimization matrix no other row dominates.

    Equal rows do not dominate each other, so both are kept, as in pymoo's
    non-dominated sorting.
    """
    keep = np.zeros(len(objectives), dtype=bool)
    best, last = np.inf, None
    # By the first objective, then the second: only an earlier row can dominate.
    for row in np.lexsort((objectives[:, 1], objectives[:, 0])):
        point = tuple(objectives[row])
        if point[1] < best or point == last:
            keep[row], best, last = True, point[1], point
    return keep


def _scored_front(problem: Any) -> list[Tuple[float, ...]]:
    """The feasible non-dominated designs among every design scored, in the order first scored.

    A design is scored once per search, so it appears once however often
    NSGA-II returned to it.
    """
    keys = list(problem.scored)
    objectives, feasible = _objectives_and_feasibility([problem.scored[key] for key in keys])
    candidates = np.flatnonzero(feasible)
    return [keys[index] for index in candidates[_non_dominated(objectives[candidates])]]


def _hypervolume_2d(front: np.ndarray, reference: np.ndarray) -> float:
    """The area a two-objective minimization front dominates, up to ``reference``."""
    points = front[np.all(front < reference, axis=1)]
    points = points[np.lexsort((points[:, 1], points[:, 0]))]
    area, best = 0.0, float(reference[1])
    for x, y in points:
        if y < best:
            area += (reference[0] - x) * (best - y)
            best = y
    return float(area)


def _relative_front_growth(previous: np.ndarray, current: np.ndarray) -> float:
    """How much ``current`` adds to the hypervolume of ``previous``, relative to its own.

    Both are scaled by the ideal and nadir of ``current``, with the reference
    point at 1.1 in every objective.
    """
    low, high = current.min(axis=0), current.max(axis=0)
    scale = np.where(high > low, high - low, 1.0)
    reference = np.full(current.shape[1], 1.1)
    now = _hypervolume_2d((current - low) / scale, reference)
    before = _hypervolume_2d((previous - low) / scale, reference) if len(previous) else 0.0
    return (now - before) / now if now > 0.0 else float("inf")


def _build_multi_objective_termination(n_gen: int, early_stop: Any):
    """Build the configured pymoo generation cap and early stop from a resolved early_stop."""
    if early_stop in (None, False):
        return ("n_gen", n_gen), None
    settings = {**EARLY_STOP_DEFAULTS, "min_gen": min(20, n_gen), **({} if early_stop is True else early_stop)}
    if not settings["enabled"]:
        return ("n_gen", n_gen), None

    from pymoo.termination.collection import TerminationCollection
    from pymoo.termination.ftol import MultiObjectiveSpaceTermination
    from pymoo.termination.max_gen import MaximumGenerationTermination
    from pymoo.termination.robust import RobustTermination

    metric = settings["metric"]
    ftol = float(settings.get("ftol", EARLY_STOP_FTOL[metric]))
    period, min_gen = settings["period"], settings["min_gen"]
    metadata: dict[str, Any] = {"n_gen_cap": int(n_gen), "metric": metric, "ftol": ftol, "period": period}
    if metric == "front_hypervolume":
        objective_stop = _FrontHypervolumeTermination(tol=ftol, period=period)
    else:
        n_skip, only_feasible = settings["n_skip"], settings["only_feasible"]
        objective_stop = RobustTermination(
            MultiObjectiveSpaceTermination(tol=ftol, only_feas=only_feasible, n_skip=n_skip),
            period=period,
        )
        metadata.update(n_skip=n_skip, only_feasible=only_feasible)
    metadata["min_gen"] = min_gen
    return (
        TerminationCollection(
            MaximumGenerationTermination(n_gen),
            _MinGenerationTermination(objective_stop, minimum=min_gen),
        ),
        metadata,
    )


def _design_columns(problem: Any, x: np.ndarray) -> pd.DataFrame:
    """The design columns of the Pareto table, one row per design vector.

    ``Modules``, ``Battery_kWh``, ``Tilt``, ``Azimuth`` and ``Layout``. An
    East-West row has the configured tilt and a NaN azimuth, since its two
    arrays face 90 and 270. A tracker's row has neither.
    """
    fixed_azimuth = problem.fixed_azimuth
    designs = pd.DataFrame(x[:, :2], columns=["Modules", "Battery_kWh"])
    if problem.single_orientation_genes:
        designs["Tilt"] = x[:, 2]
        designs["Azimuth"] = fixed_azimuth if fixed_azimuth is not None else x[:, 3]
    layouts = [problem.design_layout(row) for row in x]
    designs["Layout"] = layouts
    east_west = np.array([layout == "east_west" for layout in layouts], dtype=bool)
    if east_west.any() or TRACKER_LAYOUT in layouts:
        if "Tilt" not in designs:
            designs["Tilt"] = np.nan
            designs["Azimuth"] = np.nan
        designs["Azimuth"] = designs["Azimuth"].astype(float)
        if problem.east_west_tilt_deg is not None:
            designs.loc[east_west, "Tilt"] = problem.east_west_tilt_deg
        designs.loc[east_west, "Azimuth"] = np.nan
        designs = designs[["Modules", "Battery_kWh", "Tilt", "Azimuth", "Layout"]]
    return designs


def _mode_record(problem: Any) -> Dict[str, Any]:
    """The search's [mode] for its provenance, with the layouts it searched and any tracker's settings."""
    config = problem.config
    pv = config["pv"]
    if pv["tracking"] == "fixed":
        return {**config["mode"], "layouts": list(problem.layouts)}
    tracker = {key: pv[key] for key in ("tracking", *_TRACKER_GEOMETRY_KEYS)}
    gcr = problem.study.model_options.get("gcr", PV_MODEL_DEFAULTS["gcr"])
    return {"layouts": list(problem.layouts), **tracker, "gcr": gcr}


def _design_table(problem: Any, x: np.ndarray, records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """The design columns and scored values of each design vector.

    ``records`` holds each design's ``out`` record, in the order of ``x``.
    Every ``Projected_*`` and ``Objective_*`` key is kept, so optional
    diagnostics such as emissions need no extra projection.
    """
    table = _design_columns(problem, x)
    table["Modules"] = table["Modules"].round().astype(int)
    table["Battery_kWh"] = table["Battery_kWh"].astype(float)
    diagnostic_keys = sorted(
        {
            key
            for record in records
            for key in record
            if key.startswith("Projected_")
            or key.startswith("Objective_")
            or key in ("ZEB_Ratio", "Battery_Inverter_AC_Rating_kW")
        }
    )
    table["Grid_Independence_%"] = np.array([record["Projected_Grid_Independence_%"] for record in records])
    table["NPV"] = np.array([record["Projected_NPV"] for record in records])
    for key in diagnostic_keys:
        # pymoo keeps a true or false as a number.
        flag = key.endswith("_Limited")
        table[key] = np.array([record.get(key) for record in records], dtype=bool if flag else None)
    return table


def _constraint_columns(constraints: Mapping[str, Any]) -> Tuple[str, ...]:
    """The search's inequality constraints, in the order of ``out["G"]``."""
    return (
        "Constraint_Budget",
        "Constraint_Area",
        *(["Constraint_Own_Money"] if constraints["max_own_money"] is not None else []),
        *(["Constraint_ZEB"] if constraints["enforce_zeb"] else []),
    )


def _evaluated_designs(problem: Any) -> pd.DataFrame:
    """Every design the search scored, one row each, in the order first scored.

    The columns of the Pareto table, then ``Constraint_Budget``,
    ``Constraint_Area`` and, with ``enforce_zeb``, ``Constraint_ZEB`` (each
    at most zero when met), ``Feasible``, and ``Evaluations``, the number of
    times the search asked for the design.
    """
    keys = list(problem.scored)
    records = [problem.scored[key] for key in keys]
    table = _design_table(problem, np.array(keys, dtype=float).reshape(len(keys), problem.n_var), records)
    constraints = np.array([record["G"] for record in records], dtype=float).reshape(len(keys), problem.n_ieq_constr)
    for column, values in zip(_constraint_columns(problem.config["constraints"]), constraints.T, strict=True):
        table[column] = values
    table["Feasible"] = np.asarray((constraints <= 0.0).all(axis=1))
    table["Evaluations"] = np.array([problem.score_requests[key] for key in keys], dtype=int)
    return table


# Each constraint column and the setting it checks.
_CONSTRAINT_SETTINGS = {
    "Constraint_Budget": "constraints.budget",
    "Constraint_Area": "constraints.max_area_m2",
    "Constraint_Own_Money": "constraints.max_own_money",
    "Constraint_ZEB": "constraints.enforce_zeb",
}


def _no_feasible_message(evaluated: pd.DataFrame, opening: str | None = None) -> str:
    """Name the constraints the evaluated designs break, most often broken first, with counts."""
    total = len(evaluated)
    counts = {
        setting: int((evaluated[column] > 0.0).sum())
        for column, setting in _CONSTRAINT_SETTINGS.items()
        if column in evaluated
    }
    broken = sorted((item for item in counts.items() if item[1]), key=lambda item: -item[1])
    named = "; ".join(
        f"{setting} by every design ({count} of {total})" if count == total else f"{setting} by {count} of {total}"
        for setting, count in broken
    )
    if opening is None:
        opening = f"Multi-objective optimization found no feasible solutions among the {total} designs it scored."
    return f"{opening} Constraints broken: {named or 'none'}."


def _grid_neighbours(
    problem: Any, x: Sequence[float], genes: Sequence[int], directions: Sequence[int] = (-1, 1)
) -> list[np.ndarray]:
    """The designs one grid step down (-1) or up (1) from ``x`` in one of ``genes``, inside the bounds."""
    neighbours = []
    for gene in genes:
        step = problem.gene_steps[gene]
        lowest = np.ceil(problem.xl[gene] / step) * step
        highest = np.floor(problem.xu[gene] / step) * step
        for direction in directions:
            value = x[gene] + direction * step
            if lowest - 1e-9 <= value <= highest + 1e-9:
                neighbour = np.array(x, dtype=float)
                neighbour[gene] = value
                neighbours.append(neighbour)
    return neighbours


def _polish_front(problem: Any, genes: Sequence[int]) -> dict[str, int]:
    """Score the unscored grid neighbours of the front until it stops changing.

    Each round scores every design one grid step, in one of ``genes``, from a
    design on the front of everything scored so far. A neighbour over the
    budget or the area limit is infeasible whatever it yields, so it is
    skipped without a simulation. Polish ends when a round leaves the front
    unchanged or has nothing left to score.
    """
    from pymoo.core.evaluator import Evaluator
    from pymoo.core.population import Population

    screened: set[Tuple[float, ...]] = set()
    record = {"rounds": 0, "simulations": 0, "screened": 0}
    front = _scored_front(problem)
    while front:
        candidates = [y for x in front for y in _grid_neighbours(problem, x, genes)]
        if not candidates:
            break
        # The repair puts each neighbour on the grid the search scores, and
        # sets the unread orientation genes of an East-West design, so such
        # a neighbour is the design itself and is dropped as already scored.
        candidates = DiscreteGridRepair()._do(problem, np.array(candidates))
        to_score: dict[Tuple[float, ...], None] = {}
        for y in candidates:
            key = tuple(float(value) for value in y)
            if key in problem.scored or key in screened or key in to_score:
                continue
            if problem.exceeds_limits(y):
                screened.add(key)
            else:
                to_score[key] = None
        record["screened"] = len(screened)
        if not to_score:
            break
        Evaluator().eval(problem, Population.new("X", np.array(list(to_score), dtype=float)))
        record["rounds"] += 1
        record["simulations"] += len(to_score)
        previous, front = front, _scored_front(problem)
        if set(front) == set(previous):
            break
    return record


# The sizes a size-grid search starts from: this many module counts, and the
# battery sizes as fractions of the largest one, closer together for small batteries.
_GRID_MODULE_COUNTS = 7
_GRID_BATTERY_FRACTIONS = (0.0, 1 / 30, 2 / 30, 4 / 30, 0.2, 0.3, 13 / 30, 0.6, 0.8, 1.0)


def _size_grid(problem: Any) -> np.ndarray:
    """A coarse grid of sizes within the limits, for each layout, at a usual tilt towards the equator.

    The largest module count and battery are those that the limits allow with
    the smallest of the other, so a tight budget does not thin the grid.
    """

    def largest(gene: int, smallest: list[float]) -> int:
        """The largest whole value of ``gene`` within the limits; its lower bound if none is."""
        lowest, highest = int(problem.xl[gene]), int(np.floor(problem.xu[gene]))
        return next(
            (
                value
                for value in range(highest, lowest, -1)
                if not problem.exceeds_limits([*smallest[:gene], value, *smallest[gene + 1 :]])
            ),
            lowest,
        )

    most_modules, most_battery = largest(0, [1, 0.0]), largest(1, [1, 0.0])
    sizes: list[tuple[int, int]] = []
    if problem.config["constraints"]["max_own_money"] is not None:
        # Support that shrinks to fit a small design can leave a larger one with less own money, so every size counts.
        sizes = [
            (n_modules, battery_kwh)
            for n_modules in range(1, int(np.floor(problem.xu[0])) + 1)
            for battery_kwh in range(int(np.floor(problem.xu[1])) + 1)
            if not problem.exceeds_limits([n_modules, battery_kwh])
        ]
        if sizes:
            most_modules, most_battery = (max(values) for values in zip(*sizes, strict=True))
    modules = np.unique(np.linspace(1, most_modules, _GRID_MODULE_COUNTS).round())
    batteries = np.unique(np.round(most_battery * np.array(_GRID_BATTERY_FRACTIONS)))
    pairs = [(n_modules, battery_kwh) for n_modules in modules for battery_kwh in batteries]
    if sizes and not any(pair in sizes for pair in pairs):
        # The few sizes that fit lie between the points of the grid.
        pairs = [sizes[i] for i in _spread_order(len(sizes))[: len(pairs)]]
    design = (problem.xl + problem.xu) / 2.0  # The azimuth's middle faces the equator.
    if problem.single_orientation_genes:
        # A usual tilt for the most yield over a year; the search steps on from it.
        design[2] = 0.76 * abs(problem.config["location"]["latitude"]) + 3.0
    designs = []
    for layout in range(len(problem.layouts)):
        if problem.layout_gene is not None:
            design[problem.layout_gene] = layout
        designs += [[*pair, *design[2:]] for pair in pairs]
    grid = np.unique(DiscreteGridRepair()._do(problem, np.array(designs)), axis=0)
    within = [not problem.exceeds_limits(x) for x in grid]
    # Without any design within the limits, the smallest one still shows which limit it breaks.
    return grid[within] if any(within) else grid[:1]


def _spread_order(n: int) -> list[int]:
    """0 to ``n - 1`` with the two ends first, then the middle, then the quarters: any first part covers the range."""
    order = dict.fromkeys([0, n - 1])
    gaps = [(0, n - 1)]
    for low, high in gaps:  # Grows while it is read.
        if high - low > 1:
            middle = (low + high) // 2
            order[middle] = None
            gaps += [(low, middle), (middle, high)]
    return list(order)


def _nearest_to_feasible(problem: Any) -> list[Tuple[float, ...]]:
    """The designs scored that break its constraints by the least, each as a share of its limit."""
    limits = problem.config["constraints"]
    limit = {
        "Constraint_Budget": limits["budget"],
        "Constraint_Area": limits["max_area_m2"],
        "Constraint_Own_Money": limits["max_own_money"],
        "Constraint_ZEB": 1.0,
    }
    scales = [float(limit[name]) or 1.0 for name in _constraint_columns(limits)]
    excess = {
        x: sum(max(float(g), 0.0) / scale for g, scale in zip(score["G"], scales, strict=True))
        for x, score in problem.scored.items()
    }
    least = min(excess.values())
    return [x for x, value in excess.items() if value == least]


def _step_from_front(problem: Any, genes: Sequence[int], max_designs: int, n_procs: int) -> tuple[int, bool]:
    """Score the neighbours of the front in ``genes``, round by round; the rounds, and whether nothing was left to score.

    A round goes over the front once for each step, so a round that
    ``max_designs`` cuts still covers the whole front. The order does not
    depend on ``max_designs``: a longer search first scores the designs of a
    shorter one. Without a feasible design, it steps from the nearest ones.
    """
    rounds = 0
    while True:
        front = _scored_front(problem) or _nearest_to_feasible(problem)
        front.sort(key=lambda x: (problem.scored[x]["F"][0], x))
        spread = [front[i] for i in _spread_order(len(front))]
        candidates = [
            y
            for gene in genes
            for direction in (-1, 1)
            for x in spread
            for y in _grid_neighbours(problem, x, (gene,), (direction,))
        ]
        unscored: dict[Tuple[float, ...], None] = {}
        if candidates:
            for y in DiscreteGridRepair()._do(problem, np.array(candidates)):
                key = tuple(float(value) for value in y)
                if key not in problem.scored and not problem.exceeds_limits(y):
                    unscored[key] = None
        batch = list(unscored)[: max_designs - len(problem.scored)]
        if not batch:
            return rounds, not unscored
        _score_in_batches(problem, np.array(batch), n_procs)
        rounds += 1


def _search_from_size_grid(problem: Any, grid: np.ndarray, max_designs: int, n_procs: int) -> dict[str, Any]:
    """Score the coarse ``grid`` of sizes, then step from its front: in size first, then also in tilt and azimuth."""
    _score_in_batches(problem, grid, n_procs)
    # The layout is no step: each layout has its own grid, and an East-West design holds no single-array orientation.
    turns = problem.single_orientation_genes
    rounds, converged = _step_from_front(problem, (0, 1), max_designs, n_procs)
    if turns:
        more, converged = _step_from_front(problem, (0, 1, *turns), max_designs, n_procs)
        rounds += more
    return {"grid_designs": len(grid), "rounds": rounds, "stopped": "converged" if converged else "max_designs"}


def _restart_header(
    problem: Any, settings: Mapping[str, Any], tmy_data: pd.DataFrame, houseload: Union[pd.DataFrame, pd.Series]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The settings and the inputs that a search's restart file is compared by."""
    # An argument and its [optimization] key are the same setting.
    optimization = {**problem.config["optimization"], **settings}
    from_grid = optimization["method"] == "size_grid"
    if not from_grid:
        # A file from before there were two methods has no such setting.
        del optimization["method"]
    config = {
        **problem.config,
        "study": "size-grid search" if from_grid else "NSGA-II search",
        "optimization": optimization,
        # A module can be registered under any name, so its values are compared too.
        "pv_module_values": asdict(problem.study.pv_params),
        "execution_backend": problem.study.execution_backend,
    }
    # Unset, they are left out, so that a file from before they existed can still be used.
    for name in ("support", "loan", "export_tax"):
        if not config[name]:
            del config[name]
    for name, key, unset in (("financials", "npv_objective", "projected"), ("constraints", "max_own_money", None)):
        if config[name][key] == unset:
            config[name] = {other: value for other, value in config[name].items() if other != key}
    battery = config["battery"]
    if battery.get("eol_percentage") is None:
        # The only setting of the end-of-life rule that a resolved config can leave out.
        config["battery"] = {**battery, "eol_percentage": DEFAULT_EOL_PERCENTAGE}
    inputs: Dict[str, Any] = {"tmy_data": tmy_data, "houseload": houseload}
    temperature = battery["temperature"]
    if isinstance(temperature, Path) or (isinstance(temperature, str) and temperature.lower() != "weather"):
        # What the search read, not the file, which can change after that.
        inputs["battery.temperature"] = problem.study.temperature_series
    return config, inputs


def _open_restart_file(
    path: str | Path, config: Mapping[str, Any], inputs: Mapping[str, Any], may_differ: Sequence[str] = ()
) -> RestartFile:
    """A new restart file, or the one an earlier run of the same study left."""
    if not RestartFile.has_study(path):
        return RestartFile.create(path, config, inputs)
    origin = ("search_years", "search_end_of_life_rule")
    file = RestartFile.open(path, config, inputs, may_differ=[*origin, *may_differ], writable=True)
    # Only the file of an extension has them: the horizon and the rule of the search that chose its designs.
    origins = [[side.get(name) for name in origin] for side in (file.config, config)]
    if origins[0] != origins[1]:
        file.close()
        kinds = ["a search" if years is None else f"an extension of a {years}-year search" for years, _rule in origins]
        if kinds[0] == kinds[1]:
            kinds[1] += " with another end-of-life rule"
        raise ValueError(f"{path} is the file of {kinds[0]}, not of {kinds[1]}; use a new file")
    return file


def _open_search_file(path: str | Path, config: Mapping[str, Any], inputs: Mapping[str, Any]) -> RestartFile:
    """As :func:`_open_restart_file`, for a search that may be longer or shorter than the file's."""
    length = "max_designs" if "method" in config["optimization"] else "n_gen"
    # An argument is not checked as the config's key is, and the file must not record a value that no search can have.
    value = positive_integer(config["optimization"][length], length)
    config = {**config, "optimization": {**config["optimization"], length: value}}
    # Under another method the file has no such setting, and is refused for its method.
    file = _open_restart_file(path, config, inputs, may_differ=[f"optimization.{length}"])
    if value != file.config[f"optimization.{length}"]:
        # The file can hold designs that this search never asks for: a longer search's, or a shorter one's polish.
        file.change_setting(f"optimization.{length}", value)
    return file


def _require_pymoo(function: str) -> None:
    if _PYMOO_IMPORT_ERROR is not None:
        raise ImportError(
            f"pymoo is required for {function}(). Install with: pip install 'breos[optimization]'"
        ) from _PYMOO_IMPORT_ERROR


def _refuse_unsaved_study(config: Mapping[str, Any]) -> None:
    if config["battery"].get("replacement_decision") == "economic":
        raise ValueError(
            "restart_file cannot save a study with battery.replacement_decision = 'economic'; "
            "use 'threshold', or run it without restart_file"
        )
    if uses_daily_planner(config["smart_charging"]):
        raise ValueError(
            "restart_file cannot save a study with smart_charging.mode = 'daily_persistence'; run it without restart_file"
        )


def _worker_count(n_procs: Any) -> int:
    if isinstance(n_procs, bool) or int(n_procs) != n_procs or n_procs < 1:
        raise ValueError("n_procs must be a positive integer")
    return int(n_procs)


def _run_nsga2(
    problem: Any, settings: Mapping[str, Any], early_stop: Any, verbose: bool
) -> tuple[Any, Optional[Dict[str, Any]]]:
    """pymoo's result of an NSGA-II search, and the record of its early stopping."""
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.operators.sampling.rnd import FloatRandomSampling
    from pymoo.optimize import minimize

    algorithm_kwargs: dict[str, Any] = {
        "pop_size": settings["pop_size"],
        "sampling": FloatRandomSampling(),
        "crossover": SBX(prob=0.9, eta=15),
        "mutation": PM(eta=20),
        "repair": DiscreteGridRepair(),
        "eliminate_duplicates": True,
    }
    if settings["n_offsprings"] is not None:
        algorithm_kwargs["n_offsprings"] = settings["n_offsprings"]
    termination, early_stop_metadata = _build_multi_objective_termination(settings["n_gen"], early_stop)
    result = minimize(problem, NSGA2(**algorithm_kwargs), termination, seed=settings["seed"], verbose=verbose)
    return result, early_stop_metadata


def optimize_system_multi_objective(
    tmy_data: pd.DataFrame,
    houseload: pd.DataFrame,
    config: Dict[str, Any],
    *,
    pop_size: int | None = None,
    n_gen: int | None = None,
    n_offsprings: int | None = None,
    seed: int | None = None,
    verbose: bool = False,
    n_procs: int = 1,
    execution_backend: str = DEFAULT_EXECUTION_BACKEND,
    restart_file: str | Path | None = None,
) -> OptimizationResult:
    """Run multi-objective PV/battery sizing, with NSGA-II or from a grid of sizes.

    This is the public wrapper around :class:`SolarDesignProblem`. It optimizes
    module count, battery capacity, tilt, and optionally azimuth, and, when
    ``mode.layouts`` names more than one, the layout: one array or an
    East-West roof at ``mode.east_west_tilt_deg``. It optimizes
    two values, projected lifetime grid independence and projected NPV,
    scoring every candidate over the full project lifetime with PV
    degradation, battery state propagation, and replacement events. ZEB
    remains a diagnostic unless ``constraints.enforce_zeb`` enables it as a
    feasibility constraint.
    Install ``breos[optimization]`` to provide the pymoo dependency.

    With ``[optimization] method = "size_grid"`` the search scores a coarse
    grid of sizes, then steps to the neighbours of the best trade-offs until
    none is left or ``max_designs`` (default 400) are scored. It has no
    random seed and refuses the four settings of NSGA-II below, early stopping
    and polish. Its front is that of every design scored, its ``iterations``
    are the rounds of steps, and it has no ``pymoo_result``.
    ``details["size_grid"]`` records the grid's designs, the rounds, and
    whether the search ``"converged"`` or stopped at ``"max_designs"``.

    Args:
        tmy_data: One-year weather DataFrame.
        houseload: One-year load profile.
        config: Optimization config using the nested keys consumed by
            :class:`SolarDesignProblem` (``location``, ``constraints``,
            ``simulation``, ``pv``, ``battery``, ``costs``, ``financials``).
        pop_size: NSGA-II population size. Each of the four run settings is
            this argument, else the ``[optimization]`` key of the same name,
            else its default; an argument and a key that disagree raise.
            Default 40.
        n_gen: Number of generations. Default 100.
        n_offsprings: Offspring count per generation. Defaults to pymoo's
            algorithm default when ``None``.
        seed: Random seed passed to pymoo. Default 1.
        verbose: Print pymoo progress.
        n_procs: Candidate-evaluation worker processes. The default ``1``
            preserves serial behavior.
        execution_backend: ``"auto"``, ``"python"`` or ``"numba"``.
            ``details["provenance"]["execution"]`` holds the backend that ran
            (``execution_backend``) and this request
            (``requested_execution_backend``). A search scores designs with
            and without a battery, so the record carries no PV-only
            ``dispatch_path``: a design took the PV-only balance when its
            ``Battery_kWh`` and the configured SOC window leave nothing to
            dispatch (:func:`breos.execution.is_pv_only_dispatch`). Its
            ``jit_cache`` stays ``"unknown"``, since worker processes score
            designs out of the search's sight.
        restart_file: Path of a file that saves every design the search
            scores, so that an interrupted search can continue. A path that
            does not exist starts a new file. To continue, make the same call
            again: the search repeats itself from its seed, and each saved
            design simulates only its last project years (3, the default of
            ``battery.replacement_min_remaining_years``). The result is
            bit for bit that of an uninterrupted search; on another machine
            or with other library versions, a warning says that the last
            digits can differ. ``n_procs`` and ``verbose`` can change between
            the calls. So can ``n_gen``: the result is then that of a new
            search with that ``n_gen``. The file holds the search's settings,
            file paths included. Default ``None``: nothing is saved.

    Returns:
        :class:`OptimizationResult` whose ``details["pareto"]`` is a DataFrame
        with ``Modules``, ``Battery_kWh``, ``Tilt``, ``Azimuth``, ``Layout``,
        objective values, ZEB diagnostics, and the ``Projected_*`` fields. An
        East-West row has the configured tilt and a NaN azimuth. It is the
        feasible non-dominated part of NSGA-II's last population, or with
        ``[optimization] pareto_front = "all_evaluated"`` of every design
        scored; ``details["pareto_front"]`` names which. With
        ``[optimization] polish``, ``details["polish"]`` records the
        grid-neighbour polish run after NSGA-II, else it is ``None``.
        ``details["evaluated"]`` holds every design the search scored, with
        the same columns plus the constraint values, ``Feasible`` and
        ``Evaluations``. ``details["evaluation_counts"]`` gives the
        evaluations the search asked for, the simulations it ran and the
        distinct designs: a design is simulated once per search, however
        often NSGA-II returns to it. With ``restart_file``, its
        ``from_restart_file`` is how many of the simulations started from a
        saved design. A size grid asks for each design once, so it has
        neither ``Evaluations`` nor the count of evaluations.

    Raises:
        ImportError: If pymoo is not installed.
        ValueError: If ``restart_file`` was saved by another BREOS version or
            by a search with other settings or input data; the message names
            the first difference. Also if the file is not a restart file, or
            if ``battery.replacement_decision`` is ``"economic"``.
        NoFeasibleDesignError: If the optimizer returns no feasible solution. It
            is a ``RuntimeError``; its message names the constraints the scored
            designs break, and its ``evaluated`` attribute holds them.
    """
    _require_pymoo("optimize_system_multi_objective")

    config = resolve_optimization_config(config)
    settings = resolve_run_settings(config, pop_size=pop_size, n_gen=n_gen, n_offsprings=n_offsprings, seed=seed)
    from_grid = config["optimization"]["method"] == "size_grid"

    n_procs = _worker_count(n_procs)
    if restart_file is not None:
        _refuse_unsaved_study(config)

    # Before the worker pool exists. An NSGA-II run is long and a missing
    # optional dependency should not surface as a traceback from inside a pool
    # that then has to be torn down. The request is kept for the provenance.
    requested_backend = execution_backend
    execution_backend = require_backend(requested_backend)
    # No PV-only claim: the search mixes designs with and without a battery.
    execution = backend_provenance(execution_backend, requested=requested_backend)

    # Invalid tariffs must fail before a worker pool is created.
    problem = SolarDesignProblem(
        tmy_data,
        houseload,
        config,
        execution_backend=execution_backend,
    )
    if from_grid:
        # Before the restart file opens, which would record the limit.
        grid, limit = _size_grid(problem), settings["max_designs"]
        if len(grid) > limit:
            raise ValueError(f"optimization.max_designs = {limit} is less than the {len(grid)} designs of the grid")
    pareto_front, polish = config["optimization"]["pareto_front"], config["optimization"]["polish"]
    polish_record = None
    saved_designs = None
    # The file opens after the pool: a worker process must not inherit an open SQLite file.
    with (
        _search_workers(problem, n_procs) as pool,
        nullcontext()
        if restart_file is None
        else _open_search_file(restart_file, *_restart_header(problem, settings, tmy_data, houseload)) as file,
    ):
        if file is not None:
            problem.elementwise_runner = saved_designs = _RestartFileRunner(file, pool)
        if from_grid:
            grid_record = _search_from_size_grid(problem, grid, limit, n_procs)
        else:
            result, early_stop_metadata = _run_nsga2(problem, settings, config["optimization"]["early_stop"], verbose)
        # Polish while the worker pool still exists: its simulations run there.
        if polish != "off" and result.X is not None:  # Off in a size-grid search.
            genes = (1,) if polish == "battery" else tuple(range(problem.n_var))
            polish_record = {"genes": polish, **_polish_front(problem, genes)}

    if from_grid:
        provenance = problem.study.provenance(
            constraints=dict(config["constraints"]),
            mode=_mode_record(problem),
            run_settings=settings,
            pareto_front=pareto_front,
            size_grid=dict(grid_record),
            execution=execution,
        )
        restarted = None if saved_designs is None else saved_designs.n_restarted
        found = _given_designs_result(problem, n_procs, restarted, provenance, size_grid=grid_record)
        if found.details["pareto"].empty:
            evaluated = found.details["evaluated"]
            opening = f"The size-grid search found no feasible design among the {len(evaluated)} it scored."
            raise NoFeasibleDesignError(_no_feasible_message(evaluated, opening), evaluated)
        found.iterations = grid_record["rounds"]
        return found

    evaluated = _evaluated_designs(problem)
    if result.X is None or result.F is None:
        evaluated.attrs["currency"] = problem.study.pricing.currency
        raise NoFeasibleDesignError(_no_feasible_message(evaluated), evaluated)

    if pareto_front == "all_evaluated":
        front = _scored_front(problem)
        pareto = _design_table(problem, np.array(front, dtype=float), [problem.scored[x] for x in front])
    else:
        # pymoo stores every ``out`` value on the evaluated individual, so the
        # Pareto diagnostics are already available even when workers performed
        # the scoring.
        pareto = _design_table(problem, np.atleast_2d(result.X), [individual.data for individual in result.opt])
    evaluation_counts = {
        "evaluations": int(sum(problem.score_requests.values())),
        "simulations": len(problem.scored),
        "distinct_designs": len(problem.scored),
        **({} if saved_designs is None else {"from_restart_file": saved_designs.n_restarted}),
    }

    # pymoo advances the counter after its termination update, so this is the
    # last completed generation.
    actual_generations = max(0, int(getattr(result.algorithm, "n_gen", settings["n_gen"] + 1)) - 1)
    # The search bounds and run settings the search used, defaults included.
    provenance = problem.study.provenance(
        constraints=dict(config["constraints"]),
        mode=_mode_record(problem),
        run_settings=settings,
        pareto_front=pareto_front,
        polish=None if polish_record is None else dict(polish_record),
        execution=execution,
    )
    pareto.attrs["currency"] = provenance["currency"]
    evaluated.attrs["currency"] = provenance["currency"]
    return OptimizationResult(
        iterations=actual_generations,
        details={
            "pareto": pareto,
            "evaluated": evaluated,
            "evaluation_counts": evaluation_counts,
            "pymoo_result": result,
            "problem": problem,
            "objective_names": ["Projected_Grid_Independence_%", problem.npv_column],
            "early_stop": early_stop_metadata,
            "pareto_front": pareto_front,
            "polish": polish_record,
            "n_procs": n_procs,
            "battery_replacement_treatment": problem.study.battery_replacement_treatment,
            "provenance": provenance,
        },
    )


def _open_earlier_file(
    path: str | Path, header: Mapping[str, Any], inputs: Mapping[str, Any], may_differ: Sequence[str]
) -> RestartFile:
    """The file of the same study over fewer years than ``header`` has, or with another end-of-life rule."""
    horizon = "simulation.years_projection"
    return RestartFile.open_earlier(
        path,
        header,
        inputs,
        horizon=horizon,
        horizon_label=horizon,
        battery_prefix="battery.",
        may_differ=may_differ,
    )


def _score_in_batches(problem: Any, designs: np.ndarray, n_procs: int) -> None:
    """Score each design. The batches are small, since an interruption loses the one that was running."""
    size = 8 * n_procs
    for start in range(0, len(designs), size):
        problem.evaluate(designs[start : start + size])


def _given_designs_result(
    problem: Any, n_procs: int, from_restart_file: int | None, provenance: Dict[str, Any], **details: Any
) -> OptimizationResult:
    """The result of scoring designs that no search chose in this call. Without a feasible one, its front is empty."""
    # The number of times a search asked for a design means nothing here.
    evaluated = _evaluated_designs(problem).drop(columns="Evaluations")
    front = _scored_front(problem)
    if front:
        pareto = _design_table(problem, np.array(front, dtype=float), [problem.scored[x] for x in front])
    else:
        pareto = evaluated.iloc[:0].drop(columns=["Feasible", *_constraint_columns(problem.config["constraints"])])
    evaluated.attrs["currency"] = pareto.attrs["currency"] = provenance["currency"]
    counts = {"simulations": len(evaluated), "distinct_designs": len(evaluated)}
    if from_restart_file is not None:
        counts["from_restart_file"] = from_restart_file
    return OptimizationResult(
        iterations=0,
        details={
            "pareto": pareto,
            "evaluated": evaluated,
            "evaluation_counts": counts,
            **details,
            "problem": problem,
            "objective_names": ["Projected_Grid_Independence_%", problem.npv_column],
            "early_stop": None,
            "pareto_front": "all_evaluated",
            "polish": None,
            "n_procs": n_procs,
            "battery_replacement_treatment": problem.study.battery_replacement_treatment,
            "provenance": provenance,
        },
    )


def extend_search_horizon(
    tmy_data: pd.DataFrame,
    houseload: pd.DataFrame,
    config: Dict[str, Any],
    *,
    saved_search: str | Path,
    restart_file: str | Path,
    n_procs: int = 1,
    execution_backend: str = DEFAULT_EXECUTION_BACKEND,
) -> OptimizationResult:
    """Score the designs of a saved search again, over a longer horizon or with another end-of-life rule.

    This is not a search: no design is new. It takes every design that the
    search of ``saved_search`` scored, simulates the years that the change
    can affect, prices every year again and checks the constraints again.
    Each design's values are bit for bit those of a new projection with the
    new settings. The front is the best of these designs. A new search with
    the new settings can find others, because it would choose its designs by
    the new values.

    A design restarts in the last years of the old horizon, as many as
    ``battery.replacement_min_remaining_years``. With the default of 3, from
    20 to 30 years it simulates 13 years and not 30. With another
    end-of-life rule, it restarts at the first year in which the battery
    reaches its end of life under the old or the new rule, if that is earlier.

    Args:
        tmy_data: The weather of the saved search.
        houseload: The load of the saved search.
        config: The config of the saved search with a longer
            ``simulation.years_projection`` (or ``financials.project_lifespan``),
            another end-of-life rule, or both. The rule is
            ``battery.eol_percentage``, ``battery.lifetime_years``,
            ``battery.enable_replacement``,
            ``battery.allow_terminal_replacement``,
            ``battery.replacement_min_remaining_years`` and
            ``battery.skipped_replacement_action``. Every other setting must
            be the same. ``pop_size``, ``n_gen``, ``n_offsprings`` and
            ``seed`` can be left out.
        saved_search: The ``restart_file`` of an
            :func:`optimize_system_multi_objective` call, or of an earlier
            extension. It is only read. If that run was interrupted, the file
            holds the designs scored until then, and only those are extended.
        restart_file: Path of the extension's own file, which saves the
            designs with the new settings. Make the same call again to
            continue an interrupted extension, or give the file as
            ``saved_search`` to extend it once more.
        n_procs: Worker processes. Default 1.
        execution_backend: As in :func:`optimize_system_multi_objective`. The
            backend must be the one that ran the saved search.

    Returns:
        :class:`OptimizationResult` with ``iterations`` 0, since no generation
        runs. ``details["evaluated"]`` holds every design in the order first
        scored, without the ``Evaluations`` column, and ``details["pareto"]``
        the feasible non-dominated ones, whatever ``optimization.pareto_front``
        says. ``details["extension"]``, also in the provenance, records
        ``search_years`` and ``search_end_of_life_rule`` (the horizon and the
        rule of the search that chose the designs), ``from_years`` (the
        horizon of ``saved_search``), ``to_years`` and ``designs``, with a
        ``description`` that says that no design is new.
        ``details["evaluation_counts"]["from_restart_file"]`` counts the
        designs that were already in ``restart_file``.
        ``details["provenance"]["run_settings"]`` holds the saved search's own
        settings.

    Raises:
        ImportError: If pymoo is not installed.
        ValueError: If the horizon is shorter than the saved one, or the same
            with the same end-of-life rule, a file does not belong to this
            study, ``saved_search`` holds no designs, ``restart_file`` holds
            other designs, or both name the same file.
        NoFeasibleDesignError: If no design meets the constraints with the new
            settings.
    """
    _require_pymoo("extend_search_horizon")
    config = resolve_optimization_config(config)
    _refuse_unsaved_study(config)
    n_procs = _worker_count(n_procs)
    if Path(saved_search).resolve() == Path(restart_file).resolve():
        raise ValueError("restart_file must be a different file from saved_search, which an extension only reads")
    requested_backend = execution_backend
    execution_backend = require_backend(requested_backend)
    problem = SolarDesignProblem(tmy_data, houseload, config, execution_backend=execution_backend)

    settings = resolve_run_settings(config)
    header, inputs = _restart_header(problem, settings, tmy_data, houseload)
    # simulation.years_projection holds the horizon, whichever key set it.
    header["financials"] = {key: value for key, value in header["financials"].items() if key != "project_lifespan"}
    # A run setting that the config leaves out is the saved search's.
    unset = [f"optimization.{key}" for key in settings if config["optimization"].get(key) is None]
    may_differ = ["financials.project_lifespan", "search_years", "search_end_of_life_rule", *unset]
    years = config["simulation"]["years_projection"]
    with (
        _search_workers(problem, n_procs) as pool,
        _open_earlier_file(saved_search, header, inputs, may_differ) as saved,
    ):
        saved_years = saved.config["simulation.years_projection"]
        names = saved.used()
        designs = np.array([[float(value) for value in name.split(",")] for name in names])
        if not names:
            raise ValueError(f"{saved_search} holds no designs: that run was interrupted before it saved any")
        settings = {key: saved.config[f"optimization.{key}"] for key in settings}
        header["optimization"].update(settings)
        header["search_years"] = search_years = saved.config.get("search_years", saved_years)
        # The rule that chose the designs, which an extension of an extension keeps. A list, so that it is one setting.
        saved_rule = [(name, saved.config.get(f"battery.{name}")) for name in END_OF_LIFE_RULE]
        search_rule = dict(saved.config.get("search_end_of_life_rule", saved_rule))
        header["search_end_of_life_rule"] = [list(item) for item in search_rule.items()]
        with _open_restart_file(restart_file, header, inputs) as file:
            stored = file.used()
            if stored != names[: len(stored)]:
                raise ValueError(f"{restart_file} does not match the designs in {saved_search}; use a new file")
            problem.elementwise_runner = runner = _RestartFileRunner(file, pool, earlier=saved)
            _score_in_batches(problem, designs, n_procs)

    changed = [
        f"{name} {header['battery'][name]!r} instead of {value!r}"
        for name, value in search_rule.items()
        if value != header["battery"][name]
    ]
    new_rule = f" with another end-of-life rule ({', '.join(changed)})" if changed else ""
    extension = {
        "search_years": search_years,
        "search_end_of_life_rule": search_rule,
        "from_years": saved_years,
        "to_years": years,
        "designs": len(designs),
        "description": (
            f"The designs of a {search_years}-year search, scored again over {years} years{new_rule}. "
            "No design is new, so a new search with these settings can find others."
        ),
    }
    provenance = problem.study.provenance(
        constraints=dict(config["constraints"]),
        mode=_mode_record(problem),
        run_settings=settings,
        pareto_front="all_evaluated",
        extension=dict(extension),
        execution=backend_provenance(execution_backend, requested=requested_backend),
    )
    result = _given_designs_result(problem, n_procs, runner.n_restarted, provenance, extension=extension)
    if result.details["pareto"].empty:
        evaluated = result.details["evaluated"]
        opening = f"None of the {len(designs)} saved designs is feasible over {years} years."
        raise NoFeasibleDesignError(_no_feasible_message(evaluated, opening), evaluated)
    return result


def _design_vector(
    layouts: Sequence[str], modules: Any, battery_kwh: Any, tilt: Any, azimuth: Any, layout: Any
) -> list[float]:
    """One row of a design table as ``[modules, battery_kwh, tilt, azimuth, layout]``, checked.

    ``layouts`` are the layouts the table may name. A tracker's row is ``[modules, battery_kwh]``.
    """
    values = (modules, battery_kwh, tilt, azimuth)
    if any(isinstance(value, (bool, np.bool_)) for value in values):
        raise ValueError("the values of a design must be numbers, not True or False")
    # Adding 0.0 makes -0.0 a 0.0.
    modules, battery_kwh, tilt, azimuth = (math.nan if pd.isna(value) else float(value) + 0.0 for value in values)
    if not isinstance(layout, str) or layout not in layouts:
        raise ValueError(f"Layout must be one of {', '.join(layouts)}")
    if not (modules >= 0 and modules.is_integer()):
        raise ValueError("Modules must be a whole number, 0 or more")
    if not 0 <= battery_kwh < math.inf:
        raise ValueError("Battery_kWh must be a finite number, 0 or more")
    if layout == TRACKER_LAYOUT:
        if not (math.isnan(tilt) and math.isnan(azimuth)):
            raise ValueError("with pv.tracking the tracker turns the panels, so Tilt and Azimuth must be NaN or None")
        return [modules, battery_kwh]
    if not math.isfinite(tilt):
        raise ValueError("Tilt must be a finite number")
    if layout == "single" and not math.isfinite(azimuth):
        raise ValueError("a single layout needs an Azimuth")
    if layout == "east_west" and not math.isnan(azimuth):
        raise ValueError("an east_west layout faces azimuths 90 and 270, so its Azimuth must be NaN or None")
    # An East-West design reads no azimuth, and NaN would not equal itself as a key.
    return [modules, battery_kwh, tilt, 0.0 if layout == "east_west" else azimuth, float(LAYOUTS.index(layout))]


def _design_list_vectors(designs: pd.DataFrame, layouts: Sequence[str] = LAYOUTS) -> np.ndarray:
    """The design vector of each row of ``designs``, whose layout is the first of ``layouts`` unless it says so."""
    columns = ["Modules", "Battery_kWh", "Tilt", "Azimuth", "Layout"]
    missing = [name for name in columns[: 2 if TRACKER_LAYOUT in layouts else 3] if name not in designs]
    if missing or designs.empty:
        raise ValueError(f"designs needs {f'the column(s) {missing}' if missing else 'at least one row'}")
    table = designs[[name for name in columns if name in designs]]
    if table.columns.has_duplicates:
        raise ValueError(f"designs has duplicate columns: {list(table.columns)}")
    table = table.reindex(columns=columns, fill_value=None)
    if "Layout" not in designs:
        table["Layout"] = layouts[0]
    vectors = []
    for row, values in enumerate(table.itertuples(index=False, name=None)):
        try:
            vectors.append(_design_vector(layouts, *values))
        except (TypeError, ValueError) as error:
            raise ValueError(f"designs row {row}, {dict(zip(columns, values, strict=True))}: {error}") from error
    return np.array(vectors)


def evaluate_design_list(
    tmy_data: pd.DataFrame,
    houseload: pd.DataFrame,
    config: Dict[str, Any],
    designs: pd.DataFrame,
    *,
    restart_file: str | Path | None = None,
    extend_from: str | Path | None = None,
    n_procs: int = 1,
    execution_backend: str = DEFAULT_EXECUTION_BACKEND,
) -> OptimizationResult:
    """Score every design of a list over the projected horizon, without a search.

    Use it to score a whole design grid, or the designs you want to compare.
    Each design gets the values that an NSGA-II search with this config would
    give it. The front holds the best designs of the list, so for a whole grid
    it is the exact front. For the yearly energy and money of one design, use
    :func:`evaluate_projected_design`.

    Args:
        tmy_data: One-year weather DataFrame.
        houseload: One-year load profile.
        config: The config of :func:`optimize_system_multi_objective`. A list
            has no search, so ``[optimization]``, ``[mode]`` and the search
            bounds in ``[constraints]`` (modules, battery size and tilt) are
            checked but do not limit it. ``budget``, ``max_area_m2`` and ``enforce_zeb`` decide
            which designs are feasible.
        designs: DataFrame with one row per design and the columns ``Modules``,
            ``Battery_kWh``, ``Tilt`` and ``Azimuth``, and optionally
            ``Layout``: ``"single"`` (the default) or ``"east_west"``, whose
            ``Azimuth`` must be NaN or None. With ``pv.tracking`` in the
            config, ``Modules`` and ``Battery_kWh`` are enough. Other columns are ignored, so
            ``details["evaluated"]`` of another result can be passed. The
            values do not have to be on the search's grid. A design listed
            twice is scored once.
        restart_file: Path of a file that saves every design scored. Make the
            same call again to continue an interrupted one, as in
            :func:`optimize_system_multi_objective`. ``designs`` can change
            between the calls: new ones are simulated in full, and the result
            holds only the designs of the call.
        extend_from: The ``restart_file`` of a list over a shorter
            horizon, with another end-of-life rule for the battery (see
            :func:`extend_search_horizon`), or both. Each design in it
            simulates only the years that the change can affect, and the
            others are simulated in full. The result is bit for bit that of a
            call without it. The file is only read, and ``restart_file`` must
            name another one.
        n_procs: Worker processes. Default 1.
        execution_backend: As in :func:`optimize_system_multi_objective`.

    Returns:
        :class:`OptimizationResult` with ``iterations`` 0.
        ``details["evaluated"]`` holds one row per distinct design, in the
        order first listed, with its values, constraint values and
        ``Feasible``.
        ``details["pareto"]`` holds the feasible non-dominated designs, and is
        empty if no design is feasible.

    Raises:
        ImportError: If pymoo is not installed.
        ValueError: If a row of ``designs`` is not a design, or a file belongs
            to a study with other settings or inputs; the message names the
            row or the first difference. Also if ``extend_from`` is given without another file
            as ``restart_file``, or covers more years, or as many with the
            same end-of-life rule, or if a file is given with
            ``battery.replacement_decision = "economic"``.
    """
    _require_pymoo("evaluate_design_list")
    n_procs = _worker_count(n_procs)
    if extend_from is not None and (
        restart_file is None or Path(restart_file).resolve() == Path(extend_from).resolve()
    ):
        raise ValueError("extend_from also needs restart_file, a different file for the new settings")
    on_tracker = PV_TABLE.validate(config.get("pv") or {}).get("tracking", "fixed") != "fixed"
    x = _design_list_vectors(designs, (TRACKER_LAYOUT,) if on_tracker else LAYOUTS)
    largest_kwh = float(x[:, 1].max())
    # Refuses a wrong key also in the tables that a list does not read.
    search_kwh = resolve_optimization_config(config, battery_kwh=largest_kwh)["constraints"]["max_battery_kwh"]
    search_bounds = ("max_modules", "max_battery_kwh", "min_tilt_deg", "max_tilt_deg", "tilt_margin_deg")
    limits = {key: value for key, value in (config.get("constraints") or {}).items() if key not in search_bounds}
    config = resolve_optimization_config(
        {
            **config,
            "optimization": {},
            "mode": {} if on_tracker else {"layouts": list(LAYOUTS)},
            # Decides only whether smart charging may run and which prices are needed, as for the search.
            "constraints": {**limits, "max_battery_kwh": max(search_kwh, math.ceil(largest_kwh))},
        }
    )
    if restart_file is not None:
        _refuse_unsaved_study(config)
    requested_backend = execution_backend
    execution_backend = require_backend(requested_backend)
    problem = SolarDesignProblem(
        tmy_data, houseload, config, execution_backend=execution_backend, installs_battery=largest_kwh > 0.0
    )
    problem.east_west_tilt_deg = None

    header, inputs = _restart_header(problem, {}, tmy_data, houseload)
    header["financials"] = {key: value for key, value in header["financials"].items() if key != "project_lifespan"}
    header["study"] = "list of designs"
    # Only what a list reads.
    header["constraints"] = constraints = {
        key: header["constraints"][key]
        for key in ("budget", "max_own_money", "max_area_m2", "enforce_zeb")
        if key in header["constraints"]
    }
    del header["mode"], header["optimization"]
    # Not the designs: each has a record of its own, so a saved list can grow or shrink.
    runner = None
    with (
        _search_workers(problem, n_procs) as pool,
        nullcontext() if extend_from is None else _open_earlier_file(extend_from, header, inputs, ()) as earlier,
        nullcontext() if restart_file is None else _open_restart_file(restart_file, header, inputs) as file,
    ):
        if file is not None:
            problem.elementwise_runner = runner = _RestartFileRunner(file, pool, earlier=earlier)
        _score_in_batches(problem, x, n_procs)
    provenance = problem.study.provenance(
        constraints=dict(constraints),
        pareto_front="all_evaluated",
        execution=backend_provenance(execution_backend, requested=requested_backend),
    )
    return _given_designs_result(problem, n_procs, None if runner is None else runner.n_restarted, provenance)


def _grid_independence_levels(levels: Sequence[float]) -> list[float]:
    """The levels as given, once each is known to be a different fraction from 0 to 1."""
    if isinstance(levels, (str, Real)):
        raise ValueError(f"grid_independence must be a list of fractions, such as [0.5, 0.7]; got {levels!r}")
    given = list(levels)
    for level in given:
        if isinstance(level, bool) or not isinstance(level, Real) or not 0.0 <= level <= 1.0:
            raise ValueError(f"Each grid_independence level must be a fraction from 0 to 1; got {level!r}")
    if len({float(level) for level in given}) < len(given):
        raise ValueError(f"grid_independence names a level twice: {given}")
    return given


def _feasible_rows(table: pd.DataFrame) -> np.ndarray:
    """The positions of the feasible rows; every row when the table has no ``Feasible`` column."""
    if "Feasible" not in table:
        rows = np.arange(len(table))
    elif all(isinstance(value, (bool, np.bool_)) for value in table["Feasible"]):
        rows = np.flatnonzero(table["Feasible"].to_numpy(dtype=bool))
    else:
        raise ValueError("The Feasible column must hold only true and false")
    if not len(rows):
        raise ValueError("There is no feasible design to pick from")
    return rows


def _scored_designs(
    designs: Union[OptimizationResult, pd.DataFrame],
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, str, Optional[str]]:
    """The table of scored designs, checked, with what its designs are compared by.

    The table, the positions of its feasible rows, their grid independence and
    NPV, the column that NPV is from (``Objective_NPV`` when there is one) and
    the currency when the table records one.
    """
    table = designs.details["evaluated"] if isinstance(designs, OptimizationResult) else designs
    npv_column = "Objective_NPV" if "Objective_NPV" in table else "NPV"
    compared = ["Grid_Independence_%", npv_column]
    missing = [column for column in ("Grid_Independence_%", "NPV") if column not in table]
    if missing:
        raise ValueError(f"The designs have no column {' and no column '.join(missing)}")
    currency = _recorded_currency(table)
    if currency is not None and "currency" in table and set(table["currency"].dropna().astype(str)) - {currency}:
        raise ValueError(f"The table records {currency}, but its currency column names another currency")
    rows = _feasible_rows(table)
    if table[compared].iloc[rows].isna().any(axis=None):
        raise ValueError(f"A feasible design has no finite Grid_Independence_% or {npv_column}")
    independence, npv = (
        pd.to_numeric(table[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)[rows]
        for column in compared
    )
    if not (np.isfinite(independence).all() and np.isfinite(npv).all()):
        raise ValueError(f"A feasible design has no finite Grid_Independence_% or {npv_column}")
    return table, rows, independence, npv, npv_column, currency


def pick_designs(
    designs: Union[OptimizationResult, pd.DataFrame],
    grid_independence: Sequence[float] = (0.5, 0.6, 0.7, 0.8),
) -> pd.DataFrame:
    """Name a few designs of a search: the best NPV, and the best NPV at each level of grid independence.

    Only designs already scored are compared; nothing is simulated.

    Args:
        designs: The result of a search or of :func:`evaluate_design_list`,
            whose ``details["evaluated"]`` is used, or a table with the
            columns ``Grid_Independence_%`` and ``NPV``. Rows whose
            ``Feasible`` is false are left out; without that column every row
            counts as feasible.
        grid_independence: The levels, as fractions from 0 to 1. An empty list
            gives only the best NPV.

    Returns:
        One row per pick, with the columns of the table given. ``Pick`` comes
        first: ``best_npv``, then ``min_grid_independence_<level>`` for each
        level, in the order given: the feasible design with the highest NPV
        that reaches at least that level. ``NPV_vs_Best``, after ``NPV``, is
        the NPV less that of ``best_npv``. Equal NPVs go to the higher
        independence, then to the earlier row. With an ``Objective_NPV``
        column, as in the table of a search, that NPV is the one compared: with
        ``financials.npv_objective = "financed"`` it is the owner's. A level no feasible design
        reaches has an empty row, so whole-number and true/false columns use
        pandas' nullable types. ``attrs["currency"]`` is that of the input,
        when it records one.

    Raises:
        ValueError: If a level is not a fraction from 0 to 1 or is given
            twice, a column is missing, a feasible design has no finite
            independence or NPV, ``Feasible`` holds other values than true and
            false, the table records several currencies, or no design is feasible.
    """
    levels = _grid_independence_levels(grid_independence)
    table, rows, independence, npv, _, currency = _scored_designs(designs)

    # Best first. lexsort is stable, so a full tie keeps the order of the table.
    order = np.lexsort((-independence, -npv))
    picked = {"best_npv": order[0]}
    for level in levels:
        # Divided, not multiplied: 0.55 * 100 is slightly above 55.
        reaching = order[independence[order] / 100.0 >= level]
        picked[f"min_grid_independence_{level}"] = reaching[0] if len(reaching) else None

    nullable = {
        column: "boolean"
        if pd.api.types.is_bool_dtype(dtype)
        else "UInt64"
        if pd.api.types.is_unsigned_integer_dtype(dtype)
        else "Int64"
        for column, dtype in table.dtypes.items()
        if pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_integer_dtype(dtype)
    }
    # Row -1 is in no table, so reindexing leaves it empty.
    positions = [-1 if pick is None else rows[pick] for pick in picked.values()]
    source = table.reset_index(drop=True).set_flags(allows_duplicate_labels=True)
    picks = source.astype(nullable).reindex(positions).reset_index(drop=True)
    picks.insert(0, "Pick", list(picked))
    given_up = [np.nan if pick is None else npv[pick] - npv[order[0]] for pick in picked.values()]
    picks.insert(list(picks).index("NPV") + 1, "NPV_vs_Best", given_up)
    picks.attrs = {} if currency is None else {"currency": currency}
    return picks


_ROOF_COLUMNS = ("Modules", "Tilt", "Azimuth", "Layout")


def battery_steps(
    designs: Union[OptimizationResult, pd.DataFrame], design: Optional[Union[pd.Series, Mapping[str, Any]]] = None
) -> pd.DataFrame:
    """Put the battery sizes of one roof side by side, with what each step to the next size adds.

    A battery can look worth buying although its last part is not. Only
    designs already scored are compared; nothing is simulated.

    Args:
        designs: The result of a search or of :func:`evaluate_design_list`,
            or its table, as for :func:`pick_designs`. The table needs the
            design columns ``Modules``, ``Battery_kWh``, ``Tilt``,
            ``Azimuth`` and ``Layout``.
        design: The roof, as a row of the table or a mapping with ``Modules``,
            ``Tilt``, ``Azimuth`` and ``Layout``; its battery is not read. By
            default the roof of the feasible design with the highest NPV.
            Values match exactly, and an empty one, such as the azimuth of an
            East-West roof, matches an empty one.

    Returns:
        One row per feasible battery size of the roof, from the smallest. After
        the design columns, ``Grid_Independence_%`` and the NPV compared
        (``Objective_NPV`` when the table has it, else ``NPV``):

        - ``Step_kWh``, ``Step_NPV`` and ``Step_Grid_Independence_%`` (in
          percentage points): this size less the one in the row before. The
          first row has none.
        - ``Step_Initial_Cost``, when the table has ``Projected_Initial_Cost``:
          the same for the investment on day one, before support and loan.
        - ``NPV_vs_No_Battery``: the NPV less that of the roof without a
          battery, empty when that is not among the feasible designs.
        - ``Projected_Total_Replacements``, when the table has it.

        ``attrs["currency"]`` is that of the input, when it records one.

    Raises:
        ValueError: As :func:`pick_designs`, and if a design column is
            missing, a battery size is not a finite number of at least zero,
            the roof has fewer than two feasible sizes, or one of them twice.
    """
    table, rows, independence, npv, npv_column, currency = _scored_designs(designs)
    missing = [column for column in (*_ROOF_COLUMNS, "Battery_kWh") if column not in table]
    if missing:
        raise ValueError(f"The designs have no column {' and no column '.join(missing)}")
    if design is None:
        design = table.iloc[rows[np.lexsort((-independence, -npv))[0]]]
    elif not isinstance(design, (pd.Series, Mapping)):
        raise TypeError("'design' must be one row, such as picks.iloc[0], or a mapping")
    absent = [column for column in _ROOF_COLUMNS if column not in design]
    if absent:
        raise ValueError(f"'design' has no {' and no '.join(absent)}")
    feasible = table.iloc[rows]
    same = np.ones(len(rows), dtype=bool)
    for column in _ROOF_COLUMNS:
        wanted = design[column]
        values = feasible[column]
        same &= (values.isna() if pd.isna(wanted) else (values == wanted).fillna(False)).to_numpy(dtype=bool)
    sizes = pd.to_numeric(feasible["Battery_kWh"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)[same]
    if not (np.isfinite(sizes).all() and (sizes >= 0.0).all()):
        raise ValueError("Battery_kWh must be a finite number of at least zero")
    if len(sizes) < 2:
        raise ValueError(
            f"The roof has {len(sizes)} feasible battery size{'' if len(sizes) == 1 else 's'}, and a step needs two. "
            "Score its sizes with evaluate_design_list"
        )
    if len(set(sizes)) < len(sizes):
        raise ValueError("The roof has a battery size twice; keep one design of each size")

    order = np.argsort(sizes)
    chosen = feasible[same].iloc[order].reset_index(drop=True)
    steps = chosen[["Modules", "Battery_kWh", "Tilt", "Azimuth", "Layout"]].copy()
    npv, sizes = npv[same][order], sizes[order]
    steps["Grid_Independence_%"] = independence[same][order]
    steps[npv_column] = npv
    steps["Step_kWh"] = np.diff(sizes, prepend=np.nan)
    steps["Step_NPV"] = np.diff(npv, prepend=np.nan)
    steps["Step_Grid_Independence_%"] = steps["Grid_Independence_%"].diff()
    if "Projected_Initial_Cost" in table:
        steps["Step_Initial_Cost"] = np.diff(chosen["Projected_Initial_Cost"].to_numpy(dtype=float), prepend=np.nan)
    steps["NPV_vs_No_Battery"] = npv - npv[0] if sizes[0] == 0.0 else np.nan
    if "Projected_Total_Replacements" in table:
        steps["Projected_Total_Replacements"] = chosen["Projected_Total_Replacements"]
    steps.attrs = {} if currency is None else {"currency": currency}
    return steps

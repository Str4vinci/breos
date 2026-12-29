"""Simulation orchestration for the public App facade."""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, TypeAlias, cast

import numpy as np
import pandas as pd

from breos._daily_persistence import DailyPersistenceController, daily_persistence_provenance
from breos.app_config import ResolvedAppConfig, SimulationPeriod
from breos.app_inputs import (
    AppRuntimeDependencies,
    PreparedSimulationInputs,
    arrays_with_module_shading,
    prepare_planner_forecast,
    prepare_simulation_inputs_cached,
    unknown_source_metadata,
)
from breos.battery import LEDGER_SCHEMA_VERSION
from breos.degradation.results import DegradationEngineName, build_degradation_summary_from_state
from breos.dispatch_instructions import DispatchInstructions
from breos.economics import TerminalHealthCredit, find_payback_year
from breos.execution import aggregate_jit_cache_states, backend_provenance, config_has_battery
from breos.inverter import InverterUnits, UnitsConversion, _cable_loss_from_net, convert_units
from breos.load_profiles import LOAD_PROFILE_METADATA_KEY
from breos.projection import (
    BASELINE_NETWORK_CREDIT_COLUMNS,
    ProjectionRun,
    ProjectionValue,
    ProjectionYear,
    RestartRecord,
    YearInstructions,
    _pv_inverters_charge,
    build_pv_only_battery_config,
    price_reference_year_rows,
    price_tariff_year_rows_by_step,
    replacement_pack,
    reprice_network_credit_year_rows,
    reprice_tariff_year_rows,
    run_projection,
    starting_pack,
    tariff_records,
    value_projection,
)
from breos.pv.model_options import (
    normalise_model_name,
    solar_position_record,
    solar_position_warning_scope,
    warn_solar_position_fallback,
)
from breos.pv.shading import CIRCUMSOLAR_MODELS, as_shading_table
from breos.smart_charging import (
    PLANNER_MODES,
    TERMINAL_CONVENTION,
    resolve_instructions,
    smart_charging_provenance,
    stored_energy_by_origin,
)
from breos.solar import PVProductionBreakdown
from breos.tariff_options import TariffChoice, choose_cheapest_tariffs
from breos.tariffs import ResolvedTariff, tariff_provenance
from breos.utils import get_hours_per_step
from breos.vehicle import resolve_vehicle_schedule
from breos.vehicle.households import (
    REFERENCE_MONEY_COLUMNS,
    TARIFF_MONEY_COLUMNS,
    VehicleHouseholds,
    household_configs,
    run_vehicle_baseline,
    value_vehicle_households,
)
from breos.weather import WEATHER_METADATA_KEY, build_battery_temperature_series


@dataclass(frozen=True)
class SimulationArtifacts:
    """Intermediate outputs needed to serialize App results."""

    yearly_df: pd.DataFrame
    first_year_results_df: pd.DataFrame
    # The lifetime economics: None for a [period] window, which runs once.
    cost_projection: pd.DataFrame | None
    costs: dict[str, float]
    payback_year: int | None
    lcoe: float | None
    current_soh: float
    total_replacements: int
    total_replacement_cost: float | None
    pv_loss_waterfall: dict[str, Any]
    weather_metadata: dict[str, Any]
    load_profile_metadata: dict[str, Any]
    degradation_summary: dict[str, Any]
    execution: dict[str, Any]
    # The resolved tariff's provenance; None on flat prices.
    tariff: dict[str, Any] | None = None
    # Each [[tariff_change]]'s year, tariff and smart-charging provenance.
    tariff_changes: tuple[dict[str, Any], ...] = ()
    # The cheapest [[tariff_option]] of each year, or None without the tables.
    tariff_choice: TariffChoice | None = None
    # Smart-charging provenance and the project's first and last stored
    # energy by origin; None without configured grid-charging smart charging.
    smart_charging: dict[str, Any] | None = None
    # What revaluation re-prices from: the unpriced projection, and the
    # tariff and static instructions the run dispatched on (None for a
    # daily-persistence run, whose instructions are decided while it runs).
    projection: ProjectionRun | None = None
    resolved_tariff: ResolvedTariff | None = None
    instructions: DispatchInstructions | None = None
    # A [period] run's window record, and its avoided CO2 by pathway (kg)
    # with emissions on; None for a full-year run.
    period: dict[str, Any] | None = None
    period_co2: dict[str, float] | None = None
    # The [reference_tariff]'s provenance and resolution, which priced the
    # no-system household; None when it pays the system's own prices.
    reference_tariff: dict[str, Any] | None = None
    resolved_reference_tariff: ResolvedTariff | None = None
    terminal_health: TerminalHealthCredit | None = None
    # Each end-of-life crossing of the battery, in project order (ADR 0003 E11).
    end_of_life_events: tuple[dict[str, Any], ...] = ()
    # The solar-position method asked for, the one it resolved to on the
    # run's weather, and the offset after each label it applied.
    solar_position: dict[str, Any] | None = None
    vehicle_households: VehicleHouseholds | None = None
    vehicle: dict[str, Any] | None = None
    solver_diagnostics: dict[str, Any] | None = None
    # Year 1's (or the window's) irradiance on the results' steps: "GHI" in
    # W/m2 and "POA_STC_DC", the arrays' STC power at their unshaded
    # plane-of-array irradiance, in W. None when the PV model gave neither.
    irradiance: pd.DataFrame | None = None
    # Year 1's (or the window's) weather, plane-of-array irradiance and DC
    # stages on the results' steps, when timeseries_pv_stages is set
    # (first_year_pv_stages); None otherwise.
    pv_stages: pd.DataFrame | None = None


# The electrical DC losses after the static PVWatts losses, in the waterfall's
# order: column name and PVProductionBreakdown attribute.
_ELECTRICAL_LOSS_COLUMNS = (
    ("PV_DC_Loss_Shading_Mismatch", "shading_mismatch_loss"),
    ("PV_DC_Loss_String_Wiring", "dc_wiring_loss"),
    ("PV_DC_Loss_Parallel_Mismatch", "parallel_mismatch_loss"),
    ("PV_DC_Loss_MPPT_Limit", "mppt_limit_loss"),
)


def pvwatts_loss_column(component: str) -> str:
    """The per-step column of one static PVWatts loss component, for example ``PV_DC_Loss_PVWatts_Soiling``."""
    return "PV_DC_Loss_PVWatts_" + "_".join(
        part.upper() if part == "lid" else part.capitalize() for part in component.split("_")
    )


def _has_initial_age_loss(pv_breakdown: PVProductionBreakdown) -> bool:
    """Whether an array with ``age_years`` removes any energy in year 1."""
    return float(pv_breakdown.age_degradation_loss.sum()) > 0


def first_year_pv_stages(pv_breakdown: PVProductionBreakdown, results_df: pd.DataFrame) -> pd.DataFrame:
    """The weather, plane-of-array irradiance and DC loss stages on the steps of ``results_df``, in its row order.

    Irradiance is in W/m2 and, with several arrays, weighted by array STC
    power; temperatures are in C and wind speed in m/s. The ``PV_DC_Stage_*``
    columns are the DC power (mean W over the step) after each step of the
    loss chain and the ``PV_DC_Loss_*`` columns what a step removes, so that
    ``PV_DC_Stage_Static_Losses`` minus the initial age loss, when an array
    sets ``age_years``, and the four electrical losses is ``PV_DC``. Another
    loss the run does not model is zero.
    """
    if pv_breakdown.weather_in is None or pv_breakdown.stc_weighted is None or not pv_breakdown.stc_power_kw:
        raise ValueError("timeseries_pv_stages needs a PV model that records its weather and irradiance")
    zero = pd.Series(0.0, index=pv_breakdown.module_dc.index)
    weighted = pv_breakdown.stc_weighted / float(pv_breakdown.stc_power_kw)
    columns: dict[str, pd.Series] = {
        "GHI": pv_breakdown.ghi if pv_breakdown.ghi is not None else zero,
        **{name: pv_breakdown.weather_in[name] for name in ("DNI", "DHI", "Air_Temperature", "Wind_Speed")},
        **{name: weighted[name] for name in weighted.columns},
        "PV_DC_Stage_Horizontal": pv_breakdown.horizontal_reference_dc,
        "PV_DC_Stage_POA": pv_breakdown.poa_global_dc,
        "PV_DC_Stage_Shaded": (
            pv_breakdown.poa_shaded_dc if pv_breakdown.poa_shaded_dc is not None else pv_breakdown.poa_global_dc
        ),
        "PV_DC_Stage_Effective": pv_breakdown.front_effective_irradiance_dc,
        "PV_DC_Stage_Rear": pv_breakdown.effective_irradiance_dc,
        "PV_DC_Stage_Module": pv_breakdown.module_dc,
        **{pvwatts_loss_column(name): loss for name, loss in pv_breakdown.pvwatts_component_losses.items()},
        "PV_DC_Stage_Static_Losses": pv_breakdown.dc_after_static_losses,
    }
    if _has_initial_age_loss(pv_breakdown):
        columns["PV_DC_Loss_Initial_Age"] = pv_breakdown.age_degradation_loss
    for column, attribute in _ELECTRICAL_LOSS_COLUMNS:
        loss = getattr(pv_breakdown, attribute)
        columns[column] = loss if loss is not None else zero
    frame = pd.DataFrame({name: series.to_numpy(dtype=float) for name, series in columns.items()}, index=zero.index)
    times = pd.DatetimeIndex(results_df["Datetime"])
    aligned = frame.reindex(times)
    if aligned.isna().to_numpy().any():
        raise ValueError("the PV breakdown does not cover every step of the first-year results")
    return aligned.set_axis(results_df.index)


def first_year_irradiance(pv_breakdown: PVProductionBreakdown, results_df: pd.DataFrame) -> pd.DataFrame | None:
    """The breakdown's irradiance on the steps of ``results_df``, in its row order, or None without it."""
    if pv_breakdown.ghi is None or pv_breakdown.poa_global_stc_dc is None:
        return None
    frame = pd.DataFrame({"GHI": pv_breakdown.ghi, "POA_STC_DC": pv_breakdown.poa_global_stc_dc})
    times = pd.DatetimeIndex(results_df["Datetime"])
    aligned = frame.reindex(times)
    if aligned.isna().to_numpy().any():
        raise ValueError("the PV breakdown does not cover every step of the first-year results")
    return aligned.set_axis(results_df.index)


# The avoided-CO2 columns a result reports for its first year, or its window.
CO2_COLUMNS = ("CO2_Avoided_SelfConsumed_kg", "CO2_Avoided_Export_kg", "CO2_Avoided_Total_kg")


def first_year_co2(projection: pd.DataFrame) -> dict[str, float] | None:
    """A projection's first-row avoided CO2 by pathway (kg), or None when it has no CO2 columns."""
    if not all(column in projection.columns for column in CO2_COLUMNS):
        return None
    return {column: float(projection[column].iloc[0]) for column in CO2_COLUMNS}


def _economics_fields(value: ProjectionValue, period: SimulationPeriod | None) -> dict[str, Any]:
    """The artifact fields a priced projection fills.

    A [period] window shorter than a year keeps its year row, priced at
    year-1 prices, and its avoided CO2, and leaves the lifetime economics
    None: a projection would treat the window as a whole project year.
    """
    if period is None:
        return {
            "yearly_df": value.yearly_df,
            "cost_projection": value.cost_projection,
            "costs": value.costs,
            "payback_year": find_payback_year(value.cost_projection),
            "lcoe": value.lcoe,
            "total_replacement_cost": value.total_replacement_cost,
            "period_co2": None,
            "terminal_health": value.terminal_health,
        }
    return {
        "yearly_df": value.yearly_df,
        "cost_projection": None,
        "costs": value.costs,
        "payback_year": None,
        "lcoe": None,
        "total_replacement_cost": None,
        "period_co2": first_year_co2(value.cost_projection),
        "terminal_health": None,
    }


def _series_energy_kwh(series: pd.Series, freq: str) -> float:
    """Convert a power series in W to energy in kWh."""
    return float(series.fillna(0.0).sum() * get_hours_per_step(freq) / 1000.0)


def _rounded(value: float, digits: int = 2) -> float:
    """Round JSON-facing floats after normalising pandas/numpy scalars."""
    return round(float(value), digits)


def _waterfall_stage(key: str, label: str, energy_kwh: float, previous_kwh: float | None = None) -> dict[str, Any]:
    """Build one ordered stage row for the public loss waterfall."""
    stage: dict[str, Any] = {
        "key": key,
        "label": label,
        "energy_kwh": _rounded(energy_kwh),
    }
    if previous_kwh is not None:
        delta = energy_kwh - previous_kwh
        stage["delta_kwh"] = _rounded(delta)
        stage["delta_pct_of_previous"] = _rounded((delta / previous_kwh * 100.0) if previous_kwh else 0.0)
    return stage


def _bifacial_summary(
    resolved: ResolvedAppConfig, front_effective_dc_kwh: float, rear_gain_dc_kwh: float
) -> dict[str, Any]:
    """Build JSON-safe bifacial configuration and year-1 gain provenance."""
    cfg = resolved.cfg
    default_model = cfg["bifacial_model"]
    default_gcr = cfg["gcr"]
    default_height = cfg["pvrow_height"]
    default_pitch = cfg["pvrow_pitch"]
    # Without pv_arrays, the top-level settings describe the one array.
    arrays = resolved.pv_arrays or [
        {
            "modules": cfg["n_modules"],
            "module": resolved.pv_module_key,
            "bifacial_model": default_model,
            "gcr": default_gcr,
            "pvrow_height": default_height,
            "pvrow_pitch": default_pitch,
        }
    ]

    rows: list[dict[str, Any]] = []
    models: set[str] = set()
    modules = resolved.pv_array_modules or (resolved.pv_params,)
    for index, (array, module) in enumerate(zip(arrays, modules, strict=True)):
        model = str(array.get("bifacial_model", default_model)).strip().lower()
        module_key = array["module"]
        models.add(model)
        row: dict[str, Any] = {
            "array_index": index,
            "modules": int(array["modules"]),
            "module": module_key,
            "model": model,
            "bifaciality": float(module.bifaciality) if module.bifaciality is not None else None,
        }
        if model != "none":
            row.update(
                {
                    "gcr": float(array.get("gcr", default_gcr)),
                    "pvrow_height": float(array.get("pvrow_height", default_height)),
                    "pvrow_pitch": float(array.get("pvrow_pitch", default_pitch)),
                }
            )
        rows.append(row)

    rear_gain_dc_kwh = max(0.0, rear_gain_dc_kwh)
    return {
        "enabled": any(model != "none" for model in models),
        "model": next(iter(models)) if len(models) == 1 else "mixed",
        "rear_gain_effective_dc_kwh": _rounded(rear_gain_dc_kwh),
        "rear_gain_pct_of_front_effective": _rounded(
            rear_gain_dc_kwh / front_effective_dc_kwh * 100.0 if front_effective_dc_kwh else 0.0
        ),
        "arrays": rows,
    }


def _inverter_model_fields(
    resolved: ResolvedAppConfig,
    pv_breakdown: PVProductionBreakdown,
    first_year_results_df: pd.DataFrame,
    freq: str,
    inverter_ac_derate: pd.Series | None,
    inverter_units: InverterUnits | None,
) -> dict[str, Any]:
    """The inverter block's records of an efficiency curve, an AC cable, temperature derating and night draw.

    Each is present only when configured. The AC cable's loss is part of
    ``conversion_loss_kwh``; ``ac_cable.loss_kwh`` reports it alone, from the
    inverter's delivered AC output at each step. A curve read at each step's
    operating voltage reports that voltage's mean, weighted by the DC; its
    ``row_position`` and ``voltage_v`` are then the row of the steps
    without PV.
    """
    fields: dict[str, Any] = {}
    conversion = resolved.inverter_conversion
    electrical = resolved.electrical
    curve = electrical.inverters[0].efficiency_curve if electrical is not None and electrical.inverters else None
    if conversion is not None and curve is not None:
        position = conversion.curve_row
        voltages = curve.voltages_v
        fields["efficiency_curve"] = {
            "row_position": _rounded(position, digits=4),
            "voltage_v": None
            if voltages is None
            else _rounded(float(np.interp(position, np.arange(len(voltages)), voltages)), digits=1),
            "voltage_basis": "fixed",
        }
        operating = pv_breakdown.dc_voltage
        if operating is not None and voltages is not None and len(voltages) > 1:
            weights = pv_breakdown.dc_after_losses.to_numpy(dtype=float).clip(min=0.0)
            weights = np.where(operating.to_numpy(dtype=float) > 0, weights, 0.0)
            mean = float(np.average(operating, weights=weights)) if weights.sum() > 0 else None
            fields["efficiency_curve"].update(
                voltage_basis="operating",
                operating_voltage_v=None if mean is None else _rounded(mean, digits=1),
            )
    cable = resolved.ac_cable
    if inverter_units is not None:
        fields["inverters"], cable_loss_kwh = _inverter_units_summary(
            resolved, pv_breakdown.dc_after_losses, inverter_units, freq, first_year_results_df
        )
    elif cable is not None:
        # A hybrid inverter carries battery discharge to the house and grid.
        # An AC-coupled battery has its own inverter beside the PV inverter.
        frame = first_year_results_df
        delivered = frame["PV_AC_To_Load"] + frame["PV_AC_Export"]
        if resolved.cfg["battery_coupling"] == "ac":
            delivered += frame["PV_AC_To_Battery"]
        else:
            delivered += frame["Battery_AC_To_Load"] + frame["Battery_AC_Export"]
        if resolved.vehicle is not None:
            delivered += frame["PV_AC_To_Vehicle"]
        loss = _cable_loss_from_net(delivered.to_numpy(dtype=float), cable.loss_coefficient_per_w)
        cable_loss_kwh = _series_energy_kwh(pd.Series(loss, index=frame.index), freq)
    if cable is not None:
        fields["ac_cable"] = {
            "conductor_resistance_ohm": _rounded(cable.conductor_resistance_ohm, digits=6),
            "conductor_temp_c": cable.conductor_c,
            "conductor_temp_stated": cable.conductor_temp_c is not None,
            "loss_kwh": _rounded(cable_loss_kwh),
            "loss_pct_at_nameplate": _rounded(cable.loss_pct_at(resolved.inverter_ac_capacity_w or 0.0), digits=4),
        }
    if electrical is not None and any(i.night_consumption_w is not None for i in electrical.inverters):
        night = first_year_results_df["Inverter_Night_Consumption"]
        fields["night_consumption"] = {
            "power_w": sum(i.night_consumption_w or 0.0 for i in electrical.inverters),
            "energy_kwh": _rounded(_series_energy_kwh(night, freq)),
            "hours": _rounded(float((night > 0).sum()) * get_hours_per_step(freq)),
        }
    if inverter_ac_derate is not None:
        assert electrical is not None
        fields["temperature_derating"] = {
            "ambient": "weather" if electrical.environment.inverter_ambient_temp_c is None else "stated",
            "min_output_fraction": _rounded(float(inverter_ac_derate.min()), digits=4),
            "derated_hours": _rounded(float((inverter_ac_derate < 1.0).sum()) * get_hours_per_step(freq)),
        }
    return fields


def _inverter_units_summary(
    resolved: ResolvedAppConfig, pv_dc: pd.Series, units: InverterUnits, freq: str, frame: pd.DataFrame
) -> tuple[list[dict[str, Any]], float]:
    """Each inverter's year-1 energy and the shared feeder loss in kWh.

    The dispatch's own conversion (:func:`breos.inverter.convert_units`),
    repeated on year 1's DC, which no PV degradation has yet reduced.
    """
    assert resolved.electrical is not None
    hours = get_hours_per_step(freq)
    aligned = units.aligned(pd.DatetimeIndex(pv_dc.index))
    battery_config = build_pv_only_battery_config(resolved.cfg, resolved)
    converted = convert_units(
        np.maximum(0.0, pv_dc.to_numpy(dtype=float)) * hours,
        aligned,
        inverter_efficiency=battery_config.inverter_efficiency,
        ac_output_scale=battery_config.ac_output_scale,
        hours_per_step=hours,
        execution_backend=resolved.cfg["execution_backend"],
    )
    # Dispatch removes a proportional share of converted DC, including its
    # loss, after physical clipping. Apply that same share to every unit.
    curtailed = frame["Site_PV_DC_Curtailed"].to_numpy(dtype=float)
    before_limit = frame["PV_DC_To_Inverter"].to_numpy(dtype=float) + curtailed
    cut = np.divide(curtailed, before_limit, out=np.zeros_like(curtailed), where=before_limit > 0)
    kept = 1.0 - cut
    cuts = [cut] * len(converted.inverters)
    feeder_kept = converted.feeder_cable_loss * kept
    charges = _pv_inverters_charge(resolved.cfg, resolved)
    if charges and resolved.export is not None and resolved.export.has_site_limit:
        # The PV that charged the battery was not cut (ADR 0004 C15).
        cut_charge, cut_other = _site_cut_by_group(frame, converted, charges, cut, hours)
        cuts = [cut_charge if charge else cut_other for charge in charges]
        unit_ac = np.array([flows["ac"] for flows in converted.inverters])
        total = unit_ac.sum(axis=0)
        charge_part = np.divide(
            unit_ac[np.array(charges)].sum(axis=0), total, out=np.zeros_like(total), where=total > 0
        )
        feeder_kept = converted.feeder_cable_loss * (
            charge_part * (1.0 - cut_charge) + (1.0 - charge_part) * (1.0 - cut_other)
        )
    # An import cap may also cut the draw of idle units.
    night = frame["Inverter_Night_Consumption"].to_numpy(dtype=float) * hours
    night_share = np.divide(night, converted.night, out=np.zeros_like(night), where=converted.night > 0)
    efficiencies = units.efficiencies(battery_config.inverter_efficiency)
    rows = []
    for number, (inverter, flows) in enumerate(zip(resolved.electrical.inverters, converted.inverters, strict=True)):
        derate = aligned.ac_derate.iloc[:, number].to_numpy(dtype=float)
        unit_cut = cuts[number]
        kept = 1.0 - unit_cut
        row: dict[str, Any] = {
            "inverter": number,
            "ac_capacity_kw": _rounded(units.ac_capacity_w[number] / 1000.0, digits=3),
            "efficiency_pct": _rounded(efficiencies[number] * 100.0),
            "dc_input_kwh": _rounded(float(flows["dc"].sum()) / 1000.0),
            "clipping_kwh": _rounded(float(flows["clipping"].sum()) / 1000.0),
            "conversion_loss_kwh": _rounded(float((flows["conversion_loss"] * kept).sum()) / 1000.0),
            "ac_cable_loss_kwh": _rounded(float((flows["cable_loss"] * kept).sum()) / 1000.0),
            "ac_output_kwh": _rounded(float((flows["ac"] * kept).sum()) / 1000.0),
            "night_consumption_kwh": _rounded(float((flows["night"] * night_share).sum()) / 1000.0),
        }
        if resolved.export is not None and resolved.export.has_site_limit:
            row["site_curtailment_kwh"] = _rounded(float(((flows["dc"] - flows["clipping"]) * unit_cut).sum()) / 1000.0)
        if not inverter.charges_battery:
            row["charges_battery"] = False
        if inverter.temperature_derating is not None:
            row["temperature_derating"] = {
                "min_output_fraction": _rounded(float(derate.min()), digits=4),
                "derated_hours": _rounded(float((derate < 1.0).sum()) * hours),
            }
        rows.append(row)
    return rows, float(feeder_kept.sum()) / 1000.0


def _site_cut_by_group(
    frame: pd.DataFrame, converted: UnitsConversion, charges: tuple[bool, ...], cut: np.ndarray, hours: float
) -> tuple[np.ndarray, np.ndarray]:
    """Each step's share of the charging and of the other inverters' AC that the site export limit cut.

    The dispatch's own split (:func:`breos._dispatch._site_cut_shares`), on
    the steps in which PV charged the battery; elsewhere every inverter gives
    the same share ``cut``. Both groups' shares are one rate times a weight
    the report knows exactly, so the rate is read back from the curtailed DC
    rather than rebuilt from DC minus loss, which would amplify rounding.
    """
    charge_ac_all, charge_dc_all = converted.group(charges)
    charge_ac, charge_dc = charge_ac_all / hours, charge_dc_all / hours
    pv_ac = converted.ac / hours
    curtailed = frame["Site_PV_DC_Curtailed"].to_numpy(dtype=float)
    before = frame["PV_DC_To_Inverter"].to_numpy(dtype=float) + curtailed
    to_battery = frame["PV_AC_To_Battery"].to_numpy(dtype=float)
    cut_charge, cut_other = cut.copy(), cut.copy()
    for i in np.flatnonzero((cut > 0.0) & (to_battery > 0.0) & (charge_ac > 0.0)):
        group_ac = min(pv_ac[i], charge_ac[i])
        group_dc = min(before[i], charge_dc[i])
        weight_charge = max(0.0, group_ac - to_battery[i]) / group_ac
        weight_other = 1.0 if pv_ac[i] - group_ac > 0.0 else 0.0
        eligible_dc = group_dc * weight_charge + (before[i] - group_dc) * weight_other
        rate = min(1.0, curtailed[i] / eligible_dc) if eligible_dc > 0.0 else 0.0
        cut_charge[i], cut_other[i] = min(1.0, rate * weight_charge), rate * weight_other
    return cut_charge, cut_other


def _near_shading_summary(
    resolved: ResolvedAppConfig, pv_breakdown: PVProductionBreakdown, poa_dc: float, poa_shaded_dc: float
) -> dict[str, Any] | None:
    """The near-shading inputs of each array that has any, and their loss, or None when no array has."""
    if pv_breakdown.poa_shaded_dc is None:
        return None
    cfg = resolved.cfg
    arrays = []
    # A system without pv_arrays is one array with the top-level settings.
    for index, arr in enumerate(arrays_with_module_shading(resolved) or [cfg]):
        table = as_shading_table(arr.get("shading"))
        row_shade = arr["tracking"] == "single_axis" and not arr["backtrack"]
        layout = arr.get("dual_axis_layout") if arr["tracking"] == "dual_axis" else None
        if table is None and layout is None and not row_shade:
            continue
        transposition = normalise_model_name(arr.get("transposition_model", cfg["transposition_model"]))
        arrays.append(
            {
                "array": index,
                **({"form": "tracker_rows" if row_shade else "dual_axis_layout"} if table is None else table.as_dict()),
                **({"tracker_row_gcr": float(arr.get("gcr", cfg["gcr"]))} if row_shade else {}),
                **({"dual_axis_layout": layout} if layout is not None else {}),
                "circumsolar_shaded_with_beam": transposition in CIRCUMSOLAR_MODELS,
            }
        )
    loss = poa_dc - poa_shaded_dc
    return {
        "loss_kwh": _rounded(loss),
        "loss_pct_of_poa": _rounded(loss / poa_dc * 100.0 if poa_dc else 0.0),
        "flat_shading_pct": float(pv_breakdown.pvwatts_components_pct["shading"]),
        "arrays": arrays,
    }


def _shading_mismatch_summary(
    resolved: ResolvedAppConfig, pv_breakdown: PVProductionBreakdown, freq: str
) -> dict[str, Any] | None:
    """The electrical effect of the modules' own shading, per string, or None without module shading."""
    if pv_breakdown.shading_mismatch_loss is None or resolved.electrical is None:
        return None
    environment = resolved.electrical.environment
    strings = []
    for index, loss in sorted((pv_breakdown.string_shading_mismatch or {}).items()):
        shading = resolved.electrical.strings[index].module_shading
        assert shading is not None
        strings.append({"string": index, "loss_kwh": _rounded(_series_energy_kwh(loss, freq)), **shading.as_dict()})
    return {
        "loss_kwh": _rounded(_series_energy_kwh(pv_breakdown.shading_mismatch_loss, freq)),
        "bypass_diode_voltage_v": environment.bypass_diode_v,
        "bypass_diode_voltage_stated": environment.bypass_diode_voltage_v is not None,
        "strings": strings,
    }


def _parallel_mismatch_summary(
    resolved: ResolvedAppConfig, pv_breakdown: PVProductionBreakdown, freq: str
) -> dict[str, Any] | None:
    """What strings in parallel lose by sharing an input's voltage, per input, or None when none do."""
    if pv_breakdown.parallel_mismatch_loss is None or resolved.electrical is None:
        return None
    inputs = []
    for (inverter, mppt), loss in sorted((pv_breakdown.input_parallel_mismatch or {}).items()):
        strings = [
            i
            for i, string in enumerate(resolved.electrical.strings)
            if (string.inverter, string.mppt) == (inverter, mppt)
        ]
        inputs.append(
            {
                "inverter": inverter,
                "mppt": mppt,
                "strings": strings,
                "loss_kwh": _rounded(_series_energy_kwh(loss, freq)),
            }
        )
    return {"loss_kwh": _rounded(_series_energy_kwh(pv_breakdown.parallel_mismatch_loss, freq)), "inputs": inputs}


def _build_pv_loss_waterfall(
    pv_breakdown: PVProductionBreakdown,
    first_year_results_df: pd.DataFrame,
    resolved: ResolvedAppConfig,
    inverter_ac_derate: pd.Series | None = None,
    inverter_units: InverterUnits | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable year-1 PV loss waterfall, or the window's for a [period] run."""
    cfg = resolved.cfg
    freq = cfg["resolution"]
    horizontal_dc = _series_energy_kwh(pv_breakdown.horizontal_reference_dc, freq)
    poa_dc = _series_energy_kwh(pv_breakdown.poa_global_dc, freq)
    front_effective_dc = _series_energy_kwh(pv_breakdown.front_effective_irradiance_dc, freq)
    rear_gain_dc = _series_energy_kwh(pv_breakdown.rear_gain_dc, freq)
    effective_dc = _series_energy_kwh(pv_breakdown.effective_irradiance_dc, freq)
    module_dc = _series_energy_kwh(pv_breakdown.module_dc, freq)
    dc_after_static = _series_energy_kwh(pv_breakdown.dc_after_static_losses, freq)
    # Module age is counted at the start of each year, so year 1 is degraded
    # only by the initial age of the arrays that set age_years.
    pv_dc_generation = _series_energy_kwh(first_year_results_df["PV_DC"], freq)

    inverter_ac_capacity_w = resolved.inverter_ac_capacity_w or 0.0

    def e(column: str) -> float:
        return _series_energy_kwh(first_year_results_df[column], freq)

    pv_dc_to_battery = e("PV_DC_To_Battery")
    pv_dc_to_inverter = e("PV_DC_To_Inverter")
    curtailment = e("PV_DC_Curtailed")
    direct_pv_ac = e("PV_AC_To_Load")
    export_ac = e("PV_AC_Export")
    battery_ac = e("Battery_AC_To_Load")
    pv_origin_battery_ac = e("PV_Origin_Battery_AC_To_Load")
    pv_origin_vehicle_ac = e("PV_Origin_Vehicle_AC_To_Load") if resolved.vehicle is not None else 0.0
    usable_system_production = direct_pv_ac + pv_origin_battery_ac + export_ac
    vehicle_exports = {}
    if resolved.vehicle is not None:
        usable_system_production += pv_origin_vehicle_ac
        if resolved.vehicle.mode == "v2g":
            pv_origin_vehicle_export = e("PV_Origin_Vehicle_AC_Export")
            usable_system_production += pv_origin_vehicle_export
            vehicle_exports = {
                "pv_origin_vehicle_export_kwh": _rounded(pv_origin_vehicle_export),
                "vehicle_export_all_origins_kwh": _rounded(e("Vehicle_AC_Export")),
            }
    battery_exports = {}
    if resolved.smart_charging is not None and resolved.smart_charging.export_periods:
        pv_origin_battery_export = e("PV_Origin_Battery_AC_Export")
        usable_system_production += pv_origin_battery_export
        battery_exports = {
            "pv_origin_battery_export_kwh": _rounded(pv_origin_battery_export),
            "battery_export_all_origins_kwh": _rounded(e("Battery_AC_Export")),
        }
    inverter_conversion = e("Inverter_Loss")
    direct_pv_conversion = e("PV_Direct_Inverter_Loss")
    battery_discharge_conversion = e("Battery_Inverter_Loss")
    # An AC-coupled battery has its own inverter (ADR 0004 C8): the inverter
    # block stays the PV inverter's, and the battery's conversion is reported
    # in a block of its own.
    battery_inverter: dict[str, Any] | None = None
    if resolved.battery_inverter_ac_capacity_w is not None:
        charge_conversion = e("PV_Charge_Conversion_Loss") + e("Grid_Charge_Conversion_Loss")
        battery_inverter = {
            "ac_capacity_kw": _rounded(resolved.battery_inverter_ac_capacity_w / 1000.0, digits=3),
            "efficiency_pct": _rounded(cfg["battery_inverter_efficiency"] * 100.0),
            "conversion_loss_kwh": _rounded(charge_conversion + battery_discharge_conversion),
            "charge_conversion_loss_kwh": _rounded(charge_conversion),
            "discharge_conversion_loss_kwh": _rounded(battery_discharge_conversion),
        }
        inverter_conversion = direct_pv_conversion
        battery_discharge_conversion = 0.0

    pvwatts_components = {
        name: _rounded(_series_energy_kwh(loss, freq)) for name, loss in pv_breakdown.pvwatts_component_losses.items()
    }
    dispatch: dict[str, Any] = {
        "curtailment_kwh": _rounded(curtailment),
        "battery_charge_loss_kwh": _rounded(e("Battery_Charge_Loss")),
        "battery_discharge_loss_kwh": _rounded(e("Battery_Discharge_Loss")),
        "battery_standby_loss_kwh": _rounded(e("Standby_Loss")),
    }
    dispatch["battery_round_trip_loss_kwh"] = _rounded(
        dispatch["battery_charge_loss_kwh"] + dispatch["battery_discharge_loss_kwh"]
    )

    stages = [
        _waterfall_stage("horizontal_reference_dc", "Horizontal irradiance reference", horizontal_dc),
        _waterfall_stage("transposition", "Plane-of-array transposition", poa_dc, horizontal_dc),
    ]
    poa_shaded_dc = poa_dc
    if pv_breakdown.poa_shaded_dc is not None:
        # The arrays' near-shading tables and the shade between tracker rows.
        poa_shaded_dc = _series_energy_kwh(pv_breakdown.poa_shaded_dc, freq)
        stages.append(_waterfall_stage("near_shading", "Near shading", poa_shaded_dc, poa_dc))
    stages += [
        _waterfall_stage("iam", "Front-side incidence-angle modifier", front_effective_dc, poa_shaded_dc),
        _waterfall_stage("bifacial_rear_gain", "Bifacial rear gain", effective_dc, front_effective_dc),
        _waterfall_stage("temperature", "Cell temperature", module_dc, effective_dc),
        _waterfall_stage("pvwatts_static", "Static PVWatts losses", dc_after_static, module_dc),
    ]
    after_age = dc_after_static
    if _has_initial_age_loss(pv_breakdown):
        # Arrays already in service when the simulation starts.
        after_age = dc_after_static - _series_energy_kwh(pv_breakdown.age_degradation_loss, freq)
        stages.append(_waterfall_stage("initial_age", "Initial module age", after_age, dc_after_static))
    after_mismatch = after_age
    if pv_breakdown.shading_mismatch_loss is not None:
        # The electrical effect of uneven shading on the strings' modules.
        after_mismatch = after_age - _series_energy_kwh(pv_breakdown.shading_mismatch_loss, freq)
        stages.append(_waterfall_stage("shading_mismatch", "Shading mismatch", after_mismatch, after_age))
    after_wiring = after_mismatch
    if pv_breakdown.dc_wiring_loss is not None:
        # The strings' cables, when the topology gives them.
        after_wiring = after_mismatch - _series_energy_kwh(pv_breakdown.dc_wiring_loss, freq)
        stages.append(_waterfall_stage("dc_wiring", "DC cables", after_wiring, after_mismatch))
    after_parallel = after_wiring
    if pv_breakdown.parallel_mismatch_loss is not None:
        # String-level energy: strings on different curves share an input's voltage.
        after_parallel = after_wiring - _series_energy_kwh(pv_breakdown.parallel_mismatch_loss, freq)
        stages.append(_waterfall_stage("parallel_mismatch", "Strings in parallel", after_parallel, after_wiring))
    if pv_breakdown.mppt_limit_loss is not None:
        # String-level energy: the inverter's input limits.
        after_limits = after_parallel - _series_energy_kwh(pv_breakdown.mppt_limit_loss, freq)
        stages.append(_waterfall_stage("mppt_limits", "Inverter input limits", after_limits, after_parallel))

    battery_begin = float(first_year_results_df["Battery_Energy_Beginning"].iloc[0]) / 1000.0
    battery_end = float(first_year_results_df["Battery_Energy_End"].iloc[-1]) / 1000.0
    battery_charge_stored = e("Battery_Charge_Stored")
    battery_discharge_dc = e("Battery_Discharge_DC")
    standby = e("Standby_Loss")
    capacity_window = e("Capacity_Window_Loss")
    replacement_removed = e("Battery_Replacement_Energy_Removed")
    replacement_added = e("Battery_Replacement_Energy_Added")
    dispatch.update(
        {
            "capacity_window_loss_kwh": _rounded(capacity_window),
            "replacement_energy_removed_kwh": _rounded(replacement_removed),
            "replacement_energy_added_kwh": _rounded(replacement_added),
            "stored_energy_report": "energy_balance.battery_stored_energy",
        }
    )
    battery_residual = (
        battery_begin
        + battery_charge_stored
        + replacement_added
        - battery_discharge_dc
        - standby
        - capacity_window
        - replacement_removed
        - battery_end
    )

    return {
        "basis": "year_1" if resolved.period is None else "period",
        "unit": "kWh",
        "flow_unit": "kWh per year" if resolved.period is None else "kWh over the period",
        "state_unit": "kWh at period boundary",
        "ledger_schema_version": LEDGER_SCHEMA_VERSION,
        "stages": stages,
        "bifacial": _bifacial_summary(resolved, front_effective_dc, rear_gain_dc),
        "near_shading": _near_shading_summary(resolved, pv_breakdown, poa_dc, poa_shaded_dc),
        "shading_mismatch": _shading_mismatch_summary(resolved, pv_breakdown, freq),
        "parallel_mismatch": _parallel_mismatch_summary(resolved, pv_breakdown, freq),
        "pvwatts": {
            "components_pct": {name: float(value) for name, value in pv_breakdown.pvwatts_components_pct.items()},
            "components_kwh": pvwatts_components,
            "combined_pct": _rounded(pv_breakdown.pvwatts_combined_pct, digits=4),
            "combined_kwh": _rounded(module_dc - dc_after_static),
        },
        "inverter": {
            "ac_capacity_kw": _rounded(inverter_ac_capacity_w / 1000.0, digits=3),
            "efficiency_pct": _rounded(cfg["inverter_efficiency"] * 100.0),
            "conversion_loss_kwh": _rounded(inverter_conversion),
            "direct_pv_conversion_loss_kwh": _rounded(direct_pv_conversion),
            "battery_discharge_conversion_loss_kwh": _rounded(battery_discharge_conversion),
            **_inverter_model_fields(
                resolved, pv_breakdown, first_year_results_df, freq, inverter_ac_derate, inverter_units
            ),
        },
        **({} if battery_inverter is None else {"battery_inverter": battery_inverter}),
        "dispatch": dispatch,
        "energy_balance": {
            "pv_dc": {
                "generation_kwh": _rounded(pv_dc_generation),
                "to_inverter_kwh": _rounded(pv_dc_to_inverter),
                "to_battery_kwh": _rounded(pv_dc_to_battery),
                "curtailed_kwh": _rounded(curtailment),
                "residual_kwh": _rounded(pv_dc_generation - pv_dc_to_inverter - pv_dc_to_battery - curtailment, 6),
            },
            "ac_delivery": {
                "direct_pv_to_load_kwh": _rounded(direct_pv_ac),
                "pv_origin_battery_to_load_kwh": _rounded(pv_origin_battery_ac),
                "battery_to_load_all_origins_kwh": _rounded(battery_ac),
                "export_kwh": _rounded(export_ac),
                "usable_system_production_kwh": _rounded(usable_system_production),
                **battery_exports,
                **(
                    {
                        "pv_origin_vehicle_to_load_kwh": _rounded(pv_origin_vehicle_ac),
                        "pv_to_vehicle_kwh": _rounded(e("PV_AC_To_Vehicle")),
                    }
                    if resolved.vehicle is not None
                    else {}
                ),
                **vehicle_exports,
                **({} if battery_inverter is None else {"pv_to_battery_kwh": _rounded(e("PV_AC_To_Battery"))}),
            },
            "battery_stored_energy": {
                "beginning_kwh": _rounded(battery_begin),
                "charge_stored_kwh": _rounded(battery_charge_stored),
                "discharge_dc_kwh": _rounded(battery_discharge_dc),
                "standby_loss_kwh": _rounded(standby),
                "capacity_window_loss_kwh": _rounded(capacity_window),
                "replacement_energy_removed_kwh": _rounded(replacement_removed),
                "replacement_energy_added_kwh": _rounded(replacement_added),
                "ending_kwh": _rounded(battery_end),
                "residual_kwh": _rounded(battery_residual, 6),
            },
        },
    }


# The restart record that an earlier run on these inputs saved, and whether this run has another
# end-of-life rule; None if there is no record.
SavedRecord: TypeAlias = Callable[[PreparedSimulationInputs], tuple[RestartRecord, bool] | None]


# One solar_position = "auto" fallback warning per run, however many times
# the run computes the sun position (arrays, terrain shading, forecast files).
@solar_position_warning_scope()
def run_app_simulation(
    resolved: ResolvedAppConfig,
    deps: AppRuntimeDependencies,
    *,
    instructions: YearInstructions | None = None,
    restart: SavedRecord | None = None,
) -> SimulationArtifacts:
    """Run the weather/PV/load/battery/economics simulation pipeline.

    ``instructions`` replaces the dispatch instructions the ``[smart_charging]``
    table would give, for a validation tool that replays a schedule of its
    own (``tools/oracles/replay.py``). They must be resolved on the simulated
    index. They are one set every project year replays, one set per project
    year, or a year planner asked as each year begins (ADR 0002 A16); the
    projection's ``year_instructions`` records what each year dispatched on.
    The run then reports no smart-charging provenance, since the table did
    not produce them. App never passes them.

    With ``restart``, asked once the inputs are ready, the projection keeps a
    restart record and no step flows. If it returns an earlier record, only
    year 1 and the years that :func:`~breos.projection.restart_year` names are
    simulated.
    """
    cfg = resolved.cfg
    # Resolve the backend before anything is fetched or computed. Input
    # preparation can hit the network for weather, so a missing optional
    # dependency should be reported now rather than after a download.
    execution_backend = cfg["execution_backend"]
    # Asked the way the dispatch asks it, so the run and its provenance agree
    # on what counts as PV-only.
    has_battery = config_has_battery(cfg)
    execution = backend_provenance(
        execution_backend,
        pv_only=not has_battery and resolved.vehicle is None,
        requested=resolved.requested_execution_backend,
    )
    spec = resolved.smart_charging
    battery_export = spec is not None and bool(spec.export_periods)
    planned = instructions is None and spec is not None and spec.mode in PLANNER_MODES and has_battery
    if planned and execution_backend == "python" and cfg["resolution"] == "15min":
        # Warned before any input is prepared: the planner solves a dynamic
        # program every simulated day, which the Python backend runs slowly.
        warnings.warn(
            "smart_charging mode = 'daily_persistence' re-plans every day, which is slow on the Python backend "
            "at 15-minute resolution; install the breos[fast] extra, and leave execution_backend at 'auto' or "
            "set it to 'numba', for this mode.",
            UserWarning,
            stacklevel=3,
        )

    inputs = prepare_simulation_inputs_cached(cfg, resolved, deps)
    # Reused inputs skip the preparation that warns about an "auto" fallback,
    # so the run warns from its own record. Inside this run's scope, a run
    # whose preparation warned already does not warn again.
    solar_position = solar_position_record(cfg["solar_position"], inputs.weather, cfg["resolution"])
    warn_solar_position_fallback(solar_position["requested"], solar_position["resolved"])

    # A [period] window runs once. Replayed as project years, it would carry
    # degradation over copies of one window as if each were a year.
    period = resolved.period
    projection_years = cfg["projection_years"] if period is None else 1
    degradation_rate = cfg["pv_degradation_rate"]

    # A window bills the fixed charge on its civil days: a DST day has 23 or
    # 25 hours but is one day of the tariff.
    extra = {"Billed_Days": float(period.days)} if period is not None else {}

    vehicle = resolved.vehicle
    schedule = (
        None
        if vehicle is None
        else resolve_vehicle_schedule(
            vehicle,
            pd.DatetimeIndex(inputs.dc_system_base.index),
            timezone=resolved.timezone,
            reference_year=int(cfg["start_date"][:4]),
        )
    )
    vehicle_temperature = (
        None
        if vehicle is None
        else build_battery_temperature_series(
            vehicle.battery_temperature,
            pd.DatetimeIndex(inputs.dc_system_base.index),
            weather_df=inputs.weather,
            indoor_model={"enabled": False},
        )
    )
    limit = (cfg.get("smart_charging") or {}).get("grid_import_limit_w")
    grid_limit = np.inf if limit is None else float(limit)

    def year_inputs(year_idx: int) -> ProjectionYear:
        pv_degradation_factor = (1 - degradation_rate) ** year_idx
        return ProjectionYear(
            pv_degradation_factor=pv_degradation_factor,
            pv_dc=inputs.dc_system_base * pv_degradation_factor,
            houseload=inputs.load_data,
            temperature_series=inputs.temperature_series,
            extra=extra,
            inverter_ac_derate=inputs.inverter_ac_derate,
            inverter_curve_row=inputs.inverter_curve_row,
            inverter_units=inputs.inverter_units,
            vehicle_schedule=schedule,
            vehicle_temperature_series=vehicle_temperature,
        )

    # Every project year replays the start-year calendar (ADR 0002 A2), so the
    # tariff is resolved once, on the simulated index.
    tariff = (
        resolved.tariff.resolve(pd.DatetimeIndex(inputs.dc_system_base.index), resolved.timezone)
        if resolved.tariff
        else None
    )
    reference_tariff = (
        resolved.reference_tariff.resolve(pd.DatetimeIndex(inputs.dc_system_base.index), resolved.timezone)
        if resolved.reference_tariff
        else None
    )
    # The instructions follow the tariff's calendar, so they too are resolved
    # once and replayed every year.
    from_spec = instructions is None
    day_controller: DailyPersistenceController | None = None
    if planned:
        # daily_persistence decides each civil day while the run goes (ADR
        # 0002 A12); it has no static instructions to resolve.
        assert spec is not None and tariff is not None
        planner_forecast = prepare_planner_forecast(
            cfg, resolved, deps, inputs, pd.DatetimeIndex(inputs.dc_system_base.index)
        )
        day_controller = DailyPersistenceController.for_run(
            spec,
            tariff,
            freq=cfg["resolution"],
            execution_backend=execution_backend,
            forecast=planner_forecast,
            standalone_tariff=resolved.tariff if resolved.period is not None else None,
        )
    elif from_spec:
        # Static instructions run on the static path: slicing them per civil
        # day through the controller seam (ADR 0002 A11) dispatches the same
        # steps, only slower.
        instructions = resolve_instructions(spec, tariff) if spec is not None and has_battery else None
    later_tariffs = {
        change.from_year: change.tariff.resolve(pd.DatetimeIndex(inputs.dc_system_base.index), resolved.timezone)
        for change in resolved.tariff_changes
    }
    options = [
        (option, option.tariff.resolve(pd.DatetimeIndex(inputs.dc_system_base.index), resolved.timezone))
        for option in resolved.tariff_options
    ]
    if options and instructions is not None:
        raise ValueError("tariff_option needs a battery that follows no instructions")
    year_instructions: YearInstructions | None = None if day_controller is not None else instructions
    change_records: list[dict[str, Any]] = []
    if later_tariffs:
        if not (instructions is None or isinstance(instructions, DispatchInstructions)):
            raise ValueError("tariff_change sets the instructions of each year itself")
        sets: list[DispatchInstructions | None] = [instructions] * projection_years
        for change in resolved.tariff_changes:
            later, control = later_tariffs[change.from_year], change.smart_charging
            later_set = resolve_instructions(control, later) if control is not None and has_battery else None
            sets[change.from_year - 1 :] = [later_set] * (projection_years - change.from_year + 1)
            record = {
                "from_year": change.from_year,
                "tariff": tariff_provenance(later, calendar_year=int(cfg["start_date"][:4])),
            }
            if control is not None and later_set is not None:
                record["smart_charging"] = smart_charging_provenance(control, later_set, later)
            change_records.append(record)
        if any(item is not None for item in sets):
            year_instructions = sets
    project = functools.partial(
        run_projection,
        cfg,
        resolved,
        projection_years,
        year_inputs,
        has_battery=has_battery,
        execution_backend=execution_backend,
        observe_jit_per_year=True,
        tariff=tariff,
        instructions=year_instructions,
        # Kept so App.revalue can re-price the tariff without re-simulating,
        # which it always does with a tariff change.
        record_period_energy=not later_tariffs,
        day_controller=day_controller,
        # A [period] window is one standalone span; project years replay one
        # calendar, so a civil day cut by a year's end continues next year.
        replay_seam=period is None,
        reference_tariff=reference_tariff,
        vehicle_config=vehicle,
        grid_import_limit_w=grid_limit,
        tariff_changes=later_tariffs,
    )
    if restart is None:
        projection = project(
            record_priced_flows=not later_tariffs
            and (
                battery_export
                or vehicle is not None
                or (resolved.export is not None and resolved.export.has_site_limit)
                or _price_blind(instructions, day_controller)
            )
        )
    else:
        projection = project(record_restart=True, restart_from=restart(inputs))
        if projection.first_year_results_df is None:
            # The result reads year 1 step by step, and the record does not hold that table.
            year_one = project(only_first_year=True)
            projection = replace(
                projection,
                first_year_results_df=year_one.first_year_results_df,
                jit_cache_states=[*year_one.jit_cache_states, *projection.jit_cache_states],
            )
    tariff_choice = None
    if options:
        yearly, tariff_choice = choose_cheapest_tariffs(
            projection, options, cfg, export=resolved.export, fixed_reference=reference_tariff is not None
        )
        # The flows have done their work: a revaluation simulates again.
        projection = replace(projection, yearly_df=yearly, priced_flows=None)
    first_year_results_df = cast(pd.DataFrame, projection.first_year_results_df)
    current_soh = projection.carry.soh_pct
    degradation_state = projection.carry.degradation_state
    total_replacements = projection.total_replacements
    jit_cache_states = projection.jit_cache_states
    degradation_engine = cfg["degradation_engine"]
    blast_model = cfg["blast_model"]

    vehicle_households = None
    vehicle_result = None
    if vehicle is None:
        value = value_projection(cfg, resolved, projection)
    else:
        assert schedule is not None
        configs = household_configs(vehicle)
        runs = {
            "R0": run_vehicle_baseline(
                projection_years,
                year_inputs,
                configs["R0"],
                freq=cfg["resolution"],
                execution_backend=execution_backend,
                grid_import_limit_w=grid_limit,
                site_import_limit_w=float("inf") if resolved.export is None else resolved.export.site_limits_w[0],
            ),
            "R2": projection,
        }
        if "R1" in configs:
            runs["R1"] = run_projection(
                cfg,
                resolved,
                projection_years,
                year_inputs,
                has_battery=has_battery,
                execution_backend=execution_backend,
                tariff=tariff,
                instructions=instructions,
                record_priced_flows=True,
                vehicle_config=configs["R1"],
                grid_import_limit_w=grid_limit,
            )
        vehicle_households = VehicleHouseholds(runs, schedule)
        value, vehicle_result = value_vehicle_households(cfg, resolved, vehicle_households, tariff, reference_tariff)
    economics = _economics_fields(value, period)
    yearly_df = economics["yearly_df"]

    replacement_events = [
        {"year": int(year), "count": int(count)}
        for year, count in zip(yearly_df["Year"], yearly_df["Replacements"], strict=True)
        if count
    ]
    degradation_summary = build_degradation_summary_from_state(
        engine=cast(DegradationEngineName, degradation_engine),
        model_key=str(blast_model) if blast_model is not None else cfg["calendar_model"],
        final_soh_pct=current_soh,
        replacement_events=replacement_events,
        state=degradation_state,
        used_pack=starting_pack(cfg) if has_battery else None,
        replacement_pack=replacement_pack(cfg) if has_battery else None,
    )

    if execution_backend == "numba":
        execution["jit_cache"] = aggregate_jit_cache_states(jit_cache_states)

    smart_charging = None
    starts_later = instructions is None and year_instructions is not None
    if starts_later or (
        from_spec and spec is not None and tariff is not None and (instructions is not None or planned)
    ):
        first = first_year_results_df.iloc[0]
        carry = projection.carry
        # The terminal convention is physical carry, so the state the
        # project starts and ends in is reported rather than assumed.
        stored = {
            "initial_stored_energy": stored_energy_by_origin(
                first["Battery_Energy_Beginning"],
                first["Battery_PV_Origin_Energy_Beginning"],
                first["Battery_Grid_Origin_Energy_Beginning"],
            ),
            "final_stored_energy": stored_energy_by_origin(
                carry.energy_wh or 0.0, carry.pv_origin_energy_wh or 0.0, carry.grid_origin_energy_wh or 0.0
            ),
        }
        if planned:
            executed = projection.controller_instructions
            assert executed is not None and spec is not None and tariff is not None
            assert isinstance(day_controller, DailyPersistenceController)
            smart_charging = daily_persistence_provenance(
                spec, tariff, executed, **stored, forecast=day_controller.forecast
            )
        elif starts_later:
            # A tariff change starts it; provenance.tariff_changes has its settings.
            smart_charging = {"mode": "disabled", "terminal_convention": TERMINAL_CONVENTION, **stored}
        else:
            assert isinstance(instructions, DispatchInstructions) and spec is not None and tariff is not None
            smart_charging = {**smart_charging_provenance(spec, instructions, tariff), **stored}

    return SimulationArtifacts(
        **economics,
        first_year_results_df=first_year_results_df,
        current_soh=current_soh,
        total_replacements=total_replacements,
        end_of_life_events=projection.end_of_life_events,
        solver_diagnostics=inputs.pv_breakdown.solver_diagnostics,
        irradiance=first_year_irradiance(inputs.pv_breakdown, first_year_results_df),
        pv_stages=(
            first_year_pv_stages(inputs.pv_breakdown, first_year_results_df)
            if resolved.cfg["timeseries_pv_stages"]
            else None
        ),
        pv_loss_waterfall=_build_pv_loss_waterfall(
            inputs.pv_breakdown, first_year_results_df, resolved, inputs.inverter_ac_derate, inputs.inverter_units
        ),
        weather_metadata=dict(inputs.weather.attrs.get(WEATHER_METADATA_KEY, unknown_source_metadata("weather"))),
        load_profile_metadata=dict(
            inputs.load_data.attrs.get(LOAD_PROFILE_METADATA_KEY, unknown_source_metadata("load-profile"))
        ),
        degradation_summary=degradation_summary,
        execution=execution,
        smart_charging=smart_charging,
        tariff_changes=tuple(change_records),
        tariff_choice=tariff_choice,
        projection=projection,
        # Only one static set can be re-resolved and compared on revaluation.
        instructions=instructions if isinstance(instructions, DispatchInstructions) else None,
        period=period.record() if period is not None else None,
        **_tariff_fields(resolved, tariff, reference_tariff),
        solar_position=solar_position,
        vehicle_households=vehicle_households,
        vehicle=vehicle_result,
    )


def _price_blind(instructions: object, day_controller: object) -> bool:
    """Whether a run dispatches without reading a tariff, so any schedule can price its stored flows.

    Greedy dispatch, with or without a battery, never sees the tariff.
    Static instructions, per-year instructions, a year planner and a daily
    controller all follow the tariff's periods or prices, so such a run keeps
    no step flows and a new schedule simulates it again.
    """
    return instructions is None and day_controller is None


def _tariff_fields(
    resolved: ResolvedAppConfig, tariff: ResolvedTariff | None, reference: ResolvedTariff | None
) -> dict[str, Any]:
    """The artifact fields of a run's tariff and no-system reference tariff: each resolved, and its record."""
    records = tariff_records(resolved, tariff, reference, calendar_year=int(resolved.cfg["start_date"][:4]))
    return {
        "tariff": records.get("tariff"),
        "resolved_tariff": tariff,
        "reference_tariff": records.get("reference_tariff"),
        "resolved_reference_tariff": reference,
    }


def _simulated_index(artifacts: SimulationArtifacts) -> pd.DatetimeIndex:
    """The calendar a finished run simulated, which a reference tariff is resolved on."""
    for resolved in (artifacts.resolved_tariff, artifacts.resolved_reference_tariff):
        if resolved is not None:
            return resolved.index
    return pd.DatetimeIndex(artifacts.first_year_results_df["Datetime"])


def _same_step_prices(tariff: ResolvedTariff, old: ResolvedTariff) -> bool:
    """Whether two tariffs on one calendar price every step's import and export alike."""
    return tariff.import_price_per_kwh == old.import_price_per_kwh and (
        tariff.export_price_per_kwh == old.export_price_per_kwh
    )


def _price_reference(
    resolved: ResolvedAppConfig, artifacts: SimulationArtifacts, yearly: pd.DataFrame, index: pd.DatetimeIndex
) -> tuple[pd.DataFrame, ResolvedTariff | None]:
    """The yearly rows with the no-system household on its reference tariff, if the config has one, and that tariff."""
    if resolved.reference_tariff is None:
        return yearly, None
    reference = resolved.reference_tariff.resolve(index, resolved.timezone)
    site_limit = resolved.export is not None and resolved.export.has_site_limit
    load = artifacts.first_year_results_df["Site_Baseline_Grid_Import" if site_limit else "Houseload"]
    rows = price_reference_year_rows(yearly, load.to_numpy(dtype=float), reference, resolved.cfg["resolution"])
    return rows, reference


def revalue_app_simulation(
    resolved: ResolvedAppConfig,
    artifacts: SimulationArtifacts,
    deps: AppRuntimeDependencies,
) -> tuple[SimulationArtifacts, str]:
    """Value a finished run at ``resolved``'s prices; return the artifacts and how they were valued.

    ``resolved`` must differ from the run's configuration in economics keys only
    (App.revalue checks). The stored projection is re-priced (``"repriced"``)
    when the new prices cannot change the dispatch: flat prices, a tariff
    removed, or a tariff on the same schedule whose smart-charging
    instructions are unchanged. A tariff added, or a different schedule or
    calendar, is priced from the stored step flows (``"repriced_by_step"``)
    when the dispatch never read a tariff, and re-simulates the run
    (``"resimulated"``) when it did. Instructions that change re-simulate
    the run. Under ``daily_persistence`` so does any change to the per-step
    import or export prices, which its planner reads; a change to the fixed
    charge alone is re-priced. A reference tariff added, changed or removed
    is always re-priced: it prices only the household load, which no
    dispatch changes. So is an annual network credit, of either household:
    the dispatch never sees it. A run whose replacements were decided on
    economics (``battery_replacement_decision = "economic"``) re-simulates
    on any change, since the prices decide them, and so does one with a
    tariff change or tariff options before or after.
    """
    cfg = resolved.cfg
    run, old_tariff = artifacts.projection, artifacts.resolved_tariff
    if run is None:
        raise ValueError("these artifacts carry no projection to re-price")
    if run.replacement_decision is not None:
        # The prices decide which replacements the run makes (ADR 0003 E14).
        return run_app_simulation(resolved, deps), "resimulated"
    if resolved.tariff_changes or artifacts.tariff_changes:
        # The stored energy and flows are of one tariff.
        return run_app_simulation(resolved, deps), "resimulated"
    if resolved.tariff_options or artifacts.tariff_choice is not None:
        # The rows hold the money of the tariffs chosen, and no flows to choose again from.
        return run_app_simulation(resolved, deps), "resimulated"
    tariff = (
        resolved.tariff.resolve(old_tariff.index if old_tariff else _simulated_index(artifacts), resolved.timezone)
        if resolved.tariff
        else None
    )
    if resolved.vehicle is not None:
        assert artifacts.vehicle_households is not None
        configs = household_configs(resolved.vehicle)
        period_controls = any(
            config.charge_periods or config.discharge_periods or config.export_periods for config in configs.values()
        )
        if period_controls and (
            tariff is None or old_tariff is None or tariff.schedule_hash != old_tariff.schedule_hash
        ):
            return run_app_simulation(resolved, deps), "resimulated"
        smart_charging = artifacts.smart_charging
        if artifacts.instructions is not None and resolved.smart_charging is not None:
            new_instructions = resolve_instructions(resolved.smart_charging, tariff)
            if (
                new_instructions is None
                or new_instructions.instruction_hash() != artifacts.instructions.instruction_hash()
            ):
                return run_app_simulation(resolved, deps), "resimulated"
            if smart_charging is not None and tariff is not None:
                smart_charging = {
                    **smart_charging,
                    **smart_charging_provenance(resolved.smart_charging, new_instructions, tariff),
                }
        reference = (
            resolved.reference_tariff.resolve(_simulated_index(artifacts), resolved.timezone)
            if resolved.reference_tariff
            else None
        )
        value, vehicle_result = value_vehicle_households(cfg, resolved, artifacts.vehicle_households, tariff, reference)
        updated = replace(
            artifacts,
            **_economics_fields(value, resolved.period),
            smart_charging=smart_charging,
            vehicle=vehicle_result,
            **_tariff_fields(resolved, tariff, reference),
        )
        changed_schedule = tariff is not None and (
            old_tariff is None or tariff.schedule_hash != old_tariff.schedule_hash
        )
        return updated, "repriced_by_step" if changed_schedule else "repriced"

    if resolved.smart_charging is not None and resolved.smart_charging.export_periods:
        assert tariff is not None and old_tariff is not None
        if tariff.schedule_hash != old_tariff.schedule_hash:
            return run_app_simulation(resolved, deps), "resimulated"
        # Only a sweep with a restart file keeps no step flows, and it changes no tariff or export price.
        yearly = (
            run.yearly_df
            if run.priced_flows is None
            else price_tariff_year_rows_by_step(
                run.yearly_df, run.priced_flows, tariff, cfg["resolution"], export=resolved.export
            )
        )
        yearly, reference = _price_reference(resolved, artifacts, yearly, tariff.index)
        value = value_projection(cfg, resolved, replace(run, yearly_df=yearly))
        # A battery too small to dispatch ran without smart charging, so it
        # has no instructions or smart-charging provenance to update.
        smart_charging = artifacts.smart_charging
        if smart_charging is not None and artifacts.instructions is not None:
            smart_charging = {
                **smart_charging,
                **smart_charging_provenance(resolved.smart_charging, artifacts.instructions, tariff),
            }
        return replace(
            artifacts,
            **_economics_fields(value, resolved.period),
            smart_charging=smart_charging,
            **_tariff_fields(resolved, tariff, reference),
        ), "repriced"

    # A new schedule, or a first one, gives the stored energy by period no
    # meaning; only a run whose dispatch never read a tariff can be priced
    # on it, step by step. Battery export and a site limit keep step flows
    # for billing, so their presence alone does not show the dispatch was
    # price-blind: any smart charging reads the schedule's periods.
    new_schedule = tariff is not None and (old_tariff is None or tariff.schedule_hash != old_tariff.schedule_hash)
    if tariff is not None and old_tariff is not None and (tariff.price_series or old_tariff.price_series):
        # Nor does a price for each step: the energy of its one period has no single price.
        reference_removed = artifacts.resolved_reference_tariff is not None and resolved.reference_tariff is None
        new_schedule = new_schedule or tariff.price_hash != old_tariff.price_hash or reference_removed
    old_mode = (artifacts.smart_charging or {}).get("mode", "disabled")
    reads_schedule = (
        resolved.smart_charging is not None and resolved.smart_charging.mode != "disabled"
    ) or old_mode != "disabled"
    if new_schedule and (run.priced_flows is None or reads_schedule):
        return run_app_simulation(resolved, deps), "resimulated"

    instructions = None
    yearly = run.yearly_df
    if new_schedule:
        assert tariff is not None and run.priced_flows is not None
        yearly = price_tariff_year_rows_by_step(yearly, run.priced_flows, tariff, cfg["resolution"])
    elif tariff is not None and old_tariff is not None:
        planner = resolved.smart_charging is not None and resolved.smart_charging.mode in PLANNER_MODES
        if planner and not _same_step_prices(tariff, old_tariff):
            # The planner chooses each day's target on these prices, so new
            # prices can move the dispatch even on an unchanged schedule.
            return run_app_simulation(resolved, deps), "resimulated"
        if artifacts.instructions is not None and resolved.smart_charging is not None:
            instructions = resolve_instructions(resolved.smart_charging, tariff)
            if instructions is None or instructions.instruction_hash() != artifacts.instructions.instruction_hash():
                return run_app_simulation(resolved, deps), "resimulated"
        if tariff.price_hash != old_tariff.price_hash:
            period_energy = cast(pd.DataFrame, run.period_energy)
            if _same_step_prices(tariff, old_tariff) and (
                tariff.prices.fixed_charge_per_day == old_tariff.prices.fixed_charge_per_day
            ):
                # Only the annual network credit changed: the energy money
                # keeps the floats the simulation summed per step.
                yearly = reprice_network_credit_year_rows(yearly, period_energy, tariff)
            else:
                yearly = reprice_tariff_year_rows(yearly, period_energy, tariff)
    elif old_tariff is not None:
        yearly = yearly.drop(columns=[column for column in TARIFF_MONEY_COLUMNS if column in yearly.columns])

    yearly, reference = _price_reference(resolved, artifacts, yearly, _simulated_index(artifacts))
    if reference is None and artifacts.resolved_reference_tariff is not None and not new_schedule:
        # The reference is gone: the no-system household pays the system's
        # prices again, the tariff's by period or the flat costs.
        yearly = yearly.drop(columns=[column for column in REFERENCE_MONEY_COLUMNS if column in yearly.columns])
        if tariff is not None:
            baseline = reprice_tariff_year_rows(yearly, cast(pd.DataFrame, run.period_energy), tariff)
            columns = ["Baseline_Import_Cost", *(c for c in BASELINE_NETWORK_CREDIT_COLUMNS if c in baseline)]
            yearly = yearly.assign(**{column: baseline[column] for column in columns})

    value = value_projection(cfg, resolved, replace(run, yearly_df=yearly))
    smart_charging = artifacts.smart_charging
    if smart_charging is not None and instructions is not None and tariff is not None:
        assert resolved.smart_charging is not None
        smart_charging = {**smart_charging, **smart_charging_provenance(resolved.smart_charging, instructions, tariff)}
    revalued = replace(
        artifacts,
        **_economics_fields(value, resolved.period),
        smart_charging=smart_charging,
        **_tariff_fields(resolved, tariff, reference),
    )
    return revalued, "repriced_by_step" if new_schedule else "repriced"

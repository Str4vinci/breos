"""Result serialization helpers for App simulations."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any, cast

import numpy as np
import pandas as pd

from breos.app_config import ResolvedAppConfig, is_plain_list, support_and_loan
from breos.app_inputs import full_year_clock
from breos.battery import LEDGER_SCHEMA_VERSION, resistance_to_efficiency
from breos.economics import projection_rates_record
from breos.electrical import electrical_result
from breos.execution import config_has_battery
from breos.financing import FinancedProjection, financed_projection
from breos.projection import build_battery_config
from breos.result_schema import RESULT_SCHEMA_VERSION
from breos.runners.app import SimulationArtifacts, first_year_co2
from breos.smart_charging import PLANNER_MODES
from breos.utils import get_hours_per_step, local_datetime_index, net_grid_exchange_w, package_version
from breos.vehicle.households import vehicle_provenance
from breos.vehicle.results import vehicle_year_record


def irradiance_fields(
    usable_ac_kwh: float, ghi_kwh_m2: float | None, poa_stc_dc_kwh: float | None, system_kwp: float | None
) -> dict[str, Any]:
    """The irradiance keys of a monthly row or the year-1 summary.

    ``poa_stc_dc_kwh`` is the arrays' STC energy at their unshaded
    plane-of-array irradiance: divided by the STC power it is the incident
    irradiance weighted by array power, and the performance ratio is the
    usable AC production over it (IEC 61724-1, with PVsyst's GlobInc).
    """
    if ghi_kwh_m2 is None or poa_stc_dc_kwh is None or not system_kwp:
        return {}
    return {
        "global_horizontal_kwh_m2": round(ghi_kwh_m2, 2),
        "global_incident_kwh_m2": round(poa_stc_dc_kwh / system_kwp, 2),
        "performance_ratio_pct": round(usable_ac_kwh / poa_stc_dc_kwh * 100, 2) if poa_stc_dc_kwh > 0 else None,
    }


def _monthly_clock(artifacts: SimulationArtifacts, resolved: ResolvedAppConfig, cfg: Mapping[str, Any]) -> Any:
    """The clock to cut the monthly table on, or ``None`` for the results' own.

    A [period] run groups its window by the location's civil months. An
    annual run groups by the clock on which its weather covered the year:
    local-time weather whose UTC offset changes during the year is parsed to
    UTC, but covers the year on the location's clock, so cutting its months
    on UTC would shift every boundary and add a thirteenth row (#514).
    """
    if artifacts.period is not None:
        return resolved.timezone
    index = local_datetime_index(artifacts.first_year_results_df["Datetime"])
    if index.tz is None or index.empty:
        return None
    clock = full_year_clock(index, pd.Timestamp(cfg["start_date"]).year, cfg["resolution"], resolved.timezone)
    return None if clock is None or str(clock) == str(index.tz) else clock


def _row_dicts(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """The rows of ``frame`` as dicts of the values ``iterrows`` gives, without a Series for each row."""
    columns = list(frame.columns)
    return [dict(zip(columns, values, strict=True)) for values in frame.to_numpy()]


def monthly_to_dicts(
    results_df: pd.DataFrame,
    freq: str,
    timezone: Any = None,
    *,
    vehicle: bool = False,
    vehicle_export: bool = False,
    battery_export: bool = False,
    site_limited: bool = False,
    irradiance: pd.DataFrame | None = None,
    system_kwp: float | None = None,
) -> list[dict[str, Any]]:
    """Convert first-year timestep results into monthly energy rows.

    Months follow the wall clock of the results, unless ``timezone`` names
    the zone to group them in instead (a [period] run groups its window by
    the location's civil months, on which the window is defined).
    ``irradiance`` (columns ``GHI`` and ``POA_STC_DC`` on the results'
    steps) and ``system_kwp`` add the irradiance keys of
    :func:`irradiance_fields`.
    """
    hours_per_step = get_hours_per_step(freq)
    if isinstance(results_df.index, pd.DatetimeIndex):
        index = results_df.index
    elif "Datetime" in results_df.columns:
        index = local_datetime_index(results_df["Datetime"])
    else:
        raise ValueError("results_df must have a DatetimeIndex or Datetime column")
    if timezone is not None and index.tz is not None:
        index = index.tz_convert(timezone)

    columns = [
        "PV_DC",
        "PV_AC_To_Load",
        "PV_Origin_Battery_AC_To_Load",
        "Houseload",
        "Import_From_Grid",
        "PV_AC_Export",
        "PV_DC_Curtailed",
    ]
    if vehicle:
        columns += ["PV_Origin_Vehicle_AC_To_Load", "PV_AC_To_Vehicle", "Grid_AC_To_Vehicle", "Vehicle_AC_To_Load"]
    export_sources = tuple(
        name for name, enabled in (("Battery", battery_export), ("Vehicle", vehicle_export)) if enabled
    )
    for source in export_sources:
        columns += [f"{source}_AC_Export", f"PV_Origin_{source}_AC_Export"]
    if site_limited:
        columns += ["Site_Load_Unserved", "Site_PV_DC_Curtailed"]
    if irradiance is not None:
        columns += ["GHI", "POA_STC_DC"]
    # Group on the wall clock: resampling a zone-aware index normalises its
    # first step to local midnight, which does not exist where the clocks
    # move forward at midnight (Chile, for one).
    wall_clock = index.tz_localize(None) if index.tz is not None else index
    # Only the summed columns: a copy of the whole year took longer than its sums.
    summed = {
        name: irradiance[name].to_numpy(dtype=float)
        if irradiance is not None and name in ("GHI", "POA_STC_DC")
        else results_df[name].to_numpy()
        for name in columns
    }
    monthly = pd.DataFrame(summed, index=wall_clock).resample("ME").sum()
    monthly = monthly * hours_per_step / 1000

    rows = []
    for idx, row in zip(monthly.index, _row_dicts(monthly), strict=True):
        pv_dc = float(row["PV_DC"])
        direct = float(row["PV_AC_To_Load"])
        battery = float(row["PV_Origin_Battery_AC_To_Load"])
        vehicle_pv = float(row["PV_Origin_Vehicle_AC_To_Load"]) if vehicle else 0.0
        usable_pv = direct + battery + float(row["PV_AC_Export"])
        if vehicle:
            usable_pv += vehicle_pv
        consumption = float(row["Houseload"])
        export = float(row["PV_AC_Export"])
        export_breakdown = {"pv_export_kwh": round(export, 2)} if export_sources else {}
        for source in export_sources:
            storage_kwh = float(row[f"{source}_AC_Export"])
            export_breakdown[f"{source.lower()}_export_kwh"] = round(storage_kwh, 2)
            export += storage_kwh
            usable_pv += float(row[f"PV_Origin_{source}_AC_Export"])
        imported = float(row["Import_From_Grid"])
        unserved = float(row["Site_Load_Unserved"]) if site_limited else 0.0
        site_fields = (
            {
                "site_load_unserved_kwh": round(unserved, 2),
                "site_pv_dc_curtailed_kwh": round(float(row["Site_PV_DC_Curtailed"]), 2),
            }
            if site_limited
            else {}
        )
        demand = consumption
        if vehicle:
            # The home meter also serves the vehicle charger (#503).
            demand += (
                float(row["PV_AC_To_Vehicle"]) + float(row["Grid_AC_To_Vehicle"]) - float(row["Vehicle_AC_To_Load"])
            )
        self_consumption = direct + battery
        if vehicle:
            self_consumption += vehicle_pv
        rows.append(
            {
                "month": cast(pd.Timestamp, idx).strftime("%b"),
                "pv_dc_generation_kwh": round(pv_dc, 2),
                "direct_pv_ac_load_kwh": round(direct, 2),
                "pv_origin_battery_ac_load_kwh": round(battery, 2),
                "usable_ac_system_production_kwh": round(usable_pv, 2),
                "curtailment_dc_kwh": round(float(row["PV_DC_Curtailed"]), 2),
                "consumption_kwh": round(consumption, 2),
                "self_consumption_kwh": round(self_consumption, 2),
                "grid_import_kwh": round(imported, 2),
                "grid_export_kwh": round(export, 2),
                **export_breakdown,
                **site_fields,
                "grid_independence_pct": round((1 - (imported + unserved) / demand) * 100, 2) if demand > 0 else 0.0,
                **irradiance_fields(
                    usable_pv,
                    float(row["GHI"]) if irradiance is not None else None,
                    float(row["POA_STC_DC"]) if irradiance is not None else None,
                    system_kwp,
                ),
            }
        )
    return rows


def financial_to_dicts(cost_proj: pd.DataFrame, total_initial_cost: float) -> list[dict[str, Any]]:
    """Convert BREOS cost projection into the dashboard line-chart shape."""
    rows: list[dict[str, Any]] = [{"year": 0, "balance": round(-float(total_initial_cost), 2), "reference": 0.0}]
    for row in _row_dicts(cost_proj):
        rows.append(
            {
                "year": int(row["Year"]),
                "balance": round(float(row["Savings_Cumulative_NPV"]), 2),
                "reference": 0.0,
                "cost_with_system": round(float(row["Cost_System_Cumulative_NPV"]), 2),
                "cost_without_system": round(float(row["Cost_No_Sys_Cumulative_NPV"]), 2),
                # The no-system household's year: its import and its fixed
                # charge, escalated and not discounted.
                "no_system_cost_import": round(float(row["Cost_No_Sys_Import"]), 2),
                "no_system_cost_fixed_charge": round(float(row["Cost_No_Sys_Fixed_Charge"]), 2),
                # The year's component cashflows, escalated and not discounted
                # (ADR 0003 E7); a replacement is booked at its swap instant.
                "cost_import": round(float(row["Cost_Import"]), 2),
                "revenue_export": round(float(row["Revenue_Export"]), 2),
                **({"export_tax": round(float(row["Cost_Export_Tax"]), 2)} if "Cost_Export_Tax" in row else {}),
                "cost_operation": round(float(row["Cost_Operation"]), 2),
                "cost_fixed_charge": round(float(row["Cost_Daily"]), 2),
                "cost_replacement": round(float(row["Cost_Replacement"]), 2),
                "replacement_time_years": (
                    round(float(row["Replacement_Time_Years"]), 4) if pd.notna(row["Replacement_Time_Years"]) else None
                ),
                "cost_inverter_replacement": round(float(row["Cost_Inverter_Replacement"]), 2),
                # A household with an annual network credit: its eligible
                # network charges (the cap basis) and the credit, escalated
                # and not discounted (ADR 0002 A15).
                **{
                    name: round(float(row[column]), 2)
                    for name, column in _NETWORK_CREDIT_FIELDS.items()
                    if column in row
                },
            }
        )
    return rows


# The financial-row fields of an annual network credit, by cost-projection column.
_NETWORK_CREDIT_FIELDS = {
    "network_charge": "Cost_Network_Charge",
    "network_credit": "Cost_Network_Credit",
    "no_system_network_charge": "Cost_No_Sys_Network_Charge",
    "no_system_network_credit": "Cost_No_Sys_Network_Credit",
}
# The year-1 fields of an annual network credit, by year-row column.
_NETWORK_CREDIT_YEAR1_FIELDS = {
    "network_charge_year1_prices": "Network_Charge",
    "network_credit_year1_prices": "Network_Credit",
    "no_system_network_charge_year1_prices": "Baseline_Network_Charge",
    "no_system_network_credit_year1_prices": "Baseline_Network_Credit",
}


def end_of_life_fields(events: Sequence[Mapping[str, Any]], soh_digits: int) -> dict[str, Any]:
    """The result fields of a battery's end-of-life crossings (ADR 0003 E11).

    ``battery_end_of_life_events`` lists every crossing, and a kept pack's
    retirement at zero health (reason ``"zero_health"``), in project order:
    its project ``year``, ``time_years`` from commissioning (the instant a
    replacement is booked at), ``date``, the ``action`` taken, the
    ``reason`` for it, the ``soh_pct`` at the crossing and the ``trigger``,
    the limit it reached (capacity, age or both); with
    ``battery_replacement_decision = "economic"``, each decided crossing's
    ``decision`` too (ADR 0003 E14). The
    ``battery_first_end_of_life_*`` fields repeat the first crossing, or are
    None without one, so a sweep CSV keeps them.
    """
    rows = [
        {
            **event,
            "time_years": round(float(event["time_years"]), 4),
            "soh_pct": round(float(event["soh_pct"]), soh_digits),
            **({"decision": _decision_dict(event["decision"])} if "decision" in event else {}),
        }
        for event in events
    ]
    first: Mapping[str, Any] = rows[0] if rows else {}
    return {
        "battery_end_of_life_events": rows,
        "battery_first_end_of_life_years": first.get("time_years"),
        "battery_first_end_of_life_action": first.get("action"),
        "battery_first_end_of_life_reason": first.get("reason"),
        "battery_first_end_of_life_trigger": first.get("trigger"),
        "battery_first_end_of_life_soh_pct": first.get("soh_pct"),
    }


def _decision_dict(decision: Mapping[str, Any]) -> dict[str, Any]:
    """An economic crossing's decision (ADR 0003 E14), its NPVs rounded to cents."""
    return {**decision, "npv": {name: round(float(value), 2) for name, value in decision["npv"].items()}}


def replacement_decision_dict(record: Mapping[str, Any]) -> dict[str, Any]:
    """The economic replacement decision's record (ADR 0003 E14), its NPVs rounded to cents."""

    def branch(row: Mapping[str, Any]) -> dict[str, Any]:
        return {**row, "npv": round(float(row["npv"]), 2)}

    return {
        **record,
        "chosen": branch(record["chosen"]),
        "threshold_npv": round(float(record["threshold_npv"]), 2),
        "branches": [branch(row) for row in record["branches"]],
    }


def degradation_history_to_dicts(
    yearly_df: pd.DataFrame,
    events: Sequence[Mapping[str, Any]],
    resolved: ResolvedAppConfig,
    soh_digits: int,
) -> list[dict[str, Any]]:
    """The battery's state at the end of each project year, and the year's use and stress.

    The state (``soh_pct``, capacities, ``cumulative_fec`` and the loss
    split) belongs to the pack installed at the year's end, so it restarts
    after a replacement; the year's own figures (``replacements``,
    throughput, ``fec``) cover every pack that served in it, and its means
    the steps a pack served. A retired pack is out of service from the year
    it is retired in and keeps its last state; a year it never serves has no
    means. A quantity the degradation model does not supply is None, never
    0: the cycle and calendar split comes from the native engine only, and
    the resistance growth and round-trip efficiency from the native engine
    with ``enable_resistance_fade``.
    """
    retired_year = next((event["year"] for event in events if event["action"] == "retired"), None)
    cfg = resolved.cfg
    native = cfg["degradation_engine"] == "native"
    resistance = native and bool(cfg.get("enable_resistance_fade", False))
    battery = build_battery_config(cfg, resolved, initial_soh=100.0)
    window = battery.max_soc - battery.min_soc
    rows = []
    for row in _row_dicts(yearly_df):
        soh = float(row["Battery_SOH_%"])
        capacity_kwh = cfg["battery_kwh"] * soh / 100.0
        # The efficiencies the dispatch applies at the pack's resistance.
        charge, discharge = resistance_to_efficiency(
            float(row["Battery_Resistance_Growth"]), battery.charge_efficiency, battery.discharge_efficiency
        )
        hours = float(row["Battery_In_Service_Hours"])
        # A retired pack holds no charge, so the mean over every step, scaled
        # to the hours served, is the mean over the steps it served.
        mean_soc = (
            float(row["Battery_SOC_Absolute_Mean_%"]) * (float(row["Simulated_Hours"]) / hours) if hours else None
        )
        mean_temperature = row["Battery_Cell_Temperature_Mean_C"]
        rows.append(
            {
                "year": int(row["Year"]),
                "in_service": retired_year is None or int(row["Year"]) < retired_year,
                # Rounded as yearly[].soh_pct is, so the two lists agree.
                "soh_pct": round(round(soh, 2), soh_digits),
                "capacity_kwh": round(capacity_kwh, 3),
                "usable_capacity_kwh": round(capacity_kwh * window, 3),
                "replacements": int(row["Replacements"]),
                "charge_throughput_kwh": round(float(row["Battery_Charge_Throughput_kWh"]), 2),
                "discharge_throughput_kwh": round(float(row["Battery_Discharge_Throughput_kWh"]), 2),
                "fec": round(float(row["Battery_Annual_FEC"]), 2),
                "cumulative_fec": round(float(row["Battery_Cumulative_FEC"]), 2),
                "mean_soc_pct": round(mean_soc, 2) if mean_soc is not None else None,
                "mean_cell_temperature_c": round(float(mean_temperature), 2) if pd.notna(mean_temperature) else None,
                "cycle_loss_pct": (
                    round(float(row["Battery_Cumulative_Cycle_Degradation"]) * 100.0, soh_digits) if native else None
                ),
                "calendar_loss_pct": (
                    round(float(row["Battery_Cumulative_Calendar_Degradation"]) * 100.0, soh_digits) if native else None
                ),
                "resistance_growth_pct": (
                    round(float(row["Battery_Resistance_Growth"]) * 100.0, 2) if resistance else None
                ),
                "round_trip_efficiency": round(charge * discharge, 4) if resistance else None,
            }
        )
    return rows


def _export_by_source(row: Mapping[str, Any] | pd.Series) -> dict[str, float]:
    return {
        f"{source.lower()}_export_kwh": round(float(row[column]), 2)
        for source in ("PV", "Battery", "Vehicle")
        if (column := f"{source}_Export_kWh") in row
    }


def _site_fields(row: Mapping[str, Any] | pd.Series) -> dict[str, float]:
    return {
        f"{name.lower()}_kwh": round(float(row[column]), 2)
        for name in ("Site_Load_Unserved", "Site_PV_DC_Curtailed", "Site_Baseline_Grid_Import")
        if (column := f"{name}_kWh") in row
    }


_POWER_TOLERANCE_W = 1e-6


def peak_power_fields(
    results_df: pd.DataFrame,
    freq: str,
    timezone: str,
    *,
    site_import_limit_w: float = math.inf,
    site_limited: bool = False,
) -> dict[str, Any]:
    """The highest mean powers of a step, and with a site limit the hours in which it binds.

    The times are on the clock of ``timezone``.
    """
    load = results_df["Houseload"].to_numpy(dtype=float)
    exchange = net_grid_exchange_w(results_df)
    fields: dict[str, Any] = {
        "load_peak_kw": round(float(load.max()) / 1000, 3),
        "load_factor": round(float(load.mean() / load.max()), 4) if load.max() > 0 else None,
    }
    imported = np.maximum(exchange, 0.0)
    for name, power in (("import", exchange), ("export", -exchange)):
        # The first step at the peak: without the tolerance, a rounding residue would move or invent the time.
        step = int(np.argmax(power >= power.max() - _POWER_TOLERANCE_W))
        used = bool(power[step] > _POWER_TOLERANCE_W)
        fields[f"grid_{name}_peak_kw"] = round(float(power[step]) / 1000, 3) if used else 0.0
        time = results_df["Datetime"].iloc[step] if used else None
        fields[f"grid_{name}_peak_time"] = None if time is None else pd.Timestamp(time).tz_convert(timezone).isoformat()
    used = fields["grid_import_peak_time"] is not None
    fields["grid_import_load_factor"] = round(float(imported.mean() / imported.max()), 4) if used else None
    ramp = float(np.abs(np.diff(exchange)).max()) if len(exchange) > 1 else 0.0
    fields["grid_ramp_peak_kw"] = round(ramp / 1000, 3)
    if site_limited:
        hours = get_hours_per_step(freq)
        at_limit = exchange >= site_import_limit_w * (1 - 1e-9)
        fields["hours_at_import_limit"] = round(float(np.count_nonzero(at_limit)) * hours, 2)
        curtailed = results_df["Site_PV_DC_Curtailed"].to_numpy(dtype=float) > _POWER_TOLERANCE_W
        fields["hours_export_curtailed"] = round(float(np.count_nonzero(curtailed)) * hours, 2)
    return fields


def yearly_to_dicts(yearly_df: pd.DataFrame, period: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Convert yearly summary DataFrame to a list of plain dicts.

    With a [period] ``period`` record, the one row covers that window, and
    says so in ``period_start`` and ``period_end`` (exclusive).
    """
    rows = []
    for row in _row_dicts(yearly_df):
        item: dict[str, Any] = {
            "year": int(row["Year"]),
            **({"period_start": period["start"], "period_end": period["end"]} if period is not None else {}),
            "pv_dc_generation_kwh": round(float(row["PV_DC_Generation_kWh"]), 2),
            "direct_pv_ac_load_kwh": round(float(row["Direct_PV_AC_Load_kWh"]), 2),
            "pv_origin_battery_ac_load_kwh": round(float(row["PV_Origin_Battery_AC_Load_kWh"]), 2),
            "usable_ac_system_production_kwh": round(float(row["PV_Production_kWh"]), 2),
            "curtailment_dc_kwh": round(float(row["Curtailment_DC_kWh"]), 2),
            "consumption_kwh": round(float(row["Load_kWh"]), 2),
            "self_consumption_kwh": round(float(row["Self_Consumption_kWh"]), 2),
            "grid_import_kwh": round(float(row["Import_kWh"]), 2),
            "grid_export_kwh": round(float(row["Export_kWh"]), 2),
            **_export_by_source(row),
            **_site_fields(row),
            "grid_independence_pct": round(float(row["Grid_Independence_%"]), 2),
        }
        if row.get("Netted_At_Meter_kWh", 0.0) > 0.0:
            item["netted_at_meter_kwh"] = round(float(row["Netted_At_Meter_kWh"]), 2)
        if "Battery_Export_kWh" in row:
            battery_export = {
                "pv_origin_kwh": round(float(row["PV_Origin_Battery_AC_Export_kWh"]), 2),
                "grid_origin_kwh": round(float(row["Grid_Origin_Battery_AC_Export_kWh"]), 2),
            }
            # Energy whose origin the battery does not track, such as its
            # opening charge, so the origins add up to the export.
            unattributed = _round2(
                row["Battery_Export_kWh"]
                - row["PV_Origin_Battery_AC_Export_kWh"]
                - row["Grid_Origin_Battery_AC_Export_kWh"]
            )
            if unattributed > 0:
                battery_export["unattributed_kwh"] = unattributed
            item["battery_export"] = {**battery_export, "revenue_year1_prices": _round2(row["Battery_Export_Revenue"])}
        if row["Battery_SOH_%"] is not None:
            item["soh_pct"] = round(float(row["Battery_SOH_%"]), 2)
        if "Vehicle_SOH" in row:
            item["vehicle"] = vehicle_year_record(row)
        rows.append(item)
    return rows


def _infinity_as_text(value: Any) -> Any:
    """Replace infinite floats by "inf" or "-inf", recursively."""
    if isinstance(value, float) and math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if isinstance(value, Mapping):
        return {key: _infinity_as_text(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        if is_plain_list(value) and math.inf not in value and -math.inf not in value:
            return list(value)
        return [_infinity_as_text(item) for item in value]
    return value


def _provenance(
    resolved: ResolvedAppConfig,
    artifacts: SimulationArtifacts,
    input_repairs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    cfg = resolved.cfg
    normalized_cfg = {
        **cfg,
        # The request, "auto" by default, as for solar_position: the record
        # replays on a machine without Numba. The execution block names what ran.
        "execution_backend": resolved.requested_execution_backend,
        "location": {
            "preset": resolved.loc_key,
            "latitude": resolved.lat,
            "longitude": resolved.lon,
            "timezone": resolved.timezone,
        },
        "tilt": resolved.tilt,
        "azimuth": resolved.azimuth,
        "axis_azimuth": resolved.axis_azimuth,
        "pv_module": cfg["pv_module"] or resolved.pv_module_key,
    }
    # Round-trip through JSON to guarantee only public, serializable scalar types.
    # An unbounded equipment limit is written "inf", as JSON has no infinity.
    normalized_cfg = json.loads(json.dumps(_infinity_as_text(normalized_cfg), default=str))
    weather = json.loads(json.dumps(artifacts.weather_metadata, default=str))
    weather.setdefault("latitude", resolved.lat)
    weather.setdefault("longitude", resolved.lon)
    provenance = {
        "breos_version": package_version(),
        "ledger_schema_version": LEDGER_SCHEMA_VERSION,
        # Every money field is in this currency; BREOS does not convert.
        "currency": resolved.currency,
        "resolved_config": normalized_cfg,
        "weather": weather,
        "load_profile": json.loads(json.dumps(artifacts.load_profile_metadata, default=str)),
        "resolution": cfg["resolution"],
        "timezone": resolved.timezone,
        "start_date": cfg["start_date"],
        "pv_model": {
            "bifacial": deepcopy(artifacts.pv_loss_waterfall["bifacial"]),
            **({"solar_position": deepcopy(artifacts.solar_position)} if artifacts.solar_position else {}),
        },
        "degradation": artifacts.degradation_summary,
        # Which dispatch implementation produced these numbers, and the
        # toolchain it ran on. A bit-identity claim cannot be checked after the
        # fact without one, so it is recorded on every run, not only on
        # benchmarks. Same keys as the Monte Carlo block, from the same code.
        "execution": deepcopy(artifacts.execution),
        "economics": projection_rates_record(cfg),
        "vehicle": vehicle_provenance(
            resolved.vehicle, artifacts.vehicle_households.schedule, tariff=resolved.tariff, export=resolved.export
        )
        if artifacts.vehicle_households is not None and resolved.vehicle is not None
        else None,
    }
    if resolved.export is not None and resolved.export.has_site_limit:
        provenance["site_connection"] = resolved.export.site_limit_record()
    if resolved.size_prices:
        provenance["economics"]["size_prices"] = deepcopy(dict(resolved.size_prices))
    if input_repairs is not None:  # an empty list is recorded as given
        provenance["input_repairs"] = deepcopy(input_repairs)
    if artifacts.tariff is not None:
        provenance["tariff"] = deepcopy(artifacts.tariff)
    if artifacts.tariff_changes:
        provenance["tariff_changes"] = deepcopy(list(artifacts.tariff_changes))
    if artifacts.tariff_choice is not None:
        provenance["tariff_options"] = deepcopy(list(artifacts.tariff_choice.records))
    # Only runs with a [reference_tariff] carry it; without one, the
    # no-system household pays the system's own prices.
    if artifacts.reference_tariff is not None:
        provenance["reference_tariff"] = deepcopy(artifacts.reference_tariff)
    if artifacts.terminal_health is not None:
        provenance["terminal_value"] = deepcopy(artifacts.terminal_health.provenance)
    if artifacts.period is not None:
        provenance["period"] = deepcopy(artifacts.period)
    if artifacts.smart_charging is not None:
        # The result's smart_charging block reports the stored energy. The
        # experimental daily_persistence record also keeps it, unrounded, as
        # part of what identifies the policy's run.
        planned = artifacts.smart_charging["mode"] in PLANNER_MODES
        provenance["smart_charging"] = {
            key: deepcopy(value)
            for key, value in artifacts.smart_charging.items()
            if planned or key not in ("initial_stored_energy", "final_stored_energy")
        }
    return provenance


def _round2(value: float) -> float:
    """Round to 0.01; adding 0.0 turns a rounded -0.0 residue into 0.0."""
    return round(float(value), 2) + 0.0


def smart_charging_to_dict(artifacts: SimulationArtifacts) -> dict[str, Any]:
    """The smart-charging block of an App result: grid charge, delivery by origin, and terminal state."""
    assert artifacts.smart_charging is not None
    yearly = artifacts.yearly_df
    rows = []
    for row in _row_dicts(yearly):
        item: dict[str, Any] = {
            "year": int(row["Year"]),
            "grid_charge_ac_kwh": _round2(row["Grid_AC_To_Battery_kWh"]),
            "grid_charge_conversion_loss_kwh": _round2(row["Grid_Charge_Conversion_Loss_kWh"]),
            "battery_ac_to_load_kwh": {
                "pv_origin": _round2(row["PV_Origin_Battery_AC_Load_kWh"]),
                "grid_origin": _round2(row["Grid_Origin_Battery_AC_Load_kWh"]),
                "unattributed": _round2(
                    row["Battery_AC_To_Load_kWh"]
                    - row["PV_Origin_Battery_AC_Load_kWh"]
                    - row["Grid_Origin_Battery_AC_Load_kWh"]
                ),
            },
        }
        # Year-1 prices, like the tariff's other money columns.
        if "Grid_Charge_Cost" in row:
            item["grid_charge_cost_year1_prices"] = _round2(row["Grid_Charge_Cost"])
        rows.append(item)
    stored = {
        key: {name: _round2(value) for name, value in artifacts.smart_charging[key].items()}
        for key in ("initial_stored_energy", "final_stored_energy")
    }
    return {
        "mode": artifacts.smart_charging["mode"],
        "terminal_convention": artifacts.smart_charging["terminal_convention"],
        **stored,
        "yearly": rows,
    }


def _year_irradiance_fields(
    usable_ac_kwh: float, irradiance: pd.DataFrame | None, freq: str, system_kwp: float
) -> dict[str, Any]:
    """The year-1 (or window) irradiance keys of :func:`irradiance_fields`, or none without irradiance."""
    if irradiance is None:
        return {}
    hours_per_step = get_hours_per_step(freq)
    ghi = float(irradiance["GHI"].sum()) * hours_per_step / 1000
    poa = float(irradiance["POA_STC_DC"].sum()) * hours_per_step / 1000
    return irradiance_fields(usable_ac_kwh, ghi, poa, system_kwp)


def _owner_fields(cfg: dict[str, Any], cost_projection: pd.DataFrame | None) -> dict[str, Any]:
    """The yearly return, the smallest grant that pays the system off, and the money with support and a loan."""
    support, loan = support_and_loan(cfg)
    if cost_projection is None:
        names = ("irr", "minimum_grant", "minimum_grant_share", *(FINANCED_FIELDS if support or loan else ()))
        return dict.fromkeys(names)
    investment = float(cost_projection.attrs["total_investment"])
    grant = max(0.0, -float(cost_projection["Savings_Cumulative_NPV"].iloc[-1]))
    fields: dict[str, Any] = {
        "irr": _irr(financed_projection(cost_projection)),
        # Rounded up, so that the reported grant is enough, and a share above 1 stays above it.
        "minimum_grant": _round_up(grant, 2),
        "minimum_grant_share": _round_up(grant / investment, 4) if investment > 0 else None,
    }
    if support or loan is not None:
        owner = financed_projection(cost_projection, support, loan)
        values = (
            round(owner.npv, 2),
            owner.payback_year,
            _irr(owner),
            round(owner.own_money, 2),
            round(owner.support_total, 2),
            round(owner.loan_payment_per_year, 2),
            round(owner.lowest_cash_balance, 2),
        )
        fields.update(zip(FINANCED_FIELDS, values, strict=True))
    return fields


def _irr(projection: FinancedProjection) -> float | None:
    # A rate is always above -1, also when rounded.
    return None if projection.irr is None else max(round(projection.irr, 5), -0.99999)


def _round_up(value: float, digits: int) -> float:
    # The last digits of a float are not a reason to go up one step.
    return round(math.ceil(value * 10**digits - 1e-6) / 10**digits, digits)


def build_result(
    resolved: ResolvedAppConfig,
    artifacts: SimulationArtifacts,
    *,
    input_repairs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the public JSON-serializable App result dictionary.

    ``input_repairs`` holds strict-JSON repair reports (see
    :func:`breos.repair.input_repair_records`) for ``provenance``.
    """
    cfg = resolved.cfg
    year1 = artifacts.yearly_df.iloc[0]
    yr1_pv = year1["PV_Production_kWh"]
    yr1_export = year1["Export_kWh"]
    yr1_import = year1["Import_kWh"]
    yr1_load = year1["Load_kWh"]
    self_consumption_kwh = year1["Self_Consumption_kWh"]
    self_consumption_pct = (self_consumption_kwh / yr1_pv * 100) if yr1_pv > 0 else 0.0
    grid_indep_y1 = year1["Grid_Independence_%"]

    total_initial = artifacts.costs["total_initial_cost"]
    # None for a [period] window, which has no lifetime economics.
    cost_projection = artifacts.cost_projection
    npv_savings = (
        round(float(cost_projection["Savings_Cumulative_NPV"].iloc[-1]), 2) if cost_projection is not None else None
    )
    lcoe = float(artifacts.lcoe) if artifacts.lcoe is not None else math.nan

    result: dict[str, Any] = {
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "n_modules": cfg["n_modules"],
        "pv_kwp": round(resolved.system_kwp, 3),
        "battery_kwh": cfg["battery_kwh"],
        "pv_dc_generation_kwh": round(float(year1["PV_DC_Generation_kWh"]), 2),
        "direct_pv_ac_load_kwh": round(float(year1["Direct_PV_AC_Load_kWh"]), 2),
        "pv_origin_battery_ac_load_kwh": round(float(year1["PV_Origin_Battery_AC_Load_kWh"]), 2),
        "usable_ac_system_production_kwh": round(float(yr1_pv), 2),
        "curtailment_dc_kwh": round(float(year1["Curtailment_DC_kWh"]), 2),
        "consumption_kwh": round(float(yr1_load), 2),
        "self_consumption_kwh": round(float(self_consumption_kwh), 2),
        "grid_import_kwh": round(float(yr1_import), 2),
        "grid_export_kwh": round(float(yr1_export), 2),
        **_export_by_source(year1),
        **_site_fields(year1),
        "grid_independence_pct": round(float(grid_indep_y1), 2),
        "self_consumption_pct": round(float(self_consumption_pct), 2),
        **_year_irradiance_fields(float(yr1_pv), artifacts.irradiance, cfg["resolution"], resolved.system_kwp),
        **peak_power_fields(
            artifacts.first_year_results_df,
            cfg["resolution"],
            resolved.timezone,
            site_import_limit_w=math.inf if resolved.export is None else resolved.export.site_limits_w[0],
            site_limited="Site_Load_Unserved_kWh" in year1,
        ),
        "total_investment": round(float(total_initial), 2),
        "payback_year": int(artifacts.payback_year) if artifacts.payback_year is not None else None,
        "npv_savings": npv_savings,
        "terminal_health_credit": round(artifacts.terminal_health.nominal, 2) if artifacts.terminal_health else None,
        "terminal_health_credit_npv": round(artifacts.terminal_health.npv, 2) if artifacts.terminal_health else None,
        "npv_savings_terminal_adjusted": round(artifacts.terminal_health.adjusted_npv, 2)
        if artifacts.terminal_health
        else None,
        "lcoe_per_kwh": round(lcoe, 4) if math.isfinite(lcoe) else None,
        **_owner_fields(cfg, cost_projection),
        "yearly": yearly_to_dicts(artifacts.yearly_df, artifacts.period),
        "monthly": monthly_to_dicts(
            artifacts.first_year_results_df,
            cfg["resolution"],
            timezone=_monthly_clock(artifacts, resolved, cfg),
            vehicle=resolved.vehicle is not None,
            vehicle_export="Vehicle_Export_kWh" in year1,
            battery_export="Battery_Export_kWh" in year1,
            site_limited="Site_Load_Unserved_kWh" in year1,
            irradiance=artifacts.irradiance,
            system_kwp=resolved.system_kwp,
        ),
        "financial": financial_to_dicts(cost_projection, total_initial) if cost_projection is not None else None,
        # Without an AC-coupled battery's inverter that is replaced with the battery; that one is in the battery's cost.
        "inverter_replacements": cost_projection.attrs["inverter_replacements"]
        if cost_projection is not None
        else None,
        "inverter_replacement_cost_t0_prices": (
            _round2(cost_projection.attrs["total_inverter_replacement_cost"]) if cost_projection is not None else None
        ),
        # Copied, so editing a result cannot reach the stored run that
        # App.revalue prices again.
        "pv_loss_waterfall": deepcopy(artifacts.pv_loss_waterfall),
        "electrical": electrical_result(resolved.electrical, artifacts.solver_diagnostics),
        "provenance": _provenance(resolved, artifacts, input_repairs),
        "degradation": deepcopy(artifacts.degradation_summary),
    }
    if (choice := artifacts.tariff_choice) is not None:
        result["tariff_by_year"] = list(choice.tariff_by_year)
        reference_names = choice.reference_tariff_by_year
        result["reference_tariff_by_year"] = None if reference_names is None else list(reference_names)
    if artifacts.vehicle is not None:
        result["vehicle"] = deepcopy(artifacts.vehicle)
        adjusted = artifacts.vehicle["household_adjusted_npv"]
        benefit = artifacts.vehicle["vehicle_benefit"]
        result["npv_savings_household_adjusted"] = round(adjusted["npv"], 2) if adjusted is not None else None
        result["household_adjusted_comparable"] = adjusted["comparable"] if adjusted is not None else None
        result["vehicle_benefit_npv"] = round(benefit["npv"], 2) if benefit is not None else None
        result["vehicle_benefit_comparable"] = benefit["comparable"] if benefit is not None else None
    # One copy, as provenance and the top level have always shared it.
    result["provenance"]["degradation"] = result["degradation"]

    # The year-1 money components at year-1 prices, before escalation and
    # discounting (ADR 0003 E7), at the top level so the sweep CSV keeps them.
    result.update(
        {
            "grid_import_cost_year1_prices": _round2(year1["Import_Cost"]),
            "grid_export_revenue_year1_prices": _round2(year1["Export_Revenue"]),
            "fixed_charge_year1_prices": _round2(year1["Fixed_Charge"]),
            "no_system_import_cost_year1_prices": _round2(year1["Baseline_Import_Cost"]),
            "no_system_fixed_charge_year1_prices": _round2(year1["Baseline_Fixed_Charge"]),
        }
    )
    if year1.get("Netted_At_Meter_kWh", 0.0) > 0.0:
        result["netted_at_meter_kwh"] = round(float(year1["Netted_At_Meter_kWh"]), 2)
    for source in ("PV", "Battery", "Vehicle"):
        if (column := f"{source}_Export_Revenue") in year1:
            result[f"{source.lower()}_export_revenue_year1_prices"] = _round2(year1[column])
    # Only a household with an annual network credit reports it, so other
    # results are unchanged.
    result.update(
        {name: _round2(year1[column]) for name, column in _NETWORK_CREDIT_YEAR1_FIELDS.items() if column in year1.index}
    )

    if resolved.pv_arrays:
        result["pv_arrays"] = deepcopy(resolved.pv_arrays)
    if artifacts.smart_charging is not None:
        result["smart_charging"] = smart_charging_to_dict(artifacts)
        # The part of grid_import_cost_year1_prices bought to charge the battery.
        result["grid_charge_cost_year1_prices"] = _round2(year1["Grid_Charge_Cost"])

    # A battery too small to dispatch runs, and is priced, as PV-only; it has
    # no state of health or replacements to report.
    if config_has_battery(cfg):
        soh_digits = 1 if cfg["degradation_engine"] == "blast" else 2
        result["battery_soh_end_pct"] = round(float(artifacts.current_soh), soh_digits)
        result["battery_replacements"] = artifacts.total_replacements
        # At t = 0 prices, neither inflated nor discounted; the discounted
        # total is the one the NPV counts. A [period] window prices neither.
        result["battery_replacement_cost_t0_prices"] = (
            round(float(artifacts.total_replacement_cost), 2) if artifacts.total_replacement_cost is not None else None
        )
        result["battery_replacement_cost_npv"] = (
            round(float(cost_projection.attrs["replacement_cost_npv"]), 2) if cost_projection is not None else None
        )
        result.update(end_of_life_fields(artifacts.end_of_life_events, soh_digits))
        decision = artifacts.projection.replacement_decision if artifacts.projection is not None else None
        if decision is not None:
            result["battery_replacement_decision"] = replacement_decision_dict(decision)
        result["battery_degradation_history"] = degradation_history_to_dicts(
            artifacts.yearly_df, artifacts.end_of_life_events, resolved, soh_digits
        )
        if cfg["degradation_engine"] == "blast":
            for row in result["yearly"]:
                if "soh_pct" in row:
                    row["soh_pct"] = round(float(row["soh_pct"]), 1)

    if resolved.emissions_params is not None:
        # Read from the projection, which computes each year's CO2 once for
        # every runner (#183); a [period] window keeps its one row's.
        projection = artifacts.cost_projection
        if projection is not None:
            co2 = first_year_co2(projection)
            assert co2 is not None
            lifetime: dict[str, float | None] = {
                "self": round(float(projection.attrs["lifetime_co2_avoided_self_consumed_kg"]), 2),
                "export": round(float(projection.attrs["lifetime_co2_avoided_export_kg"]), 2),
                "total": round(float(projection.attrs["lifetime_co2_avoided_total_kg"]), 2),
            }
        else:
            assert artifacts.period_co2 is not None
            co2 = artifacts.period_co2
            lifetime = {"self": None, "export": None, "total": None}
        result.update(
            {
                "co2_avoided_self_consumption_year1_kg": round(co2["CO2_Avoided_SelfConsumed_kg"], 2),
                "co2_avoided_export_year1_kg": round(co2["CO2_Avoided_Export_kg"], 2),
                "co2_avoided_total_year1_kg": round(co2["CO2_Avoided_Total_kg"], 2),
                "co2_avoided_self_consumption_lifetime_kg": lifetime["self"],
                "co2_avoided_export_lifetime_kg": lifetime["export"],
                "co2_avoided_total_lifetime_kg": lifetime["total"],
            }
        )

    if artifacts.period is not None:
        result["period"] = period_to_dict(artifacts.period, result, float(year1["Simulated_Hours"]))

    return result


# What a run with [[support]] or a [loan] adds, for the owner's own money.
FINANCED_FIELDS = (
    "financed_npv",
    "financed_payback_year",
    "financed_irr",
    "own_money",
    "support_total",
    "loan_payment_per_year",
    "lowest_cash_balance",
)
# Why a [period] run reports no lifetime economics, in its result.
PERIOD_ECONOMICS_REASON = (
    "A period shorter than a year runs once, so it has no project lifetime to escalate, discount or pay back "
    "over. The energy fields and the *_year1_prices money cover the period; the lifetime fields are None."
)
# The result fields a [period] run reports as None, when the run has them.
PERIOD_SKIPPED_FIELDS = (
    "payback_year",
    "npv_savings",
    "terminal_health_credit",
    "terminal_health_credit_npv",
    "npv_savings_terminal_adjusted",
    "lcoe_per_kwh",
    "irr",
    "minimum_grant",
    "minimum_grant_share",
    *FINANCED_FIELDS,
    "financial",
    "battery_replacement_cost_t0_prices",
    "battery_replacement_cost_npv",
    "inverter_replacements",
    "inverter_replacement_cost_t0_prices",
    "co2_avoided_self_consumption_lifetime_kg",
    "co2_avoided_export_lifetime_kg",
    "co2_avoided_total_lifetime_kg",
    "npv_savings_household_adjusted",
    "household_adjusted_comparable",
    "vehicle_benefit_npv",
    "vehicle_benefit_comparable",
)


def period_to_dict(period: dict[str, Any], result: dict[str, Any], simulated_hours: float) -> dict[str, Any]:
    """The ``period`` block of a [period] result: the window, and why the lifetime economics are None."""
    return {
        **deepcopy(period),
        "simulated_hours": simulated_hours,
        "lifetime_economics": "skipped",
        "lifetime_economics_reason": PERIOD_ECONOMICS_REASON,
        "skipped_fields": [field for field in PERIOD_SKIPPED_FIELDS if field in result],
    }

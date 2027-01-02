"""The multi-year projection App and Monte Carlo share.

App (``breos.runners.app``) and Monte Carlo (``breos.montecarlo``) simulate a
configured system year by year. The battery each year runs, the state carried
between years, the year row, and the loop itself are defined here once, so
neither can drift from the other (#179). App runs every year step by step
and keeps the first year's per-step frame; Monte Carlo runs summaries.
"""

from __future__ import annotations

import calendar
import functools
import math
from copy import deepcopy
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any, Callable, Mapping, Sequence, TypeAlias, cast

import numpy as np
import pandas as pd

from breos._controller import (
    ControllerBatteryState,
    ControllerCarry,
    DailyDispatchController,
    concatenate_instructions,
)
from breos._projection_money import ProjectedMoney, YearColumns, projected_money
from breos._used_battery import UsedPack, refuse_expired_pack, used_pack, warn_about_past
from breos.app_config import ResolvedAppConfig, build_costs_dict, configured_export_tax, inverter_lifetime_arguments
from breos.battery import (
    _BATTERY_EXPORT_ORIGIN_FLOWS,
    _BILLED_PREFIX,
    AlignedSimulationInputs,
    BatteryConfig,
    EndOfLifeEvent,
    SimulationSummary,
    _build_simulation_summary,
    _CoreRun,
    _ResultBuffers,
    _simulate_core,
    _values_on_index,
    _weighted_columns,
    align_simulation_inputs,
    retiring_step,
    share_year_memory,
    simulate_energy_balance_summary,
    weighted_column_sums,
)
from breos.degradation.history import BatteryHistory
from breos.dispatch_instructions import DispatchInstructions
from breos.economics import (
    NEVER_REPLACED,
    CostFactors,
    PriceFactors,
    TerminalHealthCredit,
    cost_analysis_projection,
    price_year_rows,
    projection_rates_record,
    replacement_event_cost,
    replacement_fraction_from_steps,
    terminal_health_credit,
)
from breos.execution import config_has_battery, observed_jit_cache_state, reset_jit_cache_observation
from breos.inverter import InverterUnits
from breos.tariffs import ExportSpec, ResolvedTariff, reference_tariff_provenance, tariff_provenance
from breos.utils import get_hours_per_step
from breos.vehicle import VehicleCarry, VehicleConfig, VehicleSchedule
from breos.vehicle.results import vehicle_year_fields


def _site_limits_w(resolved: ResolvedAppConfig) -> tuple[float, float]:
    return (math.inf, math.inf) if resolved.export is None else resolved.export.site_limits_w


def age_limit(setting: int | str | None) -> int | None:
    """A battery's ``lifetime_years`` setting as :class:`BatteryConfig` takes it: None for ``"never"``."""
    return None if setting is None or setting == NEVER_REPLACED else int(setting)


def starting_pack(cfg: dict[str, Any]) -> UsedPack | None:
    """The used pack an App configuration starts with, or None for a new one."""
    return _pack_at(cfg, "battery_initial_soh")


def replacement_pack(cfg: dict[str, Any]) -> UsedPack | None:
    """The used pack that replaces a worn one, or None for a new one."""
    return _pack_at(cfg, "battery_replacement_soh")


def _pack_at(cfg: dict[str, Any], setting: str) -> UsedPack | None:
    soh = cfg.get(setting, 1.0)
    if soh == 1:
        return None
    pack = used_pack(
        soh,
        BatteryHistory(**(cfg.get("battery_history") or {})),
        calendar_model=cfg["calendar_model"],
        cycle_model=cfg["cycle_model"],
        enable_resistance_fade=bool(cfg.get("enable_resistance_fade", False)),
        degradation_engine=str(cfg.get("degradation_engine", "native")).strip().lower(),
        blast_model=cfg.get("blast_model"),
    )
    refuse_expired_pack(pack, cfg.get("battery_lifetime_years"), setting, "battery_lifetime_years")
    return pack


def build_battery_config(cfg: dict[str, Any], resolved: ResolvedAppConfig, *, initial_soh: float) -> BatteryConfig:
    """Build the battery one projection year runs, starting at ``initial_soh``.

    A configured round-trip efficiency is split evenly across charge and
    discharge, the BatteryConfig default convention. Replacement is on unless
    ``battery_enable_replacement`` turns it off; the economics prices each one
    (ADR 0003 E4). ``battery_allow_terminal_replacement``
    is the project's policy for its final period; :func:`project_years`
    applies it to the final year only. ``battery_replacement_min_remaining_years``
    is the project's minimum service time for a new pack; :func:`project_years`
    tells each year how many project years follow it.
    ``battery_skipped_replacement_action`` keeps or retires a pack whose swap
    any of the three skips.
    """
    battery_kwh = cfg["battery_kwh"]
    replacement = replacement_pack(cfg)
    efficiency: dict[str, Any] = {}
    if cfg["battery_rte"] is not None:
        one_way = math.sqrt(cfg["battery_rte"])
        efficiency = {"charge_efficiency": one_way, "discharge_efficiency": one_way}
    import_limit_w, export_limit_w = _site_limits_w(resolved)
    return BatteryConfig(
        nominal_energy_wh=battery_kwh * 1000,
        initial_soh=initial_soh,
        eol_percentage=cfg["battery_eol_percentage"],
        lifetime_years=age_limit(cfg.get("battery_lifetime_years")),
        max_soc=cfg["battery_max_soc"],
        min_soc=cfg["battery_min_soc"],
        inverter_efficiency=cfg["inverter_efficiency"],
        inverter_ac_capacity_w=resolved.inverter_ac_capacity_w,
        enable_replacement=cfg.get("battery_enable_replacement", True),
        # A copy: the used pack is shared between runs.
        replacement_state=None if replacement is None else deepcopy(replacement.degradation_state),
        allow_terminal_replacement=cfg.get("battery_allow_terminal_replacement", True),
        replacement_min_remaining_years=cfg.get("battery_replacement_min_remaining_years", 0.0),
        skipped_replacement_action=cfg.get("battery_skipped_replacement_action", "keep"),
        calendar_model=cfg["calendar_model"],
        cycle_model=cfg["cycle_model"],
        max_charge_power_w=cfg["battery_max_charge_power_w"],
        max_discharge_power_w=cfg["battery_max_discharge_power_w"],
        power_limit_c_rate=cfg["battery_power_limit_c_rate"],
        enable_resistance_fade=cfg.get("enable_resistance_fade", False),
        inverter_conversion=resolved.inverter_conversion,
        **efficiency,
        **_battery_inverter(cfg, resolved),
        site_import_limit_w=import_limit_w,
        site_export_limit_w=export_limit_w,
        pv_inverters_charge=_pv_inverters_charge(cfg, resolved),
    )


def _pv_inverters_charge(cfg: dict[str, Any], resolved: ResolvedAppConfig) -> tuple[bool, ...]:
    """Which PV inverters may charge an AC-coupled battery; empty when all may (ADR 0004 C15)."""
    electrical = resolved.electrical
    if electrical is None or cfg.get("battery_coupling", "dc") != "ac" or not config_has_battery(cfg):
        return ()
    flags = tuple(inverter.charges_battery for inverter in electrical.inverters)
    return () if all(flags) else flags


def _battery_inverter(cfg: dict[str, Any], resolved: ResolvedAppConfig) -> dict[str, Any]:
    """An AC-coupled battery's BatteryConfig fields (ADR 0004 C2), none for a DC-coupled one."""
    if cfg.get("battery_coupling", "dc") != "ac":
        return {}
    return {
        "coupling": "ac",
        "battery_inverter_ac_capacity_w": resolved.battery_inverter_ac_capacity_w,
        "battery_inverter_efficiency": cfg["battery_inverter_efficiency"],
    }


def build_pv_only_battery_config(cfg: dict[str, Any], resolved: ResolvedAppConfig) -> BatteryConfig:
    """Build the config a PV-only year runs under.

    PV-only runs still go through the inverter model, so the configured
    efficiency and AC clipping apply as they do with a battery. Monte Carlo's
    PV chain memo uses this too: if it resolved the inverter separately, a
    drift would memoize a conversion for one inverter and spend it on another.
    """
    import_limit_w, export_limit_w = _site_limits_w(resolved)
    return BatteryConfig(
        nominal_energy_wh=0,
        inverter_efficiency=cfg["inverter_efficiency"],
        inverter_ac_capacity_w=resolved.inverter_ac_capacity_w,
        inverter_conversion=resolved.inverter_conversion,
        site_import_limit_w=import_limit_w,
        site_export_limit_w=export_limit_w,
    )


@dataclass(frozen=True)
class CarryState:
    """Battery state one projection year hands to the next.

    ``degradation_state`` is the engine's native payload (#246). For the native
    engine it already holds the throughput, calendar time, degradation, SOH
    and resistance, and overrides the scalars when the kernel restores it; the
    scalars carry them for year one and for engines whose payload does not.
    ``energy_wh`` is None until a year has run, so year one starts at the
    battery's own initial state of charge. ``controller_carry`` is a daily
    controller's policy state, observations and project clock (ADR 0002
    A11); it is not degradation state and never enters
    :meth:`simulation_kwargs`.
    """

    energy_wh: float | None = None
    pv_origin_energy_wh: float | None = None
    grid_origin_energy_wh: float | None = None
    fec: float = 0.0
    calendar_seconds: float = 0.0
    cycle_degradation: float = 0.0
    calendar_degradation: float = 0.0
    resistance_growth: float = 0.0
    soh_pct: float = 100.0
    degradation_state: dict[str, Any] | None = None
    controller_carry: ControllerCarry | None = None
    # True once a year has retired the battery (ADR 0003 E12); every later
    # year starts with it switched off.
    battery_retired: bool = False
    # Independent physical state, including when the stationary pack is absent.
    vehicle: VehicleCarry | None = None

    def simulation_kwargs(self) -> dict[str, Any]:
        """Keyword arguments that start a simulation from this state."""
        kwargs: dict[str, Any] = {
            "initial_fec": self.fec,
            "initial_calendar_seconds": self.calendar_seconds,
            "initial_resistance_growth": self.resistance_growth,
            "initial_cumulative_cycle_deg": self.cycle_degradation,
            "initial_cumulative_cal_deg": self.calendar_degradation,
            "initial_degradation_state": self.degradation_state,
        }
        if self.energy_wh is not None:
            kwargs["initial_energy_wh"] = self.energy_wh
            kwargs["initial_pv_origin_energy_wh"] = self.pv_origin_energy_wh or 0.0
            kwargs["initial_grid_origin_energy_wh"] = self.grid_origin_energy_wh or 0.0
        if self.battery_retired:
            kwargs["battery_retired"] = True
        if self.vehicle is not None:
            kwargs["vehicle_carry"] = self.vehicle
        return kwargs

    def after_summary(self, summary: SimulationSummary, *, has_battery: bool, resistance_fade: bool) -> CarryState:
        """The state after a year."""
        if not has_battery:
            return replace(self, degradation_state=summary.final_degradation_state, vehicle=summary.vehicle_carry)
        changes: dict[str, Any] = {
            "energy_wh": summary.carried_energy_wh,
            "pv_origin_energy_wh": summary.carried_pv_origin_energy_wh,
            "grid_origin_energy_wh": summary.carried_grid_origin_energy_wh,
            "degradation_state": summary.final_degradation_state,
            "vehicle": summary.vehicle_carry,
        }
        if summary.has_degradation_rows:
            changes.update(
                fec=summary.fec_cum,
                calendar_seconds=summary.cumulative_calendar_seconds,
                cycle_degradation=summary.cumulative_cycle_degradation,
                calendar_degradation=summary.cumulative_calendar_degradation,
                soh_pct=summary.final_soh_percent,
            )
            if resistance_fade:
                changes["resistance_growth"] = summary.resistance_growth
        return replace(self, **changes)


# Ledger columns every year row reports as annual kWh, keyed by row column.
_DIAGNOSTIC_COLUMNS = {
    "PV_Direct_Inverter_Loss_kWh": "PV_Direct_Inverter_Loss",
    "Battery_Inverter_Loss_kWh": "Battery_Inverter_Loss",
    "Battery_Charge_Input_kWh": "Battery_Charge_Input",
    "Grid_AC_To_Battery_kWh": "Grid_AC_To_Battery",
    "Grid_Charge_Conversion_Loss_kWh": "Grid_Charge_Conversion_Loss",
    "PV_AC_To_Battery_kWh": "PV_AC_To_Battery",
    "PV_Charge_Conversion_Loss_kWh": "PV_Charge_Conversion_Loss",
    "Battery_Discharge_DC_kWh": "Battery_Discharge_DC",
    "Battery_AC_To_Load_kWh": "Battery_AC_To_Load",
    "Battery_Charge_Loss_kWh": "Battery_Charge_Loss",
    "Battery_Discharge_Loss_kWh": "Battery_Discharge_Loss",
    "Battery_Standby_Loss_kWh": "Standby_Loss",
    "Capacity_Window_Loss_kWh": "Capacity_Window_Loss",
    "Replacement_Energy_Removed_kWh": "Battery_Replacement_Energy_Removed",
    "Replacement_Energy_Added_kWh": "Battery_Replacement_Energy_Added",
}
_ROW_SUM_COLUMNS = (
    "PV_DC",
    "PV_Production",
    "PV_AC_To_Load",
    "PV_Origin_Battery_AC_To_Load",
    "Grid_Origin_Battery_AC_To_Load",
    "Houseload",
    "Import_From_Grid",
    "PV_AC_Export",
    "PV_DC_Curtailed",
    "Inverter_Loss",
    "Battery_Charge_Stored",
    "Battery_SOC_Normalized",
    "Battery_SOC_Absolute",
    "T_cell",
    *_DIAGNOSTIC_COLUMNS.values(),
)


def build_year_row(
    year_idx: int,
    sums_w: Mapping[str, float],
    hours_per_step: float,
    carry: CarryState,
    *,
    has_battery: bool,
    n_replacements: int,
    replaced_capacity_wh: float,
    replacement_steps: Sequence[int],
    n_steps: int,
    pv_degradation_factor: float,
    in_service_steps: int,
    in_service_t_cell_sum: float | None,
    annual_fec: float = 0.0,
    extra: Mapping[str, Any] | None = None,
    money: Mapping[str, float] | None = None,
    site_limited: bool = False,
) -> dict[str, Any]:
    """Build the one year-row schema App, Monte Carlo and the optimizer report.

    ``sums_w`` holds each results column's sum over the year's steps; a
    summary's ``column_sums`` and a frame's column sums are the same floats.
    ``carry`` is the state at the end of the year and ``annual_fec`` the
    rainflow cycles every pack accumulated in it. ``in_service_steps`` are
    the steps the battery served, every step unless it was retired, and
    ``in_service_t_cell_sum`` its ``T_cell`` summed over them. ``extra``
    columns (Monte Carlo's sampled weather year and load scale) follow
    ``PV_Degradation_Factor``, the projection-year PV multiplier, which
    excludes the initial age of an array with ``age_years``.
    """

    def kwh(column: str) -> float:
        return _step_total(sums_w[column], hours_per_step)

    direct_pv_ac_kwh = kwh("PV_AC_To_Load")
    pv_origin_battery_ac_kwh = kwh("PV_Origin_Battery_AC_To_Load")
    total_load = (sums_w["Houseload"] / 1000) * hours_per_step
    total_import = (sums_w["Import_From_Grid"] / 1000) * hours_per_step
    site_demand = total_load
    if "PV_AC_To_Vehicle" in sums_w:
        site_demand += kwh("PV_AC_To_Vehicle") + kwh("Grid_AC_To_Vehicle") - kwh("Vehicle_AC_To_Load")
    total_export = (sums_w["PV_AC_Export"] / 1000) * hours_per_step
    row: dict[str, Any] = {
        "Year": year_idx + 1,
        # Delivered AC: PV straight to load, PV-origin battery discharge to
        # load, and export.
        "PV_Production_kWh": direct_pv_ac_kwh + pv_origin_battery_ac_kwh + total_export,
        "PV_DC_Generation_kWh": kwh("PV_DC"),
        "Direct_PV_AC_Load_kWh": direct_pv_ac_kwh,
        "PV_Origin_Battery_AC_Load_kWh": pv_origin_battery_ac_kwh,
        # Grid energy shifted through the battery (ADR 0002 A10): what the
        # battery delivered from grid charge, and what that charge imported.
        "Grid_Origin_Battery_AC_Load_kWh": kwh("Grid_Origin_Battery_AC_To_Load"),
        "Self_Consumption_kWh": direct_pv_ac_kwh + pv_origin_battery_ac_kwh,
        "Curtailment_DC_kWh": kwh("PV_DC_Curtailed"),
        "Load_kWh": total_load,
        "Import_kWh": total_import,
        "Export_kWh": total_export,
        "Netted_At_Meter_kWh": _step_total(sums_w.get("Netted_At_Meter", 0.0), hours_per_step),
        "Grid_Independence_%": (1 - total_import / site_demand) * 100 if site_demand > 0 else 0,
        "Battery_SOH_%": carry.soh_pct if has_battery else None,
        "Battery_Cumulative_FEC": carry.fec,
        "Battery_Cumulative_Calendar_Seconds": carry.calendar_seconds,
        "Battery_Cumulative_Cycle_Degradation": carry.cycle_degradation,
        "Battery_Cumulative_Calendar_Degradation": carry.calendar_degradation,
        "Battery_Resistance_Growth": carry.resistance_growth,
        "Replacements": n_replacements,
        # The nominal capacity swapped in; the economics prices it (ADR 0003 E4).
        "Replaced_Capacity_kWh": replaced_capacity_wh / 1000,
        # Where in the year the pack was swapped, so the economics can book
        # the outlay at that instant rather than at a year boundary. NaN in a
        # year without a replacement.
        "Replacement_Year_Fraction": replacement_fraction_from_steps(replacement_steps, n_steps),
        "PV_Degradation_Factor": pv_degradation_factor,
        # The simulated duration, which the fixed charge is billed on (ADR 0003
        # E5): 8760 hours for a common year, 8784 for a leap year.
        "Simulated_Hours": n_steps * hours_per_step,
        **(extra or {}),
    }
    # Diagnostics: reductions of ledger columns, so one execution path can be
    # compared with another field by field without rerunning it.
    row.update({name: kwh(column) for name, column in _DIAGNOSTIC_COLUMNS.items()})
    row["Battery_Carried_Energy_Wh"] = float(carry.energy_wh) if has_battery and carry.energy_wh is not None else None
    row["Battery_Carried_PV_Origin_Energy_Wh"] = (
        float(carry.pv_origin_energy_wh) if has_battery and carry.pv_origin_energy_wh is not None else None
    )
    row["Battery_Carried_Grid_Origin_Energy_Wh"] = (
        float(carry.grid_origin_energy_wh) if has_battery and carry.grid_origin_energy_wh is not None else None
    )
    row["Replacement_Steps"] = ";".join(str(step) for step in replacement_steps)
    row["Inverter_Loss_kWh"] = kwh("Inverter_Loss")
    # Cell-side energy in and out, so the pair reflects round-trip loss and
    # feeds cycle ageing directly. Charge is measured after charging losses
    # and discharge before inverter losses.
    row["Battery_Charge_Throughput_kWh"] = kwh("Battery_Charge_Stored")
    row["Battery_Discharge_Throughput_kWh"] = kwh("Battery_Discharge_DC")
    # State levels are averaged, not integrated. Normalized SOC is the
    # position in the usable window; absolute SOC is the fraction of the
    # SOH-derated pack, so it rises as the pack fades.
    row["Battery_SOC_Normalized_Mean_%"] = float(sums_w["Battery_SOC_Normalized"] / n_steps * 100.0)
    row["Battery_SOC_Absolute_Mean_%"] = float(sums_w["Battery_SOC_Absolute"] / n_steps * 100.0)
    # The time the battery served, and the cell temperature the aging model
    # saw, averaged over it: a retired battery has no cell temperature, and
    # a PV-only system no battery.
    row["Battery_In_Service_Hours"] = in_service_steps * hours_per_step if has_battery else None
    row["Battery_Cell_Temperature_Mean_C"] = (
        float(in_service_t_cell_sum / in_service_steps)
        if has_battery and in_service_steps and in_service_t_cell_sum is not None
        else None
    )
    # Cumulative FEC belongs to the installed pack and restarts at zero on
    # replacement, so the year's own count comes from the all-pack total.
    row["Battery_Annual_FEC"] = float(annual_fec)
    # Year-1-price money from a tariff (ADR 0003 E7); without one, economics
    # prices the energy at the flat rates.
    row.update(money or {})
    if site_limited:
        unserved = kwh("Site_Load_Unserved")
        row.update(
            Site_Load_Unserved_kWh=unserved,
            Site_PV_DC_Curtailed_kWh=kwh("Site_PV_DC_Curtailed"),
            Site_Baseline_Grid_Import_kWh=kwh("Site_Baseline_Grid_Import"),
        )
        if site_demand > 0.0:
            row["Grid_Independence_%"] = (1.0 - (total_import + unserved) / site_demand) * 100.0
    return row


# The flows a tariff prices, by the money column each fills and the frame
# column it is summed from, with the step price that applies to it.
_PRICED_FLOWS: dict[str, tuple[str, str]] = {
    "Import_Cost": ("Import_From_Grid", "import"),
    "Export_Revenue": ("PV_AC_Export", "export"),
    "Baseline_Import_Cost": ("Houseload", "import"),
    "Grid_Charge_Cost": ("Grid_AC_To_Battery", "import"),
}
# The frame columns those flows are summed from, once each.
_PRICED_FLOW_COLUMNS = (*dict.fromkeys(column for column, _kind in _PRICED_FLOWS.values()), "Netted_At_Meter")


def site_demand_kwh(yearly: pd.DataFrame | YearColumns) -> Any:
    """Each year's demand on the home meter, the base of ``Grid_Independence_%``.

    The house load, plus a vehicle's charging at home, less what the vehicle
    returned to the house: that energy is already in the house load.
    """
    demand = yearly["Load_kWh"].astype(float)
    if "PV_AC_To_Vehicle_kWh" in yearly:
        demand = (
            demand
            + yearly["PV_AC_To_Vehicle_kWh"]
            + yearly["Grid_AC_To_Vehicle_kWh"]
            - yearly["Vehicle_AC_To_Load_kWh"]
        )
    return demand


def _step_total(sum_w: float, hours_per_step: float) -> float:
    """A year's total from a sum over its steps: kWh from powers (W), money from price-weighted powers."""
    return float(sum_w * hours_per_step / 1000)


_STORAGE_EXPORT_FLOWS = {
    "Battery_AC_Export": "Battery_Export_Revenue",
    "Vehicle_AC_Export": "Vehicle_Export_Revenue",
}


def _tariff_weights(
    tariff: ResolvedTariff,
    export: ExportSpec | None = None,
    storage_columns: tuple[str, ...] = (),
    baseline_flow: str = "Houseload",
) -> dict[str, tuple[str, np.ndarray]]:
    # The no-system household buys its whole load at the system's import
    # prices, and Grid_Charge_Cost is the part of Import_Cost bought to
    # charge the battery.
    prices = {
        "import": tariff.import_prices,
        "export": tariff.export_prices,
    }
    weights = {name: (_BILLED_PREFIX + column, prices[kind]) for name, (column, kind) in _PRICED_FLOWS.items()}
    weights["Baseline_Import_Cost"] = (baseline_flow, prices["import"])
    if export is not None and storage_columns:
        storage_prices = export.resolve(tariff)
        weights.update(
            {_STORAGE_EXPORT_FLOWS[column]: (_BILLED_PREFIX + column, storage_prices) for column in storage_columns}
        )
    network_prices = tariff.network_prices
    if network_prices is not None:
        # The network part of each household's import, which caps its annual
        # network credit (ADR 0002 A15).
        weights[_NETWORK_IMPORT] = (_BILLED_PREFIX + "Import_From_Grid", network_prices)
        weights[_BASELINE_NETWORK_IMPORT] = (baseline_flow, network_prices)
    return weights


# The weighted sums of each household's import at the network prices.
_NETWORK_IMPORT = "Network_Import_Charge"
_BASELINE_NETWORK_IMPORT = "Baseline_Network_Import_Charge"
# The year-row columns of an annual network credit, at year-1 prices: each
# household's eligible network charges (the cap basis) and its credit.
SYSTEM_NETWORK_CREDIT_COLUMNS = ("Network_Charge", "Network_Credit")
BASELINE_NETWORK_CREDIT_COLUMNS = ("Baseline_Network_Charge", "Baseline_Network_Credit")


def _credit_year_fraction(tariff: ResolvedTariff, billed_days: float | None) -> float:
    """The share of a year an annual network credit is billed on (ADR 0002 A15).

    A simulated year is a whole year, a leap year too. A [period] window of
    ``billed_days`` civil days lies in one calendar year, its tariff's first
    civil year, and is that share of its days.
    """
    if billed_days is None or pd.isna(billed_days):
        return 1.0
    year = int(tariff.index[0].tz_convert(tariff.timezone).year)
    return float(billed_days) / (366 if calendar.isleap(year) else 365)


def _network_credit_money(
    tariff: ResolvedTariff, network_import_charge: float, billed_days: float | None, columns: tuple[str, str]
) -> dict[str, float]:
    """One household's eligible network charges and its credit, from its import at the network prices.

    The credit is the annual amount, capped at the eligible network charges:
    the network part of the import plus the network fixed amount, both for
    the billed share of the year.
    """
    credit = tariff.prices.annual_network_credit
    assert credit is not None
    fraction = _credit_year_fraction(tariff, billed_days)
    charge = network_import_charge + credit.network_fixed_per_year * fraction
    return {columns[0]: charge, columns[1]: min(credit.amount_per_year * fraction, charge)}


def _period_energy_name(money_column: str, bucket: str) -> str:
    return f"{_PRICED_FLOWS[money_column][0]}_kWh@{bucket}"


def _price_buckets(tariff: ResolvedTariff) -> tuple[str, ...]:
    """Each step's price bucket: its period, or its month season and period.

    Every step in a bucket has one price under any prices for the schedule,
    so energy summed by bucket can be re-priced exactly.
    """
    if tariff.season_labels is None:
        return tariff.period_labels
    return tuple(
        f"{season}/{period}" for season, period in zip(tariff.season_labels, tariff.period_labels, strict=True)
    )


def _period_weights(tariff: ResolvedTariff, baseline_flow: str = "Houseload") -> dict[str, tuple[str, np.ndarray]]:
    """One 0/1 mask per price bucket and priced flow, so each year also records its energy by bucket.

    A bucket is a tariff period, or a month season and period for a schedule
    with month seasons. That energy is what :func:`reprice_tariff_year_rows`
    re-prices a year from when only the prices change.
    """
    buckets = _price_buckets(tariff)
    labels = np.asarray(buckets, dtype=object)
    weights: dict[str, tuple[str, np.ndarray]] = {}
    for bucket in dict.fromkeys(buckets):
        mask = (labels == bucket).astype(float)
        for money_column, (column, _price) in _PRICED_FLOWS.items():
            weighted_column = baseline_flow if column == "Houseload" else _BILLED_PREFIX + column
            weights[_period_energy_name(money_column, bucket)] = (weighted_column, mask)
    return weights


def _fixed_charge(tariff: ResolvedTariff, billed_days: float | None, simulated_hours: float) -> float:
    # A [period] window bills its civil days (Billed_Days), whatever DST does
    # to its hours; any other span bills its simulated duration, as the flat
    # path does (ADR 0003 E5).
    if billed_days is not None:
        return tariff.prices.fixed_charge_per_day * billed_days
    return tariff.prices.fixed_charge_per_day * (simulated_hours / 24)


def _billed_fixed_charge(tariff: ResolvedTariff, row: pd.Series) -> float:
    return _fixed_charge(tariff, _billed_days(row), row["Simulated_Hours"])


def _tariff_money(
    tariff: ResolvedTariff,
    weighted_w: Mapping[str, float],
    hours_per_step: float,
    n_steps: int,
    billed_days: float | None = None,
) -> dict[str, float]:
    """A year's money at year-1 prices from its price-weighted power sums.

    The fixed charge is billed on ``billed_days`` when given (a [period]
    window's civil days), otherwise on the simulated duration.
    """
    money = {name: _step_total(weighted_w[name], hours_per_step) for name in _PRICED_FLOWS}
    storage = {
        name: _step_total(weighted_w[name], hours_per_step)
        for name in _STORAGE_EXPORT_FLOWS.values()
        if name in weighted_w
    }
    if storage:
        money["PV_Export_Revenue"] = money["Export_Revenue"]
        money.update(storage)
        money["Export_Revenue"] += sum(storage.values())
    money["Fixed_Charge"] = _fixed_charge(tariff, billed_days, n_steps * hours_per_step)
    if tariff.prices.annual_network_credit is not None:
        for name, columns in (
            (_NETWORK_IMPORT, SYSTEM_NETWORK_CREDIT_COLUMNS),
            (_BASELINE_NETWORK_IMPORT, BASELINE_NETWORK_CREDIT_COLUMNS),
        ):
            money.update(
                _network_credit_money(tariff, _step_total(weighted_w[name], hours_per_step), billed_days, columns)
            )
    return money


def _reference_weights(
    reference: ResolvedTariff, baseline_flow: str = "Houseload"
) -> dict[str, tuple[str, np.ndarray]]:
    # The no-system household buys its whole load at the reference prices.
    weights = {"Baseline_Import_Cost": (baseline_flow, reference.import_prices)}
    if reference.network_prices is not None:
        weights[_BASELINE_NETWORK_IMPORT] = (baseline_flow, reference.network_prices)
    return weights


def _reference_money(
    reference: ResolvedTariff,
    weighted_w: Mapping[str, float],
    hours_per_step: float,
    n_steps: int,
    billed_days: float | None = None,
) -> dict[str, float]:
    """A year's no-system money at the reference tariff's year-1 prices, billed as :func:`_tariff_money` bills.

    The reference's own annual network credit, if it has one, replaces any
    the system tariff gave the no-system household.
    """
    money = {
        "Baseline_Import_Cost": _step_total(weighted_w["Baseline_Import_Cost"], hours_per_step),
        "Baseline_Fixed_Charge": _fixed_charge(reference, billed_days, n_steps * hours_per_step),
    }
    if reference.prices.annual_network_credit is not None:
        money.update(
            _network_credit_money(
                reference,
                _step_total(weighted_w[_BASELINE_NETWORK_IMPORT], hours_per_step),
                billed_days,
                BASELINE_NETWORK_CREDIT_COLUMNS,
            )
        )
    return money


def price_reference_year_rows(
    yearly_df: pd.DataFrame, houseload_w: np.ndarray, reference: ResolvedTariff, freq: str
) -> pd.DataFrame:
    """Year rows with the no-system money re-priced at ``reference``, from one year's per-step load.

    For revaluation without re-simulation. The reference prices only the
    household load, which no price changes, and every App year replays the
    one load on the one calendar, so ``houseload_w``, the first year's
    ``Houseload``, is every year's. The sums are the year loop's own, so a
    reference priced here gives the floats a fresh run gives.
    """
    if len(houseload_w) != len(reference.index):
        raise ValueError("the household load and the reference tariff are on different calendars")
    hours_per_step = get_hours_per_step(freq)
    weights = _reference_weights(reference)
    weighted = weighted_column_sums({"Houseload": np.asarray(houseload_w)}, weights)
    repriced = yearly_df.drop(columns=[column for column in BASELINE_NETWORK_CREDIT_COLUMNS if column in yearly_df])
    repriced["Baseline_Import_Cost"] = _step_total(weighted["Baseline_Import_Cost"], hours_per_step)
    repriced["Baseline_Fixed_Charge"] = [_billed_fixed_charge(reference, row) for _, row in repriced.iterrows()]
    if reference.prices.annual_network_credit is not None:
        network = _step_total(weighted[_BASELINE_NETWORK_IMPORT], hours_per_step)
        credits = [
            _network_credit_money(reference, network, _billed_days(row), BASELINE_NETWORK_CREDIT_COLUMNS)
            for _, row in repriced.iterrows()
        ]
        for column in BASELINE_NETWORK_CREDIT_COLUMNS:
            repriced[column] = [money[column] for money in credits]
    return repriced


def _billed_days(row: pd.Series | Mapping[str, Any]) -> float | None:
    # A [period] window's civil days; NaN, in a row of another span, bills
    # the simulated duration.
    billed_days = row.get("Billed_Days")
    return None if billed_days is None or pd.isna(billed_days) else float(billed_days)


def _period_prices(tariff: ResolvedTariff, kind: str) -> dict[str, float]:
    prices = {
        "import": tariff.import_price_per_kwh,
        "export": tariff.export_price_per_kwh,
        "network": tariff.network_price_per_kwh,
    }[kind]
    assert prices is not None
    by_bucket: dict[str, float] = {}
    for bucket, price in zip(_price_buckets(tariff), prices, strict=True):
        by_bucket.setdefault(bucket, float(price))
    return by_bucket


def reprice_tariff_year_rows(
    yearly_df: pd.DataFrame, period_energy: pd.DataFrame, tariff: ResolvedTariff
) -> pd.DataFrame:
    """Year rows re-priced at ``tariff``'s prices, from each year's energy by tariff period.

    For revaluation without re-simulation: ``period_energy`` is the
    :attr:`ProjectionRun.period_energy` of a run on a tariff with the same
    schedule, so only the prices differ. Each money column becomes the sum over
    periods (month season and period, with month seasons) of energy times
    price, and the fixed charge the new daily charge
    over the simulated hours. A fresh simulation sums energy times price per
    step instead, so the two agree to rounding, not bit for bit. The annual
    network credit of each household is re-priced too
    (:func:`reprice_network_credit_year_rows`).
    """
    repriced = yearly_df.copy()
    prices = {kind: _period_prices(tariff, kind) for kind in ("import", "export")}
    for money_column, (_column, kind) in _PRICED_FLOWS.items():
        total = np.zeros(len(repriced))
        for period, price in prices[kind].items():
            total = total + period_energy[_period_energy_name(money_column, period)].to_numpy(dtype=float) * price
        repriced[money_column] = total
    repriced["Fixed_Charge"] = [_billed_fixed_charge(tariff, row) for _, row in repriced.iterrows()]
    return reprice_network_credit_year_rows(repriced, period_energy, tariff)


def reprice_network_credit_year_rows(
    yearly_df: pd.DataFrame, period_energy: pd.DataFrame, tariff: ResolvedTariff
) -> pd.DataFrame:
    """Year rows with only the annual network credits re-priced at ``tariff``'s, from each year's energy by period.

    The credit of each household (ADR 0002 A15), with its cap basis, from
    the same retained energy :func:`reprice_tariff_year_rows` re-prices from;
    without a credit on ``tariff`` the columns are dropped. Every other
    column is kept as it is.
    """
    repriced = yearly_df.drop(
        columns=[
            column
            for column in (*SYSTEM_NETWORK_CREDIT_COLUMNS, *BASELINE_NETWORK_CREDIT_COLUMNS)
            if column in yearly_df
        ]
    )
    if tariff.prices.annual_network_credit is None:
        return repriced
    network_prices = _period_prices(tariff, "network")
    for money_column, columns in (
        ("Import_Cost", SYSTEM_NETWORK_CREDIT_COLUMNS),
        ("Baseline_Import_Cost", BASELINE_NETWORK_CREDIT_COLUMNS),
    ):
        network = np.zeros(len(repriced))
        for period, price in network_prices.items():
            network = network + period_energy[_period_energy_name(money_column, period)].to_numpy(dtype=float) * price
        credits = [
            _network_credit_money(tariff, float(charge), _billed_days(row), columns)
            for charge, (_, row) in zip(network, repriced.iterrows(), strict=True)
        ]
        for column in columns:
            repriced[column] = [money[column] for money in credits]
    return repriced


def _year_money(
    tariff: ResolvedTariff | None,
    reference: ResolvedTariff | None,
    weighted_w: Mapping[str, float],
    hours_per_step: float,
    n_steps: int,
    billed_days: float | None,
) -> dict[str, float]:
    """A year's money from the system tariff, then the no-system reference, which prices that household instead."""
    money = _tariff_money(tariff, weighted_w, hours_per_step, n_steps, billed_days) if tariff is not None else {}
    if reference is not None:
        if reference.prices.annual_network_credit is None:
            for column in BASELINE_NETWORK_CREDIT_COLUMNS:
                money.pop(column, None)
        money.update(_reference_money(reference, weighted_w, hours_per_step, n_steps, billed_days))
    return money


def price_tariff_year_rows_by_step(
    yearly_df: pd.DataFrame,
    priced_flows: Sequence[Mapping[str, np.ndarray]],
    tariff: ResolvedTariff,
    freq: str,
    *,
    export: ExportSpec | None = None,
) -> pd.DataFrame:
    """Year rows priced at ``tariff`` from each year's retained step flows, on any schedule.

    For revaluation without re-simulation of a run whose dispatch never saw
    a tariff: ``priced_flows`` is its :attr:`ProjectionRun.priced_flows`,
    and ``tariff`` is resolved on its calendar. The money columns of the old
    prices, a reference tariff's included, give way to the ``tariff``'s, and
    the no-system household pays the ``tariff`` too;
    :func:`price_reference_year_rows` then prices a reference. The sums are
    the year loop's own, so the rows carry the floats a fresh run gives.
    """
    if len(priced_flows) != len(yearly_df):
        raise ValueError(f"{len(priced_flows)} years of step flows for {len(yearly_df)} year rows")
    hours_per_step = get_hours_per_step(freq)
    storage_columns = tuple(column for column in _STORAGE_EXPORT_FLOWS if priced_flows and column in priced_flows[0])
    baseline_flow = (
        "Site_Baseline_Grid_Import" if priced_flows and "Site_Baseline_Grid_Import" in priced_flows[0] else "Houseload"
    )
    weights = _tariff_weights(tariff, export, storage_columns, baseline_flow)
    money_rows = []
    for (_, row), flows in zip(yearly_df.iterrows(), priced_flows, strict=True):
        n_steps = len(flows["Import_From_Grid"])
        if n_steps != len(tariff.index):
            raise ValueError("the step flows and the tariff are on different calendars")
        money_rows.append(
            _tariff_money(tariff, weighted_column_sums(flows, weights), hours_per_step, n_steps, _billed_days(row))
        )
    money_columns = (
        *_PRICED_FLOWS,
        *_STORAGE_EXPORT_FLOWS.values(),
        "PV_Export_Revenue",
        "Fixed_Charge",
        "Baseline_Fixed_Charge",
        *SYSTEM_NETWORK_CREDIT_COLUMNS,
        *BASELINE_NETWORK_CREDIT_COLUMNS,
    )
    unpriced = yearly_df.drop(columns=[column for column in money_columns if column in yearly_df.columns])
    # The money columns go last, where the year loop puts them.
    return pd.concat([unpriced, pd.DataFrame(money_rows, index=yearly_df.index)], axis=1)


def _check_tariff_calendar(tariff: ResolvedTariff, index: pd.DatetimeIndex) -> None:
    same = len(index) == len(tariff.index) and bool((index.tz_convert("UTC") == tariff.index.tz_convert("UTC")).all())
    if not same:
        raise ValueError(
            "The tariff was resolved on a different calendar from the simulated year; resolve it on the "
            "simulation index."
        )


@dataclass(frozen=True)
class ProjectionYear:
    """The inputs of one projection year.

    Give either the per-step series (``pv_dc`` and ``houseload``, with
    ``temperature_series`` when there is a battery), which the projection
    runs with full frames, or ``aligned`` inputs, which it runs as a summary.
    """

    pv_degradation_factor: float
    pv_dc: pd.Series | None = None
    houseload: pd.DataFrame | None = None
    temperature_series: pd.Series | None = None
    aligned: AlignedSimulationInputs | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)
    # The inverter's AC rating per step as a fraction of its nameplate, from
    # temperature derating, with the per-step series; None for none.
    inverter_ac_derate: pd.Series | None = None
    # The efficiency curve's row position per step, from the operating DC
    # voltage, with the per-step series; None reads the conversion's own row.
    inverter_curve_row: pd.Series | None = None
    # Several inverters, each converting its own share of ``pv_dc``, for a
    # run without a battery or with an AC-coupled one; None converts through
    # the battery config.
    inverter_units: InverterUnits | None = None
    # Resolved on this year's calendar; legs already include any year seam.
    vehicle_schedule: VehicleSchedule | None = None
    vehicle_temperature_series: pd.Series | None = None


@dataclass(frozen=True)
class YearStart:
    """What a year planner sees as a project year begins (ADR 0002 A16).

    ``year`` is the year's inputs, with its PV degradation already applied,
    and ``battery_config`` the battery it runs. ``battery_state`` is the
    state the year's first step dispatches from: the carried stored energy
    and origins, and the health and efficiencies after the degradation
    engine has restored them.
    """

    year_idx: int
    year: ProjectionYear
    battery_config: BatteryConfig
    battery_state: ControllerBatteryState


# Returns one project year's instructions, on the replayed calendar.
YearPlanner: TypeAlias = Callable[[YearStart], DispatchInstructions]
# One set for every year, one set per year, or a planner asked at each year start.
YearInstructions: TypeAlias = DispatchInstructions | Sequence[DispatchInstructions | None] | YearPlanner


def _instructions_by_year(
    instructions: YearInstructions | None, years: int
) -> Callable[[int], DispatchInstructions | YearPlanner | None]:
    """Each year's static set or planner, from what :func:`project_years` was given."""
    if instructions is None or isinstance(instructions, DispatchInstructions) or callable(instructions):
        single = instructions
        return lambda _year_idx: single
    sets = tuple(instructions)
    if len(sets) != years:
        raise ValueError(f"per-year instructions hold {len(sets)} sets; the projection has {years} years")
    if not all(item is None or isinstance(item, DispatchInstructions) for item in sets):
        raise TypeError("per-year instructions must be DispatchInstructions or None, one per project year")
    return sets.__getitem__


@dataclass(frozen=True)
class RestartRecord:
    """What a projection saves so that another can start at any of its years.

    Each tuple holds one entry per project year, except the events. The rows
    are the loop's own, before :func:`~breos.economics.price_year_rows`, which
    keeps the money columns it finds. ``lowest_soh_pct`` is the lowest health
    an end-of-life check of the year saw, before any swap, and None without a
    battery: it tells which year another end-of-life threshold changes first.
    """

    # The state each year starts from.
    states: tuple[CarryState, ...]
    rows: tuple[dict[str, Any], ...]
    lowest_soh_pct: tuple[float | None, ...]
    end_of_life_events: tuple[dict[str, Any], ...]
    # As ProjectionRun.period_energy; None when the run did not keep it.
    period_energy: tuple[dict[str, float], ...] | None = None
    # Monte Carlo only, which adds it: the run's PV model factor, and the state
    # of its random generator after the last year.
    sampling: dict[str, Any] | None = None


def horizon_restart_year(old_years: int, min_remaining_years: float) -> int:
    """The first project year, counted from 1, that a longer horizon can change.

    The old last year always runs again: it counts the open rainflow cycles
    and can skip a terminal replacement. A minimum remaining life also skips
    swaps in the years that close with less than it left, so the restart
    moves back by the minimum, rounded up to whole years.
    """
    return max(1, old_years - max(1, math.ceil(min_remaining_years)) + 1)


# The battery settings that decide what happens at its end of life. App
# configs name them ``battery_<name>`` and optimizer configs ``battery.<name>``.
END_OF_LIFE_RULE = (
    "eol_percentage",
    "lifetime_years",
    "enable_replacement",
    "allow_terminal_replacement",
    "replacement_min_remaining_years",
    "skipped_replacement_action",
)


def restart_year(
    saved: RestartRecord,
    *,
    min_remaining_years: float,
    eol_percentage: float,
    lifetime_years: int | None = None,
    new_end_of_life_rule: bool,
) -> int:
    """The first project year, counted from 1, that a longer horizon or another end-of-life rule can change.

    ``min_remaining_years``, ``eol_percentage`` and ``lifetime_years`` are the
    new rule's. A run reads its end-of-life rule only when a pack's health
    reaches the threshold or its age the limit. Until then, two rules give
    the same years, so the first year that either rule can change is the one
    of the saved run's first end-of-life event, or an earlier one whose
    lowest health is at or below the new threshold, or whose pack reaches
    the new age limit. It is never later than :func:`horizon_restart_year`.
    """
    year = horizon_restart_year(len(saved.states), min_remaining_years)
    if not new_end_of_life_rule:
        return year
    events = [event["year"] for event in saved.end_of_life_events]
    # A double, as BatteryConfig holds it, and in percent, as saved. Rounding can
    # only make a year count that did not reach the threshold.
    threshold_pct = float(eol_percentage) * 100.0
    reached = [
        number
        for number, lowest in enumerate(saved.lowest_soh_pct, start=1)
        if lowest is not None and lowest <= threshold_pct
    ]
    if lifetime_years is not None and saved.lowest_soh_pct[0] is not None:
        # Before the first event the first pack is still installed. Rounded
        # down, which can only make a year run again that nothing changes.
        age = (saved.states[0].degradation_state or {}).get("pack_age_years", 0.0)
        reached.append(max(1, math.floor(lifetime_years - age)))
    return min([year, *events, *reached])


@dataclass(frozen=True)
class ProjectionRun:
    """What a multi-year projection produced."""

    yearly_df: pd.DataFrame
    carry: CarryState
    total_replacements: int
    # The first year's per-step frame; None for a summary projection and for
    # one that started after its first year.
    first_year_results_df: pd.DataFrame | None
    jit_cache_states: list[str]
    # With a tariff, each year's priced energy by tariff period, or by month
    # season and period (kWh), one row per year, so a price change can be
    # re-priced without re-simulating.
    period_energy: pd.DataFrame | None = None
    # With a daily controller, the instructions it executed, one per
    # simulated step in project order across every year (ADR 0002 A11).
    # Slots of a decision that no year dispatched are not in it.
    controller_instructions: DispatchInstructions | None = None
    # With static instructions or a year planner, the set each project year
    # dispatched on, in year order (ADR 0002 A16).
    year_instructions: tuple[DispatchInstructions, ...] | None = None
    # With record_priced_flows, each year's per-step flows a tariff prices
    # (W), by frame column, so the run can be priced on another schedule
    # without re-simulating. A flow equal to the year before's is that
    # array, kept once: the load, and the zero grid charge of a greedy run.
    # Vehicle runs also retain Vehicle_Drive_Unserved for per-absence comparisons.
    priced_flows: tuple[dict[str, np.ndarray], ...] | None = None
    # Each end-of-life crossing, in project order, as end_of_life_record
    # reports it (ADR 0003 E11).
    end_of_life_events: tuple[dict[str, Any], ...] = ()
    vehicle_end_of_life_events: tuple[dict[str, Any], ...] = ()
    # With battery_replacement_decision = "economic", the decision record
    # (ADR 0003 E14): every branch priced and the one chosen.
    replacement_decision: dict[str, Any] | None = None
    # With record_restart, what another projection needs to start at any year.
    restart_record: RestartRecord | None = None
    # With rows_only, the year rows yearly_df was not built from.
    year_rows: tuple[dict[str, Any], ...] = ()

    def with_frame(self) -> ProjectionRun:
        """This run with its ``yearly_df``, for a ``rows_only`` run that needs the frame after all."""
        return replace(self, yearly_df=pd.DataFrame(list(self.year_rows)), year_rows=()) if self.year_rows else self


def _years_later(day: date, years: int) -> date:
    """``day`` moved forward by whole years, 29 February to 28 February in a common year, as ``pd.DateOffset`` does."""
    year = day.year + years
    if day.month == 2 and day.day == 29 and not calendar.isleap(year):
        return date(year, 2, 28)
    return day.replace(year=year)


def end_of_life_record(event: EndOfLifeEvent, year_idx: int, n_steps: int) -> dict[str, Any]:
    """One span's end-of-life crossing on the project clock.

    ``time_years`` is measured from commissioning as ``Replacement_Time_Years``
    books a swap, ``year_idx + (step + 1) / n_steps``, so a replaced
    crossing's time is the booked one. ``date`` is the closing step's
    calendar date moved forward by ``year_idx`` years: every project year
    replays the first year's calendar (ADR 0002 A2). App and the optimizer
    reuse one year's series; Monte Carlo restamps every sampled weather year
    to ``target_year``, so its dates run from ``target_year``.
    ``soh_pct`` is the health the check compared with the threshold, before
    any swap.
    """
    return {
        "year": year_idx + 1,
        "time_years": year_idx + (event.step + 1.0) / n_steps,
        "date": _years_later(event.timestamp.date(), year_idx).isoformat(),
        "action": event.action,
        "reason": event.reason,
        "soh_pct": float(event.soh_pct),
        "trigger": event.trigger,
    }


def first_end_of_life_metrics(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """A run's first end-of-life crossing as flat metrics, NaN and None without one.

    Monte Carlo reports these per trajectory and the projected optimizer per
    design, beside their replacement counts.
    """
    first: Mapping[str, Any] = events[0] if events else {}
    return {
        "first_end_of_life_years": float(first.get("time_years", math.nan)),
        "first_end_of_life_action": first.get("action"),
        "first_end_of_life_reason": first.get("reason"),
        "first_end_of_life_trigger": first.get("trigger"),
        "first_end_of_life_soh_pct": float(first.get("soh_pct", math.nan)),
    }


@dataclass(frozen=True)
class _YearOutcome:
    """One simulated project year: the sums its row is built from and the state it leaves."""

    carry: CarryState
    # Each results column's sum over the year's steps (W), and the tariff's
    # price-weighted sums.
    sums_w: Mapping[str, float]
    weighted_w: Mapping[str, float]
    n_replacements: int
    replaced_wh: float
    replacement_steps: Sequence[int]
    n_steps: int
    # The year's own FEC over every pack it ran.
    annual_fec: float
    span_events: Sequence[EndOfLifeEvent]
    # T_cell summed through the step that retires the pack; None if none does.
    retiring_t_cell_sum: float | None
    # As RestartRecord.lowest_soh_pct.
    lowest_soh_pct: float | None
    # Per-step years only: the year's frame (built only when the caller keeps
    # it), its per-step columns by frame name, the sets a year planner
    # returned and the instructions a daily controller executed.
    results_df: pd.DataFrame | None = None
    step_columns: pd.DataFrame | Mapping[str, np.ndarray] | None = None
    vehicle_events: Sequence[EndOfLifeEvent] = ()
    vehicle_short_departures: int = 0
    planned: tuple[DispatchInstructions, ...] = ()
    executed: DispatchInstructions | None = None


@dataclass(frozen=True)
class _PvOnlyYear:
    """One PV-only year whose conversion is memoized, run again for another load.

    The conversion stops at the inverter terminals, so of a year's sums only
    the load, the PV that serves it, the export and the import change with
    the load. They are computed as ``_dispatch_no_battery_vectorized`` does.
    """

    # The memoized conversion, which also keeps its id from being used again.
    chain: tuple[np.ndarray, np.ndarray, np.ndarray]
    # The inverter's draw per step while it converts nothing (Wh); None for none.
    night_wh: np.ndarray | None
    hours_per_step: float
    outcome: _YearOutcome

    def run(
        self, load_w: np.ndarray, carry: CarryState, weights: Mapping[str, tuple[str, np.ndarray]] | None
    ) -> _YearOutcome:
        hours = self.hours_per_step
        ac_wh = self.chain[0]
        load_wh = load_w * hours
        to_load_wh = np.minimum(ac_wh, load_wh)
        export_wh = ac_wh - to_load_wh
        import_wh = np.maximum(0.0, load_wh - to_load_wh)
        if self.night_wh is not None:
            pv_to_night_wh = np.minimum(export_wh, self.night_wh)
            export_wh = export_wh - pv_to_night_wh
            import_wh = import_wh + (self.night_wh - pv_to_night_wh)
        flows = {
            "Houseload": load_wh / hours,
            "PV_AC_To_Load": to_load_wh / hours,
            "PV_AC_Export": export_wh / hours,
            "Import_From_Grid": import_wh / hours,
        }
        weighted = {}
        if weights:
            weighted = weighted_column_sums({**flows, "Grid_AC_To_Battery": np.zeros(len(load_w))}, weights)
        sums = {**self.outcome.sums_w, **{name: float(np.add.reduce(values)) for name, values in flows.items()}}
        # Follows the load too, and no year row reads it.
        del sums["PV_Delta"]
        state = self.outcome.carry.degradation_state
        return replace(self.outcome, carry=replace(carry, degradation_state=state), sums_w=sums, weighted_w=weighted)


# A study's PV-only years, by the id of their memoized conversion.
PvOnlyYears: TypeAlias = "dict[int, _PvOnlyYear]"


def _run_pv_only_year(
    aligned: AlignedSimulationInputs,
    common: Mapping[str, Any],
    carry: CarryState,
    known_years: PvOnlyYears,
    *,
    weights: Mapping[str, tuple[str, np.ndarray]] | None,
) -> _YearOutcome:
    """Run a PV-only year whose conversion is memoized; only its first run in a study goes through the simulator."""
    chain = aligned.pv_chain
    assert chain is not None
    known = known_years.get(id(chain))
    if known is not None:
        return known.run(aligned.load_w, carry, weights)
    outcome = _run_summary_year(aligned, common, carry, has_battery=False, weights=weights)
    hours_per_step = get_hours_per_step(aligned.freq)
    night_wh = common["battery_config"].conversion.night_consumption_w * hours_per_step
    pv_dc_wh = np.maximum(0.0, aligned.pv_dc_w * hours_per_step)
    known_years[id(chain)] = _PvOnlyYear(
        chain=chain,
        night_wh=np.where(pv_dc_wh <= 0.0, night_wh, 0.0) if night_wh > 0.0 else None,
        hours_per_step=hours_per_step,
        outcome=outcome,
    )
    return outcome


def _run_summary_year(
    aligned: AlignedSimulationInputs,
    common: Mapping[str, Any],
    carry: CarryState,
    *,
    has_battery: bool,
    weights: Mapping[str, tuple[str, np.ndarray]] | None,
    controller: Mapping[str, Any] | None = None,
) -> _YearOutcome:
    """Run one year from aligned inputs, as a summary without per-step frames.

    ``controller`` has the daily controller's arguments of :func:`_controller_kwargs`.
    """
    core: _CoreRun | None = None
    if controller is not None:
        core_kwargs = {key: value for key, value in common.items() if key != "return_degradation_state"}
        core = _simulate_core(aligned=aligned, summary_only=True, **core_kwargs, **controller)
        summary = _build_simulation_summary(core, return_degradation_state=True, weights=weights)
        return _with_controller_carry(_summary_outcome(core, summary, common, carry, has_battery=has_battery), core)
    if common.get("vehicle_config") is None:
        summary = simulate_energy_balance_summary(aligned=aligned, weights=weights, **common)
    else:
        core_kwargs = {key: value for key, value in common.items() if key != "return_degradation_state"}
        core = _simulate_core(aligned=aligned, summary_only=True, **core_kwargs)
        summary = _build_simulation_summary(core, return_degradation_state=True, weights=weights)
    return _summary_outcome(core, summary, common, carry, has_battery=has_battery)


def _controller_kwargs(
    day_controller: DailyDispatchController,
    tariff: ResolvedTariff | None,
    carry: CarryState,
    year_idx: int,
    replay_seam: bool,
) -> dict[str, Any]:
    """What one year of a daily controller adds to the arguments of the simulation core."""
    return {
        "day_controller": day_controller,
        "controller_tariff": tariff,
        "controller_carry": carry.controller_carry,
        "projection_year": year_idx,
        "replay_seam": replay_seam,
    }


def _with_controller_carry(outcome: _YearOutcome, core: _CoreRun) -> _YearOutcome:
    return replace(
        outcome,
        carry=replace(outcome.carry, controller_carry=core.controller_carry),
        executed=core.controller_instructions,
    )


def _summary_outcome(
    core: _CoreRun | None,
    summary: SimulationSummary,
    common: Mapping[str, Any],
    carry: CarryState,
    *,
    has_battery: bool,
) -> _YearOutcome:
    """A year's outcome from its summary; ``core`` is needed only for a vehicle run's departures."""
    batt_cfg: BatteryConfig = common["battery_config"]
    vehicle = common.get("vehicle_config") is not None
    if vehicle:
        assert core is not None
    return _YearOutcome(
        carry=carry.after_summary(summary, has_battery=has_battery, resistance_fade=batt_cfg.enable_resistance_fade),
        vehicle_events=summary.vehicle_end_of_life_events if vehicle else (),
        vehicle_short_departures=int(np.count_nonzero(core.buffers.columns["Vehicle_Departure_Shortfall"]))
        if core is not None and vehicle
        else 0,
        sums_w=summary.column_sums,
        weighted_w=summary.weighted_sums,
        n_replacements=summary.n_replacements,
        replaced_wh=summary.replaced_capacity_wh,
        replacement_steps=summary.replacement_steps,
        n_steps=summary.n_steps,
        annual_fec=summary.fec_all_packs if has_battery and summary.has_degradation_rows else 0.0,
        span_events=summary.end_of_life_events,
        retiring_t_cell_sum=summary.in_service_t_cell_sum,
        lowest_soh_pct=summary.lowest_soh_percent if has_battery else None,
    )


class _SharedAlignment:
    """The per-step inputs of a projection's years, aligned once for as long as only the PV changes.

    App's years repeat the same load, temperature and inverter series object
    by object, and only the PV output ages. Those years take the calendar and
    those series from the first year that aligned them. A year whose PV is not
    finite on that same calendar is aligned in full, which raises what it did.
    """

    def __init__(self) -> None:
        self._sources: tuple[Any, ...] = ()
        self._aligned: AlignedSimulationInputs | None = None

    def align(self, year: ProjectionYear, temperature_series: pd.Series | None, freq: str) -> AlignedSimulationInputs:
        assert year.pv_dc is not None and year.houseload is not None
        sources = (
            year.houseload,
            temperature_series,
            year.inverter_ac_derate,
            year.inverter_curve_row,
            year.inverter_units,
        )
        known = self._aligned
        if known is not None and all(new is old for new, old in zip(sources, self._sources, strict=True)):
            pv_dc_w = _values_on_index(year.pv_dc, known.index)
            if pv_dc_w is not None:
                return replace(known, pv_dc_w=pv_dc_w.copy())
        aligned = align_simulation_inputs(
            year.pv_dc,
            year.houseload,
            temperature_series,
            freq=freq,
            inverter_ac_derate=year.inverter_ac_derate,
            inverter_curve_row=year.inverter_curve_row,
        )
        if year.inverter_units is not None:
            aligned = replace(aligned, inverter_units=year.inverter_units.aligned(aligned.index))
        self._sources, self._aligned = sources, aligned
        return aligned


def _run_frame_year(
    year: ProjectionYear,
    year_idx: int,
    common: Mapping[str, Any],
    carry: CarryState,
    *,
    has_battery: bool,
    weights: Mapping[str, tuple[str, np.ndarray]] | None,
    planner: YearPlanner | None,
    day_controller: DailyDispatchController | None,
    tariff: ResolvedTariff | None,
    replay_seam: bool,
    keep_frame: bool = True,
    flow_columns: tuple[str, ...] = (),
    shared: _SharedAlignment | None = None,
) -> _YearOutcome:
    """Run one year step by step: greedy or on static instructions, from a year planner, or day by day.

    The year is reduced from the core's arrays, as a summary year is. Only
    ``keep_frame`` builds its per-step frame, which costs about a fifth of a
    15-minute battery year. Without it, ``step_columns`` may hold only
    ``flow_columns`` and the weighted ones. ``shared`` keeps what the years align once.
    """
    assert year.pv_dc is not None and year.houseload is not None
    step_inputs: dict[str, Any] = {
        "pv_dc": year.pv_dc,
        "houseload": year.houseload,
        "temperature_series": year.temperature_series if has_battery else None,
        "inverter_ac_derate": year.inverter_ac_derate,
        "inverter_curve_row": year.inverter_curve_row,
        "inverter_units": year.inverter_units,
    }
    vehicle_config = common.get("vehicle_config")
    if vehicle_config is not None:
        vehicle_temperature = year.vehicle_temperature_series
        if vehicle_temperature is None and vehicle_config.battery_temperature == "weather":
            vehicle_temperature = year.temperature_series
        step_inputs["vehicle_temperature_series"] = vehicle_temperature
    planned: list[DispatchInstructions] = []
    core_kwargs = {key: value for key, value in common.items() if key != "return_degradation_state"}
    if planner is not None:
        batt_cfg: BatteryConfig = common["battery_config"]

        def plan_year(state: ControllerBatteryState) -> DispatchInstructions:
            chosen = planner(YearStart(year_idx, year, batt_cfg, state))
            planned.append(chosen)
            return chosen

        run_kwargs: dict[str, Any] = {"instruction_planner": plan_year}
    elif day_controller is not None:
        run_kwargs = _controller_kwargs(day_controller, tariff, carry, year_idx, replay_seam)
    else:
        run_kwargs = {}
    aligned = (shared or _SharedAlignment()).align(year, step_inputs["temperature_series"], common["freq"])
    if "vehicle_temperature_series" in step_inputs:
        run_kwargs["vehicle_temperature_series"] = step_inputs["vehicle_temperature_series"]
    if not keep_frame:
        run_kwargs["summary_columns"] = {*_weighted_columns(weights), *flow_columns}
    core = _simulate_core(aligned=aligned, **run_kwargs, **core_kwargs, summary_only=not keep_frame)
    summary = _build_simulation_summary(core, return_degradation_state=True, weights=weights)
    outcome = _summary_outcome(core, summary, common, carry, has_battery=has_battery)
    if day_controller is not None:
        outcome = _with_controller_carry(outcome, core)
    results_df = None
    if keep_frame:
        # Only a summary run uses the reduced buffers, which have no frame.
        assert isinstance(core.buffers, _ResultBuffers)
        results_df = core.buffers.to_frame(core.rng)
    return replace(outcome, results_df=results_df, step_columns=core.columns, planned=tuple(planned))


def _flow_columns(
    *, vehicle: VehicleConfig | None, storage_columns: tuple[str, ...], site_limited: bool
) -> tuple[str, ...]:
    """The columns :func:`_step_flows` keeps of each year."""
    names = (*_PRICED_FLOW_COLUMNS, *storage_columns)
    if "Battery_AC_Export" in storage_columns:
        names = (*names, *_BATTERY_EXPORT_ORIGIN_FLOWS)
    if site_limited:
        names = (*names, "Site_Baseline_Grid_Import")
    if vehicle is not None:
        names = (*names, "Vehicle_Drive_Unserved")
    return names


def _step_flows(
    columns: pd.DataFrame | Mapping[str, np.ndarray], previous: Mapping[str, np.ndarray], names: tuple[str, ...]
) -> dict[str, np.ndarray]:
    """A year's per-step priced flows; a flow equal to the year before's is that array, kept once."""
    flows: dict[str, np.ndarray] = {}
    for column in names:
        # A copy, so neither the year's frame nor its buffers are kept alive
        # by a view.
        values = np.array(columns[column], dtype=float, copy=True)
        same = previous.get(column)
        flows[column] = same if same is not None and np.array_equal(same, values) else values
    return flows


@dataclass(frozen=True)
class YearBoundary:
    """A projection as one of its years starts: the carried state, and what the years before it produced."""

    year_idx: int
    carry: CarryState
    total_replacements: int
    first_year_results_df: pd.DataFrame | None
    # The run's per-year records so far, in project_years' order.
    records: tuple[list[Any], ...]


@dataclass
class SwapPlan:
    """When a projection swaps its packs, and the years it can share (ADR 0003 E18).

    ``healths`` gives the health of each swap in order. ``start`` is the
    boundary of an earlier plan's run to go on from, None for year 1.
    :func:`project_years` fills ``boundaries`` and ``lowest_soh_pct``, one
    entry for each year it simulates, so that later plans can start there.
    """

    healths: tuple[float, ...] = ()
    start: YearBoundary | None = None
    boundaries: list[YearBoundary] = field(default_factory=list)
    lowest_soh_pct: list[float | None] = field(default_factory=list)

    def start_at(self, health: float, from_year: int) -> YearBoundary | None:
        """The start of the first year, counted from 1, in which the health falls to ``health``."""
        for boundary, lowest in zip(self.boundaries, self.lowest_soh_pct, strict=True):
            if boundary.year_idx + 1 >= from_year and lowest is not None and lowest <= health * 100.0:
                return boundary
        return None


@share_year_memory()
def project_years(
    years: int,
    year_inputs: Callable[[int], ProjectionYear],
    *,
    battery_config: Callable[[float], BatteryConfig],
    freq: str,
    has_battery: bool,
    execution_backend: str,
    degradation_engine: str = "native",
    blast_model: str | None = None,
    initial_carry: CarryState | None = None,
    observe_jit_per_year: bool = False,
    tariff: ResolvedTariff | None = None,
    instructions: YearInstructions | None = None,
    record_period_energy: bool = False,
    day_controller: DailyDispatchController | None = None,
    replay_seam: bool = True,
    reference_tariff: ResolvedTariff | None = None,
    record_priced_flows: bool = False,
    vehicle_config: VehicleConfig | None = None,
    grid_import_limit_w: float = math.inf,
    replacement_limit: tuple[int, str] | None = None,
    swap_plan: SwapPlan | None = None,
    storage_export: ExportSpec | None = None,
    battery_export: bool = False,
    site_limited: bool = False,
    boundaries: list[YearBoundary] | None = None,
    record_restart: bool = False,
    restart_from: tuple[RestartRecord, int] | None = None,
    only_first_year: bool = False,
    rows_only: bool = False,
    pv_only_years: PvOnlyYears | None = None,
    tariff_changes: Mapping[int, ResolvedTariff] | None = None,
) -> ProjectionRun:
    """Simulate ``years`` project years, carrying both stores from one to the next.

    App, Monte Carlo and the projected optimizer all run this loop.
    Direct callers may pass a ``vehicle_config`` with its own lifecycle
    and a ``ProjectionYear.vehicle_schedule`` on each year's calendar.
    On-board energy, origins and the last plug state carry independently of
    a stationary battery on both frame and aligned-summary paths.
    App runs these projections independently for the no-system household
    (R0), the reference household (R1) and the studied household (R2) of
    ADR 0005 V8.
    ``year_inputs(year_idx)`` supplies each year, and ``battery_config(soh)``
    builds the battery at the carried SOH. The rainflow residue is counted
    once, at the end of the last year. ``observe_jit_per_year`` records the
    Numba cache state of every year, as App reports it.

    ``replacement_limit``, a count and ``"keep"`` or ``"retire"``, caps the
    stationary swaps of the whole projection: once that many are made, the
    next crossing keeps or retires the pack with the reason ``"economic"``.
    :func:`run_projection` runs one projection per limit to decide
    replacement on economics (ADR 0003 E14); None caps nothing.

    ``boundaries``, one list for all of a decision's runs, saves the years
    those runs share. The run without a limit fills it, and a run with one
    starts at the year of the crossing it decides, since until then it is the
    run without a limit. Both runs need the same other arguments.

    ``swap_plan`` delays swaps to a health below the threshold and shares
    years between plans; see :class:`SwapPlan`.

    ``record_restart`` keeps a :class:`RestartRecord` on the run.
    ``restart_from``, a record and a project year counted from 1, takes the
    years before that one from the record and simulates the rest, from the
    record's state and not from ``initial_carry``. The result is bit for bit
    the full run's when no earlier year differs between the two:
    :func:`horizon_restart_year` gives the year for a longer horizon. The
    caller answers for the same other arguments. The first year's frame
    exists only when year 1 runs, and ``jit_cache_states`` cover the years
    simulated. The economic search, vehicles, daily controllers and year
    planners carry state the record does not hold, and are refused.

    ``only_first_year`` stops after year 1, which stays the first of
    ``years``: it gives the first year's frame that a restarted run lacks.

    ``rows_only`` leaves ``yearly_df`` empty and returns the rows as
    ``year_rows``, for a study that reads a few columns of many runs.
    ``pv_only_years``, one dict for all runs of one study, keeps what its
    PV-only years with a memoized conversion share; every run of the study
    needs the same battery configuration, tariffs and other arguments.

    The battery's ``allow_terminal_replacement`` is the project's policy for
    the final degradation period of its last year. Every earlier year runs a
    copy that allows it, because the next year inherits the pack a year-end
    replacement installs. Its ``replacement_min_remaining_years`` is measured
    to the end of the project: with a positive minimum each year runs a copy
    whose ``replacement_years_after_span`` is the number of years after it,
    so a swap is skipped when the project time left after its
    ``Replacement_Time_Years`` is below the minimum. A skipped swap keeps or
    retires the pack (``skipped_replacement_action``); a retired pack is
    carried switched off into every later year. The run's
    ``end_of_life_events`` lists every crossing of the end-of-life threshold,
    replaced or not, and a kept pack's retirement at zero health, on the project clock (:func:`end_of_life_record`).

    With a ``tariff``, resolved on the simulation calendar, each year row
    carries its import cost, export revenue, no-system import cost and fixed
    charge at year-1 prices, from the step energy times the step price. Every
    year replays the one calendar (ADR 0002 A2), and so do smart-charging
    ``instructions``, resolved on that calendar. ``record_period_energy``
    also keeps each year's priced energy by tariff period, which App.revalue
    re-prices from. ``record_priced_flows`` keeps each per-step year's
    priced flows step by step, with or without a tariff, which App.revalue
    prices on another schedule from when no tariff steered the dispatch.

    ``instructions`` is one set every year replays, a sequence of one set
    per project year, or a :data:`YearPlanner` (ADR 0002 A16). A planner is
    asked once as each per-step year begins, with a :class:`YearStart` that
    holds the state the year opens in, and returns that year's set. The run's
    ``year_instructions`` records the set each year dispatched on; a year without one is not in it.

    A private ``day_controller`` (ADR 0002 A11) decides each civil day of
    the ``tariff``'s calendar in place of static ``instructions``, on
    years with a battery. Its carry crosses the years beside the
    battery state, and the run's ``controller_instructions`` join the
    instructions each year executed. ``replay_seam`` says the next year
    replays the calendar, so a civil day cut by a year's end continues at
    the next year's head; a standalone ``[period]`` passes False.

    A ``reference_tariff``, resolved on the same calendar, prices the
    no-system household instead: each row's ``Baseline_Import_Cost`` is the
    year's load at its prices and ``Baseline_Fixed_Charge`` its fixed
    charge. It never touches the dispatch. Without one, the no-system
    household pays the system's own prices.

    A tariff or reference with an annual network credit (ADR 0002 A15) adds
    its household's eligible network charges and credit to each row. The
    system tariff's credit covers both households unless a reference prices
    the no-system one, which then has the reference's credit or none.

    ``tariff_changes``, by first project year counted from 1, are the tariffs
    the system pays later, resolved on the same calendar (ADR 0002 A21). The
    no-system household keeps ``reference_tariff``, or else ``tariff``, for
    the whole project. ``instructions`` for the new periods come as one set
    per year, with None for a year of greedy self-consumption.
    """
    if initial_carry is not None and initial_carry.vehicle is not None and vehicle_config is None:
        raise ValueError("a carried vehicle needs vehicle_config and a resolved schedule in each projection year")
    instructions_for_year = _instructions_by_year(instructions, years)
    if day_controller is not None:
        if instructions is not None:
            raise ValueError("pass either instructions or a daily controller, not both")
        if tariff is None:
            raise ValueError("a daily controller needs a resolved tariff")
        if not has_battery:
            raise ValueError("a daily controller needs a battery")
    hours_per_step = get_hours_per_step(freq)
    record_period_energy = record_period_energy and tariff is not None
    if record_restart or restart_from is not None:
        unsupported = {
            "economic replacement": boundaries is not None or replacement_limit is not None,
            "a vehicle": vehicle_config is not None,
            "a daily controller": day_controller is not None,
            "a year planner": callable(instructions),
            "recorded step flows": restart_from is not None and record_priced_flows,
        }
        if any(unsupported.values()):
            names = ", ".join(name for name, used in unsupported.items() if used)
            raise ValueError(f"a projection cannot be saved for a restart or restarted with {names}")
    baseline_flow = "Site_Baseline_Grid_Import" if site_limited else "Houseload"
    period_weights = _period_weights(tariff, baseline_flow) if record_period_energy and tariff is not None else {}
    storage_columns = tuple(
        name
        for name, enabled in (
            ("Battery_AC_Export", battery_export),
            ("Vehicle_AC_Export", vehicle_config is not None and vehicle_config.mode == "v2g"),
        )
        if enabled
    )
    weights = (
        {**_tariff_weights(tariff, storage_export, storage_columns, baseline_flow), **period_weights}
        if tariff is not None
        else None
    )
    if reference_tariff is not None:
        weights = {**(weights or {}), **_reference_weights(reference_tariff, baseline_flow)}
    # From a change on, the system pays the new tariff. The household without
    # the system keeps the reference, or else the first tariff.
    pricing = [(1, tariff, reference_tariff, weights)]
    if tariff_changes:
        if tariff is None or record_period_energy or record_priced_flows or record_restart or restart_from is not None:
            raise ValueError("tariff_changes need a tariff, and a run that is neither re-priced nor restarted")
        kept = reference_tariff or tariff
        # Year 1 too, so that every row states the money of both households.
        pricing = [(1, tariff, kept, {**(weights or {}), **_reference_weights(kept, baseline_flow)})]
        for from_year, later in sorted(tariff_changes.items()):
            later_weights = {
                **_tariff_weights(later, storage_export, storage_columns, baseline_flow),
                **_reference_weights(kept, baseline_flow),
            }
            pricing.append((from_year, later, kept, later_weights))
    carry = initial_carry or CarryState()
    rows: list[dict[str, Any]] = []
    period_rows: list[dict[str, float]] = []
    total_replacements = 0
    first_year_results_df: pd.DataFrame | None = None
    jit_cache_states: list[str] = []
    executed: list[DispatchInstructions] = []
    dispatched: list[DispatchInstructions] = []
    priced_flows: list[dict[str, np.ndarray]] = []
    end_of_life_events: list[dict[str, Any]] = []
    vehicle_events: list[dict[str, Any]] = []
    records: tuple[list[Any], ...] = (
        rows,
        period_rows,
        jit_cache_states,
        executed,
        dispatched,
        priced_flows,
        end_of_life_events,
        vehicle_events,
    )
    first_year = 0
    start: YearBoundary | None = None if swap_plan is None else swap_plan.start
    if boundaries and replacement_limit is not None:
        # The last year that starts with no more swaps than the limit is the
        # one whose crossing the limit decides.
        start = [boundary for boundary in boundaries if boundary.total_replacements <= replacement_limit[0]][-1]
    if start is not None:
        first_year, carry = start.year_idx, deepcopy(start.carry)
        total_replacements, first_year_results_df = start.total_replacements, start.first_year_results_df
        for record, saved in zip(records, start.records, strict=True):
            record.extend(saved)
        if swap_plan is not None:
            # The run before kept this pack at its threshold; this one swaps it later.
            end_of_life_events[:] = [event for event in end_of_life_events if event["reason"] != "economic"]
    states: list[CarryState] = []
    lowest_soh_pct: list[float | None] = []
    shared_alignment = _SharedAlignment()
    # Years that share one calendar object check it once.
    checked_calendar: pd.DatetimeIndex | None = None
    if restart_from is not None:
        saved_run, restart_year = restart_from
        if not 1 <= restart_year <= min(years, len(saved_run.states)):
            raise ValueError(
                f"cannot restart in year {restart_year}: the record holds {len(saved_run.states)} years "
                f"and the projection has {years}"
            )
        if (saved_run.period_energy is not None) != record_period_energy:
            raise ValueError("the record and the restarted projection must both keep the energy by tariff period")
        first_year = restart_year - 1
        carry = deepcopy(saved_run.states[first_year])
        states.extend(saved_run.states[:first_year])
        rows.extend(saved_run.rows[:first_year])
        lowest_soh_pct.extend(saved_run.lowest_soh_pct[:first_year])
        period_rows.extend((saved_run.period_energy or ())[:first_year])
        end_of_life_events.extend(event for event in saved_run.end_of_life_events if event["year"] < restart_year)
        total_replacements = sum(row["Replacements"] for row in rows)
        # Year planners are refused above, so every year before has its own set.
        earlier_sets = (instructions_for_year(year_idx) for year_idx in range(first_year))
        dispatched.extend(item for item in earlier_sets if isinstance(item, DispatchInstructions))

    flow_columns = (
        _flow_columns(vehicle=vehicle_config, storage_columns=storage_columns, site_limited=site_limited)
        if record_priced_flows
        else ()
    )
    for year_idx in range(first_year, 1 if only_first_year else years):
        _, year_tariff, year_reference, weights = [item for item in pricing if item[0] <= year_idx + 1][-1]
        if record_restart:
            # Copied, in case a year changes the state it starts from.
            states.append(deepcopy(carry))
        recorded = swap_plan.boundaries if swap_plan is not None else boundaries if replacement_limit is None else None
        if recorded is not None:
            # Copied, in case a year changes the state it starts from.
            saved_records = tuple(list(record) for record in records)
            recorded.append(
                YearBoundary(year_idx, deepcopy(carry), total_replacements, first_year_results_df, saved_records)
            )
        year = year_inputs(year_idx)
        started_retired = carry.battery_retired
        batt_cfg = battery_config(carry.soh_pct)
        if year_idx < years - 1 and not batt_cfg.allow_terminal_replacement:
            batt_cfg = replace(batt_cfg, allow_terminal_replacement=True)
        if batt_cfg.replacement_min_remaining_years > 0.0:
            batt_cfg = replace(batt_cfg, replacement_years_after_span=years - 1 - year_idx)
        if replacement_limit is not None:
            limit, limit_action = replacement_limit
            batt_cfg = replace(
                batt_cfg,
                replacement_limit=max(limit - total_replacements, 0),
                replacement_limit_action=limit_action,
            )
        if swap_plan is not None:
            batt_cfg = replace(batt_cfg, replacement_healths=swap_plan.healths[total_replacements:])
        year_set = instructions_for_year(year_idx)
        planner = None if year_set is None or isinstance(year_set, DispatchInstructions) else year_set
        static = year_set if isinstance(year_set, DispatchInstructions) else None
        common = {
            **carry.simulation_kwargs(),
            "battery_config": batt_cfg,
            "freq": freq,
            "degradation_engine": degradation_engine,
            "blast_model": blast_model,
            "return_degradation_state": True,
            "finalize_degradation": year_idx == years - 1,
            "execution_backend": execution_backend,
            "dispatch_instructions": static,
        }

        if (vehicle_config is None) != (year.vehicle_schedule is None):
            raise ValueError("each projection year needs vehicle_config and its resolved vehicle_schedule together")
        if vehicle_config is not None:
            common.update(
                vehicle_config=vehicle_config,
                vehicle_schedule=year.vehicle_schedule,
                vehicle_tariff=tariff,
                grid_import_limit_w=grid_import_limit_w,
                vehicle_allow_terminal_replacement=year_idx < years - 1 or vehicle_config.allow_terminal_replacement,
                vehicle_replacement_years_after_span=years - 1 - year_idx,
            )

        if observe_jit_per_year:
            # A multi-year run enters the kernel once per year, so the compile
            # is paid in year one and every later year should observe a warm
            # cache; aggregating over the years keeps the run-level claim
            # honest rather than reporting only the first.
            reset_jit_cache_observation(execution_backend)

        if year.aligned is not None:
            if planner is not None:
                raise ValueError("a year planner runs on per-step projection years, not aligned summaries")
            if record_priced_flows:
                raise ValueError("step flows are recorded on per-step projection years, not aligned summaries")
            if year.aligned.index is not checked_calendar:
                for priced in (tariff, reference_tariff):
                    if priced is not None:
                        _check_tariff_calendar(priced, year.aligned.index)
                checked_calendar = year.aligned.index
            if vehicle_config is not None:
                common["vehicle_temperature_series"] = year.vehicle_temperature_series
            if (
                pv_only_years is not None
                and year.aligned.pv_chain is not None
                and not has_battery
                and vehicle_config is None
                and not batt_cfg.has_site_limit
            ):
                outcome = _run_pv_only_year(year.aligned, common, carry, pv_only_years, weights=weights)
            else:
                outcome = _run_summary_year(
                    year.aligned,
                    common,
                    carry,
                    has_battery=has_battery,
                    weights=weights,
                    controller=None
                    if day_controller is None
                    else _controller_kwargs(day_controller, tariff, carry, year_idx, replay_seam),
                )
        else:
            if year.pv_dc is None or year.houseload is None:
                raise ValueError("a projection year needs aligned inputs, or pv_dc and houseload")
            # The simulation runs on this range (align_simulation_inputs).
            # Checked first, so a year off the tariff's calendar fails here
            # rather than on the instructions' step count.
            for priced in (tariff, reference_tariff):
                if priced is not None:
                    _check_tariff_calendar(priced, pd.date_range(year.pv_dc.index[0], year.pv_dc.index[-1], freq=freq))
            outcome = _run_frame_year(
                year,
                year_idx,
                common,
                carry,
                has_battery=has_battery,
                weights=weights,
                planner=planner,
                day_controller=day_controller,
                tariff=tariff,
                replay_seam=replay_seam,
                # Only the project's first year keeps its frame, not the first
                # one a restarted run simulates; later years are reduced from
                # the core's arrays.
                keep_frame=year_idx == 0,
                flow_columns=flow_columns,
                shared=shared_alignment,
            )
            if first_year_results_df is None:
                first_year_results_df = outcome.results_df
                if (
                    first_year_results_df is not None
                    and "Site_Baseline_Grid_Import" in first_year_results_df
                    and not batt_cfg.has_site_limit
                ):
                    # The dispatch writes this row only under a site limit. Without one, the grid serves the whole load.
                    first_year_results_df["Site_Baseline_Grid_Import"] = first_year_results_df["Houseload"].to_numpy(
                        copy=True
                    )
            if record_priced_flows:
                assert outcome.step_columns is not None
                priced_flows.append(
                    _step_flows(outcome.step_columns, priced_flows[-1] if priced_flows else {}, flow_columns)
                )
        # The per-step columns are done with: the next year may write over their memory.
        outcome = replace(outcome, step_columns=None)
        carry = outcome.carry
        dispatched.extend(outcome.planned)
        if outcome.executed is not None:
            executed.append(outcome.executed)
        if static is not None:
            dispatched.append(static)

        if observe_jit_per_year:
            state_name = observed_jit_cache_state(execution_backend)
            if state_name is not None:
                jit_cache_states.append(state_name)

        total_replacements += outcome.n_replacements
        lowest_soh_pct.append(outcome.lowest_soh_pct)
        if swap_plan is not None:
            swap_plan.lowest_soh_pct.append(outcome.lowest_soh_pct)
        span_events = outcome.span_events
        end_of_life_events.extend(end_of_life_record(event, year_idx, outcome.n_steps) for event in span_events)
        # The battery serves through the step that retires it, and not at all
        # in a year that starts retired.
        retiring = retiring_step(span_events)
        if started_retired:
            in_service_steps, in_service_t_cell_sum = 0, None
        elif retiring is None:
            in_service_steps, in_service_t_cell_sum = outcome.n_steps, outcome.sums_w["T_cell"]
        else:
            in_service_steps, in_service_t_cell_sum = retiring + 1, outcome.retiring_t_cell_sum
        if retiring is not None:
            carry = replace(carry, battery_retired=True)
        rows.append(
            build_year_row(
                year_idx,
                outcome.sums_w,
                hours_per_step,
                carry,
                has_battery=has_battery,
                n_replacements=outcome.n_replacements,
                replaced_capacity_wh=outcome.replaced_wh,
                replacement_steps=outcome.replacement_steps,
                n_steps=outcome.n_steps,
                pv_degradation_factor=year.pv_degradation_factor,
                annual_fec=outcome.annual_fec,
                in_service_steps=in_service_steps,
                in_service_t_cell_sum=in_service_t_cell_sum,
                extra=year.extra,
                site_limited=site_limited,
                money=_year_money(
                    year_tariff,
                    year_reference,
                    outcome.weighted_w,
                    hours_per_step,
                    outcome.n_steps,
                    _billed_days(year.extra),
                ),
            )
        )
        if vehicle_config is not None:
            assert carry.vehicle is not None
            vehicle_events.extend(
                end_of_life_record(event, year_idx, outcome.n_steps) for event in outcome.vehicle_events
            )
            rows[-1].update(
                vehicle_year_fields(
                    outcome.sums_w,
                    hours_per_step,
                    carry.vehicle,
                    outcome.vehicle_events,
                    outcome.vehicle_short_departures,
                    outcome.n_steps,
                    year_idx,
                    vehicle_config,
                )
            )
            vehicle_pv = _step_total(outcome.sums_w["PV_Origin_Vehicle_AC_To_Load"], hours_per_step)
            rows[-1]["Self_Consumption_kWh"] += vehicle_pv
            rows[-1]["PV_Production_kWh"] += vehicle_pv
        if storage_columns:
            row = rows[-1]
            row["PV_Export_kWh"] = row["Export_kWh"]
            if vehicle_config is not None and vehicle_config.mode == "v2g":
                row["Vehicle_Export_kWh"] = row["Vehicle_AC_Export_kWh"]
                row["Export_kWh"] += row["Vehicle_Export_kWh"]
                row["PV_Production_kWh"] += row["PV_Origin_Vehicle_AC_Export_kWh"]
            if battery_export:
                for name, flow in (
                    ("Battery_Export_kWh", "Battery_AC_Export"),
                    ("PV_Origin_Battery_AC_Export_kWh", "PV_Origin_Battery_AC_Export"),
                    ("Grid_Origin_Battery_AC_Export_kWh", "Grid_Origin_Battery_AC_Export"),
                ):
                    row[name] = _step_total(outcome.sums_w[flow], hours_per_step)
                row["Export_kWh"] += row["Battery_Export_kWh"]
                row["PV_Production_kWh"] += row["PV_Origin_Battery_AC_Export_kWh"]
        if record_period_energy:
            period_rows.append({name: _step_total(outcome.weighted_w[name], hours_per_step) for name in period_weights})

    if not rows:
        raise RuntimeError("projection_years must be at least 1")
    if tariff_changes:
        # A year whose tariff has no network credit has a credit of zero beside the years that have one.
        for column in SYSTEM_NETWORK_CREDIT_COLUMNS:
            if any(column in row for row in rows):
                for row in rows:
                    row.setdefault(column, 0.0)
    return ProjectionRun(
        yearly_df=pd.DataFrame() if rows_only else pd.DataFrame(rows),
        year_rows=tuple(rows) if rows_only else (),
        carry=carry,
        total_replacements=total_replacements,
        first_year_results_df=first_year_results_df,
        jit_cache_states=jit_cache_states,
        period_energy=pd.DataFrame(period_rows) if record_period_energy else None,
        controller_instructions=concatenate_instructions(executed),
        year_instructions=tuple(dispatched) if instructions is not None else None,
        priced_flows=tuple(priced_flows) if record_priced_flows else None,
        end_of_life_events=tuple(end_of_life_events),
        vehicle_end_of_life_events=tuple(vehicle_events),
        restart_record=RestartRecord(
            states=tuple(states),
            rows=tuple(rows),
            lowest_soh_pct=tuple(lowest_soh_pct),
            end_of_life_events=tuple(end_of_life_events),
            period_energy=tuple(period_rows) if record_period_energy else None,
        )
        if record_restart
        else None,
    )


def used_pack_carry(pack: UsedPack | None) -> CarryState | None:
    """The state year one starts from: the pack's age and health, with no energy or project history.

    None for a new pack. Warns once about what a BLAST pack's past did outside its model's range.
    """
    if pack is None:
        return None
    warn_about_past(pack)
    # Copied: every project with this pack shares the computed state.
    return CarryState(soh_pct=pack.soh * 100.0, degradation_state=deepcopy(pack.degradation_state))


def run_projection(
    cfg: dict[str, Any],
    resolved: ResolvedAppConfig,
    years: int,
    year_inputs: Callable[[int], ProjectionYear],
    *,
    has_battery: bool,
    execution_backend: str,
    observe_jit_per_year: bool = False,
    tariff: ResolvedTariff | None = None,
    instructions: YearInstructions | None = None,
    record_period_energy: bool = False,
    day_controller: DailyDispatchController | None = None,
    replay_seam: bool = True,
    reference_tariff: ResolvedTariff | None = None,
    record_priced_flows: bool = False,
    vehicle_config: VehicleConfig | None = None,
    grid_import_limit_w: float = math.inf,
    record_restart: bool = False,
    restart_from: tuple[RestartRecord, bool] | None = None,
    only_first_year: bool = False,
    rows_only: bool = False,
    pv_only_years: PvOnlyYears | None = None,
    tariff_changes: Mapping[int, ResolvedTariff] | None = None,
) -> ProjectionRun:
    """Run :func:`project_years` for an App configuration.

    The battery, the degradation engine and the resolution come from the
    configuration; App and Monte Carlo call this. With
    ``battery_replacement_decision = "economic"`` and a battery, each
    end-of-life swap is decided on NPV (:func:`decide_replacements`).

    ``restart_from`` is the record of an earlier run and whether the
    end-of-life rule is new; only the years that :func:`restart_year` names run.
    """
    restart = None
    if restart_from is not None:
        saved, new_end_of_life_rule = restart_from
        year = restart_year(
            saved,
            min_remaining_years=cfg["battery_replacement_min_remaining_years"],
            eol_percentage=cfg["battery_eol_percentage"],
            lifetime_years=age_limit(cfg.get("battery_lifetime_years")),
            new_end_of_life_rule=new_end_of_life_rule,
        )
        restart = (saved, year)

    def battery_config(soh_pct: float) -> BatteryConfig:
        if has_battery:
            return build_battery_config(cfg, resolved, initial_soh=soh_pct)
        return build_pv_only_battery_config(cfg, resolved)

    initial_carry = used_pack_carry(starting_pack(cfg)) if has_battery else None
    economic = has_battery and cfg.get("battery_replacement_decision", "threshold") == "economic"
    # Every economic branch runs the years the threshold run drew: Monte
    # Carlo samples a year each time it is asked for one.
    inputs = functools.cache(year_inputs) if economic else year_inputs
    boundaries: list[YearBoundary] | None = [] if economic else None

    def run(replacement_limit: tuple[int, str] | None, swap_plan: SwapPlan | None = None) -> ProjectionRun:
        return project_years(
            years,
            inputs,
            battery_config=battery_config,
            freq=cfg["resolution"],
            has_battery=has_battery,
            execution_backend=execution_backend,
            degradation_engine=str(cfg.get("degradation_engine", "native")).strip().lower(),
            blast_model=cfg.get("blast_model"),
            observe_jit_per_year=observe_jit_per_year,
            tariff=tariff,
            instructions=instructions,
            record_period_energy=record_period_energy,
            day_controller=day_controller,
            replay_seam=replay_seam,
            reference_tariff=reference_tariff,
            record_priced_flows=record_priced_flows,
            vehicle_config=vehicle_config,
            grid_import_limit_w=grid_import_limit_w,
            replacement_limit=replacement_limit,
            swap_plan=swap_plan,
            boundaries=boundaries if swap_plan is None else None,
            record_restart=record_restart,
            restart_from=restart,
            only_first_year=only_first_year,
            rows_only=rows_only,
            pv_only_years=pv_only_years,
            tariff_changes=tariff_changes,
            initial_carry=initial_carry,
            storage_export=resolved.export,
            site_limited=resolved.export is not None and resolved.export.has_site_limit,
            battery_export=bool(
                has_battery and resolved.smart_charging is not None and resolved.smart_charging.export_periods
            ),
        )

    if economic:
        objective = npv_objective(cfg, resolved)
        delay_to = cfg.get("battery_replacement_delay_to")
        if delay_to is not None:
            healths = swap_healths(cfg["battery_eol_percentage"], delay_to)
            return decide_delayed_replacements(
                run, lambda projection: projection_npv(cfg, resolved, projection), healths, objective=objective
            )
        return decide_replacements(
            run, lambda projection: projection_npv(cfg, resolved, projection), objective=objective
        )
    return run(None)


# The alternatives to a new pack at an end-of-life crossing (ADR 0003 E14).
_ECONOMIC_ALTERNATIVES = ("keep", "retire")


def decide_replacements(
    run: Callable[[tuple[int, str] | None], ProjectionRun],
    npv: Callable[[ProjectionRun], float],
    *,
    objective: str = "npv",
) -> ProjectionRun:
    """The projection whose end-of-life swaps maximise the NPV, with its decision record (ADR 0003 E14).

    ``run(limit)`` runs the projection with :func:`project_years`'s
    ``replacement_limit`` and ``npv`` prices one. The threshold rule's run
    comes first; when it makes ``n`` swaps, the crossings are decided by
    running each policy that makes the first ``k < n`` swaps and then keeps
    or retires the pack at crossing ``k + 1``. Keeping or retiring ends the
    pack's crossings, so these ``2n`` policies and the threshold run are
    every sequence of decisions the crossings allow, and the best of them is
    what deciding each crossing by the best continuation of each choice
    (backward induction) reaches. A tie keeps the threshold run, then the
    policy with more swaps, then keep before retire.

    Every branch covers the full horizon with the same inputs, dispatch,
    tariff and degradation model, and is priced by the same valuation,
    terminal value included; the decision therefore looks ahead with
    perfect information over the simulated years. Crossings that a guard
    (``battery_replacement_min_remaining_years``,
    ``battery_allow_terminal_replacement``) skips stay skipped and are not
    decided.

    The chosen run's ``end_of_life_events`` carry a ``decision`` on each
    decided crossing: what was chosen and the NPV of each alternative,
    replacing valued at the best continuation after the swap.
    """
    threshold = run(None)
    swaps = threshold.total_replacements
    limits: list[tuple[int, str] | None] = [None]
    limits += [(count, action) for count in range(swaps - 1, -1, -1) for action in _ECONOMIC_ALTERNATIVES]
    # Each branch is priced as it finishes; only the best run so far is kept.
    values = [float(npv(threshold))]
    jit_cache_states = list(threshold.jit_cache_states)
    best, chosen = 0, threshold
    for index, limit in enumerate(limits[1:], start=1):
        projection = run(limit)
        values.append(float(npv(projection)))
        jit_cache_states += projection.jit_cache_states
        # Strictly greater, so a tie keeps the earlier branch.
        if values[index] > values[best]:
            best, chosen = index, projection
    chosen_limit = limits[best]
    chosen_swaps = swaps if chosen_limit is None else chosen_limit[0]

    def npv_after(swaps_made: int, action: str | None) -> float:
        # The value of a branch: the threshold run is the only one with every swap.
        if action is None:
            return max(
                value for limit, value in zip(limits, values, strict=True) if limit is None or limit[0] >= swaps_made
            )
        return values[limits.index((swaps_made, action))]

    events = [dict(event) for event in chosen.end_of_life_events]
    crossing = 0
    for event in events:
        decided = event["action"] == "replaced" or event["reason"] == "economic"
        if not decided or crossing >= swaps:
            continue
        crossing += 1
        event["decision"] = {
            "basis": "economic",
            "crossing": crossing,
            "chosen": "replace" if event["action"] == "replaced" else _ACTION_ALTERNATIVE[event["action"]],
            "npv": {
                "replace": npv_after(crossing, None),
                **{action: npv_after(crossing - 1, action) for action in _ECONOMIC_ALTERNATIVES},
            },
        }
    record = {
        "mode": "economic",
        "objective": objective,
        "look_ahead": "perfect_information",
        "threshold_replacements": swaps,
        "chosen": {
            "replacements": chosen_swaps,
            "then": None if chosen_limit is None else chosen_limit[1],
            "npv": values[best],
        },
        "threshold_npv": values[0],
        "branches": [
            {
                "replacements": swaps if limit is None else limit[0],
                "then": None if limit is None else limit[1],
                "npv": value,
            }
            for limit, value in zip(limits, values, strict=True)
        ],
        # Projections run beside the threshold run, each from the year of its crossing.
        "extra_projections": len(limits) - 1,
    }
    return replace(
        chosen,
        end_of_life_events=tuple(events),
        # Every projection's cache observations, so a compile paid in the
        # first is still reported.
        jit_cache_states=jit_cache_states,
        replacement_decision=record,
    )


_ACTION_ALTERNATIVE = {"kept": "keep", "retired": "retire"}

# The step in health between the swaps that a delayed replacement compares (ADR 0003 E18).
SWAP_HEALTH_STEP = 0.05
# The projections one such decision may run.
MAX_SWAP_PROJECTIONS = 1000


def swap_healths(eol_percentage: float, delay_to: float) -> tuple[float, ...]:
    """The healths a swap is tried at: the threshold, every 0.05 below it, and ``delay_to``."""
    steps = max(1, math.ceil(round((eol_percentage - delay_to) / SWAP_HEALTH_STEP, 9)))
    return (
        *(round(eol_percentage - i * SWAP_HEALTH_STEP, 10) if i else eol_percentage for i in range(steps)),
        delay_to,
    )


def decide_delayed_replacements(
    run: Callable[[tuple[int, str] | None, SwapPlan], ProjectionRun],
    npv: Callable[[ProjectionRun], float],
    healths: Sequence[float],
    *,
    objective: str = "npv",
) -> ProjectionRun:
    """:func:`decide_replacements` with swaps that may also wait for a lower health (ADR 0003 E18).

    ``healths`` is :func:`swap_healths`. At each crossing of the first of
    them the pack is kept, retired, or swapped at one of ``healths``, and the
    next pack is decided in the same way. Every sequence of these decisions
    is simulated, each from the year in which it leaves the run before it.
    A swap that the horizon or a guard does not allow is no alternative, and
    two healths reached in the same step are one swap. A
    tie keeps the threshold run, then the plan with more swaps, then the
    earlier swaps, then keep before retire.

    A delayed swap has two events: the crossing, with the action
    ``"deferred"`` and the decision, and the swap itself.
    """
    threshold = healths[0]
    values: dict[tuple[tuple[float, ...], str | None], float] = {}
    crossings: dict[tuple[float, ...], dict[str, Any]] = {}
    jit_cache_states: list[str] = []
    best: tuple[tuple[Any, ...], tuple[tuple[float, ...], str | None], ProjectionRun] | None = None
    projections = 0

    def simulate(plan: SwapPlan, action: str) -> ProjectionRun:
        nonlocal projections
        if projections == MAX_SWAP_PROJECTIONS:
            raise ValueError(
                f"a delayed replacement has more than {MAX_SWAP_PROJECTIONS} projections to compare: the battery is "
                "replaced too often for the healths tried. Raise the health the delay stops at, or lower the "
                "end-of-life threshold"
            )
        projections += 1
        projection = run((len(plan.healths), action), plan)
        jit_cache_states.extend(projection.jit_cache_states)
        return projection

    def price(plan: tuple[float, ...], then: str | None, projection: ProjectionRun) -> None:
        nonlocal best
        value = values[plan, then] = float(npv(projection))
        at_threshold = then is None and all(health == threshold for health in plan)
        rank = (value, at_threshold, len(plan), plan, then != "retire")
        if best is None or rank > best[0]:
            best = (rank, (plan, then), projection)

    def explore(plan: tuple[float, ...], start: YearBoundary | None, sibling: float | None = None) -> float | None:
        """Price every sequence that begins with the swaps of ``plan``, and return the time of its last swap.

        None if it cannot make them. ``sibling`` is the time of the swap at
        the health tried before: the same time is the same sequences again.
        """
        years = SwapPlan(plan, start)
        kept = simulate(years, "keep")
        if kept.total_replacements < len(plan):
            return None
        swapped = max(
            (event["time_years"] for event in kept.end_of_life_events if event["action"] == "replaced"), default=0.0
        )
        if swapped == sibling:
            return swapped
        last = _after_last_swap(kept.end_of_life_events)
        crossing = next((event for event in last if event["reason"] == "economic"), None)
        price(plan, None if crossing is None else "keep", kept)
        if crossing is None:
            return swapped
        crossings[plan] = dict(crossing)
        at_crossing = next(year for year in years.boundaries if year.year_idx + 1 == crossing["year"])
        price(plan, "retire", simulate(SwapPlan(plan, at_crossing), "retire"))
        before: float | None = None
        for health in healths:
            year = years.start_at(health, crossing["year"])
            before = None if year is None else explore((*plan, health), year, before)
            if before is None:
                # A lower health comes later still.
                break
        return swapped

    explore((), None)
    assert best is not None
    _, (plan, then), chosen = best
    threshold_plan = max(
        (key for key in values if key[1] is None and all(health == threshold for health in key[0])),
        key=lambda key: len(key[0]),
    )

    def best_of(prefix: tuple[float, ...], delayed: bool) -> float | None:
        found = [
            value
            for (swaps, _), value in values.items()
            if len(swaps) > len(prefix)
            and swaps[: len(prefix)] == prefix
            and (swaps[len(prefix)] < threshold) == delayed
        ]
        return max(found) if found else None

    def decision(number: int, choice: str) -> dict[str, Any]:
        prefix = plan[:number]
        npvs = {
            "replace": best_of(prefix, False),
            "defer": best_of(prefix, True),
            "keep": values[prefix, "keep"],
            "retire": values[prefix, "retire"],
        }
        return {
            "basis": "economic",
            "crossing": number + 1,
            "chosen": choice,
            **({"replace_at_health": plan[number]} if choice == "defer" else {}),
            "npv": {name: value for name, value in npvs.items() if value is not None},
        }

    swaps = [dict(event) for event in chosen.end_of_life_events if event["action"] == "replaced"]
    events: list[dict[str, Any]] = []
    for number, (health, swap) in enumerate(zip(plan, swaps, strict=True)):
        if health < threshold:
            deferred = {**crossings[plan[:number]], "action": "deferred"}
            events += [{**deferred, "decision": decision(number, "defer")}, swap]
        else:
            events.append({**swap, "decision": decision(number, "replace")})
    for event in _after_last_swap(chosen.end_of_life_events):
        decided = event["reason"] == "economic"
        events.append({**event, "decision": decision(len(plan), cast(str, then))} if decided else dict(event))

    def branch(key: tuple[tuple[float, ...], str | None]) -> dict[str, Any]:
        return {"replacements": len(key[0]), "replaced_at_health": list(key[0]), "then": key[1], "npv": values[key]}

    record = {
        "mode": "economic",
        "objective": objective,
        "look_ahead": "perfect_information",
        "healths": list(healths),
        "threshold_replacements": len(threshold_plan[0]),
        "chosen": branch((plan, then)),
        "threshold_npv": values[threshold_plan],
        "branches": [branch(key) for key in values],
        "extra_projections": projections - 1,
    }
    return replace(
        chosen,
        end_of_life_events=tuple(events),
        jit_cache_states=jit_cache_states,
        replacement_decision=record,
    )


def _after_last_swap(events: Sequence[dict[str, Any]]) -> Sequence[dict[str, Any]]:
    """The events of the last pack installed."""
    swaps = [position for position, event in enumerate(events) if event["action"] == "replaced"]
    return events[swaps[-1] + 1 :] if swaps else events


def npv_objective(cfg: dict[str, Any], resolved: ResolvedAppConfig) -> str:
    """Which NPV :func:`projection_npv` returns: with the terminal health credit, or without."""
    if _terminal_credit_on(cfg, resolved):
        return "npv_with_terminal_health_credit"
    return "npv"


def _terminal_credit_on(cfg: dict[str, Any], resolved: ResolvedAppConfig) -> bool:
    return (cfg.get("terminal_value") or {}).get(
        "basis", "none"
    ) == "battery_health_fraction" and resolved.period is None


def projection_npv(cfg: dict[str, Any], resolved: ResolvedAppConfig, run: ProjectionRun) -> float:
    """The NPV a projection is reported with: with a terminal health credit, the adjusted NPV."""
    if run.year_rows:
        rows_value = value_year_rows_only(cfg, resolved, run)
        if rows_value is not None:
            credit = rows_value.terminal_health
            return float(rows_value.money.savings_npv[-1]) if credit is None else float(credit.adjusted_npv)
        run = run.with_frame()
    value = value_projection(cfg, resolved, run)
    if value.terminal_health is not None:
        return float(value.terminal_health.adjusted_npv)
    return float(value.cost_projection.attrs["final_npv_savings"])


@dataclass(frozen=True)
class ProjectionValue:
    """A priced projection: the cost dict, the priced year rows, the cost projection, and LCOE.

    ``total_replacement_cost`` is the replacements at t = 0 prices.
    """

    costs: dict[str, float]
    yearly_df: pd.DataFrame
    cost_projection: pd.DataFrame
    lcoe: float
    total_replacement_cost: float
    terminal_health: TerminalHealthCredit | None = None


def effective_reference_escalation(resolved: ResolvedAppConfig) -> float:
    """The escalation of a run's no-system reference tariff: its own, else the system's import escalation."""
    if resolved.reference_tariff is not None and resolved.reference_tariff.import_price_escalation is not None:
        return float(resolved.reference_tariff.import_price_escalation)
    return projection_rates_record(resolved.cfg)["import_price_escalation"]


def tariff_records(
    resolved: ResolvedAppConfig,
    tariff: ResolvedTariff | None,
    reference_tariff: ResolvedTariff | None,
    *,
    calendar_year: int,
) -> dict[str, dict[str, Any]]:
    """The provenance records of a run's tariff and no-system reference tariff, keyed as App and Monte Carlo report them.

    Each is left out when the run has none.
    """
    records = {}
    if tariff is not None:
        records["tariff"] = tariff_provenance(tariff, calendar_year=calendar_year)
        if resolved.export is not None and resolved.export.prices:
            # [export].prices, the price of export from storage (ADR 0010 G3), beside the tariff's own.
            records["tariff"]["storage_export_prices"] = resolved.export.record()["prices"]
    if reference_tariff is not None:
        records["reference_tariff"] = reference_tariff_provenance(
            reference_tariff,
            calendar_year=calendar_year,
            import_price_escalation=effective_reference_escalation(resolved),
        )
    return records


def _valuation_arguments(cfg: dict[str, Any], resolved: ResolvedAppConfig) -> dict[str, Any]:
    """The rates, inverter lifetimes and emissions a run's year rows are valued with."""
    return {
        "inflation_rate": cfg["inflation_rate"],
        "sell_price_inflation": cfg["sell_price_inflation"],
        "export_tax": configured_export_tax(cfg),
        # Absent from a hand-built cfg: then the escalators inherit inflation.
        "import_price_escalation": cfg.get("import_price_escalation"),
        "om_escalation": cfg.get("om_escalation"),
        "replacement_cost_learning": cfg.get("replacement_cost_learning", 0.0),
        **inverter_lifetime_arguments(cfg, resolved.electrical),
        "discount_rate": cfg["discount_rate"],
        "emissions_params": resolved.emissions_params,
        "baseline_import_price_escalation": (
            resolved.reference_tariff.import_price_escalation if resolved.reference_tariff is not None else None
        ),
    }


def _terminal_health(
    cfg: dict[str, Any], resolved: ResolvedAppConfig, run: ProjectionRun, years: int, npv_savings: float
) -> TerminalHealthCredit | None:
    """The terminal health credit of a run, None when the configuration asks for none."""
    if not _terminal_credit_on(cfg, resolved):
        return None
    replacement_soh = cfg.get("battery_replacement_soh", 1.0)
    return terminal_health_credit(
        final_soh_fraction=run.carry.soh_pct / 100 if config_has_battery(cfg) else None,
        threshold=cfg["battery_eol_percentage"],
        replacement_health=replacement_soh,
        # The terminal credit values the pack alone at battery_cost_per_kwh,
        # whatever battery_replacement_cost prices a replacement at; no
        # inverter is credited (ADR 0004 C9 amends ADR 0003 E10). A used
        # pack has no price per kWh, so its replacement cost stands.
        replacement_cost_each=replacement_event_cost(
            cfg["battery_kwh"],
            resolved.cost_params.battery_cost_per_kwh,
            None if replacement_soh == 1 else cfg["battery_replacement_cost"],
        ),
        inflation_rate=cfg["inflation_rate"],
        replacement_cost_learning=cfg.get("replacement_cost_learning", 0.0),
        discount_rate=cfg["discount_rate"],
        horizon_years=years,
        npv_savings=npv_savings,
        enable_replacement=cfg.get("battery_enable_replacement", True),
        allow_terminal_replacement=cfg.get("battery_allow_terminal_replacement", True),
        replacement_min_remaining_years=cfg.get("battery_replacement_min_remaining_years", 0.0),
        skipped_replacement_action=cfg.get("battery_skipped_replacement_action", "keep"),
    )


@dataclass(frozen=True)
class RowValue:
    """A ``rows_only`` run's money, and its terminal health credit if the configuration asks for one."""

    money: ProjectedMoney
    terminal_health: TerminalHealthCredit | None


def value_year_rows_only(
    cfg: dict[str, Any],
    resolved: ResolvedAppConfig,
    run: ProjectionRun,
    price_factors: PriceFactors | None = None,
    cost_factors: CostFactors | None = None,
) -> RowValue | None:
    """The figures :func:`value_projection` gives for a ``rows_only`` run, or None when only the frames can."""
    costs = build_costs_dict(cfg, resolved)
    if cost_factors is not None:
        costs = cost_factors.apply(costs)
    money = projected_money(run.year_rows, costs, **_valuation_arguments(cfg, resolved), price_factors=price_factors)
    if money is None:
        return None
    npv_savings = float(money.savings_npv[-1])
    return RowValue(money, _terminal_health(cfg, resolved, run, len(run.year_rows), npv_savings))


def value_projection(
    cfg: dict[str, Any],
    resolved: ResolvedAppConfig,
    run: ProjectionRun,
    price_factors: PriceFactors | None = None,
    cost_factors: CostFactors | None = None,
) -> ProjectionValue:
    """Price a projection from its year rows; App and Monte Carlo value their runs the same way.

    The rows gain the year-1-price money columns (ADR 0003 E7) before the
    projection escalates and discounts them.
    """
    costs = build_costs_dict(cfg, resolved)
    if cost_factors is not None:
        costs = cost_factors.apply(costs)
    yearly_df = price_year_rows(run.yearly_df, costs)
    cost_projection = cost_analysis_projection(
        yearly_summary_df=yearly_df,
        costs=costs,
        num_years=len(yearly_df),
        currency=resolved.currency,
        **_valuation_arguments(cfg, resolved),
        price_factors=price_factors,
    )
    terminal = _terminal_health(cfg, resolved, run, len(yearly_df), float(cost_projection.attrs["final_npv_savings"]))
    return ProjectionValue(
        costs=costs,
        yearly_df=yearly_df,
        cost_projection=cost_projection,
        lcoe=cost_projection.attrs["lcoe_per_kwh"],
        total_replacement_cost=cost_projection.attrs["total_replacement_cost"],
        terminal_health=terminal,
    )

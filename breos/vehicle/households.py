"""App's three physical households, retained independently of their valuation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Sequence, cast

import numpy as np
import pandas as pd

from breos.app_config import ResolvedAppConfig, build_costs_dict
from breos.battery import BatteryConfig
from breos.economics import add_co2_projection, price_year_rows, projection_rates_record
from breos.projection import (
    BASELINE_NETWORK_CREDIT_COLUMNS,
    SYSTEM_NETWORK_CREDIT_COLUMNS,
    ProjectionRun,
    ProjectionValue,
    ProjectionYear,
    effective_reference_escalation,
    price_tariff_year_rows_by_step,
    project_years,
    value_projection,
)
from breos.tariffs import ExportSpec, ResolvedTariff, TariffSpec
from breos.vehicle import AwayChargingConfig, VehicleConfig, VehicleSchedule
from breos.vehicle.economics import vehicle_pack_value, vehicle_wear
from breos.vehicle.export import vehicle_export_record
from breos.vehicle.results import VEHICLE_ENERGY_FIELDS, VEHICLE_EXPORT_FIELDS, vehicle_year_record


def household_configs(study: VehicleConfig) -> dict[str, VehicleConfig]:
    """Only controls and charger premium differ; trips, pack and policy agree."""

    def with_mode(mode: str) -> VehicleConfig:
        return replace(
            study,
            mode=mode,
            reference_mode="none",
            charger_cost=0.0,
            v2h_min_soc=study.v2h_min_soc if mode == "v2h" else None,
            charge_periods=study.charge_periods if mode != "uncontrolled" else (),
            discharge_periods=study.discharge_periods if mode == "v2h" else (),
            # Only the study can export (ADR 0010 G7): a reference is never "v2g".
            export_periods=(),
            v2g_min_soc=None,
            v2g_cost=None,
        )

    configs = {"R0": with_mode("uncontrolled"), "R2": study}
    if study.reference_mode != "none":
        configs["R1"] = with_mode(str(study.reference_mode))
    return configs


@dataclass(frozen=True)
class VehicleHouseholds:
    runs: dict[str, ProjectionRun]
    schedule: VehicleSchedule


# The keys only a "v2g" vehicle sets; any other vehicle's record leaves them out.
_V2G_KEYS = ("export_periods", "v2g_min_soc", "v2g_cost")


def vehicle_provenance(
    config: VehicleConfig,
    schedule: VehicleSchedule,
    *,
    tariff: TariffSpec | None = None,
    export: ExportSpec | None = None,
) -> dict[str, Any]:
    """The physical household definitions shared by App and Monte Carlo.

    A "v2g" vehicle also records its export screen (ADR 0010 G4): the round
    trip, the margin table, and the cap at the departure target without
    charge_periods.
    """
    configs = household_configs(config)
    record = asdict(config)
    if config.mode != "v2g":
        for key in _V2G_KEYS:
            del record[key]
    export_record = vehicle_export_record(config, tariff, export)
    return {
        "config": record,
        **({"export": export_record} if export_record is not None else {}),
        "schedule_hash": schedule.schedule_hash(),
        "rounding": {"departure": "floor", "arrival": "ceil", "timezone": "configured civil time"},
        "households": {
            key: {"system": "none" if key == "R0" else "configured", "mode": configs[key].mode} for key in configs
        },
    }


def run_vehicle_baseline(
    years: int,
    year_inputs: Callable[[int], ProjectionYear],
    config: VehicleConfig,
    *,
    freq: str,
    execution_backend: str,
    grid_import_limit_w: float,
    site_import_limit_w: float = float("inf"),
) -> ProjectionRun:
    """The no-system household (R0, ADR 0005 V8) has no PV equipment, inverter draw or stationary storage."""

    def baseline_inputs(year_idx: int) -> ProjectionYear:
        year = year_inputs(year_idx)
        assert year.pv_dc is not None
        return replace(
            year,
            pv_dc=year.pv_dc * 0.0,
            inverter_units=None,
            inverter_curve_row=None,
            inverter_ac_derate=None,
            pv_degradation_factor=1.0,
        )

    return project_years(
        years,
        baseline_inputs,
        battery_config=lambda _: BatteryConfig(nominal_energy_wh=0.0, site_import_limit_w=site_import_limit_w),
        freq=freq,
        has_battery=False,
        execution_backend=execution_backend,
        vehicle_config=config,
        grid_import_limit_w=grid_import_limit_w,
        record_priced_flows=True,
        site_limited=np.isfinite(site_import_limit_w),
    )


# The year-row columns a tariff fills; without one, economics prices the
# energy at the flat rates instead.
TARIFF_MONEY_COLUMNS = (
    "Import_Cost",
    "Export_Revenue",
    "Baseline_Import_Cost",
    "Grid_Charge_Cost",
    "Fixed_Charge",
    *SYSTEM_NETWORK_CREDIT_COLUMNS,
    *BASELINE_NETWORK_CREDIT_COLUMNS,
)
# The year-row columns a reference tariff fills; without one, they follow the
# system's prices.
REFERENCE_MONEY_COLUMNS = ("Baseline_Import_Cost", "Baseline_Fixed_Charge", *BASELINE_NETWORK_CREDIT_COLUMNS)


def _price_run(
    run: ProjectionRun,
    tariff: ResolvedTariff | None,
    costs: dict[str, float],
    freq: str,
    export: ExportSpec | None = None,
) -> pd.DataFrame:
    rows = run.yearly_df.drop(
        columns=[column for column in {*TARIFF_MONEY_COLUMNS, *REFERENCE_MONEY_COLUMNS} if column in run.yearly_df]
    )
    if tariff is not None:
        assert run.priced_flows is not None
        rows = price_tariff_year_rows_by_step(rows, run.priced_flows, tariff, freq, export=export)
    return price_year_rows(rows, costs)


class _Absences(Sequence[str]):
    """The project's absences, each named by its departure; the names are written only when read.

    Every project year replays the schedule's away intervals. When one is
    open at the year's end, the next year's head continues it.
    """

    def __init__(self, schedule: VehicleSchedule, years: int) -> None:
        away = ~schedule.plugged
        self._schedule = schedule
        self.starts = np.flatnonzero(away & np.r_[True, ~away[:-1]])
        self.ends = np.flatnonzero(away & np.r_[~away[1:], True]) + 1
        self._continued = int(len(self.starts) > 0 and self.starts[0] == 0 and bool(away[-1]))
        # Absences a later year adds to the first year's.
        self._per_year = len(self.starts) - self._continued
        self._length = len(self.starts) + max(years - 1, 0) * self._per_year

    def __len__(self) -> int:
        return self._length

    def position(self, year: int, interval: int) -> int:
        """The absence that away interval ``interval`` of ``year`` belongs to."""
        if year == 0:
            return interval
        return len(self.starts) + (year - 1) * self._per_year + interval - self._continued

    def __getitem__(self, absence: Any) -> Any:
        if isinstance(absence, slice):
            return [self[position] for position in range(*absence.indices(self._length))]
        if not 0 <= absence < self._length:
            raise IndexError("no such absence")
        year, interval = 0, absence
        if absence >= len(self.starts):
            year, interval = divmod(absence - len(self.starts), self._per_year)
            year, interval = year + 1, interval + self._continued
        schedule, start = self._schedule, int(self.starts[interval])
        departure = (
            schedule.initial_absence_departure
            if year == 0 and start == 0 and schedule.initial_absence_departure is not None
            else schedule.index[start]
        )
        return f"{departure.isoformat()} (project year {year + 1})"


def _absence_unserved(households: VehicleHouseholds) -> tuple[Sequence[str], dict[str, np.ndarray]]:
    """Reduce the existing ledger flow on common resolved away intervals.

    A tail and the next year's head are one absence. Initial/final partial
    absences compare only the driving inside the project, in every household.
    """
    schedule = households.schedule
    years = len(households.runs["R2"].yearly_df)
    absences = _Absences(schedule, years)
    starts, ends = absences.starts, absences.ends
    totals = {}
    for key, run in households.runs.items():
        assert run.priced_flows is not None and len(run.priced_flows) == years
        amounts = np.zeros(len(absences))
        for year in range(years):
            flow = run.priced_flows[year]["Vehicle_Drive_Unserved"]
            assert len(flow) == len(schedule.index)
            # Most absences serve every trip, and a sum of zeros adds nothing.
            unserved = np.flatnonzero(flow)
            for interval in np.unique(np.searchsorted(starts, unserved, side="right") - 1).tolist():
                part = flow[starts[interval] : ends[interval]]
                amounts[absences.position(year, interval)] += float(np.sum(part)) * schedule.hours_per_step / 1000
        totals[key] = amounts
    return absences, totals


def value_vehicle_households(
    cfg: dict[str, Any],
    resolved: ResolvedAppConfig,
    households: VehicleHouseholds,
    tariff: ResolvedTariff | None,
    reference: ResolvedTariff | None,
) -> tuple[ProjectionValue, dict[str, Any]]:
    """Price each year's actual purchases, then value the two comparisons of ADR 0005 V10.

    The vehicle benefit compares the studied household with the reference
    household, and the household-adjusted NPV compares it with the no-system
    household; each counts the pack wear between the two.
    """
    config = resolved.vehicle
    assert config is not None
    configs = household_configs(config)
    costs = build_costs_dict(cfg, resolved)
    rows = {
        key: _price_run(
            run,
            (reference or tariff) if key == "R0" else tariff,
            costs,
            cfg["resolution"],
            resolved.export if key != "R0" else None,
        )
        for key, run in households.runs.items()
    }
    baseline = rows["R0"]
    for key, row in rows.items():
        row["Baseline_Import_Cost"] = baseline["Import_Cost"]
        row["Baseline_Fixed_Charge"] = baseline["Fixed_Charge"]
        row["Baseline_Import_kWh"] = baseline["Import_kWh"]
        row["Baseline_Away_kWh"] = baseline["Vehicle_Away_Charge_Purchased_kWh"]
        for system_column, baseline_column in zip(
            SYSTEM_NETWORK_CREDIT_COLUMNS, BASELINE_NETWORK_CREDIT_COLUMNS, strict=True
        ):
            if system_column in baseline:
                row[baseline_column] = baseline[system_column]
            elif baseline_column in row:
                row.drop(columns=baseline_column, inplace=True)
        away_price = 0.0 if config.away_charging is None else cast(AwayChargingConfig, config.away_charging).price
        row["Vehicle_Away_Charge_Cost"] = row["Vehicle_Away_Charge_Purchased_kWh"] * away_price
        row["Vehicle_Drive_Unserved_Cost"] = row["Vehicle_Drive_Unserved_kWh"] * (config.outside_charging_price or 0.0)
    rates = projection_rates_record(cfg)
    discount = float(cfg["discount_rate"])
    horizon = len(baseline)
    valued = {}
    for key, run in households.runs.items():
        row = rows[key]
        carry = run.carry.vehicle
        assert carry is not None
        pack = vehicle_pack_value(
            configs[key],
            run.vehicle_end_of_life_events,
            None if carry.retired else carry.soh_fraction,
            horizon=horizon,
            inflation=cfg["inflation_rate"],
            learning=cfg["replacement_cost_learning"],
            discount=discount,
        )
        years = row["Year"].to_numpy(dtype=float)
        home_rate = effective_reference_escalation(resolved) if key == "R0" else rates["import_price_escalation"]

        def annual_npv(amounts: Any, escalation: float) -> float:
            return float(np.sum(np.asarray(amounts) * (1 + escalation) ** (years - 1) / (1 + discount) ** years))

        home = annual_npv(row["Import_Cost"] + row["Fixed_Charge"] - row.get("Network_Credit", 0.0), home_rate)
        export = annual_npv(row["Export_Revenue"], cfg["sell_price_inflation"])
        away = annual_npv(row["Vehicle_Away_Charge_Cost"], rates["import_price_escalation"])
        unserved = annual_npv(row["Vehicle_Drive_Unserved_Cost"], rates["import_price_escalation"])
        co2 = None
        if resolved.emissions_params is not None:
            co2 = row[["PV_Production_kWh", "Export_kWh"]].copy()
            add_co2_projection(co2, row, resolved.emissions_params)
        years_rows = row.to_dict("records")
        year_records = [vehicle_year_record(year) for year in years_rows]
        avoided_kg = [] if co2 is None else co2["CO2_Avoided_Total_kg"].tolist()
        for record, year in zip(year_records, years_rows, strict=True):
            record.update(
                grid_import_kwh=float(year["Import_kWh"]),
                grid_export_kwh=float(year["Export_kWh"]),
                home_import_cost_year1_prices=float(year["Import_Cost"]),
                export_revenue_year1_prices=float(year["Export_Revenue"]),
                fixed_charge_year1_prices=float(year["Fixed_Charge"]),
                network_credit_year1_prices=float(year.get("Network_Credit", 0.0)),
            )
            if "Site_Load_Unserved_kWh" in year:
                # ADR 0011: a bill under a site import limit shows the demand it left unserved.
                record["site_load_unserved_kwh"] = float(year["Site_Load_Unserved_kWh"])
            if co2 is not None:
                record["avoided_co2_kg"] = avoided_kg[record["year"] - 1]
            events = [event for event in pack["replacement_history"] if event["year"] == record["year"]]
            record["replacement_outlays_npv"] = sum(event["outlay_npv"] for event in events)
            record["replacement_outlays_t0_prices"] = sum(event["outlay_t0_prices"] for event in events)
        totals = {name: sum(record[name] for record in year_records) for name in VEHICLE_ENERGY_FIELDS}
        totals.update(
            departures_short=sum(record["departures_short"] for record in year_records),
            replacements=carry.n_replacements,
            replaced_capacity_kwh=carry.replaced_capacity_wh / 1000.0,
        )
        if co2 is not None:
            totals["avoided_co2_kg"] = float(co2["CO2_Avoided_Total_kg"].sum())
        if "Site_Load_Unserved_kWh" in row:
            totals["site_load_unserved_kwh"] = sum(record["site_load_unserved_kwh"] for record in year_records)
        vehicle_export = {}
        if configs[key].mode == "v2g":
            totals.update(
                {
                    name: sum(record[name] for record in year_records)
                    for name in (*VEHICLE_EXPORT_FIELDS, "unattributed_export_kwh")
                }
            )
            vehicle_export["vehicle_export_revenue_npv"] = annual_npv(
                row["Vehicle_Export_Revenue"], cfg["sell_price_inflation"]
            )
        valued[key] = {
            **vehicle_export,
            "mode": configs[key].mode,
            "yearly": year_records,
            "totals": totals,
            "final_soh_fraction": carry.soh_fraction,
            "retired": carry.retired,
            **pack,
            "home_bill_npv": home,
            "export_revenue_npv": export,
            "away_purchases_npv": away,
            "unserved_driving_cost_npv": unserved,
            "operating_cost_npv": home - export + away + unserved,
        }
    value = value_projection(cfg, resolved, replace(households.runs["R2"], yearly_df=rows["R2"]))
    system_npv = float(value.cost_projection.attrs["final_npv_savings"])
    departures, unserved_absences = _absence_unserved(households) if config.outside_charging_price is None else ([], {})

    def comparison(reference_key: str) -> dict[str, Any]:
        study, ref = valued["R2"], valued[reference_key]
        failures = (
            np.flatnonzero(unserved_absences["R2"] > unserved_absences[reference_key] + 1e-9)
            if config.outside_charging_price is None
            else np.array([], dtype=int)
        )
        comparable = not len(failures)
        return {
            **vehicle_wear(study, ref),
            "study_mode": study["mode"],
            "reference_mode": ref["mode"],
            "comparable": comparable,
            "reason": None
            if comparable
            else f"R2 leaves more driving unserved on absence departing {departures[failures[0]]}; "
            "outside_charging_price is unset",
        }

    adjusted = comparison("R0")
    away_difference = valued["R2"]["away_purchases_npv"] - valued["R0"]["away_purchases_npv"]
    unserved_difference = valued["R2"]["unserved_driving_cost_npv"] - valued["R0"]["unserved_driving_cost_npv"]
    adjusted.update(
        system_npv=system_npv,
        away_cost_difference_npv=away_difference,
        unserved_cost_difference_npv=unserved_difference,
        npv=system_npv - away_difference - unserved_difference - adjusted["wear_npv"],
    )
    benefit = None
    if "R1" in valued:
        benefit = comparison("R1")
        study, ref = valued["R2"], valued["R1"]
        saving = ref["operating_cost_npv"] - study["operating_cost_npv"]
        premium = float(config.charger_cost or 0.0)
        if config.mode == "v2g":
            premium = float(config.v2g_cost or 0.0) + (0.0 if ref["mode"] == "v2h" else premium)
            benefit["vehicle_export_revenue_npv"] = study["vehicle_export_revenue_npv"]
            exported = study["totals"]["export_kwh"]
            if ref["mode"] == "v2h":
                benefit["wear_npv_per_kwh_exported"] = benefit["wear_npv"] / exported if exported > 0 else None
        benefit.update(
            operating_savings_npv=saving,
            charger_premium=premium,
            home_bill_savings_npv=ref["home_bill_npv"] - study["home_bill_npv"],
            export_revenue_gain_npv=study["export_revenue_npv"] - ref["export_revenue_npv"],
            away_savings_npv=ref["away_purchases_npv"] - study["away_purchases_npv"],
            unserved_savings_npv=ref["unserved_driving_cost_npv"] - study["unserved_driving_cost_npv"],
            npv=saving - premium - benefit["wear_npv"],
        )
    if resolved.period is not None:
        # A window is not a project lifetime, just as for system economics.
        benefit = None
        for household in valued.values():
            for event in household["replacement_history"]:
                event["outlay_npv"] = event["outlay_nominal"] = None
            for record in household["yearly"]:
                record["replacement_outlays_npv"] = None
            for name in tuple(household):
                if name.endswith("_npv"):
                    household[name] = None
    return value, {
        "mode": config.mode,
        "reference_mode": config.reference_mode,
        "currency": resolved.currency,
        "households": valued,
        "household_adjusted_npv": adjusted if resolved.period is None else None,
        "vehicle_benefit": benefit,
    }

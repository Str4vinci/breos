"""A projection's money and headline figures straight from its year rows, without pandas.

A search or a Monte Carlo study values thousands of projections and keeps a
few numbers of each. The functions here compute those numbers with the
arithmetic of :func:`breos.economics.price_year_rows` and
:func:`breos.economics.cost_analysis_projection`, operation for operation, so
the floats are the same bits. The frames of :mod:`breos.economics` stay the
reference: they report every column, and they value any row this module does
not take. :func:`projected_money` returns None for such rows, such as those of
a vehicle, rows with a missing value or years out of order; the caller then
builds the frames, which also raise the errors.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, NamedTuple, Sequence, Union

import numpy as np
import pandas as pd

from breos.economics import (
    _NO_PRODUCTION_KWH,
    DEFAULT_INVERTER_LIFETIME_YEARS,
    ExportTax,
    InverterLifetimes,
    PriceFactors,
    _booking_exponents,
    _discount_annual_with_replacement,
    _discount_factor,
    _from_year_zero,
    _inverter_swaps_t0,
    _replacement_cost_each,
    _replacement_outlays,
    _replacement_outlays_t0,
    _sustained_payback_index,
    find_payback_year_interpolated,
    replacement_booking_time,
    replacement_total_t0,
    resolve_escalation_rates,
)

if TYPE_CHECKING:
    from breos.emissions import EmissionsParams


class _Unsupported(Exception):
    """The rows hold something only the frames value."""


class YearColumns:
    """The columns of a projection's year rows as numpy arrays, each read once."""

    def __init__(self, rows: Sequence[Mapping[str, Any]]) -> None:
        names = rows[0].keys() if rows else ()
        if not rows or any(row.keys() != names for row in rows):
            raise _Unsupported("rows with different columns")
        self.rows = rows
        self._names = names
        self._arrays: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def __contains__(self, name: str) -> bool:
        return name in self._names

    def __getitem__(self, name: str) -> np.ndarray:
        """A column of finite numbers."""
        values = self._arrays.get(name)
        if values is None:
            values = self.with_gaps(name)
            if not np.isfinite(values).all():
                raise _Unsupported(f"{name} is not finite")
            self._arrays[name] = values
        return values

    def with_gaps(self, name: str) -> np.ndarray:
        """A column of numbers that may be NaN."""
        values = np.array([row[name] for row in self.rows])
        if values.dtype.kind not in "fi":
            raise _Unsupported(f"{name} is not numeric")
        return values


class ProjectedMoney(NamedTuple):
    """What a search or a study keeps of a projection's money."""

    # The year rows, by column.
    columns: Union[YearColumns, pd.DataFrame]
    # Discounted cumulative savings at each year end.
    savings_npv: np.ndarray
    # As cost_analysis_projection's attrs and find_payback_year_interpolated.
    payback_year: int | None
    payback_year_interpolated: float | None
    lcoe_per_kwh: float
    total_replacement_cost: float
    total_inverter_replacement_cost: float
    # Cumulative avoided CO2 at the horizon (kg); None without emissions.
    co2_total_kg: float | None
    co2_self_consumed_kg: float | None
    # What the owner's money with support and a loan is made of: day one, then by year.
    investment: float
    savings: np.ndarray
    replacement: np.ndarray
    replaced_at: np.ndarray


def money_from_frames(yearly: pd.DataFrame, cost_projection: pd.DataFrame) -> ProjectedMoney:
    """The same figures read from the frames of a :func:`breos.economics.cost_analysis_projection`."""

    def at_horizon(column: str) -> float | None:
        return float(cost_projection[column].iloc[-1]) if column in cost_projection else None

    return ProjectedMoney(
        columns=yearly,
        savings_npv=cost_projection["Savings_Cumulative_NPV"].to_numpy(),
        payback_year=cost_projection.attrs.get("payback_year"),
        payback_year_interpolated=find_payback_year_interpolated(cost_projection),
        lcoe_per_kwh=float(cost_projection.attrs["lcoe_per_kwh"]),
        total_replacement_cost=float(cost_projection.attrs["total_replacement_cost"]),
        total_inverter_replacement_cost=float(cost_projection.attrs["total_inverter_replacement_cost"]),
        co2_total_kg=at_horizon("CO2_Avoided_Total_Cumulative_kg"),
        co2_self_consumed_kg=at_horizon("CO2_Avoided_SelfConsumed_Cumulative_kg"),
        investment=float(cost_projection.attrs["total_investment"]),
        savings=(cost_projection["Cost_No_Sys_Annual"] - cost_projection["Cost_System_Annual"]).to_numpy(),
        replacement=cost_projection["Cost_Replacement"].to_numpy(),
        replaced_at=_booking_exponents(
            cost_projection["Replacement_Time_Years"].to_numpy(), cost_projection["Year"].to_numpy(dtype=float)
        ),
    )


class _FirstYearMoney(NamedTuple):
    """The year-1-price money of :func:`breos.economics.price_year_rows`."""

    replacement: np.ndarray
    imports: np.ndarray
    exports: np.ndarray
    fixed: np.ndarray
    baseline_imports: np.ndarray
    baseline_fixed: np.ndarray


def _first_year_money(rows: YearColumns, costs: Mapping[str, Any]) -> _FirstYearMoney:
    counts = rows["Replacements"].astype(float)
    each = _replacement_cost_each(dict(costs), float(np.sum(counts)))
    # Rows a tariff priced carry their money, which is kept.
    netted: Any = rows["Netted_At_Meter_kWh"] if "Netted_At_Meter_kWh" in rows else 0.0
    if "Import_Cost" in rows:
        imports = rows["Import_Cost"]
    else:
        imports = (rows["Import_kWh"] - netted) * costs["electricity_cost"]
    if "Export_Revenue" in rows:
        exports = rows["Export_Revenue"]
    else:
        exports = (rows["Export_kWh"] - netted) * costs["electricity_sold_cost"]
    if "Fixed_Charge" in rows:
        fixed = rows["Fixed_Charge"]
    else:
        days = rows["Simulated_Hours"].astype(float) / 24
        fixed = days * costs["daily_power_cost"]
    if "Baseline_Import_Cost" in rows:
        baseline_imports = rows["Baseline_Import_Cost"]
    else:
        demand = "Site_Baseline_Grid_Import_kWh" if "Site_Baseline_Grid_Import_kWh" in rows else "Load_kWh"
        baseline_imports = rows[demand] * costs["electricity_cost"]
    baseline_fixed = rows["Baseline_Fixed_Charge"] if "Baseline_Fixed_Charge" in rows else fixed
    return _FirstYearMoney(
        _replacement_outlays_t0(counts, each), imports, exports, fixed, baseline_imports, baseline_fixed
    )


def _avoided_co2(rows: YearColumns, emissions: "EmissionsParams") -> tuple[float, float]:
    """Total and self-consumed avoided CO2 over the horizon, as :func:`breos.economics.add_co2_projection` adds it."""
    baseline = "Site_Baseline_Grid_Import_kWh" if "Site_Baseline_Grid_Import_kWh" in rows else "Load_kWh"
    away = np.zeros(len(rows)) - np.zeros(len(rows))
    unattributed = (
        rows["Battery_AC_To_Load_kWh"] - rows["PV_Origin_Battery_AC_Load_kWh"] - rows["Grid_Origin_Battery_AC_Load_kWh"]
    )
    netted: Any = rows["Netted_At_Meter_kWh"] if "Netted_At_Meter_kWh" in rows else 0.0
    self_consumed = (rows[baseline] - (rows["Import_kWh"] - netted)) + away - unattributed
    co2_self = self_consumed * emissions.avoided_intensity_gco2_kwh / 1000
    co2_export = (rows["Export_kWh"] - netted) * emissions.export_displacement_intensity_gco2_kwh / 1000
    return float(np.cumsum(co2_self + co2_export)[-1]), float(np.cumsum(co2_self)[-1])


def projected_money(
    year_rows: Sequence[Mapping[str, Any]],
    costs: Mapping[str, Any],
    *,
    inflation_rate: float,
    sell_price_inflation: float,
    discount_rate: float,
    import_price_escalation: float | None = None,
    om_escalation: float | None = None,
    replacement_cost_learning: float = 0.0,
    baseline_import_price_escalation: float | None = None,
    inverter_lifetime_years: InverterLifetimes = DEFAULT_INVERTER_LIFETIME_YEARS,
    battery_inverter_lifetime_years: int | str | None = None,
    emissions_params: "EmissionsParams | None" = None,
    price_factors: PriceFactors | None = None,
    export_tax: ExportTax | None = None,
) -> ProjectedMoney | None:
    """The money of a projection's ``year_rows``, or None when only the frames can value them.

    The arguments are those of :func:`breos.economics.cost_analysis_projection`.
    """
    try:
        return _projected_money(
            YearColumns(year_rows),
            costs,
            inflation_rate=inflation_rate,
            sell_price_inflation=sell_price_inflation,
            discount_rate=discount_rate,
            rates=resolve_escalation_rates(inflation_rate, import_price_escalation, om_escalation),
            learning=replacement_cost_learning,
            baseline_escalation=baseline_import_price_escalation,
            inverter_lifetimes=inverter_lifetime_years,
            battery_inverter_lifetime=battery_inverter_lifetime_years,
            emissions=emissions_params,
            price_factors=price_factors,
            export_tax=export_tax,
        )
    except _Unsupported:
        return None


def _projected_money(
    rows: YearColumns,
    costs: Mapping[str, Any],
    *,
    inflation_rate: float,
    sell_price_inflation: float,
    discount_rate: float,
    rates: Mapping[str, float],
    learning: float,
    baseline_escalation: float | None,
    inverter_lifetimes: InverterLifetimes,
    battery_inverter_lifetime: int | str | None,
    emissions: "EmissionsParams | None",
    price_factors: PriceFactors | None,
    export_tax: ExportTax | None,
) -> ProjectedMoney:
    years = np.arange(1, len(rows) + 1)
    if "Grid_AC_To_Vehicle_kWh" in rows or "Billed_Days" in rows or "Replacement_Cost" in rows:
        raise _Unsupported("a vehicle, a billing window or a priced replacement")
    if not np.array_equal(rows["Year"], years):
        raise _Unsupported("years out of order")

    # breos.economics.price_year_rows, then value_year_rows.
    money = _first_year_money(rows, costs)
    import_factors = (1 + rates["import_price_escalation"]) ** (years - 1)
    baseline_factors = import_factors if baseline_escalation is None else (1 + baseline_escalation) ** (years - 1)
    om_factors = (1 + rates["om_escalation"]) ** (years - 1)
    sell_factors = (1 + sell_price_inflation) ** (years - 1)
    if price_factors is not None:
        import_factors = import_factors * price_factors.imports
        baseline_factors = baseline_factors * price_factors.imports
        sell_factors = sell_factors * price_factors.exports
    no_system = (money.baseline_imports + money.baseline_fixed) * baseline_factors
    if "Baseline_Network_Credit" in rows:
        no_system = no_system - rows["Baseline_Network_Credit"] * baseline_factors
    operation = costs["annual_operation_cost"] * om_factors

    replacements = rows["Replacements"].astype(float)
    replacement_time = replacement_booking_time(
        years.astype(float),
        rows.with_gaps("Replacement_Year_Fraction"),
        (money.replacement > 0.0) | (replacements > 0.0),
    )
    exponents = _booking_exponents(replacement_time, years.astype(float))
    replacement = _replacement_outlays(money.replacement, replacements, costs, exponents, inflation_rate, learning)
    in_service = None
    if battery_inverter_lifetime is not None and "Battery_In_Service_Hours" in rows:
        # A design without a battery has None here, which the frames read as no hours.
        in_service = np.array([row["Battery_In_Service_Hours"] or 0.0 for row in rows.rows])
    inverter_t0, _ = _inverter_swaps_t0(
        len(rows), costs, inverter_lifetimes, battery_inverter_lifetime, battery_in_service_hours=in_service
    )
    inverter = inverter_t0 * (1 + inflation_rate) ** years
    export_revenue = money.exports * sell_factors
    system = (
        money.imports * import_factors
        - export_revenue
        + operation
        + money.fixed * import_factors
        + replacement
        + inverter
    )
    if "Network_Credit" in rows:
        system = system - rows["Network_Credit"] * import_factors
    if export_tax is not None:
        system = system + export_tax.of(export_revenue)

    # breos.economics.discount_cashflows.
    investment = costs["total_initial_cost"]
    discount = _discount_factor(discount_rate, years)
    system_npv = _discount_annual_with_replacement(system, replacement, discount, exponents, discount_rate)
    savings_npv = (no_system * discount).cumsum() - (investment + system_npv.cumsum())
    payback_year, payback_interpolated = _payback(years, savings_npv, investment)

    # breos.economics.calculate_lcoe_from_projection.
    spent = float(investment) + float(
        np.sum(((operation + inverter) * discount) + (replacement * _discount_factor(discount_rate, exponents)))
    )
    produced = float(np.sum(rows["PV_Production_kWh"] * discount))
    co2_total, co2_self = (None, None) if emissions is None else _avoided_co2(rows, emissions)
    return ProjectedMoney(
        columns=rows,
        savings_npv=savings_npv,
        payback_year=payback_year,
        payback_year_interpolated=payback_interpolated,
        lcoe_per_kwh=spent / produced if produced > _NO_PRODUCTION_KWH else float("inf"),
        total_replacement_cost=replacement_total_t0(money.replacement),
        total_inverter_replacement_cost=float(inverter_t0.sum()),
        co2_total_kg=co2_total,
        co2_self_consumed_kg=co2_self,
        investment=float(investment),
        savings=no_system - system,
        replacement=replacement,
        replaced_at=exponents,
    )


def _payback(years: np.ndarray, savings_npv: np.ndarray, investment: float) -> tuple[int | None, float | None]:
    """The whole and the interpolated sustained payback, as :func:`breos.economics.find_payback_year` finds them."""
    if not (np.isfinite(savings_npv).all() and np.isfinite(investment)):
        raise _Unsupported("payback is undefined, which the frames report")
    points, savings = _from_year_zero(years.astype(float), savings_npv, -float(investment))
    index = _sustained_payback_index(savings)
    if index is None:
        return None, None
    if index == 0:
        return int(points[0]), float(points[0])
    before, after = savings[index - 1], savings[index]
    fraction = -before / (after - before)
    return int(points[index]), float(points[index - 1] + fraction * (points[index] - points[index - 1]))

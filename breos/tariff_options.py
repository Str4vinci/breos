"""The cheapest of several tariffs in each project year (ADR 0002 A24).

Self-consumption never reads a price, so one simulation holds every tariff's
bills: each option prices the same step flows, and each household takes the
option with the lowest bill of the year.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from breos.app_config import TariffOption, configured_export_tax
from breos.economics import ExportTax, resolve_escalation_rates
from breos.projection import (
    BASELINE_NETWORK_CREDIT_COLUMNS,
    SYSTEM_NETWORK_CREDIT_COLUMNS,
    ProjectionRun,
    price_tariff_year_rows_by_step,
)
from breos.tariffs import ResolvedTariff, tariff_provenance

__all__ = ["TariffChoice", "choose_cheapest_tariffs"]

_SYSTEM_COLUMNS = ("Import_Cost", "Export_Revenue", "Fixed_Charge", *SYSTEM_NETWORK_CREDIT_COLUMNS)
_BASELINE_COLUMNS = ("Baseline_Import_Cost", "Baseline_Fixed_Charge", *BASELINE_NETWORK_CREDIT_COLUMNS)


@dataclass(frozen=True)
class TariffChoice:
    """The option each household takes in each project year, with every bill it was chosen from."""

    tariff_by_year: tuple[str, ...]
    # None when a [reference_tariff] fixes the tariff of the home without the system.
    reference_tariff_by_year: tuple[str, ...] | None
    # Each option's tariff, years and bills, for provenance.
    records: tuple[dict[str, Any], ...]


def _bills(
    priced: pd.DataFrame,
    baseline: bool,
    import_factors: np.ndarray,
    export_factors: np.ndarray,
    export_tax: ExportTax | None = None,
) -> np.ndarray:
    """A household's bill in each year, at that year's prices, with the tax on its export income."""
    prefix = "Baseline_" if baseline else ""
    # Summed before escalating, so bills equal in the first year stay equal.
    bills = priced[f"{prefix}Import_Cost"].to_numpy(dtype=float) + priced[f"{prefix}Fixed_Charge"].to_numpy(dtype=float)
    if (credit := f"{prefix}Network_Credit") in priced:
        bills = bills - priced[credit].to_numpy(dtype=float)
    bills = bills * import_factors
    if baseline:
        return bills
    revenue = priced["Export_Revenue"].to_numpy(dtype=float) * export_factors
    return bills - revenue if export_tax is None else bills - revenue + export_tax.of(revenue)


def _cheapest(bills: Sequence[np.ndarray], options: Sequence[TariffOption]) -> list[int]:
    """The position of the option with the lowest bill in each year; a tie keeps last year's, else the first listed."""
    chosen: list[int] = []
    for year in range(1, len(bills[0]) + 1):
        offered = [i for i, option in enumerate(options) if option.from_year <= year <= option.until_year]
        lowest = min(bills[i][year - 1] for i in offered)
        cheapest = [i for i in offered if bills[i][year - 1] == lowest]
        chosen.append(chosen[-1] if chosen and chosen[-1] in cheapest else cheapest[0])
    return chosen


def _joined(priced: Sequence[pd.DataFrame], chosen: Sequence[int], columns: Sequence[str]) -> pd.DataFrame:
    """Each year's ``columns`` from the option chosen for it."""
    rows = [
        {column: priced[option][column].iloc[year] for column in columns if column in priced[option]}
        for year, option in enumerate(chosen)
    ]
    # A year on a tariff without a network credit has a credit of zero beside the years that have one.
    return pd.DataFrame(rows, index=priced[0].index).fillna(0.0)


def choose_cheapest_tariffs(
    run: ProjectionRun,
    options: Sequence[tuple[TariffOption, ResolvedTariff]],
    cfg: Mapping[str, Any],
    *,
    fixed_reference: bool = False,
) -> tuple[pd.DataFrame, TariffChoice]:
    """The year rows of ``run`` with each year's money from its cheapest tariff, and the choice.

    ``run`` keeps its step flows and has no money of the system. The rows
    hold year-1 prices, as any run's do. The bills are compared at the prices
    of their own year, since import and export prices can rise at different
    rates. With ``fixed_reference`` the rows already hold the money of the
    home without the system, and only the system chooses.
    """
    assert run.priced_flows is not None
    rates = resolve_escalation_rates(cfg["inflation_rate"], cfg.get("import_price_escalation"))
    years = run.yearly_df["Year"].to_numpy(dtype=float)
    import_factors = (1 + rates["import_price_escalation"]) ** (years - 1)
    export_factors = (1 + cfg["sell_price_inflation"]) ** (years - 1)

    priced = []
    for _, tariff in options:
        rows = price_tariff_year_rows_by_step(run.yearly_df, run.priced_flows, tariff, cfg["resolution"])
        rows["Baseline_Fixed_Charge"] = rows["Fixed_Charge"]
        priced.append(rows)
    offers = [option for option, _ in options]

    system_bills = [_bills(rows, False, import_factors, export_factors, configured_export_tax(cfg)) for rows in priced]
    chosen = _cheapest(system_bills, offers)
    baseline_bills = None
    if fixed_reference:
        baseline = run.yearly_df[[column for column in _BASELINE_COLUMNS if column in run.yearly_df]]
    else:
        baseline_bills = [_bills(rows, True, import_factors, export_factors) for rows in priced]
        baseline_chosen = _cheapest(baseline_bills, offers)
        baseline = _joined(priced, baseline_chosen, _BASELINE_COLUMNS)

    def offered_bills(bills: np.ndarray, option: TariffOption) -> list[float | None]:
        return [
            float(bill) if option.from_year <= year <= option.until_year else None
            for year, bill in enumerate(bills, start=1)
        ]

    records = []
    for i, (option, tariff) in enumerate(options):
        record: dict[str, Any] = {
            "name": option.name,
            "from_year": option.from_year,
            "until_year": option.until_year,
            "tariff": tariff_provenance(tariff, calendar_year=int(cfg["start_date"][:4])),
            "bill_by_year": offered_bills(system_bills[i], option),
            "no_system_bill_by_year": None if baseline_bills is None else offered_bills(baseline_bills[i], option),
        }
        records.append(record)
    unpriced = run.yearly_df.drop(
        columns=[column for column in (*_SYSTEM_COLUMNS, *_BASELINE_COLUMNS) if column in run.yearly_df]
    )
    return pd.concat([unpriced, _joined(priced, chosen, _SYSTEM_COLUMNS), baseline], axis=1), TariffChoice(
        tariff_by_year=tuple(offers[i].name for i in chosen),
        reference_tariff_by_year=None if fixed_reference else tuple(offers[i].name for i in baseline_chosen),
        records=tuple(records),
    )

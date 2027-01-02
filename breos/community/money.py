"""Internal ACC accounts at year-1 prices and App's valuation conventions.

Positive costs are outflows; positive revenues are inflows. Interval ledgers
exclude annual fixed charges, annual network credits and equipment cashflows.
Those are booked in annual accounts, never distributed over arbitrary steps.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, cast

import numpy as np
import pandas as pd

from breos.app_config import ResolvedAppConfig, build_costs_dict, inverter_lifetime_arguments
from breos.community.runner import (
    CommunityRun,
    SiteRun,
    settle_year,
    settlement_totals_of,
    totals_of_columns,
    year_settlement,
)
from breos.community.settlement import COMMUNITY_COLUMNS, settled_columns
from breos.economics import (
    TerminalHealthCredit,
    _with_columns,
    discount_cashflows,
    price_year_rows,
    resolve_escalation_rates,
    value_year_rows,
)
from breos.projection import price_reference_year_rows, price_tariff_year_rows_by_step, value_projection
from breos.tariffs import ReferenceTariffSpec, TariffPrices

MONEY_SCHEMA_VERSION = "1.0"
INTERVAL_MONEY_COLUMNS = (
    "Supplier_Import_Cost",
    "Own_Export_Revenue",
    "Shared_Energy_Payment",
    "Shared_Network_Charge",
    "Shared_Energy_Receipt",
    "Surplus_Revenue",
    "Net_Variable_Cost",
)
_TRANSFERS = {
    "Shared_Energy_Payment": ("Cost_Shared_Energy", "import"),
    "Shared_Network_Charge": ("Cost_Shared_Network", "import"),
    "Shared_Energy_Receipt": ("Revenue_Shared_Energy", "import"),
    "Surplus_Revenue": ("Revenue_Surplus", "sell"),
}
_SITE_LIMIT_ENERGY = ("Site_Load_Unserved", "Site_PV_DC_Curtailed")


@dataclass(frozen=True)
class IntervalMoney:
    ledger: pd.DataFrame
    closure: pd.DataFrame


@dataclass(frozen=True)
class AssetAccount:
    """Whole asset: Wh energy, year-1 bills, nominal cashflows and total NPC.

    Equipment CAPEX is at t=0. No no-system baseline or savings NPV exists.
    """

    costs: Mapping[str, float]
    energy: pd.DataFrame
    yearly: pd.DataFrame
    cashflows: pd.DataFrame
    net_present_cost: float


@dataclass(frozen=True)
class ParticipantAccount:
    """Own site plus owned assets, compared with that site alone.

    ``yearly`` contains bills at year-1 prices; ``cashflows`` contains nominal
    annual components and discounted totals. ``benefit_parts`` are NPVs;
    ``Benefit_*`` cashflow columns give their annual nominal counterparts.
    Terminal battery credit is a separate sensitivity, excluded from benefit.
    """

    costs: Mapping[str, float]
    owned_asset_investment: float
    energy: pd.DataFrame
    yearly: pd.DataFrame
    cashflows: pd.DataFrame
    alone_cashflows: pd.DataFrame
    npv_savings: float
    npv_alone: float
    community_benefit: float
    benefit_parts: Mapping[str, float]
    benefit_residual: float
    terminal_health: TerminalHealthCredit | None
    terminal_adjusted_npv: float | None


@dataclass(frozen=True)
class CommunityMoney:
    """Priced accounts, without retaining the physics run or later step arrays.

    ``yearly`` and ``totals`` sum participant accounts including their owned
    asset shares once. ``assets`` separately reports every whole asset,
    external ones included. All monetary values are unrounded in ``currency``.
    """

    currency: str
    participants: Mapping[str, ParticipantAccount]
    assets: Mapping[str, AssetAccount]
    yearly: pd.DataFrame
    totals: Mapping[str, float]
    settlements: Mapping[int, pd.DataFrame]
    settlement_totals: Mapping[int, pd.DataFrame]
    ledgers: Mapping[int, pd.DataFrame]
    interval_closure: Mapping[int, pd.DataFrame]


_PRICED_ENERGY = (
    "Supplier_Import",
    "Own_PV_Export",
    "Shared_Used",
    "Attributed_Shared_Used",
    "Attributed_Surplus",
    "Own_Battery_Export",
)
_OWN_BATTERY = ("Own_Battery_Export", "Own_Battery_PV_Origin", "Own_Battery_Grid_Origin")


def _check_site_order(frame: pd.DataFrame, roles: Mapping[str, str]) -> None:
    """Check that ``frame`` holds, interval by interval, one row per site in id order, then the community row.

    ``roles`` maps each site id to its ``site_type`` ("participant" or
    "asset"). Each block of ``len(roles) + 1`` rows must share one interval,
    and no two blocks the same interval. Every label must be present.
    """
    index = cast(pd.MultiIndex, frame.index)
    sites = sorted(roles)
    width = len(sites) + 1

    def blocks(name: str) -> tuple[pd.Index, np.ndarray]:
        level = index.names.index(name)
        return index.levels[level], np.asarray(index.codes[level]).reshape(-1, width)

    if len(index) == 0 or len(index) % width or any((np.asarray(codes) < 0).any() for codes in index.codes):
        raise ValueError("settlement rows must list the same sites in the same order in every interval")
    names, site_codes = blocks("site_id")
    types, type_codes = blocks("site_type")
    _, interval_codes = blocks("interval")
    if (
        [str(name) for name in names[site_codes[0]]] != [*sites, ""]
        or [str(name) for name in types[type_codes[0]]] != [*(roles[key] for key in sites), "community"]
        or not (site_codes == site_codes[0]).all()
        or not (type_codes == type_codes[0]).all()
        or not (interval_codes == interval_codes[:, :1]).all()
        or len(np.unique(interval_codes[:, 0])) != len(interval_codes)
    ):
        raise ValueError("settlement rows must list the same sites in the same order in every interval")


def _by_site(frame: pd.DataFrame, name: str, width: int) -> np.ndarray:
    """One column as a (site, interval) array, from a frame checked by :func:`_check_site_order`.

    Each site's row is contiguous, so its sum equals the sum of that site's selection.
    """
    return frame[name].to_numpy().reshape(-1, width).T.copy()


def _community_prices(run: CommunityRun, index: pd.DatetimeIndex) -> tuple[np.ndarray, ...]:
    settings = run.config.community
    timezone = next(iter(run.sites.values())).config.timezone
    out = []
    for values in (settings.shared_energy_price, settings.shared_network_charge, settings.surplus_price):
        spec = ReferenceTariffSpec(
            prices=TariffPrices(settings.shared.currency, values, {"all": 0.0}),
            schedule=settings.schedule,
            boundary_policy=settings.boundary_policy,
            study_date=settings.study_date,
        )
        out.append(np.asarray(spec.resolve(index, timezone).import_price_per_kwh, dtype=float))
    return tuple(out)


def price_settlement(
    run: CommunityRun, year: int, frame: pd.DataFrame, *, prices: tuple[np.ndarray, ...] | None = None
) -> IntervalMoney:
    """Price one settlement in year-1 currency/kWh, with interval closure.

    Supplier prices follow each site's calendar; agreements follow the
    community schedule. Assets receive their own attributed injection income.
    Ownership is applied in the accounts, not to injection attribution.
    ``prices`` are the community's shared, network and surplus prices for the
    frame's intervals; without them they are resolved here.
    """
    index = pd.DatetimeIndex(frame.index.get_level_values("interval").unique())
    shared, network, surplus = _community_prices(run, index) if prices is None else prices
    ids = sorted(run.sites)
    roles = {
        **{participant.id: "participant" for participant in run.config.participants},
        **{asset.id: "asset" for asset in run.config.assets},
    }
    if sorted(roles) != ids:
        raise ValueError("the run's sites must be the community's participants and assets")
    # Each interval lists the sites in id order, then the community row.
    _check_site_order(frame, roles)
    columns = {name: _by_site(frame, name, len(ids) + 1) for name in _PRICED_ENERGY}
    values, closures = _interval_money(run, ids, columns, (shared, network, surplus))
    site_rows = frame.index.get_level_values("site_type") != "community"
    ledger = pd.DataFrame(
        values.reshape(-1, len(INTERVAL_MONEY_COLUMNS)), index=frame.index[site_rows], columns=INTERVAL_MONEY_COLUMNS
    )
    closure = pd.DataFrame(closures, index=index)
    for result in (ledger, closure):
        result.attrs.update(
            money_schema_version=MONEY_SCHEMA_VERSION,
            currency=run.config.community.shared.currency,
            price_basis="year_1",
            project_year=year,
        )
    return IntervalMoney(ledger, closure)


def _interval_money(
    run: CommunityRun, ids: list[str], columns: Mapping[str, np.ndarray], prices: tuple[np.ndarray, ...]
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The ledger of :func:`price_settlement` by interval, site and column, and its closure columns.

    ``columns`` has the energies of :data:`_PRICED_ENERGY`, a row per site. The sums over the
    sites of an interval depend on the layout of the ledger array.
    """
    shared, network, surplus = prices
    values = np.zeros((columns["Shared_Used"].shape[1], len(ids), len(INTERVAL_MONEY_COLUMNS)))
    external = {asset.id for asset in run.config.assets if asset.ownership == "external"}
    for position, key in enumerate(ids):
        site = run.sites[key]
        import_price = site.tariff.import_price_per_kwh if site.tariff else site.config.cost_params.electricity_cost
        export_price = (
            site.tariff.export_price_per_kwh if site.tariff else site.config.cost_params.electricity_sold_cost
        )
        for column, energy, price in (
            (0, "Supplier_Import", import_price),
            (1, "Own_PV_Export", export_price),
            (2, "Shared_Used", shared),
            (3, "Shared_Used", network),
            (4, "Attributed_Shared_Used", shared),
            (5, "Attributed_Surplus", surplus),
        ):
            values[:, position, column] = columns[energy][position] * price / 1000.0
        battery_export = columns["Own_Battery_Export"][position]
        if battery_export.any():
            assert site.tariff is not None and site.config.export is not None
            storage_prices = site.config.export.resolve(site.tariff)
            values[:, position, 1] += battery_export * storage_prices / 1000.0
    values[:, :, 6] = (
        values[:, :, 0] - values[:, :, 1] + values[:, :, 2] + values[:, :, 3] - values[:, :, 4] - values[:, :, 5]
    )
    owned = np.array([key not in external for key in ids])
    payments = values[:, :, 2].sum(axis=1)
    receipts = values[:, :, 4].sum(axis=1)
    community_cost = values[:, owned, 6].sum(axis=1)
    boundary = (
        (values[:, owned, 0] - values[:, owned, 1]).sum(axis=1)
        + values[:, :, 3].sum(axis=1)
        - values[:, :, 5].sum(axis=1)
        + (values[:, ~owned, 4] + values[:, ~owned, 5]).sum(axis=1)
    )
    return values, {
        "Shared_Payments": payments,
        "Shared_Receipts": receipts,
        "Shared_Residual": payments - receipts,
        "Community_Cost": community_cost,
        "Boundary_Cost": boundary,
        "Boundary_Residual": community_cost - boundary,
    }


def _costs(site: SiteRun) -> dict[str, float]:
    if isinstance(site.config, ResolvedAppConfig):
        return build_costs_dict(site.config.cfg, site.config)
    # The load-only reference has no equipment, CAPEX, O&M or replacements.
    params = site.config.cost_params
    return {
        "electricity_cost": params.electricity_cost,
        "electricity_sold_cost": params.electricity_sold_cost,
        "daily_power_cost": params.daily_power_cost,
        "total_initial_cost": 0.0,
        "annual_operation_cost": 0.0,
        "replacement_cost_each": 0.0,
    }


def _is_metered(site: SiteRun) -> bool:
    return not isinstance(site.config, ResolvedAppConfig) and site.config.metered is not None


def _physical_rows(site: SiteRun) -> pd.DataFrame:
    if site.projection is not None:
        return site.projection.yearly_df.copy()
    load = float(site.load_w.sum()) / 1000.0 * 0.25
    metered = _is_metered(site)
    rows = pd.DataFrame(
        {
            "Year": np.arange(1, len(site.meters) + 1),
            # A meter shows neither the consumption nor the PV behind it.
            "Load_kWh": np.nan if metered else load,
            "Import_kWh": load,
            "Export_kWh": float(np.sum(np.asarray(site.meters[0].export_wh))) / 1000.0,
            "PV_Production_kWh": np.nan if metered else 0.0,
            "PV_Degradation_Factor": 1.0,
            "Simulated_Hours": len(site.index) * 0.25,
            "Replacements": 0,
        }
    )
    if site.config.export is not None:
        import_w = np.asarray(site.meters[0].import_wh) * 4.0
        imported = float(np.sum(import_w)) / 1000.0 * 0.25
        rows["Import_kWh"] = imported
        rows["Site_Baseline_Grid_Import_kWh"] = imported
        rows["Site_Load_Unserved_kWh"] = site.household_unserved_kwh
        rows["Site_PV_DC_Curtailed_kWh"] = 0.0
    return rows


def _bill_row(
    site: SiteRun,
    year: int,
    rows: pd.DataFrame,
    costs: dict[str, float],
    supplier_wh: np.ndarray,
    own_pv_export_wh: np.ndarray,
    *,
    asset: bool,
    battery_settlement: Mapping[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    """Reuse App's weighted-power arithmetic, including its flat-price order."""
    row = rows.iloc[[year - 1]].copy()
    # Settlement works from net meters. App's flat pricing uses this offset
    # to convert gross physics totals to net totals, so drop it before pricing.
    row = row.drop(columns="Netted_At_Meter_kWh", errors="ignore")
    supplier_w, own_pv_export_w = supplier_wh * 4.0, own_pv_export_wh * 4.0
    row["Import_kWh"] = float(np.sum(supplier_w)) / 1000.0 * 0.25
    row["Export_kWh"] = float(np.sum(own_pv_export_w)) / 1000.0 * 0.25
    priced_flows = site.projection.priced_flows[year - 1] if site.projection and site.projection.priced_flows else {}
    load_w = site.load_w.to_numpy()
    baseline_w = load_w
    site_limited = "Site_Baseline_Grid_Import_kWh" in row
    if site_limited:
        baseline_w = (
            priced_flows["Site_Baseline_Grid_Import"]
            if site.projection is not None
            else np.asarray(site.meters[year - 1].import_wh) * 4.0
        )
    if site.tariff is not None:
        grid_charge_w = np.zeros(len(site.index))
        if priced_flows:
            # Shared energy covers part of the metered import; the battery's
            # grid charge pays the supplier for the same share of the rest.
            metered_w = np.asarray(site.meters[year - 1].import_wh) * 4.0
            supplied = np.divide(supplier_w, metered_w, out=np.zeros_like(metered_w), where=metered_w > 0.0)
            grid_charge_w = priced_flows["Grid_AC_To_Battery"] * supplied
        flows = {
            "Import_From_Grid": supplier_w,
            "PV_AC_Export": own_pv_export_w,
            "Houseload": load_w,
            "Grid_AC_To_Battery": grid_charge_w,
        }
        if site_limited:
            flows["Site_Baseline_Grid_Import"] = baseline_w
        if battery_settlement is not None:
            battery_export_w = battery_settlement["Own_Battery_Export"] * 4.0
            flows["Battery_AC_Export"] = battery_export_w
            row["PV_Export_kWh"] = row["Export_kWh"]
            row["Battery_Export_kWh"] = float(np.sum(battery_export_w)) / 1000.0 * 0.25
            row["Export_kWh"] += row["Battery_Export_kWh"]
            row["PV_Origin_Battery_AC_Export_kWh"] = float(battery_settlement["Own_Battery_PV_Origin"].sum()) / 1000.0
            row["Grid_Origin_Battery_AC_Export_kWh"] = (
                float(battery_settlement["Own_Battery_Grid_Origin"].sum()) / 1000.0
            )
        row = price_tariff_year_rows_by_step(row, [flows], site.tariff, "15min", export=site.config.export)
    else:
        row = row.drop(columns=[key for key in ("Import_Cost", "Export_Revenue", "Fixed_Charge") if key in row])
        if _is_metered(site):
            row["Baseline_Import_Cost"] = float(rows["Import_kWh"].iloc[year - 1]) * costs["electricity_cost"]
    if site.reference_tariff is not None and not asset:
        row = price_reference_year_rows(row, baseline_w, site.reference_tariff, "15min")
    row = price_year_rows(row, costs)
    if asset:
        # These zeros are only the valuer's mechanical input; no asset
        # baseline or reference NPV is exposed or added to the community.
        row["Baseline_Import_Cost"] = 0.0
        row["Baseline_Fixed_Charge"] = 0.0
        row = row.drop(columns=[key for key in row if str(key).startswith("Baseline_Network_")])
    return row


def _value(
    rows: pd.DataFrame, costs: dict[str, float], cfg: Mapping[str, Any], site: SiteRun, *, load_only: bool = False
) -> pd.DataFrame:
    flows = value_year_rows(
        rows,
        costs,
        inflation_rate=cfg["inflation_rate"],
        sell_price_inflation=cfg["sell_price_inflation"],
        import_price_escalation=cfg.get("import_price_escalation"),
        om_escalation=cfg.get("om_escalation"),
        replacement_cost_learning=cfg.get("replacement_cost_learning", 0.0),
        # Equipment, so each site has its own, unlike the shared rates in cfg.
        **inverter_lifetime_arguments(site.config.cfg, getattr(site.config, "electrical", None)),
    )
    if load_only:
        # App's no-system bill sums import and fixed charges BEFORE escalating.
        # Preserve that arithmetic for households, including their alone bill.
        rate = resolve_escalation_rates(cfg["inflation_rate"], cfg.get("import_price_escalation"))[
            "import_price_escalation"
        ]
        flows["Cost_System_Annual"] = (rows["Import_Cost"] + rows["Fixed_Charge"]) * (1 + rate) ** (rows["Year"] - 1)
        if "Cost_Network_Credit" in flows:
            flows["Cost_System_Annual"] -= flows["Cost_Network_Credit"]
    return flows


def _discount(flows: pd.DataFrame, investment: float, cfg: Mapping[str, Any]) -> pd.DataFrame:
    return discount_cashflows(
        flows, total_investment=investment, discount_rate=cfg["discount_rate"], currency=cfg["currency"]
    )


def _add_transfers(flows: pd.DataFrame, rows: pd.DataFrame, cfg: Mapping[str, Any]) -> None:
    rates = resolve_escalation_rates(
        cfg["inflation_rate"], cfg.get("import_price_escalation"), cfg.get("om_escalation")
    )
    import_factor = (1 + rates["import_price_escalation"]) ** (rows["Year"] - 1)
    sell_factor = (1 + cfg["sell_price_inflation"]) ** (rows["Year"] - 1)
    for source, (target, rate) in _TRANSFERS.items():
        flows[target] = rows[source] * (import_factor if rate == "import" else sell_factor)
    flows["Network_Credit_Change"] = rows["Network_Credit_Change"] * import_factor
    flows["Cost_System_Annual"] = (
        flows["Cost_System_Annual"]
        + flows["Cost_Shared_Energy"]
        + flows["Cost_Shared_Network"]
        - flows["Revenue_Shared_Energy"]
        - flows["Revenue_Surplus"]
    )


def _alone(site: SiteRun, costs: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame, TerminalHealthCredit | None]:
    if isinstance(site.config, ResolvedAppConfig):
        assert site.projection is not None
        value = value_projection(site.config.cfg, site.config, site.projection)
        return value.yearly_df, value.cost_projection, value.terminal_health
    rows = _physical_rows(site)
    billed = pd.concat(
        [
            _bill_row(site, year, rows, costs, np.asarray(meter.import_wh), np.asarray(meter.export_wh), asset=False)
            for year, meter in enumerate(site.meters, 1)
        ],
        ignore_index=True,
    )
    flows = _value(billed, costs, site.config.cfg, site, load_only=not _is_metered(site))
    if _is_metered(site):
        # The house buys no equipment, so its reference is the house itself, export included.
        flows["Cost_No_Sys_Annual"] = flows["Cost_System_Annual"]
    return billed, _discount(flows, 0.0, site.config.cfg), None


def _cell(frame: pd.DataFrame, position: int, name: str) -> float:
    return float(frame[name].iloc[position]) if name in frame else 0.0


def _column(frame: pd.DataFrame, name: str) -> np.ndarray:
    return frame[name].to_numpy(dtype=float) if name in frame else np.zeros(len(frame))


def price_community(run: CommunityRun, *, retain_year_frames: bool = False) -> CommunityMoney:
    """Price the community, each participant alone and the no-system baseline.

    Shared payments/receipts and network charges escalate at the shared import
    rate; surplus and own export at the sell rate. Equipment follows App's
    year-end cashflows, replacement instants and pack-only terminal credit.
    External assets' own expenses remain outside participant accounts; their
    injection receipts cross the boundary and are reported explicitly.

    Only first-year settlement/money frames are kept by default. Per-year
    energy, prices and closure totals remain. Interval residuals follow the
    same first-year/all-years retention option as the dense frames.
    Later dense frames are released after pricing; this result holds no
    reference to the physics run, so its raw arrays can also be released.
    """
    ids = sorted(run.sites)
    config = run.config
    shared = config.community.shared
    cfg = shared.app_payload()
    years = shared.projection_years
    costs = {key: _costs(run.sites[key]) for key in ids}
    physical = {key: _physical_rows(run.sites[key]) for key in ids}
    site_limited = any("Site_Load_Unserved_kWh" in rows for rows in physical.values())
    references = {p.id: _alone(run.sites[p.id], costs[p.id]) for p in sorted(config.participants, key=lambda p: p.id)}
    asset_ids = {asset.id for asset in config.assets}
    billed: dict[str, list[pd.DataFrame]] = {key: [] for key in ids}
    energy: dict[str, list[dict[str, float]]] = {key: [] for key in ids}
    settlements, ledgers, residuals = {}, {}, {}
    shared_maxima, boundary_maxima = [], []
    settlement_totals = dict(run.settlement_totals)
    prices: tuple[np.ndarray, ...] | None = None
    priced_index: pd.DatetimeIndex | None = None
    energy_columns = None
    run_index = pd.DatetimeIndex(run.settlements[1].index.get_level_values("interval").unique())
    no_energy = np.zeros((len(ids), len(run_index)))
    for year in range(1, years + 1):
        if year in run.settlements or retain_year_frames:
            frame = run.settlements[year] if year in run.settlements else settle_year(run, year)
            if year not in settlement_totals:
                settlement_totals[year] = settlement_totals_of(frame)
            # Settled years replay the commissioning calendar, so their prices are
            # resolved once. A retained frame on other intervals gets its own.
            index = pd.DatetimeIndex(frame.index.get_level_values("interval").unique())
            if priced_index is None or not index.equals(priced_index):
                prices, priced_index = _community_prices(run, index), index
            invoice = price_settlement(run, year, frame, prices=prices)
            if energy_columns is None:
                energy_columns = [str(name) for name in frame.columns if name != "Coefficient"]
            # price_settlement checked the site order; one array per column replaces a lookup per site.
            columns = {name: _by_site(frame, name, len(ids) + 1)[:-1] for name in energy_columns}
            money = invoice.ledger.to_numpy().reshape(-1, len(ids), len(INTERVAL_MONEY_COLUMNS))
            closure = {name: invoice.closure[name].to_numpy() for name in ("Shared_Residual", "Boundary_Residual")}
            if year == 1 or retain_year_frames:
                settlements[year], ledgers[year] = frame, invoice.ledger
                residuals[year] = invoice.closure[["Shared_Residual", "Boundary_Residual"]].copy()
            del invoice, frame
        else:
            # A year whose frames nobody keeps stays in arrays: 20 sites take a frame of 190 MB.
            meters, options = year_settlement(run, year)
            assert energy_columns is not None
            types, row_ids, columns = settled_columns(*meters, run_index, **options)
            if year not in settlement_totals:
                settlement_totals[year] = totals_of_columns(run_index, types, row_ids, columns, options)
                settlement_totals[year].attrs["project_year"] = year
            if priced_index is None or not run_index.equals(priced_index):
                prices, priced_index = _community_prices(run, run_index), run_index
            assert prices is not None
            # As in a frame: the community's columns, and those left out, are zero for each site.
            zeros = {name: no_energy for name in energy_columns if name in COMMUNITY_COLUMNS or name not in columns}
            columns = {**columns, **zeros}
            money, closure = _interval_money(run, ids, columns, prices)
        sums = {name: columns[name].sum(axis=1) for name in energy_columns}
        transfers = {name: money[:, :, INTERVAL_MONEY_COLUMNS.index(name)].T.copy().sum(axis=1) for name in _TRANSFERS}
        shared_maxima.append(float(np.abs(closure["Shared_Residual"]).max()))
        boundary_maxima.append(float(np.abs(closure["Boundary_Residual"]).max()))
        for position, key in enumerate(ids):
            site = run.sites[key]
            meter = site.meters[year - 1]
            row = _bill_row(
                site,
                year,
                physical[key],
                costs[key],
                columns["Supplier_Import"][position],
                columns["Own_PV_Export"][position],
                asset=key in asset_ids,
                battery_settlement=(
                    {name: columns[name][position] for name in _OWN_BATTERY}
                    if meter.battery_export_wh is not None
                    else None
                ),
            )
            moved = {name: float(values[position]) for name, values in transfers.items()}
            moved["Network_Credit_Change"] = (
                _cell(row, 0, "Network_Credit") - _cell(references[key][0], year - 1, "Network_Credit")
                if key in references
                else 0.0
            )
            billed[key].append(_with_columns(row, moved))
            site_sums = {name: float(values[position]) for name, values in sums.items()}
            year_physics = physical[key].iloc[year - 1]
            if site_limited:
                site_sums.update(
                    {f"{name}_Wh": float(year_physics.get(f"{name}_kWh", 0.0)) * 1000 for name in _SITE_LIMIT_ENERGY}
                )
            energy[key].append(
                {
                    "Year": year,
                    **site_sums,
                    "Load_Wh": float(year_physics["Load_kWh"]) * 1000,
                    "Own_PV_Production_Wh": float(year_physics["PV_Production_kWh"]) * 1000,
                }
            )
        del columns, money, closure, sums, transfers
    rows = {key: pd.concat(billed[key], ignore_index=True) for key in ids}
    assets = {}
    for key in sorted(asset_ids):
        flows = _value(rows[key], costs[key], cfg, run.sites[key])
        _add_transfers(flows, rows[key], cfg)
        cashflows = _discount(flows, costs[key]["total_initial_cost"], cfg)
        # Assets have no reference/no-system account. Keep only cost fields.
        cashflows = cashflows.drop(
            columns=[name for name in cashflows if str(name).startswith(("Cost_No_Sys", "Savings_"))]
        )
        cashflows.attrs.pop("final_npv_savings", None)
        cashflows.attrs.pop("payback_year", None)
        assets[key] = AssetAccount(
            MappingProxyType(costs[key]),
            pd.DataFrame(energy[key]),
            # An asset has no no-system household, so no baseline column.
            rows[key].drop(
                columns=[name for name in rows[key] if str(name).startswith(("Baseline_", "Site_Baseline_"))]
            ),
            cashflows,
            float(cashflows["Cost_System_Cumulative_NPV"].iloc[-1]),
        )
    participants = {}
    discounts = (1 + shared.discount_rate) ** -np.arange(1, years + 1, dtype=float)
    import_rate = resolve_escalation_rates(shared.inflation_rate, shared.import_price_escalation)[
        "import_price_escalation"
    ]
    import_factors = (1 + import_rate) ** np.arange(years)
    sell_factors = (1 + shared.sell_price_inflation) ** np.arange(years)
    ownership = {asset.id: asset.ownership for asset in config.assets}
    for key in sorted(references):
        metered = _is_metered(run.sites[key])
        load_only = run.sites[key].projection is None and not metered
        flows = _value(rows[key], costs[key], cfg, run.sites[key], load_only=load_only)
        if metered:
            flows["Cost_No_Sys_Annual"] = references[key][1]["Cost_System_Annual"].to_numpy()
        _add_transfers(flows, rows[key], cfg)
        owned_investment, owned_npc = 0.0, 0.0
        owned_annual = np.zeros(years)
        for asset_id in sorted(assets):
            shares = ownership[asset_id]
            share = 0.0 if shares == "external" else shares.get(key, 0.0)
            owned_investment += share * costs[asset_id]["total_initial_cost"]
            owned_npc += share * assets[asset_id].net_present_cost
            owned_annual += share * assets[asset_id].cashflows["Cost_System_Annual"].to_numpy()
            for name in (
                "Cost_Import",
                "Cost_Daily",
                "Cost_Operation",
                "Cost_Inverter_Replacement",
                "Cost_Network_Credit",
                "Revenue_Shared_Energy",
                "Revenue_Surplus",
            ):
                target = f"Asset_{name}"
                flows[target] = _column(flows, target) + share * _column(assets[asset_id].cashflows, name)
        flows["Asset_Cost_Annual"] = owned_annual
        flows["Cost_System_Annual"] += owned_annual
        cashflows = _discount(flows, costs[key]["total_initial_cost"] + owned_investment, cfg)
        alone_rows, alone_flows, terminal = references[key]
        npv = float(cashflows.attrs["final_npv_savings"])
        npv_alone = float(alone_flows.attrs["final_npv_savings"])
        benefit = npv - npv_alone
        annual_parts = {
            "supplier_import_saving": (alone_rows["Import_Cost"].to_numpy() - rows[key]["Import_Cost"].to_numpy())
            * import_factors,
            "own_export_revenue_change": (
                rows[key]["Export_Revenue"].to_numpy() - alone_rows["Export_Revenue"].to_numpy()
            )
            * sell_factors,
            "shared_energy_payment": -flows["Cost_Shared_Energy"].to_numpy(),
            "shared_network_charge": -flows["Cost_Shared_Network"].to_numpy(),
            "shared_energy_receipt": flows["Revenue_Shared_Energy"].to_numpy(),
            "surplus_receipt": flows["Revenue_Surplus"].to_numpy(),
            "network_credit_change": flows["Network_Credit_Change"].to_numpy(),
            "asset_ownership": -owned_annual,
        }
        parts = {name: float(np.sum(values * discounts)) for name, values in annual_parts.items()}
        parts["asset_ownership"] = -owned_npc
        annual_change = alone_flows["Cost_System_Annual"].to_numpy() - cashflows["Cost_System_Annual"].to_numpy()
        for name, values in annual_parts.items():
            cashflows[f"Benefit_{name}"] = values
        cashflows["Benefit_Residual"] = annual_change - sum(annual_parts.values(), np.zeros(years))
        terminal = replace(terminal, adjusted_npv=npv + terminal.npv) if terminal is not None else None
        participants[key] = ParticipantAccount(
            MappingProxyType(costs[key]),
            owned_investment,
            pd.DataFrame(energy[key]),
            rows[key],
            cashflows,
            alone_flows,
            npv,
            npv_alone,
            benefit,
            MappingProxyType(parts),
            benefit - sum(parts.values()),
            terminal,
            terminal.adjusted_npv if terminal is not None else None,
        )
    all_accounts: dict[str, ParticipantAccount | AssetAccount] = {**participants, **assets}

    def total(column: str, keys: list[str], *, alone: bool = False) -> np.ndarray:
        return sum(
            (
                _column(participants[key].alone_cashflows if alone else all_accounts[key].cashflows, column)
                for key in keys
            ),
            np.zeros(years),
        )

    pids = sorted(participants)
    aids = sorted(assets)
    external_ids = [key for key in aids if ownership[key] == "external"]

    def owned_asset_total(column: str) -> np.ndarray:
        return total(f"Asset_{column}", pids)

    payments = total("Cost_Shared_Energy", pids)
    receipts = total("Revenue_Shared_Energy", sorted(all_accounts))
    network = total("Cost_Shared_Network", pids)
    surplus = total("Revenue_Surplus", sorted(all_accounts))
    external_receipts = total("Revenue_Shared_Energy", external_ids) + total("Revenue_Surplus", external_ids)
    supplier = sum(
        (total(name, pids) + owned_asset_total(name)) * sign
        for name, sign in (("Cost_Import", 1), ("Cost_Daily", 1), ("Revenue_Export", -1), ("Cost_Network_Credit", -1))
    )
    operation = total("Cost_Operation", pids) + owned_asset_total("Cost_Operation")
    replacements = total("Cost_Replacement", pids)
    inverters = total("Cost_Inverter_Replacement", pids) + owned_asset_total("Cost_Inverter_Replacement")
    boundary = supplier + operation + replacements + inverters + network - surplus + external_receipts
    annual = pd.DataFrame(
        {
            "Year": np.arange(1, years + 1),
            "Cost_System_Annual": total("Cost_System_Annual", pids),
            "Cost_Alone_Annual": total("Cost_System_Annual", pids, alone=True),
            "Cost_No_Sys_Annual": total("Cost_No_Sys_Annual", pids),
            "Shared_Energy_Payment": payments,
            "Shared_Energy_Receipt": receipts,
            "Shared_Residual": payments - receipts,
            "Shared_Network_Charge": network,
            "Surplus_Revenue": surplus,
            "External_Owner_Receipts": external_receipts,
            "Supplier_Net_Cost": supplier,
            "Equipment_Operation_Cost": operation,
            "Replacement_Cost": replacements,
            "Inverter_Replacement_Cost": inverters,
            "Network_Credit_Change": total("Network_Credit_Change", pids),
            "Boundary_Cost": boundary,
            "Boundary_Residual": total("Cost_System_Annual", pids) - boundary,
            "Max_Interval_Shared_Residual": shared_maxima,
            "Max_Interval_Boundary_Residual": boundary_maxima,
        }
    )
    for source in ("Energy_For_Sharing", "Shared_Used_Total", "Community_Surplus"):
        annual[f"{source}_Wh"] = [
            settlement_totals[y].loc[("community", ""), source] for y in sorted(settlement_totals)
        ]
    load_wh = sum((participants[key].energy["Load_Wh"].to_numpy() for key in pids), np.zeros(years))
    import_wh = sum((participants[key].energy["Metered_Import"].to_numpy() for key in pids), np.zeros(years))
    used = annual["Shared_Used_Total_Wh"].to_numpy()
    # Unknown, not zero, when a metered household's consumption is unknown.
    no_load = np.where(np.isnan(load_wh), np.nan, 0.0)
    annual["Shared_Coverage_Of_Load"] = np.divide(used, load_wh, out=no_load, where=load_wh > 0)
    annual["Shared_Coverage_Of_Metered_Import"] = np.divide(used, import_wh, out=np.zeros(years), where=import_wh > 0)
    npv = sum(participants[key].npv_savings for key in pids)
    alone_npv = sum(participants[key].npv_alone for key in pids)
    totals = {
        "npv_savings": npv,
        "npv_alone": alone_npv,
        "community_benefit": npv - alone_npv,
        "terminal_health_credit_npv": sum(
            account.terminal_health.npv for account in participants.values() if account.terminal_health is not None
        ),
        "initial_investment": sum(participants[key].cashflows.attrs["total_investment"] for key in pids),
        "no_system_cost_npv": sum(
            float(participants[key].cashflows["Cost_No_Sys_Cumulative_NPV"].iloc[-1]) for key in pids
        ),
        "alone_cost_npv": sum(
            float(participants[key].alone_cashflows["Cost_System_Cumulative_NPV"].iloc[-1]) for key in pids
        ),
        "community_cost_npv": sum(
            float(participants[key].cashflows["Cost_System_Cumulative_NPV"].iloc[-1]) for key in pids
        ),
        "external_asset_net_present_cost": sum(assets[key].net_present_cost for key in external_ids),
    }
    totals["terminal_adjusted_npv"] = npv + totals["terminal_health_credit_npv"]
    if site_limited:
        for name in _SITE_LIMIT_ENERGY:
            column = f"{name}_Wh"
            annual[column] = sum((all_accounts[key].energy[column].to_numpy() for key in ids), np.zeros(years))
            totals[column.lower()] = float(annual[column].sum())
    annual.attrs.update(currency=shared.currency, money_schema_version=MONEY_SCHEMA_VERSION, price_basis="nominal_year")
    return CommunityMoney(
        shared.currency,
        MappingProxyType(participants),
        MappingProxyType(assets),
        annual,
        MappingProxyType(totals),
        MappingProxyType(settlements),
        MappingProxyType({year: settlement_totals[year] for year in sorted(settlement_totals)}),
        MappingProxyType(ledgers),
        MappingProxyType(residuals),
    )

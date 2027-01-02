"""ADR 0006 S4, account closure and App's exact pricing conventions."""

import dataclasses
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from breos import App
from breos.community.config import HouseholdConfig, parse_community_config
from breos.community.money import price_community, price_settlement
from breos.community.results import build_result
from breos.community.runner import CommunityRun, SiteRun, iter_settlements, run_community
from breos.community.settlement import MeterBalances, settle_meter_balances
from breos.projection import CarryState, ProjectionRun
from tests.community_conservation import assert_settlement_closure
from tests.offline_app import CREDIT, FLAT_REFERENCE, TOU
from tests.test_community_runner import FREE, SHARED, offline_deps  # noqa: F401
from tests.test_multi_inverter import TWO_INVERTERS

ZERO_PV_COSTS = {
    "electricity_cost": 0.2,
    "daily_power_cost": 0,
    "module_cost_per_w": 0,
    "inverter_cost_per_kw_simple": 0,
    "installation_cost_per_module": 0,
    "other_cost_per_module": 0,
    "maintenance_cost_per_panel": 0,
}


@pytest.fixture
def limited_case():
    return {
        "community": {
            **SHARED,
            "projection_years": 2,
            "pool_participant_export": False,
            "import_price_escalation": 0.04,
        },
        "participants": [
            {
                "id": "home",
                "annual_consumption_kwh": 4000,
                "export": {"site_import_limit_kva": 0.25, "site_power_factor": 0.5},
            }
        ],
    }


def tiny_run(*, ownership="external", years=1, pool=True, credit=False, scheduled=False, economics=None, hour=0):
    """K4 arithmetic only: one symbolic quarter-hour per project year."""
    community = {
        **SHARED,
        "projection_years": years,
        "allocation": "fixed",
        "pool_participant_export": pool,
    }
    if scheduled:
        community.update(schedule=TOU["schedule"], shared_energy_price={"peak": 0.2, "off_peak": 0.1})
    community.update(economics or {})
    participants = [
        {
            "id": key,
            "coefficient": coefficient,
            "annual_consumption_kwh": 1000,
            "costs": {"electricity_cost": 0.2, "electricity_sold_cost": 0.07, "daily_power_cost": 0},
        }
        for key, coefficient in zip(("a", "b", "c"), (0.5, 0.3, 0.2))
    ]
    if credit:
        for participant in participants:
            participant.pop("costs")
            participant["tariff"] = {
                **deepcopy(TOU),
                "import_prices": {"all": 0.2},
                "export_prices": {"all": 0.07},
                "fixed_charge_per_day": 0,
                "annual_network_credit": {
                    "amount_per_year": 1,
                    "network_fixed_per_year": 0,
                    "network_import_prices": {"all": 0.1},
                },
            }
    raw = {
        "community": community,
        "participants": participants,
        "assets": [{"id": "roof", "n_modules": 1, "ownership": ownership, "costs": deepcopy(ZERO_PV_COSTS)}],
    }
    config = parse_community_config(raw)
    index = pd.date_range(f"2026-01-01 {hour:02d}:00", periods=1, freq="15min", tz="Europe/Lisbon")
    amounts = {"a": (1000.0, 0.0), "b": (3000.0, 0.0), "c": (4000.0, 0.0), "roof": (0.0, 6000.0)}
    sites = {}
    definitions = {**{p.id: p.site for p in config.participants}, **{a.id: a.site for a in config.assets}}
    for key, definition in definitions.items():
        imported, exported = amounts[key]
        meters = tuple(MeterBalances(np.array([imported]), np.array([exported])) for _ in range(years))
        load = pd.Series(imported * 4, index=index, name="Houseload")
        projection = None
        if key == "roof":
            rows = pd.DataFrame(
                {
                    "Year": np.arange(1, years + 1),
                    "Load_kWh": 0.0,
                    "Import_kWh": imported / 1000,
                    "Export_kWh": exported / 1000,
                    "PV_Production_kWh": exported / 1000,
                    "PV_Degradation_Factor": 1.0,
                    "Simulated_Hours": 0.25,
                    "Replacements": 0,
                }
            )
            projection = ProjectionRun(rows, CarryState(), 0, None, [])
        tariff = definition.tariff.resolve(index, definition.timezone) if definition.tariff else None
        sites[key] = SiteRun(definition, index, projection, meters, load, tariff, None, {})
    frames, totals = {}, {}
    for year in range(1, years + 1):
        frame = settle_meter_balances(
            {p.id: sites[p.id].meters[year - 1] for p in config.participants},
            {a.id: sites[a.id].meters[year - 1] for a in config.assets},
            index=index,
            allocation=config.community.allocation,
            coefficients=config.community.coefficients,
            pool_participant_export=pool,
        )
        frame.attrs["project_year"] = year
        frames[year] = frame
        totals[year] = frame.drop(columns="Coefficient").groupby(level=["site_type", "site_id"]).sum()
    return CommunityRun(config, sites, frames, totals, {})


def assert_closure(result, *, atol=1e-9):
    for closure in result.interval_closure.values():
        np.testing.assert_allclose(closure, 0, rtol=0, atol=atol)
    np.testing.assert_allclose(
        result.yearly[
            ["Shared_Residual", "Boundary_Residual", "Max_Interval_Shared_Residual", "Max_Interval_Boundary_Residual"]
        ],
        0,
        rtol=0,
        atol=atol,
    )
    for participant in result.participants.values():
        assert abs(participant.benefit_residual) <= atol
        np.testing.assert_allclose(participant.cashflows["Benefit_Residual"], 0, rtol=0, atol=atol)
        assert participant.community_benefit == participant.npv_savings - participant.npv_alone


def test_a_constant_community_price_covers_every_interval():
    run = tiny_run()
    frame = run.settlements[1]
    n = len(frame.index.get_level_values("interval").unique())
    constant = price_settlement(run, 1, frame, prices=(np.array([0.1]),) * 3)
    full = price_settlement(run, 1, frame, prices=(np.full(n, 0.1),) * 3)
    pd.testing.assert_frame_equal(constant.ledger, full.ledger, check_exact=True)
    pd.testing.assert_frame_equal(constant.closure, full.closure, check_exact=True)


def test_s4_exact_bills_and_transfers():
    run = tiny_run()
    interval = price_settlement(run, 1, run.settlements[1])
    result = price_community(run)
    b = result.participants["b"]
    assert b.cashflows["Cost_System_Annual"].iloc[0] == pytest.approx(0.456, rel=0, abs=1e-12)
    assert b.alone_cashflows["Cost_System_Annual"].iloc[0] == pytest.approx(0.60, rel=0, abs=1e-12)
    assert result.yearly["Shared_Energy_Payment"].iloc[0] == pytest.approx(0.40, rel=0, abs=1e-12)
    assert result.assets["roof"].cashflows["Revenue_Shared_Energy"].iloc[0] == pytest.approx(0.40, rel=0, abs=1e-12)
    assert result.assets["roof"].cashflows["Revenue_Surplus"].iloc[0] == pytest.approx(0.08, rel=0, abs=1e-12)
    assert result.yearly["Shared_Network_Charge"].iloc[0] == pytest.approx(0.08, rel=0, abs=1e-12)
    assert interval.ledger.xs("roof", level="site_id")["Own_Export_Revenue"].iloc[0] == 0
    assert_closure(result)
    assert not any(str(name).startswith("Cost_No_Sys") for name in result.assets["roof"].cashflows)
    assert not any(str(name).startswith("Baseline_") for name in result.assets["roof"].yearly)
    assert b.cashflows["Benefit_supplier_import_saving"].iloc[0] == pytest.approx(0.36)
    assert b.cashflows["Benefit_shared_energy_payment"].iloc[0] == pytest.approx(-0.18)
    assert b.cashflows["Benefit_shared_network_charge"].iloc[0] == pytest.approx(-0.036)


@pytest.mark.parametrize("ownership", ["external", {"a": 0.25, "b": 0.75}])
def test_ownership_splits_investment_om_imports_fixed_charges_and_income(ownership):
    run = tiny_run(ownership=ownership, years=3)
    roof = run.sites["roof"]
    cfg = deepcopy(roof.config.cfg)
    cfg["costs"].update(module_cost_per_w=1, maintenance_cost=10, daily_power_cost=2)
    from breos.app_config import resolve_costs

    definition = replace(roof.config, cfg=cfg, cost_params=resolve_costs(cfg))
    meters = (MeterBalances([10], [0]), roof.meters[1], roof.meters[2])
    sites = {**run.sites, "roof": replace(roof, config=definition, meters=meters)}
    # Force every frame to rebuild from the changed meter arrays.
    frame = settle_meter_balances(
        {p.id: sites[p.id].meters[0] for p in run.config.participants},
        {"roof": meters[0]},
        index=roof.index,
        allocation="fixed",
        coefficients=run.config.community.coefficients,
    )
    totals = {
        1: frame.drop(columns="Coefficient").groupby(level=["site_type", "site_id"]).sum(),
        **{k: v for k, v in run.settlement_totals.items() if k != 1},
    }
    modified = replace(run, sites=sites, settlements={1: frame}, settlement_totals=totals)
    result = price_community(modified)
    asset = result.assets["roof"]
    assert asset.yearly["Import_Cost"].iloc[0] == pytest.approx(0.002)
    assert asset.yearly["Fixed_Charge"].iloc[0] == pytest.approx(2 * 0.25 / 24)
    for key, participant in result.participants.items():
        share = 0 if ownership == "external" else ownership.get(key, 0)
        assert participant.owned_asset_investment == share * asset.costs["total_initial_cost"]
        assert participant.benefit_parts["asset_ownership"] == -share * asset.net_present_cost
        for name in ("Cost_Import", "Cost_Operation", "Cost_Daily", "Revenue_Shared_Energy", "Revenue_Surplus"):
            np.testing.assert_allclose(
                participant.cashflows[f"Asset_{name}"], share * asset.cashflows[name], rtol=0, atol=1e-12
            )
    assert_closure(result)


def test_network_credit_supplier_cap_and_sharing_line():
    result = price_community(tiny_run(credit=True))
    b = result.participants["b"]
    assert b.yearly["Network_Credit"].iloc[0] == pytest.approx(0.12)
    assert b.alone_cashflows["Cost_Network_Credit"].iloc[0] == pytest.approx(0.30)
    assert b.yearly["Network_Credit_Change"].iloc[0] == pytest.approx(-0.18)
    assert b.yearly["Shared_Network_Charge"].iloc[0] == pytest.approx(0.036)
    assert b.cashflows["Cost_No_Sys_Network_Credit"].iloc[0] == pytest.approx(0.30)
    assert_closure(result)


@pytest.mark.parametrize("hour,price_factor", [(0, 1), (12, 2)])
def test_separate_import_and_sell_escalation_and_scheduled_prices(hour, price_factor):
    run = tiny_run(
        years=3,
        ownership={"a": 1},
        scheduled=True,
        economics={"import_price_escalation": 0.1, "sell_price_inflation": 0.2, "om_escalation": 0.3},
        hour=hour,
    )
    result = price_community(run)
    np.testing.assert_allclose(
        result.participants["b"].cashflows["Cost_Shared_Energy"],
        price_factor * 0.18 * np.array([1, 1.1, 1.21]),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result.assets["roof"].cashflows["Revenue_Shared_Energy"],
        price_factor * 0.4 * np.array([1, 1.1, 1.21]),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result.assets["roof"].cashflows["Revenue_Surplus"], 0.08 * np.array([1, 1.2, 1.44]), rtol=0, atol=1e-12
    )
    assert_closure(result)


@pytest.mark.parametrize("equipment", ["pv", "dc", "ac"])
@pytest.mark.parametrize("billing", ["flat", "tariff", "reference", "credit"])
def test_participant_alone_equals_app_exactly(equipment, billing, offline_deps):
    participant = {"id": "home", "n_modules": 8, "annual_consumption_kwh": 4000}
    if equipment != "pv":
        participant.update(
            battery_kwh=5,
            battery_temperature=21,
            battery_eol_percentage=0.99999,
            battery_allow_terminal_replacement=False,
            battery_replacement_min_remaining_years=0.1,
            battery_replacement_cost=4000,
            terminal_value={"basis": "battery_health_fraction"},
        )
    if equipment == "ac":
        participant.update(
            battery_coupling="ac",
            battery_inverter_ac_rating_kw=2.5,
            battery_inverter_efficiency=0.95,
            costs={"battery_inverter_cost_per_kw": 120},
            inverter_lifetime_years=1,
        )
    if billing != "flat":
        participant["tariff"] = deepcopy(TOU)
    if billing == "reference":
        participant["reference_tariff"] = deepcopy(FLAT_REFERENCE)
    if billing == "credit":
        participant["tariff"]["annual_network_credit"] = deepcopy(CREDIT)
    raw = {
        "community": {
            **SHARED,
            "projection_years": 3,
            "pool_participant_export": False,
            "inflation_rate": 0.03,
            "import_price_escalation": 0.04,
            "om_escalation": 0.01,
            "sell_price_inflation": 0.02,
            "replacement_cost_learning": 0.05,
            "discount_rate": 0.06,
        },
        "participants": [participant],
    }
    parsed = parse_community_config(raw)
    run = run_community(parsed, deps=offline_deps)
    result = price_community(run)
    app = App({**parsed.community.shared.app_payload(), **{k: v for k, v in participant.items() if k != "id"}})
    app.simulate()
    account = result.participants["home"]
    expected = app._artifacts.cost_projection
    assert account.npv_savings == expected.attrs["final_npv_savings"]
    assert account.npv_alone == expected.attrs["final_npv_savings"]
    assert account.community_benefit == 0
    for column in (
        "Cost_System_Annual",
        "Cost_System_Annual_NPV",
        "Cost_System_Cumulative_NPV",
        "Cost_No_Sys_Annual",
        "Savings_Cumulative_NPV",
        "Cost_Replacement",
        "Replacement_Time_Years",
        "Cost_Inverter_Replacement",
    ):
        np.testing.assert_array_equal(
            account.cashflows[column].to_numpy().view(np.uint64), expected[column].to_numpy(dtype=float).view(np.uint64)
        )
    if equipment != "pv":
        assert account.costs["replacement_cost_each"] == 4000
        assert account.terminal_health.nominal == app._artifacts.terminal_health.nominal
        assert account.terminal_adjusted_npv == app._artifacts.terminal_health.adjusted_npv
        assert (
            account.terminal_health.provenance["replacement_cost_each_t0_prices"] == 2500
        )  # pack, not bundled replacement
    assert_closure(result, atol=1e-7)


@pytest.mark.parametrize("billing", ["flat", "tariff", "reference", "credit"])
def test_load_only_uses_apps_no_system_billing_exactly(billing, offline_deps):
    participant = {"id": "load", "annual_consumption_kwh": 3500}
    if billing != "flat":
        participant["tariff"] = deepcopy(TOU)
    if billing == "credit":
        participant["tariff"]["annual_network_credit"] = deepcopy(CREDIT)
    if billing == "reference":
        participant["reference_tariff"] = deepcopy(FLAT_REFERENCE)
    raw = {
        "community": {
            **FREE,
            "projection_years": 2,
            "pool_participant_export": False,
            "import_price_escalation": 0.04,
            "discount_rate": 0.06,
        },
        "participants": [participant],
    }
    parsed = parse_community_config(raw)
    result = price_community(run_community(parsed, deps=offline_deps))
    account = result.participants["load"]
    assert isinstance(parsed.participants[0].site, HouseholdConfig)
    # App requires PV: compare its no-system bills for the same prepared load.
    app_payload = {
        **parsed.community.shared.app_payload(),
        **{k: v for k, v in participant.items() if k not in ("id", "reference_tariff")},
        "n_modules": 8,
    }
    app = App(app_payload)
    app.simulate()
    baseline = app._artifacts.cost_projection
    np.testing.assert_array_equal(account.cashflows["Cost_System_Annual"], baseline["Cost_No_Sys_Annual"])
    assert account.owned_asset_investment == account.costs["total_initial_cost"] == 0
    if billing == "reference":
        reference_app = App({**app_payload, "reference_tariff": deepcopy(FLAT_REFERENCE)})
        reference_app.simulate()
        baseline = reference_app._artifacts.cost_projection
    np.testing.assert_array_equal(account.cashflows["Cost_No_Sys_Annual_NPV"], baseline["Cost_No_Sys_Annual_NPV"])
    expected = float(
        (baseline["Cost_No_Sys_Annual_NPV"].cumsum() - account.cashflows["Cost_System_Annual_NPV"].cumsum()).iloc[-1]
    )
    assert account.npv_savings == expected
    assert account.community_benefit == 0
    assert_closure(result)


@pytest.mark.parametrize("billing", ["flat", "tariff", "reference"])
def test_binding_site_limits_match_app_exactly(limited_case, billing, offline_deps):
    site = limited_case["participants"][0]
    site.update(n_modules=8, battery_kwh=3, battery_temperature=21)
    site["export"]["site_export_limit_kva"] = 0.25
    if billing != "flat":
        site["tariff"] = {**deepcopy(TOU), "annual_network_credit": deepcopy(CREDIT)}
    if billing == "reference":
        site["reference_tariff"] = {
            **deepcopy(FLAT_REFERENCE),
            "schedule": TOU["schedule"],
            "annual_network_credit": deepcopy(CREDIT),
        }
    config = parse_community_config(limited_case)
    run = run_community(config, deps=offline_deps)
    result = price_community(run)
    app = App({**config.community.shared.app_payload(), **{key: value for key, value in site.items() if key != "id"}})
    app.simulate()
    account = result.participants["home"]
    expected = app._artifacts.cost_projection
    for column in ("Cost_System_Annual", "Cost_No_Sys_Annual", "Cost_No_Sys_Import", "Savings_Cumulative_NPV"):
        np.testing.assert_array_equal(account.cashflows[column], expected[column])
        np.testing.assert_array_equal(account.alone_cashflows[column], expected[column])
    for name in ("Site_Load_Unserved", "Site_PV_DC_Curtailed"):
        expected_kwh = app._artifacts.yearly_df[f"{name}_kWh"]
        assert (expected_kwh > 0).all()
        np.testing.assert_array_equal(account.energy[f"{name}_Wh"], expected_kwh * 1000)
        np.testing.assert_array_equal(result.yearly[f"{name}_Wh"], account.energy[f"{name}_Wh"])
    assert result.totals["community_benefit"] == account.community_benefit == 0
    public = build_result(run, result)
    assert public.provenance["sites"]["home"]["site_connection"] == app.result()["provenance"]["site_connection"]
    assert_closure(result)


@pytest.mark.parametrize("billing", ["flat", "tariff"])
def test_load_only_import_limit_and_baseline(limited_case, billing, offline_deps):
    site = limited_case["participants"][0]
    if billing == "tariff":
        site["tariff"] = deepcopy(TOU)
    config = parse_community_config(limited_case)
    run = run_community(config, deps=offline_deps)
    result = price_community(run)
    account = result.participants["home"]
    load_w = run.sites["home"].load_w.to_numpy()
    expected_wh = np.minimum(load_w, 125) * 0.25
    frame = result.settlements[1].xs("home", level="site_id")
    np.testing.assert_array_equal(frame["Metered_Import"], expected_wh)
    assert expected_wh.max() == 31.25
    assert load_w.max() > 125
    np.testing.assert_array_equal(account.energy["Site_Load_Unserved_Wh"], ((load_w * 0.25) - expected_wh).sum())
    np.testing.assert_array_equal(account.energy["Site_PV_DC_Curtailed_Wh"], 0)
    np.testing.assert_array_equal(account.cashflows["Cost_System_Annual"], account.cashflows["Cost_No_Sys_Annual"])
    app = App({**config.community.shared.app_payload(), **{k: v for k, v in site.items() if k != "id"}, "n_modules": 8})
    app.simulate()
    np.testing.assert_array_equal(
        account.cashflows["Cost_No_Sys_Annual"], app._artifacts.cost_projection["Cost_No_Sys_Annual"]
    )
    assert build_result(run, result).provenance["sites"]["home"]["site_connection"] == {
        "import_limit_kva": 0.25,
        "export_limit_kva": None,
        "power_factor": 0.5,
        "import_limit_w": 125.0,
        "export_limit_w": None,
    }
    assert_closure(result)


def test_pv_only_asset_with_zero_export_limit(limited_case, offline_deps):
    # The asset's cap alone enables energy reporting for every site.
    del limited_case["participants"][0]["export"]
    limited_case["assets"] = [
        {
            "id": "roof",
            "n_modules": 8,
            "costs": deepcopy(ZERO_PV_COSTS),
            "ownership": "external",
            "export": {"site_export_limit_kva": 0},
        }
    ]
    run = run_community(parse_community_config(limited_case), deps=offline_deps)
    result = price_community(run)
    asset = result.assets["roof"]
    for column in ("Metered_Export", "Pooled_Injection", "Site_Load_Unserved_Wh"):
        np.testing.assert_array_equal(asset.energy[column], 0)
    curtailed = asset.energy["Site_PV_DC_Curtailed_Wh"]
    assert (curtailed > 0).all()
    np.testing.assert_array_equal(result.yearly["Site_PV_DC_Curtailed_Wh"], curtailed)
    assert result.totals["site_pv_dc_curtailed_wh"] == curtailed.sum()
    assert not [name for name in asset.yearly if "Baseline" in str(name)]
    for column in ("Site_PV_DC_Curtailed_Wh", "Site_Load_Unserved_Wh", "Shared_Used"):
        np.testing.assert_array_equal(result.participants["home"].energy[column], 0)
    sites = build_result(run, result).provenance["sites"]
    assert sites["roof"]["site_connection"]["export_limit_w"] == 0
    assert "site_connection" not in sites["home"]
    assert_closure(result)


@pytest.mark.parametrize("pool", [False, True])
@pytest.mark.parametrize("allocation", ["fixed", "proportional"])
def test_site_limits_preserve_settlement_closure(limited_case, allocation, pool, offline_deps):
    limited_case["community"].update(allocation=allocation, pool_participant_export=pool)
    limited_case["participants"].extend(
        [
            {
                "id": "producer",
                "n_modules": 8,
                "annual_consumption_kwh": 3000,
                "export": {"site_import_limit_kva": 0.2, "site_export_limit_kva": 0.3},
            },
            {"id": "uncapped", "annual_consumption_kwh": 3000},
        ]
    )
    coefficients = {"home": 0.6, "producer": 0.3, "uncapped": 0.1} if allocation == "fixed" else None
    if coefficients is not None:
        for participant in limited_case["participants"]:
            participant["coefficient"] = coefficients[participant["id"]]
    limited_case["assets"] = [
        {
            "id": "roof",
            "n_modules": 8,
            "costs": deepcopy(ZERO_PV_COSTS),
            "ownership": {"home": 1.0},
            "export": {"site_export_limit_kva": 0.8},
        }
    ]
    run = run_community(parse_community_config(limited_case), deps=offline_deps)
    result = price_community(run, retain_year_frames=True)
    for frame in result.settlements.values():
        assert_settlement_closure(frame, coefficients=coefficients)
        home = frame.xs("home", level="site_id")
        requested_wh = run.sites["home"].load_w.to_numpy() * 0.25
        assert ((requested_wh > home["Metered_Import"]) & (home["Shared_Used"] > 0)).any()
        assert (home["Shared_Used"] <= home["Metered_Import"]).all()
        producer = frame.xs("producer", level="site_id")
        assert producer["Metered_Export"].max() == 75
        export_column = "Pooled_Injection" if pool else "Own_Export"
        np.testing.assert_array_equal(producer[export_column], producer["Metered_Export"])
    metered = sum(account.energy["Metered_Import"] for account in result.participants.values())
    np.testing.assert_array_equal(
        result.yearly["Shared_Coverage_Of_Metered_Import"], result.yearly["Shared_Used_Total_Wh"] / metered
    )
    for column in ("Site_Load_Unserved_Wh", "Site_PV_DC_Curtailed_Wh"):
        expected = sum(account.energy[column] for account in [*result.participants.values(), *result.assets.values()])
        assert (expected > 0).all()
        np.testing.assert_array_equal(result.yearly[column], expected)
        assert result.totals[column.lower()] == expected.sum()
    assert_closure(result)


# A home that sells from its battery.
EXPORTER = {
    "id": "exporter",
    "n_modules": 12,
    "annual_consumption_kwh": 1000,
    "battery_kwh": 5,
    "tariff": {**TOU, "export_prices": {"off_peak": 0.06, "peak": 0.08}},
    "export": {"prices": {"peak": 0.31}},
    "smart_charging": {
        "mode": "fixed_target",
        "charge_periods": ["off_peak"],
        "discharge_periods": ["peak"],
        "export_periods": ["peak"],
        "target_usable_fraction": 0.6,
        "grid_charge_efficiency": 0.9,
    },
}


def _assert_same_accounts(one, other):
    """Both results' accounts, totals and yearly tables, to the last bit."""
    assert one.totals == other.totals
    pd.testing.assert_frame_equal(one.yearly, other.yearly, check_exact=True)
    assert one.yearly.attrs == other.yearly.attrs
    assert list(one.settlement_totals) == list(other.settlement_totals)
    for year, totals in one.settlement_totals.items():
        pd.testing.assert_frame_equal(totals, other.settlement_totals[year], check_exact=True)
        assert totals.attrs == other.settlement_totals[year].attrs
    for group in ("participants", "assets"):
        accounts, others = getattr(one, group), getattr(other, group)
        assert list(accounts) == list(others)
        for key, account in accounts.items():
            for field in dataclasses.fields(account):
                left, right = getattr(account, field.name), getattr(others[key], field.name)
                if isinstance(left, pd.DataFrame):
                    pd.testing.assert_frame_equal(left, right, check_exact=True)
                    assert repr(left.attrs) == repr(right.attrs)
                else:
                    assert repr(left) == repr(right), (key, field.name)


@pytest.mark.parametrize("allocation", ["fixed", "proportional"])
@pytest.mark.parametrize("pooled", ["all", "pv", "none"])
def test_years_in_arrays_give_the_accounts_of_years_in_frames(limited_case, allocation, pooled, offline_deps, trina):
    """The years whose frames nobody keeps never become a frame: with ten sites their sums add in another order."""
    raw = deepcopy(limited_case)
    raw["community"].update(
        projection_years=3,
        allocation=allocation,
        pool_participant_export=pooled != "none",
        pool_battery_export=pooled == "all",
    )
    homes = [{"id": f"home-{n}", "annual_consumption_kwh": 1500 + 210 * n} for n in range(9)]
    raw["participants"] += [deepcopy(EXPORTER), *homes]
    raw["assets"] = [
        {"id": "roof", "n_modules": 9, "ownership": {"home-1": 0.4, "home-2": 0.6}, "costs": deepcopy(ZERO_PV_COSTS)},
        {"id": "field", "n_modules": 5, "ownership": "external", "costs": deepcopy(ZERO_PV_COSTS)},
    ]
    for participant in raw["participants"]:
        participant.pop("coefficient", None)
        if allocation == "fixed":
            participant["coefficient"] = 1.0 / len(raw["participants"])
    run = run_community(parse_community_config(raw), deps=offline_deps, settle_later_years=False)
    arrays, frames = price_community(run), price_community(run, retain_year_frames=True)
    assert list(arrays.ledgers) == [1] and list(frames.ledgers) == [1, 2, 3]
    _assert_same_accounts(arrays, frames)
    column = "Pooled_Battery_PV_Origin" if pooled == "all" else "Own_Battery_PV_Origin"
    assert (arrays.participants["exporter"].energy[column] > 0).all()


def test_retention_reordering_and_battery_pooling_without_battery_export_are_bit_identical(offline_deps, trina):
    raw = {
        "community": {
            **SHARED,
            "projection_years": 3,
        },
        "participants": [
            {"id": "z", "annual_consumption_kwh": 3500, "n_modules": 8, "tariff": deepcopy(TOU)},
            {"id": "a", "annual_consumption_kwh": 2500},
        ],
        "assets": [{"id": "roof", "n_modules": 8, "ownership": {"a": 0.7, "z": 0.3}, "costs": deepcopy(ZERO_PV_COSTS)}],
    }
    parsed = parse_community_config(raw)
    run = run_community(parsed, deps=offline_deps)
    assert list(run.settlements) == [1]
    assert list(run.settlement_totals) == [1, 2, 3]
    for year, frame in iter_settlements(run):
        pd.testing.assert_frame_equal(
            frame.drop(columns="Coefficient").groupby(level=["site_type", "site_id"]).sum(),
            run.settlement_totals[year],
            check_exact=True,
        )
    result = price_community(run)
    assert list(result.settlements) == list(result.ledgers) == [1]
    assert list(result.interval_closure) == [1]
    full = price_community(run, retain_year_frames=True)
    assert list(full.settlements) == list(full.ledgers) == [1, 2, 3]
    assert list(full.interval_closure) == [1, 2, 3]
    pd.testing.assert_frame_equal(result.yearly, full.yearly, check_exact=True)
    # The facade settles each later year once, while pricing it.
    once = price_community(run_community(parsed, deps=offline_deps, settle_later_years=False))
    pd.testing.assert_frame_equal(once.yearly, result.yearly, check_exact=True)
    assert once.totals == result.totals
    assert list(once.settlement_totals) == [1, 2, 3]
    for year, totals in run.settlement_totals.items():
        pd.testing.assert_frame_equal(once.settlement_totals[year], totals, check_exact=True)
    raw["participants"].reverse()
    raw["assets"][0]["ownership"] = {"z": 0.3, "a": 0.7}
    raw["community"]["pool_battery_export"] = True
    reordered = price_community(run_community(parse_community_config(raw), deps=offline_deps))
    assert result.settlements[1].xs("z", level="site_id")["Pooled_Injection"].sum() > 0
    assert reordered.totals == result.totals
    pd.testing.assert_frame_equal(reordered.yearly, result.yearly, check_exact=True)
    pd.testing.assert_frame_equal(reordered.settlements[1], result.settlements[1], check_exact=True)
    pd.testing.assert_frame_equal(reordered.ledgers[1], result.ledgers[1], check_exact=True)
    for year in result.settlement_totals:
        pd.testing.assert_frame_equal(
            reordered.settlement_totals[year], result.settlement_totals[year], check_exact=True
        )
    for key in result.participants:
        pd.testing.assert_frame_equal(
            reordered.participants[key].yearly, result.participants[key].yearly, check_exact=True
        )
        pd.testing.assert_frame_equal(
            reordered.participants[key].cashflows, result.participants[key].cashflows, check_exact=True
        )
        assert reordered.participants[key].benefit_parts == result.participants[key].benefit_parts
    assert_closure(result, atol=1e-7)


@pytest.mark.parametrize("pool", [False, True])
def test_participant_export_sold_once_and_assets_pay_tariff_imports(pool, offline_deps, trina):
    raw = {
        "community": {
            **SHARED,
            "projection_years": 2,
            "pool_participant_export": pool,
        },
        "participants": [
            {"id": "producer", "n_modules": 20, "annual_consumption_kwh": 1000, "tariff": deepcopy(TOU)},
            {"id": "load", "annual_consumption_kwh": 4000},
        ],
        "assets": [
            {
                "id": "roof",
                **{
                    key: deepcopy(TWO_INVERTERS[key])
                    for key in ("pv_arrays", "inverters", "pv_strings", "electrical_environment", "electrical_fidelity")
                },
                "ownership": {"producer": 0.25, "load": 0.75},
                "tariff": deepcopy(TOU),
            }
        ],
    }
    run = run_community(parse_community_config(raw), deps=offline_deps)
    result = price_community(run, retain_year_frames=True)
    producer = result.participants["producer"]
    assert producer.alone_cashflows["Revenue_Export"].sum() > 0
    if pool:
        assert (producer.cashflows["Revenue_Export"] == 0).all()
        assert producer.cashflows["Revenue_Shared_Energy"].sum() > 0
        assert producer.cashflows["Revenue_Surplus"].sum() > 0
    else:
        np.testing.assert_array_equal(producer.cashflows["Revenue_Export"], producer.alone_cashflows["Revenue_Export"])
        assert (producer.cashflows[["Revenue_Shared_Energy", "Revenue_Surplus"]] == 0).all().all()
    asset = result.assets["roof"]
    assert asset.energy["Metered_Import"].sum() > 0
    assert asset.cashflows["Cost_Import"].sum() > 0
    assert asset.yearly["Fixed_Charge"].iloc[0] == 365 * TOU["fixed_charge_per_day"]
    for year, ledger in result.ledgers.items():
        # Interval and annual weighted tariff totals agree to floating precision.
        first_prices = ledger.xs("roof", level="site_id")["Supplier_Import_Cost"].sum()
        assert asset.yearly["Import_Cost"].iloc[year - 1] == pytest.approx(first_prices, rel=0, abs=1e-10)
    assert_closure(result, atol=1e-7)


@pytest.mark.parametrize("pool_pv,pool_battery", [(False, False), (True, False), (True, True)])
def test_community_battery_export_is_priced_once(pool_pv, pool_battery, limited_case, offline_deps, trina):
    limited_case["community"].update(pool_participant_export=pool_pv, sell_price_inflation=0.03)
    if pool_battery:
        limited_case["community"]["pool_battery_export"] = True
    exporter = deepcopy(EXPORTER)
    limited_case["participants"].append(exporter)
    parsed = parse_community_config(limited_case)
    run = run_community(parsed, deps=offline_deps)
    result = price_community(run, retain_year_frames=True)
    assert build_result(run, result).provenance["community"]["pool_battery_export"] is pool_battery
    producer = result.participants["exporter"]
    app = App(
        {**parsed.community.shared.app_payload(), **{key: value for key, value in exporter.items() if key != "id"}}
    )
    app.simulate()
    pd.testing.assert_frame_equal(producer.alone_cashflows, app._artifacts.cost_projection, check_exact=True)
    site = run.sites["exporter"]
    assert site.tariff is not None
    for year, settlement in result.settlements.items():
        assert_settlement_closure(settlement)
        meter = site.meters[year - 1]
        export_wh = np.asarray(meter.export_wh)
        battery_wh = np.asarray(meter.battery_export_wh)
        pv_wh = export_wh - battery_wh
        assert np.any((battery_wh > 0) & (pv_wh > 0))
        own_pv = np.zeros_like(pv_wh) if pool_pv else pv_wh
        own_battery = np.zeros_like(battery_wh) if pool_battery else battery_wh
        pooled_wh = export_wh if pool_battery else pv_wh if pool_pv else np.zeros_like(pv_wh)
        rows = settlement.xs("exporter", level="site_id")
        np.testing.assert_array_equal(rows["Pooled_Injection"], pooled_wh)
        np.testing.assert_array_equal(rows["Own_PV_Export"], own_pv)
        np.testing.assert_array_equal(rows["Own_Battery_Export"], own_battery)

        interval = result.ledgers[year].xs("exporter", level="site_id")
        pv_revenue = own_pv * site.tariff.export_price_per_kwh / 1000
        battery_revenue = own_battery * 0.31 / 1000
        np.testing.assert_allclose(interval["Own_Export_Revenue"], pv_revenue + battery_revenue, rtol=0, atol=1e-12)
        np.testing.assert_allclose(interval["Shared_Energy_Receipt"], rows["Attributed_Shared_Used"] * 0.10 / 1000)
        np.testing.assert_allclose(interval["Surplus_Revenue"], rows["Attributed_Surplus"] * 0.04 / 1000)
        assert bool(interval["Shared_Energy_Receipt"].sum() > 0) is pool_pv
        assert bool(interval["Surplus_Revenue"].sum() > 0) is pool_pv

        bill = producer.yearly.iloc[year - 1]
        assert bill["PV_Export_kWh"] == pytest.approx(own_pv.sum() / 1000)
        assert bill["Battery_Export_kWh"] == pytest.approx(own_battery.sum() / 1000)
        assert bill["Export_kWh"] == bill["PV_Export_kWh"] + bill["Battery_Export_kWh"]
        assert bill["PV_Export_Revenue"] == pytest.approx(pv_revenue.sum())
        assert bill["Battery_Export_Revenue"] == pytest.approx(battery_revenue.sum())
        assert bill["Export_Revenue"] == bill["PV_Export_Revenue"] + bill["Battery_Export_Revenue"]
        app_year = app._artifacts.yearly_df.iloc[year - 1]
        assert bill["PV_Production_kWh"] == app_year["PV_Production_kWh"]
        app_flows = app._artifacts.projection.priced_flows[year - 1]
        assert not app_flows["Netted_At_Meter"][app_flows["Battery_AC_Export"] > 0].any()
        pv_origin = app_year["PV_Origin_Battery_AC_Export_kWh"]
        grid_origin = app_year["Grid_Origin_Battery_AC_Export_kWh"]
        assert pv_origin > 0 and grid_origin > 0
        unattributed = app_year["Battery_Export_kWh"] - (pv_origin + grid_origin)
        if year == 1:
            assert unattributed > 0
        else:
            assert unattributed == pytest.approx(0, rel=0, abs=1e-10)
        for source, expected_kwh in (
            ("PV_Origin", pv_origin),
            ("Grid_Origin", grid_origin),
            ("Unattributed", unattributed),
        ):
            assert rows[f"Pooled_Battery_{source}"].sum() / 1000 == pytest.approx(
                expected_kwh if pool_battery else 0, rel=0, abs=1e-10
            )
            settled_kwh = rows[f"Own_Battery_{source}"].sum() / 1000
            assert settled_kwh == pytest.approx(0 if pool_battery else expected_kwh, rel=0, abs=1e-10)
            if source != "Unattributed":
                assert bill[f"{source}_Battery_AC_Export_kWh"] == settled_kwh
        cashflow = producer.cashflows.iloc[year - 1]
        sell_factor = 1.03 ** (year - 1)
        assert cashflow["Revenue_Export"] == bill["Export_Revenue"] * sell_factor
        alone = producer.alone_cashflows.iloc[year - 1]
        expected_lost_export = (
            ((pv_wh - own_pv) @ site.tariff.export_price_per_kwh + (battery_wh - own_battery).sum() * 0.31)
            / 1000
            * sell_factor
        )
        assert cashflow["Revenue_Export"] == pytest.approx(alone["Revenue_Export"] - expected_lost_export, abs=1e-9)
    if not pool_pv:
        assert producer.community_benefit == pytest.approx(0.0, abs=1e-9)
    assert_closure(result, atol=1e-7)


def test_network_credit_includes_supplier_fixed_part_but_excludes_shared_network(offline_deps):
    raw = {
        "community": {
            **SHARED,
            "projection_years": 2,
            "shared_network_charge": 100,
        },
        "participants": [
            {
                "id": "home",
                "annual_consumption_kwh": 300,
                "tariff": {**deepcopy(TOU), "annual_network_credit": deepcopy(CREDIT)},
                "reference_tariff": {
                    **deepcopy(FLAT_REFERENCE),
                    "annual_network_credit": deepcopy(CREDIT),
                    "schedule": TOU["schedule"],
                },
            }
        ],
        "assets": [{"id": "roof", "n_modules": 60, "ownership": "external", "costs": deepcopy(ZERO_PV_COSTS)}],
    }
    run = run_community(parse_community_config(raw), deps=offline_deps)
    result = price_community(run)
    account = result.participants["home"]
    assert account.cashflows["Cost_Shared_Network"].iloc[0] > CREDIT["amount_per_year"]
    supplier_wh = result.settlements[1].xs("home", level="site_id")["Supplier_Import"].to_numpy()
    tariff = run.sites["home"].tariff
    expected_charge = (
        float(np.sum(supplier_wh / 1000 * tariff.network_price_per_kwh)) + CREDIT["network_fixed_per_year"]
    )
    assert account.yearly["Network_Charge"].iloc[0] == pytest.approx(expected_charge, abs=1e-9)
    assert account.yearly["Network_Credit"].iloc[0] == pytest.approx(
        min(CREDIT["amount_per_year"], expected_charge), abs=1e-9
    )
    np.testing.assert_array_equal(
        account.cashflows["Cost_No_Sys_Network_Credit"], account.alone_cashflows["Cost_No_Sys_Network_Credit"]
    )
    assert account.cashflows["Network_Credit_Change"].iloc[0] < 0
    np.testing.assert_allclose(
        account.cashflows["Network_Credit_Change"],
        account.cashflows["Cost_Network_Credit"] - account.alone_cashflows["Cost_Network_Credit"],
        rtol=0,
        atol=1e-9,
    )
    assert_closure(result)


def test_settlement_rows_out_of_site_order_are_refused():
    run = tiny_run()
    frame = run.settlements[1]
    with pytest.raises(ValueError, match="same sites in the same order"):
        price_settlement(run, 1, frame.iloc[::-1])
    # Two intervals with one site's rows swapped between them: the site order
    # repeats, but each interval's rows are no longer together.
    later = frame.rename(index=lambda stamp: stamp + pd.Timedelta(minutes=15), level="interval")
    rows = list(pd.concat([frame, later]).index)
    width = len(frame)
    rows[1], rows[width + 1] = (rows[width + 1][0], *rows[1][1:]), (rows[1][0], *rows[width + 1][1:])
    misaligned = pd.concat([frame, later]).set_axis(pd.MultiIndex.from_tuples(rows, names=frame.index.names))
    with pytest.raises(ValueError, match="same sites in the same order"):
        price_settlement(run, 1, misaligned)
    with pytest.raises(ValueError, match="retain_settlement_frames needs settle_later_years"):
        run_community(run.config, retain_settlement_frames=True, settle_later_years=False)


def test_grid_charge_cost_covers_only_the_import_left_after_sharing(limited_case, offline_deps):
    # The battery charges in the daytime period, when the shared roof covers most of the import (#631).
    del limited_case["participants"][0]["export"]
    limited_case["participants"][0].update(
        n_modules=1,
        battery_kwh=10,
        tariff=deepcopy(TOU),
        smart_charging={
            "mode": "fixed_target",
            "charge_periods": ["peak"],
            "discharge_periods": ["off_peak"],
            "target_usable_fraction": 1.0,
            "grid_charge_efficiency": 0.95,
        },
    )
    parsed = parse_community_config(limited_case)
    alone = price_community(run_community(parsed, deps=offline_deps)).participants["home"].yearly
    limited_case["assets"] = [
        {"id": "roof", "n_modules": 20, "costs": deepcopy(ZERO_PV_COSTS), "ownership": "external"}
    ]
    run = run_community(parse_community_config(limited_case), deps=offline_deps)
    result = price_community(run)
    bills = result.participants["home"].yearly
    site = run.sites["home"]
    for year, settlement in result.settlements.items():
        supplier_wh = settlement.xs("home", level="site_id")["Supplier_Import"].to_numpy()
        metered_wh = np.asarray(site.meters[year - 1].import_wh)
        charge_w = site.projection.priced_flows[year - 1]["Grid_AC_To_Battery"]
        share = np.divide(supplier_wh, metered_wh, out=np.zeros_like(metered_wh), where=metered_wh > 0)
        expected = (charge_w * share * site.tariff.import_price_per_kwh).sum() / 4000
        row = bills.iloc[year - 1]
        assert row["Grid_Charge_Cost"] == pytest.approx(expected, rel=1e-9)
        assert 0 < row["Grid_Charge_Cost"] <= row["Import_Cost"]
        assert row["Grid_Charge_Cost"] < alone["Grid_Charge_Cost"].iloc[year - 1]

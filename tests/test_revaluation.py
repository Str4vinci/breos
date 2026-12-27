"""App.revalue re-prices a finished run, or re-simulates when prices change the dispatch (#183, #393)."""

from dataclasses import replace

import pytest

from breos import App
from breos.app import REVALUATION_KEYS
from breos.pv_modules import MODULES, get_module
from tests.offline_app import (
    BASE,
    CREDIT,
    FLAT_REFERENCE,
    MONTH_REFERENCE,
    TOU,
    TOU_REFERENCE,
    assert_fields_close,
    offline_weather,
    result_fields,
    revalue_offline,
    simulate_offline,
)
from tests.test_tariff_month_seasons import SEASONAL_TARIFF
from tools.generate_app_golden import SCENARIOS

SMART = {
    "mode": "fixed_target",
    "target_usable_fraction": 0.6,
    "charge_periods": ["off_peak"],
    "discharge_periods": ["peak"],
    "grid_charge_efficiency": 0.95,
    "grid_import_limit_w": 5000,
}
FLAT_CHANGES = {
    "costs": {"storage_cost_per_kwh": 250.0, "electricity_cost": 0.31},
    "discount_rate": 0.05,
    "inflation_rate": 0.025,
    "replacement_cost_learning": 0.02,
}
TOU_PRICES = {"tariff": {"import_prices": {"peak": 0.33, "off_peak": 0.09}, "fixed_charge_per_day": 0.4}}
# Bundled Portuguese schedules at 15 minutes; the weekly ones have half-hour
# boundaries. The tri-hourly prices are illustrative.
TRI_PRICES = {"peak": 0.31, "mid_peak": 0.17, "off_peak": 0.10}
DAILY_TRI = {**TOU, "schedule": "pt_mainland_2026_daily_tri", "import_prices": TRI_PRICES}
WEEKLY_BI = {**TOU, "schedule": "pt_mainland_2026_weekly_bi", "import_prices": {"peak": 0.26, "off_peak": 0.12}}
WEEKLY_TRI = {**TOU, "schedule": "pt_mainland_2026_weekly_tri", "import_prices": TRI_PRICES}
# The annual network credit for the weekly tri-hourly schedule.
TRI_CREDIT = {**CREDIT, "network_import_prices": {"peak": 0.0888, "mid_peak": 0.0520, "off_peak": 0.0311}}
# Native and BLAST aging, each with a pack replacement inside the three years.
GREEDY_15MIN = {
    "native": {**SCENARIOS["native_15min_replacement"], "execution_backend": "auto"},
    "blast": {**SCENARIOS["blast_15min_replacement"], "execution_backend": "auto"},
}
# From the stored run's prices to the new ones: a first schedule, another
# schedule, a Module 3-style custom schedule with month seasons, and a
# reference tariff added, kept and removed.
SCHEDULE_CHANGES = {
    "flat_to_daily_bi": ({}, {"tariff": TOU}),
    "daily_bi_to_daily_tri": ({"tariff": TOU}, {"tariff": DAILY_TRI}),
    "daily_bi_to_weekly_bi_with_a_reference": (
        {"tariff": TOU},
        {"tariff": WEEKLY_BI, "reference_tariff": FLAT_REFERENCE},
    ),
    "weekly_bi_to_weekly_tri_under_a_reference": (
        {"tariff": WEEKLY_BI, "reference_tariff": FLAT_REFERENCE},
        {"tariff": WEEKLY_TRI},
    ),
    "weekly_tri_to_quarterly_without_the_reference": (
        {"tariff": WEEKLY_TRI, "reference_tariff": FLAT_REFERENCE},
        # A table merges key by key, so the bundled schedule is removed.
        {"tariff": {**SEASONAL_TARIFF, "schedule": None}, "reference_tariff": None},
    ),
    # Annual network credits added, replaced and removed (#375).
    "daily_bi_to_weekly_tri_with_a_credit": (
        {"tariff": TOU},
        {"tariff": {**WEEKLY_TRI, "annual_network_credit": TRI_CREDIT}},
    ),
    "daily_bi_with_a_credit_to_weekly_tri_with_one": (
        {"tariff": {**TOU, "annual_network_credit": CREDIT}},
        {"tariff": {**WEEKLY_TRI, "annual_network_credit": TRI_CREDIT}},
    ),
    "daily_bi_with_a_credit_to_weekly_tri_without": (
        {"tariff": {**TOU, "annual_network_credit": CREDIT}},
        {"tariff": {**WEEKLY_TRI, "annual_network_credit": None}},
    ),
}


def _merge(base, changes):
    from breos.app import _revalued_config

    return _revalued_config(base, changes)


@pytest.fixture(scope="module")
def flat_app():
    return simulate_offline(BASE)


@pytest.fixture(scope="module")
def tou_app():
    return simulate_offline({**BASE, "tariff": TOU})


@pytest.fixture(scope="module")
def smart_app():
    return simulate_offline({**BASE, "tariff": TOU, "smart_charging": SMART})


def test_flat_prices_are_repriced_to_the_floats_of_a_new_run(flat_app):
    revalued = revalue_offline(flat_app, FLAT_CHANGES)
    assert revalued["provenance"]["revaluation"] == {"method": "repriced", "changed_keys": sorted(FLAT_CHANGES)}
    fresh = simulate_offline(_merge(BASE, FLAT_CHANGES)).result()
    assert result_fields(revalued) == result_fields(fresh)
    assert revalued["npv_savings"] != flat_app.result()["npv_savings"]
    # The original run is left as it was.
    assert flat_app.result()["provenance"].get("revaluation") is None


def test_tou_prices_are_repriced_by_period(tou_app):
    revalued = revalue_offline(tou_app, TOU_PRICES)
    assert revalued["provenance"]["revaluation"]["method"] == "repriced"
    fresh = simulate_offline(_merge({**BASE, "tariff": TOU}, TOU_PRICES)).result()
    assert_fields_close(result_fields(revalued), result_fields(fresh), rel=1e-12)
    assert revalued["grid_import_cost_year1_prices"] != tou_app.result()["grid_import_cost_year1_prices"]


def test_smart_charging_on_an_unchanged_schedule_is_repriced(smart_app):
    # Fixed-target instructions follow the periods, not the prices, so the
    # dispatch cannot change.
    revalued = revalue_offline(smart_app, TOU_PRICES)
    assert revalued["provenance"]["revaluation"]["method"] == "repriced"
    fresh = simulate_offline(_merge({**BASE, "tariff": TOU, "smart_charging": SMART}, TOU_PRICES)).result()
    assert_fields_close(result_fields(revalued), result_fields(fresh), rel=1e-12)


@pytest.fixture(scope="module", params=sorted(GREEDY_15MIN))
def greedy_runs(request):
    """Stored greedy runs for one degradation model, simulated once per starting price set."""
    return GREEDY_15MIN[request.param], {}


@pytest.mark.parametrize("case", sorted(SCHEDULE_CHANGES))
def test_a_greedy_run_is_priced_on_a_new_schedule_from_its_step_flows(greedy_runs, case):
    # Greedy dispatch never reads the tariff, so the stored per-step import
    # and export of every year price on any schedule.
    base, apps = greedy_runs
    start, changes = SCHEDULE_CHANGES[case]
    config = _merge(base, start)
    key = repr(sorted(start))
    if key not in apps:
        apps[key] = simulate_offline(config)
    revalued = revalue_offline(apps[key], changes)
    assert revalued["provenance"]["revaluation"] == {"method": "repriced_by_step", "changed_keys": sorted(changes)}
    # The year loop's own sums over the same flows: the floats of a new run.
    fresh = simulate_offline(_merge(config, changes)).result()
    assert result_fields(revalued) == result_fields(fresh)


def test_a_pv_only_run_is_priced_on_a_new_schedule_from_its_step_flows():
    config = {**GREEDY_15MIN["native"], "battery_kwh": 0, "tariff": TOU}
    revalued = revalue_offline(simulate_offline(config), {"tariff": WEEKLY_TRI})
    assert revalued["provenance"]["revaluation"]["method"] == "repriced_by_step"
    assert result_fields(revalued) == result_fields(simulate_offline({**config, "tariff": WEEKLY_TRI}).result())


def test_a_greedy_run_keeps_step_flows_for_every_year_and_each_unchanging_flow_once():
    app = simulate_offline({**GREEDY_15MIN["native"], "tariff": TOU})
    flows = app._artifacts.projection.priced_flows
    assert len(flows) == 3
    steps = len(app.timeseries())
    assert {len(values) for year in flows for values in year.values()} == {steps}
    # The load and the zero grid charge are one array across the years.
    for column in ("Houseload", "Grid_AC_To_Battery"):
        assert flows[0][column] is flows[1][column] is flows[2][column]
    assert not flows[0]["Grid_AC_To_Battery"].any()
    assert flows[0]["Import_From_Grid"] is not flows[1]["Import_From_Grid"]


@pytest.mark.parametrize(
    "smart", [SMART, {"mode": "discharge_only", "discharge_periods": ["peak"]}], ids=["fixed_target", "discharge_only"]
)
def test_a_new_schedule_simulates_a_smart_charging_run_again(smart):
    # Instructions follow the tariff's periods, so a new calendar moves the
    # dispatch, and the run keeps no step flows to price it from.
    config = {**GREEDY_15MIN["native"], "projection_years": 1, "tariff": TOU, "smart_charging": smart}
    app = simulate_offline(config)
    assert app._artifacts.projection.priced_flows is None
    changes = {"tariff": {"schedule": "pt_mainland_2026_weekly_bi"}}
    revalued = revalue_offline(app, changes)
    assert revalued["provenance"]["revaluation"]["method"] == "resimulated"
    assert result_fields(revalued) == result_fields(simulate_offline(_merge(config, changes)).result())


# Four winter days on which the daily-persistence planner buys off-peak energy.
DAILY_PERSISTENCE = {
    **{key: value for key, value in BASE.items() if key != "projection_years"},
    "tariff": TOU,
    "period": {"start": "2025-01-10", "end": "2025-01-14"},
    "smart_charging": {
        "mode": "daily_persistence",
        "charge_periods": ["off_peak"],
        "discharge_periods": ["peak"],
        "grid_charge_efficiency": 0.95,
        "target_levels": 3,
        "soc_states": 3,
    },
}


@pytest.fixture(scope="module")
def daily_persistence_app():
    return simulate_offline(DAILY_PERSISTENCE)


@pytest.mark.parametrize(
    ("start", "changes"),
    [
        ({}, {"reference_tariff": TOU_REFERENCE}),
        ({}, {"reference_tariff": FLAT_REFERENCE}),
        ({}, {"reference_tariff": MONTH_REFERENCE}),
        ({"reference_tariff": TOU_REFERENCE}, {"reference_tariff": None}),
        ({}, {"tariff": {"annual_network_credit": CREDIT}}),
    ],
    ids=["bundled_reference", "flat_reference", "month_reference", "reference_removed", "network_credit"],
)
def test_prices_the_planner_never_reads_are_repriced_under_daily_persistence(daily_persistence_app, start, changes):
    # The planner reads only the system tariff's energy prices, so the
    # reference and the network credit never change its dispatch.
    config = {**DAILY_PERSISTENCE, **start}
    app = simulate_offline(config) if start else daily_persistence_app
    revalued = revalue_offline(app, changes)
    assert revalued["provenance"]["revaluation"]["method"] == "repriced"
    assert revalued["provenance"]["smart_charging"] == app.result()["provenance"]["smart_charging"]
    assert_fields_close(result_fields(revalued), result_fields(simulate_offline(_merge(config, changes)).result()))


def test_a_tariff_removed_is_repriced_at_flat_prices(tou_app, flat_app):
    revalued = revalue_offline(tou_app, {"tariff": None})
    assert revalued["provenance"]["revaluation"]["method"] == "repriced"
    assert result_fields(revalued) == result_fields(simulate_offline({**BASE, "tariff": None}).result())


@pytest.mark.parametrize("changes", [{"battery_kwh": 3.0}, {"projection_years": 5}, {"location": "lisbon"}])
def test_keys_that_change_the_simulation_are_refused(flat_app, changes):
    with pytest.raises(ValueError, match=f"changes prices only, and {next(iter(changes))} is not a price key"):
        revalue_offline(flat_app, changes)


def test_revaluation_keys_are_the_prices():
    assert REVALUATION_KEYS == {
        "battery_inverter_lifetime_years",
        "battery_replacement_cost",
        "cost_preset",
        "costs",
        "currency",
        "discount_rate",
        "export",
        "import_price_escalation",
        "inflation_rate",
        "inverter_lifetime_years",
        "loan",
        "om_escalation",
        "reference_tariff",
        "terminal_value",
        "replacement_cost_learning",
        "sell_price_inflation",
        "support",
        "tariff",
        "tariff_change",
        "vehicle",
    }


def test_revalue_needs_a_run():
    with pytest.raises(RuntimeError, match="simulate"):
        App(BASE).revalue({"discount_rate": 0.05})


def test_an_unknown_key_is_named(flat_app):
    with pytest.raises(ValueError, match="Unknown config key\\(s\\) for revalue\\(\\): discount"):
        revalue_offline(flat_app, {"discount": 0.05})


def test_a_price_list_is_replaced_whole(tou_app):
    # Merged key by key, "all" would sit beside peak and off_peak and never apply.
    changes = {"tariff": {"import_prices": {"all": 0.2}}}
    revalued = revalue_offline(tou_app, changes)
    fresh = simulate_offline({**BASE, "tariff": {**TOU, "import_prices": {"all": 0.2}}}).result()
    assert_fields_close(result_fields(revalued), result_fields(fresh), rel=1e-12)
    assert revalued["npv_savings"] != tou_app.result()["npv_savings"]


def test_none_removes_a_key_so_flat_prices_can_give_way_to_a_tariff():
    flat = simulate_offline({**BASE, "costs": {"electricity_cost": 0.24}})
    revalued = revalue_offline(flat, {"costs": {"electricity_cost": None}, "tariff": TOU})
    assert revalued["provenance"]["revaluation"]["method"] == "repriced_by_step"
    assert result_fields(revalued) == result_fields(simulate_offline({**BASE, "costs": {}, "tariff": TOU}).result())


def test_a_revalued_result_shares_nothing_with_the_run():
    app = simulate_offline(BASE)
    before = result_fields(app.result())
    revalued = revalue_offline(app, {"discount_rate": 0.06})
    revalued["degradation"]["engine"] = "edited"
    revalued["pv_loss_waterfall"]["stages"].clear()
    revalued["provenance"]["execution"]["backend"] = "edited"
    app.result()["degradation"]["engine"] = "edited too"
    unchanged = revalue_offline(app, {})
    # No change gives back the run.
    assert unchanged["provenance"]["revaluation"] == {"method": "repriced", "changed_keys": []}
    assert result_fields(unchanged) == before


def test_none_in_a_new_table_removes_nothing(flat_app):
    revalued = revalue_offline(flat_app, {"costs": {"storage_cost_per_kwh": None}})
    assert result_fields(revalued) == result_fields(flat_app.result())


@pytest.mark.parametrize("arrays", [False, True])
def test_revalue_and_repeat_simulation_keep_the_original_module_after_a_catalogue_edit(monkeypatch, arrays):
    name = "RevaluationTestModule"
    original = get_module("Suntech_STP550S_STC")
    monkeypatch.setitem(MODULES, name, original)
    config = {**BASE, "projection_years": 1, "battery_kwh": 0}
    if arrays:
        config["pv_arrays"] = [{"modules": 4}, {"modules": 4, "module": name}]
    else:
        config["pv_module"] = name
    app = simulate_offline(config)
    initial = result_fields(app.result())
    monkeypatch.setitem(MODULES, name, replace(original, Mpp=original.Mpp * 0.9, Imp=original.Imp * 0.9))

    fresh = simulate_offline(config).result()
    assert fresh["pv_kwp"] != app.result()["pv_kwp"]
    assert fresh["pv_dc_generation_kwh"] != app.result()["pv_dc_generation_kwh"]
    assert result_fields(app.revalue({})) == initial

    monkeypatch.delitem(MODULES, name)
    with offline_weather():
        app.simulate()
    assert result_fields(app.result()) == initial


def test_revalue_that_resimulates_uses_the_original_array_modules(monkeypatch):
    name = "RevaluationTestModule"
    monkeypatch.setitem(MODULES, name, get_module("Suntech_STP550S_STC"))
    config = {
        **BASE,
        "projection_years": 1,
        "resolution": "15min",
        "pv_arrays": [{"modules": 4}, {"modules": 4, "module": name}],
        "tariff": TOU,
        "smart_charging": SMART,
    }
    app = simulate_offline(config)
    fresh = simulate_offline({**config, "tariff": DAILY_TRI}).result()

    monkeypatch.delitem(MODULES, name)
    revalued = revalue_offline(app, {"tariff": DAILY_TRI})

    assert revalued["provenance"]["revaluation"]["method"] == "resimulated"
    assert_fields_close(result_fields(revalued), result_fields(fresh))


@pytest.mark.parametrize(
    ("smart_charging", "method"),
    [(SMART, "resimulated"), ({"mode": "disabled"}, "repriced_by_step")],
    ids=["fixed_target", "disabled"],
)
def test_a_site_limited_run_is_revalued_on_a_new_schedule(smart_charging, method):
    # A site limit keeps step flows for billing. Fixed-target charging uses
    # the tariff schedule for dispatch and needs a fresh simulation.
    config = {
        **BASE,
        "resolution": "15min",
        "tariff": TOU,
        "smart_charging": smart_charging,
        # Below the load's 1.08 kW peak, so the limit binds on some steps.
        "export": {"site_import_limit_kva": 0.75},
    }
    revalued = revalue_offline(simulate_offline(config), {"tariff": WEEKLY_BI})
    assert revalued["provenance"]["revaluation"]["method"] == method
    assert result_fields(revalued) == result_fields(simulate_offline({**config, "tariff": WEEKLY_BI}).result())

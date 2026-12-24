"""The PV or hybrid inverter is replaced at the end of its life (ADR 0003 E15)."""

import numpy as np
import pandas as pd
import pytest

from breos import optimization
from breos.app_config import build_costs_dict, inverter_lifetime_arguments, resolve_app_config
from breos.cli import _SWEEP_PRICE_KEYS
from breos.economics import CostParams, calculate_costs, cost_analysis_projection, inverter_replacement_years
from tests.offline_app import BASE, assert_fields_close, result_fields, revalue_offline, simulate_offline
from tests.test_community_money import assert_closure, price_community, tiny_run
from tools.generate_app_golden import SCENARIOS

AC = {
    "battery_coupling": "ac",
    "battery_inverter_ac_rating_kw": 2.5,
    "battery_inverter_efficiency": 0.95,
    "costs": {"battery_inverter_cost_per_kw": 120.0},
}


@pytest.mark.parametrize(
    "lifetime, horizon, years",
    [
        (15, 20, [15]),
        (15, 25, [15]),
        (15, 15, []),
        # One project year left is enough; none is not.
        (15, 16, [15]),
        (10, 30, [10, 20]),
        (1, 4, [1, 2, 3]),
        (40, 25, []),
        ("never", 25, []),
    ],
)
def test_an_inverter_is_replaced_while_a_project_year_is_left(lifetime, horizon, years):
    assert inverter_replacement_years(lifetime, horizon) == years


@pytest.mark.parametrize("lifetime", [0, -1, 12.5, True, "15", "always"])
def test_the_economics_refuses_a_bad_lifetime(lifetime):
    with pytest.raises(ValueError, match="whole years, at least 1, or 'never'"):
        inverter_replacement_years(lifetime, 20)


def _project(lifetime, n_years=5, costs=None, columns=None, **arguments):
    rows = pd.DataFrame(
        {
            "Year": range(1, n_years + 1),
            "Load_kWh": 4000.0,
            "Import_kWh": 1500.0,
            "Export_kWh": 900.0,
            "PV_Production_kWh": 3400.0,
            "PV_Degradation_Factor": 1.0,
            **(columns or {}),
        }
    )
    costs = costs or {
        "total_initial_cost": 3000.0,
        "electricity_cost": 0.2,
        "electricity_sold_cost": 0.05,
        "daily_power_cost": 0.3,
        "annual_operation_cost": 40.0,
        "inverter_cost": 500.0,
    }
    return cost_analysis_projection(
        rows,
        costs,
        num_years=n_years,
        inflation_rate=0.02,
        discount_rate=0.03,
        replacement_cost_learning=0.1,
        inverter_lifetime_years=lifetime,
        **arguments,
    )


def test_each_swap_costs_the_year_zero_price_with_inflation():
    never, swapped = _project("never"), _project(2)
    # Years 2 and 4 of 5; battery price learning does not apply.
    outlays = [0.0, 500.0 * 1.02**2, 0.0, 500.0 * 1.02**4, 0.0]
    assert swapped["Cost_Inverter_Replacement"].tolist() == pytest.approx(outlays)
    assert (swapped["Cost_System_Annual"] - never["Cost_System_Annual"]).tolist() == pytest.approx(outlays)
    npv = 500.0 * ((1.02 / 1.03) ** 2 + (1.02 / 1.03) ** 4)
    assert never.attrs["final_npv_savings"] - swapped.attrs["final_npv_savings"] == pytest.approx(npv)
    production = sum(3400.0 / 1.03**year for year in range(1, 6))
    assert swapped.attrs["lcoe_per_kwh"] - never.attrs["lcoe_per_kwh"] == pytest.approx(npv / production)
    assert (swapped.attrs["inverter_replacements"], swapped.attrs["total_inverter_replacement_cost"]) == (2, 1000.0)
    assert (never.attrs["inverter_replacements"], never.attrs["total_inverter_replacement_cost"]) == (0, 0.0)


@pytest.mark.parametrize("given, resolved", [(12, 12), (12.0, 12), ("never", "never")])
def test_the_config_takes_whole_years_or_never(given, resolved):
    assert resolve_app_config({**BASE, "inverter_lifetime_years": given}).cfg["inverter_lifetime_years"] == resolved


def test_the_default_life_is_15_years():
    assert resolve_app_config(BASE).cfg["inverter_lifetime_years"] == 15


@pytest.mark.parametrize("value", [0, -3, 12.5, True, "always", "Never", None, float("inf")])
def test_the_config_refuses_other_lifetimes(value):
    with pytest.raises((TypeError, ValueError), match="'inverter_lifetime_years' must be a whole number of years"):
        resolve_app_config({**BASE, "inverter_lifetime_years": value})


def test_revalue_and_a_fresh_run_agree_on_a_new_lifetime():
    app = simulate_offline({**BASE, "inverter_lifetime_years": "never"})
    revalued = revalue_offline(app, {"inverter_lifetime_years": 1})
    fresh = simulate_offline({**BASE, "inverter_lifetime_years": 1}).result()
    assert_fields_close(result_fields(revalued), result_fields(fresh), rel=1e-12)
    swaps = BASE["projection_years"] - 1
    assert swaps >= 1
    assert revalued["inverter_replacements"] == swaps
    assert revalued["npv_savings"] < app.result()["npv_savings"]
    assert revalued["provenance"]["economics"]["inverter_lifetime_years"] == 1
    paid = [row["cost_inverter_replacement"] > 0 for row in revalued["financial"][1:]]
    assert paid == [True] * swaps + [False]
    # A sweep over the lifetime re-prices one simulation too.
    assert "inverter_lifetime_years" in _SWEEP_PRICE_KEYS


@pytest.mark.parametrize("ownership", ["external", {"a": 0.7, "b": 0.3}])
def test_the_owners_of_a_community_roof_pay_for_its_inverter(ownership):
    def price(lifetime):
        run = tiny_run(years=3, ownership=ownership)
        roof = run.sites["roof"].config
        roof.cfg["inverter_lifetime_years"] = lifetime
        roof.cost_params.inverter_cost_per_kw_nobatt = 100.0
        return price_community(run)

    never, swapped = price("never"), price(1)
    outlay = swapped.assets["roof"].cashflows["Cost_Inverter_Replacement"]
    assert (outlay > 0).tolist() == [True, True, False]
    extra = swapped.assets["roof"].net_present_cost - never.assets["roof"].net_present_cost
    assert extra > 0
    for key, participant in swapped.participants.items():
        share = 0.0 if ownership == "external" else ownership.get(key, 0.0)
        assert participant.npv_savings == pytest.approx(never.participants[key].npv_savings - share * extra)
    paid_inside = 0.0 if ownership == "external" else outlay.sum()
    assert swapped.yearly["Inverter_Replacement_Cost"].sum() == pytest.approx(paid_inside)
    assert_closure(swapped)


# --- each inverter's own life -------------------------------------------------


def test_each_of_several_inverters_pays_its_share_on_its_own_schedule():
    projection = _project([(0.75, 3), (0.25, 2)])
    # 375 in year 3 of 5; 125 in years 2 and 4.
    outlays = [0.0, 125.0 * 1.02**2, 375.0 * 1.02**3, 125.0 * 1.02**4, 0.0]
    assert projection["Cost_Inverter_Replacement"].tolist() == pytest.approx(outlays)
    assert projection.attrs["inverter_replacements"] == 3
    assert projection.attrs["total_inverter_replacement_cost"] == pytest.approx(625.0)


@pytest.mark.parametrize("shares", [[], [(1, 2), (1, 2)], [(1.5, 2), (-0.5, 2)], [(float("nan"), 2)]])
def test_shares_that_are_not_one_inverter_cost_are_refused(shares):
    with pytest.raises(ValueError, match="must be non-negative and sum to 1"):
        _project(shares)


def test_a_numpy_lifetime_is_a_plain_one():
    config = {**BASE, "inverter_lifetime_years": np.int64(1)}
    plain = simulate_offline({**BASE, "inverter_lifetime_years": 1}).result()
    result = simulate_offline(config).result()
    assert result["npv_savings"] == plain["npv_savings"]
    assert type(result["provenance"]["economics"]["inverter_lifetime_years"]) is int


def test_an_inverter_without_a_life_of_its_own_takes_the_default():
    scenario = SCENARIOS["string_shading_two_inverters_h"]
    first, second = scenario["inverters"]
    total = first["nominal_power_w"] * 3
    config = {
        **scenario,
        "inverter_lifetime_years": 12,
        "inverters": [{**first, "lifetime_years": 1}, {**second, "nominal_power_w": first["nominal_power_w"] * 2}],
    }
    resolved = resolve_app_config(config)
    assert inverter_lifetime_arguments(resolved.cfg, resolved.electrical)["inverter_lifetime_years"] == [
        (first["nominal_power_w"] / total, 1),
        (first["nominal_power_w"] * 2 / total, 12),
    ]
    never = resolve_app_config({**scenario, "inverters": [{**first, "lifetime_years": "never"}, second]})
    assert inverter_lifetime_arguments(never.cfg, never.electrical)["inverter_lifetime_years"] == [
        (0.5, "never"),
        (0.5, 15),
    ]
    with pytest.raises(ValueError, match="lifetime_years' must be a whole number of years"):
        resolve_app_config({**scenario, "inverters": [{**first, "lifetime_years": 0}, second]})


def test_a_battery_inverter_with_its_own_life_leaves_the_battery_replacement():
    params = CostParams(battery_inverter_cost_per_kw=120.0)
    system = dict(
        n_modules=8,
        module_power_w=500.0,
        battery_capacity_wh=5000.0,
        cost_params=params,
        battery_coupling="ac",
        battery_inverter_ac_capacity_w=2500.0,
    )
    own = calculate_costs(battery_inverter_own_life=True, **system)
    assert own["battery_inverter_cost"] == 300.0
    assert own["replacement_inverter_cost_each"] == 0.0
    assert own["replacement_cost_each"] == 5.0 * params.battery_cost_per_kwh

    served = {"Battery_In_Service_Hours": [8760.0] * 5}
    with_battery = _project("never", costs=own, columns=served)
    on_its_own = _project("never", costs=own, columns=served, battery_inverter_lifetime_years=2)
    assert with_battery.attrs["inverter_replacements"] == 0
    assert on_its_own["Cost_Inverter_Replacement"].tolist() == pytest.approx(
        [0.0, 300.0 * 1.02**2, 0.0, 300.0 * 1.02**4, 0.0]
    )
    # Retired during year 4: the swap at the end of that year would serve nothing.
    retired = {"Battery_In_Service_Hours": [8760.0, 8760.0, 8760.0, 100.0, 0.0]}
    stopped = _project("never", costs=own, columns=retired, battery_inverter_lifetime_years=2)
    assert stopped["Cost_Inverter_Replacement"].tolist() == pytest.approx([0.0, 300.0 * 1.02**2, 0.0, 0.0, 0.0])
    assert stopped.attrs["inverter_replacements"] == 1


def test_revalue_moves_the_battery_inverter_to_its_own_life():
    app = simulate_offline({**BASE, **AC})
    result = app.result()
    assert result["battery_replacements"] >= 1
    revalued = revalue_offline(app, {"battery_inverter_lifetime_years": "never"})
    fresh = simulate_offline({**BASE, **AC, "battery_inverter_lifetime_years": "never"}).result()
    assert_fields_close(result_fields(revalued), result_fields(fresh), rel=1e-12)
    saved = result["battery_replacement_cost_t0_prices"] - revalued["battery_replacement_cost_t0_prices"]
    assert saved == pytest.approx(300.0 * result["battery_replacements"])
    assert "battery_inverter_lifetime_years" in _SWEEP_PRICE_KEYS


def test_a_configured_battery_price_stays_whole_beside_an_inverter_with_its_own_life():
    resolved = resolve_app_config(
        {**BASE, **AC, "battery_inverter_lifetime_years": 10, "battery_replacement_cost": 2000.0}
    )
    assert build_costs_dict(resolved.cfg, resolved)["replacement_cost_each"] == 2000.0


def test_a_dc_coupled_battery_has_no_inverter_life_of_its_own():
    with pytest.raises(ValueError, match="'battery_inverter_lifetime_years' describe an AC-coupled battery's own"):
        resolve_app_config({**BASE, "battery_inverter_lifetime_years": 10})


def test_the_optimizer_takes_the_battery_inverter_life(monkeypatch):
    index = pd.date_range("2026-01-05", periods=48, freq="h", tz="Europe/Lisbon")
    pv = pd.Series(np.where((index.hour >= 10) & (index.hour < 16), 1800.0, 0.0), index=index)
    monkeypatch.setattr(optimization, "calculate_pv_production_dc", lambda **kwargs: pv.copy())

    def evaluate(lifetime):
        battery = {"temperature": 20.0, "coupling": "ac", "inverter_ac_rating_kw": 2.5, "inverter_efficiency": 0.95}
        return optimization.evaluate_projected_design(
            pd.DataFrame({"temp_air": 20.0}, index=index),
            pd.DataFrame({"Load": 1000.0}, index=index),
            {
                "location": {"latitude": 41.15, "longitude": -8.61, "timezone": "Europe/Lisbon", "altitude": 100},
                "simulation": {"resolution": "h", "years_projection": 3},
                "battery": {**battery, "inverter_lifetime_years": lifetime},
                "costs": {"battery_inverter_cost_per_kw": 120.0, "inverter_replacement_labour": 50.0},
            },
            n_modules=4,
            battery_kwh=5.0,
            tilt=30.0,
            azimuth=180.0,
        )

    with_battery, own = evaluate(None), evaluate(1)
    assert with_battery.metrics["Projected_Inverter_Replacement_Cost_T0_Prices"] == 0.0
    assert own.metrics["Projected_Inverter_Replacement_Cost_T0_Prices"] == 700.0
    expected = 350.0 * (1.02 / 1.03 + (1.02 / 1.03) ** 2)
    assert with_battery.metrics["Projected_NPV"] - own.metrics["Projected_NPV"] == pytest.approx(expected)


# --- a fixed price for each inverter, and labour for its replacement -----------

FIXED = {"inverter_cost_fixed": 250.0, "inverter_replacement_labour": 180.0}


def _pv_costs(n_inverters=1, rating_w=3000.0, **prices):
    return calculate_costs(
        8,
        500.0,
        cost_params=CostParams(inverter_cost_per_kw_nobatt=48.37, **prices),
        inverter_ac_capacity_w=rating_w,
        n_inverters=n_inverters,
    )


def test_two_inverters_pay_their_own_fixed_price_and_labour():
    costs = _pv_costs(2, **FIXED)
    # 1 kW for 6 years and 2 kW for 9 years, at 48.37 per kW and 250 each.
    assert costs["inverter_cost"] == pytest.approx(3 * 48.37 + 2 * 250.0)
    projection = _project([(1 / 3, 6), (2 / 3, 9)], 20, costs)
    small, large = 48.37 + 250.0 + 180.0, 2 * 48.37 + 250.0 + 180.0
    outlays = dict.fromkeys(range(1, 21), 0.0) | {6: small, 9: large, 12: small, 18: small + large}
    assert projection["Cost_Inverter_Replacement"].tolist() == pytest.approx(
        [cost * 1.02**year for year, cost in outlays.items()]
    )
    assert projection.attrs["inverter_replacements"] == 5
    assert projection.attrs["total_inverter_replacement_cost"] == pytest.approx(2488.59)


def test_one_lifetime_is_that_of_every_inverter():
    projection = _project(2, 5, _pv_costs(3, **FIXED))
    assert projection.attrs["inverter_replacements"] == 6
    assert projection.attrs["total_inverter_replacement_cost"] == pytest.approx(2 * (3 * 48.37 + 3 * 430.0))
    with pytest.raises(ValueError, match="2 inverter lifetimes are given for the 3 inverters"):
        _project([(0.5, 2), (0.5, 3)], 5, _pv_costs(3, **FIXED))


def test_the_default_prices_keep_every_digit():
    """A 1 kW share of 3 kW is not exactly 48.37, and stays what it was."""
    outlay = _project([(1 / 3, 1), (2 / 3, "never")], 2, _pv_costs(2)).attrs["total_inverter_replacement_cost"]
    assert outlay == (1 / 3) * (48.37 * 3.0) != 48.37


def test_labour_is_paid_where_an_inverter_is_installed():
    free = {"inverter_replacement_labour": 180.0, "inverter_cost_per_kw_nobatt": 0.0}
    installed = calculate_costs(8, 500.0, cost_params=CostParams(**free))
    absent = calculate_costs(0, 500.0, cost_params=CostParams(inverter_cost_fixed=250.0, **free))
    assert (installed["inverter_count"], absent["inverter_count"], absent["inverter_cost"]) == (1, 0, 0.0)
    for costs, swaps in ((installed, 2), (absent, 0)):
        projection = _project(2, 5, costs)
        assert projection.attrs["inverter_replacements"] == swaps
        assert projection.attrs["total_inverter_replacement_cost"] == swaps * 180.0


@pytest.mark.parametrize("name", ["inverter_cost_fixed", "battery_inverter_cost_fixed", "inverter_replacement_labour"])
@pytest.mark.parametrize("value", [-1.0, float("nan"), True])
def test_the_economics_refuses_a_bad_inverter_price(name, value):
    with pytest.raises(ValueError, match=f"{name} must be a finite non-negative number"):
        calculate_costs(8, 500.0, cost_params=CostParams(**{name: value}))


@pytest.mark.parametrize("value", [0, 1.5, True])
def test_the_number_of_inverters_is_a_whole_number(value):
    with pytest.raises(ValueError, match="n_inverters must be a whole number, at least 1"):
        calculate_costs(8, 500.0, n_inverters=value)


def _ac_costs(battery_wh=5000.0, own_life=False, replacement=None, per_kw=120.0):
    return calculate_costs(
        8,
        500.0,
        battery_wh,
        CostParams(
            battery_cost_per_kwh=400.0,
            battery_inverter_cost_per_kw=per_kw,
            battery_inverter_cost_fixed=90.0,
            inverter_replacement_labour=180.0,
        ),
        replacement_cost_each=replacement,
        battery_coupling="ac",
        battery_inverter_ac_capacity_w=2500.0 if battery_wh else None,
        battery_inverter_own_life=own_life,
    )


def test_a_battery_inverter_pays_labour_only_on_its_own_schedule():
    with_battery = _ac_costs()
    # The fixed price is the inverter's, which battery price learning does not lower.
    assert (with_battery["battery_inverter_cost"], with_battery["replacement_inverter_cost_each"]) == (390.0, 390.0)
    assert with_battery["replacement_cost_each"] == 5 * 400.0 + 390.0
    assert _ac_costs(replacement=1500.0)["replacement_cost_each"] == 1500.0

    own = _ac_costs(own_life=True)
    assert own["replacement_cost_each"] == 5 * 400.0
    served = {"Battery_In_Service_Hours": [8760.0] * 5}
    projection = _project("never", costs=own, columns=served, battery_inverter_lifetime_years=2)
    assert projection.attrs["inverter_replacements"] == 2
    assert projection.attrs["total_inverter_replacement_cost"] == 2 * (390.0 + 180.0)
    # Without a battery there is no such inverter.
    none = _project("never", costs=_ac_costs(battery_wh=0.0, own_life=True), battery_inverter_lifetime_years=2)
    assert (none.attrs["inverter_replacements"], none.attrs["total_inverter_replacement_cost"]) == (0, 0.0)


def test_narrow_numpy_prices_are_added_as_plain_numbers():
    # 2 x 100 does not fit in an int8, and a float16 rounds the whole investment.
    costs = _pv_costs(2, inverter_cost_fixed=np.int8(100), inverter_replacement_labour=np.int8(100))
    assert costs["inverter_cost"] == pytest.approx(3 * 48.37 + 200.0)
    assert _project([(0.5, 2), (0.5, 2)], 3, costs).attrs["total_inverter_replacement_cost"] == pytest.approx(545.11)
    assert _pv_costs(inverter_cost_fixed=np.float16(0)) == _pv_costs()


def test_an_inverter_counted_as_absent_is_not_replaced():
    costs = {**_pv_costs(), "inverter_count": 0, "battery_inverter_count": 0, "battery_inverter_cost": 90.0}
    projection = _project(2, 5, costs, battery_inverter_lifetime_years=2)
    assert projection.attrs["inverter_replacements"] == projection.attrs["total_inverter_replacement_cost"] == 0


def test_app_prices_each_entry_of_inverters():
    scenario = SCENARIOS["string_shading_two_inverters_h"]
    plain, priced = (
        build_costs_dict(resolved.cfg, resolved)
        for resolved in (resolve_app_config({**scenario, "costs": costs}) for costs in ({}, FIXED))
    )
    assert priced["inverter_count"] == 2
    assert priced["total_initial_cost"] - plain["total_initial_cost"] == pytest.approx(500.0)


def test_revalue_and_a_fresh_run_agree_on_the_inverter_prices():
    config = {**BASE, "inverter_lifetime_years": 1}
    app = simulate_offline(config)
    revalued = revalue_offline(app, {"costs": FIXED})
    fresh = simulate_offline({**config, "costs": FIXED}).result()
    assert_fields_close(result_fields(revalued), result_fields(fresh), rel=1e-12)
    swaps = BASE["projection_years"] - 1
    extra = revalued["inverter_replacement_cost_t0_prices"] - app.result()["inverter_replacement_cost_t0_prices"]
    assert extra == pytest.approx(swaps * 430.0, abs=0.011)


@pytest.mark.parametrize("key", ["battery_inverter_cost_per_kw", "battery_inverter_cost_fixed"])
def test_a_dc_coupled_battery_has_no_inverter_price_of_its_own(key):
    with pytest.raises(ValueError, match=f"costs.{key}' describe an AC-coupled battery's own inverter"):
        resolve_app_config({**BASE, "costs": {key: 0.0}})


def test_a_community_home_without_equipment_pays_for_no_inverter():
    def price(**prices):
        run = tiny_run(years=17)
        for site in run.sites.values():
            for name, value in prices.items():
                setattr(site.config.cost_params, name, value)
        return price_community(run)

    plain, priced = price(), price(**FIXED)
    for key, participant in priced.participants.items():
        assert participant.npv_savings == plain.participants[key].npv_savings
    # The roof has an inverter, replaced once after 15 years.
    outlay = priced.assets["roof"].cashflows["Cost_Inverter_Replacement"]
    assert (outlay > 0).tolist() == [year == 15 for year in range(1, 18)]
    assert_closure(priced)

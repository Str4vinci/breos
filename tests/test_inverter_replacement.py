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
                "costs": {"battery_inverter_cost_per_kw": 120.0},
            },
            n_modules=4,
            battery_kwh=5.0,
            tilt=30.0,
            azimuth=180.0,
        )

    with_battery, own = evaluate(None), evaluate(1)
    assert with_battery.metrics["Projected_Inverter_Replacement_Cost_T0_Prices"] == 0.0
    assert own.metrics["Projected_Inverter_Replacement_Cost_T0_Prices"] == 600.0
    expected = 300.0 * (1.02 / 1.03 + (1.02 / 1.03) ** 2)
    assert with_battery.metrics["Projected_NPV"] - own.metrics["Projected_NPV"] == pytest.approx(expected)

"""The PV or hybrid inverter is replaced at the end of its life (ADR 0003 E15)."""

import pandas as pd
import pytest

from breos.app_config import resolve_app_config
from breos.cli import _SWEEP_PRICE_KEYS
from breos.economics import cost_analysis_projection, inverter_replacement_years
from tests.offline_app import BASE, assert_fields_close, result_fields, revalue_offline, simulate_offline
from tests.test_community_money import assert_closure, price_community, tiny_run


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


def _project(lifetime, n_years=5):
    rows = pd.DataFrame(
        {
            "Year": range(1, n_years + 1),
            "Load_kWh": 4000.0,
            "Import_kWh": 1500.0,
            "Export_kWh": 900.0,
            "PV_Production_kWh": 3400.0,
            "PV_Degradation_Factor": 1.0,
        }
    )
    costs = {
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

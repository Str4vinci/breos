"""Pricing an AC-coupled battery's inverter (ADR 0004 C9)."""

import dataclasses
import math

import pandas as pd
import pytest

from breos.economics import CostParams, calculate_costs, cost_analysis_projection

SYSTEM = dict(n_modules=10, module_power_w=400.0, inverter_ac_capacity_w=3200.0)
PRICES = CostParams(battery_inverter_cost_per_kw=120.0)


# CostParams' fields before the battery inverter price joined them.
FIELDS_BEFORE_AC = (
    "electricity_cost",
    "electricity_sold_cost",
    "daily_power_cost",
    "module_cost_per_w",
    "battery_cost_per_kwh",
    "dc_ac_ratio",
    "inverter_cost_per_kw",
    "inverter_cost_per_kw_nobatt",
    "installation_cost_per_module",
    "battery_installation_cost",
    "other_cost_per_module",
    "other_cost_fixed",
    "land_cost",
    "maintenance_cost_per_panel",
    "maintenance_cost_fixed",
    "operation_cost",
    "inflation_rate",
    "sell_price_inflation",
    "discount_rate",
    "pv_degradation_rate",
)


def test_positional_cost_params_keep_their_order():
    names = tuple(field.name for field in dataclasses.fields(CostParams))
    assert names == (*FIELDS_BEFORE_AC, "battery_inverter_cost_per_kw")
    values = [float(position) for position in range(len(FIELDS_BEFORE_AC))]
    params = CostParams(*values)
    assert [getattr(params, name) for name in FIELDS_BEFORE_AC] == values
    assert params.battery_inverter_cost_per_kw is None


def test_dc_coupled_pricing_is_unchanged():
    costs = calculate_costs(battery_capacity_wh=10000.0, cost_params=PRICES, **SYSTEM)
    assert costs["inverter_cost"] == PRICES.inverter_cost_per_kw * 3.2
    assert costs["battery_inverter_cost"] == 0.0
    assert costs["total_initial_cost"] == (
        costs["pv_cost"]
        + costs["inverter_cost"]
        + costs["battery_cost"]
        + costs["installation_cost"]
        + PRICES.land_cost
        + costs["other_costs"]
    )


def test_ac_coupling_prices_a_simple_pv_inverter_and_the_battery_inverter():
    dc = calculate_costs(battery_capacity_wh=10000.0, cost_params=PRICES, **SYSTEM)
    ac = calculate_costs(
        battery_capacity_wh=10000.0,
        cost_params=PRICES,
        battery_coupling="ac",
        battery_inverter_ac_capacity_w=5000.0,
        **SYSTEM,
    )
    assert ac["inverter_cost"] == PRICES.inverter_cost_per_kw_nobatt * 3.2
    assert ac["battery_inverter_cost"] == 120.0 * 5.0
    assert ac["battery_cost"] == dc["battery_cost"]
    assert ac["installation_cost"] == dc["installation_cost"]
    assert ac["total_initial_cost"] == pytest.approx(
        dc["total_initial_cost"] - dc["inverter_cost"] + ac["inverter_cost"] + 600.0, rel=1e-15
    )
    # The battery's inverter is replaced with it (ADR 0003 E4).
    assert ac["replacement_inverter_cost_each"] == 600.0
    assert ac["replacement_cost_each"] == dc["replacement_cost_each"] + 600.0
    assert dc["replacement_inverter_cost_each"] == 0.0


@pytest.mark.parametrize("configured, added", [(None, 600.0), ("calculate", 600.0), (4321.0, 0.0), (0.0, 0.0)])
def test_a_configured_replacement_price_is_the_whole_price(configured, added):
    costs = calculate_costs(
        battery_capacity_wh=10000.0,
        cost_params=PRICES,
        replacement_cost_each=configured,
        battery_coupling="ac",
        battery_inverter_ac_capacity_w=5000.0,
        **SYSTEM,
    )
    pack = 10.0 * PRICES.battery_cost_per_kwh
    assert costs["replacement_inverter_cost_each"] == added
    assert costs["replacement_cost_each"] == (pack + added if added else configured)


def test_learning_lowers_the_pack_price_and_not_the_inverter():
    rows = pd.DataFrame(
        {
            "Year": [1, 2, 3],
            "Load_kWh": 4000.0,
            "Import_kWh": 1500.0,
            "Export_kWh": 900.0,
            "PV_Production_kWh": 3400.0,
            "PV_Degradation_Factor": 1.0,
            "Replacements": [0, 1, 0],
            "Replacement_Year_Fraction": [float("nan"), 0.5, float("nan")],
        }
    )
    costs = calculate_costs(
        battery_capacity_wh=10000.0,
        cost_params=PRICES,
        battery_coupling="ac",
        battery_inverter_ac_capacity_w=5000.0,
        **SYSTEM,
    )
    pack = 10.0 * PRICES.battery_cost_per_kwh
    proj = cost_analysis_projection(
        rows, costs, num_years=3, inflation_rate=0.02, discount_rate=0.03, replacement_cost_learning=0.05
    )
    outlay = (pack * 0.95**1.5 + 600.0) * 1.02**1.5
    assert proj["Cost_Replacement"].tolist() == pytest.approx([0.0, outlay, 0.0])
    assert proj.attrs["total_replacement_cost"] == pack + 600.0
    assert proj.attrs["replacement_cost_npv"] == pytest.approx(outlay / 1.03**1.5)


@pytest.mark.parametrize("supplied", [0.0, 100.0, 5000.0])
def test_learning_lowers_a_supplied_replacement_cost_as_one_price(supplied):
    rows = pd.DataFrame(
        {
            "Year": [1, 2],
            "Load_kWh": 4000.0,
            "Import_kWh": 1500.0,
            "Export_kWh": 900.0,
            "PV_Production_kWh": 3400.0,
            "PV_Degradation_Factor": 1.0,
            "Replacements": [1, 0],
            "Replacement_Year_Fraction": [1.0, float("nan")],
            "Replacement_Cost": [supplied, 0.0],
        }
    )
    costs = calculate_costs(
        battery_capacity_wh=10000.0,
        cost_params=PRICES,
        battery_coupling="ac",
        battery_inverter_ac_capacity_w=5000.0,
        **SYSTEM,
    )
    proj = cost_analysis_projection(
        rows, costs, num_years=2, inflation_rate=0.02, discount_rate=0.03, replacement_cost_learning=0.1
    )
    assert proj["Cost_Replacement"].tolist() == pytest.approx([supplied * 1.02 * 0.9, 0.0])


def test_a_missing_battery_inverter_price_is_refused_never_zero():
    with pytest.raises(ValueError, match="needs battery_inverter_cost_per_kw"):
        calculate_costs(
            battery_capacity_wh=10000.0, battery_coupling="ac", battery_inverter_ac_capacity_w=5000.0, **SYSTEM
        )


def test_an_explicit_zero_price_is_a_bundled_inverter():
    costs = calculate_costs(
        battery_capacity_wh=10000.0,
        cost_params=CostParams(battery_inverter_cost_per_kw=0.0),
        battery_coupling="ac",
        battery_inverter_ac_capacity_w=5000.0,
        **SYSTEM,
    )
    assert costs["battery_inverter_cost"] == 0.0


def test_an_ac_coupled_battery_needs_its_rating_to_be_priced():
    with pytest.raises(ValueError, match="needs battery_inverter_ac_capacity_w"):
        calculate_costs(battery_capacity_wh=10000.0, cost_params=PRICES, battery_coupling="ac", **SYSTEM)


def test_ac_coupling_without_a_battery_prices_no_battery_inverter():
    # A capacity sweep from 0 keeps one config: without a battery the price
    # and rating are not needed and price nothing.
    pv_only = calculate_costs(**SYSTEM)
    for params, rating in ((CostParams(), 5000.0), (PRICES, 5000.0), (None, None)):
        costs = calculate_costs(
            cost_params=params, battery_coupling="ac", battery_inverter_ac_capacity_w=rating, **SYSTEM
        )
        assert costs["battery_inverter_cost"] == 0.0
        assert costs["total_initial_cost"] == pv_only["total_initial_cost"]


@pytest.mark.parametrize("battery_capacity_wh", [10000.0, 0.0])
def test_dc_coupling_refuses_a_battery_inverter_rating(battery_capacity_wh):
    with pytest.raises(ValueError, match="this one is DC-coupled"):
        calculate_costs(battery_capacity_wh=battery_capacity_wh, battery_inverter_ac_capacity_w=5000.0, **SYSTEM)


@pytest.mark.parametrize(
    ("price", "rating"),
    [
        (-1.0, 5000.0),
        (math.nan, 5000.0),
        (math.inf, 5000.0),
        (True, 5000.0),
        (120.0, -1.0),
        (120.0, math.nan),
        (120.0, math.inf),
        (120.0, True),
    ],
)
def test_battery_inverter_price_and_rating_must_be_finite_and_non_negative(price, rating):
    with pytest.raises(ValueError, match="must be a finite non-negative number"):
        calculate_costs(
            battery_capacity_wh=10000.0,
            cost_params=CostParams(battery_inverter_cost_per_kw=price),
            battery_coupling="ac",
            battery_inverter_ac_capacity_w=rating,
            **SYSTEM,
        )


def test_unknown_coupling_is_refused():
    with pytest.raises(ValueError, match="battery_coupling must be 'dc' or 'ac'"):
        calculate_costs(battery_coupling="hybrid", **SYSTEM)

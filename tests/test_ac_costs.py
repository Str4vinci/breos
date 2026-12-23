"""Pricing an AC-coupled battery's inverter (ADR 0004 C9)."""

import pandas as pd
import pytest

from breos.economics import CostParams, calculate_costs, cost_analysis_projection

SYSTEM = dict(n_modules=10, module_power_w=400.0, inverter_ac_capacity_w=3200.0)
PRICES = CostParams(battery_inverter_cost_per_kw=120.0)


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

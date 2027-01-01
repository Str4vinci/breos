"""Pricing an AC-coupled battery's inverter (ADR 0004 C9)."""

import numpy as np
import pandas as pd
import pytest

from breos.economics import CostParams, calculate_costs, cost_analysis_projection
from tests.offline_app import SCENARIOS, assert_fields_close, result_fields, revalue_offline, simulate_offline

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


@pytest.mark.parametrize("fixed", [0.0, 400.0])
def test_learning_lowers_the_pack_price_and_not_the_inverter_or_the_fixed_part(fixed):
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
        cost_params=CostParams(battery_inverter_cost_per_kw=120.0, battery_replacement_cost_fixed=fixed),
        battery_coupling="ac",
        battery_inverter_ac_capacity_w=5000.0,
        **SYSTEM,
    )
    pack = 10.0 * PRICES.battery_cost_per_kwh
    proj = cost_analysis_projection(
        rows, costs, num_years=3, inflation_rate=0.02, discount_rate=0.03, replacement_cost_learning=0.05
    )
    outlay = (pack * 0.95**1.5 + 600.0 + fixed) * 1.02**1.5
    assert proj["Cost_Replacement"].tolist() == pytest.approx([0.0, outlay, 0.0])
    assert proj.attrs["total_replacement_cost"] == pack + 600.0 + fixed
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


def test_a_pv_price_per_installed_kwp_adds_up_to_the_quote():
    # A quote of 5706 plus 1760 per kWp, less the inverter, which is priced apart.
    prices = CostParams(
        module_cost_per_w=0.0,
        installation_cost_per_module=0.0,
        other_cost_per_module=0.0,
        inverter_cost_per_kw_nobatt=50.0,
        installation_cost_per_kwp=1710.0,
        installation_cost_pv=5706.0,
    )
    system = {"module_power_w": 500.0, "inverter_ac_capacity_w": 5000.0}
    costs = calculate_costs(n_modules=10, battery_capacity_wh=0.0, cost_params=prices, **system)
    assert costs["total_initial_cost"] == 5706.0 + 5 * 1760.0
    # Without modules, neither part is paid.
    assert calculate_costs(n_modules=0, battery_capacity_wh=0.0, cost_params=prices, **system)["installation_cost"] == 0
    with pytest.raises(ValueError, match="installation_cost_per_kwp must be"):
        calculate_costs(
            n_modules=10, battery_capacity_wh=0.0, cost_params=CostParams(installation_cost_per_kwp=-1), **system
        )


def test_a_battery_replacement_pays_its_own_fixed_price():
    prices = CostParams(
        battery_cost_per_kwh=268.0, battery_installation_cost=1321.0, battery_replacement_cost_fixed=np.int8(100)
    )
    plain = calculate_costs(battery_capacity_wh=10000.0, cost_params=CostParams(battery_cost_per_kwh=268.0), **SYSTEM)
    costs = calculate_costs(battery_capacity_wh=10000.0, cost_params=prices, **SYSTEM)
    # The fixed part of the first installation is not repeated, and the replacement's is not paid at the start.
    assert (plain["replacement_cost_each"], costs["replacement_cost_each"]) == (2680.0, 2780.0)
    assert costs["installation_cost"] == 10 * prices.installation_cost_per_module + 1321.0
    used = calculate_costs(battery_capacity_wh=10000.0, cost_params=prices, replacement_cost_per_kwh=100.0, **SYSTEM)
    assert used["replacement_cost_each"] == 1100.0
    whole = calculate_costs(battery_capacity_wh=10000.0, cost_params=prices, replacement_cost_each=1500.0, **SYSTEM)
    assert (whole["replacement_cost_each"], whole["replacement_fixed_cost_each"]) == (1500.0, 0.0)
    none = calculate_costs(battery_capacity_wh=0.0, cost_params=prices, **SYSTEM)
    assert none["replacement_cost_each"] == 0.0


def test_revalue_and_a_fresh_run_agree_on_the_fixed_price_of_a_replacement():
    scenario = SCENARIOS["native_h_replacement"]
    app = simulate_offline(scenario)
    change = {"costs": {**scenario.get("costs", {}), "battery_replacement_cost_fixed": 400.0}}
    revalued = revalue_offline(app, change)
    fresh = simulate_offline({**scenario, **change}).result()
    assert_fields_close(result_fields(revalued), result_fields(fresh), rel=1e-12)
    result = app.result()
    extra = revalued["battery_replacement_cost_t0_prices"] - result["battery_replacement_cost_t0_prices"]
    assert result["battery_replacements"] >= 1 and extra == pytest.approx(400.0 * result["battery_replacements"])
    assert revalued["total_investment"] == result["total_investment"]

"""Golden-output tests for release-critical simulation paths."""

import pandas as pd
import pytest

from breos.economics import CostParams, calculate_costs, cost_analysis_projection
from breos.emissions import EmissionsParams, calculate_co2_projection


def _assert_numeric_record(record, expected, *, rel=1e-9, abs=1e-9):
    for key, value in expected.items():
        assert record[key] == pytest.approx(value, rel=rel, abs=abs)


def test_cost_analysis_projection_golden_output():
    cost_params = CostParams(
        electricity_cost=0.30,
        electricity_sold_cost=0.05,
        daily_power_cost=0.20,
        module_cost_per_w=0.10,
        battery_cost_per_kwh=400.0,
        dc_ac_ratio=1.25,
        inverter_cost_per_kw=100.0,
        inverter_cost_per_kw_nobatt=50.0,
        installation_cost_per_module=100.0,
        battery_installation_cost=200.0,
        other_cost_per_module=10.0,
        other_cost_fixed=25.0,
        maintenance_cost_per_panel=5.0,
        maintenance_cost_fixed=15.0,
        operation_cost=20.0,
        inflation_rate=0.02,
        sell_price_inflation=0.01,
        discount_rate=0.03,
        pv_degradation_rate=0.005,
    )
    costs = calculate_costs(4, 500.0, 2000.0, cost_params)
    yearly_summary = pd.DataFrame(
        {
            "Year": [1, 2, 3],
            "Load_kWh": [1200.0, 1200.0, 1200.0],
            "PV_Production_kWh": [900.0, 880.0, 860.0],
            "Import_kWh": [450.0, 465.0, 480.0],
            "Export_kWh": [150.0, 145.0, 140.0],
            "PV_Degradation_Factor": [1.0, 0.98, 0.96],
            "Replacement_Cost": [0.0, 0.0, 800.0],
        }
    )

    projection = cost_analysis_projection(
        yearly_summary,
        costs,
        num_years=3,
        inflation_rate=0.02,
        sell_price_inflation=0.01,
        discount_rate=0.03,
        emissions_params=EmissionsParams(average_grid_carbon_intensity_gco2_kwh=200.0, country="Testland"),
    )

    _assert_numeric_record(
        costs,
        {
            "total_initial_cost": 1825.0,
            "annual_operation_cost": 55.0,
            "pv_cost": 200.0,
            "inverter_cost": 160.0,
            "battery_cost": 800.0,
            "installation_cost": 600.0,
            "other_costs": 65.0,
        },
    )
    _assert_numeric_record(
        projection.iloc[0].to_dict(),
        {
            "Cost_No_Sys_Annual": 433.0,
            "Cost_System_Annual": 255.5,
            "Savings_Cumulative_NPV": -1652.6699029126213,
            "CO2_Avoided_Total_kg": 180.0,
            "CO2_Avoided_SelfConsumed_kg": 150.0,
        },
    )
    # The replacement year books its outlay at the swap instant. This summary
    # carries no Replacement_Year_Fraction, so the instant is the documented
    # mid-year default: year 3 gives t = 2.5, and 800 * 1.02**2.5 = 840.60 is
    # both inflated to and discounted from that same t.
    _assert_numeric_record(
        projection.iloc[2].to_dict(),
        {
            "Replacement_Time_Years": 2.5,
            "Cost_Replacement": 840.6019950297525,
            "Cost_System_Annual": 1116.4500950297524,
            "Savings_Cumulative_NPV": -2107.5468069295575,
            "CO2_Avoided_Total_Cumulative_kg": 528.0,
            "CO2_Avoided_SelfConsumed_Cumulative_kg": 441.0,
        },
    )
    # Years without a replacement are untouched by that booking.
    assert projection["Replacement_Time_Years"].isna().tolist() == [True, True, False]
    assert projection.attrs["payback_year"] is None
    assert projection.attrs["total_investment"] == pytest.approx(1825.0)
    assert projection.attrs["total_replacement_cost"] == pytest.approx(800.0)
    assert projection.attrs["final_npv_savings"] == pytest.approx(-2107.5468069295575)


def test_co2_projection_uses_marginal_intensity_golden_output():
    projection = calculate_co2_projection(
        yearly_pv_kwh=pd.Series([1000.0, 900.0]).values,
        yearly_export_kwh=pd.Series([100.0, 120.0]).values,
        emissions_params=EmissionsParams(
            average_grid_carbon_intensity_gco2_kwh=150.0,
            marginal_grid_carbon_intensity_gco2_kwh=400.0,
            country="Testland",
        ),
    )

    assert projection["CO2_Avoided_CI_Type"].tolist() == ["marginal", "marginal"]
    _assert_numeric_record(
        projection.iloc[-1].to_dict(),
        {
            "CO2_Avoided_Total_kg": 360.0,
            "CO2_Avoided_SelfConsumed_kg": 312.0,
            "CO2_Avoided_Total_Cumulative_kg": 760.0,
            "CO2_Avoided_SelfConsumed_Cumulative_kg": 672.0,
            "CO2_Avoided_CI_gCO2_kWh": 400.0,
            "Average_Grid_CI_gCO2_kWh": 150.0,
            "Marginal_Grid_CI_gCO2_kWh": 400.0,
        },
    )

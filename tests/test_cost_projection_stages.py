"""cost_analysis_projection is valuation, discounting, emissions and file output in turn (#183)."""

import pandas as pd
import pytest

from breos.economics import (
    add_co2_projection,
    cost_analysis_projection,
    discount_cashflows,
    price_year_rows,
    value_year_rows,
    write_cost_projection,
)
from breos.emissions import EmissionsParams

COSTS = {
    "total_initial_cost": 8000.0,
    "electricity_cost": 0.22,
    "electricity_sold_cost": 0.06,
    "daily_power_cost": 0.3,
    "annual_operation_cost": 40.0,
    "replacement_cost_each": 2100.0,
}
EMISSIONS = EmissionsParams(
    average_grid_carbon_intensity_gco2_kwh=187.3, export_displacement_carbon_intensity_gco2_kwh=143.1
)
RATES = {
    "inflation_rate": 0.021,
    "sell_price_inflation": 0.01,
    "om_escalation": 0.03,
    "replacement_cost_learning": 0.02,
}


def _rows():
    return pd.DataFrame(
        {
            "Year": [1, 2, 3],
            "Load_kWh": [4000.0, 4010.0, 3990.0],
            "Import_kWh": [1500.0, 1520.0, 1540.0],
            "Export_kWh": [900.0, 880.0, 870.0],
            "PV_Production_kWh": [3400.0, 3383.0, 3366.1],
            "PV_Degradation_Factor": [1.0, 0.995, 0.990025],
            "Replacements": [0, 1, 0],
            "Replacement_Year_Fraction": [float("nan"), 0.4, float("nan")],
            "Simulated_Hours": [8760.0, 8760.0, 8784.0],
        }
    )


def test_missing_billed_days_fall_back_per_row():
    rows = _rows()
    rows["Billed_Days"] = pd.Series([30, None, None], dtype="Int64")
    rows.loc[1, "Simulated_Hours"] = None
    assert price_year_rows(rows, COSTS)["Fixed_Charge"].tolist() == pytest.approx([9.0, 109.5, 109.8])
    assert cost_analysis_projection(rows, COSTS, num_years=3)["Cost_Daily"].notna().all()


def test_a_vehicle_ledger_without_its_reference_household_keeps_generation_emissions():
    rows = _rows()
    generation = price_year_rows(rows, COSTS)
    add_co2_projection(generation, rows, EMISSIONS)
    ledger = rows.assign(
        Battery_AC_To_Load_kWh=0.0,
        PV_Origin_Battery_AC_Load_kWh=0.0,
        Grid_Origin_Battery_AC_Load_kWh=0.0,
        Grid_AC_To_Vehicle_kWh=800.0,
        Import_kWh=rows["Import_kWh"] + 800.0,
    )
    vehicle = price_year_rows(ledger, COSTS)
    add_co2_projection(vehicle, ledger, EMISSIONS)
    assert vehicle["CO2_Avoided_Total_kg"].tolist() == generation["CO2_Avoided_Total_kg"].tolist()


def test_the_stages_compose_to_the_projection(tmp_path):
    whole = cost_analysis_projection(
        _rows(),
        COSTS,
        num_years=3,
        discount_rate=0.04,
        emissions_params=EMISSIONS,
        results_directory=str(tmp_path / "whole"),
        **RATES,
    )
    rows = price_year_rows(_rows(), COSTS)
    staged = discount_cashflows(
        value_year_rows(rows, COSTS, **RATES), total_investment=COSTS["total_initial_cost"], discount_rate=0.04
    )
    add_co2_projection(staged, rows, EMISSIONS)
    pd.testing.assert_frame_equal(staged, whole, check_exact=True)
    assert staged.attrs == whole.attrs
    assert whole.attrs["lifetime_co2_avoided_export_kg"] == whole["CO2_Avoided_Export_Cumulative_kg"].iloc[-1]
    path = write_cost_projection(staged, str(tmp_path / "staged"))
    assert (tmp_path / "staged" / "cost_projection.csv").read_bytes() == (
        tmp_path / "whole" / "cost_projection.csv"
    ).read_bytes()
    assert path.endswith("cost_projection.csv")


def test_pricing_keeps_the_rows_labels_and_attributes():
    rows = _rows()
    # As pd.concat leaves the rows of two runs.
    rows.index = pd.Index([0, 1, 0], name="row")
    rows.columns.name = "field"
    rows.attrs["source"] = {"run": 1}
    before = rows.copy()
    priced = price_year_rows(rows, COSTS)
    pd.testing.assert_index_equal(priced.index, rows.index)
    assert priced.columns.name == "field" and priced.attrs == {"source": {"run": 1}}
    priced.attrs["more"] = 1
    pd.testing.assert_frame_equal(rows, before, check_exact=True)
    assert rows.attrs == {"source": {"run": 1}}
    plain = price_year_rows(_rows(), COSTS)
    for name in plain:
        pd.testing.assert_series_equal(
            priced[name].reset_index(drop=True), plain[name], check_exact=True, check_names=False
        )
    assert list(priced.columns[-5:]) == [
        "Import_Cost",
        "Export_Revenue",
        "Fixed_Charge",
        "Baseline_Import_Cost",
        "Baseline_Fixed_Charge",
    ]


def test_pricing_keeps_the_type_of_the_column_index():
    rows = _rows()
    rows.columns = rows.columns.astype(object)
    assert price_year_rows(rows, COSTS).columns.dtype == object


def test_valuation_does_not_discount():
    flows = value_year_rows(price_year_rows(_rows(), COSTS), COSTS, **RATES)
    assert not any(column.endswith("_NPV") for column in flows.columns)
    assert flows["Cost_Replacement"].iloc[1] == pytest.approx(2100.0 * (1.021 * 0.98) ** 1.4)
    assert flows.attrs["total_replacement_cost"] == 2100.0


@pytest.mark.parametrize(
    "ledger",
    ["full", "vehicle without its reference household", "vehicle exporting only grid energy", "generation only"],
)
def test_avoided_emissions_leave_out_what_is_netted_at_the_meter(ledger):
    """100 kWh that import and export share in a step count as if neither had happened."""
    rows = _rows().assign(PV_Export_kWh=lambda frame: frame["Export_kWh"])
    if ledger != "generation only":
        rows = rows.assign(
            Battery_AC_To_Load_kWh=0.0, PV_Origin_Battery_AC_Load_kWh=0.0, Grid_Origin_Battery_AC_Load_kWh=0.0
        )
    if ledger.startswith("vehicle"):
        rows["Grid_AC_To_Vehicle_kWh"] = 100.0
    exports = ["Export_kWh", "PV_Export_kWh"]
    if ledger == "vehicle exporting only grid energy":
        rows["PV_Export_kWh"] = 0  # whole numbers are accepted too
        exports.remove("PV_Export_kWh")
    gross = rows.assign(Netted_At_Meter_kWh=100.0)
    for column in ("Import_kWh", *exports):
        gross[column] = rows[column] + 100.0
    results = []
    for year_rows in (rows, gross):
        projection = price_year_rows(year_rows, COSTS)
        add_co2_projection(projection, year_rows, EMISSIONS)
        results.append(projection.filter(like="CO2_"))
    pd.testing.assert_frame_equal(*results)

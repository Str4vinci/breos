"""What each step to a larger battery adds, from the designs already scored."""

import numpy as np
import pandas as pd
import pytest

from breos import OptimizationResult, battery_steps, evaluate_design_list, pick_designs
from tests.test_search_restart import CONFIG, _load


def _table(**columns):
    """One roof with four sizes, 10 kWh breaking a limit, and an East-West and a tracker roof with two each."""
    table = {
        "Modules": [10, 10, 10, 10, 8, 8, 6, 6],
        "Battery_kWh": [5.0, 0.0, 10.0, 2.5, 0.0, 5.0, 0.0, 5.0],
        "Tilt": [35.0] * 4 + [10.0] * 2 + [np.nan] * 2,
        "Azimuth": [180.0] * 4 + [np.nan] * 4,
        "Layout": ["single"] * 4 + ["east_west"] * 2 + ["tracker"] * 2,
        "Grid_Independence_%": [74.5, 48.75, 88.0, 62.5, 40.0, 60.0, 45.0, 65.0],
        "NPV": [2448.0, 2562.0, 9000.0, 2220.0, 500.0, 700.0, 100.0, -50.0],
        "Projected_Initial_Cost": [6538.0, 4700.0, 7788.0, 5913.0, 4000.0, 6000.0, 3000.0, 5000.0],
        "Projected_Total_Replacements": [1, 0, 1, 2, 0, 1, 0, 1],
        "Feasible": [True, True, False, True, True, True, True, True],
    }
    return pd.DataFrame({**table, **columns}, index=[3, 3, 1, 2, 0, 5, 6, 7])


def test_each_step_is_the_difference_from_the_size_before():
    table = _table()
    table.attrs["currency"] = "GBP"
    before = table.copy()

    steps = battery_steps(OptimizationResult(iterations=1, details={"evaluated": table}))

    assert steps["Battery_kWh"].tolist() == [0.0, 2.5, 5.0]
    np.testing.assert_array_equal(steps["Step_kWh"], [np.nan, 2.5, 2.5])
    np.testing.assert_array_equal(steps["Step_NPV"], [np.nan, -342.0, 228.0])
    np.testing.assert_array_equal(steps["Step_Grid_Independence_%"], [np.nan, 13.75, 12.0])
    np.testing.assert_array_equal(steps["Step_Initial_Cost"], [np.nan, 1213.0, 625.0])
    np.testing.assert_array_equal(steps["NPV_vs_No_Battery"], [0.0, -342.0, -114.0])
    assert steps["Projected_Total_Replacements"].tolist() == [0, 2, 1]
    assert steps.attrs == {"currency": "GBP"}
    pd.testing.assert_frame_equal(table, before)


@pytest.mark.parametrize("modules, step", [(8, 200.0), (6, -150.0)], ids=["east-west", "tracker"])
def test_another_roof_can_have_an_empty_tilt_or_azimuth(modules, step, tmp_path):
    table = _table()
    row = table[table["Modules"] == modules].iloc[1]
    assert battery_steps(table, row)["Step_NPV"][1] == step
    table.to_csv(tmp_path / "designs.csv", index=False)
    assert battery_steps(pd.read_csv(tmp_path / "designs.csv"), row)["Step_NPV"][1] == step


def test_the_npv_of_the_search_is_the_one_compared():
    steps = battery_steps(_table(Objective_NPV=[300.0, 100.0, 0.0, 150.0, 0.0, 0.0, 0.0, 0.0]))
    assert steps["NPV_vs_No_Battery"].tolist() == [0.0, 50.0, 200.0]
    assert "NPV" not in steps and steps["Objective_NPV"].tolist() == [100.0, 150.0, 300.0]


def test_without_a_size_of_zero_nothing_is_compared_with_no_battery():
    steps = battery_steps(_table().query("Battery_kWh > 0"))
    assert steps["Battery_kWh"].tolist() == [2.5, 5.0]
    assert steps["NPV_vs_No_Battery"].isna().all()


def test_an_infeasible_size_between_two_is_skipped():
    table = _table()
    table["Feasible"] = table["Battery_kWh"] != 2.5
    steps = battery_steps(table, {"Modules": 10, "Tilt": 35, "Azimuth": 180, "Layout": "single"})
    assert steps["Step_kWh"].tolist()[1:] == [5.0, 5.0]
    assert steps["Step_NPV"].tolist()[1:] == [-114.0, 6552.0]


def test_a_scored_list_gives_the_differences_of_its_designs(synthetic_weather):
    pytest.importorskip("pymoo")
    designs = pd.DataFrame({"Modules": 8, "Battery_kWh": [4.0, 0.0, 2.0], "Tilt": 30.0, "Azimuth": 180.0})
    # The owner's NPV: a grant and a loan change it, but not the investment.
    tables = {
        "financials": {"npv_objective": "financed"},
        "support": [{"share": 0.2, "cap": 500}],
        "loan": {"amount": 1000, "rate": 0.04, "years": 2},
    }
    config = {**CONFIG, **tables}
    result = evaluate_design_list(synthetic_weather, _load(), config, designs)
    none, two, four = result.details["evaluated"].iloc[[1, 2, 0]].to_dict("records")
    steps = battery_steps(result)
    assert steps["Battery_kWh"].tolist() == [0.0, 2.0, 4.0]
    for column, source in (("Step_NPV", "Objective_NPV"), ("Step_Initial_Cost", "Projected_Initial_Cost")):
        assert steps[column].tolist()[1:] == [two[source] - none[source], four[source] - two[source]]
    assert two["Objective_NPV"] != two["NPV"]


def test_unusable_designs_are_refused():
    table = _table()
    with pytest.raises(ValueError, match="1 feasible battery size,"):
        battery_steps(table.iloc[:1])
    with pytest.raises(ValueError, match="size twice"):
        battery_steps(pd.concat([table, table.iloc[:1]]))
    with pytest.raises(ValueError, match="no column Layout"):
        battery_steps(table.drop(columns="Layout"))
    with pytest.raises(ValueError, match="'design' has no Azimuth"):
        battery_steps(table, {"Modules": 10, "Tilt": 35.0, "Layout": "single"})
    with pytest.raises(TypeError, match="one row"):
        battery_steps(table, table.iloc[:1])
    for size in (-1.0, np.nan):
        with pytest.raises(ValueError, match="at least zero"):
            battery_steps(table.assign(Battery_kWh=[size, *table["Battery_kWh"][1:]]))
    # The empty row of a level that no design reaches.
    with pytest.raises(ValueError, match="0 feasible battery sizes"):
        battery_steps(table, pick_designs(table, [0.99]).iloc[1])

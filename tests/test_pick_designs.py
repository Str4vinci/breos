"""Named picks from the designs a sizing search scored."""

import numpy as np
import pandas as pd
import pytest

from breos import OptimizationResult, pick_designs


def _table(**columns):
    """Six designs: 1 and 2 tie on NPV, 3 breaks a limit, 4 reaches exactly 55 %."""
    table = {
        "Modules": [4, 6, 7, 9, 10, 12],
        "Battery_kWh": [0.0, 0.0, 2.0, 0.0, 5.0, 10.0],
        "Azimuth": [180.0, 180.0, np.nan, 180.0, np.nan, 180.0],
        "Layout": ["single", "single", "east_west", "single", "tracker", "single"],
        "Grid_Independence_%": [30.0, 40.0, 42.0, 60.0, 55.0, 72.0],
        "NPV": [1000.0, 2000.0, 2000.0, 9000.0, 1500.0, -300.0],
        "Feasible": [True, True, True, False, True, True],
    }
    return pd.DataFrame({**table, **columns}, index=[7, 7, 1, 2, 3, 0])


def test_each_pick_is_the_best_feasible_npv_at_its_level():
    table = _table()
    before = table.copy()

    picks = pick_designs(table, [0.55, 0.4, 0.9, 0.7])

    assert picks["Pick"].tolist() == [
        "best_npv",
        "min_grid_independence_0.55",
        "min_grid_independence_0.4",
        "min_grid_independence_0.9",
        "min_grid_independence_0.7",
    ]
    assert picks["Modules"].tolist() == [7, 10, 7, pd.NA, 12]
    assert picks["Modules"].dtype == "Int64" and picks["Feasible"].dtype == "boolean"
    np.testing.assert_array_equal(picks["NPV_vs_Best"], [0.0, -500.0, 0.0, np.nan, -2300.0])
    assert picks.columns.tolist() == ["Pick", *table.columns[:6], "NPV_vs_Best", "Feasible"]
    assert picks.drop(columns="Pick").iloc[3].isna().all()
    pd.testing.assert_frame_equal(table, before)


def test_a_full_tie_goes_to_the_earlier_row_and_no_levels_give_one_pick():
    picks = pick_designs(_table(**{"Grid_Independence_%": 50.0}), [])

    assert picks["Modules"].tolist() == [6]


def test_without_a_feasible_column_every_row_counts():
    assert pick_designs(_table().drop(columns="Feasible"), [])["Modules"].tolist() == [9]


def test_a_result_is_picked_from_every_design_scored_and_keeps_its_currency():
    evaluated = _table()
    evaluated.attrs["currency"] = "GBP"
    result = OptimizationResult(iterations=1, details={"evaluated": evaluated, "pareto": evaluated.iloc[:1]})

    picks = pick_designs(result)

    assert picks["Modules"].iloc[0] == 7
    assert picks.attrs == {"currency": "GBP"}
    assert pick_designs(_table()).attrs == {}
    assert pick_designs(_table(currency="CHF")).attrs == {"currency": "CHF"}


@pytest.mark.parametrize("levels", [[60], [-0.1], [np.nan], [True], ["0.5"], "0.5", 0.5, [0.5, 0.50]])
def test_wrong_levels_raise(levels):
    with pytest.raises(ValueError, match="grid_independence"):
        pick_designs(_table(), levels)


@pytest.mark.parametrize(
    ("columns", "message"),
    [
        ({"NPV": [1.0, np.nan, 1.0, 1.0, 1.0, 1.0]}, "finite"),
        ({"NPV": pd.NaT}, "finite"),
        ({"Grid_Independence_%": [1.0, np.inf, 1.0, 1.0, 1.0, 1.0]}, "finite"),
        ({"Feasible": "False"}, "true and false"),
        ({"Feasible": False}, "no feasible design"),
        ({"currency": ["EUR", "GBP"] * 3}, "several currencies"),
    ],
)
def test_tables_that_cannot_be_compared_raise(columns, message):
    with pytest.raises(ValueError, match=message):
        pick_designs(_table(**columns))


@pytest.mark.parametrize("codes", ["GBP", ["EUR", "GBP"] * 3])
def test_a_currency_column_must_agree_with_the_recorded_currency(codes):
    table = _table(currency=codes)
    table.attrs["currency"] = "EUR"

    with pytest.raises(ValueError, match="another currency"):
        pick_designs(table)


def test_the_other_columns_of_a_table_are_kept_as_they_are():
    table = _table(design_id=np.arange(6, dtype="uint64") + np.uint64(2**63)).reset_index(drop=True)

    # The same design twice, from a table that forbids duplicate labels.
    picks = pick_designs(table.set_flags(allows_duplicate_labels=False), [0.0])

    assert picks["Modules"].tolist() == [7, 7]
    assert picks["design_id"].tolist() == [2**63 + 2] * 2


def test_a_missing_column_is_named():
    with pytest.raises(ValueError, match="no column NPV"):
        pick_designs(_table().drop(columns="NPV"))


def test_an_infeasible_design_may_have_no_npv():
    npv = [1000.0, 2000.0, 2000.0, np.nan, 1500.0, -300.0]

    assert pick_designs(_table(NPV=npv), [])["Modules"].tolist() == [7]


def test_the_picks_of_a_search_are_those_of_a_direct_filter_and_survive_a_csv(synthetic_weather, tmp_path):
    pytest.importorskip("pymoo")
    from breos import optimize_system_multi_objective
    from breos.load_profiles import load_profile

    config = {
        "location": {"latitude": 41.15, "longitude": -8.61, "timezone": "UTC"},
        "constraints": {"budget": 8000.0, "max_area_m2": 100.0, "max_modules": 6, "max_battery_kwh": 2.0},
        "simulation": {"resolution": "h", "years_projection": 1},
        "mode": {"fixed_azimuth": 180},
    }
    load = load_profile("demandlib_h0", 3500, start_date="2023-01-01", timezone="UTC")
    result = optimize_system_multi_objective(synthetic_weather, load, config, pop_size=6, n_gen=4, seed=2)
    evaluated = result.details["evaluated"]
    feasible = evaluated[evaluated["Feasible"]]
    level = float(feasible["Grid_Independence_%"].median()) / 100.0

    picks = pick_designs(result, [level])

    best = feasible["NPV"].max()
    reaching = feasible.loc[feasible["Grid_Independence_%"] / 100.0 >= level, "NPV"].max()
    assert picks["NPV"].tolist() == [best, reaching]
    assert picks["NPV_vs_Best"].tolist() == [0.0, reaching - best]
    assert picks.attrs == {"currency": evaluated.attrs["currency"]}

    path = tmp_path / "evaluated.csv"
    evaluated.assign(currency=evaluated.attrs["currency"]).to_csv(path, index=False)
    reread = pick_designs(pd.read_csv(path, float_precision="round_trip"), [level])
    assert reread.attrs == picks.attrs
    columns = [
        "Pick",
        "Modules",
        "Battery_kWh",
        "Tilt",
        "Azimuth",
        "Layout",
        "Grid_Independence_%",
        "NPV",
        "NPV_vs_Best",
    ]
    assert reread[columns].to_dict("list") == picks[columns].to_dict("list")

"""The size-grid search: a coarse grid of sizes, then steps from the best trade-offs."""

import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymoo")

from breos import optimization
from breos.load_profiles import load_profile
from breos.optimization import (
    NoFeasibleDesignError,
    evaluate_design_list,
    extend_search_horizon,
    optimize_system_multi_objective,
)
from breos.optimization_config import resolve_optimization_config

CONFIG = {
    "location": {"latitude": 41.15, "longitude": -8.61, "timezone": "UTC"},
    "constraints": {"budget": 100000.0, "max_area_m2": 100.0, "max_modules": 12, "max_battery_kwh": 6.0},
    "simulation": {"resolution": "h", "years_projection": 2},
    "optimization": {"method": "size_grid"},
}
DESIGN = ["Modules", "Battery_kWh", "Tilt", "Azimuth", "Layout"]


@pytest.fixture
def search(synthetic_weather):
    def run(tables=None, function=optimize_system_multi_objective, annual_kwh=3500, **arguments):
        load = load_profile("demandlib_h0", annual_kwh, start_date="2023-01-01", timezone="UTC")
        config = {**CONFIG, **{name: {**CONFIG.get(name, {}), **table} for name, table in (tables or {}).items()}}
        return function(synthetic_weather, load, config, **arguments)

    return run


def test_a_converged_search_finds_the_front_of_every_design_there_is(search):
    # No tilt or azimuth to search: 12 module counts by 7 battery sizes.
    tables = {"pv": {"tracking": "single_axis"}}
    result = search(tables)

    grid = pd.DataFrame([(n, e) for n in range(1, 13) for e in range(7)], columns=["Modules", "Battery_kWh"])
    exact = search({**tables, "optimization": {"method": "nsga2"}}, evaluate_design_list, designs=grid)
    assert result.details["size_grid"]["stopped"] == "converged"
    assert len(result.details["evaluated"]) < len(grid)
    by_size = [
        frame.sort_values(["Modules", "Battery_kWh"], ignore_index=True)
        for frame in (result.details["pareto"], exact.details["pareto"])
    ]
    pd.testing.assert_frame_equal(*by_size)


def test_a_shorter_search_is_the_start_of_a_longer_one_and_workers_change_nothing(search):
    long = search({"optimization": {"max_designs": 150}})
    short = search({"optimization": {"max_designs": 90}}, n_procs=2)

    evaluated = long.details["evaluated"]
    assert (len(evaluated), len(short.details["evaluated"])) == (150, 90)
    pd.testing.assert_frame_equal(short.details["evaluated"], evaluated.iloc[:90], check_exact=True)
    assert short.details["provenance"]["run_settings"] == {"max_designs": 90}
    assert short.details["size_grid"]["stopped"] == "max_designs"
    # One step at a time, from a design scored before.
    n_grid, designs = long.details["size_grid"]["grid_designs"], evaluated[DESIGN[:4]].to_numpy()
    for i in range(n_grid, len(designs)):
        steps = np.abs(designs[:i] - designs[i]) / [1, 1, 5, 5]
        assert (steps.sum(axis=1) == 1).any()


@pytest.mark.parametrize(
    ("tables", "layouts", "azimuths"),
    [
        ({}, {"single"}, {180.0}),
        ({"location": {"latitude": -41.15}}, {"single"}, {0.0}),
        ({"mode": {"fixed_azimuth": 90}}, {"single"}, {90.0}),
        ({"mode": {"layouts": ["single", "east_west"]}}, {"single", "east_west"}, {180.0}),
        ({"mode": {"layouts": ["east_west"]}}, {"east_west"}, set()),
        ({"constraints": {"max_battery_kwh": 0.0}}, {"single"}, {180.0}),
    ],
    ids=["north", "south", "fixed-azimuth", "both-layouts", "east-west", "no-battery"],
)
def test_the_grid_covers_the_sizes_of_each_layout_at_a_usual_orientation(search, tables, layouts, azimuths):
    result = search({**tables, "simulation": {"years_projection": 1}, "optimization": {"max_designs": 110}})

    grid = result.details["evaluated"].iloc[: result.details["size_grid"]["grid_designs"]]
    assert set(grid["Layout"]) == layouts
    assert set(grid["Azimuth"].dropna()) == azimuths
    assert set(grid.loc[grid["Layout"] == "single", "Tilt"]) == ({35.0} if "single" in layouts else set())
    for _, designs in grid.groupby("Layout"):
        assert set(designs["Modules"]) == {1, 3, 5, 6, 8, 10, 12}
        assert designs["Battery_kWh"].max() == result.details["provenance"]["constraints"]["max_battery_kwh"]


def test_a_tight_limit_moves_the_grid_inside_it(search):
    # Room for 7 modules of 2.58 m2, of the 60 that max_modules allows.
    result = search({"constraints": {"max_modules": 60, "max_area_m2": 20.0}, "optimization": {"max_designs": 60}})

    evaluated = result.details["evaluated"]
    assert set(evaluated["Modules"].iloc[: result.details["size_grid"]["grid_designs"]]) == {1, 2, 3, 4, 5, 6, 7}
    assert evaluated["Feasible"].all()


def test_a_limit_that_only_a_simulation_shows_is_searched_for(search):
    # Facing east, a low tilt gives more than the usual tilt of the grid.
    east = {"mode": {"fixed_azimuth": 90}}
    limits = {"enforce_zeb": True, "max_battery_kwh": 0.0, "max_modules": 6}
    tilts = pd.DataFrame({"Modules": 6, "Battery_kWh": 0.0, "Tilt": range(10, 65, 5), "Azimuth": 90.0})
    nsga2 = {**east, "constraints": {**limits, "enforce_zeb": False}, "optimization": {"method": "nsga2"}}
    scored = search(nsga2, evaluate_design_list, designs=tilts).details["evaluated"].set_index("Tilt")
    ratio = scored["Projected_ZEB_Ratio"]
    assert ratio.max() > ratio[35.0]

    # A load that the largest system meets over a year at its best tilt, but not at the tilt of the grid.
    between = 3500 * (ratio.max() + ratio[35.0]) / 2
    found = search({**east, "constraints": limits}, annual_kwh=between).details
    assert not found["evaluated"]["Feasible"].iloc[: found["size_grid"]["grid_designs"]].any()
    assert ratio.idxmax() in found["pareto"]["Tilt"].tolist()

    with pytest.raises(NoFeasibleDesignError, match="size-grid search found no feasible design") as error:
        search({**east, "constraints": limits}, annual_kwh=2 * between)
    assert not error.value.evaluated["Feasible"].any()
    with pytest.raises(NoFeasibleDesignError, match="constraints.budget by every design"):
        search({"constraints": {"budget": 1.0}})


def test_the_file_of_an_nsga2_search_does_not_name_the_method(search, tmp_path):
    # Files from before there was a choice have no such setting, and must still continue.
    path = tmp_path / "search.db"
    search({"optimization": {"method": "nsga2"}}, restart_file=path, pop_size=4, n_gen=1)

    with sqlite3.connect(path) as connection:
        header = json.loads(connection.execute("SELECT content FROM header").fetchone()[0])
    assert header["config"]["study"] == "NSGA-II search"
    assert "optimization.method" not in header["config"]


def test_a_saved_search_continues_grows_and_extends(search, tmp_path):
    def limit(designs, years=2):
        return {"optimization": {"max_designs": designs}, "simulation": {"years_projection": years}}

    path, longer = tmp_path / "search.db", tmp_path / "longer.db"
    search(limit(80), restart_file=path)
    saved = path.read_bytes()
    with pytest.raises(ValueError, match="max_designs = 5 is less than the 49 designs of the grid"):
        search(limit(5), restart_file=path)
    assert path.read_bytes() == saved

    grown = search(limit(110), restart_file=path, n_procs=2)
    new = search(limit(110))
    assert grown.details["evaluation_counts"]["from_restart_file"] == 80
    for table in ("evaluated", "pareto"):
        pd.testing.assert_frame_equal(grown.details[table], new.details[table], check_exact=True)

    extended = search(limit(110, years=3), extend_search_horizon, saved_search=path, restart_file=longer)
    assert extended.details["evaluated"][DESIGN].equals(new.details["evaluated"][DESIGN])
    with pytest.raises(ValueError, match='"NSGA-II search"'):
        search({"optimization": {"method": "nsga2"}}, restart_file=path, pop_size=4, n_gen=1)


def test_settings_that_the_method_does_not_read_are_refused(search):
    def resolve(**optimization):
        return resolve_optimization_config({**CONFIG, "optimization": optimization})["optimization"]

    assert resolve(method="size_grid")["pareto_front"] == "all_evaluated"
    for ignored in ({"seed": 1}, {"early_stop": True}, {"polish": "all"}, {"pareto_front": "final_population"}):
        with pytest.raises(ValueError, match=f"does not use {next(iter(ignored))}"):
            resolve(method="size_grid", **ignored)
    with pytest.raises(ValueError, match="max_designs applies to"):
        resolve(max_designs=100)
    with pytest.raises(ValueError, match="does not use pop_size, n_gen"):
        search(pop_size=4, n_gen=2)


def test_a_cut_round_goes_over_the_whole_front_in_one_direction_first(search, monkeypatch):
    batches = []
    score = optimization._score_in_batches

    def recorded(problem, x, n_procs):
        front = optimization._scored_front(problem) if problem.scored else []
        batches.append((sorted(front, key=lambda y: (problem.scored[y]["F"][0], y)), [tuple(row) for row in x]))
        score(problem, x, n_procs)

    monkeypatch.setattr(optimization, "_score_in_batches", recorded)
    search({"optimization": {"max_designs": 70}})

    front, first = batches[1]
    grid = set(batches[0][1])
    spread = [front[i] for i in optimization._spread_order(len(front))]
    # Fewer modules for every design of the front, before any other step.
    fewer = [(x[0] - 1, *x[1:]) for x in spread if x[0] > 1]
    expected = [x for x in dict.fromkeys(fewer) if x not in grid]
    assert len(expected) > 1 and first[: len(expected)] == expected


def test_the_spread_order_covers_the_range_from_the_first():
    assert optimization._spread_order(1) == [0]
    assert optimization._spread_order(9) == [0, 8, 4, 2, 6, 1, 3, 5, 7]

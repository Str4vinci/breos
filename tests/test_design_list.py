"""A list of designs gets the values of a search and of a fixed design, also when continued or extended from a file."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymoo")

from breos import optimization  # noqa: E402
from breos._restart_file import RestartFile  # noqa: E402
from breos.optimization import evaluate_design_list, evaluate_projected_design, extend_search_horizon  # noqa: E402
from tests.backend_parity import needs_numba  # noqa: E402
from tests.test_search_restart import BLAST, CONFIG, NATIVE, _load, _search, _years  # noqa: E402

# Off the search's grid on purpose: product sizes and a surveyed roof.
DESIGNS = pd.DataFrame(
    [
        (8, 5.12, 33.0, 172.5, "single"),
        (0, 5.0, 30.0, 180.0, "single"),
        (7, 0.0, 12.0, np.nan, "east_west"),
        (8, 2.56, 33.0, 172.5, "single"),
        (6, 5.12, 8.0, np.nan, "east_west"),
        (12, 0.0, 33.0, 172.5, "single"),
        (10, 5.12, 33.0, 172.5, "single"),
        (10, 2.56, 33.0, 172.5, "single"),
        (11, 5.12, 33.0, 172.5, "single"),
    ],
    columns=["Modules", "Battery_kWh", "Tilt", "Azimuth", "Layout"],
)

pytestmark = pytest.mark.filterwarnings("ignore::breos.degradation.validation.BlastExperimentalRangeWarning")


@pytest.fixture
def inputs(synthetic_weather):
    return synthetic_weather, _load()


def _score(inputs, years, designs=DESIGNS, *, battery=NATIVE, **kwargs):
    config = {**CONFIG, "battery": battery, **_years(years), **kwargs.pop("tables", {})}
    return evaluate_design_list(*inputs, config, designs, **kwargs)


def _assert_same(result, expected):
    for table in ("evaluated", "pareto"):
        pd.testing.assert_frame_equal(result.details[table], expected.details[table], check_exact=True)
    assert result.details["provenance"] == expected.details["provenance"]


def test_each_design_gets_the_values_of_a_fixed_design(inputs):
    evaluated = _score(inputs, 3).details["evaluated"]
    pd.testing.assert_frame_equal(evaluated[list(DESIGNS)], DESIGNS)
    config = {**CONFIG, "battery": NATIVE, **_years(3)}
    for row in evaluated.to_dict("records"):
        fixed = evaluate_projected_design(
            *inputs,
            config,
            n_modules=row["Modules"],
            battery_kwh=row["Battery_kWh"],
            tilt=row["Tilt"],
            azimuth=None if row["Layout"] == "east_west" else row["Azimuth"],
            layout=row["Layout"],
        )
        for name, value in fixed.metrics.items():
            assert row[name] == value or (pd.isna(row[name]) and pd.isna(value)), name


def test_missing_values_and_defaults_of_a_table(inputs):
    rows = DESIGNS.iloc[[2, 3]].astype(object)
    rows.loc[2, "Azimuth"] = pd.NA
    expected = _score(inputs, 1, DESIGNS.iloc[[2, 3]])
    _assert_same(_score(inputs, 1, rows), expected)
    # Without a Layout column, every design is one array.
    single = _score(inputs, 1, rows.loc[[3]].drop(columns="Layout")).details["evaluated"]
    assert single["NPV"].tolist() == expected.details["evaluated"]["NPV"].tolist()[1:]


def test_a_searched_table_gets_the_values_of_its_search(inputs):
    details = _search(inputs, battery=NATIVE).details
    result = _score(inputs, 3, details["evaluated"]).details
    pd.testing.assert_frame_equal(
        result["evaluated"], details["evaluated"].drop(columns="Evaluations"), check_exact=True, check_dtype=False
    )
    pd.testing.assert_frame_equal(result["pareto"], details["pareto"], check_exact=True, check_dtype=False)


@pytest.mark.parametrize(("battery", "n_procs"), [(NATIVE, 1), pytest.param(BLAST, 1, marks=needs_numba), (NATIVE, 2)])
def test_a_list_continued_and_extended_from_its_file_is_a_new_one(inputs, tmp_path, monkeypatch, battery, n_procs):
    old, new = tmp_path / "3.db", tmp_path / "5.db"
    write = RestartFile.write

    def interrupted(file, packed, used):
        if file.names():
            raise KeyboardInterrupt
        write(file, packed[:8], used[:8])
        if n_procs > 1:
            raise KeyboardInterrupt

    def stop(path, years, **kwargs):
        with monkeypatch.context() as patch:
            patch.setattr(RestartFile, "write", interrupted)
            with pytest.raises(KeyboardInterrupt):
                _score(inputs, years, battery=battery, restart_file=path, n_procs=n_procs, **kwargs)

    starts, project_years = [], optimization.project_years

    def recorded(*args, restart_from, **kwargs):
        starts.append(restart_from and restart_from[1])
        return project_years(*args, restart_from=restart_from, **kwargs)

    stop(old, 3)
    # From the interrupted list: the ninth design has no shorter record. Then this one is interrupted too.
    monkeypatch.setattr(optimization, "project_years", recorded)
    stop(new, 5, extend_from=old)
    if n_procs == 1:
        assert starts == [2 if battery is NATIVE else 3] * 8 + [None]
    longer = _score(inputs, 5, battery=battery, restart_file=new, extend_from=old, n_procs=n_procs)
    _assert_same(longer, _score(inputs, 5, battery=battery))
    assert longer.details["evaluation_counts"]["from_restart_file"] == 8

    continued = _score(inputs, 3, battery=battery, restart_file=old, n_procs=n_procs)
    _assert_same(continued, _score(inputs, 3, battery=battery))


@pytest.mark.parametrize("battery", [NATIVE, BLAST], ids=["native", "blast"])
def test_a_saved_list_takes_a_looser_end_of_life_rule_and_a_longer_horizon(inputs, tmp_path, battery):
    old = tmp_path / "3.db"
    saved = _score(inputs, 3, battery=battery, restart_file=old).details["evaluated"]
    assert saved["Projected_Total_Replacements"].max() > 0
    looser = {**battery, "eol_percentage": battery["eol_percentage"] - 0.02}
    changed = _score(inputs, 4, battery=looser, restart_file=tmp_path / "4.db", extend_from=old)
    _assert_same(changed, _score(inputs, 4, battery=looser))
    # Never fewer years, whatever the rule.
    with pytest.raises(ValueError, match=r"has a horizon of 3 year\(s\); simulation.years_projection cannot be less"):
        _score(inputs, 2, battery=looser, restart_file=tmp_path / "2.db", extend_from=old)


def test_a_saved_list_takes_other_designs(inputs, tmp_path):
    old, new = tmp_path / "2.db", tmp_path / "3.db"
    # Without a battery first, and then two sizes.
    _score(inputs, 2, DESIGNS.iloc[[2, 5]], restart_file=old)
    for rows, n_saved in (([6, 2, 3, 5], 2), ([3, 6, 0], 2)):
        grown = _score(inputs, 2, DESIGNS.iloc[rows], restart_file=old)
        _assert_same(grown, _score(inputs, 2, DESIGNS.iloc[rows]))
        assert grown.details["evaluation_counts"]["from_restart_file"] == n_saved
    # Five of these are in the file of the shorter horizon.
    _assert_same(_score(inputs, 3, restart_file=new, extend_from=old), _score(inputs, 3))


def test_wrong_rows_and_files_are_refused(inputs, tmp_path):
    two, path = DESIGNS.iloc[[2, 3]], tmp_path / "1.db"
    _score(inputs, 1, two, restart_file=path)
    for column, value, message in (
        ("Modules", 7.5, "whole number"),
        ("Battery_kWh", -1.0, "0 or more"),
        ("Azimuth", np.nan, "a single layout needs an Azimuth"),
        ("Layout", "flat", "must be one of single, east_west"),
        ("Layout", None, "must be one of single, east_west"),
        ("Tilt", "steep", "could not convert string"),
        ("Battery_kWh", True, "must be numbers, not True or False"),
    ):
        wrong = two.astype(object)
        wrong.loc[3, column] = value
        with pytest.raises(ValueError, match=f"designs row 1, .*{message}"):
            _score(inputs, 1, wrong)
    with pytest.raises(ValueError, match=r"optimization"):
        _score(inputs, 1, two, tables={"optimization": {"budget": 2000}})
    config = {**CONFIG, **_years(1)}
    with pytest.raises(ValueError, match='study was "list of designs" and is now "NSGA-II search"'):
        extend_search_horizon(*inputs, config, saved_search=path, restart_file=tmp_path / "2.db")
    with pytest.raises(ValueError, match="has a horizon of 1 year"):
        _score(inputs, 1, two, restart_file=tmp_path / "2.db", extend_from=path)
    with pytest.raises(ValueError, match="cannot save a study with battery.replacement_decision"):
        _score(inputs, 1, two, battery={"replacement_decision": "economic"}, restart_file=tmp_path / "2.db")
    assert not (tmp_path / "2.db").exists()


def test_a_list_without_a_feasible_design_has_an_empty_front(inputs):
    details = _score(inputs, 1, DESIGNS.iloc[[0, 3]], tables={"constraints": {"budget": 1.0}}).details
    assert len(details["evaluated"]) == 2 and not details["evaluated"]["Feasible"].any()
    assert details["pareto"].empty and "NPV" in details["pareto"]

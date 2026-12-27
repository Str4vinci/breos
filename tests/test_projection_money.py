"""Study runs that skip the frames give exactly the figures of the runs that build them."""

import inspect
from datetime import date

import numpy as np
import pandas as pd
import pytest

import breos.montecarlo as montecarlo
import breos.projection as projection
from breos._projection_money import money_from_frames, projected_money
from breos.app_config import resolve_app_config
from breos.economics import cost_analysis_projection, price_year_rows
from breos.montecarlo import MonteCarloSettings, run_montecarlo
from breos.optimization import _DesignStudy, resolve_optimization_config
from breos.projection import _valuation_arguments, _years_later, build_costs_dict, project_years
from tests.offline_app import TOU
from tests.test_design_list import CONFIG, _load, _years

BASE = {
    "location": "porto",
    "n_modules": 8,
    "annual_consumption_kwh": 4000,
    "battery_kwh": 5.0,
    "cost_preset": "residential_pt",
    "emissions_country": "PT",
    "resolution": "h",
    "projection_years": 25,
}


@pytest.fixture(scope="module")
def year_rows(tmp_path_factory):
    """The year rows of one 25 year run, as a study that keeps no frames gets them."""
    from tests.conftest import _write_multiyear_weather

    weather = _write_multiyear_weather(tmp_path_factory.mktemp("weather") / "multi.csv")
    runs = []
    original = montecarlo.run_projection
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(montecarlo, "run_projection", lambda *a, **k: runs.append(original(*a, **k)) or runs[-1])
        run_montecarlo(BASE, MonteCarloSettings(weather_file=str(weather), n_runs=1, years_per_run=25, seed=3))
    return runs[0].year_rows


def _both(rows, **config):
    resolved = resolve_app_config({**BASE, **config})
    costs = build_costs_dict(resolved.cfg, resolved)
    arguments = _valuation_arguments(resolved.cfg, resolved)
    yearly = price_year_rows(pd.DataFrame(rows), costs)
    frames = cost_analysis_projection(yearly_summary_df=yearly, costs=costs, num_years=len(rows), **arguments)
    return projected_money(rows, costs, **arguments), money_from_frames(yearly, frames)


@pytest.mark.parametrize(
    "config",
    [
        {},
        {"sell_price_inflation": 0.013, "import_price_escalation": 0.031, "om_escalation": 0.007},
        {"replacement_cost_learning": 0.05, "inverter_lifetime_years": 7, "discount_rate": 0.061},
        {"discount_rate": 0.0, "inflation_rate": 0.0},
        {"inverter_lifetime_years": 7, "costs": {"inverter_cost_fixed": 250.0, "inverter_replacement_labour": 180.0}},
        {"replacement_cost_learning": 0.05, "costs": {"battery_replacement_cost_fixed": 130.0}},
    ],
)
def test_money_from_rows_equals_money_from_frames(year_rows, config):
    rng = np.random.default_rng(11)
    for _ in range(20):
        # Vary every energy column, so that the payback lands in different years.
        rows = [
            {k: v * rng.uniform(0.3, 1.7) if k.endswith("_kWh") and v else v for k, v in row.items()}
            for row in year_rows
        ]
        for row in rows:
            row["Netted_At_Meter_kWh"] = 0.1 * min(row["Import_kWh"], row["Export_kWh"])
        for year in rng.choice(25, 2, replace=False):
            rows[year] = {**rows[year], "Replacements": 1, "Replacement_Year_Fraction": float(rng.uniform(0, 1))}
        fast, frames = _both(rows, **config)
        assert fast is not None
        assert fast.savings_npv.tolist() == frames.savings_npv.tolist()
        for name in fast._fields[2:]:
            np.testing.assert_array_equal(getattr(fast, name), getattr(frames, name), err_msg=name)


@pytest.mark.parametrize(
    "change", [{"Import_kWh": float("nan")}, {"Year": 3}, {"Replacement_Cost": 10.0}, {"Billed_Days": 30}]
)
def test_rows_the_arrays_do_not_cover_are_left_to_the_frames(year_rows, change):
    resolved = resolve_app_config(BASE)
    rows = [{**row, **change} for row in year_rows[:2]]
    assert (
        projected_money(rows, build_costs_dict(resolved.cfg, resolved), **_valuation_arguments(resolved.cfg, resolved))
        is None
    )


@pytest.mark.parametrize("battery_kwh", [0.0, 5.0])
@pytest.mark.parametrize("tariff", [None, TOU])
def test_montecarlo_gives_the_same_runs_with_and_without_yearly_frames(
    tmp_path, write_multiyear_weather, monkeypatch, battery_kwh, tariff
):
    weather = write_multiyear_weather(tmp_path / "multi.csv")
    config = {**BASE, "battery_kwh": battery_kwh, **({} if tariff is None else {"tariff": tariff})}
    settings = {"weather_file": str(weather), "n_runs": 16, "years_per_run": 4, "seed": 5}
    again = []
    run_again = projection._PvOnlyYear.run
    monkeypatch.setattr(projection._PvOnlyYear, "run", lambda *a: again.append(1) or run_again(*a))
    rows = run_montecarlo(config, MonteCarloSettings(**settings))
    assert bool(again) == (battery_kwh == 0.0)
    # Now with frames, and each PV-only year through the simulator.
    monkeypatch.setattr(montecarlo, "run_projection", _without_shared_years(montecarlo.run_projection))
    frames = run_montecarlo(config, MonteCarloSettings(**settings, collect_yearly=True))
    pd.testing.assert_frame_equal(rows.runs, frames.runs, check_exact=True)
    assert rows.yearly is None and frames.yearly is not None


def _without_shared_years(run_projection):
    return lambda *args, **kwargs: run_projection(*args, **{**kwargs, "pv_only_years": None})


def test_a_design_on_arrays_has_the_dc_of_the_frames(synthetic_weather):
    config = resolve_optimization_config({**CONFIG, **_years(1)})
    study = _DesignStudy.resolve(synthetic_weather, _load(), config, battery_kwh=5.0, execution_backend="python")
    designs = [[(8, 30.0, 180.0)], [(5, 15.0, 90.0), (6, 15.0, 270.0)], [(13, 30.0, 180.0)]]
    assert study._aligned_design(designs[0], True) is None
    study.align_year(study.dc_power(designs[0]), True)
    for arrays in designs:
        fast = study._aligned_design(arrays, True)
        assert fast is not None
        expected = study.align_year(study.dc_power(arrays), True)
        assert fast.pv_dc_w.tolist() == expected.pv_dc_w.tolist()
        assert fast.index.equals(expected.index)


def test_years_later_is_the_pandas_offset():
    for day in pd.date_range("2023-12-30", "2028-03-02", freq="D"):
        for years in (0, 1, 3, 4, 25, 76):
            assert _years_later(day.date(), years) == (day + pd.DateOffset(years=years)).date()
    assert _years_later(date(2096, 2, 29), 4) == date(2100, 2, 28)


def test_the_loop_returns_the_frame_unless_asked_for_rows():
    for function in (project_years, projection.run_projection):
        assert inspect.signature(function).parameters["rows_only"].default is False

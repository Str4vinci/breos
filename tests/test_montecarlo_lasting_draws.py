"""Draws that a Monte Carlo run keeps for all its years, and the count of finished runs."""

import multiprocessing

import numpy as np
import pandas as pd
import pytest

from breos import montecarlo
from breos._restart_file import unpack_record
from breos.cli import main
from breos.montecarlo import (
    MonteCarloSettings,
    _sample_import_price_growth,
    _sample_load_level,
    _sample_load_scale,
    run_montecarlo,
)
from tests.test_montecarlo_restart import BASE, TARIFF, VEHICLE, _records

CONFIG = {**BASE, "battery_replacement_min_remaining_years": 1.0}


@pytest.fixture
def study(tmp_path, write_multiyear_weather):
    weather = tmp_path / "weather.csv"
    write_multiyear_weather(weather, years=(2020, 2021, 2022))

    def run(config=CONFIG, *, progress=None, file=None, **settings):
        settings = {"n_runs": 4, "years_per_run": 3, "seed": 5, "collect_yearly": True, **settings}
        return run_montecarlo(
            config, MonteCarloSettings(weather_file=str(weather), **settings), progress=progress, restart_file=file
        )

    return run


def _same_runs(left, right):
    pd.testing.assert_frame_equal(left.runs, right.runs, check_exact=True)
    pd.testing.assert_frame_equal(left.yearly, right.yearly, check_exact=True)


def test_the_draws_have_the_spread_that_was_asked_for():
    settings = MonteCarloSettings(
        weather_file="", load_level_uncertainty=0.1, import_price_growth_uncertainty=0.01, load_uncertainty=0
    )
    levels = np.array([_sample_load_level(settings, run, 7) for run in range(6000)])
    growth = np.array([_sample_import_price_growth(settings, run, 7, 0.02) for run in range(6000)])
    assert levels.mean() == pytest.approx(1.0, abs=0.005) and levels.std() == pytest.approx(0.1, rel=0.03)
    assert np.median(growth) == pytest.approx(0.02, abs=0.0005) and growth.std() == pytest.approx(0.01, rel=0.03)
    assert abs(np.corrcoef(levels, growth)[0, 1]) < 0.05
    wide = MonteCarloSettings(weather_file="", load_level_uncertainty=5.0)
    assert min(_sample_load_level(wide, run, 7) for run in range(50)) == 0.0


def test_the_bounds_apply_once_to_the_product(monkeypatch):
    class Draw:
        def normal(self, *_):
            return 1.4

    assert _sample_load_scale(Draw(), 0.1, 0.0, 1.2, level=0.8) == pytest.approx(1.12)
    assert _sample_load_scale(Draw(), 0.1, 0.0, 1.2) == 1.2


def test_a_run_keeps_its_use_in_every_year(study):
    result = study(load_uncertainty=0, load_level_uncertainty=0.1)
    scales = result.yearly.pivot(index="run", columns="Year", values="Load_Scale")
    assert (scales.nunique(axis=1) == 1).all() and scales[1].nunique() == 4
    assert scales[1].tolist() == result.runs["load_level"].tolist()
    assert result.summary["load_level"]["count"] == 4
    assert "load_level_random_stream" in result.provenance

    yearly, both = study(), study(load_level_uncertainty=0.1)
    # The yearly draws and the weather years are those of a study without it.
    assert both.yearly["Weather_Year"].equals(yearly.yearly["Weather_Year"])
    level = both.yearly["run"].map(both.runs.set_index("run")["load_level"])
    np.testing.assert_allclose(both.yearly["Load_Scale"], yearly.yearly["Load_Scale"] * level, rtol=1e-15)


@pytest.mark.parametrize(
    "config", [CONFIG, {**TARIFF, "import_price_escalation": 0.03}], ids=["inflation", "escalation"]
)
def test_a_run_keeps_its_price_growth(study, config):
    plain, moved = study(config), study(config, import_price_growth_uncertainty=0.01)
    configured = config.get("import_price_escalation", 0.02)
    years = moved.yearly["Year"] - 1
    growth = moved.yearly["run"].map(moved.runs.set_index("run")["import_price_growth"])
    np.testing.assert_allclose(moved.yearly["Import_Price_Factor"], ((1 + growth) / (1 + configured)) ** years)
    assert (moved.yearly["Export_Price_Factor"] == 1.0).all()
    assert (moved.yearly.loc[years == 0, "Import_Price_Factor"] == 1.0).all()
    faster = moved.runs["import_price_growth"] > configured
    assert ((moved.runs["npv_savings"] > plain.runs["npv_savings"]) == faster).all()
    assert "price_model" not in moved.provenance and "import_price_growth_model" in moved.provenance
    # The export price may wander beside it.
    walk = study(config, import_price_growth_uncertainty=0.01, export_price_uncertainty=0.1)
    assert walk.yearly["Import_Price_Factor"].equals(moved.yearly["Import_Price_Factor"])
    assert walk.yearly["Export_Price_Factor"].nunique() > 1


def test_off_is_off(study):
    plain, zero = study(), study(load_level_uncertainty=0, import_price_growth_uncertainty=0)
    _same_runs(plain, zero)
    assert not {"load_level", "import_price_growth", "final_import_price_factor"} & set(plain.runs)


def test_backends_and_processes_draw_the_same(study):
    pytest.importorskip("numba")
    draws = {"load_level_uncertainty": 0.1, "import_price_growth_uncertainty": 0.01}
    reference = study(**draws, execution_backend="python")
    _same_runs(study(**draws, execution_backend="numba"), reference)
    _same_runs(study(**draws, execution_backend="python", n_procs=2), reference)


def test_lasting_use_spreads_the_savings_more_than_yearly_use(study):
    common = {"n_runs": 40, "years_per_run": 25, "collect_yearly": False}
    yearly = study(**common).runs["npv_savings"].std()
    lasting = study(**common, load_uncertainty=0, load_level_uncertainty=0.1).runs["npv_savings"].std()
    assert lasting > 2 * yearly


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"load_level_uncertainty": -0.1}, "load_level_uncertainty must be a finite"),
        ({"import_price_growth_uncertainty": float("nan")}, "import_price_growth_uncertainty must be a finite"),
        ({"import_price_growth_uncertainty": 1.0}, "0.01 is one point a year"),
        ({"import_price_growth_uncertainty": 0.01, "import_price_uncertainty": 0.05}, "set one"),
    ],
)
def test_wrong_settings_are_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        MonteCarloSettings(weather_file="", **settings)


@pytest.mark.parametrize(
    "extra", [{"battery_replacement_decision": "economic"}, {"vehicle": VEHICLE, "tariff": TARIFF["tariff"]}]
)
def test_price_growth_is_refused_where_price_paths_are(study, extra):
    with pytest.raises(ValueError, match="import_price_growth_uncertainty and price_path are not supported"):
        study({**CONFIG, **extra}, import_price_growth_uncertainty=0.01)


@pytest.mark.parametrize("setting", ["import_price_uncertainty", "load_level_uncertainty"])
def test_a_saved_run_keeps_the_key_its_draws_come_from(study, tmp_path, setting):
    # Another name would leave the draws out when a saved study continues.
    study(file=tmp_path / "runs.db", **{setting: 0.1})
    records = [unpack_record(content) for content in _records(tmp_path / "runs.db").values()]
    assert [record.sampling["price_entropy"] for record in records] == [5] * 4


@pytest.mark.parametrize("n_procs", [1, 2])
@pytest.mark.parametrize("saved", [False, True])
def test_progress_counts_every_run_and_changes_nothing(study, tmp_path, monkeypatch, n_procs, saved):
    monkeypatch.setattr(montecarlo, "_BATCH_RUNS_PER_WORKER", 1)
    counts = []
    result = study(
        progress=lambda *count: counts.append(count), n_procs=n_procs, file=tmp_path / "runs.db" if saved else None
    )
    assert counts == [(1, 4), (2, 4), (3, 4), (4, 4)]
    _same_runs(result, study())


@pytest.mark.parametrize("n_procs", [1, 2])
def test_progress_can_stop_a_study_that_then_continues(study, tmp_path, monkeypatch, n_procs):
    monkeypatch.setattr(montecarlo, "_BATCH_RUNS_PER_WORKER", 1)

    class Stopped(Exception):
        pass

    def stop_after(runs):
        def progress(finished, _runs):
            if finished == runs:
                raise Stopped

        return progress

    with pytest.raises(Stopped):
        study(progress=stop_after(1), n_procs=n_procs)
    with pytest.raises(Stopped):
        study(progress=stop_after(2), n_procs=n_procs, file=tmp_path / "runs.db")
    assert not multiprocessing.active_children()
    continued = study(n_procs=n_procs, file=tmp_path / "runs.db")
    # Both finished runs were stored before the callable heard of the second.
    assert continued.provenance["restart"]["from_restart_file"] == 2
    _same_runs(continued, study())


def test_progress_must_be_callable(study):
    with pytest.raises(TypeError, match="progress must be a callable"):
        study(progress=True)


def test_the_command_takes_the_settings_and_counts(tmp_path, write_multiyear_weather, capsys):
    weather = write_multiyear_weather(tmp_path / "weather.csv", years=(2020, 2021))
    config = tmp_path / "config.toml"
    config.write_text(
        "".join(f"{key} = {value!r}\n" for key, value in CONFIG.items())
        + f'[montecarlo]\nweather_file = "{weather}"\nload_level_uncertainty = 0.2\n'
    )
    out = tmp_path / "runs.csv"
    arguments = ["--runs", "2", "--years", "2", "--seed", "1", "--import-price-growth-uncertainty", "0.01"]
    assert main(["montecarlo", "--config", str(config), "--output", str(out), "--progress", *arguments]) == 0
    assert capsys.readouterr().err.endswith("\r1 of 2 runs\r2 of 2 runs\n")
    assert {"load_level", "import_price_growth"} <= set(pd.read_csv(out))

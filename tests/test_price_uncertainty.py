"""``import_price_uncertainty``: a price path of its own for each Monte Carlo trajectory."""

import numpy as np
import pytest

from breos.montecarlo import MonteCarloSettings, _sample_price_factors, build_year_cache, run_montecarlo
from tests.offline_app import TOU

BASE = {
    "location": "porto",
    "n_modules": 8,
    "annual_consumption_kwh": 3500,
    "battery_kwh": 5.0,
    "cost_preset": "residential_pt",
}
BOTH = {"import_price_uncertainty": 0.08, "export_price_uncertainty": 0.2, "price_correlation": 0.6}


@pytest.fixture
def study(tmp_path, write_multiyear_weather):
    weather = tmp_path / "weather_file.csv"
    write_multiyear_weather(weather, years=(2020, 2021, 2022))

    def run(config=BASE, years=4, file=None, old=None, **settings):
        settings = {"n_runs": 4, "seed": 5, "target_year": 2026, "collect_yearly": True, **settings}
        return run_montecarlo(
            config,
            MonteCarloSettings(weather_file=str(weather), years_per_run=years, **settings),
            restart_file=file and tmp_path / file,
            extend_from=old and tmp_path / old,
        )

    return run


def test_the_paths_have_the_stated_mean_spread_and_correlation():
    settings = MonteCarloSettings(weather_file="unused.csv", **BOTH)
    imports, exports = np.array([_sample_price_factors(settings, run, 7, 11) for run in range(6000)]).swapaxes(0, 1)
    assert (imports[:, 0] == 1.0).all() and (exports[:, 0] == 1.0).all()
    assert imports[:, -1].mean() == pytest.approx(1.0, abs=0.015)
    assert exports[:, -1].mean() == pytest.approx(1.0, abs=0.04)
    changes = [np.diff(np.log(factors), axis=1).ravel() for factors in (imports, exports)]
    assert [change.std() for change in changes] == pytest.approx([0.08, 0.2], rel=0.02)
    assert np.corrcoef(*changes)[0, 1] == pytest.approx(0.6, abs=0.02)
    longer = _sample_price_factors(settings, 3, 7, 20)
    np.testing.assert_array_equal(longer.imports[:11], imports[3])


@pytest.mark.parametrize("correlation", [-1.0, 1.0])
def test_full_correlation_moves_both_prices_together(correlation):
    settings = MonteCarloSettings(
        weather_file="unused.csv",
        import_price_uncertainty=0.1,
        export_price_uncertainty=0.1,
        price_correlation=correlation,
    )
    imports, exports = (np.diff(np.log(path)) + 0.005 for path in _sample_price_factors(settings, 0, 1, 9))
    np.testing.assert_allclose(exports, correlation * imports, atol=1e-14)


REFERENCE = {"currency": "EUR", "import_prices": {"all": 0.2}, "fixed_charge_per_day": 0.2}


@pytest.mark.parametrize("extra", [{}, {"tariff": TOU, "reference_tariff": REFERENCE}], ids=["flat", "tariffs"])
def test_each_price_moves_what_it_pays_and_nothing_else(study, extra):
    config = {**BASE, **extra}
    certain, uncertain = study(config), study(config, **BOTH)
    before, after = certain.yearly, uncertain.yearly
    imports, exports = after["Import_Price_Factor"], after["Export_Price_Factor"]
    for column in ("Cost_Import", "Cost_Daily", "Cost_No_Sys_Annual"):
        np.testing.assert_allclose(after[column], before[column] * imports, rtol=1e-12, err_msg=column)
    np.testing.assert_allclose(after["Revenue_Export"], before["Revenue_Export"] * exports, rtol=1e-12)
    # Weather, load, the simulation and its year-1 prices are those of the study without uncertainty.
    for column in ("Weather_Year", "Load_Scale", "Import_kWh", "Import_Cost", "Cost_Operation", "Cost_Replacement"):
        assert after[column].equals(before[column]), column
    assert (uncertain.runs["lcoe_per_kwh"] == certain.runs["lcoe_per_kwh"]).all()
    last = after.groupby("run")["Import_Price_Factor"].last().to_numpy()
    np.testing.assert_array_equal(uncertain.runs["final_import_price_factor"], last)
    assert "final_export_price_factor" in uncertain.summary and "final_export_price_factor" not in certain.summary


def test_zero_is_off_and_rows_give_the_figures_of_the_frames(study):
    assert study(import_price_uncertainty=0.0).runs.equals(study().runs)
    assert study(**BOTH, collect_yearly=False).runs.equals(study(**BOTH, n_procs=2).runs)


@pytest.mark.parametrize("seed", [5, None])
def test_a_longer_study_keeps_the_prices_of_its_first_years(study, seed):
    short = study(years=2, file="short.breos", seed=seed, **BOTH)
    longer = study(years=4, file="long.breos", old="short.breos", seed=seed, **BOTH)
    again = study(years=4, file="long.breos", seed=seed, **BOTH)
    columns = ["Weather_Year", "Import_Price_Factor", "Export_Price_Factor"]
    first = longer.yearly[longer.yearly["Year"] <= 2].reset_index(drop=True)
    assert first[columns].equals(short.yearly[columns])
    assert again.yearly.equals(longer.yearly)
    if seed is not None:
        assert study(years=4, seed=seed, **BOTH).yearly.equals(longer.yearly)


def test_the_summary_gives_the_share_of_runs_with_a_loss(study):
    result = study(**BOTH)
    assert result.summary["npv_savings"]["negative_probability"] == (result.runs["npv_savings"] < 0).mean()


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"import_price_uncertainty": -0.1}, "non-negative"),
        ({"import_price_uncertainty": 0.1, "export_price_uncertainty": 0.1}, "price_correlation"),
        ({"import_price_uncertainty": 0.1, "price_correlation": 0.5}, "price_correlation"),
        ({**BOTH, "price_correlation": 1.2}, "from -1 to 1"),
    ],
)
def test_settings_refusals(settings, message):
    with pytest.raises(ValueError, match=message):
        MonteCarloSettings(weather_file="unused.csv", **settings)


@pytest.mark.parametrize("entry", [run_montecarlo, build_year_cache])
def test_a_decision_on_later_prices_is_refused(entry):
    settings = MonteCarloSettings(weather_file="unused.csv", import_price_uncertainty=0.1)
    with pytest.raises(ValueError, match="economic"):
        entry({**BASE, "battery_replacement_decision": "economic"}, settings)


def test_a_restart_file_takes_zero_for_a_price_that_was_not_set(study):
    first = study(file="study.breos", import_price_uncertainty=0.1)
    again = study(file="study.breos", import_price_uncertainty=0.1, export_price_uncertainty=0.0)
    assert again.runs.equals(first.runs)
    with pytest.raises(ValueError, match="import_price_uncertainty"):
        study(file="study.breos", import_price_uncertainty=0.2)

"""Price projections and uncertain costs in Monte Carlo (ADR 0003 E20)."""

import json

import numpy as np
import pandas as pd
import pytest

from breos.app_config import validate_montecarlo_config
from breos.cli import main
from breos.montecarlo import (
    MonteCarloSettings,
    PriceFactors,
    PricePath,
    _follow_price_paths,
    _sample_cost_factors,
    build_year_cache,
    run_montecarlo,
)
from tests.test_montecarlo_restart import BASE, TARIFF, VEHICLE

# The battery is replaced within the four years.
CONFIG = {**BASE, "battery_replacement_min_remaining_years": 1.0, "battery_eol_percentage": 0.97}
REFERENCE = {
    "currency": "EUR",
    "import_prices": {"all": 0.2},
    "fixed_charge_per_day": 0.3,
    "import_price_escalation": 0.01,
}
EXPORT = {"price": "export", "years": [3, 5], "central": [0.5, 0.4], "low": [0.2, 0.0], "high": [1.0, 1.0]}
IMPORT = {"price": "import", "years": [5], "central": [1.1], "low": [0.8], "high": [1.6]}
COSTS = {"investment_uncertainty": 0.1, "om_uncertainty": 0.2}


@pytest.fixture
def study(tmp_path, write_multiyear_weather):
    weather = tmp_path / "weather.csv"
    write_multiyear_weather(weather, years=(2020, 2021, 2022))

    def run(config=CONFIG, *, file=None, old=None, cache=False, **settings):
        settings = {"n_runs": 4, "years_per_run": 4, "seed": 5, "collect_yearly": True, **settings}
        settings = MonteCarloSettings(weather_file=str(weather), **settings)
        if cache:
            return build_year_cache(config, settings)
        return run_montecarlo(
            config, settings, restart_file=file and tmp_path / file, extend_from=old and tmp_path / old
        )

    run.weather = weather
    return run


def _factors(settings, runs, years=8):
    ones = np.ones(years)
    cfg = {"inflation_rate": 0.02}
    return [_follow_price_paths(PriceFactors(ones, ones), settings, run, 7, cfg) for run in range(runs)]


def test_a_path_passes_through_its_points():
    path = PricePath(**EXPORT)
    np.testing.assert_allclose(path.ratios(0.0, 7), [1.0, 0.75, 0.5, 0.45, 0.4, 0.4, 0.4])
    np.testing.assert_allclose(path.ratios(-1.2815515655446004, 7), [1.0, 0.6, 0.2, 0.1, 0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(path.ratios(1.2815515655446004, 7), np.ones(7))
    # An export price falls to 0 at most, and an import price never does.
    assert path.ratios(-5.0, 7).min() == 0.0
    ratios = PricePath(**IMPORT).ratios(-5.0, 5)
    assert 0.0 < ratios[-1] == pytest.approx(1.1 * (0.8 / 1.1) ** (5.0 / 1.2815515655446004))
    assert repr(PricePath("import", [3.0], [1])) == repr(PricePath("import", (3,), (1.0,)))
    np.testing.assert_allclose(PricePath("import", (3,), (1.2,)).ratios(2.0, 4), [1.0, 1.1, 1.2, 1.2])


def test_the_range_holds_one_run_in_ten_on_each_side():
    settings = MonteCarloSettings(weather_file="", price_path=[IMPORT, EXPORT], price_correlation=0.6)
    drawn = _factors(settings, 6000)
    imports = np.array([factors.imports for factors in drawn])
    exports = np.array([factors.exports for factors in drawn]) / 1.02 ** np.arange(8)
    for year, low, central, high in ((3, 0.2, 0.5, 1.0), (5, 0.0, 0.4, 1.0)):
        points = np.quantile(exports[:, year - 1], [0.1, 0.5, 0.9])
        np.testing.assert_allclose(points, [low, central, high], atol=0.03)
    np.testing.assert_allclose(np.quantile(imports[:, 4], [0.1, 0.5, 0.9]), [0.8, 1.1, 1.6], rtol=0.03)
    assert (imports[:, 0] == 1.0).all() and (exports[:, 0] == 1.0).all()
    # A run keeps its place: the order of the runs is the same in every year, where no price is 0.
    assert (np.argsort(imports[:, 1]) == np.argsort(imports[:, 7])).all()
    ranks = np.argsort(np.argsort(np.stack([imports[:, 2], exports[:, 2]]), axis=1), axis=1)
    assert np.corrcoef(ranks)[0, 1] == pytest.approx(0.58, abs=0.04)


def test_a_path_gives_the_prices_of_the_years(study):
    plain = study()
    path = {"price": "export", "years": [3], "central": [0.5]}
    moved = study(price_path=[path])
    rows, before = moved.yearly, plain.yearly
    expected = np.array([1.0, 0.75, 0.5, 0.5])[rows["Year"] - 1] * 1.02 ** (rows["Year"] - 1)
    np.testing.assert_allclose(rows["Revenue_Export"], before["Revenue_Export"] * expected)
    np.testing.assert_allclose(moved.runs["final_export_price_factor"], 0.5 * 1.02**3)
    assert rows["Cost_Import"].equals(before["Cost_Import"])
    # The import price keeps its inflation, and the home without the system pays the same price.
    imports = study(price_path=[{**path, "price": "import"}]).yearly
    for column in ("Cost_Import", "Cost_Daily", "Cost_No_Sys_Annual"):
        np.testing.assert_allclose(imports[column], before[column] * np.interp(rows["Year"], [1, 3], [1.0, 0.5]))
    assert "price_path_model" in moved.provenance and "price_model" not in moved.provenance


def test_the_cost_factors_have_the_mean_one():
    settings = MonteCarloSettings(weather_file="", **COSTS)
    drawn = np.array([_sample_cost_factors(settings, run, 7) for run in range(8000)])
    np.testing.assert_allclose(drawn.mean(axis=0), 1.0, atol=0.01)
    np.testing.assert_allclose(np.log(drawn).std(axis=0), [0.1, 0.2], rtol=0.03)
    assert abs(np.corrcoef(drawn.T)[0, 1]) < 0.04


def test_each_run_has_costs_of_its_own(study):
    plain, moved = study(), study(**COSTS)
    runs = moved.runs.set_index("run")
    first = plain.yearly.groupby("run").first()
    investment = float((first["Cost_System_Cumulative"] - first["Cost_System_Annual"]).iloc[0])
    operation = moved.yearly["Cost_Operation"] / plain.yearly["Cost_Operation"]
    np.testing.assert_allclose(operation, moved.yearly["run"].map(runs["om_factor"]))
    paid = moved.yearly.groupby("run").first()
    np.testing.assert_allclose(
        paid["Cost_System_Cumulative"] - paid["Cost_System_Annual"], investment * runs["investment_factor"]
    )
    # Replacements are bought later, at their own price.
    assert moved.yearly["Cost_Replacement"].sum() > 0
    assert moved.yearly["Cost_Replacement"].equals(plain.yearly["Cost_Replacement"])
    for metric in ("lcoe_per_kwh", "irr", "npv_savings"):
        assert (moved.runs[metric] != plain.runs[metric]).all()
    only = study(investment_uncertainty=0.1)
    assert only.runs["investment_factor"].equals(moved.runs["investment_factor"]) and "om_factor" not in only.runs
    np.testing.assert_allclose(
        plain.runs["npv_savings"] - only.runs["npv_savings"], investment * (only.runs["investment_factor"] - 1.0)
    )
    assert only.summary["investment_factor"]["count"] == 4


def test_settings_that_are_off_change_nothing(study):
    plain, zero = study(), study(investment_uncertainty=0, om_uncertainty=0, price_path=[])
    assert zero.runs.equals(plain.runs) and zero.yearly.equals(plain.yearly)
    assert "cost_model" not in zero.provenance and "price_path_model" not in zero.provenance


@pytest.mark.parametrize(
    "extra",
    [
        {"investment_uncertainty": 0.1},
        {"om_uncertainty": 0.1},
        {"price_path": [EXPORT]},
        {"price_path": [{**EXPORT, "low": None, "high": None}]},
        {"price_path": [IMPORT, EXPORT], "price_correlation": -0.4, **COSTS, "load_level_uncertainty": 0.1},
    ],
)
def test_a_continued_and_an_extended_study_keep_their_draws(study, extra):
    """Without a seed, so that the draws can come from the file alone."""
    extra = {**extra, "seed": None, "collect_yearly": False}
    short = study(file="a", years_per_run=3, **extra)
    again = study(file="a", years_per_run=3, n_procs=2, **extra)
    pd.testing.assert_frame_equal(again.runs, short.runs, check_exact=True)
    longer = study(file="b", old="a", years_per_run=4, **extra)
    for factor in ("investment_factor", "om_factor", "load_level"):
        if factor in short.runs:
            assert longer.runs[factor].equals(short.runs[factor])
    if "price_path" in extra:
        assert (longer.runs["final_export_price_factor"] != short.runs["final_export_price_factor"]).any()
        # The source of a projection is no setting of the study.
        paths = [{**path, "source": "read elsewhere"} for path in extra["price_path"]]
        assert study(file="a", years_per_run=3, **{**extra, "price_path": paths}).runs.equals(short.runs)
        moved = [{**path, "central": [0.99 * ratio for ratio in path["central"]]} for path in paths]
        with pytest.raises(ValueError, match="price_path"):
            study(file="a", years_per_run=3, **{**extra, "price_path": moved})


def test_workers_give_the_same_runs(study):
    settings = {"price_path": [IMPORT, EXPORT], "price_correlation": 0.5, **COSTS}
    one, two = study(**settings), study(**settings, n_procs=2)
    pd.testing.assert_frame_equal(one.runs, two.runs, check_exact=True)
    rows = study(**settings, collect_yearly=False)
    pd.testing.assert_frame_equal(one.runs, rows.runs, check_exact=True)


def test_uncertain_costs_leave_an_economic_replacement_as_it_is(study):
    config = {**CONFIG, "battery_replacement_decision": "economic"}
    plain, moved = study(config), study(config, **COSTS)
    assert moved.runs["total_replacements"].equals(plain.runs["total_replacements"])
    assert moved.yearly["Cost_Replacement"].equals(plain.yearly["Cost_Replacement"])


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"price_path": [{**EXPORT, "price": "gas"}]}, "'import' or 'export'"),
        ({"price_path": [{**EXPORT, "low": None}]}, "low and high together"),
        ({"price_path": [{**EXPORT, "years": [1, 5]}]}, "from 2"),
        ({"price_path": [{**EXPORT, "years": [5, 3]}]}, "years must rise"),
        ({"price_path": [{**EXPORT, "central": [0.5]}]}, "one number for each of the 2 years"),
        ({"price_path": [{**EXPORT, "low": [0.6, 0.0]}]}, "low <= central <= high"),
        ({"price_path": [{**IMPORT, "low": [0.0]}]}, "above 0"),
        ({"price_path": [EXPORT, EXPORT]}, "one for 'export' at most"),
        ({"price_path": [EXPORT], "export_price_uncertainty": 0.1}, "set one"),
        ({"price_path": [IMPORT], "import_price_growth_uncertainty": 0.01}, "set one"),
        ({"price_path": [IMPORT, EXPORT]}, "price_correlation"),
        ({"price_path": [EXPORT], "price_correlation": 0.5}, "price_correlation"),
        ({"investment_uncertainty": 10}, "at most 1"),
        ({"om_uncertainty": -0.1}, "om_uncertainty must be a finite"),
    ],
)
def test_bad_settings_are_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        MonteCarloSettings(weather_file="", **settings)


@pytest.mark.parametrize(
    ("config", "settings", "message"),
    [
        ({"sell_price_inflation": 0.01}, {"price_path": [EXPORT]}, "remove sell_price_inflation"),
        ({"import_price_escalation": 0.03}, {"price_path": [IMPORT]}, "remove import_price_escalation"),
        (
            {**TARIFF, "reference_tariff": REFERENCE},
            {"price_path": [IMPORT]},
            "remove reference_tariff.import_price_escalation",
        ),
        ({"battery_replacement_decision": "economic"}, {"price_path": [EXPORT]}, "economic"),
        ({"vehicle": VEHICLE}, {"price_path": [EXPORT]}, "vehicle"),
        ({"vehicle": VEHICLE}, {"om_uncertainty": 0.1}, "vehicle"),
        ({"loan": {"share": 0.5, "rate": 0.04, "years": 2}}, {"investment_uncertainty": 0.1}, "loan"),
    ],
)
def test_what_reads_the_money_elsewhere_is_refused(study, config, settings, message):
    for cache in (False, True):
        with pytest.raises(ValueError, match=message):
            study({**CONFIG, **config}, cache=cache, **settings)


def test_the_table_of_a_config_file(study, tmp_path, capsys):
    table = {"price_path": [EXPORT], "om_uncertainty": 0.1}
    checked = validate_montecarlo_config({"montecarlo": table})
    assert checked["price_path"] == (PricePath(**EXPORT),)
    with pytest.raises(TypeError, match=r"\[\[montecarlo.price_path\]\]"):
        validate_montecarlo_config({"montecarlo": {"price_path": EXPORT}})
    with pytest.raises(ValueError, match="centre"):
        validate_montecarlo_config({"montecarlo": {"price_path": [{**EXPORT, "centre": [1, 1]}]}})

    config = tmp_path / "study.toml"
    config.write_text(
        'location = "porto"\nn_modules = 8\nannual_consumption_kwh = 3500\n'
        f'[montecarlo]\nweather_file = "{study.weather}"\nn_runs = 3\nyears_per_run = 3\nseed = 1\n'
        '[[montecarlo.price_path]]\nprice = "export"\nyears = [3]\ncentral = [0.5]\nsource = "a report"\n'
    )
    arguments = ["montecarlo", "--config", str(config), "--output", str(tmp_path / "runs.csv")]
    assert main([*arguments, "--investment-uncertainty", "0.1", "--json"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["settings"]["price_path"][0]["source"] == "a report"
    assert printed["settings"]["investment_uncertainty"] == 0.1
    assert "sampling_error" not in printed
    runs = pd.read_csv(tmp_path / "runs.csv")
    np.testing.assert_allclose(runs["final_export_price_factor"], 0.5 * 1.02**2)

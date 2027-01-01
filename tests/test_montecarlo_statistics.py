"""The sampling error of a study, and two systems compared run by run."""

import json

import numpy as np
import pandas as pd
import pytest

import breos
from breos.cli import main
from breos.montecarlo import MonteCarloResult, MonteCarloSettings, run_montecarlo
from tests.test_montecarlo_restart import BASE, TARIFF, VEHICLE

CONFIG = {**BASE, "battery_kwh": 0.0}
WITH_BATTERY = {**BASE, "battery_kwh": 5.0}
REFERENCE = {"currency": "EUR", "import_prices": {"all": 0.2}, "fixed_charge_per_day": 0.3}


def _study_of(values, metric="npv_savings"):
    runs = pd.DataFrame({"run": range(1, len(values) + 1), metric: np.asarray(values, dtype=float)})
    return MonteCarloResult(runs, {}, MonteCarloSettings(weather_file="", n_runs=len(values)))


def test_the_limits_are_those_of_the_sorted_runs():
    limits = breos.sampling_limits(_study_of(np.random.default_rng(1).permutation(np.arange(1.0, 101.0))))
    assert limits.loc["p10", ["low", "high"]].tolist() == [5, 17]
    assert limits.loc["p50", ["low", "high"]].tolist() == [40, 61]
    assert limits.loc["p90", ["low", "high"]].tolist() == [84, 96]
    assert limits.loc["mean"].tolist() == pytest.approx([50.5, 44.743, 56.257], abs=0.001)
    # No loss in 100 runs does not mean that there is none.
    assert limits.loc["negative_probability"].tolist() == pytest.approx([0.0, 0.0, 0.0370], abs=1e-4)
    assert breos.sampling_limits(_study_of(np.arange(-3.0, 7.0))).loc["negative_probability", "value"] == 0.3


def test_too_few_runs_have_no_limits():
    assert breos.sampling_limits(_study_of(np.arange(35.0))).loc["p10", "low":].isna().tolist() == [True, False]
    assert breos.sampling_limits(_study_of(np.arange(36.0))).loc[["p10", "p90"]].notna().all(axis=None)
    one = breos.sampling_limits(_study_of([7.0]))
    assert (one["value"][["mean", "p10", "p50", "p90"]] == 7.0).all()
    assert one.loc[["mean", "p10", "p50", "p90"], ["low", "high"]].isna().all(axis=None)


def test_the_limits_hold_the_true_value_in_19_of_20_studies():
    rng = np.random.default_rng(3)
    true = {"mean": np.exp(0.5), "p10": np.exp(-1.2815515655), "p50": 1.0, "p90": np.exp(1.2815515655)}
    inside = dict.fromkeys(true, 0)
    for _ in range(1000):
        limits = breos.sampling_limits(_study_of(rng.lognormal(size=200)))
        for name, value in true.items():
            inside[name] += limits.loc[name, "low"] <= value <= limits.loc[name, "high"]
    assert all(inside[name] >= 940 for name in ("p10", "p50", "p90")), inside
    # The mean of a skewed distribution is the harder one.
    assert inside["mean"] >= 900, inside


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    from tests.conftest import _write_multiyear_weather

    folder = tmp_path_factory.mktemp("weather")
    for name, years in (("a", (2020, 2021, 2022)), ("same", (2020, 2021, 2022)), ("other", (2021, 2022, 2023))):
        _write_multiyear_weather(folder / f"{name}.csv", years=years)

    def run(config=CONFIG, *, weather="a", **settings):
        settings = {"n_runs": 40, "years_per_run": 3, "seed": 5, "import_price_uncertainty": 0.1, **settings}
        return run_montecarlo(config, MonteCarloSettings(weather_file=str(folder / f"{weather}.csv"), **settings))

    run.folder = folder
    return run


def test_a_battery_is_compared_in_the_same_years(study):
    plain, battery = study(), study(WITH_BATTERY)
    compared = breos.compare_runs(plain, battery)
    expected = battery.runs["npv_savings"].to_numpy() - plain.runs["npv_savings"].to_numpy()
    np.testing.assert_array_equal(compared.difference, expected)
    assert compared.difference.index.tolist() == list(range(1, 41)) and compared.metric == "npv_savings"
    assert compared.statistics.loc["mean", "value"] == pytest.approx(expected.mean())
    assert compared.statistics.loc["second_higher", "value"] == (expected > 0).mean()
    # The pairs share their weather and prices, so the difference varies less than the two studies would alone.
    alone = np.hypot(plain.runs["npv_savings"].std(), battery.runs["npv_savings"].std())
    assert compared.difference.std() < 0.7 * alone
    back = breos.compare_runs(battery, plain)
    assert back.statistics.loc["second_higher", "value"] == (expected < 0).mean()


def test_a_system_equals_itself(study):
    compared = breos.compare_runs(study(), study(n_procs=2, collect_yearly=True, weather="same"))
    assert (compared.difference == 0.0).all()
    assert compared.statistics.loc["equal"].tolist() == pytest.approx([1.0, 0.9124, 1.0], abs=1e-3)
    assert compared.statistics.loc["second_higher", "value"] == 0.0


def test_the_same_settings_written_in_another_way(study):
    paths = [{"price": "import", "years": [3], "central": [1.1]}, {"price": "export", "years": [3], "central": [0.5]}]
    tax = {"rate": 0.2}
    first = study(
        {**CONFIG, "export_tax": tax, "montecarlo": {"n_procs": 1}}, import_price_uncertainty=None, price_path=paths
    )
    second = study(
        {**CONFIG, "export_tax": {**tax, "free_income": 0}, "montecarlo": {"n_procs": 2}},
        import_price_uncertainty=0,
        om_uncertainty=0,
        price_path=[{**path, "source": "a report"} for path in reversed(paths)],
    )
    assert (breos.compare_runs(first, second).difference == 0.0).all()


def test_the_price_of_battery_export_is_no_part_of_the_system(study):
    def sells(price, **extra):
        return study({**TARIFF, "export": {"prices": {"all": price}}, **extra})

    with pytest.raises(ValueError, match="export.prices"):
        breos.compare_runs(sells(0.15), sells(0.30))
    shared = {"reference_tariff": REFERENCE}
    assert breos.compare_runs(sells(0.15, **shared), sells(0.30, **shared)).difference.gt(0.0).all()


def test_what_belongs_to_the_system_may_differ(study):
    first = study({**CONFIG, "reference_tariff": REFERENCE})
    others = [
        {
            "reference_tariff": REFERENCE,
            "tilt": 10,
            "pv_loss_overrides": {"soiling": 4.0},
            "inverter_lifetime_years": 9,
        },
        {**TARIFF, "reference_tariff": REFERENCE, "costs": {"installation_cost_per_kwp": 300.0}},
        {"reference_tariff": REFERENCE, "loan": {"share": 0.5, "rate": 0.04, "years": 2}, "support": [{"amount": 10}]},
    ]
    for extra in others:
        assert breos.compare_runs(first, study({**CONFIG, **extra})).difference.ne(0.0).any() or "loan" in extra
    # The configured growth may be written out or not.
    breos.compare_runs(study(), study({**CONFIG, "import_price_escalation": 0.02, "om_escalation": 0.02}))


@pytest.mark.parametrize(
    ("config", "settings", "named"),
    [
        ({}, {"seed": 6}, "montecarlo.seed"),
        ({}, {"n_runs": 41}, "montecarlo.n_runs"),
        ({}, {"years_per_run": 2}, "years_per_run"),
        ({}, {"import_price_uncertainty": 0.2}, "montecarlo.import_price_uncertainty"),
        ({}, {"weather": "other"}, "the weather file"),
        ({"annual_consumption_kwh": 5000}, {}, "annual_consumption_kwh"),
        ({"resolution": "15min"}, {}, "resolution"),
        ({"location": "lisbon"}, {}, "location"),
        ({"discount_rate": 0.05}, {}, "discount_rate"),
        ({"sell_price_inflation": 0.01}, {}, "export_price_escalation"),
        ({"import_price_escalation": 0.04}, {}, "import_price_escalation"),
        ({"export_tax": {"rate": 0.2}}, {}, "export_tax"),
        ({"costs": {"electricity_cost": 0.5}}, {}, "the flat electricity prices"),
        (TARIFF, {}, "tariff"),
        ({"reference_tariff": REFERENCE}, {}, "reference_tariff"),
        ({"export": {"site_import_limit_kva": 3.45}}, {}, "the import limit of the site"),
    ],
)
def test_any_other_difference_is_named(study, config, settings, named):
    first, second = study(), study({**CONFIG, **config}, **settings)
    for pair in ((first, second), (second, first)):
        with pytest.raises(ValueError, match=f"they also differ in .*{named}"):
            breos.compare_runs(*pair)


def test_studies_that_cannot_be_compared(study):
    with pytest.raises(ValueError, match="same seed"):
        breos.compare_runs(study(seed=None), study(seed=None))
    with pytest.raises(ValueError, match="'payback_year', for example because they did not pay back"):
        breos.compare_runs(study(), study(WITH_BATTERY), "payback_year")
    with pytest.raises(ValueError, match="no column 'npv'"):
        breos.sampling_limits(study(), "npv")
    with pytest.raises(ValueError, match="vehicle"):
        vehicle = study({**BASE, "vehicle": VEHICLE}, import_price_uncertainty=None, n_runs=1)
        breos.compare_runs(vehicle, vehicle)


def test_the_command_reports_the_sampling_error_when_asked(study, tmp_path, capsys):
    config = tmp_path / "study.toml"
    config.write_text(
        'location = "porto"\nn_modules = 8\nannual_consumption_kwh = 3500\n'
        f'[montecarlo]\nweather_file = "{study.folder / "a.csv"}"\nn_runs = 10\nyears_per_run = 2\nseed = 1\n'
    )
    arguments = ["montecarlo", "--config", str(config), "--output", str(tmp_path / "runs.csv")]
    assert main(arguments) == 0
    assert "Sampling error" not in capsys.readouterr().out
    assert main([*arguments, "--sampling-error"]) == 0
    printed = capsys.readouterr().out
    assert "Sampling error of npv_savings (10 runs, 95 % limits)" in printed and "P10" in printed
    assert main([*arguments, "--sampling-error", "--json"]) == 0
    record = json.loads(capsys.readouterr().out)["sampling_error"]["npv_savings"]
    assert record["p10"]["low"] is None and record["p50"]["low"] < record["p50"]["value"] < record["p50"]["high"]

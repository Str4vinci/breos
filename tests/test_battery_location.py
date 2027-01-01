"""``battery_location``: an outdoor battery in shade is at the weather's air temperature."""

import pytest

from breos.app_config import resolve_app_config
from breos.montecarlo import MonteCarloSettings, run_montecarlo
from breos.optimization_config import resolve_optimization_config
from tests.test_app_replacement_control import _design_inputs, _optimizer_app, _optimizer_design, serve_app_inputs
from tests.test_replacement_settings import APP, OPTIMIZER
from tests.test_terminal_replacement import _app, _mc_config

OFF = {"enabled": False}


def _result(**battery):
    return _app(battery_eol_percentage=0.7, **battery).result()


def _numbers(result):
    del result["provenance"]
    return result


def test_outdoors_in_shade_is_the_weather_without_the_indoor_model():
    outdoors = _result(battery_location="outdoors_shade")
    assert outdoors["provenance"]["resolved_config"]["battery_location"] == "outdoors_shade"
    indoors = _result()
    assert outdoors["battery_soh_end_pct"] != indoors["battery_soh_end_pct"]
    assert _numbers(outdoors) == _numbers(_result(battery_indoor_model=OFF))
    assert _numbers(indoors) == _numbers(_result(battery_location="indoors"))


def test_monte_carlo_takes_the_location(tmp_path, write_multiyear_weather):
    weather = tmp_path / "weather.csv"
    write_multiyear_weather(weather, years=(2020, 2021))
    settings = MonteCarloSettings(weather_file=str(weather), n_runs=2, seed=1)
    health = [
        run_montecarlo(_mc_config(**battery), settings).runs["final_soh_pct"].tolist()
        for battery in ({"battery_location": "outdoors_shade"}, {"battery_indoor_model": OFF}, {})
    ]
    assert health[0] == health[1] != health[2]


def test_app_and_the_optimizer_agree_outdoors(monkeypatch):
    weather, load = _design_inputs()
    serve_app_inputs(monkeypatch, weather, load)
    battery = {"location": "outdoors_shade", "indoor_model": None, "temperature": "weather"}
    app, design = _optimizer_app(load, 2, **battery), _optimizer_design(2, **battery)
    assert app.result()["npv_savings"] == round(design.metrics["Projected_NPV"], 2)


@pytest.mark.parametrize(
    "other, message",
    [
        ({"temperature": 20.0}, "takes the air temperature from the weather"),
        ({"indoor_model": OFF}, "describes a battery indoors"),
    ],
)
def test_a_second_description_of_the_temperature_is_refused(other, message):
    battery = {"location": "outdoors_shade", **other}
    with pytest.raises(ValueError, match=message):
        resolve_app_config({**APP, **{f"battery_{key}": value for key, value in battery.items()}})
    with pytest.raises(ValueError, match=message):
        resolve_optimization_config({**OPTIMIZER, "battery": battery})


def test_an_unknown_place_is_refused():
    with pytest.raises(ValueError, match="battery_location"):
        resolve_app_config({**APP, "battery_location": "garage"})

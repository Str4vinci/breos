"""Weather from NASA POWER. Every response here is built in the test."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from breos import App, nasa_power
from breos.app_config import override_config
from breos.montecarlo import MonteCarloSettings, build_year_cache, run_montecarlo
from breos.nasa_power import _HOURS, _NAMES, _join_months, _typical_months, fetch_nasa_power_weather

ORDINARY = 2014
APP = {"location": "porto", "n_modules": 4, "annual_consumption_kwh": 3000, "projection_years": 2}


def _year(year: int) -> pd.DataFrame:
    """A bell of sunlight per day, brighter and warmer the farther ``year`` is after 2014."""
    index = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
    sun = np.clip(np.sin((index.hour + 0.5 - 6) / 12 * np.pi), 0, None)
    scale = (1 + 0.01 * (year - ORDINARY)) * (1 + 0.1 * np.sin(index.dayofyear))
    columns = [600 * sun * scale, 500 * sun * scale, 200 * sun * scale, 15 * scale, 3 * scale, 70 * scale]
    return pd.DataFrame(dict(zip(nasa_power._COLUMNS, columns)), index=index)


@pytest.fixture
def nasa(monkeypatch, tmp_path):
    """A NASA POWER that answers from :func:`_year`; ``nasa.missing`` hours come back as the fill value."""

    class Service:
        def __init__(self):
            self.requests, self.missing = [], []

    service = Service()

    def get(_session, url, params, timeout):
        service.requests.append((params["start"], params["end"]))
        response = requests.Response()
        response.status_code = 200
        frame = pd.concat([_year(y) for y in range(int(params["start"][:4]), int(params["end"][:4]) + 1)])
        frame.loc[frame.index.isin(service.missing)] = -999.0
        frame.index = frame.index.strftime("%Y%m%d%H")
        body = {"header": {"title": "test", "fill_value": -999.0}, "properties": {"parameter": frame.to_dict()}}
        response._content = json.dumps(body).encode()
        return response

    monkeypatch.setattr(requests.Session, "get", get)
    monkeypatch.setenv("BREOS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)
    return service


def _hours(year: int) -> np.ndarray:
    frame = _year(year)
    return frame[~((frame.index.month == 2) & (frame.index.day == 29))].to_numpy()


def test_the_typical_year_takes_the_most_ordinary_month_of_all_years():
    years = {year: _hours(year) for year in range(2005, 2024)}
    assert _typical_months(years) == dict.fromkeys(range(1, 13), ORDINARY)
    # June 2014 becomes dull, so another year has the typical June.
    june = pd.date_range("2001-01-01", periods=_HOURS, freq="h").month == 6
    years[ORDINARY] = np.where(june[:, None], 0.5, 1.0) * years[ORDINARY]
    chosen = _typical_months(years)
    assert chosen.pop(6) != ORDINARY
    assert set(chosen.values()) == {ORDINARY}


def test_joined_months_blend_temperature_but_not_sunlight():
    years = {2010: np.zeros((_HOURS, len(_NAMES))), 2011: np.full((_HOURS, len(_NAMES)), 16.0)}
    joined = _join_months(years, {month: 2010 if month < 7 else 2011 for month in range(1, 13)})
    july = 181 * 24
    ghi, temperature = joined[:, _NAMES.index("ghi")], joined[:, _NAMES.index("temp_air")]
    assert ghi[july - 1 : july + 1].tolist() == [0.0, 16.0]
    assert temperature[july - 9 : july + 9].tolist() == [0.0, *(np.arange(16) + 0.5), 16.0]
    # December joins January.
    assert temperature[[-9, -1, 0, 8]].tolist() == [16.0, 8.5, 7.5, 0.0]


def test_december_and_january_that_meet_stay_as_they_are():
    # 2010 starts at 10 degrees and ends at 30; 2011 starts at -10 and ends at 10.
    ramp = np.linspace(0, 20, _HOURS)[:, None] * np.ones(len(_NAMES))
    years = {2010: 10 + ramp, 2011: -10 + ramp}
    joined = _join_months(years, {month: 2010 if month < 7 else 2011 for month in range(1, 13)})
    temperature = joined[:, _NAMES.index("temp_air")]
    assert temperature[np.arange(-10, 10)] == pytest.approx(10, abs=0.03)


@pytest.mark.parametrize(
    ("timezone", "first_utc", "sample_year", "hours"),
    [
        ("Europe/Berlin", "2024-12-31 23:00", 2025, 8760),
        ("America/Denver", "2028-01-01 07:00", 2028, 8784),
        ("Asia/Kolkata", "2025-01-01 00:00", 2025, 8760),
    ],
)
def test_rows_keep_their_utc_hour_and_start_at_local_midnight(nasa, timezone, first_utc, sample_year, hours):
    weather, _ = fetch_nasa_power_weather(40.0, 0.0, 2019, sample_year=sample_year, timezone=timezone)
    assert len(weather) == hours
    assert weather.index[0] == pd.Timestamp(first_utc, tz="UTC")
    source = _year(2019)["ALLSKY_SFC_SW_DWN"]
    utc = weather.index.tz_convert("UTC")
    for row in (0, 12, 5000, -1):
        assert weather["ghi"].iloc[row] == pytest.approx(source[utc[row].tz_localize(None).replace(year=2019)])


def test_an_app_run_uses_nasa_records_its_choice_and_downloads_once(nasa):
    Path("weather").mkdir()
    Path("weather/porto_tmy_2005_2023_pvgis-sarah3.csv").write_text("a local file that must not be read")
    config = {**APP, "weather_provider": "nasa-power"}
    app = App(config)
    app.simulate()
    weather = app.result()["provenance"]["weather"] if callable(app.result) else app.result["provenance"]["weather"]
    assert weather["source"] == "NASA_POWER"
    assert weather["horizon"]["status"] == "not_applied"
    assert weather["year_selection"]["months"] == {str(month): ORDINARY for month in range(1, 13)}
    assert [start for start, _end in nasa.requests] == ["20050101", "20100101", "20150101", "20200101"]
    App(config).simulate()
    assert len(nasa.requests) == 4


def test_a_year_with_missing_hours_is_refused(nasa):
    nasa.missing = [pd.Timestamp("2019-03-01 05:00"), pd.Timestamp("2019-03-01 06:00")]
    with pytest.raises(
        ValueError, match="no complete weather for 2019: 2 hours are missing, the first at 2019-03-01 05"
    ):
        fetch_nasa_power_weather(41.0, -8.0, 2019, timezone="Europe/Lisbon")


def test_the_year_nearest_the_average_is_one_real_year(nasa):
    weather, metadata = fetch_nasa_power_weather(41.0, -8.0, "nearest-average", timezone="UTC")
    assert metadata["year_selection"] == {"method": "nearest-average", "period": [2005, 2023], "year": ORDINARY}
    assert weather["temp_air"].to_numpy() == pytest.approx(_hours(ORDINARY)[:, 3])


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"weather_year": 2019}, "'weather_year' needs weather_provider = 'nasa-power'"),
        ({"weather_provider": "nasa-power", "weather_source": "pvgis-sarah3"}, "'weather_source' reads a local file"),
        ({"weather_provider": "nasa-power", "weather_year": 1999}, "or a year from 2001 to"),
        ({"weather_provider": "nasa"}, "weather_provider"),
    ],
)
def test_settings_that_cannot_work_together_are_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        App({**APP, **settings})


@pytest.mark.parametrize(
    ("base", "override", "left"),
    [
        ({"weather_source": "pvgis-sarah3"}, {"weather_provider": "nasa-power"}, {}),
        ({"weather_provider": "nasa-power", "weather_year": 2019}, {"weather_file": "a.csv"}, {}),
        ({"weather_provider": "nasa-power", "weather_year": 2019}, {"weather_provider": "pvgis"}, {}),
        ({"weather_year": 2019}, {"weather_provider": "nasa-power"}, {"weather_year": 2019}),
        ({"weather_file": "a.csv"}, {"weather_provider": "pvgis"}, {"weather_file": "a.csv"}),
    ],
)
def test_a_flag_replaces_the_weather_setting_it_conflicts_with(base, override, left):
    kept = override_config(base, override)
    assert {key: value for key, value in kept.items() if key not in override} == left


def test_monte_carlo_refuses_the_provider_it_would_not_use():
    settings = MonteCarloSettings(weather_file="unused.csv")
    for study in (build_year_cache, run_montecarlo):
        with pytest.raises(ValueError, match="'nasa-power' is not used by Monte Carlo"):
            study({**APP, "weather_provider": "nasa-power", "weather_year": 2019}, settings)


def test_an_answer_without_a_column_is_a_failed_download(nasa, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "_year", lambda year, full=_year: full(year).drop(columns="RH2M"))
    with pytest.raises(requests.RequestException, match="without 'RH2M'"):
        fetch_nasa_power_weather(41.0, -8.0, 2019, timezone="UTC")


def test_a_pvgis_error_without_a_message_names_the_other_provider(monkeypatch, tmp_path):
    def no_message(*_args, **_kwargs):
        raise KeyError("message")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BREOS_CACHE_DIR", "off")
    monkeypatch.setattr("pvlib.iotools.get_pvgis_tmy", no_message)
    with pytest.raises(ConnectionError, match="--weather-provider nasa-power"):
        App(APP).simulate()


def _answer(status, body):
    response = requests.Response()
    response.status_code, response._content = status, body
    return response


@pytest.mark.parametrize(
    ("answer", "problem"),
    [
        (requests.ConnectionError("no route"), "does not answer"),
        (requests.Timeout("timed out"), "does not answer"),
        (_answer(503, b"down"), "is down .*error 503"),
        (_answer(200, b"<html>maintenance</html>"), "is down .*not answer with weather data"),
        (_answer(400, b'{"message": "Location over sea"}'), "did not supply weather .*over sea"),
    ],
)
@pytest.mark.parametrize(
    ("config", "service", "advice"),
    [
        ({}, "PVGIS", 'Try --weather-provider nasa-power (config: weather_provider = "nasa-power"), set'),
        ({"weather_provider": "nasa-power"}, "NASA POWER", "Try --weather-provider pvgis (config:"),
        ({"weather_provider": "nasa-power", "weather_year": 2019}, "NASA POWER", "and remove 'weather_year'"),
    ],
)
def test_a_failed_download_says_why_and_names_the_other_provider(
    monkeypatch, tmp_path, answer, problem, config, service, advice
):
    def request(*_args, **_kwargs):
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("BREOS_CACHE_DIR", "off")
    monkeypatch.setattr(requests.Session, "request", request)
    with pytest.raises(ConnectionError, match=f"^{service} {problem}") as error:
        App({**APP, **config}).simulate()
    assert advice in str(error.value)

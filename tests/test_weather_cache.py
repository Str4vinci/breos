"""PVGIS downloads are kept between runs (#577). Every response here is built in the test."""

import json
import os
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
import requests

from breos import App, _weather_cache
from breos.app_inputs import reuse_prepared_inputs
from breos.cli import main
from breos.weather import WEATHER_METADATA_KEY, fetch_tmy_weather_data

HOURS = pd.date_range("2025-01-01", periods=8760, freq="h", tz="UTC")


def _response():
    """A PVGIS TMY body: a clear-sky-like day repeated over a year pieced from two years."""
    sun = np.clip(np.sin((HOURS.hour.to_numpy() - 6) / 12 * np.pi), 0.0, None)
    years = np.where(HOURS.month <= 6, 2010, 2017)
    hourly = [
        {
            "time(UTC)": f"{year}{time:%m%d:%H%M}",
            "T2m": 12.3 + i % 7 / 3,
            "RH": 71.0,
            "G(h)": 800.1 * s,
            "Gb(n)": 650.7 * s,
            "Gd(h)": 800.1 * s - 650.7 * s * s,
            "IR(h)": 300.25,
            "WS10m": 2.1,
            "WD10m": 180.0,
            "SP": 101325.0,
        }
        for i, (time, year, s) in enumerate(zip(HOURS, years, sun, strict=True))
    ]
    inputs = {"location": {"latitude": 41.1, "longitude": -8.6, "irradiance_time_offset": 0.1667}}
    return {"outputs": {"months_selected": [], "tmy_hourly": hourly}, "inputs": inputs, "meta": {"inputs": {}}}


@pytest.fixture(scope="module")
def body():
    return json.dumps(_response()).encode()


@pytest.fixture
def pvgis(monkeypatch, tmp_path, body):
    """A cache folder of its own and a PVGIS that answers, or fails with ``pvgis.error``."""

    class Server:
        calls = 0
        error = None
        folder = tmp_path / "cache"

        def get(self, *args, **kwargs):
            self.calls += 1
            if self.error is not None:
                raise self.error
            response = requests.Response()
            response.status_code, response._content = 200, body
            return response

    server = Server()
    monkeypatch.setattr(requests, "get", server.get)
    monkeypatch.setenv("BREOS_CACHE_DIR", str(server.folder))
    return server


def _fetch(**changes):
    request = {"latitude": 41.1, "longitude": -8.6, "sample_year": 2025, "timezone": "Europe/Berlin", **changes}
    return fetch_tmy_weather_data(**request)


def _stored(server):
    return sorted((server.folder / "pvgis-tmy").glob("*"))


def _without_retrieval(weather):
    return {key: value for key, value in weather.attrs[WEATHER_METADATA_KEY].items() if key != "retrieval"}


@pytest.mark.parametrize(
    "changes", [{}, {"timezone": "UTC"}, {"timezone": "America/Lima"}, {"sample_year": 2028}, {"sample_year": None}]
)
def test_the_second_request_reads_the_same_weather_without_a_network_call(pvgis, changes):
    first, first_metadata = _fetch(**changes)
    pvgis.error = AssertionError("no network call expected")
    second, second_metadata = _fetch(**changes)

    pd.testing.assert_frame_equal(second, first, check_exact=True, check_freq=True)
    assert str(second.index.tz) == str(first.index.tz)
    assert second_metadata == first_metadata
    assert _without_retrieval(second) == _without_retrieval(first)
    origins = [weather.attrs[WEATHER_METADATA_KEY]["retrieval"] for weather in (first, second)]
    assert [origin["from"] for origin in origins] == ["download", "cache"]
    assert origins[0]["retrieved_utc"] == origins[1]["retrieved_utc"]


def test_an_app_run_gives_the_same_result_from_the_cache(pvgis, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    config = {
        "location": "porto",
        "n_modules": 6,
        "annual_consumption_kwh": 3000,
        "projection_years": 2,
        "start_date": "2025-01-01",
    }
    results = []
    for _ in range(2):
        app = App(config)
        app.simulate()
        results.append(app.result())
        pvgis.error = AssertionError("no network call expected")
    assert pvgis.calls == 1
    origins = [result["provenance"]["weather"].pop("retrieval") for result in results]
    assert [origin["from"] for origin in origins] == ["download", "cache"]
    for result in results:
        result["provenance"].pop("execution")
    assert results[0] == results[1]


@pytest.mark.parametrize(
    "changes",
    [
        {"latitude": 41.2},
        {"longitude": -8.7},
        {"sample_year": 2026},
        {"timezone": "UTC"},
        {"use_horizon": False},
        {"sample_year": None},
    ],
)
def test_another_request_downloads(pvgis, changes):
    _fetch()
    _fetch(**changes)
    assert pvgis.calls == 2
    assert len(_stored(pvgis)) == 2


def test_a_whole_number_coordinate_is_the_same_place(pvgis):
    _fetch(latitude=41, longitude=-8)
    _fetch(latitude=41.0, longitude=-8.0)
    assert pvgis.calls == 1


@pytest.mark.parametrize("cache, calls", [(None, 1), ("off", 2)])
def test_numpy_values_are_the_same_request(pvgis, monkeypatch, cache, calls):
    if cache:
        monkeypatch.setenv("BREOS_CACHE_DIR", cache)
    _fetch()
    _fetch(sample_year=np.int64(2025), use_horizon=np.True_)
    assert pvgis.calls == calls


def _age(monkeypatch, days):
    class Later(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(timezone.utc) + timedelta(days=days)

    monkeypatch.setattr(_weather_cache, "datetime", Later)


def test_an_old_copy_is_downloaded_again(pvgis, monkeypatch):
    _fetch()
    _age(monkeypatch, 89)
    _fetch()
    assert pvgis.calls == 1
    _age(monkeypatch, 91)
    weather, _ = _fetch()
    assert pvgis.calls == 2
    assert weather.attrs[WEATHER_METADATA_KEY]["retrieval"]["from"] == "download"


@pytest.mark.parametrize(
    "error", [requests.ConnectionError("down"), requests.Timeout("slow"), requests.HTTPError("503")]
)
def test_an_old_copy_serves_with_a_warning_when_pvgis_is_down(pvgis, monkeypatch, error):
    first, _ = _fetch()
    _age(monkeypatch, 91)
    pvgis.error = error
    with pytest.warns(UserWarning, match="The PVGIS download failed .* older than 90 days"):
        weather, _ = _fetch()
    pd.testing.assert_frame_equal(weather, first, check_exact=True)
    assert weather.attrs[WEATHER_METADATA_KEY]["retrieval"] == {
        **first.attrs[WEATHER_METADATA_KEY]["retrieval"],
        "from": "cache",
    }


def test_without_a_copy_the_network_error_is_raised(pvgis):
    pvgis.error = requests.ConnectionError("down")
    with pytest.raises(requests.ConnectionError, match="down"):
        _fetch()
    assert not _stored(pvgis)


@pytest.mark.parametrize(
    "damage", [b"", b"not a zip file", "half", "other request", "compression method", "encrypted flag"]
)
def test_a_damaged_copy_is_downloaded_again(pvgis, damage):
    _fetch()
    (path,) = _stored(pvgis)
    if damage == "half":
        damage = path.read_bytes()[: path.stat().st_size // 2]
    elif damage == "other request":
        _fetch(latitude=50.0)
        (other,) = set(_stored(pvgis)) - {path}
        damage = other.read_bytes()
        other.unlink()
        pvgis.calls -= 1
    elif isinstance(damage, str):
        offset, value = {"compression method": (10, 99), "encrypted flag": (8, 1)}[damage]
        stored = bytearray(path.read_bytes())
        # In the first entry of the zip directory, which np.load reads first.
        stored[stored.index(b"PK\x01\x02") + offset] = value
        damage = bytes(stored)
    path.write_bytes(damage)
    _fetch()
    assert pvgis.calls == 2
    _fetch()
    assert pvgis.calls == 2


def test_a_folder_that_cannot_be_written_only_costs_the_cache(pvgis, monkeypatch, tmp_path):
    (tmp_path / "file").write_text("in the way")
    monkeypatch.setenv("BREOS_CACHE_DIR", str(tmp_path / "file"))
    _fetch()
    _fetch()
    assert pvgis.calls == 2


def test_a_failed_write_leaves_no_file(pvgis, monkeypatch):
    def refuse(*args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", refuse)
    _fetch()
    assert _stored(pvgis) == []


def test_off_keeps_nothing(pvgis, monkeypatch, capsys):
    monkeypatch.setenv("BREOS_CACHE_DIR", "OFF")
    _fetch()
    _fetch()
    assert pvgis.calls == 2
    assert not pvgis.folder.exists()
    assert main(["cache", "path"]) == 0
    assert capsys.readouterr().out == "The cache is off (BREOS_CACHE_DIR=off).\n"


def test_the_command_finds_and_clears_the_cache(pvgis, capsys):
    _fetch()
    _fetch(latitude=50.0)
    kept = pvgis.folder / "notes.txt"
    kept.write_text("not a download")
    assert main(["cache", "path"]) == 0
    assert capsys.readouterr().out == f"{pvgis.folder}\n"
    assert main(["cache", "clear"]) == 0
    assert capsys.readouterr().out == f"Deleted 2 stored weather download(s) from {pvgis.folder}\n"
    assert kept.exists()
    assert _stored(pvgis) == []
    assert main(["cache", "clear"]) == 0
    _fetch()
    assert pvgis.calls == 3


@pytest.mark.parametrize(
    "platform, variables, expected",
    [
        ("linux", {}, ".cache/breos"),
        ("linux", {"XDG_CACHE_HOME": "/somewhere"}, "/somewhere/breos"),
        ("linux", {"XDG_CACHE_HOME": "relative"}, ".cache/breos"),
        ("darwin", {}, "Library/Caches/breos"),
        ("win32", {"LOCALAPPDATA": "/local"}, "/local/breos/Cache"),
        ("win32", {}, "AppData/Local/breos/Cache"),
    ],
)
def test_the_default_folder_is_the_platforms_own(monkeypatch, tmp_path, platform, variables, expected):
    for name in ("BREOS_CACHE_DIR", "XDG_CACHE_HOME", "LOCALAPPDATA"):
        monkeypatch.delenv(name, raising=False)
    for name, value in variables.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(_weather_cache.sys, "platform", platform)
    monkeypatch.setattr(_weather_cache.Path, "home", lambda: tmp_path)
    assert _weather_cache.cache_directory() == tmp_path / expected


def test_every_design_of_a_sweep_gives_the_warning_of_an_old_copy(pvgis, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    config = {"location": "porto", "annual_consumption_kwh": 3000, "projection_years": 1, "start_date": "2025-01-01"}
    App({**config, "n_modules": 6}).simulate()
    _age(monkeypatch, 91)
    pvgis.error = requests.ConnectionError("down")
    with reuse_prepared_inputs():
        for n_modules in (6, 8):
            with pytest.warns(UserWarning, match="The PVGIS download failed .* older than 90 days"):
                App({**config, "n_modules": n_modules}).simulate()
    assert pvgis.calls == 2

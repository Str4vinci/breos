"""Tests for weather and weather-derived helpers."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pvlib.location import Location

from breos.weather import (
    AmbiguousWeatherError,
    build_battery_temperature_series,
    fetch_tmy_weather_data,
    fetch_weather_data,
    load_weather,
    parse_weather_filename,
    preload_weather_by_year,
    read_epw_file,
    read_weather_csv,
    relabel_right_labeled_interval_means,
    resample_to_15min,
    save_weather_csv,
    weather_file_metadata,
    weather_representative_time_offset,
)


def _timed_weather(*, basis: str, label: str, irradiance_offset_hours: float = 0.0):
    index = pd.date_range("2025-01-01", periods=3, freq="h", tz="UTC")
    weather = pd.DataFrame({"ghi": [0.0, 1.0, 0.0]}, index=index)
    weather.attrs["breos_weather_metadata"] = {
        "radiation_time_basis": basis,
        "timestamp_label_basis": label,
        "irradiance_time_offset_hours": irradiance_offset_hours,
    }
    return weather


def test_weather_representative_time_offsets_cover_provider_left_and_right_labels():
    instant = _timed_weather(basis="instant", label="provider_hour", irradiance_offset_hours=0.1714)
    left = _timed_weather(basis="interval_mean", label="left")
    right = _timed_weather(basis="interval_mean", label="right")

    assert weather_representative_time_offset(instant, "h") == pd.Timedelta(hours=0.1714)
    assert weather_representative_time_offset(left, "h") == pd.Timedelta(minutes=30)
    assert weather_representative_time_offset(right, "h") == pd.Timedelta(minutes=-30)


def test_right_labeled_interval_means_are_reindexed_to_interval_start():
    weather = _timed_weather(basis="interval_mean", label="right")

    relabeled = relabel_right_labeled_interval_means(weather)

    assert relabeled.index.equals(weather.index - pd.Timedelta(hours=1))
    metadata = relabeled.attrs["breos_weather_metadata"]
    assert metadata["timestamp_label_basis"] == "left"
    assert metadata["source_timestamp_label_basis"] == "right"
    assert weather.attrs["breos_weather_metadata"]["timestamp_label_basis"] == "right"


def test_resampling_right_labeled_means_preserves_physical_interval_start():
    weather = _timed_weather(basis="interval_mean", label="right")

    resampled = resample_to_15min(weather, method="linear")

    assert resampled.index[0] == weather.index[0] - pd.Timedelta(hours=1)
    assert weather_representative_time_offset(resampled, "15min") == pd.Timedelta(minutes=7.5)


def test_resampled_instants_stand_for_the_middle_of_their_quarter_hour():
    weather = _timed_weather(basis="instant", label="provider_hour", irradiance_offset_hours=0.1714)

    resampled = resample_to_15min(weather, method="linear")

    # The provider offset places the hourly samples. The load and the tariff of a step do not know it.
    assert weather_representative_time_offset(resampled, "15min") == pd.Timedelta(minutes=7.5)
    assert weather_representative_time_offset(weather, "h") == pd.Timedelta(hours=0.1714)


def test_preloaded_years_restore_content_bound_timestamp_metadata(tmp_path):
    path = tmp_path / "historical.csv"
    dates = pd.date_range("2025-01-01 01:00", periods=8760, freq="h")
    pd.DataFrame({"date": dates, "shortwave_radiation": 0.0}).to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    sidecar = {
        "schema_version": 1,
        "weather_sha256": digest,
        "breos_weather_metadata": {
            "radiation_time_basis": "interval_mean",
            "timestamp_label_basis": "right",
            "raw_radiation_variables": ["shortwave_radiation"],
        },
    }
    Path(f"{path}.metadata.json").write_text(json.dumps(sidecar))

    loaded = preload_weather_by_year(str(path), target_year=2025)[2025]

    assert loaded["date"].iloc[0] == pd.Timestamp("2025-01-01 00:00")
    assert loaded["date"].iloc[-1] == pd.Timestamp("2025-12-31 23:00")
    assert loaded.attrs["breos_weather_metadata"]["timestamp_label_basis"] == "left"
    assert loaded.attrs["breos_weather_metadata"]["source_timestamp_label_basis"] == "right"
    assert loaded.attrs["breos_weather_metadata"]["sha256"] == digest


def _write_leap_year_15min_weather(tmp_path):
    idx = pd.date_range("2024-01-01 00:00", "2024-12-31 23:45", freq="15min")
    df = pd.DataFrame({"date": idx, "temp_air": range(len(idx))})
    path = tmp_path / "weather.csv"
    df.to_csv(path, index=False)
    return path, df


def _install_fake_openmeteo(monkeypatch, captured):
    # The fake replaces attributes of the optional Open-Meteo client modules.
    pytest.importorskip("requests_cache", reason="the Open-Meteo client needs the breos[weather] extra")
    pytest.importorskip("openmeteo_requests", reason="the Open-Meteo client needs the breos[weather] extra")
    """Serve hourly labels from start_date 00:00 to end_date 23:00, as Open-Meteo does."""

    class FakeSession:
        def mount(self, *_args, **_kwargs):
            pass

    class FakeVariable:
        def __init__(self, values):
            self.values = values

        def ValuesAsNumpy(self):
            return self.values

    class FakeHourly:
        def __init__(self, params):
            self.start = pd.Timestamp(params["start_date"])
            self.end = pd.Timestamp(params["end_date"]) + pd.Timedelta(days=1)

        def Time(self):
            return int(self.start.timestamp())

        def TimeEnd(self):
            return int(self.end.timestamp())

        def Interval(self):
            return 3600

        def Variables(self, index):
            hours = int((self.end - self.start) / pd.Timedelta(hours=1))
            return FakeVariable(np.arange(hours, dtype=float) + 1000.0 * index)

    class FakeResponse:
        def __init__(self, params):
            self.params = params

        def Hourly(self):
            return FakeHourly(self.params)

    class FakeClient:
        def __init__(self, *, session):
            captured["session"] = session

        def weather_api(self, url, *, params, **kwargs):
            captured["url"] = url
            captured["params"] = params
            captured["kwargs"] = kwargs
            return [FakeResponse(params)]

    monkeypatch.setattr("breos.weather.requests_cache.CachedSession", lambda *_args, **_kwargs: FakeSession())
    monkeypatch.setattr("breos.weather.openmeteo_requests.Client", FakeClient)


@pytest.mark.parametrize(
    ("radiation_time_basis", "suffix", "label_basis"),
    [("interval_mean", "", "right"), ("instant", "_instant", "instant")],
)
def test_fetch_weather_data_requests_selected_openmeteo_radiation(
    monkeypatch, radiation_time_basis, suffix, label_basis
):
    captured = {}
    _install_fake_openmeteo(monkeypatch, captured)

    weather = fetch_weather_data(
        latitude=41.1579,
        longitude=-8.6291,
        start_date="2024-06-01",
        end_date="2024-06-01",
        save_to_file=False,
        radiation_time_basis=radiation_time_basis,
    )

    assert captured["params"]["hourly"] == [
        "temperature_2m",
        "wind_speed_10m",
        f"shortwave_radiation{suffix}",
        f"direct_radiation{suffix}",
        f"diffuse_radiation{suffix}",
        f"direct_normal_irradiance{suffix}",
        f"terrestrial_radiation{suffix}",
    ]
    assert list(weather.columns) == [
        "temperature_2m",
        "wind_speed_10m",
        "shortwave_radiation",
        "direct_radiation",
        "diffuse_radiation",
        "direct_normal_irradiance",
        "terrestrial_radiation",
    ]
    assert "tilt" not in captured["params"] and "azimuth" not in captured["params"]
    # A stalled server must raise instead of hanging the caller (#515).
    assert captured["kwargs"]["timeout"] > 0
    metadata = weather.attrs["breos_weather_metadata"]
    assert metadata["radiation_time_basis"] == radiation_time_basis
    assert metadata["timestamp_label_basis"] == label_basis


def test_fetch_weather_data_rejects_unknown_radiation_time_basis():
    with pytest.raises(ValueError, match="radiation_time_basis"):
        fetch_weather_data(
            latitude=41.1579,
            longitude=-8.6291,
            start_date="2024-06-01",
            end_date="2024-06-01",
            save_to_file=False,
            radiation_time_basis="unknown",
        )


@pytest.mark.parametrize("freq", ["30min", "15T", "H"])
def test_fetch_weather_data_rejects_unsupported_frequency_before_fetching(monkeypatch, freq):
    # 30min used to return hourly data without a warning.
    captured = {}
    _install_fake_openmeteo(monkeypatch, captured)

    with pytest.raises(ValueError, match="Unsupported frequency"):
        fetch_weather_data(
            latitude=41.1579,
            longitude=-8.6291,
            start_date="2024-06-01",
            end_date="2024-06-01",
            freq=freq,
            save_to_file=False,
        )

    assert "params" not in captured


@pytest.mark.parametrize(
    ("radiation_time_basis", "requested_end", "first_label", "last_label"),
    [
        ("interval_mean", "2025-01-01", "2024-01-01 01:00", "2025-01-01 00:00"),
        ("instant", "2024-12-31", "2024-01-01 00:00", "2024-12-31 23:00"),
    ],
)
def test_fetch_weather_data_covers_the_requested_hours(
    monkeypatch, radiation_time_basis, requested_end, first_label, last_label
):
    captured = {}
    _install_fake_openmeteo(monkeypatch, captured)

    weather = fetch_weather_data(
        latitude=41.1579,
        longitude=-8.6291,
        start_date="2024-01-01",
        end_date="2024-12-31",
        save_to_file=False,
        radiation_time_basis=radiation_time_basis,
    )

    assert captured["params"]["end_date"] == requested_end
    assert len(weather) == 8784
    assert weather.index[0] == pd.Timestamp(first_label)
    assert weather.index[-1] == pd.Timestamp(last_label)


def test_fetched_right_labelled_file_keeps_its_last_year(monkeypatch, tmp_path):
    captured = {}
    _install_fake_openmeteo(monkeypatch, captured)
    fetched = fetch_weather_data(
        latitude=41.1579,
        longitude=-8.6291,
        start_date="2022-01-01",
        end_date="2024-12-31",
        location_name="porto",
        output_dir=str(tmp_path),
    )
    path = tmp_path / "porto_historical_2022_2024_openmeteo.csv"

    by_year = preload_weather_by_year(str(path), target_year=2025)

    assert sorted(by_year) == [2022, 2023, 2024]
    last = by_year[2024]
    assert len(last) == 8760
    assert last["date"].iloc[-1] == pd.Timestamp("2025-12-31 23:00")
    # The mean over 2024-12-31 23:00-24:00 is labelled at the following midnight.
    midnight_mean = fetched.loc[pd.Timestamp("2025-01-01 00:00"), "shortwave_radiation"]
    assert last["shortwave_radiation"].iloc[-1] == midnight_mean


def _write_right_labelled_file_without_trailing_midnight(tmp_path):
    path = tmp_path / "historical.csv"
    dates = pd.date_range("2022-01-01 00:00", "2024-12-31 23:00", freq="h")
    pd.DataFrame({"date": dates, "shortwave_radiation": 0.0}).to_csv(path, index=False)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    sidecar = {
        "schema_version": 1,
        "weather_sha256": digest,
        "breos_weather_metadata": {"radiation_time_basis": "interval_mean", "timestamp_label_basis": "right"},
    }
    Path(f"{path}.metadata.json").write_text(json.dumps(sidecar))
    return path


def test_preload_weather_by_year_warns_about_the_years_it_skips(tmp_path, caplog):
    path = _write_right_labelled_file_without_trailing_midnight(tmp_path)

    with caplog.at_level("WARNING", logger="breos.weather"):
        by_year = preload_weather_by_year(str(path), target_year=2025)

    assert sorted(by_year) == [2022, 2023]
    assert "2021 (1 of 8760 rows), 2024 (8759 of 8760 rows)" in caplog.text
    assert "midnight after the last day" in caplog.text


def test_battery_temperature_helper_applies_indoor_default():
    idx = pd.date_range("2025-01-01 00:00", periods=2, freq="h", tz="UTC")
    weather = pd.DataFrame({"temp_air": [10.0, 20.0]}, index=idx)

    temps = build_battery_temperature_series("weather", index=idx, weather_df=weather)

    assert float(temps.iloc[0]) == pytest.approx(18.4)
    assert float(temps.iloc[1]) == pytest.approx(21.4)


def test_battery_temperature_helper_can_disable_indoor_model():
    idx = pd.date_range("2025-01-01 00:00", periods=2, freq="h", tz="UTC")
    weather = pd.DataFrame({"temp_air": [10.0, 20.0]}, index=idx)

    temps = build_battery_temperature_series("weather", index=idx, weather_df=weather, indoor_model={"enabled": False})

    assert list(temps) == [10.0, 20.0]


def test_weather_filename_parser_accepts_locations_with_underscores():
    parsed = parse_weather_filename("new_york_city_historical_2020_2024_openmeteo.csv")

    assert parsed == {
        "location": "new_york_city",
        "type": "historical",
        "year_start": "2020",
        "year_end": "2024",
        "source": "openmeteo",
    }


def test_historical_weather_without_requested_year_coverage_is_not_selected(tmp_path):
    path = tmp_path / "porto_historical_2020_2021_openmeteo.csv"
    pd.DataFrame(
        {"ghi": [0.0, 1.0]},
        index=pd.date_range("2020-01-01", periods=2, freq="h", tz="UTC"),
    ).to_csv(path)

    loaded = load_weather("porto", data_type="historical", start_year=2022, end_year=2023, weather_dir=str(tmp_path))

    assert loaded is None


def test_historical_year_selection_follows_the_interval_start_of_right_labels(tmp_path):
    # Open-Meteo interval means are labelled at the end of their hour: the row
    # stamped 2023-01-01 00:00 is the last hour of 2022.
    labels = pd.date_range("2022-01-01 01:00", "2025-01-01 00:00", freq="h", tz="UTC")
    weather = pd.DataFrame({"ghi": 0.0}, index=labels)
    weather.loc[pd.Timestamp("2023-01-01 00:00", tz="UTC"), "ghi"] = 10.0
    weather.loc[pd.Timestamp("2024-01-01 00:00", tz="UTC"), "ghi"] = 100.0
    weather.attrs["breos_weather_metadata"] = {
        "radiation_time_basis": "interval_mean",
        "timestamp_label_basis": "right",
    }
    save_weather_csv(weather, tmp_path / "porto_historical_2022_2024_openmeteo.csv")

    loaded = load_weather("porto", data_type="historical", start_year=2023, end_year=2023, weather_dir=str(tmp_path))

    assert len(loaded) == 8760
    assert loaded.index[0] == pd.Timestamp("2023-01-01 01:00", tz="UTC")
    assert loaded.index[-1] == pd.Timestamp("2024-01-01 00:00", tz="UTC")
    assert loaded["ghi"].sum() == 100.0


def test_ambiguous_weather_files_are_rejected(tmp_path):
    for filename in (
        "porto_historical_2018_2024_openmeteo.csv",
        "porto_historical_2020_2024_openmeteo.csv",
    ):
        pd.DataFrame(
            {"ghi": [0.0, 1.0]},
            index=pd.date_range("2020-01-01", periods=2, freq="h", tz="UTC"),
        ).to_csv(tmp_path / filename)

    with pytest.raises(AmbiguousWeatherError, match="Multiple weather files match") as excinfo:
        load_weather("porto", data_type="historical", start_year=2021, end_year=2022, weather_dir=str(tmp_path))

    assert isinstance(excinfo.value, ValueError)
    assert excinfo.value.filenames == [
        "porto_historical_2018_2024_openmeteo.csv",
        "porto_historical_2020_2024_openmeteo.csv",
    ]
    assert excinfo.value.sources == ["openmeteo"]


@pytest.mark.parametrize(
    ("kwargs", "temperatures"),
    [
        pytest.param({"method": "linear"}, [0.0, 4.0, 8.0], id="linear"),
        pytest.param({}, [0.0, 4.0, 8.0, 12.0], id="makima-default"),
    ],
)
def test_resample_to_15min_keeps_all_slots_in_last_hour(kwargs, temperatures):
    idx = pd.date_range("2025-01-01 00:00", periods=len(temperatures), freq="h")
    weather = pd.DataFrame({"temp_air": temperatures}, index=idx)

    resampled = resample_to_15min(weather, **kwargs)

    assert len(resampled) == 4 * len(temperatures)
    assert resampled.index[-1] == idx[-1] + pd.Timedelta(minutes=45)
    if not kwargs:
        # Makima holds the last observation through the last hour.
        assert resampled["temp_air"].notna().all()
        assert resampled.loc["2025-01-01 03:00":, "temp_air"].tolist() == pytest.approx([12.0] * 4)


def test_clear_sky_resampling_does_not_attenuate_values_at_source_timestamps():
    idx = pd.date_range("2025-06-21 10:00", periods=4, freq="h", tz="UTC")
    weather = pd.DataFrame({"ghi": [50.0, 100.0, 75.0, 25.0]}, index=idx)

    resampled = resample_to_15min(weather, latitude=41.1579, longitude=-8.6291)

    assert resampled.loc[idx, "ghi"].to_numpy() == pytest.approx(weather["ghi"].to_numpy())


def _three_day_hourly_weather(unit: str) -> pd.DataFrame:
    idx = pd.date_range("2025-06-20", periods=72, freq="h", tz="UTC").as_unit(unit)
    hour = np.arange(72) % 24
    daylight = np.clip(np.sin((hour - 6) / 12 * np.pi), 0.0, None)
    return pd.DataFrame(
        {
            "ghi": 800.0 * daylight,
            "dni": 600.0 * daylight,
            "dhi": 200.0 * daylight,
            "temp_air": 18.0 + 6.0 * np.sin((hour - 9) / 24 * 2 * np.pi),
            "wind_speed": 2.0 + hour / 12.0,
        },
        index=idx,
    )


_RESAMPLERS = {
    "clear_sky_makima": lambda df: resample_to_15min(df, latitude=41.1579, longitude=-8.6291),
    "clear_sky_linear": lambda df: resample_to_15min(df, method="linear", latitude=41.1579, longitude=-8.6291),
    "direct_makima": lambda df: resample_to_15min(df),
}


@pytest.mark.parametrize("resampler", sorted(_RESAMPLERS))
@pytest.mark.parametrize("unit", ["s", "ms", "us"])
def test_resamplers_do_not_depend_on_the_index_resolution(resampler, unit):
    """pandas 3 parses timestamps as microseconds, pandas 2 as nanoseconds.

    The resamplers used to divide the raw integers by 10**9, which jittered
    the microsecond abscissa and made second-resolution input fail outright.
    """
    reference = _RESAMPLERS[resampler](_three_day_hourly_weather("ns"))
    resampled = _RESAMPLERS[resampler](_three_day_hourly_weather(unit))

    assert resampled.index.equals(reference.index)
    assert resampled.columns.tolist() == reference.columns.tolist()
    np.testing.assert_array_equal(resampled.to_numpy(), reference.to_numpy())


def _hourly_ramp_weather(metadata):
    """Hourly frame whose columns are linear in time, so Makima reproduces them exactly."""
    idx = pd.date_range("2025-06-20", periods=48, freq="h", tz="UTC")
    hours = np.arange(48, dtype=float)
    if metadata.get("radiation_time_basis") == "interval_mean":
        # The mean of a linear function over [t, t + 1 h] is its value at t + 30 min.
        hours = hours + 0.5
    weather = pd.DataFrame({"temp_air": 10.0 + hours, "wind_speed": 1.0 + 0.1 * hours}, index=idx)
    weather.attrs["breos_weather_metadata"] = dict(metadata)
    return weather


@pytest.mark.parametrize(
    ("metadata", "quarter_offset_hours"),
    [
        # Left-labelled hourly means: each quarter-hour is the mean over its own
        # 15 minutes, the ramp's value at the quarter's midpoint.
        ({"radiation_time_basis": "interval_mean", "timestamp_label_basis": "left"}, 0.125),
        # Instant samples stay where they were taken; each quarter-hour is read at its midpoint.
        ({"radiation_time_basis": "instant", "irradiance_time_offset_hours": 0.0}, 0.125),
        # Undeclared weather is read at its labels.
        ({}, 0.0),
    ],
)
def test_resample_interpolates_weather_at_representative_times(metadata, quarter_offset_hours):
    resampled = resample_to_15min(_hourly_ramp_weather(metadata))

    elapsed_hours = (resampled.index - resampled.index[0]) / pd.Timedelta(hours=1)
    target_hours = elapsed_hours.to_numpy() + quarter_offset_hours
    # Leave out the edge quarter-hours, which hold the first or last value.
    inner = (target_hours >= 1.0) & (target_hours <= 46.0)
    np.testing.assert_allclose(resampled["temp_air"].to_numpy()[inner], 10.0 + target_hours[inner], atol=1e-9)
    np.testing.assert_allclose(resampled["wind_speed"].to_numpy()[inner], 1.0 + 0.1 * target_hours[inner], atol=1e-9)


def test_resample_moves_right_labelled_means_to_their_interval_before_interpolating():
    left = _hourly_ramp_weather({"radiation_time_basis": "interval_mean", "timestamp_label_basis": "left"})
    right = left.copy()
    right.index = right.index + pd.Timedelta(hours=1)
    right.attrs["breos_weather_metadata"] = {"radiation_time_basis": "interval_mean", "timestamp_label_basis": "right"}

    from_left = resample_to_15min(left)
    from_right = resample_to_15min(right)

    assert from_right.index.equals(from_left.index)
    np.testing.assert_allclose(from_right.to_numpy(), from_left.to_numpy(), atol=1e-12)


def test_resample_interpolates_clearness_index_at_interval_midpoints():
    site = Location(41.1579, -8.6291, altitude=0.0)
    idx = pd.date_range("2025-06-20", periods=48, freq="h", tz="UTC")
    epsilon = 5.0  # the resampler's clear-sky guard

    def clearness(hours):
        return 0.4 + 0.005 * hours

    hour_mid = np.arange(48, dtype=float) + 0.5
    clear_hourly = site.get_clearsky(idx + pd.Timedelta(minutes=30))["ghi"].to_numpy()
    weather = pd.DataFrame({"ghi": clearness(hour_mid) * (clear_hourly + epsilon)}, index=idx)
    weather.attrs["breos_weather_metadata"] = {"radiation_time_basis": "interval_mean", "timestamp_label_basis": "left"}

    resampled = resample_to_15min(
        weather, latitude=41.1579, longitude=-8.6291, altitude=0.0, irradiance_resampling="clear_sky"
    )

    quarter_mid = ((resampled.index - idx[0]) / pd.Timedelta(hours=1)).to_numpy() + 0.125
    clear_15 = site.get_clearsky(resampled.index + pd.Timedelta(minutes=7.5))["ghi"].to_numpy()
    expected = np.where(clear_15 > 0.0, clearness(quarter_mid) * (clear_15 + epsilon), 0.0)
    right = np.clip(np.searchsorted(hour_mid, quarter_mid, side="right"), 1, len(hour_mid) - 1)
    ratio_support = (clear_hourly[right - 1] > epsilon) & (clear_hourly[right] > epsilon)
    inner = (quarter_mid >= 1.0) & (quarter_mid <= 46.0) & ratio_support
    np.testing.assert_allclose(resampled["ghi"].to_numpy()[inner], expected[inner], atol=1e-9)


def _install_fake_pvgis_tmy(monkeypatch, tmy, api_metadata=None):
    """Serve ``tmy`` from PVGIS and return the keyword arguments of each request."""
    captured = {}

    def fake_get_pvgis_tmy(*args, **kwargs):
        captured.update(kwargs)
        return tmy.copy(), {} if api_metadata is None else api_metadata

    monkeypatch.setattr("breos.weather.pvlib.iotools.get_pvgis_tmy", fake_get_pvgis_tmy)
    return captured


@pytest.mark.parametrize(
    ("kwargs", "usehorizon", "horizon"),
    [
        pytest.param({}, True, {"status": "applied", "provider": "pvgis", "profile": "provider_default"}, id="default"),
        pytest.param(
            {"use_horizon": False},
            False,
            {"status": "not_applied", "provider": "pvgis", "profile": None},
            id="unshaded",
        ),
    ],
)
def test_fetch_tmy_requests_the_pvgis_horizon_unless_disabled(monkeypatch, kwargs, usehorizon, horizon):
    tmy = pd.DataFrame({"ghi": [0.0]}, index=pd.date_range("2020-01-01 00:00", periods=1, freq="h"))
    captured = _install_fake_pvgis_tmy(monkeypatch, tmy)

    weather, _metadata = fetch_tmy_weather_data(41.0, -8.0, sample_year=None, **kwargs)

    assert len(weather) == 1
    assert captured["usehorizon"] is usehorizon
    assert weather.attrs["breos_weather_metadata"]["source"] == "PVGIS_TMY"
    assert weather.attrs["breos_weather_metadata"]["horizon"] == horizon


def test_local_weather_records_path_and_hash(tmp_path):
    path = tmp_path / "porto_tmy_2005_2023_pvgis-sarah3.csv"
    pd.DataFrame(
        {"ghi": [0.0, 1.0]},
        index=pd.date_range("2025-01-01", periods=2, freq="h", tz="UTC"),
    ).to_csv(path)

    weather = load_weather("porto", data_type="tmy", weather_dir=str(tmp_path))

    metadata = weather.attrs["breos_weather_metadata"]
    assert metadata["source"] == "local_file"
    assert metadata["path"] == str(path.resolve())
    assert len(metadata["sha256"]) == 64
    assert metadata["horizon"] == {"status": "unknown", "provider": None, "profile": None}


_PVGIS_API_METADATA = {
    "inputs": {
        "location": {"latitude": 41.0, "longitude": -8.0},
        "meteo_data": {"radiation_db": "SARAH3", "year_min": 2005, "year_max": 2023},
    }
}


def _save_pvgis_tmy(monkeypatch, tmp_path, **kwargs):
    """Fetch a two-hour PVGIS TMY into ``tmp_path/weather`` and return the CSV path."""
    tmy = pd.DataFrame(
        {"ghi": [0.0, 1.0]},
        index=pd.date_range("2020-01-01 00:00", periods=2, freq="h", tz="UTC"),
    )
    monkeypatch.chdir(tmp_path)
    _install_fake_pvgis_tmy(monkeypatch, tmy, _PVGIS_API_METADATA)
    fetch_tmy_weather_data(41.0, -8.0, sample_year=None, save_to_file=True, **kwargs)
    return tmp_path / "weather" / "lat41_lon-8_tmy_2005_2023_pvgis-sarah3.csv"


def test_saved_pvgis_weather_round_trips_horizon_metadata(monkeypatch, tmp_path):
    csv_path = _save_pvgis_tmy(monkeypatch, tmp_path, use_horizon=False)

    sidecar_path = csv_path.with_name(f"{csv_path.name}.metadata.json")
    payload = json.loads(sidecar_path.read_text())
    assert payload["schema_version"] == 1
    assert len(payload["weather_sha256"]) == 64

    loaded = load_weather("lat41_lon-8", data_type="tmy", weather_dir=str(csv_path.parent))
    metadata = loaded.attrs["breos_weather_metadata"]
    assert metadata["source"] == "local_file"
    assert metadata["upstream_source"] == "PVGIS_TMY"
    assert metadata["api_metadata"] == _PVGIS_API_METADATA
    assert metadata["horizon"] == {"status": "not_applied", "provider": "pvgis", "profile": None}
    assert metadata["metadata_sidecar"] == str(sidecar_path)


def test_stale_weather_sidecar_is_ignored(monkeypatch, tmp_path, caplog):
    csv_path = _save_pvgis_tmy(monkeypatch, tmp_path)
    csv_path.write_text(csv_path.read_text() + "\n")

    loaded = load_weather("lat41_lon-8", data_type="tmy", weather_dir=str(csv_path.parent))

    assert loaded.attrs["breos_weather_metadata"]["horizon"]["status"] == "unknown"
    assert "digest does not match" in caplog.text


def test_resample_to_15min_preserves_weather_metadata():
    idx = pd.date_range("2025-01-01 00:00", periods=3, freq="h", tz="UTC")
    weather = pd.DataFrame({"temp_air": [0.0, 4.0, 8.0]}, index=idx)
    weather.attrs["breos_weather_metadata"] = {
        "source": "test",
        "horizon": {"status": "not_applied", "provider": "test", "profile": None},
    }

    resampled = resample_to_15min(weather, method="linear")

    metadata = resampled.attrs["breos_weather_metadata"]
    assert metadata["source"] == "test"
    assert metadata["horizon"] == weather.attrs["breos_weather_metadata"]["horizon"]
    assert metadata["input_resolution"] == "h"
    assert metadata["output_resolution"] == "15min"
    assert metadata["irradiance_resampling_method"] == "linear"
    assert metadata is not weather.attrs["breos_weather_metadata"]


def test_fetch_tmy_keeps_utc_instants_for_non_utc_location(monkeypatch):
    # PVGIS serves UTC-ordered rows; synthetic GHI peaks at 11:00 UTC
    # (solar noon near Berlin's longitude). The fetch must roll the data
    # to local midnight without breaking each row's UTC instant — the old
    # relabeling bug shifted irradiance against solar position by the
    # location's full UTC offset.
    from pvlib.iotools.pvgis import _coerce_and_roll_tmy

    utc_idx = pd.date_range("1990-01-01", periods=8760, freq="h", tz="UTC")
    ghi = np.where(
        utc_idx.hour == 11,
        800.0,
        np.where(np.abs(utc_idx.hour - 11) <= 3, 300.0, 0.0),
    )
    raw = pd.DataFrame({"ghi": ghi, "temp_air": 10.0}, index=utc_idx)

    def fake_get_pvgis_tmy(latitude, longitude, *args, roll_utc_offset=None, coerce_year=1990, **kwargs):
        data = raw.copy()
        if not (roll_utc_offset is None and coerce_year is None):
            data = _coerce_and_roll_tmy(data, roll_utc_offset, coerce_year or 1990)
        return data, {"inputs": {}}

    monkeypatch.setattr("breos.weather.pvlib.iotools.get_pvgis_tmy", fake_get_pvgis_tmy)

    tmy_data, _ = fetch_tmy_weather_data(
        latitude=52.52,
        longitude=13.405,
        sample_year=2025,
        timezone="Europe/Berlin",
    )

    assert len(tmy_data) == 8760
    # Series starts at local midnight of the sample year (UTC+1 standard time)
    assert tmy_data.index[0] == pd.Timestamp("2025-01-01 00:00", tz="Etc/GMT-1")
    # Parsed back as UTC instants (as the pipeline does), the GHI peak must
    # stay at 11:00 UTC; the relabeling bug moved it to 10:00 UTC.
    utc_hours = tmy_data.index.tz_convert("UTC").hour
    peak_utc_hour = tmy_data.groupby(utc_hours)["ghi"].mean().idxmax()
    assert peak_utc_hour == 11
    # On the local clock the mean-GHI peak lands at midday, not the UTC peak.
    peak_local_hour = tmy_data.groupby(tmy_data.index.hour)["ghi"].mean().idxmax()
    assert 11 <= peak_local_hour <= 15


def test_fetch_tmy_without_sample_year_keeps_original_index(monkeypatch):
    tmy = pd.DataFrame({"ghi": [0.0]}, index=pd.date_range("2009-01-01 00:00", periods=1, freq="h", tz="UTC"))
    captured = _install_fake_pvgis_tmy(monkeypatch, tmy)

    weather, _metadata = fetch_tmy_weather_data(41.0, -8.0, sample_year=None)

    assert captured["roll_utc_offset"] is None
    assert captured["coerce_year"] is None
    assert weather.index[0] == tmy.index[0]


def test_fetch_tmy_with_missing_new_year_midnight(monkeypatch):
    captured = {}

    def fake_get_pvgis_tmy(*args, **kwargs):
        captured.update(kwargs)
        return pd.DataFrame({"ghi": [0.0]}, index=pd.DatetimeIndex(["1990-01-01T05:00Z"])), {}

    monkeypatch.setattr("breos.weather.pvlib.iotools.get_pvgis_tmy", fake_get_pvgis_tmy)

    weather, _metadata = fetch_tmy_weather_data(-12.05, -77.04, sample_year=1990, timezone="America/Lima")

    assert captured["roll_utc_offset"] == -4
    assert captured["coerce_year"] == 1990
    assert weather.index[0] == pd.Timestamp("1990-01-01T05:00Z")


def test_fetch_tmy_rejects_fractional_hour_timezone_before_request(monkeypatch):
    requested = False

    def fake_get_pvgis_tmy(*args, **kwargs):
        nonlocal requested
        requested = True

    monkeypatch.setattr("breos.weather.pvlib.iotools.get_pvgis_tmy", fake_get_pvgis_tmy)

    with pytest.raises(ValueError, match="fractional-hour timezone"):
        fetch_tmy_weather_data(22.57, 88.36, sample_year=2025, timezone="Asia/Kolkata")

    assert requested is False


_VALIDATION_WEATHER = Path(__file__).resolve().parents[1] / "validation" / "data" / "weather"
_NEW_DELHI_TMY = _VALIDATION_WEATHER / "new_delhi_tmy_2005_2023_pvgis-era5.csv.gz"


def _app_on_weather_file(weather_file, timezone, resolution, latitude=28.61, longitude=77.21):
    from breos.app import App

    app = App(
        {
            "location": {"latitude": latitude, "longitude": longitude, "timezone": timezone},
            "n_modules": 6,
            "annual_consumption_kwh": 3000,
            "projection_years": 1,
            "solar_position": "interval-start",
            "weather_file": str(weather_file),
            "resolution": resolution,
        }
    )
    app.simulate()
    return app.result()


def test_hourly_weather_on_utc_hours_is_rejected_in_a_fractional_hour_timezone():
    # The PVGIS TMY is stamped on whole UTC hours; the hourly load steps on
    # local hours at UTC+5:30, so the two share no instant. This used to fail
    # late, blaming an empty house load.
    with pytest.raises(ValueError, match=r"whole UTC hours.*Asia/Kolkata \(UTC\+5:30\).*resolution = \"15min\""):
        _app_on_weather_file(_NEW_DELHI_TMY, "Asia/Kolkata", "h")


def test_fractional_hour_timezone_runs_at_15_minutes():
    result = _app_on_weather_file(_NEW_DELHI_TMY, "Asia/Kolkata", "15min")

    assert result["usable_ac_system_production_kwh"] > 0


def test_hourly_weather_on_local_hours_runs_in_a_fractional_hour_timezone(tmp_path):
    weather = read_weather_csv(_NEW_DELHI_TMY)
    weather.index = (weather.index + pd.Timedelta(minutes=30)).tz_convert("+05:30")
    weather.index.name = "time"
    path = tmp_path / "new_delhi_local_hours.csv"
    weather.to_csv(path)

    result = _app_on_weather_file(path, "Asia/Kolkata", "h")

    assert result["usable_ac_system_production_kwh"] > 0


def test_hourly_weather_file_runs_in_a_whole_hour_timezone():
    result = _app_on_weather_file(
        _VALIDATION_WEATHER / "berlin_tmy_2005_2023_pvgis-sarah3.csv.gz",
        "Europe/Berlin",
        "h",
        latitude=52.52,
        longitude=13.40,
    )

    assert result["usable_ac_system_production_kwh"] > 0


def test_hourly_monte_carlo_weather_on_utc_hours_is_rejected_in_a_fractional_hour_timezone(tmp_path):
    from breos.montecarlo import MonteCarloSettings, run_montecarlo

    tmy = read_weather_csv(_NEW_DELHI_TMY).tz_convert("UTC")
    tmy = tmy[tmy.index.year == 2025]
    hours = pd.date_range("2025-01-01", periods=8760, freq="h", tz="UTC")
    year = tmy.reindex(hours).ffill().bfill()
    years = []
    for target in (2021, 2022):
        frame = year.copy()
        frame.index = hours.map(lambda stamp, target=target: stamp.replace(year=target))
        years.append(frame)
    path = tmp_path / "new_delhi_historical.csv"
    pd.concat(years).rename_axis("date").to_csv(path)
    config = {
        "location": {"latitude": 28.61, "longitude": 77.21, "timezone": "Asia/Kolkata"},
        "n_modules": 6,
        "annual_consumption_kwh": 3000,
        "projection_years": 1,
        "solar_position": "interval-start",
        "resolution": "h",
    }

    with pytest.raises(ValueError, match=r"whole UTC hours.*Asia/Kolkata \(UTC\+5:30\).*resolution = \"15min\""):
        run_montecarlo(config, MonteCarloSettings(weather_file=str(path), n_runs=2, years_per_run=1, seed=1))


@pytest.mark.parametrize("freq", ["30min", "15T", "H"])
def test_read_epw_rejects_unsupported_frequency_before_reading(monkeypatch, freq):
    # 30min used to return the hourly file unchanged.
    def fail_read_epw(_filepath):
        raise AssertionError("the file must not be read for an unsupported frequency")

    monkeypatch.setattr("breos.weather.pvlib.iotools.read_epw", fail_read_epw)

    with pytest.raises(ValueError, match="Unsupported frequency"):
        read_epw_file("dummy.epw", freq=freq)


def test_preload_weather_by_year_accepts_15min_leap_year_after_dropping_feb_29(tmp_path):
    weather_path, source = _write_leap_year_15min_weather(tmp_path)

    by_year = preload_weather_by_year(str(weather_path), target_year=2025)
    selected = by_year[2024]

    dates = pd.to_datetime(selected["date"])
    source_march_1 = source.loc[source["date"] == pd.Timestamp("2024-03-01 00:00"), "temp_air"].item()
    mapped_march_1 = selected.loc[dates == pd.Timestamp("2025-03-01 00:00"), "temp_air"].item()

    assert len(selected) == 35040
    assert not ((dates.dt.month == 2) & (dates.dt.day == 29)).any()
    assert dates.iloc[0] == pd.Timestamp("2025-01-01 00:00")
    assert dates.iloc[-1] == pd.Timestamp("2025-12-31 23:45")
    assert mapped_march_1 == source_march_1


def test_save_weather_csv_writes_content_bound_metadata(tmp_path):
    weather = _timed_weather(basis="interval_mean", label="right")
    path = tmp_path / "weather.csv"

    save_weather_csv(weather, path)

    payload = json.loads(Path(f"{path}.metadata.json").read_text())
    assert payload["weather_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert payload["breos_weather_metadata"]["radiation_time_basis"] == "interval_mean"


def test_pre_060_openmeteo_sidecar_reads_as_instant_gmt(tmp_path):
    # Sidecars written before 0.6.0 carry no timing fields. Their Open-Meteo
    # files hold instant GMT samples, so the naive-timestamp warning is wrong.
    weather = pd.DataFrame({"ghi": [0.0, 1.0]}, index=pd.date_range("2020-01-01", periods=2, freq="h", tz="UTC"))
    weather.attrs["breos_weather_metadata"] = {"source": "OpenMeteo_historical", "radiation_time_basis": "instant"}
    path = tmp_path / "weather.csv"
    save_weather_csv(weather, path)

    metadata = weather_file_metadata(path)

    assert metadata["timestamp_label_basis"] == "instant"
    assert metadata["timestamp_timezone"] == "GMT"
    assert metadata["irradiance_time_offset_hours"] == 0.0


def test_load_weather_finds_a_date_column_in_any_case(tmp_path):
    csv_path = tmp_path / "lat41_lon-8_tmy_2005_2023_pvgis-sarah3.csv"
    pd.DataFrame({"station": ["a", "b"], "Date": ["2020-01-01 00:00", "2020-01-01 01:00"], "ghi": [0.0, 1.0]}).to_csv(
        csv_path, index=False
    )

    loaded = load_weather("lat41_lon-8", data_type="tmy", weather_dir=str(tmp_path))

    assert isinstance(loaded.index, pd.DatetimeIndex)
    assert loaded.index.name == "Date"
    assert loaded["ghi"].tolist() == [0.0, 1.0]


# The committed PVGIS TMY for Porto, gzip-compressed, with a sidecar bound to the .gz digest.
COMMITTED_GZ_TMY = (
    Path(__file__).resolve().parents[1] / "validation" / "data" / "weather" / "porto_tmy_2005_2023_pvgis-sarah3.csv.gz"
)


def _copy_committed_gz_tmy(directory: Path) -> Path:
    directory.mkdir(exist_ok=True)
    target = directory / COMMITTED_GZ_TMY.name
    target.write_bytes(COMMITTED_GZ_TMY.read_bytes())
    sidecar = Path(f"{COMMITTED_GZ_TMY}.metadata.json")
    Path(f"{target}.metadata.json").write_bytes(sidecar.read_bytes())
    return target


def test_weather_filename_parser_accepts_gzip_compressed_csv():
    assert parse_weather_filename("porto_tmy_2005_2023_pvgis-sarah3.csv.gz") == parse_weather_filename(
        "porto_tmy_2005_2023_pvgis-sarah3.csv"
    )
    assert parse_weather_filename("porto_tmy_2005_2023_pvgis-sarah3.gz") is None


def test_load_weather_reads_a_gzip_compressed_csv_like_the_plain_csv(tmp_path):
    compressed = _copy_committed_gz_tmy(tmp_path / "gz")
    plain_dir = tmp_path / "plain"
    plain_dir.mkdir()
    (plain_dir / compressed.name[: -len(".gz")]).write_bytes(gzip.decompress(compressed.read_bytes()))

    loaded = load_weather("porto", data_type="tmy", weather_dir=str(compressed.parent))
    reference = load_weather("porto", data_type="tmy", weather_dir=str(plain_dir))

    pd.testing.assert_frame_equal(loaded, reference)
    assert len(loaded) == 8760 and isinstance(loaded.index, pd.DatetimeIndex)
    metadata = loaded.attrs["breos_weather_metadata"]
    assert metadata["path"] == str(compressed.resolve())
    assert metadata["sha256"] == hashlib.sha256(compressed.read_bytes()).hexdigest()
    # The sidecar is bound to the compressed file's digest, so its metadata is read.
    assert metadata["upstream_source"] == "PVGIS_TMY"
    assert metadata["metadata_sidecar"] == f"{compressed.resolve()}.metadata.json"


def test_plain_and_gzip_compressed_copies_of_one_file_are_ambiguous(tmp_path):
    compressed = _copy_committed_gz_tmy(tmp_path)
    (tmp_path / compressed.name[: -len(".gz")]).write_bytes(gzip.decompress(compressed.read_bytes()))

    with pytest.raises(AmbiguousWeatherError) as excinfo:
        load_weather("porto", data_type="tmy", weather_dir=str(tmp_path))

    assert excinfo.value.filenames == [compressed.name[: -len(".gz")], compressed.name]


def test_preload_weather_by_year_reads_a_gzip_compressed_csv(tmp_path, write_multiyear_weather):
    plain = write_multiyear_weather(tmp_path / "porto_historical_2021_2022_openmeteo.csv")
    compressed = tmp_path / f"{plain.name}.gz"
    compressed.write_bytes(gzip.compress(plain.read_bytes()))

    by_year = preload_weather_by_year(str(compressed), target_year=2025)
    reference = preload_weather_by_year(str(plain), target_year=2025)

    assert sorted(by_year) == [2021, 2022]
    for year, frame in reference.items():
        pd.testing.assert_frame_equal(by_year[year], frame)


def test_preload_weather_by_year_names_a_missing_date_column(tmp_path):
    # A PVGIS TMY labels its timestamps time(UTC), not date: refuse it clearly.
    path = tmp_path / "porto_tmy_2005_2023_pvgis-sarah3.csv"
    path.write_text("time(UTC),ghi,dni,dhi,temp_air,wind_speed\n2025-01-01 00:00:00+00:00,0,0,0,11.7,5.1\n")

    with pytest.raises(ValueError, match="has no 'date' column.*BREOS source tree"):
        preload_weather_by_year(str(path), target_year=2025)


def _hourly_year_csv(path, stamps, *, leading_row_numbers=False):
    frame = pd.DataFrame({"date": stamps, "ghi": np.arange(len(stamps)) % 900.0, "temperature_2m": 10.0})
    frame.to_csv(path, index=leading_row_numbers)
    return path


@pytest.mark.parametrize("stamp_format", ["%d/%m/%Y %H:%M", "%d/%m/%Y %H:%M:%S"])
def test_read_weather_csv_reads_day_first_timestamps(tmp_path, stamp_format):
    index = pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h")
    path = _hourly_year_csv(tmp_path / "dayfirst.csv", index.strftime(stamp_format))

    read = read_weather_csv(path).index
    pd.testing.assert_index_equal(read, index.as_unit(read.unit), check_names=False)


@pytest.mark.parametrize(
    "stamp_format",
    [
        "%d.%m.%Y %H:%M",
        "%d-%m-%Y %H:%M",
        "%d/%m/%y %H:%M",
        "%d/%m/%Y %I:%M %p",
        "%m/%d/%Y %H:%M",
        "%m/%d/%Y %I:%M:%S %p",
        "%m-%d-%y %H:%M",
        "%Y/%m/%d %H:%M",
        "%Y%m%d %H%M",
        "%d-%b-%Y %H:%M",
        "%b %d %y %H:%M",
        "%a, %d %b %Y %H:%M:%S",
    ],
)
def test_read_weather_csv_reads_one_date_format_for_the_whole_column(tmp_path, stamp_format):
    # Each row used to be guessed on its own: 13.01 was 13 January but 01.02
    # was 2 January, so 36 % of the year moved to another date (#621).
    index = pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h")
    path = _hourly_year_csv(tmp_path / "weather.csv", index.strftime(stamp_format))

    read = read_weather_csv(path).index
    pd.testing.assert_index_equal(read, index.as_unit(read.unit), check_names=False)


def test_month_names_with_changing_utc_offsets_are_instants(tmp_path):
    local = pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h", tz="Europe/Berlin")
    path = _hourly_year_csv(tmp_path / "berlin.csv", [f"{t:%d-%b-%Y %H:%M}{t.isoformat()[-6:]}" for t in local])

    assert read_weather_csv(path).index.equals(local.tz_convert("UTC"))


@pytest.mark.parametrize("label", ["2023-01-01-A", "Export 01/01/2023", "01.02.2023"])
def test_a_named_date_column_is_read_when_the_first_column_is_no_timestamp(tmp_path, label):
    path = tmp_path / "weather.csv"
    index = pd.date_range("2023-01-01", periods=48, freq="h")
    pd.DataFrame({"export": label, "date": index.strftime("%Y-%m-%d %H:%M"), "ghi": 0.0}).to_csv(path, index=False)

    assert (read_weather_csv(path).index == index).all()


def test_month_first_dates_without_a_time_at_midnight_are_read(tmp_path):
    index = pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h")
    stamps = [f"{t:%m/%d/%Y}" if t.hour == 0 else f"{t:%m/%d/%Y %H:%M}" for t in index]

    read = read_weather_csv(_hourly_year_csv(tmp_path / "weather.csv", stamps)).index
    pd.testing.assert_index_equal(read, index.as_unit(read.unit), check_names=False)


def test_day_first_dates_keep_their_utc_offset(tmp_path):
    index = pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h", tz="Etc/GMT-1")
    path = _hourly_year_csv(tmp_path / "weather.csv", index.strftime("%d.%m.%Y %H:%M+01:00"))

    assert (read_weather_csv(path).index == index).all()


@pytest.mark.parametrize(
    ("stamps", "message"),
    [
        (pd.date_range("2023-03-01", "2023-03-05", freq="h").strftime("%d/%m/%Y %H:%M"), "both as day/month and as"),
        (pd.date_range("2023-01-01", "2023-01-31", freq="h").strftime("%d.%m.%Y %H:%M")[::-1], "not in time order"),
        (["13-Jan-2023 00:00", "12-Jan-2023 00:00"], "not in time order"),
        (["13.01.2023 00:00", "13/01/2023 01:00", "13/01/2023 02:00"], "more than one date format"),
        (["13.01.2023 00:00", "13.01.2023 24:00", "14.01.2023 01:00"], "do not parse.*data row 1: '13.01.2023 24:00'"),
        (["2023-01-31 23:00", "2023-01-31 23:30", "01.02.2023 00:00"], "more than one date format"),
        (["2023/01/02 00:00", "2023/13/02 00:00"], "do not parse.*data row 1"),
    ],
    ids=[
        "ambiguous",
        "out of order",
        "month name out of order",
        "two formats",
        "bad hour",
        "ISO and day first",
        "day before month",
    ],
)
def test_weather_dates_that_cannot_be_read_one_way_are_refused(tmp_path, stamps, message):
    path = _hourly_year_csv(tmp_path / "weather.csv", stamps)

    with pytest.raises(ValueError, match=rf"weather\.csv.*{message}"):
        read_weather_csv(path)


def test_read_weather_csv_finds_the_date_column_after_row_numbers(tmp_path):
    index = pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h")
    path = _hourly_year_csv(tmp_path / "numbered.csv", index.strftime("%Y-%m-%d %H:%M"), leading_row_numbers=True)

    weather = read_weather_csv(path)

    pd.testing.assert_index_equal(weather.index, index.as_unit(weather.index.unit), check_names=False)
    assert weather.index.name == "date"
    # The row numbers are not weather.
    assert list(weather.columns) == ["ghi", "temperature_2m"]


def test_read_weather_csv_refuses_a_file_without_timestamps(tmp_path):
    path = tmp_path / "values.csv"
    pd.DataFrame({"ghi": [0.0, 1.0], "temperature_2m": [10.0, 11.0]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="has no timestamps"):
        read_weather_csv(path)


def test_read_weather_csv_reads_local_times_across_dst_as_instants(tmp_path):
    local = pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h", tz="Europe/Berlin")
    path = _hourly_year_csv(tmp_path / "berlin.csv", [str(stamp) for stamp in local])

    assert read_weather_csv(path).index.equals(local.tz_convert("UTC"))


@pytest.mark.parametrize(("zone", "new_year"), [("Europe/Berlin", "+01:00"), ("Australia/Sydney", "+11:00")])
def test_preload_weather_by_year_splits_local_times_across_dst_into_civil_years(tmp_path, zone, new_year):
    # The years are split on the fixed clock of the file's New Year offset,
    # so every civil year keeps its 8760 rows in both hemispheres; the reader
    # of a single file, read_weather_csv, takes the same file.
    local = pd.date_range("2022-01-01", "2023-12-31 23:00", freq="h", tz=zone)
    path = _hourly_year_csv(tmp_path / "local.csv", [stamp.isoformat() for stamp in local])

    years = preload_weather_by_year(str(path), target_year=2025)

    assert sorted(years) == [2022, 2023]
    for frame in years.values():
        assert len(frame) == 8760
        assert frame["date"].iloc[0] == pd.Timestamp(f"2025-01-01T00:00{new_year}")
        assert frame["date"].iloc[-1] == pd.Timestamp(f"2025-12-31T23:00{new_year}")
    assert read_weather_csv(path).index.equals(local.tz_convert("UTC"))


def test_a_battery_temperature_file_on_local_time_across_dst_is_read_as_instants(tmp_path):
    from breos.weather import _read_temperature_file

    local = pd.date_range("2025-01-01", "2025-12-31 23:00", freq="h", tz="Europe/Berlin")
    path = tmp_path / "temperature.csv"
    pd.DataFrame({"date": [stamp.isoformat() for stamp in local], "temp": 10.0}).to_csv(path, index=False)

    assert _read_temperature_file(str(path)).index.equals(local.tz_convert("UTC"))


@pytest.mark.parametrize(
    ("source_zone", "target_zone"),
    [("Europe/Berlin", "Europe/Berlin"), ("UTC", "Europe/Berlin"), ("UTC", "UTC"), ("Australia/Sydney", "UTC")],
)
def test_representative_temperatures_are_restamped_on_their_own_clock(source_zone, target_zone):
    # A representative 2023 is restamped onto a 2025 calendar: in a named zone
    # without landing on the hour the spring change skips, and from UTC onto a
    # civil year whose first hour lies in the UTC year before.
    from breos.weather import _align_temperature_to_index

    source_index = pd.date_range("2023-01-01", "2024-01-01", freq="h", tz=source_zone, inclusive="left")
    source = pd.Series(source_index.hour.to_numpy(dtype=float), index=source_index, name="temp_air")
    target = pd.date_range("2025-01-01", "2026-01-01", freq="h", tz=target_zone, inclusive="left")

    aligned = _align_temperature_to_index(source, target, label="weather temperature", align_calendar_year=True)

    assert aligned.index.equals(target)
    assert np.isfinite(aligned.to_numpy()).all()
    # Instants move by whole years, as the App's weather restamp moves them,
    # so in a named zone the hours between the two years' clock changes keep
    # their sun, not their wall clock. In UTC every hour keeps its reading.
    if source_zone == target_zone == "UTC":
        np.testing.assert_array_equal(aligned.to_numpy(), target.hour.to_numpy(dtype=float))


def test_preload_weather_skips_a_year_whose_duplicate_hides_a_missing_step(tmp_path, caplog):
    first = pd.date_range("2023-01-01 00:30", periods=8760, freq="h", tz="UTC")
    duplicate = first.delete(24).insert(24, first[25])
    second = pd.date_range("2025-01-01 00:30", periods=8760, freq="h", tz="UTC")
    path = _hourly_year_csv(tmp_path / "two-years.csv", duplicate.append(second))

    with caplog.at_level("WARNING", logger="breos.weather"):
        years = preload_weather_by_year(str(path), target_year=2025)

    assert list(years) == [2025]
    assert pd.DatetimeIndex(years[2025]["date"]).equals(second)
    assert "2023 (timestamps do not match" in caplog.text


def test_preload_weather_ignores_a_blank_spare_irradiance_column(tmp_path):
    # A complete `ghi` is read; a blank `shortwave_radiation` beside it is not.
    labels = pd.date_range("2018-01-01", periods=8760, freq="h", tz="UTC")
    weather = pd.DataFrame({"ghi": 0.0, "shortwave_radiation": np.nan}, index=labels.rename("date"))
    path = tmp_path / "historical.csv"
    save_weather_csv(weather, path)

    years = preload_weather_by_year(str(path), target_year=2025)

    assert list(years) == [2018]
    assert "shortwave_radiation" in years[2018].columns


def test_preload_weather_warns_with_the_original_label_of_a_bad_reading(tmp_path, caplog):
    labels = pd.date_range("2018-01-01 01:00", periods=8760, freq="h", tz="UTC+01:00")
    weather = pd.DataFrame({"ghi": 0.0}, index=labels.rename("date"))
    weather.iloc[-1, 0] = np.inf
    weather.attrs["breos_weather_metadata"] = {
        "radiation_time_basis": "interval_mean",
        "timestamp_label_basis": "right",
    }
    path = tmp_path / "historical.csv"
    save_weather_csv(weather, path)

    with caplog.at_level("WARNING", logger="breos.weather"):
        assert preload_weather_by_year(str(path), target_year=2025) == {}

    assert "2018 (non-finite weather readings, first in 'ghi' at 2019-01-01 00:00:00+01:00)" in caplog.text
    assert "one step short" not in caplog.text


@pytest.mark.parametrize("freq", ["h", "15min"])
def test_preload_weather_fills_all_of_february_29_in_leap_targets(tmp_path, freq):
    index = pd.date_range("2025-01-01", "2026-01-01", inclusive="left", freq=freq, tz="UTC+01:00")
    path = tmp_path / "historical.csv"
    pd.DataFrame({"date": index, "ghi": np.arange(len(index), dtype=float)}).to_csv(path, index=False)

    year = preload_weather_by_year(str(path), target_year=2028)[2025].set_index("date")
    expected = pd.date_range("2028-01-01", "2029-01-01", inclusive="left", freq=freq, tz="UTC+01:00")
    assert year.index.equals(expected)
    np.testing.assert_array_equal(year.loc["2028-02-29", "ghi"], year.loc["2028-02-28", "ghi"])


def _right_labelled_open_meteo_year(year):
    from tests.conftest import _build_open_meteo_weather

    labels = pd.date_range(f"{year}-01-01 01:00", f"{year + 1}-01-01 00:00", freq="h", tz="UTC")
    weather = _build_open_meteo_weather(labels)
    weather.attrs["breos_weather_metadata"] = {
        "source": "OpenMeteo_historical",
        "radiation_time_basis": "interval_mean",
        "timestamp_label_basis": "right",
        "timestamp_timezone": "GMT",
    }
    return weather


def test_right_labelled_year_without_29_february_is_relabelled_with_the_day_missing():
    weather = _right_labelled_open_meteo_year(2024)
    starts = weather.index - pd.Timedelta(hours=1)
    no_leap_day = weather[~((starts.month == 2) & (starts.day == 29))]

    relabeled = relabel_right_labeled_interval_means(no_leap_day)

    assert len(relabeled) == 8760
    assert not ((relabeled.index.month == 2) & (relabeled.index.day == 29)).any()
    assert relabeled.index[0] == pd.Timestamp("2024-01-01 00:00", tz="UTC")


def test_right_labelled_weather_with_another_gap_names_the_missing_rows():
    weather = _right_labelled_open_meteo_year(2023).drop(pd.Timestamp("2023-06-01 12:00", tz="UTC"))

    with pytest.raises(ValueError, match=r"between 2023-06-01 11:00:00\+00:00 and 2023-06-01 13:00:00\+00:00 1 steps"):
        relabel_right_labeled_interval_means(weather)


def test_app_fills_29_february_of_a_right_labelled_year_from_28_february(tmp_path, monkeypatch, no_fetch):
    # A 365-day pipeline drops 29 February from an Open-Meteo leap year (#516).
    from breos.app import App

    weather = _right_labelled_open_meteo_year(2024)
    starts = weather.index - pd.Timedelta(hours=1)
    save_weather_csv(weather[~((starts.month == 2) & (starts.day == 29))], tmp_path / "noleap.csv")
    monkeypatch.chdir(tmp_path)
    app = App(
        {
            "location": "porto",
            "n_modules": 6,
            "annual_consumption_kwh": 3000,
            "projection_years": 1,
            "start_date": "2024-01-01",
            "weather_file": "noleap.csv",
        }
    )
    app.simulate()
    series = app.timeseries().set_index("Datetime")

    assert len(series) == 8784
    feb28 = series.loc["2024-02-28", "PV_DC"].to_numpy()
    feb29 = series.loc["2024-02-29", "PV_DC"].to_numpy()
    assert feb29.sum() > 0
    assert feb29 == pytest.approx(feb28, rel=0.05)


def _right_labelled_years(path, starts):
    """An hourly weather file stamped at the end of each interval in ``starts``."""
    weather = pd.DataFrame({"ghi": 0.0, "temperature_2m": 10.0}, index=(starts + pd.Timedelta(hours=1)).rename("date"))
    weather.attrs["breos_weather_metadata"] = {
        "radiation_time_basis": "interval_mean",
        "timestamp_label_basis": "right",
    }
    save_weather_csv(weather, path)
    return path


def test_a_gap_in_right_labelled_weather_skips_only_its_year(tmp_path, caplog):
    # One missing hour used to stop the whole study (#625).
    starts = pd.date_range("2019-01-01", "2023-01-01", freq="h", tz="UTC", inclusive="left")
    starts = starts.drop(pd.Timestamp("2021-06-10 12:00", tz="UTC"))
    path = _right_labelled_years(tmp_path / "porto_historical_2019_2022_openmeteo.csv", starts)

    with caplog.at_level("WARNING", logger="breos.weather"):
        years = preload_weather_by_year(str(path), target_year=2025)

    assert list(years) == [2019, 2020, 2022]
    assert "2021 (8759 of 8760 rows)" in caplog.text
    subset = load_weather("porto", data_type="historical", start_year=2019, end_year=2020, weather_dir=str(tmp_path))
    assert len(subset) == 8760 + 8784


def test_right_labelled_weather_without_any_29_february_keeps_every_year(tmp_path):
    starts = pd.date_range("2019-01-01", "2025-01-01", freq="h", tz="UTC", inclusive="left")
    starts = starts[~((starts.month == 2) & (starts.day == 29))]
    path = _right_labelled_years(tmp_path / "historical.csv", starts)

    assert list(preload_weather_by_year(str(path), target_year=2025)) == [2019, 2020, 2021, 2022, 2023, 2024]

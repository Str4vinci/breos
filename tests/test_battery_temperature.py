"""Battery temperature input: unusable input is an error, never 25 °C (#153)."""

import numpy as np
import pandas as pd
import pytest

from breos.battery import align_simulation_inputs
from breos.weather import build_battery_temperature_series

NO_INDOOR = {"enabled": False}


def _hourly(year: int, periods: int = 48) -> pd.DatetimeIndex:
    return pd.date_range(f"{year}-01-01", periods=periods, freq="h", tz="UTC")


def _write_csv(path, stamps, values, columns=("date", "temp")):
    pd.DataFrame({columns[0]: stamps.tz_localize(None), columns[1]: values}).to_csv(path, index=False)
    return str(path)


def test_temperature_file_from_another_year_raises_instead_of_using_25c(tmp_path):
    path = _write_csv(tmp_path / "t.csv", _hourly(2023), np.full(48, 5.0))

    with pytest.raises(ValueError, match="from 2023 and the simulation runs in 2025; restamp it to 2025"):
        build_battery_temperature_series(path, index=_hourly(2025), indoor_model=NO_INDOOR)


def test_temperature_file_in_the_simulation_year_is_used(tmp_path):
    values = np.linspace(0.0, 10.0, 48)
    path = _write_csv(tmp_path / "t.csv", _hourly(2025), values)

    temps = build_battery_temperature_series(path, index=_hourly(2025), indoor_model=NO_INDOOR)

    np.testing.assert_allclose(temps.to_numpy(), values)


def test_hourly_temperatures_hold_across_a_15min_index_but_do_not_bridge_gaps(tmp_path):
    hourly = _hourly(2025, 4)
    path = _write_csv(tmp_path / "t.csv", hourly, [1.0, 2.0, 3.0, 4.0])
    quarter = pd.date_range(hourly[0], hourly[-1] + pd.Timedelta("45min"), freq="15min")

    temps = build_battery_temperature_series(path, index=quarter, indoor_model=NO_INDOOR)
    np.testing.assert_allclose(temps.to_numpy(), np.repeat([1.0, 2.0, 3.0, 4.0], 4))

    day = _hourly(2025, 8)
    gapped = _write_csv(tmp_path / "gap.csv", day.delete([2, 3]), np.full(6, 5.0))
    day_quarter = pd.date_range(day[0], day[-1] + pd.Timedelta("45min"), freq="15min")
    with pytest.raises(ValueError, match="does not cover 8 of 32 simulation steps"):
        build_battery_temperature_series(gapped, index=day_quarter, indoor_model=NO_INDOOR)


def test_weather_temperatures_from_another_year_raise_unless_aligned():
    weather = pd.DataFrame({"temp_air": np.linspace(0.0, 5.0, 48)}, index=_hourly(2023))

    with pytest.raises(ValueError, match="weather temperature does not cover 48 of 48"):
        build_battery_temperature_series("weather", index=_hourly(2025), weather_df=weather)

    temps = build_battery_temperature_series(
        "weather", index=_hourly(2025), weather_df=weather, indoor_model=NO_INDOOR, align_weather_year=True
    )
    np.testing.assert_allclose(temps.to_numpy(), weather["temp_air"].to_numpy())


def test_weather_temperatures_with_nan_raise():
    weather = pd.DataFrame({"temp_air": [5.0, np.nan, 6.0]}, index=_hourly(2025, 3))

    with pytest.raises(ValueError, match="1 readings that are not finite"):
        build_battery_temperature_series("weather", index=_hourly(2025, 3), weather_df=weather)


def test_simulation_boundary_rejects_a_temperature_series_with_gaps():
    index = _hourly(2025, 24)
    pv = pd.Series(1000.0, index=index)
    load = pd.DataFrame({"Load": np.full(24, 500.0)}, index=index)
    temperature = pd.Series(5.0, index=index[:12])

    with pytest.raises(ValueError, match="temperature_series has no finite value for 12 of 24"):
        align_simulation_inputs(pv, load, temperature)

    aligned = align_simulation_inputs(pv, load)
    assert set(aligned.temperature_c) == {25.0}

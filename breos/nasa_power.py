"""One year of hourly weather from NASA POWER, for use when PVGIS is not available.

NASA POWER serves historical years, not a typical one, so BREOS picks the
year here: a typical year put together from twelve months by the method of
ISO 15927-4, the one real year with the most ordinary sunlight, or a year the
user names.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from breos._weather_cache import cached_weather
from breos.utils import is_leap_year
from breos.weather import WEATHER_METADATA_KEY, fill_leap_day, standard_utc_offset

URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"
# The years of the PVGIS 5.3 typical years, so both describe the same period.
TYPICAL_YEARS = (2005, 2023)
FIRST_YEAR = 2001
WEATHER_PROVIDERS = ("pvgis", "nasa-power")
WEATHER_YEARS = ("typical", "nearest-average")
_COLUMNS = {
    "ALLSKY_SFC_SW_DWN": "ghi",
    "ALLSKY_SFC_SW_DNI": "dni",
    "ALLSKY_SFC_SW_DIFF": "dhi",
    "T2M": "temp_air",
    "WS10M": "wind_speed",
    "RH2M": "relative_humidity",
}
_NAMES = tuple(_COLUMNS.values())
_IRRADIANCE = 3  # the first columns, which are not smoothed where two months meet
_YEARS_PER_REQUEST = 5
_TIMEOUT_S = 120
_HOURS = 8760
_CALENDAR = pd.date_range("2001-01-01", periods=_HOURS, freq="h")
_SMOOTHED_HOURS = 8
# Part of the cache key: raise it when the choice or the joining of the months changes.
_SELECTION_VERSION = 1


def check_weather_year(value: Any, name: str = "weather_year") -> str | int:
    """``value`` as one of :data:`WEATHER_YEARS` or a calendar year NASA POWER can have."""
    if isinstance(value, str) and value in WEATHER_YEARS:
        return value
    last = dt.date.today().year - 1
    year = int(value) if isinstance(value, str) and value.isdecimal() else value
    if isinstance(year, int) and not isinstance(year, bool) and FIRST_YEAR <= year <= last:
        return year
    choices = " or ".join(repr(choice) for choice in WEATHER_YEARS)
    raise ValueError(f"'{name}' must be {choices}, or a year from {FIRST_YEAR} to {last}, got {value!r}")


def fetch_nasa_power_weather(
    latitude: float,
    longitude: float,
    weather_year: str | int = "typical",
    sample_year: int = 2025,
    timezone: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Fetch one year of hourly weather from NASA POWER.

    NASA POWER covers the whole world and needs no account. Its sunlight comes
    from a grid of about 100 km and does not include hills on the horizon, so
    prefer PVGIS where it is available. A download is kept for 90 days in the
    user's cache folder; see ``breos cache``.

    Args:
        latitude: Latitude of the location
        longitude: Longitude of the location
        weather_year: ``"typical"`` puts a typical year together from the most
            ordinary January, February and so on of 2005 to 2023 (ISO 15927-4).
            ``"nearest-average"`` takes the one year of 2005 to 2023 whose
            sunlight is nearest to their average. A number takes that year.
        sample_year: Calendar year of the returned index. A leap year gets a 29
            February copied from 28 February; the source's own is left out.
        timezone: Time zone of the location. If None it is detected, which
            needs the ``weather`` extra. The index
            starts at local midnight on the zone's UTC offset of 1 January. It
            stays in UTC where that offset is not a whole number of hours.

    Returns:
        Tuple of (weather DataFrame, metadata dict). Irradiance values are
        means over the hour that starts at their timestamp. The metadata's
        ``year_selection`` names the source year, or that of each month.

    Raises:
        requests.RequestException: If NASA POWER does not answer or refuses the request.
        ValueError: If the year is not available or has missing values.
    """
    weather_year = check_weather_year(weather_year)
    first, last = TYPICAL_YEARS if isinstance(weather_year, str) else (weather_year, weather_year)
    # Before the download, as the lookup of a missing timezone can fail.
    offset = standard_utc_offset(latitude, longitude, timezone, sample_year)
    request = {
        "url": URL,
        "selection_version": _SELECTION_VERSION,
        "latitude": float(latitude),
        "longitude": float(longitude),
        "weather_year": weather_year,
        "years": [first, last],
        "parameters": list(_COLUMNS),
    }

    def download() -> tuple[pd.DataFrame, dict[str, Any]]:
        years, header = _download_years(float(latitude), float(longitude), first, last)
        values, selection = _one_year(years, weather_year)
        frame = pd.DataFrame(values, index=_CALENDAR.tz_localize("UTC"), columns=list(_NAMES))
        return frame, {**header, "year_selection": selection}

    raw, metadata, retrieval = cached_weather(request, download, provider="NASA POWER", folder="nasa-power")

    calendar_year = sample_year - 1 if is_leap_year(sample_year) else sample_year
    hours = offset.total_seconds() / 3600
    clock: dt.timezone = dt.timezone.utc
    if hours.is_integer():
        # Local midnight of 1 January is ``hours`` before that of UTC: move rows, not labels.
        raw = raw.iloc[np.roll(np.arange(_HOURS), int(hours))]
        clock = dt.timezone(offset)
    weather = raw.copy()
    weather.index = pd.date_range(f"{calendar_year}-01-01", periods=_HOURS, freq="h", tz=clock)
    weather.attrs[WEATHER_METADATA_KEY] = {
        "source": "NASA_POWER",
        "latitude": float(latitude),
        "longitude": float(longitude),
        "api_metadata": metadata,
        "year_selection": metadata["year_selection"],
        "raw_radiation_variables": list(_COLUMNS)[:_IRRADIANCE],
        "stored_radiation_variables": list(_NAMES[:_IRRADIANCE]),
        "radiation_time_basis": "interval_mean",
        "timestamp_label_basis": "left",
        "timestamp_timezone": "UTC",
        "irradiance_time_offset_hours": None,
        "horizon": {"status": "not_applied", "provider": "nasa-power", "profile": None},
        "retrieval": retrieval,
    }
    if calendar_year != sample_year:
        weather.index = weather.index + pd.DateOffset(years=1)
        weather = fill_leap_day(weather)
    return weather, metadata


def _download_years(
    latitude: float, longitude: float, first: int, last: int
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """The hours of each year without 29 February, in the order of ``_COLUMNS``, and the response header."""
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    years: dict[int, np.ndarray] = {}
    header: dict[str, Any] = {}
    retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504), raise_on_status=False)
    with requests.Session() as session:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        for start in range(first, last + 1, _YEARS_PER_REQUEST):
            end = min(start + _YEARS_PER_REQUEST - 1, last)
            query = {
                "parameters": ",".join(_COLUMNS),
                "community": "RE",
                "latitude": latitude,
                "longitude": longitude,
                "start": f"{start}0101",
                "end": f"{end}1231",
                "format": "JSON",
                "time-standard": "UTC",
            }
            response = session.get(URL, params=query, timeout=_TIMEOUT_S)
            if not response.ok:
                raise requests.HTTPError(
                    f"NASA POWER answered {response.status_code}: {response.text[:300]}", response=response
                )
            try:
                body = response.json()
                header = body["header"]
                parameters = {name: body["properties"]["parameter"][name] for name in _COLUMNS}
                fill_value = float(header["fill_value"])
            except (KeyError, TypeError) as exc:
                raise requests.RequestException(f"NASA POWER sent an answer without {exc}", response=response) from exc
            years |= _split_years(parameters, fill_value, start, end)
    return years, {key: header.get(key) for key in ("title", "api", "sources")}


def _split_years(parameters: Mapping[str, Any], fill_value: float, start: int, end: int) -> dict[int, np.ndarray]:
    frame = pd.DataFrame(parameters)[list(_COLUMNS)].astype(float)
    frame.index = pd.to_datetime(frame.index, format="%Y%m%d%H")
    frame = frame.mask(frame == fill_value)
    index = pd.DatetimeIndex(frame.index)
    years = {}
    for year in range(start, end + 1):
        hours = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
        hours = hours[~((hours.month == 2) & (hours.day == 29))]
        values = frame[index.year == year].reindex(hours)
        missing = values.isna().any(axis=1).to_numpy()
        if missing.any():
            raise ValueError(
                f"NASA POWER has no complete weather for {year}: {int(missing.sum())} hours are missing, "
                f"the first at {hours[missing][0]} UTC. Choose another weather_year."
            )
        years[year] = values.to_numpy()
    return years


def _one_year(years: Mapping[int, np.ndarray], weather_year: str | int) -> tuple[np.ndarray, dict[str, Any]]:
    """The hours of the chosen year, and the record of what was chosen."""
    if not isinstance(weather_year, str):
        return years[weather_year], {"method": "calendar-year", "year": weather_year}
    period = [min(years), max(years)]
    if weather_year == "nearest-average":
        ghi = {year: float(values[:, 0].sum()) for year, values in years.items()}
        average = sum(ghi.values()) / len(ghi)
        year = min(ghi, key=lambda candidate: abs(ghi[candidate] - average))
        return years[year], {"method": "nearest-average", "period": period, "year": year}
    chosen = _typical_months(years)
    record = {str(month): year for month, year in chosen.items()}
    return _join_months(years, chosen), {"method": "iso-15927-4", "period": period, "months": record}


def _typical_months(years: Mapping[int, np.ndarray]) -> dict[int, int]:
    """The year whose January, February and so on is the most typical, by ISO 15927-4.

    Sunlight, temperature and humidity each rank the years by the
    Finkelstein-Schafer distance between a month's daily means and those of the
    same month in all years. Of the three years with the lowest rank sum, the
    one with the most ordinary wind is taken.
    """
    names = list(years)
    daily = np.stack([years[year].reshape(-1, 24, len(_NAMES)).mean(axis=1) for year in names])
    month_of_day = _CALENDAR.month.to_numpy()[::24]
    chosen = {}
    for month in range(1, 13):
        days = daily[:, month_of_day == month]
        ranks = np.zeros(len(names))
        for name in ("ghi", "temp_air", "relative_humidity"):
            values = days[:, :, _NAMES.index(name)]
            distance = np.array([_finkelstein_schafer(one, values.ravel()) for one in values])
            # Equal distances share a rank, as every year does in the polar night.
            ranks += np.array([(distance < one).sum() for one in distance])
        candidates = np.argsort(ranks, kind="stable")[:3]
        wind = days[:, :, _NAMES.index("wind_speed")].mean(axis=1)
        chosen[month] = names[min(candidates, key=lambda i: abs(wind[i] - wind.mean()))]
    return chosen


def _finkelstein_schafer(sample: np.ndarray, population: np.ndarray) -> float:
    """Sum over the sample's days of the distance between its distribution and the population's."""
    ours = np.searchsorted(np.sort(sample), sample, side="right") / (len(sample) + 1)
    theirs = np.searchsorted(np.sort(population), sample, side="right") / (len(population) + 1)
    return float(np.round(np.abs(ours - theirs).sum(), 9))


def _join_months(years: Mapping[int, np.ndarray], chosen: Mapping[int, int]) -> np.ndarray:
    """The chosen months in one year, with temperature, wind and humidity blended where two years meet.

    Over the eight hours on each side of a join, the weight moves in a
    straight line from the earlier month's year to the later one's. December
    joins January, but no source year runs on from its December to its own
    January: there each side is blended with the other's hour at the join.
    """
    month_of_hour = _CALENDAR.month.to_numpy()
    joined = np.empty((_HOURS, len(_NAMES)))
    for month, year in chosen.items():
        joined[month_of_hour == month] = years[year][month_of_hour == month]
    steps = np.arange(-_SMOOTHED_HOURS, _SMOOTHED_HOURS)
    later = ((steps + _SMOOTHED_HOURS + 0.5) / (2 * _SMOOTHED_HOURS))[:, None]
    for month, year in chosen.items():
        before = chosen[12 if month == 1 else month - 1]
        hours = int(np.argmax(month_of_hour == month)) + steps
        earlier_values, later_values = years[before][hours], years[year][hours]
        if month == 1:
            earlier_values[steps >= 0] = years[before][-1]
            later_values[steps < 0] = years[year][0]
        blend = (1 - later) * earlier_values + later * later_values
        joined[hours, _IRRADIANCE:] = blend[:, _IRRADIANCE:]
    return joined

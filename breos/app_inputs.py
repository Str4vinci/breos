"""Input loading and preparation for App simulations."""

from __future__ import annotations

import functools
import json
import math
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from datetime import timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, NamedTuple, TypeVar, cast
from urllib.parse import parse_qs

import numpy as np
import pandas as pd
from pvlib.location import Location, lookup_altitude

from breos._weather_cache import _download_folder
from breos.app_config import (
    APP_CONFIG_FIELDS,
    ResolvedAppConfig,
    SimulationPeriod,
    default_module_key,
    resolve_app_config,
)
from breos.electrical import string_cable_loss, string_limited_dc
from breos.inverter import AcCable, InverterConversion, InverterUnits, ac_derate
from breos.nasa_power import fetch_nasa_power_weather
from breos.pv import _solver
from breos.pv.decomposition import decompose_ghi, needs_decomposition, weather_step
from breos.pv.horizon import apply_terrain_horizon_profile
from breos.pv.model_options import DEFAULT_SOLAR_POSITION, configured_pv_model_kwargs, solar_position_warning_scope
from breos.pv.shading import ModuleMeanShading
from breos.pv.tracker_shading import DualAxisLayout
from breos.pv_modules import get_module
from breos.solar import (
    PVProductionBreakdown,
    _array_breakdown,
    _configured_array,
    _prepare_solarpos_and_weather,
    _PVArray,
    _sum_pv_breakdowns,
)
from breos.utils import (
    _has_fixed_utc_offset,
    dominant_year,
    get_hours_per_step,
    keep_warnings,
    remap_datetime_index_years,
    warn_caller,
)
from breos.weather import (
    WEATHER_METADATA_KEY,
    AmbiguousWeatherError,
    _file_sha256,
    _normalised_horizon_metadata,
    _weather_metadata_sidecar_path,
    build_battery_temperature_series,
    fill_leap_day,
    location_indoor_model,
    parse_weather_filename,
    read_weather_csv,
    relabel_right_labeled_interval_means,
    warn_if_naive_weather_timestamps,
    weather_metadata,
)

FrameT = TypeVar("FrameT", pd.DataFrame, pd.Series)


@dataclass(frozen=True)
class AppRuntimeDependencies:
    """Runtime callables supplied by breos.app for monkeypatch-friendly tests."""

    load_profile: Callable[..., Any]
    load_weather: Callable[..., pd.DataFrame | None]
    fetch_tmy_weather_data: Callable[..., tuple[pd.DataFrame, dict]]
    resample_to_15min: Callable[..., pd.DataFrame]
    build_battery_temperature_series: Callable[..., pd.Series]


@dataclass(frozen=True)
class PreparedSimulationInputs:
    """Prepared weather, PV, demand, and battery-temperature series."""

    weather: pd.DataFrame
    dc_system_base: pd.Series
    pv_breakdown: PVProductionBreakdown
    load_data: pd.DataFrame
    temperature_series: pd.Series
    # The inverter's AC rating per step as a fraction of its nameplate, from
    # its temperature derating; None for an inverter without one.
    inverter_ac_derate: pd.Series | None = None
    # The efficiency curve's row position per step, from the operating DC
    # voltage; None where the curve is read at one row.
    inverter_curve_row: pd.Series | None = None
    # With string-level energy and several inverters, each inverter's share
    # of the DC and its own conversion; None otherwise.
    inverter_units: InverterUnits | None = None


def unknown_source_metadata(provider: str) -> dict[str, Any]:
    """The metadata recorded for input whose ``provider`` (weather, load-profile) gave none."""
    return {
        "source": "runtime_dependency_or_unknown",
        "note": f"The injected {provider} provider did not expose source metadata.",
    }


def _ensure_weather_horizon_metadata(weather: pd.DataFrame) -> None:
    """Give injected or legacy weather an explicit conservative horizon state."""
    metadata = deepcopy(weather.attrs.get(WEATHER_METADATA_KEY))
    if not isinstance(metadata, dict):
        metadata = unknown_source_metadata("weather")
    metadata["horizon"] = _normalised_horizon_metadata(metadata.get("horizon"))
    weather.attrs[WEATHER_METADATA_KEY] = metadata


def _leap_day_clock(tz: Any, year: int) -> timezone:
    """The fixed UTC offset that ``tz`` keeps in late February of ``year``."""
    noon = pd.Timestamp(year=year, month=2, day=28, hour=12).tz_localize(
        tz, ambiguous=True, nonexistent="shift_forward"
    )
    return timezone(cast(timedelta, noon.utcoffset()))


def restamped_source_labels(
    raw_index: pd.DatetimeIndex, metadata: Mapping[str, Any], target_year: int
) -> tuple[np.ndarray, np.ndarray]:
    """Each raw weather row's label on the simulated calendar and in the weather's own time, in seconds.

    Rows are restamped as PV preparation restamps the weather, including dropped
    or filled leap days. Right-labelled interval means move to their interval
    start first, so a filled 29 February copies the same rows as the PV input.
    The calendar labels then go back to the interval end.
    """
    from breos._planner_forecast import epoch_seconds

    labels = pd.DataFrame({"source_s": epoch_seconds(raw_index)}, index=raw_index)
    labels.attrs[WEATHER_METADATA_KEY] = dict(metadata)
    labels = relabel_right_labeled_interval_means(labels)
    # The shift this call applied, not one a saved file may record from an
    # earlier conversion: a left-labelled file keeps its labels.
    label_shift_s = int(epoch_seconds(raw_index)[0] - epoch_seconds(pd.DatetimeIndex(labels.index))[0])
    restamped = remap_tmy_year(labels, target_year)
    calendar_s = epoch_seconds(pd.DatetimeIndex(restamped.index)) + label_shift_s
    return calendar_s, restamped["source_s"].to_numpy(dtype=np.int64)


def remap_tmy_year(df: pd.DataFrame, target_year: int) -> pd.DataFrame:
    """Remap a TMY DatetimeIndex to target_year.

    A leap target year gets a 29 February copied from 28 February, so a
    non-leap TMY covers the leap year the load profile already covers.

    An index at a fixed UTC offset, such as a PVGIS TMY saved at ``+01:00``,
    is shifted on its own clock, the clock :func:`fill_leap_day` reads. Shifted
    in UTC, its local 1 March 00:00 would land on 29 February of a leap year,
    and the fill would be skipped. A naive index is shifted in UTC.

    An index in a named zone, such as ``Europe/Berlin``, is shifted on the
    fixed offset the zone keeps in late February of the TMY's year (summer
    time in southern DST zones), so its local 29 February is dropped or
    filled as for a fixed-offset index,
    before converting back to the zone. The dominant year is read on the
    zone's own clock, so rows at local New Year move by their local year.
    Every other row keeps its instant shifted by whole years, as in UTC, so
    irradiance stays with the sun. The zone then reads the instants with the
    target year's transitions: the hour its spring change skips has no row,
    and the hour its autumn change repeats has two, as on the App's
    simulation calendar. Differing offset rules between the two years can
    leave a target-year boundary hour missing; the full-year check rejects
    that weather. Remapping cannot correct mislabelled input.
    A shift on the zone's wall clock would instead move
    the hours between the two years' transition dates by an hour against the
    sun.
    """
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex) or len(idx) == 0:
        return df
    was_tz = idx.tz
    own_clock = was_tz is not None and _has_fixed_utc_offset(was_tz)
    source_year: int | None = None
    if own_clock:
        idx_shift = idx
    elif was_tz is not None:
        # On the zone's late-February offset the local 29 February is a whole
        # day, and the shift moves every other instant as a UTC shift would.
        # The year is the zone's own: rows at local New Year can read as the
        # year before on a February offset that differs from January's.
        source_year = dominant_year(idx)
        idx_shift = idx.tz_convert(_leap_day_clock(was_tz, source_year))
    else:
        idx_shift = idx.tz_localize("UTC")
    if source_year is None:
        source_year = dominant_year(idx_shift)
    offset = target_year - source_year
    if offset == 0:
        return fill_leap_day(df)
    remapped = df.copy()
    remapped.index = idx_shift
    remapped = remap_datetime_index_years(remapped, offset)
    # Fill on the clock where the day was dropped, before the target zone's
    # transitions can put a neighbouring day's row on local 29 February.
    remapped = fill_leap_day(remapped)
    if not own_clock:
        new_idx = cast(pd.DatetimeIndex, remapped.index)
        new_idx = new_idx.tz_convert(was_tz) if was_tz is not None else new_idx.tz_localize(None)
        remapped.index = new_idx
    return remapped


def _weather_source_label(weather: pd.DataFrame) -> str:
    """Name the weather's origin for an error message: its file, else its source."""
    metadata = weather.attrs.get(WEATHER_METADATA_KEY)
    if isinstance(metadata, dict):
        if metadata.get("path"):
            return str(metadata["path"])
        if metadata.get("source") and metadata["source"] != "runtime_dependency_or_unknown":
            return str(metadata["source"])
    return "the injected weather provider"


def _year_coverage_by_clock(
    index: pd.DatetimeIndex, year: int, step: pd.Timedelta, timezone: str
) -> list[tuple[Any, pd.Timedelta, pd.Timedelta, pd.Timedelta, pd.Timestamp, pd.Timestamp]]:
    """How far ``index`` is from covering ``year`` on each clock it may be read on.

    The clocks are the index's own, UTC and the location's ``timezone``, in
    that order. Each entry is ``(clock, difference, leading, trailing,
    year_start, year_end)``; the year is covered on a clock whose
    ``difference`` is under one ``step``.
    """
    first, last = index.min(), index.max()
    coverage = []
    clocks = {str(clock): clock for clock in (index.tz, "UTC", timezone)}
    for clock in clocks.values():
        # Start each civil year at its first real instant, even if midnight is skipped or repeated.
        year_start = pd.Timestamp(f"{year}-01-01").tz_localize(clock, nonexistent="shift_forward", ambiguous=True)
        year_end = pd.Timestamp(f"{year + 1}-01-01").tz_localize(clock, nonexistent="shift_forward", ambiguous=True)
        leading = first - year_start
        trailing = year_end - (last + step)
        coverage.append((clock, max(abs(leading), abs(trailing)), leading, trailing, year_start, year_end))
    return coverage


def full_year_clock(index: pd.DatetimeIndex, year: int, freq: str, timezone: str) -> Any:
    """The first clock on which ``index`` covers ``year``, as :func:`require_full_year_weather` reads it.

    Returns ``None`` when no clock covers the year.
    """
    step = pd.Timedelta(hours=get_hours_per_step(freq))
    for clock, difference, *_ in _year_coverage_by_clock(index, year, step, timezone):
        if difference < step:
            return clock
    return None


def require_full_year_weather(weather: pd.DataFrame, year: int, freq: str, timezone: str) -> None:
    """Raise unless the weather covers the whole calendar year the App simulates.

    The simulation calendar runs from the first to the last weather row, so
    weather missing its first or last days would quietly simulate a shorter
    year against a full year of economics. A gap in the middle is already an
    error in the PV model. Reject duplicate timestamps and missing or
    surplus rows at either end.

    The year may be read on three clocks: the weather index's own, UTC, and
    the location's ``timezone``. A PVGIS TMY covers one fixed-offset year,
    CSV weather often one UTC year, and local weather one civil year, and all
    three are complete. The weather must cover the year on at least one of
    them, to within one simulation step at each end, so labels offset from
    the hour by less than a step still count.
    """
    index = weather.index
    if not isinstance(index, pd.DatetimeIndex) or index.empty:
        raise ValueError(f"Weather from {_weather_source_label(weather)} has no timestamped rows")
    if not index.is_unique:
        duplicate = index[index.duplicated()][0]
        raise ValueError(f"Weather from {_weather_source_label(weather)} has a duplicate timestamp at {duplicate}")
    step = pd.Timedelta(hours=get_hours_per_step(freq))
    first, last = index.min(), index.max()
    coverage = _year_coverage_by_clock(index, year, step, timezone)
    if any(difference < step for _, difference, *_ in coverage):
        return

    # Report on the clock the weather comes closest to covering.
    _, _, leading, trailing, year_start, year_end = min(coverage, key=lambda item: item[1])
    missing = []
    if leading >= step:
        missing.append(
            f"the leading {leading} ({int(leading // step)} steps, {year_start} to "
            f"{first.tz_convert(year_start.tz) - step})"
        )
    if trailing >= step:
        missing.append(
            f"the trailing {trailing} ({int(trailing // step)} steps, "
            f"{last.tz_convert(year_end.tz) + step} to {year_end - step})"
        )
    surplus = []
    if leading <= -step:
        surplus.append(f"{int(-leading // step)} steps before {year_start}")
    if trailing <= -step:
        surplus.append(f"{int(-trailing // step)} steps after the last expected step at {year_end - step}")
    problems = []
    if surplus:
        problems.append(f"it has surplus weather ({' and '.join(surplus)})")
    if missing:
        problems.append(f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} missing")
    advice = (
        "supply weather for the full year, or fill the missing rows explicitly."
        if missing
        else "supply weather for that year only."
    )
    raise ValueError(
        f"Weather from {_weather_source_label(weather)} does not {'match' if surplus else 'cover'} the simulated "
        f"year {year}: after restamping onto {year} it runs from {first} to {last}, so {' and '.join(problems)}. "
        f"The App simulates the whole calendar year of start_date; {advice}"
    )


def _format_utc_offset(seconds: int) -> str:
    """A UTC offset in seconds as ``UTC+5:30``."""
    hours, minutes = divmod(abs(seconds) // 60, 60)
    return f"UTC{'-' if seconds < 0 else '+'}{hours}:{minutes:02d}"


def _whole_hour_offsets(index: pd.DatetimeIndex, timezone: str) -> bool:
    """Whether ``timezone`` is a whole number of hours from UTC at every one of ``index``'s instants."""
    ticks_per_hour = {"s": 3600, "ms": 3_600_000, "us": 3_600_000_000, "ns": 3_600_000_000_000}[index.unit]
    clock = index.tz_convert(timezone).tz_localize(None)
    return not ((clock.asi8 - index.asi8) % ticks_per_hour).any()  # type: ignore[attr-defined]  # pandas-stubs omits asi8


def require_hourly_weather_on_local_hours(weather: pd.DataFrame, freq: str, timezone: str) -> None:
    """Raise when hourly weather cannot share an instant with the location's local hours.

    An hourly run steps on the weather's stamps, and the load profile steps on
    whole local hours of ``timezone``. In a timezone with a fractional-hour
    UTC offset, such as ``Asia/Kolkata`` (UTC+5:30), weather stamped on whole
    UTC hours falls half-way between the local hours, so no load value
    lines up with any weather step. Hourly weather already stamped on the
    local hours is accepted, and timezones with whole-hour offsets are not
    checked. A 15-minute run resamples the weather onto a grid that holds both.
    """
    if get_hours_per_step(freq) != 1.0:
        return
    index = cast(pd.DatetimeIndex, weather.index)
    if _whole_hour_offsets(index, timezone):
        return
    utc = index.tz_convert("UTC").tz_localize(None)
    offsets = np.asarray((index.tz_convert(timezone).tz_localize(None) - utc) // pd.Timedelta(seconds=1), np.int64)
    utc_seconds = np.asarray((utc - pd.Timestamp(0)) // pd.Timedelta(seconds=1), np.int64)
    off_local_hour = (utc_seconds + offsets) % 3600 != 0
    if not (offsets % 3600 != 0).any() or not off_local_hour.any():
        return
    zone_offsets = ", ".join(_format_utc_offset(int(seconds)) for seconds in np.unique(offsets[off_local_hour]))
    utc_minutes = np.unique(utc[off_local_hour].minute)
    stamps = (
        "on whole UTC hours"
        if utc_minutes.tolist() == [0]
        else "at minute " + ", ".join(str(minute) for minute in utc_minutes) + " of each UTC hour"
    )
    raise ValueError(
        f"Hourly weather from {_weather_source_label(weather)} is stamped {stamps}, which cannot be aligned "
        f"with the whole local hours of the load profile in {timezone} ({zone_offsets}). "
        'Set resolution = "15min", or supply hourly weather stamped on the local hours of the timezone.'
    )


def require_period_weather(weather: pd.DataFrame, period: SimulationPeriod, freq: str) -> None:
    """Raise unless the weather has a row at every step of the ``period`` window.

    The window runs from local midnight of ``period.start`` to local midnight
    of ``period.end``, exclusive, on the location's civil calendar. A step
    labelled ``t`` covers ``[t, t + step)``, so the window must hold a whole
    number of steps, its first row must be at its start, and its last row one
    step before its end. Missing leading or trailing rows raise, as a gap in
    the middle does in the PV model.
    """
    index = weather.index
    if not isinstance(index, pd.DatetimeIndex) or index.empty:
        raise ValueError(f"Weather from {_weather_source_label(weather)} has no timestamped rows")
    step = pd.Timedelta(hours=get_hours_per_step(freq))
    start, end = period.start_time, period.end_time
    window = f"the period {period.start.isoformat()} to {period.end.isoformat()} ({start} to {end}, end exclusive)"
    if (end - start) % step:
        raise ValueError(
            f"{window} is not a whole number of {freq!r} steps, so it cannot be simulated at that resolution."
        )
    inside = index[(index >= start) & (index < end)]
    first, last = index.min(), index.max()
    leading = inside[0] - start if len(inside) else end - start
    trailing = end - (inside[-1] + step) if len(inside) else pd.Timedelta(0)
    if leading >= step or trailing >= step:
        missing = []
        if leading >= step:
            missing.append(f"the leading {leading} ({int(leading // step)} steps)")
        if trailing >= step:
            missing.append(f"the trailing {trailing} ({int(trailing // step)} steps)")
        raise ValueError(
            f"Weather from {_weather_source_label(weather)} does not cover {window}: after restamping onto "
            f"{period.start.year} it runs from {first} to {last}, so {' and '.join(missing)} of the window "
            f"{'is' if len(missing) == 1 else 'are'} missing. Supply weather for the whole period, or fill the "
            "missing rows explicitly."
        )
    if leading:
        raise ValueError(
            f"{window} does not start on a step of the weather, whose first row in the window is {inside[0]}. "
            f"The window must start and end on a {freq!r} step."
        )


def cut_to_period(frame: FrameT, period: SimulationPeriod) -> FrameT:
    """The rows of ``frame`` inside the ``period`` window, with its attrs kept."""
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("a 'period' needs timestamped weather and load, to place the window on them")
    cut = frame.loc[(index >= period.start_time) & (index < period.end_time)].copy()
    cut.attrs = deepcopy(frame.attrs)
    return cut


def weather_input_frequency(weather: pd.DataFrame) -> str | None:
    """The step of the weather index as a pandas frequency string, or None."""
    index = cast(pd.DatetimeIndex, weather.index)
    frequency = pd.infer_freq(index[:10]) if len(index) >= 3 else None
    if frequency is None and len(index) >= 2:
        frequency = pd.tseries.frequencies.to_offset(index[1] - index[0]).freqstr
    return frequency


def resample_hourly_weather(
    weather: pd.DataFrame,
    freq: str,
    *,
    latitude: float,
    longitude: float,
    resample: Callable[..., pd.DataFrame],
    irradiance_resampling: str = "auto",
    **resample_kwargs: Any,
) -> pd.DataFrame:
    """Resample hourly weather to 15 minutes for a 15-minute study.

    App, Monte Carlo and the optimizer call this, with ``resample`` normally
    :func:`breos.weather.resample_to_15min`. Weather that is not hourly, or a
    study that is not at 15 minutes, is returned unchanged.

    Raises:
        ValueError: If the weather steps more than one hour apart, at any
            study resolution: the resampler would read such rows as hourly.
            Or if hourly weather for a 15-minute study misses a row: the
            resampler would fill the gap, where an hourly study refuses it.
    """
    if not isinstance(weather.index, pd.DatetimeIndex) or len(weather.index) < 2:
        return weather
    if not weather.index.is_monotonic_increasing:
        weather = weather.sort_index()
    index = weather.index
    ticks = np.diff(index.asi8)  # type: ignore[attr-defined]  # pandas-stubs omits asi8
    if freq != "15min" and ticks[0] > 0 and (ticks == ticks[0]).all() and index[1] - index[0] <= pd.Timedelta(hours=1):
        # Evenly stepped weather for an hourly study, which the checks below return as it is.
        return weather
    gaps = index.to_series().diff().iloc[1:].reset_index(drop=True)
    # The most common interval is the step, so neither a missing row nor one
    # stray extra row changes it.
    positive = gaps[gaps > pd.Timedelta(0)]
    step = pd.Timedelta(cast(pd.Timedelta, positive.value_counts().idxmax())) if len(positive) else None
    if step is not None and step > pd.Timedelta(hours=1):
        raise ValueError(
            f"Weather from {_weather_source_label(weather)} has steps of {step / pd.Timedelta(hours=1):g} "
            "hours; BREOS reads hourly or 15-minute weather. Supply the source's hourly data instead."
        )
    if freq != "15min":
        return weather
    if step == pd.Timedelta(hours=1):
        uneven = np.flatnonzero(gaps.to_numpy() != step.to_timedelta64())
        if uneven.size:
            row = int(uneven[0]) + 1
            if index[row] == index[row - 1]:
                raise ValueError(
                    f"Hourly weather from {_weather_source_label(weather)} repeats the timestamp "
                    f"{index[row]}. Remove the duplicate row before the run."
                )
            raise ValueError(
                f"Hourly weather from {_weather_source_label(weather)} must step evenly: row {row} is "
                f"{index[row]}, {index[row] - index[row - 1]} after the previous row. Fill or remove the "
                "gap before the run; BREOS does not invent missing hours."
            )
        return resample(
            weather,
            latitude=latitude,
            longitude=longitude,
            irradiance_resampling=irradiance_resampling,
            **resample_kwargs,
        )
    return weather


@functools.lru_cache(maxsize=8)
def _altitude(latitude: float, longitude: float) -> float:
    """pvlib's altitude of a site, which it reads from its terrain file each time a ``Location`` has none."""
    return lookup_altitude(latitude, longitude)


def _site_location(resolved: ResolvedAppConfig) -> Location:
    """``Location(lat, lon, tz=timezone)`` of the run's site, at the altitude pvlib gives it."""
    return Location(resolved.lat, resolved.lon, tz=resolved.timezone, altitude=_altitude(resolved.lat, resolved.lon))


# Weather grids are tens of km wide; a file stating coordinates farther than
# this from the configured location is likely for another site.
_WEATHER_DISTANCE_WARN_KM = 50.0


def _weather_coordinates(metadata: Mapping[str, Any]) -> tuple[float, float] | None:
    """The site coordinates a weather file's metadata states, or None.

    Open-Meteo files state ``latitude`` and ``longitude``; a PVGIS fetch states
    them in its API response, and older PVGIS sidecars only in the request URL.
    """
    api = metadata.get("api_metadata")
    inputs = api.get("inputs") if isinstance(api, Mapping) else None
    places = [metadata, inputs.get("location") if isinstance(inputs, Mapping) else None]
    pairs = [(place.get("latitude"), place.get("longitude")) for place in places if isinstance(place, Mapping)]
    request = metadata.get("provider_api_request")
    if isinstance(request, str):
        query = parse_qs(request.partition("?")[2])
        pairs.append((query.get("lat", [None])[0], query.get("lon", [None])[0]))
    for pair in pairs:
        if any(isinstance(value, bool) for value in pair):
            continue
        try:
            latitude, longitude = map(float, pair)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if abs(latitude) <= 90.0 and abs(longitude) <= 360.0:  # also refuses a value that is not finite
            return latitude, longitude
    return None


def warn_if_weather_far_away(weather: pd.DataFrame, latitude: float, longitude: float) -> None:
    """Warn when the weather file states coordinates far from the configured location."""
    stated = _weather_coordinates(weather.attrs.get(WEATHER_METADATA_KEY) or {})
    if stated is None:
        return
    lat1, lon1, lat2, lon2 = map(math.radians, (*stated, latitude, longitude))
    # Great-circle distance by the haversine formula, on a 6371 km sphere.
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    distance = 2 * 6371.0 * math.asin(min(1.0, math.sqrt(h)))
    if distance > _WEATHER_DISTANCE_WARN_KM:
        # 5000 and 12 345, as the documentation writes numbers.
        km = f"{distance:.0f}" if distance < 10000 else f"{distance:,.0f}".replace(",", " ")
        warn_caller(
            f"The weather file's coordinates ({stated[0]:g}, {stated[1]:g}) are {km} km from the configured "
            f"location ({latitude:g}, {longitude:g}). Check location.latitude and location.longitude, or use "
            "weather for this site.",
        )


def load_weather_for_simulation(
    resolved: ResolvedAppConfig,
    freq: str,
    start_year: int,
    deps: AppRuntimeDependencies,
    weather_dir: Path | None = None,
    *,
    horizon_profile: Any = None,
    solar_position: str = DEFAULT_SOLAR_POSITION,
    irradiance_resampling: str = "auto",
    weather_source: str | None = None,
    weather_provider: str = "pvgis",
    weather_year: str | int = "typical",
    period: SimulationPeriod | None = None,
    weather_file: str | None = None,
    irradiance_decomposition: str | None = None,
) -> pd.DataFrame:
    """Load TMY weather, falling back to PVGIS fetch.

    The weather must cover the whole calendar year of ``start_year``, or with
    a ``period`` the whole window, which the returned weather is cut to.

    ``weather_file`` (the App ``weather_file`` key) names the file to read,
    relative to the working directory, and nothing is scanned or fetched. It
    must hold at most one year of weather.

    Otherwise, when ``weather_dir`` is not given, a ``weather/`` directory in the
    current working directory is scanned first: a file matching the
    location preset key takes precedence over the PVGIS fetch. Remove or
    rename the directory (or its files) to force a fresh fetch.

    Several matching TMY files are an error rather than a guess;
    ``weather_source`` (the App ``weather_source`` key) picks one by the
    filename's source part. A requested source with no matching file is also
    an error, so it never silently becomes a PVGIS fetch.

    ``weather_provider = "nasa-power"`` skips the scan and fetches
    ``weather_year`` from NASA POWER.

    ``irradiance_decomposition`` names the pvlib model that estimates DNI and
    DHI for weather with GHI only (see :func:`breos.pv.decomposition.decompose_ghi`).
    It runs on the restamped weather at its own resolution, before the
    15-minute resampler and the terrain horizon, which both need the split
    and validate it.
    """
    weather = None
    weather_path = weather_dir or Path.cwd() / "weather"

    if weather_file is not None:
        weather = read_weather_csv(weather_file)
        _require_one_year_weather(weather)
    elif weather_provider == "nasa-power":
        try:
            weather, _ = fetch_nasa_power_weather(
                resolved.lat, resolved.lon, weather_year, sample_year=start_year, timezone=resolved.timezone
            )
        except OSError as exc:
            raise ConnectionError(_weather_service_error("NASA POWER", exc, "pvgis", weather_year)) from exc
    elif resolved.loc_key and weather_path.is_dir():
        try:
            weather = deps.load_weather(
                location=resolved.loc_key,
                data_type="tmy",
                source=weather_source,
                weather_dir=str(weather_path),
            )
        except AmbiguousWeatherError as exc:
            raise ValueError(
                f"Several cached TMY weather files match location {resolved.loc_key!r} in {weather_path}: "
                f"{', '.join(exc.filenames)}. Set the 'weather_source' config key (CLI: --weather-source) "
                f"to one of: {', '.join(exc.sources)}; or leave one matching file in the directory."
            ) from exc

    if weather is not None:
        warn_if_weather_far_away(weather, resolved.lat, resolved.lon)

    if weather is None and weather_source is not None:
        raise FileNotFoundError(
            f"'weather_source' is {weather_source!r}, but no cached TMY weather file "
            f"{resolved.loc_key}_tmy_<years>_{weather_source}.csv (or .csv.gz) was found in {weather_path}. "
            "Add the file, or unset 'weather_source' to fetch PVGIS weather."
        )

    if weather is None:
        try:
            weather, _ = deps.fetch_tmy_weather_data(
                latitude=resolved.lat,
                longitude=resolved.lon,
                sample_year=start_year,
                timezone=resolved.timezone,
                use_horizon=horizon_profile is None,
            )
        except OSError as exc:  # every error of requests is one
            raise ConnectionError(_weather_service_error("PVGIS", exc, "nasa-power")) from exc

    _ensure_weather_horizon_metadata(weather)
    # Both weather loaders return a DatetimeIndex.
    weather_index = cast(pd.DatetimeIndex, weather.index)
    if weather_index.tz is None:
        warn_if_naive_weather_timestamps(weather_index, weather.attrs.get(WEATHER_METADATA_KEY) or {}, "Local weather")
        weather.index = weather_index.tz_localize("UTC")
    # Right-labelled interval means move to the start of their interval before
    # the year is remapped and its coverage checked, at every resolution: a
    # complete year labelled 01:00 to the next midnight covers the year.
    weather = relabel_right_labeled_interval_means(weather)
    weather = remap_tmy_year(weather, start_year)
    require_hourly_weather_on_local_hours(weather, freq, resolved.timezone)
    if irradiance_decomposition is not None:
        weather = decompose_ghi(
            weather,
            _site_location(resolved),
            irradiance_decomposition,
            solar_position=solar_position,
        )
    # The resampler carries the weather metadata over and adds its own
    # resolution and method fields to it.
    weather = resample_hourly_weather(
        weather,
        freq,
        latitude=resolved.lat,
        longitude=resolved.lon,
        resample=deps.resample_to_15min,
        irradiance_resampling=irradiance_resampling,
    )
    if period is None:
        require_full_year_weather(weather, start_year, freq, resolved.timezone)
    else:
        require_period_weather(weather, period, freq)

    if horizon_profile is not None:
        weather = apply_terrain_horizon_profile(
            weather,
            _site_location(resolved),
            horizon_profile,
            freq=freq,
            solar_position=solar_position,
        )

    if period is not None:
        # Cut after the resampler and the horizon, so each kept row is what
        # a full-year run computes for it.
        weather = cut_to_period(weather, period)
    return weather


def _weather_service_error(service: str, exc: OSError, other: str, weather_year: str | int = "typical") -> str:
    """Say whether ``service`` is down, does not answer or refuses the request, and name the ``other`` provider."""
    import requests

    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is not None and status >= 500:
        problem = f"{service} is down (it answered with error {status})"
    elif isinstance(exc, requests.exceptions.JSONDecodeError):
        problem = f"{service} is down (it did not answer with weather data)"
    elif isinstance(exc, (requests.ConnectionError, requests.Timeout)):
        problem = f"{service} does not answer. It is down, or this computer has no internet access"
    else:
        problem = f"{service} did not supply weather ({type(exc).__name__}: {exc})"
    # PVGIS supplies a typical year only.
    year = "" if weather_year == "typical" else " and remove 'weather_year'"
    return (
        f'{problem}. Try --weather-provider {other} (config: weather_provider = "{other}"){year}, '
        "set 'weather_file' to a weather file, or try again later."
    )


def _require_one_year_weather(weather: pd.DataFrame) -> None:
    """Raise unless a ``weather_file`` holds timestamped weather spanning at most one year.

    The App restamps the weather onto the simulated year, so a multi-year
    file would put several years of weather on one calendar.
    """
    index = weather.index
    if not isinstance(index, pd.DatetimeIndex) or index.empty:
        raise ValueError(f"Weather from {_weather_source_label(weather)} has no timestamped rows")
    if index.max() - index.min() >= pd.Timedelta(days=366):
        raise ValueError(
            f"Weather from {_weather_source_label(weather)} runs from {index.min()} to {index.max()}, more than "
            "one year. 'weather_file' takes one year of weather, such as a TMY; sample multi-year historical "
            "weather with breos.montecarlo."
        )


def arrays_with_module_shading(resolved: ResolvedAppConfig) -> list[dict[str, Any]]:
    """The resolved arrays, each whose strings carry module shading with their mean as its ``shading``."""
    arrays = [dict(arr) for arr in resolved.pv_arrays or []]
    electrical = resolved.electrical
    if electrical is None:
        return arrays
    for index, arr in enumerate(arrays):
        strings = tuple(
            s.module_shading for s in electrical.strings if s.array == index and s.module_shading is not None
        )
        if strings:
            arr["shading"] = ModuleMeanShading(strings)
    return arrays


def build_pv_production_breakdown(
    cfg: dict[str, Any], resolved: ResolvedAppConfig, weather: pd.DataFrame
) -> PVProductionBreakdown:
    """Build PV production with recovery counts retained when inputs are reused."""
    diagnostics = _solver.SolverDiagnostics()
    with _solver.solver_scope(diagnostics=diagnostics, steps=weather.index):
        result = _build_pv_production_breakdown(cfg, resolved, weather)
    return replace(result, solver_diagnostics=diagnostics.result())


def _build_pv_production_breakdown(
    cfg: dict[str, Any], resolved: ResolvedAppConfig, weather: pd.DataFrame
) -> PVProductionBreakdown:
    """Build year-1 system-level PV production and loss-stage details.

    Only an array that sets ``age_years`` starts degraded; later years scale this production.
    """
    location = _site_location(resolved)
    options = configured_pv_model_kwargs(cfg)
    grid = _prepare_solarpos_and_weather(weather, location, cfg["resolution"], options.pop("solar_position"))
    if resolved.pv_arrays:
        models = [
            _configured_array(i, arr, location, options, pv_params=module)
            for i, (arr, module) in enumerate(
                zip(arrays_with_module_shading(resolved), resolved.pv_array_modules, strict=True)
            )
        ]
    else:
        models = [
            _PVArray(
                cfg["n_modules"],
                resolved.pv_params,
                options,
                tracking=resolved.tracking,
                tilt=resolved.tilt,
                azimuth=resolved.azimuth,
                axis_tilt=cfg["axis_tilt"],
                axis_azimuth=resolved.axis_azimuth,
                max_angle=cfg["max_angle"],
                backtrack=cfg["backtrack"],
                cross_axis_tilt=cfg["cross_axis_tilt"],
                dual_axis_max_tilt=cfg["dual_axis_max_tilt"],
                dual_axis_layout=DualAxisLayout.from_mapping(cfg["dual_axis_layout"]),
            )
        ]
    ages = [arr.get("age_years", 0.0) for arr in resolved.pv_arrays or [{}]]
    arrays = []
    for index, (model, age) in enumerate(zip(models, ages, strict=True)):
        with _solver.solver_scope(array=index):
            arrays.append(
                _array_breakdown(
                    grid,
                    model,
                    degradation_rate=cfg["pv_degradation_rate"],
                    age_years=age,
                    loss_overrides=cfg["pv_loss_overrides"],
                    record_inputs=cfg.get("timeseries_pv_stages", False),
                )
            )
    total = _sum_pv_breakdowns(arrays) if len(arrays) > 1 else arrays[0]

    electrical = resolved.electrical
    string_level = electrical is not None and electrical.fidelity == "string"
    cabled = electrical is not None and any(string.has_cable for string in electrical.strings)
    if string_level:
        assert electrical is not None
        energy = string_limited_dc(electrical, arrays, compiled=cfg["execution_backend"] == "numba")
        parallel, shading = energy.parallel_mismatch, energy.shading
        return replace(
            total,
            dc_after_losses=energy.dc,
            mppt_limit_loss=energy.limit_loss,
            dc_wiring_loss=energy.wiring_loss if cabled else None,
            module_operating=None,
            shading_mismatch_loss=None if shading is None else shading.total,
            string_shading_mismatch=None if shading is None else shading.strings,
            parallel_mismatch_loss=None if parallel is None else parallel.total,
            input_parallel_mismatch=None if parallel is None else parallel.inputs,
            dc_voltage=energy.voltage,
            inverter_dc=energy.inverter_dc if len(energy.inverter_dc) > 1 else None,
            inverter_dc_voltage=energy.inverter_voltage if len(energy.inverter_voltage) > 1 else None,
        )
    if cabled:
        assert electrical is not None
        wiring_loss = string_cable_loss(electrical, arrays)
        return replace(
            total,
            dc_after_losses=(total.dc_after_losses - wiring_loss).rename("dc_power_W"),
            dc_wiring_loss=wiring_loss,
            module_operating=None,
        )
    return total


def load_consumption_profile(cfg: dict[str, Any], deps: AppRuntimeDependencies, timezone: str) -> pd.DataFrame:
    """Load and scale the configured demand profile.

    Profile rows describe household behavior at legal clock time, so the
    location timezone pins them to local wall clock; the simulation aligns
    load and PV by UTC instant.
    """
    return deps.load_profile(
        profile_type=cfg["load_profile"],
        annual_consumption_kwh=cfg["annual_consumption_kwh"],
        start_date=cfg["start_date"],
        freq=cfg["resolution"],
        rlp_directory=cfg["rlp_directory"],
        timezone=timezone,
        profile_file=cfg["load_profile_file"],
        profile_column=cfg["load_profile_column"],
        profile_unit=cfg["load_profile_unit"],
    )


def _site_weather(cfg: dict[str, Any], resolved: ResolvedAppConfig, deps: AppRuntimeDependencies) -> pd.DataFrame:
    """The run's weather: a copy of the one loaded last, if the same and inside :func:`reuse_prepared_inputs`."""
    freq, start_year = cfg["resolution"], int(cfg["start_date"][:4])
    settings = {
        name: cfg[name]
        for name in (
            "horizon_profile",
            "solar_position",
            "irradiance_resampling",
            "irradiance_decomposition",
            "weather_source",
            "weather_provider",
            "weather_year",
            "weather_file",
        )
    }
    load = functools.partial(
        load_weather_for_simulation, resolved, freq, start_year, deps, period=resolved.period, **settings
    )
    cache = _WEATHER_CACHE.get()
    if cache is None:
        return load()
    try:
        text = json.dumps(settings, sort_keys=True)
    except (TypeError, ValueError):
        return load()
    key = (
        (resolved.lat, resolved.lon, resolved.timezone, resolved.loc_key, freq, start_year, resolved.period, text),
        (_weather_files_fingerprint(cfg, resolved), Path.cwd(), _download_folder("pvgis-tmy")),
        # Every function that gives or changes weather, but not the load profile's: a community's assets have their own.
        (deps.load_weather, deps.fetch_tmy_weather_data, deps.resample_to_15min),
        (load_weather_for_simulation, read_weather_csv, fetch_nasa_power_weather),
    )
    if cache and cache[0][0] == key:
        for message in cache[0][2]:
            warn_caller(message)
    else:
        with keep_warnings() as messages:
            cache[:] = [(key, deepcopy(load()), messages)]
    return deepcopy(cache[0][1])


# GHI decomposition, terrain shading and every PV array compute the sun
# position: one solar_position = "auto" fallback warning for them all.
@solar_position_warning_scope()
def prepare_simulation_inputs(
    cfg: dict[str, Any], resolved: ResolvedAppConfig, deps: AppRuntimeDependencies
) -> PreparedSimulationInputs:
    """Prepare weather, PV, demand, and temperature inputs for the App pipeline."""
    period = resolved.period
    weather = _site_weather(cfg, resolved, deps)
    pv_breakdown = build_pv_production_breakdown(cfg, resolved, weather)
    dc_system_base = pv_breakdown.dc_after_losses
    # The full-year profile is scaled to annual_consumption_kwh first, so a
    # window gets its share of the year, not the annual total.
    load_data = load_consumption_profile(cfg, deps, timezone=resolved.timezone)
    if period is not None:
        load_data = cut_to_period(load_data, period)
    temperature_series = deps.build_battery_temperature_series(
        cfg["battery_temperature"],
        index=dc_system_base.index,
        weather_df=weather,
        indoor_model=location_indoor_model(cfg["battery_location"], cfg["battery_indoor_model"]),
    )
    return PreparedSimulationInputs(
        weather=weather,
        dc_system_base=dc_system_base,
        pv_breakdown=pv_breakdown,
        load_data=load_data,
        temperature_series=temperature_series,
        inverter_ac_derate=build_inverter_ac_derate(resolved, weather, pd.DatetimeIndex(dc_system_base.index)),
        inverter_curve_row=build_inverter_curve_row(resolved, pv_breakdown),
        inverter_units=build_inverter_units(resolved, weather, pv_breakdown),
    )


class InverterSteps(NamedTuple):
    """The inverter's per-step inputs for one weather year: its AC rating fraction and its curve row, or None."""

    ac_derate: pd.Series | None
    curve_row: pd.Series | None


def build_inverter_curve_row(resolved: ResolvedAppConfig, pv_breakdown: PVProductionBreakdown) -> pd.Series | None:
    """The efficiency curve's row position at each step's operating DC voltage, or None.

    With string-level energy and a curve of several voltage rows, each step
    reads the curve at the inputs' operating voltage, weighted by the power
    each delivers. A step without PV, when only the battery discharges, keeps
    the row of the strings' STC maximum power voltage.
    """
    voltage = pv_breakdown.dc_voltage
    if voltage is None:
        return None
    electrical = resolved.electrical
    conversion = resolved.inverter_conversion
    if electrical is None or conversion is None or len(electrical.inverters) != 1:
        return None
    curve = electrical.inverters[0].efficiency_curve
    if curve is None or curve.voltages_v is None or len(curve.voltages_v) < 2:
        return None
    values = voltage.to_numpy(dtype=float)
    position = np.interp(values, curve.voltages_v, np.arange(len(curve.voltages_v), dtype=float))
    rows = np.where(values > 0, position, conversion.curve_row)
    return pd.Series(rows, index=voltage.index, name="inverter_curve_row")


def build_inverter_ac_derate(
    resolved: ResolvedAppConfig, weather: pd.DataFrame, index: pd.DatetimeIndex
) -> pd.Series | None:
    """The inverter's AC rating per step as a fraction of its nameplate, or None without temperature derating.

    The ambient is ``electrical_environment.inverter_ambient_temp_c`` when
    stated, for an inverter indoors, and otherwise the weather's air
    temperature, for one outdoors.
    """
    electrical = resolved.electrical
    if electrical is None or len(electrical.inverters) != 1:
        return None
    derating = electrical.inverters[0].temperature_derating
    if derating is None:
        return None
    ambient = build_battery_temperature_series(
        electrical.environment.inverter_ambient_temp_c,
        index=pd.DatetimeIndex(index),
        weather_df=weather,
        indoor_model={"enabled": False},
    )
    return pd.Series(ac_derate(derating, ambient.to_numpy(dtype=float)), index=index, name="inverter_ac_derate")


def build_inverter_units(
    resolved: ResolvedAppConfig, weather: pd.DataFrame, pv_breakdown: PVProductionBreakdown
) -> InverterUnits | None:
    """Each inverter's share of the DC and its own conversion, with string-level energy and several inverters.

    None otherwise. Each inverter converts with its own nameplate, its
    ``inverter_efficiency`` (the App's ``inverter_efficiency`` when unset),
    its efficiency curve read at its own inputs' operating voltage, its
    temperature derating, its own AC cable and its night draw. ``[ac_cable]``
    is the run the inverters share (ADR 0007 D10).
    """
    electrical = resolved.electrical
    if electrical is None or len(electrical.inverters) < 2 or pv_breakdown.inverter_dc is None:
        return None
    assert pv_breakdown.inverter_dc_voltage is not None
    index = pd.DatetimeIndex(pv_breakdown.dc_after_losses.index)
    total = pv_breakdown.dc_after_losses.to_numpy(dtype=float)
    modules = resolved.pv_array_modules or (resolved.pv_params,)
    ambient = None
    conversions, shares, derates, rows = [], {}, {}, {}
    for number, inverter in enumerate(electrical.inverters):
        own = None if inverter.ac_cable is None else AcCable(**dict(inverter.ac_cable))
        curve = inverter.efficiency_curve
        voltage = None
        if curve is not None:
            weighted = [
                (s.modules * s.parallel * modules[s.array].Mpp, s.modules * modules[s.array].Vmp)
                for s in electrical.strings
                if s.inverter == number and s.array < len(modules)
            ]
            power = sum(p for p, _ in weighted)
            voltage = sum(p * v for p, v in weighted) / power if power > 0 else None
        conversion = InverterConversion.build(
            curve, voltage_v=voltage, ac_cable=own, night_consumption_w=inverter.night_consumption_w
        )
        conversions.append(conversion)
        dc = pv_breakdown.inverter_dc[number].to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            shares[number] = np.where(total > 0, dc / total, 0.0)
        derates[number] = np.ones(len(index))
        if inverter.temperature_derating is not None:
            if ambient is None:
                ambient = build_battery_temperature_series(
                    electrical.environment.inverter_ambient_temp_c,
                    index=index,
                    weather_df=weather,
                    indoor_model={"enabled": False},
                ).to_numpy(dtype=float)
            derates[number] = ac_derate(inverter.temperature_derating, ambient)
        rows[number] = np.full(len(index), conversion.curve_row)
        if curve is not None and curve.voltages_v is not None and len(curve.voltages_v) > 1:
            values = pv_breakdown.inverter_dc_voltage[number].to_numpy(dtype=float)
            position = np.interp(values, curve.voltages_v, np.arange(len(curve.voltages_v), dtype=float))
            rows[number] = np.where(values > 0, position, conversion.curve_row)
    return InverterUnits(
        ac_capacity_w=tuple(float(i.nominal_power_w) for i in electrical.inverters),
        # Unstated efficiencies stay None: the run's inverter_efficiency is not part of
        # the prepared inputs' cache key, so the dispatch supplies it.
        efficiency=tuple(
            None if i.inverter_efficiency is None else float(i.inverter_efficiency) for i in electrical.inverters
        ),
        conversions=tuple(conversions),
        shares=pd.DataFrame(shares, index=index),
        ac_derate=pd.DataFrame(derates, index=index),
        curve_rows=pd.DataFrame(rows, index=index),
        feeder_cable_k_per_w=0.0 if resolved.ac_cable is None else resolved.ac_cable.loss_coefficient_per_w,
    )


def prepare_planner_forecast(
    cfg: dict[str, Any],
    resolved: ResolvedAppConfig,
    deps: AppRuntimeDependencies,
    inputs: PreparedSimulationInputs,
    index: pd.DatetimeIndex,
) -> Any:
    """The ``daily_persistence`` planner's forecast (ADR 0002 A20), or None under persistence.

    ``index`` is the simulation calendar the tariff was resolved on. Under
    ``forecast = "weather"`` each forecast weather file runs through the
    run's own weather preparation and PV model and is aligned onto that
    calendar as the true PV is; under ``"perfect"`` the run's own aligned
    PV, load and temperature are the forecast.
    """
    from breos._planner_forecast import (
        LeadTiming,
        PlannerForecast,
        epoch_seconds,
        resampling_reach_seconds,
        source_times,
    )
    from breos.battery import align_simulation_inputs
    from breos.weather import read_weather_csv

    spec = resolved.smart_charging
    if spec is None or spec.forecast in (None, "persistence"):
        return None
    freq = cfg["resolution"]
    step_s = int(pd.Timedelta(get_hours_per_step(freq), unit="h").total_seconds())

    def aligned(pv_dc: pd.Series) -> Any:
        out = align_simulation_inputs(pv_dc, inputs.load_data, inputs.temperature_series, freq=freq)
        if not out.index.equals(index):
            raise ValueError("The planner forecast's calendar differs from the simulation calendar")
        return out

    epoch = epoch_seconds(index)
    rate = float(cfg["pv_degradation_rate"])
    if spec.forecast == "perfect":
        truth = aligned(inputs.dc_system_base)
        return PlannerForecast(
            "perfect",
            epoch,
            step_s,
            pv_degradation_rate=rate,
            true_pv_dc_w=np.asarray(truth.pv_dc_w, dtype=np.float64),
            true_load_w=np.asarray(truth.load_w, dtype=np.float64),
            true_temperature_c=np.asarray(truth.temperature_c, dtype=np.float64),
        )
    start_year = int(cfg["start_date"][:4])
    leads: list[np.ndarray] = []
    files: list[dict[str, Any]] = []
    source_year: int | None = None
    resampling_reach = resampling_reach_seconds(freq)
    timings = []
    for path in spec.forecast_weather_files:
        raw = read_weather_csv(path)
        if raw.empty:
            raise ValueError(f"Weather from {path} has no timestamped rows")
        years = pd.Series(pd.DatetimeIndex(raw.index).year)
        year = int(years.mode().iloc[0])
        if source_year is None:
            source_year = year
        elif year != source_year:
            raise ValueError(
                f"smart_charging.forecast_weather_files hold different years ({source_year} and {year} in {path}): "
                "every lead file must cover the same weather year"
            )
        weather = load_weather_for_simulation(
            resolved,
            freq,
            start_year,
            deps,
            horizon_profile=cfg["horizon_profile"],
            solar_position=cfg["solar_position"],
            irradiance_resampling=cfg["irradiance_resampling"],
            irradiance_decomposition=cfg["irradiance_decomposition"],
            period=resolved.period,
            weather_file=path,
        )
        leads.append(np.asarray(aligned(build_pv_production_breakdown(cfg, resolved, weather).dc_after_losses).pv_dc_w))
        metadata = weather.attrs.get(WEATHER_METADATA_KEY, {})
        raw_index = pd.DatetimeIndex(raw.index)
        if raw_index.tz is None:
            raw_index = raw_index.tz_localize("UTC")
        reach = resampling_reach
        if cfg["irradiance_decomposition"] in ("dirint", "dirindex") and needs_decomposition(raw):
            interval = weather_step(raw_index)
            if interval is not None:
                reach += int(interval.total_seconds())
        # Each lead can use a different split.
        calendar_s, source_s = restamped_source_labels(raw_index, weather_metadata(raw), start_year)
        support, decision = source_times(
            calendar_s,
            source_s,
            epoch,
            step_s,
            reach,
        )
        timings.append(LeadTiming(reach, support, decision))
        record = {"lead_day": len(files) + 1, "path": metadata.get("path"), "sha256": metadata.get("sha256")}
        if reach > resampling_reach:
            record["decomposition_reach_hours"] = (reach - resampling_reach) / 3600
        files.append(record)
    assert spec.forecast_publication_delay_hours is not None
    return PlannerForecast(
        "weather",
        epoch,
        step_s,
        pv_degradation_rate=rate,
        timing_by_lead=tuple(timings),
        pv_dc_by_lead_w=np.vstack(leads),
        publication_delay_s=int(round(spec.forecast_publication_delay_hours * 3600)),
        resampling_reach_s=resampling_reach,
        files=tuple(files),
    )


# Config keys that do not reach prepare_simulation_inputs; see
# AppConfigField.affects_inputs. A key not listed here is part of the cache key.
INPUT_INDEPENDENT_KEYS: frozenset[str] = frozenset(
    key for key, field in APP_CONFIG_FIELDS.items() if not field.affects_inputs
)

# The block's one cached preparation, by input key, weather contents, dependencies and preparation.
_PREPARED_INPUTS_CACHE: ContextVar[dict[tuple[Any, ...], PreparedSimulationInputs] | None] = ContextVar(
    "breos_prepared_inputs_cache", default=None
)
# The block's last loaded weather, after its key; the list is empty before the first one.
# The key, the weather and the warnings its loading gave.
_WEATHER_CACHE: ContextVar[list[tuple[tuple[Any, ...], pd.DataFrame, list[str]]] | None] = ContextVar(
    "breos_weather_cache", default=None
)


@contextmanager
def reuse_prepared_inputs() -> Iterator[None]:
    """Reuse prepared inputs across the App runs inside the block.

    ``breos sweep`` runs many Apps that often differ only in keys the input
    stage never reads, such as a tariff or a battery size. Inside this block,
    :func:`prepare_simulation_inputs_cached` prepares weather, PV, load and
    battery temperature once and hands each run with the same input
    configuration its own deep copy. Runs that differ in the PV system only
    share their weather. It holds one preparation and one weather, the latest,
    so memory stays at one run's inputs however many configurations the
    block sees; run the Apps grouped by :func:`input_configuration_key` to
    reuse each preparation fully. The cache lives only for the block. A
    weather file, or its metadata sidecar, changed between two runs is read
    again; other files are read once per preparation, so a load profile
    changed meanwhile is not re-read. Fetched weather is fetched once too, and
    its ``retrieval`` record is then that of the one fetch. Runs that
    share only their weather each give the warnings of its loading. Another
    warning of the input stage appears only for the run that prepared the
    inputs, except the
    ``solar_position = "auto"`` fallback warning, which every run gives.
    """
    token, weather_token = _PREPARED_INPUTS_CACHE.set({}), _WEATHER_CACHE.set([])
    try:
        yield
    finally:
        _WEATHER_CACHE.reset(weather_token)
        _PREPARED_INPUTS_CACHE.reset(token)


def config_cache_key(
    cfg: dict[str, Any], independent_keys: frozenset[str], *, module_catalogue: str | None = None
) -> str | None:
    """A resolved config without ``independent_keys``, as canonical JSON, with the parameters of its modules.

    A module is named by its catalogue key, and a registered module's
    parameters can change under the same name, so the key carries them.
    None when a value is not plain JSON data (an in-memory frame or series),
    which the key could not represent faithfully; that run is not cached.
    """
    relevant = {key: value for key, value in cfg.items() if key not in independent_keys}
    try:
        modules = _module_parameters(cfg) if module_catalogue is None else module_catalogue
        return json.dumps([relevant, modules], sort_keys=True)
    except (TypeError, ValueError):
        return None


def _module_parameters(cfg: dict[str, Any]) -> list[Any]:
    """The parameters of each module the config names, by name, as plain JSON values."""
    default = cfg.get("pv_module") or default_module_key()
    arrays = [arr for arr in cfg.get("pv_arrays") or [] if isinstance(arr, dict)]
    names = {default} | {arr.get("module", default) for arr in arrays}
    out = []
    for name in sorted(n for n in names if isinstance(n, str)):
        try:
            module = get_module(name)
        except (KeyError, ValueError):
            continue
        out.append([name, json.loads(json.dumps(asdict(module), default=str))])
    return out


def _input_cache_key(cfg: dict[str, Any], resolved: ResolvedAppConfig | None = None) -> str | None:
    """The resolved config without the input-independent keys, as canonical JSON, or None.

    Preparation uses the catalogue captured when the App was resolved.
    """
    return config_cache_key(
        cfg, INPUT_INDEPENDENT_KEYS, module_catalogue=resolved.module_catalogue if resolved is not None else None
    )


def input_configuration_key(config: dict[str, Any]) -> str | None:
    """The input configuration a raw App config resolves to, or None if it cannot be cached.

    Two configs with the same key get the same prepared inputs.
    """
    resolved = resolve_app_config(config)
    return _input_cache_key(resolved.cfg, resolved)


def _weather_files_fingerprint(cfg: dict[str, Any], resolved: ResolvedAppConfig) -> tuple[tuple[str, ...], ...]:
    """The weather files a preparation may read, each with its digest and its metadata sidecar's.

    The sidecar carries the weather's timing, which decides where
    ``solar_position = "auto"`` puts the sun, and it is bound to the CSV's
    digest, so both are part of what the inputs depend on. The files are the
    ``weather_file``, or else the cached TMY files in ``weather/`` that
    :func:`load_weather_for_simulation` would choose from. A weather fetch
    reads no file and adds nothing.
    """
    if cfg["weather_file"] is not None:
        paths = [Path(cfg["weather_file"])]
    elif cfg["weather_provider"] == "nasa-power":
        paths = []
    else:
        directory = Path.cwd() / "weather"
        paths = []
        if resolved.loc_key and directory.is_dir():
            for path in sorted(directory.iterdir()):
                parsed = parse_weather_filename(path.name)
                if (
                    parsed is not None
                    and parsed["location"] == resolved.loc_key
                    and parsed["type"] == "tmy"
                    and cfg["weather_source"] in (None, parsed["source"])
                ):
                    paths.append(path)
    fingerprint = []
    for path in paths:
        sidecar = _weather_metadata_sidecar_path(path)
        fingerprint.append(
            (
                # The metadata name the file as it was chosen, which may be a link.
                str(path),
                str(path.resolve()),
                _file_sha256(path) if path.is_file() else "",
                _file_sha256(sidecar) if sidecar.is_file() else "",
            )
        )
    return tuple(fingerprint)


def prepare_simulation_inputs_cached(
    cfg: dict[str, Any],
    resolved: ResolvedAppConfig,
    deps: AppRuntimeDependencies,
) -> PreparedSimulationInputs:
    """:func:`prepare_simulation_inputs`, reused inside :func:`reuse_prepared_inputs`.

    ``resolved`` is derived from ``cfg`` alone, so the resolved config
    without :data:`INPUT_INDEPENDENT_KEYS`, with the runtime dependencies,
    identifies the inputs. Outside the block this prepares afresh, as before.
    """
    cache = _PREPARED_INPUTS_CACHE.get()
    key = _input_cache_key(cfg, resolved) if cache is not None else None
    if cache is None or key is None:
        return prepare_simulation_inputs(cfg, resolved, deps)
    entry = (key, _weather_files_fingerprint(cfg, resolved), deps, prepare_simulation_inputs)
    try:
        hit = entry in cache
    except TypeError:
        # A replaced dependency that cannot be hashed; prepare afresh.
        return prepare_simulation_inputs(cfg, resolved, deps)
    if not hit:
        cache.clear()
        # Copy the provider frame too, so later mutations cannot change cached metadata.
        cache[entry] = deepcopy(prepare_simulation_inputs(cfg, resolved, deps))
    # A copy per run, so nothing a run does to its inputs reaches the next.
    return deepcopy(cache[entry])

"""
Utility functions for breos library.
"""

import calendar
import re
import sys
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import cast

import numpy as np
import pandas as pd

from breos._version import package_version as package_version

_SAFE_SLUG_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


def safe_path_slug(name: str) -> str:
    """Validate *name* as a safe filename component and return it lower-cased.

    Input is lower-cased, then validated: allowed characters are ASCII letters,
    digits, ``_``, ``-``. The result must start with an alphanumeric character
    and be at most 64 characters. Anything else (path separators, ``..``, NUL
    bytes, spaces, dots) is rejected so the value cannot be used to escape an
    intended output directory when interpolated into a filename.
    """
    if not isinstance(name, str):
        raise TypeError(f"safe_path_slug: expected str, got {type(name).__name__}")
    lowered = name.lower()
    if not _SAFE_SLUG_RE.fullmatch(lowered):
        raise ValueError(
            f"Cannot use {name!r} as a filename component "
            "(allowed: a-z, 0-9, _, -; must start alphanumeric; max 64 chars)"
        )
    return lowered


def _has_fixed_utc_offset(tz) -> bool:
    """Return whether *tz* can never have an offset transition.

    A whole-year shift preserves wall-clock time, so under a zone with DST it
    can land on a nonexistent or ambiguous local time. Fixed-offset zones and
    UTC have no transitions in any year and are always safe to shift in bulk.
    """
    if tz is None:
        return True
    # A tzinfo can answer utcoffset(None) only when its offset never changes:
    # datetime.timezone, ZoneInfo("UTC") and ZoneInfo("Etc/GMT+1") do, and a
    # zone with transitions returns None.
    return tz.utcoffset(None) is not None


def _remap_years_vectorized(index: "pd.DatetimeIndex", year_offset: int):
    """Shift whole years without a Python-level pass over the index.

    Returns ``(keep_mask, new_index)``, or ``None`` when the index is under a
    zone that can have transitions, in which case the caller falls back to the
    element-wise path. That fallback is the authority: this is an optimisation
    for the tz-naive and fixed-offset indices the simulation actually uses,
    where it is exact rather than merely equivalent.

    The Feb. 29 entries are dropped *before* the shift, so the year offset can
    never clamp a date onto Feb. 28 and create the duplicate labels the
    element-wise path exists to avoid.
    """
    if not _has_fixed_utc_offset(index.tz):
        return None

    month = index.month.to_numpy()
    day = index.day.to_numpy()
    is_feb29 = (month == 2) & (day == 29)
    if is_feb29.any():
        target = index.year.to_numpy() + year_offset
        # Same rule as calendar.isleap, evaluated over the whole index at once.
        target_is_leap = (target % 4 == 0) & ((target % 100 != 0) | (target % 400 == 0))
        keep = ~(is_feb29 & ~target_is_leap)
    else:
        keep = np.ones(len(index), dtype=bool)

    kept = index if keep.all() else index[keep]
    return keep, kept + pd.DateOffset(years=year_offset)


def dominant_year(index: pd.DatetimeIndex) -> int:
    """The calendar year most of ``index``'s labels fall in, read on its own clock."""
    if len(index) and index.is_monotonic_increasing and index[0].year == index[-1].year:
        return int(index[0].year)
    return int(cast(int, index.year.value_counts().idxmax()))


def remap_datetime_index_years(obj, year_offset: int):
    """Shift a DatetimeIndex-bearing object by whole years without Feb. 29 crashes.

    Feb. 29 entries whose target year is not a leap year are dropped. That avoids
    both ``Timestamp.replace`` failures and duplicate Feb. 28 labels that would
    later make ``reindex`` fail. An index in a zone with clock changes can get
    duplicate labels too, as the changes fall on other dates; that is refused.
    """
    if year_offset == 0:
        return obj

    index = obj if isinstance(obj, pd.DatetimeIndex) else getattr(obj, "index", None)
    if not isinstance(index, pd.DatetimeIndex):
        return obj

    fast = _remap_years_vectorized(index, year_offset)
    if fast is not None:
        keep, new_index = fast
    else:
        keep = np.ones(len(index), dtype=bool)
        remapped = []
        for pos, ts in enumerate(index):
            target_year = ts.year + year_offset
            if ts.month == 2 and ts.day == 29 and not calendar.isleap(target_year):
                keep[pos] = False
                continue
            remapped.append(ts.replace(year=target_year))
        new_index = pd.DatetimeIndex(remapped)
        if new_index.has_duplicates and not index.has_duplicates:
            raise ValueError(
                f"The clock changes of {index.tz} fall on other dates in the new year; convert to UTC first"
            )

    if isinstance(obj, pd.DatetimeIndex):
        return new_index

    out = obj.iloc[keep].copy()
    out.index = new_index
    return out


def repeat_across_year_edges(annual: pd.Series, calendar_index: pd.DatetimeIndex) -> pd.Series:
    """Extend an annual series by one year on each side ``calendar_index`` needs.

    A load profile covers one civil year in its own timezone, while weather
    read from UTC covers one UTC year. East of UTC the last simulated hours
    fall in the next civil year; west of UTC the first ones fall in the
    previous year. Those steps take the value one year earlier or later,
    which is the same instant of a repeating annual series. The original
    values always win, so a gap inside the data is not covered and still
    fails validation. Both indexes are on one clock, UTC when they have a zone.
    """
    if annual.empty:
        return annual
    parts = [annual]
    if calendar_index[0] < annual.index[0]:
        parts.append(remap_datetime_index_years(annual, -1))
    if calendar_index[-1] > annual.index[-1]:
        parts.append(remap_datetime_index_years(annual, 1))
    if len(parts) == 1:
        return annual
    combined = pd.concat(parts)
    return combined[~combined.index.duplicated(keep="first")].sort_index()


_TICKS_PER_SECOND = {
    "s": 1.0,
    "ms": 1_000.0,
    "us": 1_000_000.0,
    "ns": 1_000_000_000.0,
}


def _datetime_index_ticks(time_index: "pd.DatetimeIndex") -> "tuple[np.ndarray, float]":
    """Return integer timestamps and their scale without changing resolution."""
    try:
        ticks_per_second = _TICKS_PER_SECOND[time_index.unit]
    except KeyError as exc:
        raise ValueError(f"Unsupported DatetimeIndex resolution: {time_index.unit}") from exc
    return time_index.asi8, ticks_per_second  # type: ignore[attr-defined]  # pandas-stubs omits asi8


def _datetime_index_seconds(time_index: "pd.DatetimeIndex") -> np.ndarray:
    """Return Unix-epoch seconds as floats, whatever the index resolution.

    pandas 2 builds nanosecond indexes and pandas 3 defaults to microseconds,
    so the raw integers cannot be divided by one fixed constant. The whole
    seconds are split off in integer arithmetic first, because a nanosecond
    count near the present exceeds float64's exact-integer range.
    """
    ticks, ticks_per_second = _datetime_index_ticks(time_index)
    whole_seconds, remainder = np.divmod(ticks, int(ticks_per_second))
    return whole_seconds.astype(float) + remainder / ticks_per_second


def local_datetime_index(values) -> "pd.DatetimeIndex":
    """Parse a result ``Datetime`` column on its own local calendar.

    Month, year and day groups must follow the wall clock of the result
    frame. A conversion to UTC moves every boundary by the UTC offset, so a
    Berlin year starts with a one-hour stub of the previous December.

    Datetime values keep their zone. Text with one UTC offset (a CSV of a
    fixed-offset run) parses to that offset. Text with more than one offset
    (a CSV of an IANA-zone run across DST) has no single zone to parse to, so
    each value keeps its own wall-clock time, which is the civil time the
    offset recorded.
    """
    if pd.api.types.is_datetime64_any_dtype(values):
        return pd.DatetimeIndex(values)
    try:
        return pd.DatetimeIndex(pd.to_datetime(values))
    except ValueError:
        return pd.DatetimeIndex([pd.Timestamp(value).tz_localize(None) for value in values])


# Time-step spellings BREOS accepts, mapped to the canonical pandas 3 string.
# Only spellings that pandas 3 itself parses are listed, so a value accepted
# here cannot fail later in ``pd.date_range``. The pandas 2 aliases ``"H"``,
# ``"1H"``, ``"15T"`` and ``"15m"`` are rejected: pandas 3 no longer parses
# the first three, and ``"m"`` is not a minute alias.
_FREQUENCY_SPELLINGS = {
    "h": "h",
    "1h": "h",
    "15min": "15min",
}
_HOURS_PER_STEP = {"h": 1.0, "15min": 0.25}


def normalise_frequency(freq: str) -> str:
    """
    Return the canonical time-step string for a supported frequency.

    BREOS simulates at two resolutions: hourly (``"h"``) and 15-minute
    (``"15min"``). ``"1h"`` is also accepted and returns ``"h"``.

    Args:
        freq: Frequency string.

    Returns:
        ``"h"`` or ``"15min"``.

    Raises:
        ValueError: If ``freq`` is any other value, including the pandas 2
            aliases ``"H"``, ``"1H"``, ``"15T"`` and ``"15m"``.
    """
    canonical = _FREQUENCY_SPELLINGS.get(freq) if isinstance(freq, str) else None
    if canonical is None:
        accepted = ", ".join(repr(spelling) for spelling in _FREQUENCY_SPELLINGS)
        raise ValueError(
            f"Unsupported frequency: {freq!r}. Use 'h' for hourly or '15min' for 15-minute steps "
            f"(accepted spellings: {accepted})."
        )
    return canonical


def get_hours_per_step(freq: str) -> float:
    """
    Get the number of hours per timestep based on frequency.

    Args:
        freq: Frequency string ('h' for hourly, '15min' for 15-minute); see
            :func:`normalise_frequency` for the accepted spellings.

    Returns:
        Hours per timestep (1.0 for hourly, 0.25 for 15-min)

    Raises:
        ValueError: If freq is not recognized
    """
    return _HOURS_PER_STEP[normalise_frequency(freq)]


# Irradiance column names BREOS recognises, per component, in order of
# preference: pvlib/PVGIS names first, then the Open-Meteo and long-form
# names. Matching is case-insensitive, so ``GHI`` is ``ghi``.
IRRADIANCE_COLUMN_ALIASES = {
    "ghi": ("ghi", "shortwave_radiation", "global_horizontal_irradiance"),
    "dni": ("dni", "direct_normal_irradiance"),
    "dhi": ("dhi", "diffuse_radiation", "diffuse_horizontal_irradiance"),
}


def irradiance_component(column: object) -> str | None:
    """Return ``"ghi"``, ``"dni"`` or ``"dhi"`` for a recognised column name, else None."""
    name = str(column).lower()
    for component, aliases in IRRADIANCE_COLUMN_ALIASES.items():
        if name in aliases:
            return component
    return None


def find_irradiance_column(columns, component: str) -> str | None:
    """Return the column holding ``component``, preferring the earlier aliases.

    An exact-case match wins over a case-insensitive one, so a frame with both
    ``ghi`` and ``GHI`` resolves to ``ghi``.
    """
    columns = list(columns)
    for alias in IRRADIANCE_COLUMN_ALIASES[component]:
        if alias in columns:
            return alias
        for column in columns:
            if str(column).lower() == alias:
                return column
    return None


def ghi_only_hint(columns) -> str:
    """The sentence a missing-irradiance error appends for weather with GHI alone, else ``""``.

    Weather that holds GHI but neither DNI nor DHI can be run by estimating
    the split (:func:`breos.pv.decomposition.decompose_ghi`); the hint names
    the config key that does it.
    """
    columns = list(columns)
    if find_irradiance_column(columns, "ghi") is None:
        return ""
    if find_irradiance_column(columns, "dni") is not None or find_irradiance_column(columns, "dhi") is not None:
        return ""
    return (
        ". The weather has GHI only: set 'irradiance_decomposition' ([simulation].irradiance_decomposition "
        "for the optimizer), or call breos.decompose_ghi, to estimate DNI and DHI from it"
    )


# Air-temperature and wind-speed column names, in order of preference: pvlib
# (PVGIS TMY), Open-Meteo, then generic spellings. Matched exactly.
MET_COLUMN_ALIASES = {
    "temp_air": ("temp_air", "temperature_2m", "temp", "air_temperature"),
    "wind_speed": ("wind_speed", "wind_speed_10m", "ws", "WS10m"),
}


def find_met_column(columns, quantity: str) -> str | None:
    """Return the column holding ``quantity`` (``"temp_air"`` or ``"wind_speed"``), preferring the earlier aliases."""
    return next((alias for alias in MET_COLUMN_ALIASES[quantity] if alias in columns), None)


_KEPT_WARNINGS: ContextVar[list[str] | None] = ContextVar("breos_kept_warnings", default=None)


@contextmanager
def keep_warnings() -> Iterator[list[str]]:
    """The messages :func:`warn_caller` gives in the block, for work that is reused to give again."""
    messages: list[str] = []
    token = _KEPT_WARNINGS.set(messages)
    try:
        yield messages
    finally:
        _KEPT_WARNINGS.reset(token)


def warn_caller(message: str) -> None:
    """A ``UserWarning`` at the first caller outside BREOS.

    One mistake found on several paths of a run then has one origin, and
    Python's default filter shows it once. The command line counts as outside.
    """
    kept = _KEPT_WARNINGS.get()
    if kept is not None:
        kept.append(message)
    level = 1
    frame = sys._getframe(1)

    def inside(name: str) -> bool:
        # Decorated BREOS functions run through the two standard modules.
        return name.split(".")[0] in ("breos", "contextlib", "functools") and name != "breos.cli"

    while frame.f_back is not None and inside(str(frame.f_globals.get("__name__", ""))):
        frame = frame.f_back
        level += 1
    warnings.warn(message, UserWarning, stacklevel=level + 1)


def net_grid_exchange_w(results_df: pd.DataFrame) -> np.ndarray:
    """The power (W) through the meter at each step: import above zero, export below it."""
    exported = sum(
        results_df[column].to_numpy(dtype=float)
        for column in ("PV_AC_Export", "Battery_AC_Export", "Vehicle_AC_Export")
        if column in results_df
    )
    return results_df["Import_From_Grid"].to_numpy(dtype=float) - exported

"""
Load profile management module.

This module handles residential and commercial load profiles,
including loading from CSV files, scaling to annual consumption,
and resampling between hourly and 15-minute intervals.
"""

import calendar
import datetime as dt
import functools
import hashlib
import math
import os
import re
from contextlib import nullcontext
from dataclasses import dataclass
from importlib.resources import as_file
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, cast

import numpy as np
import pandas as pd

from breos._timestamps import TimestampFormatError, iso_timestamp_text
from breos.holidays import _PORTUGAL_CALENDAR_FIRST_YEAR, _portugal_national_holidays
from breos.resources import rlp_resource
from breos.utils import _datetime_index_seconds, get_hours_per_step, normalise_frequency

LOAD_COLUMN = "Electrical Consumption [W]"

# Units a profile CSV can declare. W and kW are the mean power over each row's
# interval; Wh and kWh are the energy delivered in it.
PROFILE_UNITS = ("W", "kW", "Wh", "kWh")
_UNIT_TO_W = {"W": 1.0, "kW": 1000.0}
_ENERGY_UNIT_TO_WH = {"Wh": 1.0, "kWh": 1000.0}

CUSTOM_PROFILE = "custom"
LOAD_PROFILE_METADATA_KEY = "breos_load_profile"


@dataclass(frozen=True)
class ProfileSpec:
    """One load-profile family: where its CSV comes from and how to read it.

    ``files`` maps a native resolution (``"h"`` or ``"15min"``) to a filename
    pattern in ``rlp_directory``. For a bundled profile the pattern is also the
    packaged filename. The year belongs to the file, so external patterns
    leave it as ``*``. ``columns`` lists the accepted ``(column, unit)``
    pairs, tried in order; when it is empty the file must have exactly one
    value column, in ``unit``.
    """

    key: str
    name: str
    files: Mapping[str, str]
    columns: tuple[tuple[str, str], ...] = ()
    unit: str = "W"
    bundled: bool = False


def _eredes(key: str, variant: str) -> ProfileSpec:
    return ProfileSpec(
        key=key,
        name=f"E-REDES BTN {variant}",
        files={"h": "EREDES_*_BTN_1000kwh_hourly.csv", "15min": "EREDES_*_BTN_1000kwh_15min.csv"},
        columns=((f"BTN {variant} - Wh", "Wh"),),
    )


PROFILES: dict[str, ProfileSpec] = {
    spec.key: spec
    for spec in (
        ProfileSpec(
            key="demandlib_h0",
            name="H0 standard load profile (demandlib)",
            files={"h": "h0SLP_demandlib_1000kwh_hourly.csv", "15min": "h0SLP_demandlib_1000kwh_15min.csv"},
            # The hourly file is in W and the 15-minute h0_dyn file in kW. The
            # kW header is the one older copies of the hourly file carry.
            columns=(
                ("Electrical Consumption [W]", "W"),
                ("Electrical Consumption [kW]", "kW"),
                ("h0_dyn", "kW"),
            ),
            bundled=True,
        ),
        _eredes("eredes_btn_a", "A"),
        _eredes("eredes_btn_b", "B"),
        _eredes("eredes_btn_c", "C"),
        ProfileSpec(key="bdew_h0", name="BDEW H0 (BDEW publication)", files={"15min": "bdew_h0_*_15min.csv"}),
        ProfileSpec(
            key="ree_2.0td",
            name="REE 2.0TD",
            files={"h": "REE_*_2.0TD_1000kwh_hourly.csv", "15min": "REE_*_2.0TD_1000kwh_15min.csv"},
        ),
        ProfileSpec(key=CUSTOM_PROFILE, name="Custom CSV (load_profile_file)", files={}),
    )
}
PROFILE_KEYS: tuple[str, ...] = tuple(PROFILES)
EXTERNAL_PROFILE_HELP = "How to get it: https://breos.readthedocs.io/en/latest/how-to/external-load-profile.html"

# Keys removed in 0.7.0. They are not accepted; they only make the error say
# which key replaces them.
_REMOVED_KEYS = {
    "1": "'demandlib_h0'",
    "4": "'eredes_btn_a'",
    "5": "'eredes_btn_b'",
    "6": "'eredes_btn_c'",
    "7": "'bdew_h0'",
    "8": "'ree_2.0td'",
    "h0": "'demandlib_h0' (bundled) or 'bdew_h0' (the BDEW publication)",
    "default": "'demandlib_h0'",
    "crest": "'custom' with load_profile_file for a CREST export ('crest' loaded the demandlib H0 profile)",
}


def resolve_profile_key(profile_type: Any) -> str:
    """Return the canonical key for a load-profile name.

    Keys are case-insensitive. The numeric keys and the aliases ``h0``,
    ``default`` and ``crest`` were removed in 0.7.0 and raise, naming the key
    that replaces them.

    Raises:
        ValueError: If the key is unknown or removed.
    """
    key = str(profile_type).strip().lower()
    if key in PROFILES:
        return key
    if key in _REMOVED_KEYS:
        raise ValueError(
            f"load_profile {profile_type!r} was removed in BREOS 0.7.0; use {_REMOVED_KEYS[key]}. "
            f"Valid keys: {', '.join(PROFILE_KEYS)}."
        )
    raise ValueError(f"Unknown load_profile {profile_type!r}. Valid keys: {', '.join(PROFILE_KEYS)}.")


@dataclass(frozen=True)
class ProfileSource:
    """The CSV a load profile is read from.

    ``native_freq`` is None for an explicitly named file; its resolution is
    then taken from its row count.
    """

    key: str
    source: Any
    packaged: bool
    native_freq: str | None

    @property
    def label(self) -> str:
        """The packaged filename, or the external file's absolute path."""
        if self.packaged:
            return str(self.source.name)
        return str(Path(self.source).resolve())


def _resolution_preference(spec: ProfileSpec, freq: str) -> list[str]:
    # Prefer the requested resolution; otherwise resample from the other one.
    return [resolution for resolution in (freq, "15min" if freq == "h" else "h") if resolution in spec.files]


def resolve_profile_file(
    profile_type: Any,
    freq: str = "h",
    rlp_directory: str | os.PathLike[str] | None = None,
    profile_file: str | os.PathLike[str] | None = None,
) -> ProfileSource:
    """Select the CSV for a load profile.

    An explicit ``profile_file`` wins; a relative path is taken inside
    ``rlp_directory`` when that is set. Otherwise a bundled profile is read
    from the package, or from ``rlp_directory`` when one is given, and an
    external profile's filename pattern must match exactly one file in
    ``rlp_directory``. The requested resolution is preferred; a profile that
    has only the other one is resampled.

    Raises:
        ValueError: If the key is unknown, a ``custom`` profile has no file,
            an external profile has no ``rlp_directory``, or a pattern
            matches several files (they are listed).
        FileNotFoundError: If the named file or a matching file is missing.
    """
    key = resolve_profile_key(profile_type)
    spec = PROFILES[key]
    freq = normalise_frequency(freq)

    if profile_file is not None:
        path = Path(profile_file)
        if not path.is_absolute() and rlp_directory is not None:
            path = Path(rlp_directory) / path
        if not path.is_file():
            raise FileNotFoundError(f"Load profile file not found: {path}")
        return ProfileSource(key, path, packaged=False, native_freq=None)

    if key == CUSTOM_PROFILE:
        raise ValueError("load_profile 'custom' needs load_profile_file, the CSV to read.")

    resolutions = _resolution_preference(spec, freq)
    if rlp_directory is None:
        if not spec.bundled:
            patterns = " or ".join(spec.files[resolution] for resolution in resolutions)
            raise ValueError(
                f"Load profile {key!r} ({spec.name}) is not bundled with BREOS: its upstream redistribution "
                f"terms are not confirmed for package release. Pass rlp_directory holding a licensed copy "
                f"named {patterns}, or load_profile_file, or use 'demandlib_h0'."
            )
        resolution = resolutions[0]
        return ProfileSource(key, rlp_resource(spec.files[resolution]), packaged=True, native_freq=resolution)

    root = Path(rlp_directory)
    for resolution in resolutions:
        pattern = spec.files[resolution]
        matches = sorted(path for path in root.glob(pattern) if path.is_file())
        if len(matches) > 1:
            raise ValueError(
                f"Load profile {key!r}: {len(matches)} files in {root} match {pattern!r}: "
                f"{', '.join(path.name for path in matches)}. Keep one, or set load_profile_file to choose."
            )
        if matches:
            return ProfileSource(key, matches[0], packaged=False, native_freq=resolution)
    patterns = " or ".join(repr(spec.files[resolution]) for resolution in resolutions)
    if root.is_dir():
        state = ""
    elif root.exists():
        state = ", which is not a directory"
    else:
        state = f", which does not exist yet ({os.path.abspath(root)})"
    if spec.bundled:
        raise FileNotFoundError(
            f"Load profile {key!r}: no file matching {patterns} in rlp_directory {str(root)!r}{state}. "
            "Remove rlp_directory to use the copy BREOS ships."
        )
    raise FileNotFoundError(
        f"Load profile {key!r} needs a file BREOS does not ship: put one matching {patterns} in "
        f"rlp_directory {str(root)!r}{state}. {EXTERNAL_PROFILE_HELP}"
    )


def validate_profile_options(profile_type: Any, column: Any = None, unit: Any = None) -> None:
    """Check the column and unit options against the profile key.

    Only ``custom`` profiles take them, and ``custom`` needs a unit.

    Raises:
        ValueError: If an option is set for a registered profile, a ``custom``
            profile has no unit, or the unit is not one of ``PROFILE_UNITS``.
    """
    key = resolve_profile_key(profile_type)
    if key != CUSTOM_PROFILE:
        given = [name for name, value in (("load_profile_column", column), ("load_profile_unit", unit)) if value]
        if given:
            raise ValueError(
                f"{' and '.join(given)} apply only to load_profile 'custom'; {key!r} fixes its own column and unit."
            )
        return
    if unit is None:
        raise ValueError(f"load_profile 'custom' needs load_profile_unit, one of: {', '.join(PROFILE_UNITS)}.")
    if unit not in PROFILE_UNITS:
        raise ValueError(f"Unknown load_profile_unit {unit!r}. Valid units: {', '.join(PROFILE_UNITS)}.")
    if column is not None and (not isinstance(column, str) or not column):
        raise ValueError("load_profile_column must be a non-empty column name.")


def _new_year_midnight(timestamp: pd.Timestamp) -> bool:
    """Whether ``timestamp`` is 1 January at 00:00, where a profile's first row must fall."""
    return (timestamp.month, timestamp.day) == (1, 1) and timestamp == timestamp.normalize()


def load_profile(
    profile_type: str,
    annual_consumption_kwh: float,
    start_date: str = "2025-01-01",
    freq: str = "h",
    rlp_directory: Optional[str] = None,
    timezone: Optional[str] = "UTC",
    *,
    profile_file: str | os.PathLike[str] | None = None,
    profile_column: Optional[str] = None,
    profile_unit: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load and scale a residential/commercial load profile.

    This is the main function for loading load profiles. It supports the
    bundled H0SLP demandlib profile, user-supplied external CSVs through
    ``rlp_directory``, scaling to target annual consumption, and hourly or
    15-minute output.

    Args:
        profile_type: Profile key (see ``PROFILES``), case-insensitive:
            ``demandlib_h0`` (bundled), ``eredes_btn_a``/``_b``/``_c``,
            ``bdew_h0``, ``ree_2.0td``, or ``custom``.
        annual_consumption_kwh: Target annual consumption in kWh
        start_date: First day of the profile, 1 January of its year (YYYY-01-01).
            The bundled H0's source days are matched to the study year's
            weekday, Saturday or Sunday near the same calendar date. A dated
            E-REDES file's days are matched the same way to the study year's
            working day, Saturday or Sunday/holiday, with Portugal's national
            holidays as Sundays. Other dated files are placed by their own
            month, day and time, whatever month they start in, and undated
            files by position from 1 January.
        freq: Time frequency ('h' for hourly, '15min' for 15-minute)
        rlp_directory: Directory containing RLP files. When omitted, BREOS
            uses only redistributable packaged profiles. An external
            profile's filename pattern must match exactly one file in it.
        timezone: Timezone for the index. Profile rows are wall-clock local
            behavior (H0 morning/evening peaks), so pass the location's
            timezone to pin them to local time; the simulation aligns load
            and PV by UTC instant. The 'UTC' default keeps the legacy
            UTC-clock convention for callers without a location.
        profile_file: An explicit CSV to read instead of the registry's
            filename pattern; relative paths are taken inside
            ``rlp_directory`` when it is set. Required for ``custom``. Its
            resolution is taken from its row count. Timestamps with UTC
            offsets (``2025-07-15T19:00+02:00``) are read as instants and
            placed at their clock time in ``timezone``, so a file that
            follows DST keeps its summer rows at their local hour.
        profile_column: For ``custom``, the column holding the load. Needed
            only when the file has more than one value column.
        profile_unit: For ``custom``, the unit of that column: ``W`` or
            ``kW`` (mean power over each row) or ``Wh`` or ``kWh`` (energy per
            row). Required for ``custom``.

    Returns:
        DataFrame with 'Electrical Consumption [W]' column and DatetimeIndex.
        ``attrs["breos_load_profile"]`` records the canonical key, the file
        read (packaged filename or absolute path) and its SHA-256, its
        native resolution, and the column and unit taken from it.

    Raises:
        ValueError: If profile_type is not recognized or was removed, the
            column or unit options do not fit it, a filename pattern matches
            several files, or start_date is not 1 January. Also if a dated
            E-REDES file has timestamps with UTC offsets, does not start at
            1 January 00:00, or its timestamp year or the study year is
            before 2004, the first year of the Portuguese holiday calendar
        FileNotFoundError: If the profile's file is missing
    """
    freq = normalise_frequency(freq)
    packaged = all(option is None for option in (rlp_directory, profile_file, profile_column, profile_unit))
    if (
        packaged
        and type(annual_consumption_kwh) in (int, float)
        and all(isinstance(text, str) for text in (profile_type, start_date, timezone or ""))
    ):
        # A copy, since callers relabel and cut the frame.
        return _packaged_load(profile_type, annual_consumption_kwh, start_date, freq, timezone).copy()
    return _build_load(
        profile_type,
        annual_consumption_kwh,
        start_date,
        freq,
        rlp_directory,
        timezone,
        profile_file=profile_file,
        profile_column=profile_column,
        profile_unit=profile_unit,
    )


@functools.lru_cache(maxsize=4)
def _packaged_load(
    profile_type: str, annual_consumption_kwh: float, start_date: str, freq: str, timezone: Optional[str]
) -> pd.DataFrame:
    """A packaged profile's year, which these arguments alone decide; the last few are kept for the next run."""
    return _build_load(profile_type, annual_consumption_kwh, start_date, freq, None, timezone)


def _build_load(
    profile_type: str,
    annual_consumption_kwh: float,
    start_date: str,
    freq: str,
    rlp_directory: Optional[str],
    timezone: Optional[str],
    *,
    profile_file: str | os.PathLike[str] | None = None,
    profile_column: Optional[str] = None,
    profile_unit: Optional[str] = None,
) -> pd.DataFrame:
    """:func:`load_profile` for a normalised ``freq``."""
    start_ts = pd.Timestamp(start_date)
    if not _new_year_midnight(start_ts):
        raise ValueError(
            f"start_date must be 1 January at midnight, got {start_date!r}. The profile's first row is "
            "1 January, so a later start would move every season; use "
            f"'{start_ts.year}-01-01'."
        )
    validate_profile_options(profile_type, profile_column, profile_unit)
    source = resolve_profile_file(profile_type, freq, rlp_directory, profile_file)
    spec = PROFILES[source.key]
    if source.key == CUSTOM_PROFILE:
        # validate_profile_options requires a unit for a custom profile.
        columns: tuple[tuple[str, str], ...] = ((profile_column, cast(str, profile_unit)),) if profile_column else ()
        default_unit = str(profile_unit)
    else:
        columns, default_unit = spec.columns, spec.unit

    day_type = _DAY_TYPE_ALIGNED.get(source.key)
    # A dated E-REDES file is aligned by civil date, so its timestamps must be
    # on the civil clock, without UTC offsets.
    is_eredes = day_type is _btn_day_type
    if source.packaged:
        df, native_freq, column, unit, source_start, instants, sha256 = _packaged_profile_csv(
            source.source.name, columns, default_unit, source.native_freq, is_eredes
        )
        df = df.copy()
    else:
        df, native_freq, column, unit, source_start, instants, sha256 = _read_profile_csv(
            source.source, False, columns, default_unit, source.native_freq, is_eredes
        )

    # Create a naive wall-clock index for one real calendar year; rows describe
    # household behavior at local clock time and are pinned to the timezone
    # afterwards. A Jan-Dec leap year therefore has 8784 hours.
    steps_per_hour = 4 if native_freq == "15min" else 1
    end_ts = start_ts + pd.DateOffset(years=1)
    new_index = pd.date_range(start=start_ts, end=end_ts, freq=native_freq, inclusive="left")

    if source.key == "demandlib_h0":
        if source_start is None or not _new_year_midnight(source_start):
            raise ValueError(
                f"The demandlib H0 file {source.label} needs a dated first row at 1 January 00:00 "
                "to align its day types"
            )
    elif day_type is not None and source_start is not None:
        # A dated E-REDES file's year comes from its timestamps, never its
        # filename. Its rows must start at the first interval of the year.
        if not _new_year_midnight(source_start):
            raise ValueError(
                f"The {spec.name} file {source.label} starts at {source_start.strftime('%Y-%m-%d %H:%M')}; "
                "a dated E-REDES file needs its first row at 1 January 00:00, the start of the first "
                "interval. Convert the E-REDES publication with tools/convert_eredes_profiles.py from the BREOS "
                "source tree; pip does not install it."
            )
        # Both calendars are checked, even when the years are equal and the
        # rows load unchanged.
        for role, year in (("its timestamp year", source_start.year), ("the study year", start_ts.year)):
            if year < _PORTUGAL_CALENDAR_FIRST_YEAR:
                raise ValueError(
                    f"The {spec.name} file {source.label} cannot be aligned: {role} is {year}, and BREOS's "
                    f"Portuguese national-holiday calendar for E-REDES day classes starts in "
                    f"{_PORTUGAL_CALENDAR_FIRST_YEAR}."
                )
    if day_type is not None and source_start is not None:
        df = _align_day_types(df, new_index, source_start.year, steps_per_hour, source.label, day_type)
    else:
        # Rows go to their own dates, offset-stamped ones on the local wall
        # clock. An undated file is placed by position from 1 January.
        _check_profile_length(len(df), steps_per_hour, source.label)
        if instants is not None:
            df = _instants_to_wall_clock(df, instants, timezone, native_freq, source.label)
        elif source_start is not None:
            df = _place_dated_rows(df, source_start, native_freq, source.label)
        df = _fit_profile_to_calendar(df, new_index, steps_per_hour)
    df.index = new_index
    df.index.name = "DateTime"

    # Scale the calendar year before timezone localization. The localization
    # helper preserves this integral while reconciling DST gaps.
    scale_to_annual_consumption(df, annual_consumption_kwh)

    df = _localize_wall_clock_index(df, timezone, native_freq)

    if freq == "15min" and native_freq == "h":
        df = _resample_load_to_15min(df)
    elif freq == "h" and native_freq == "15min":
        df = df.resample("h").mean()

    # Interpolation can slightly change the integral. A final normalization is
    # therefore needed for exact returned energy; for native-resolution output
    # this is a no-op apart from floating-point roundoff.
    scale_to_annual_consumption(df, annual_consumption_kwh)

    df.attrs[LOAD_PROFILE_METADATA_KEY] = {
        "key": source.key,
        "name": spec.name,
        "file": source.label,
        "packaged": source.packaged,
        "sha256": sha256,
        "native_resolution": native_freq,
        "column": column,
        "unit": unit,
    }
    return df


def load_meter_readings(
    file: str | os.PathLike[str],
    import_column: str,
    export_column: str,
    unit: str,
    index: pd.DatetimeIndex,
    timezone: str,
) -> pd.DataFrame:
    """Read a year of a house's net 15-minute import and export, in W, for the study instants ``index``.

    The first column holds the start of each interval with its UTC offset.
    Every study instant takes the one reading with the same date and time on a
    clock without summer time, so no reading is averaged, scaled or moved to
    another time of the sun. A 29 February that only one of the two years has
    is dropped, or takes the readings of 28 February.
    """
    path = Path(file)
    if not path.is_file():
        raise FileNotFoundError(f"Meter file not found: {path}")
    reads = []
    for column in (import_column, export_column):
        try:
            reads.append(_read_profile_csv(path, False, ((column, unit),), unit, "15min", False))
        except ValueError as exc:
            # The profile reader calls every file a load profile.
            problem = str(exc).removeprefix(f"Load profile {path} ")
            raise ValueError(f"Meter file {path}, column {column!r}: {problem}") from exc
    imported, exported = (read[0][LOAD_COLUMN].to_numpy() for read in reads)
    instants, sha256 = reads[0][-2:]
    stamps = pd.read_csv(path, usecols=[0]).iloc[:, 0].dropna()
    if instants is None or _utc_offsets(stamps).isna().any():
        raise ValueError(
            f"Meter file {path} needs the start of each interval with its UTC offset in every row of the first "
            "column, such as 2026-07-01T00:15+01:00."
        )
    both = np.flatnonzero((imported > 0) & (exported > 0))
    if both.size:
        raise ValueError(
            f"Meter file {path} has import and export in the same quarter-hour in {both.size} rows (first at data "
            f"row {int(both[0])}). Give the net balance of each quarter-hour, with one of the two at zero."
        )

    if instants[0] != instants[0].floor("15min"):
        raise ValueError(f"Meter file {path} has intervals that do not start on a quarter-hour: {instants[0]}.")
    if len(instants) not in (365 * 96, 366 * 96):
        raise ValueError(
            f"Meter file {path} has {len(instants)} quarter-hours. It needs 365 days of 24 hours ({365 * 96}), or 366 "
            f"with a 29 February ({366 * 96})."
        )
    winter = cast(dt.timedelta, index[0].tz_convert(timezone).utcoffset())
    source, study = (
        (stamps.tz_convert("UTC").tz_localize(None) + winter).strftime("%m-%d %H:%M:%S") for stamps in (instants, index)
    )
    if source.has_duplicates:
        row = int(np.flatnonzero(source.duplicated())[0])
        raise ValueError(f"Meter file {path} is longer than one year: data row {row} repeats a date of the year.")
    rows = source.get_indexer(study)
    for day, other in (("02-29", "02-28"), ("02-28", "02-29")):
        rows = np.where(rows < 0, source.get_indexer(study.str.replace(day, other)), rows)
    missing = np.flatnonzero(rows < 0)
    if missing.size:
        raise ValueError(
            f"Meter file {path} has no reading for {missing.size} quarter-hours of the study year (first for "
            f"{index[missing[0]]}). A year with a 29 February has 366 days."
        )
    readings = pd.DataFrame({"Import": imported[rows], "Export": exported[rows]}, index=index)
    readings.attrs["meter"] = {
        "file": str(path),
        "sha256": sha256,
        "import_column": import_column,
        "export_column": export_column,
        "unit": unit,
    }
    return readings


def _step_timedelta(freq: str) -> pd.Timedelta:
    """The fixed step of the pandas frequency ``freq``."""
    return pd.Timedelta(cast(pd.offsets.Tick, pd.tseries.frequencies.to_offset(freq)))


def _localize_wall_clock_index(df: pd.DataFrame, timezone: Optional[str], freq: str) -> pd.DataFrame:
    """Pin naive wall-clock profile rows to a timezone's legal time.

    Household behavior follows the legal clock, so each row keeps its
    wall-clock label. In a DST-observing timezone the spring-forward hour
    does not exist (its rows are dropped) and the fall-back hour occurs
    twice (the rows cover the standard-time occurrence; the DST instants
    are forward-filled), keeping the result evenly spaced in absolute time.
    """
    if timezone is None or timezone == "UTC":
        localized = df.copy()
        localized.index = cast(pd.DatetimeIndex, localized.index).tz_localize("UTC")
        return localized

    # A clock change that is not a whole number of steps (Lord Howe moves its
    # clock by 30 minutes) would put the wall-clock rows of one season between
    # the absolute steps of the other. The rows are then split into the
    # largest sub-step that divides both, pinned at that resolution, and
    # averaged back onto absolute steps from the first instant.
    step = _step_timedelta(freq)
    instants = cast(pd.DatetimeIndex, df.index).tz_localize(timezone, nonexistent="shift_forward", ambiguous=False)
    offsets = (instants.tz_localize(None) - instants.tz_convert("UTC").tz_localize(None)).unique()
    sub_seconds = math.gcd(
        int(step.total_seconds()), *(int((offset - offsets[0]).total_seconds()) for offset in offsets)
    )
    if sub_seconds == int(step.total_seconds()):
        return _localize_rows(df, timezone, freq, instants)
    parts = int(step.total_seconds()) // sub_seconds
    sub_freq = pd.Timedelta(seconds=sub_seconds)
    split = pd.DataFrame(
        np.repeat(df.to_numpy(dtype=float), parts, axis=0),
        columns=df.columns,
        index=pd.date_range(df.index[0], periods=len(df) * parts, freq=sub_freq),
    )
    localized = _localize_rows(split, timezone, sub_freq)
    localized = localized.resample(step, origin=localized.index[0]).mean()
    localized.index.name = "DateTime"
    return localized


def _localize_rows(
    df: pd.DataFrame, timezone: str, freq: Any, instants: Optional[pd.DatetimeIndex] = None
) -> pd.DataFrame:
    """Pin evenly spaced wall-clock rows to ``timezone`` at their own step.

    ``instants`` are the rows' index already localized this way, when the
    caller has them.
    """
    localized = df.copy()
    target_totals = localized.sum()
    if instants is None:
        instants = cast(pd.DatetimeIndex, localized.index).tz_localize(
            timezone, nonexistent="shift_forward", ambiguous=False
        )
    localized.index = instants
    localized = localized[~localized.index.duplicated(keep="last")]
    full = pd.date_range(localized.index[0], localized.index[-1], freq=freq)
    synthesized = ~full.isin(localized.index)
    localized = localized.reindex(full).ffill()

    # Spring-forward removes rows and fall-back creates the same number of
    # absolute-time slots. Reconcile their energy only in the synthesized
    # fall-back slots, preserving ordinary wall-clock profile values exactly.
    if synthesized.any():
        correction = (target_totals - localized.sum()) / int(synthesized.sum())
        localized.loc[synthesized, localized.columns] += correction.to_numpy()
    localized.index.name = "DateTime"
    return localized


def _check_profile_length(rows: int, steps_per_hour: int, source) -> None:
    """Refuse a profile that does not hold exactly one common or leap year of rows."""
    steps_per_day = 24 * steps_per_hour
    common, leap = 365 * steps_per_day, 366 * steps_per_day
    if rows not in (common, leap):
        resolution = "hourly" if steps_per_hour == 1 else "15-minute"
        raise ValueError(
            f"Load profile {source} has {rows} data rows; a {resolution} profile must "
            f"have {common} (common year) or {leap} (leap year), one row for each step of "
            "one year."
        )


def _fit_profile_to_calendar(df: pd.DataFrame, new_index: pd.DatetimeIndex, steps_per_hour: int) -> pd.DataFrame:
    """Fit one calendar year of profile rows to the target year's calendar.

    A profile must hold exactly one common or leap year at its native
    resolution. A common-year profile on a leap-year target duplicates
    28 February at the leap-day position, and a leap-year profile on a
    common-year target drops its 29 February, so March onward keeps its
    alignment either way.
    """
    steps_per_day = 24 * steps_per_hour
    common = 365 * steps_per_day
    if len(df) == len(new_index):
        return df
    # Day 59 (0-based) is 29 February in a leap year and 1 March otherwise.
    leap_day = 59 * steps_per_day
    if len(df) == common:
        previous_day = df.iloc[leap_day - steps_per_day : leap_day]
        return pd.concat([df.iloc[:leap_day], previous_day, df.iloc[leap_day:]], ignore_index=True)
    return pd.concat([df.iloc[:leap_day], df.iloc[leap_day + steps_per_day :]], ignore_index=True)


def _h0_day_type(day: pd.Timestamp) -> int:
    """H0 distinguishes weekdays, Saturdays and Sundays, not individual weekdays."""
    return 0 if day.weekday() < 5 else day.weekday() - 4


def _btn_day_type(day: pd.Timestamp) -> int:
    """E-REDES BTN day class: working day (0), Saturday (1) or Sunday/holiday (2).

    A national holiday takes the Sunday/holiday class whatever its weekday,
    including a Saturday.
    """
    if day.weekday() == 6 or day.date() in _portugal_national_holidays(day.year):
        return 2
    return 1 if day.weekday() == 5 else 0


# Profiles whose dated files carry a real calendar: each target day takes the
# nearest source day of its own day type.
_DAY_TYPE_ALIGNED: dict[str, Callable[[pd.Timestamp], int]] = {
    "demandlib_h0": _h0_day_type,
    "eredes_btn_a": _btn_day_type,
    "eredes_btn_b": _btn_day_type,
    "eredes_btn_c": _btn_day_type,
}


def _align_day_types(
    df: pd.DataFrame,
    target_index: pd.DatetimeIndex,
    source_year: int,
    steps_per_hour: int,
    source: str,
    day_type: Callable[[pd.Timestamp], int],
) -> pd.DataFrame:
    """Use the nearest source-calendar day of the target's day type.

    The source's daily shape stays near the same month and day. Searches wrap
    around New Year, where late December and early January are both winter.
    For 29 February in a common-year source, 28 February is the anchor. At
    each distance the anchor itself is tried first, then the earlier day,
    then the later one. The source may be bundled or supplied through
    ``rlp_directory``.
    """
    steps_per_day = 24 * steps_per_hour
    source_days = pd.date_range(f"{source_year}-01-01", f"{source_year + 1}-01-01", freq="D", inclusive="left")
    if len(df) != len(source_days) * steps_per_day:
        raise ValueError(
            f"Load profile {source} has {len(df)} data rows, but its timestamp year {source_year} needs "
            f"{len(source_days) * steps_per_day} at this resolution"
        )
    if target_index[0].year == source_year:
        return df

    source_types = [day_type(day) for day in source_days]
    chosen: list[int] = []
    for day in target_index[::steps_per_day]:
        anchor = pd.Timestamp(
            year=source_year,
            month=day.month,
            day=28 if day.month == 2 and day.day == 29 and len(source_days) == 365 else day.day,
        )
        anchor_pos = (anchor - source_days[0]).days
        target_type = day_type(day)
        for distance in range(len(source_days) // 2 + 1):
            offsets = (0,) if distance == 0 else (-distance, distance)
            for offset in offsets:
                pos = (anchor_pos + offset) % len(source_days)
                if source_types[pos] == target_type:
                    chosen.append(pos)
                    break
            else:
                continue
            break
        else:
            raise ValueError(f"Load profile {source} has no {source_year} day of the day type of {day.date()}")
    values = df.to_numpy().reshape(len(source_days), steps_per_day, len(df.columns))
    return pd.DataFrame(values[chosen].reshape(len(target_index), len(df.columns)), columns=df.columns)


_ROWS_PER_YEAR = {8760: "h", 8784: "h", 35040: "15min", 35136: "15min"}


_ProfileRead = tuple[pd.DataFrame, str, str, str, Optional[pd.Timestamp], Optional[pd.DatetimeIndex], str]


def _read_profile_csv(
    source: Any,
    packaged: bool,
    columns: tuple[tuple[str, str], ...],
    default_unit: str,
    native_freq: Optional[str],
    naive_timestamps: bool,
) -> _ProfileRead:
    """Read and hash a profile file; see :func:`_load_profile_csv`."""
    with as_file(source) if packaged else nullcontext(source) as csv_file:
        csv_path = Path(csv_file)
        loaded = _load_profile_csv(csv_path, columns, default_unit, native_freq, naive_timestamps=naive_timestamps)
        return (*loaded, hashlib.sha256(csv_path.read_bytes()).hexdigest())


@functools.lru_cache(maxsize=8)
def _packaged_profile_csv(
    name: str,
    columns: tuple[tuple[str, str], ...],
    default_unit: str,
    native_freq: Optional[str],
    naive_timestamps: bool,
) -> _ProfileRead:
    """The packaged profile ``name``, read once per session.

    Callers copy the frame, since they relabel its index.
    """
    return _read_profile_csv(rlp_resource(name), True, columns, default_unit, native_freq, naive_timestamps)


def _load_profile_csv(
    csv_file: Path,
    columns: tuple[tuple[str, str], ...],
    default_unit: str,
    native_freq: Optional[str],
    *,
    naive_timestamps: bool = False,
) -> tuple[pd.DataFrame, str, str, str, pd.Timestamp | None, pd.DatetimeIndex | None]:
    """Read a profile CSV, convert its load column to W, and validate it.

    ``columns`` lists the accepted ``(column, unit)`` pairs in order; when it
    is empty the file must have exactly one value column besides a leading
    timestamp or row-label column, read in ``default_unit``. A ``native_freq`` of None is taken from
    the row count. Fully blank rows (such as the trailing ``,,,`` row of
    E-REDES exports) are dropped. The remaining rows must be finite and
    non-negative, and a leading timestamp column, when present, must step at
    the native resolution. With ``naive_timestamps`` (dated E-REDES files),
    a timestamp with a UTC offset is refused.

    Returns the frame, its native resolution, the column and unit read, the
    first timestamp (None for an undated file) and, when the timestamps carry
    UTC offsets, every row's instant (otherwise None).
    """
    try:
        # Read without an index column so a blank row is blank in every
        # column, including the timestamp, before it is dropped.
        raw = pd.read_csv(csv_file).dropna(how="all").reset_index(drop=True)
    except Exception as e:
        raise ValueError(f"Error loading profile from {csv_file}: {e}") from e
    # A file with a single column holds only values; otherwise the first
    # column is the timestamp or a row label when it looks like one, and a
    # value column like the others when it does not.
    timestamps = raw.iloc[:, 0] if raw.shape[1] > 1 and _is_row_label(raw.iloc[:, 0]) else None
    if columns:
        found = next(((column, unit) for column, unit in columns if column in raw.columns), None)
        if found is None:
            expected = " or ".join(repr(column) for column, _ in columns)
            raise ValueError(f"Load profile {csv_file} needs the column {expected}; found {list(raw.columns)}.")
        column, unit = found
    else:
        values = list(raw.columns[1:]) if timestamps is not None else list(raw.columns)
        if len(values) != 1:
            raise ValueError(
                f"Load profile {csv_file} has {len(values)} value columns ({values}); "
                "set load_profile_column to the one holding the load."
            )
        column, unit = str(values[0]), default_unit

    if native_freq is None:
        native_freq = _ROWS_PER_YEAR.get(len(raw))
        if native_freq is None:
            raise ValueError(
                f"Load profile {csv_file} has {len(raw)} data rows; one year is 8760 or 8784 hourly rows, "
                "or 35040 or 35136 15-minute rows."
            )

    df = raw[[column]].rename(columns={column: LOAD_COLUMN})
    stamps, naive = _validate_profile_rows(df, timestamps, native_freq, csv_file, naive_timestamps=naive_timestamps)
    if unit in _ENERGY_UNIT_TO_WH:
        df[LOAD_COLUMN] *= _ENERGY_UNIT_TO_WH[unit] / get_hours_per_step(native_freq)
    else:
        df[LOAD_COLUMN] *= _UNIT_TO_W[unit]
    if stamps is None:
        return df, native_freq, column, unit, None, None
    instants = None if naive else pd.DatetimeIndex(stamps)
    return df, native_freq, column, unit, stamps.iloc[0], instants


def _is_row_label(column: pd.Series) -> bool:
    """Whether a CSV's first column is a timestamp or row label rather than load values.

    A non-numeric column is a timestamp or label. A numeric one is a row label
    only when it counts the rows, rising by one each row (0, 1, 2, ... or
    1, 2, 3, ...), as an exported index does; any other numbers are load.
    """
    if not pd.api.types.is_numeric_dtype(column):
        return True
    values = column.to_numpy(dtype=float)
    return len(values) > 1 and bool(np.all(np.diff(values) == 1.0)) and float(values[0]).is_integer()


def _validate_profile_rows(
    df: pd.DataFrame,
    timestamps: Optional[pd.Series],
    native_freq: str,
    csv_file: Path,
    *,
    naive_timestamps: bool = False,
) -> tuple[pd.Series | None, bool]:
    """Refuse non-numeric, non-finite, negative, or irregularly stamped rows.

    Returns the parsed timestamps as UTC, or None for an undated file, and
    whether they carry no UTC offset.
    """
    values = pd.to_numeric(df[LOAD_COLUMN], errors="coerce").to_numpy(dtype=float)
    bad = ~np.isfinite(values)
    if bad.any():
        raise ValueError(
            f"Load profile {csv_file} has {int(bad.sum())} missing, non-numeric, or infinite "
            f"values (first at data row {int(np.flatnonzero(bad)[0])})."
        )
    negative = values < 0
    if negative.any():
        raise ValueError(
            f"Load profile {csv_file} has {int(negative.sum())} negative values "
            f"(first at data row {int(np.flatnonzero(negative)[0])}); load must be non-negative."
        )
    df["Electrical Consumption [W]"] = values

    # A timestamp column is optional: undated rows are placed by position.
    # When the file has one, it must step evenly at the profile's resolution;
    # a DST gap or a missing row would otherwise move later rows by one step.
    if timestamps is None or pd.api.types.is_numeric_dtype(timestamps):
        return None, False
    stamps, naive = _parse_profile_timestamps(timestamps, csv_file, naive_timestamps=naive_timestamps)
    if stamps is None:
        return None, False
    step = _step_timedelta(native_freq)
    irregular = np.flatnonzero(stamps.diff().iloc[1:].to_numpy() != step.to_timedelta64())
    if irregular.size:
        row = int(irregular[0]) + 1
        raise ValueError(
            f"Load profile {csv_file} is not evenly spaced at {native_freq}: data row {row} "
            f"({timestamps.iloc[row]}) follows {timestamps.iloc[row - 1]}."
        )
    return stamps, naive


# An ISO 8601 date and clock time with a trailing UTC offset: Z, +01, +0100
# or +01:00. The match counts only on a row that pandas also parses as ISO
# 8601, so it flags exactly the rows read as offset-aware, and range labels
# such as "01/01/2026 00:00-01:00" or "00:00-00:15" are not offsets.
_UTC_OFFSET = re.compile(r"^\d{4}[-/.\\ \d]*[Tt ]\s*[\d:.,]+?\s*(?P<offset>[Zz]|[+-][\d:]+)$")

# The explicit pandas format also accepts some whitespace, Unicode digits,
# and leap seconds that the ISO parser rejects. Limit the fast path to the
# literal layout used by H0, with ASCII digits and seconds from 00 to 59.
_FIXED_TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}:[0-5][0-9]")


def _utc_offsets(timestamps: pd.Series) -> pd.Series:
    """The UTC offset written on each timestamp, or NaN where it has none."""
    return timestamps.astype(str).str.strip().str.extract(_UTC_OFFSET)["offset"]


# The clock times of a range label such as "01/01/2026 00:00-01:00".
_RANGE_CLOCKS = re.compile(
    r"(?<![0-9:])([0-9]{1,2}):([0-9]{2})(?::[0-9]{2})?\s*-\s*([0-9]{1,2}):([0-9]{2})(?::[0-9]{2})?$"
)


def _are_range_labels(timestamps: pd.Series) -> bool:
    """Whether every row names an interval by its two clock times.

    The end of ``00:00-01:00`` looks like a UTC offset, but an interval keeps
    its length from row to row and an offset does not follow the clock.
    """
    clocks = [_RANGE_CLOCKS.search(value) for value in timestamps.dropna().astype(str).str.strip()]
    lengths = {(60 * (int(m[3]) - int(m[1])) + int(m[4]) - int(m[2])) % 1440 for m in clocks if m is not None}
    return None not in clocks and len(lengths) == 1 and lengths != {0}


def _on_one_calendar_year(wall: pd.DatetimeIndex, step: pd.Timedelta) -> tuple[pd.DatetimeIndex, int]:
    """Move evenly spaced clock times that span a year onto one calendar year.

    ``step`` is the length of the interval at each time. The year is a leap
    year when the times cover a whole 29 February, and a common year
    otherwise. Part of a 29 February is then the end of a year that starts on
    it, read as 28 February, or the last label of a year that ends there, read
    as 1 March. Returns the moved times and the year.
    """
    first, last = wall.min(), wall.max() + step
    leap_days = [pd.Timestamp(year, 2, 29) for year in range(first.year, last.year + 1) if calendar.isleap(year)]
    whole = [day for day in leap_days if first <= day and day + pd.Timedelta(days=1) <= last]
    if whole:
        year = whole[0].year
    else:
        # With no whole 29 February, a middle in a leap year means a start
        # after that day, so the next year is common and holds the other part.
        year = wall[len(wall) // 2].year
        year += calendar.isleap(year)
        on_leap_day = (wall.month == 2) & (wall.day == 29)
        if on_leap_day[-1]:
            wall = pd.DatetimeIndex(np.where(on_leap_day, wall + pd.Timedelta(days=1), wall))
    start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
    one_year = pd.DateOffset(years=1)
    return pd.DatetimeIndex(np.where(wall >= end, wall - one_year, np.where(wall < start, wall + one_year, wall))), year


def _place_dated_rows(df: pd.DataFrame, first: pd.Timestamp, freq: str, source) -> pd.DataFrame:
    """Order the rows of a dated file from 1 January to 31 December.

    ``first`` is the first row's timestamp; the rows step evenly at ``freq``.
    A file whose first timestamp is one step after midnight has interval-end
    labels: its first row is the interval that starts at midnight.
    """
    step = _step_timedelta(freq)
    first = first.tz_localize(None)
    if first - first.normalize() == step:
        first -= step
    own = pd.date_range(first.floor(freq), periods=len(df), freq=freq)
    placed, year = _on_one_calendar_year(own, step)
    repeated = np.flatnonzero(placed.duplicated())
    if repeated.size:
        raise ValueError(
            f"Load profile {source} has two readings for {placed[repeated[0]]:%d %B %H:%M}, the second at "
            f"{own[repeated[0]]}. Its rows must cover one calendar year once."
        )
    grid = pd.date_range(pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1), freq=freq, inclusive="left")
    _refuse_missing_readings(grid.difference(placed), "", source)
    return df.iloc[np.argsort(placed.to_numpy(), kind="stable")].reset_index(drop=True)


def _refuse_missing_readings(missing: pd.DatetimeIndex, clock: str, source) -> None:
    if len(missing):
        raise ValueError(
            f"Load profile {source} has no reading for {missing[0]}{clock}"
            f"{f' or {len(missing) - 1} other rows' if len(missing) > 1 else ''}. Its rows must cover one "
            "calendar year; BREOS does not invent missing readings."
        )


def _instants_to_wall_clock(
    df: pd.DataFrame, instants: pd.DatetimeIndex, timezone: Optional[str], freq: str, source
) -> pd.DataFrame:
    """Put offset-stamped rows on ``timezone``'s wall clock for one calendar year.

    Rows stamped with UTC offsets are instants, evenly spaced in absolute
    time, so a DST file has no row at the skipped spring hour and two rows at
    the repeated autumn hour. Placing them by position would move every
    summer row one hour. Each row is read as the mean power over its own
    interval and spread over the local clock's rows by the time it overlaps
    them, so a zone with a half-hour offset keeps every reading. The year may
    start in any month: :func:`_on_one_calendar_year` puts each row on its own
    month, day and time.

    The repeated autumn hour holds the mean of its two readings. The skipped
    spring hour holds that mean too, so the year's energy is unchanged and
    both autumn hours read the mean again once the profile is pinned to the
    zone. A row of the local clock that no reading covers, other than a
    skipped DST time, raises: BREOS does not invent missing readings.

    Two limits remain. A reading that straddles two local rows, such as an
    hourly reading in a half-hour zone or one stamped at minute 7, is split
    between them by its overlap: the profile holds no detail finer than its
    own step. In a 15-minute profile, the first occurrence of the repeated
    autumn hour holds that hour's mean in each quarter once pinned to the
    zone, because the shared localisation spreads the energy evenly over the
    rows it adds; the second occurrence keeps its quarters.
    """
    tz = timezone or "UTC"
    step = _step_timedelta(freq)
    # Stamp pieces on whole minutes so partial minutes at either end can
    # contribute in proportion to their overlap.
    sub = pd.Timedelta(minutes=1)
    parts = max(1, step // sub)
    utc_index = instants.tz_convert("UTC").tz_localize(None)
    # Readings are evenly spaced at a whole number of minutes, so they share
    # one sub-minute remainder.
    remainder = utc_index[0] - utc_index[0].floor("min")
    # Where the first and the last minute of every reading lie in one local row, at its start, no reading is split.
    # Not with a zone offset in seconds, as some had before 1972: the weights below are those of minutes.
    begins = instants.tz_convert(tz).tz_localize(None)
    if (
        not remainder
        and begins[0] == begins[0].floor(freq)
        and begins.equals((instants + step - sub).tz_convert(tz).tz_localize(None).floor(freq))
    ):
        sub, parts = step, 1
    utc = utc_index.to_numpy()
    piece_count = parts
    if remainder:
        utc = utc - remainder.to_timedelta64()
        piece_count += 1
    fine = (utc[:, None] + np.arange(piece_count)[None, :] * sub.to_timedelta64()).ravel()
    wall = pd.DatetimeIndex(fine).tz_localize("UTC").tz_convert(tz).tz_localize(None)
    wrapped, year = _on_one_calendar_year(wall, sub)
    # Adjacent readings share a minute, including across the wrapped year
    # boundary. Check each shared stamp once and keep both pieces for weighting.
    stamps, own = wrapped, wall
    if remainder:
        check = np.r_[True, fine[1:] != fine[:-1]]
        check[-1] = wrapped[-1] != wrapped[0]
        stamps = wrapped[check]
        own = wall[check]
    # The clock changes on the file's own dates, which differ from year to year.
    repeated_rows = stamps.duplicated(keep=False)
    repeated_own = own[repeated_rows]
    clash = stamps[repeated_rows][~np.asarray(repeated_own.tz_localize(tz, ambiguous="NaT", nonexistent="NaT").isna())]
    if len(clash):
        raise ValueError(
            f"Load profile {source} has two readings for {clash[0]} on the {tz} clock, which is not a "
            "repeated DST time. Its rows must cover one calendar year once."
        )
    values = np.repeat(df[LOAD_COLUMN].to_numpy(dtype=float), piece_count)
    row_labels = wrapped.floor(freq)
    grid = pd.date_range(pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1), freq=freq, inclusive="left")
    if remainder:
        piece_weights = np.ones(piece_count)
        piece_weights[0], piece_weights[-1] = (sub - remainder) / sub, remainder / sub
        weights = np.tile(piece_weights, len(utc))
        totals = pd.DataFrame({"load": values * weights, "weight": weights}, index=row_labels).groupby(level=0).sum()
        means = (totals["load"] / totals["weight"]).reindex(grid)
        counts = totals["weight"].reindex(grid, fill_value=0).to_numpy()
    else:
        # Preserve the unweighted mean, including its overflow behavior.
        grouped = pd.Series(values, index=row_labels).groupby(level=0)
        means = grouped.mean().reindex(grid)
        counts = grouped.size().reindex(grid, fill_value=0).to_numpy()
    own_grid = pd.date_range(wall.min().floor(freq), wall.max(), freq=freq)
    skipped = own_grid[np.asarray(own_grid.tz_localize(tz, nonexistent="NaT", ambiguous=True).isna())]
    _refuse_missing_readings(
        grid[(counts == 0) & ~grid.isin([hour.replace(year=year) for hour in skipped])], f" on the {tz} clock", source
    )
    # Allow rounding in the fractional sum (one nanosecond is ~1.7e-11 minutes).
    gaps, repeated = np.flatnonzero(counts == 0), np.flatnonzero(counts > parts + np.spacing(float(parts)))
    if gaps.size and gaps.size == repeated.size:
        means.iloc[gaps] = means.iloc[repeated].to_numpy()
    means = means.ffill().bfill()
    return pd.DataFrame({LOAD_COLUMN: means.to_numpy()})


def _parse_profile_timestamps(
    timestamps: pd.Series, csv_file: Path, *, naive_timestamps: bool = False
) -> tuple[pd.Series | None, bool]:
    """Parse the first column's timestamps, in ISO 8601 or another single date format.

    Also return whether no timestamp has a UTC offset. The formats are those of
    :func:`breos._timestamps.iso_timestamp_text`, which weather files share.

    Returns None when the first column is not a time column: it holds labels,
    or clock ranges such as ``01/01/2026 00:00-01:00``. Raises when some rows
    parse and others do not, or when the column looks like dates that BREOS
    cannot read, because its gaps could not be checked.

    With ``naive_timestamps``, a stamp with a UTC offset raises. The parse
    reads every stamp as a UTC instant, which would move an offset-stamped
    row off its civil date and hour.
    """
    if (
        not timestamps.empty
        and pd.api.types.infer_dtype(timestamps, skipna=True) == "string"
        and timestamps.str.fullmatch(_FIXED_TIMESTAMP, na=False).all()
    ):
        fixed = pd.to_datetime(timestamps, errors="coerce", utc=True, format="%Y-%m-%d %H:%M:%S")
        if fixed.notna().all():
            return fixed, True

    # utc=True compares offset-aware stamps as instants, so a file whose
    # offsets change at DST is evenly spaced; naive stamps are unchanged.
    text = timestamps
    iso = pd.to_datetime(text, errors="coerce", utc=True, format="ISO8601")
    if not iso.notna().any():
        if _are_range_labels(timestamps):
            return None, False
        try:
            converted = iso_timestamp_text(timestamps)
        except TimestampFormatError as exc:
            raise ValueError(f"Load profile {csv_file}: {exc}") from exc
        if converted is None:
            return None, False
        text = converted.set_axis(timestamps.index)
        iso = pd.to_datetime(text, errors="coerce", utc=True, format="ISO8601")
    offsets = _utc_offsets(text).where(iso.notna())
    if naive_timestamps:
        stamped = np.flatnonzero(offsets.notna().to_numpy())
        if stamped.size:
            row = int(stamped[0])
            distinct = sorted(set(offsets.dropna()))
            kind = "one fixed offset" if len(distinct) == 1 else f"{len(distinct)} different offsets"
            raise ValueError(
                f"Load profile {csv_file} has {stamped.size} timestamps with a UTC offset, {kind} "
                f"({', '.join(distinct)}; first at data row {row}: {timestamps.iloc[row]!r}). A dated E-REDES "
                "file needs naive civil timestamps, the local wall-clock start of each interval, so each "
                "row keeps its civil date. Remove the offsets, or convert the E-REDES publication with "
                "tools/convert_eredes_profiles.py from the BREOS source tree; pip does not install it."
            )
    malformed = np.flatnonzero(iso.isna().to_numpy())
    if malformed.size:
        row = int(malformed[0])
        raise ValueError(
            f"Load profile {csv_file} has {malformed.size} timestamps that do not parse "
            f"(first at data row {row}: {timestamps.iloc[row]!r})."
        )
    return iso, not offsets.notna().any()


def scale_to_annual_consumption(
    load_df: pd.DataFrame, annual_consumption_kwh: float, column: str = "Electrical Consumption [W]"
) -> None:
    """
    Scale load profile to match target annual consumption.

    Modifies the DataFrame in place.

    Args:
        load_df: DataFrame with load data (in W)
        annual_consumption_kwh: Target annual consumption in kWh
        column: Name of the consumption column
    """
    hours_per_step = 1.0
    if isinstance(load_df.index, pd.DatetimeIndex) and len(load_df) > 1:
        hours_per_step = (load_df.index[1] - load_df.index[0]).total_seconds() / 3600

    # Current annual in Wh (power * hours_per_step)
    current_annual_wh = load_df[column].sum() * hours_per_step

    target_annual_wh = annual_consumption_kwh * 1000

    if current_annual_wh <= 0:
        if target_annual_wh > 0:
            raise ValueError(
                f"The load profile has no energy, so it cannot be scaled to {annual_consumption_kwh:g} kWh a year. "
                "Check the file's values, column and unit."
            )
        return
    load_df[column] *= target_annual_wh / current_annual_wh


def _resample_load_to_15min(df: pd.DataFrame) -> pd.DataFrame:
    """Resample hourly mean load to 15-minute steps, keeping each hour's mean.

    Each row is the mean power over the hour that starts at its label. The
    values are placed at the middle of their hour, interpolated with Makima
    at the middle of each quarter-hour, clipped at zero, and then scaled per
    hour so the four quarter-hours average exactly to the source value. The
    energy of every hour, and so of the year, is unchanged.
    """
    from scipy.interpolate import Akima1DInterpolator

    if len(df.index) > 1 and not np.all(df.index[1:] - df.index[:-1] == pd.Timedelta(hours=1)):
        raise ValueError("Hourly load must have a regular hourly index to resample to 15 minutes")
    target_index = pd.date_range(start=df.index[0], periods=4 * len(df.index), freq="15min", name=df.index.name)
    x_source = _datetime_index_seconds(cast(pd.DatetimeIndex, df.index)) + 1800.0
    x_target = _datetime_index_seconds(target_index) + 450.0
    # Makima does not extrapolate: the first and last quarter-hours outside
    # the span of hour midpoints hold the edge hour's value.
    x_target = np.clip(x_target, x_source[0], x_source[-1])

    df_15min = pd.DataFrame(index=target_index)
    for col in df.columns:
        hourly = df[col].to_numpy(dtype=float)
        if len(hourly) > 1:
            quarters = Akima1DInterpolator(x_source, hourly, method="makima")(x_target)
        else:
            quarters = np.repeat(hourly, 4)
        blocks = np.clip(quarters, 0.0, None).reshape(len(hourly), 4)
        block_means = blocks.mean(axis=1)
        scalable = block_means > 0.0
        blocks[scalable] *= (hourly[scalable] / block_means[scalable])[:, None]
        blocks[~scalable] = hourly[~scalable, None]
        df_15min[col] = blocks.reshape(-1)
    return df_15min

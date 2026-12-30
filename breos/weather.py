"""
Weather data fetching and processing module.

This module handles:
- Fetching TMY (Typical Meteorological Year) data from PVGIS
- Fetching historical weather data from Open-Meteo
- Converting between hourly and 15-minute resolutions using Makima interpolation
"""

import calendar
import hashlib
import json
import logging
import os
import re
import warnings
from collections.abc import Hashable, Iterable
from copy import deepcopy
from datetime import timedelta
from datetime import timezone as fixed_offset_zone
from importlib import import_module
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, cast

import numpy as np
import pandas as pd
import pvlib
from pvlib.location import Location

from breos._sun_cache import sun_frame
from breos._timestamps import TimestampFormatError, iso_timestamp_text
from breos._weather_cache import cached_weather
from breos.constants import (
    DEFAULT_INDOOR_CEILING_C,
    DEFAULT_INDOOR_COUPLING_ALPHA,
    DEFAULT_INDOOR_FLOOR_C,
    DEFAULT_INDOOR_MODEL_ENABLED,
    DEFAULT_INDOOR_SETPOINT_C,
)
from breos.utils import (
    _datetime_index_seconds,
    dominant_year,
    find_irradiance_column,
    find_met_column,
    get_hours_per_step,
    ghi_only_hint,
    irradiance_component,
    is_leap_year,
    normalise_frequency,
    remap_datetime_index_years,
    safe_path_slug,
)

logger = logging.getLogger(__name__)

IRRADIANCE_RESAMPLING_POLICIES = ("auto", "clear_sky", "clear_sky_energy_conserving", "quadrature")

# Conservative tolerances for measured irradiance, in W/m² except the fraction.
IRRADIANCE_LOW_GHI = 1.0
IRRADIANCE_LOW_GHI_MAX_DHI = 20.0
IRRADIANCE_ABSOLUTE_TOLERANCE = 50.0
IRRADIANCE_RELATIVE_TOLERANCE = 0.10


def validate_weather_irradiance(weather: pd.DataFrame, irradiance: dict[str, np.ndarray] | None = None) -> None:
    """Refuse non-finite components and gross GHI/DHI inconsistencies.

    Validate only the components present, without changing the frame. PV
    extraction can pass its already converted arrays under their actual column
    names; resampling and horizon processing validate source columns directly.
    Night rows follow the same policy as daylight rows.

    The GHI/DHI rule checks source data. Weather whose metadata records that
    :func:`resample_to_15min` produced it skips that rule, because the
    resampler reconstructs GHI and DHI separately and can break it on a few
    steps although its hourly source passed; the source was checked before
    resampling. Non-finite values are refused in every frame.
    """
    if irradiance is None:
        irradiance = {
            str(column): pd.to_numeric(weather[column], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            for column in weather.columns
            if irradiance_component(column) is not None
        }
    for column, values in irradiance.items():
        bad = ~np.isfinite(values)
        if bad.any():
            raise ValueError(
                f"weather column {column!r} has {int(bad.sum())} values that are not finite numbers "
                f"(first at {weather.index[int(np.flatnonzero(bad)[0])]}). Fill them explicitly before computing PV."
            )

    metadata = weather.attrs.get(WEATHER_METADATA_KEY)
    if isinstance(metadata, dict) and "irradiance_resampling_method" in metadata:
        return
    ghi_column = find_irradiance_column(irradiance, "ghi")
    dhi_column = find_irradiance_column(irradiance, "dhi")
    if ghi_column is None or dhi_column is None:
        return
    ghi, dhi = irradiance[ghi_column], irradiance[dhi_column]
    tolerance = np.maximum(IRRADIANCE_ABSOLUTE_TOLERANCE, IRRADIANCE_RELATIVE_TOLERANCE * np.maximum(ghi, 0))
    bad = ((ghi <= IRRADIANCE_LOW_GHI) & (dhi > IRRADIANCE_LOW_GHI_MAX_DHI)) | (dhi - ghi > tolerance)
    if bad.any():
        first = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"weather columns {ghi_column!r} and {dhi_column!r} have {int(bad.sum())} rows with inconsistent "
            f"irradiance (first at {weather.index[first]}: GHI={ghi[first]:g}, DHI={dhi[first]:g} W/m²). "
            "DHI must not exceed GHI by more than max(50 W/m², 10% of GHI), or exceed 20 W/m² when GHI is "
            "at most 1 W/m². Repair these values explicitly before computing PV, preserving a regular time grid."
        )


def validate_irradiance_resampling(value: Any) -> str:
    """Validate the shared hourly-to-quarter-hour irradiance policy."""
    if value not in IRRADIANCE_RESAMPLING_POLICIES:
        raise ValueError("'irradiance_resampling' must be one of: " + ", ".join(IRRADIANCE_RESAMPLING_POLICIES))
    return str(value)


WEATHER_METADATA_KEY = "breos_weather_metadata"
_WEATHER_METADATA_SCHEMA_VERSION = 1


# Timestamp column names a weather or temperature CSV may use, in any case.
_DATE_COLUMNS = ("date", "datetime", "time")


def _find_date_column(columns: Iterable[Hashable]) -> Hashable | None:
    """Return the first column named like a timestamp, or None."""
    return next((column for column in columns if str(column).lower() in _DATE_COLUMNS), None)


def _unknown_horizon_metadata(provider: str | None = None) -> dict[str, str | None]:
    """Return the conservative horizon state for weather of unknown provenance."""
    return {"status": "unknown", "provider": provider, "profile": None}


def _weather_metadata_sidecar_path(filepath: str | os.PathLike[str]) -> Path:
    """Return the stable metadata sidecar path for a weather CSV."""
    return Path(f"{os.fspath(filepath)}.metadata.json")


def _weather_file_sha256(filepath: str | os.PathLike[str]) -> str:
    with open(filepath, "rb") as weather_file:
        return hashlib.file_digest(weather_file, "sha256").hexdigest()


def _json_default(value: Any) -> Any:
    """Convert common scientific scalar types used by provider metadata."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def save_weather_csv(weather: pd.DataFrame, filepath: str | os.PathLike[str]) -> None:
    """Write a weather CSV and its content-bound provenance sidecar."""
    weather.to_csv(filepath)
    payload = {
        "schema_version": _WEATHER_METADATA_SCHEMA_VERSION,
        "weather_sha256": _weather_file_sha256(filepath),
        WEATHER_METADATA_KEY: deepcopy(weather.attrs.get(WEATHER_METADATA_KEY, {})),
    }
    sidecar_path = _weather_metadata_sidecar_path(filepath)
    with open(sidecar_path, "w", encoding="utf-8") as sidecar:
        json.dump(payload, sidecar, indent=2, sort_keys=True, default=_json_default)
        sidecar.write("\n")


def _load_weather_metadata_sidecar(filepath: str | os.PathLike[str], weather_sha256: str) -> dict[str, Any] | None:
    """Load metadata only when its sidecar schema and CSV digest are valid."""
    sidecar_path = _weather_metadata_sidecar_path(filepath)
    if not sidecar_path.is_file():
        return None

    try:
        with open(sidecar_path, encoding="utf-8") as sidecar:
            payload = json.load(sidecar)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Ignoring unreadable weather metadata sidecar %s: %s", sidecar_path, exc)
        return None

    if not isinstance(payload, dict) or payload.get("schema_version") != _WEATHER_METADATA_SCHEMA_VERSION:
        logger.warning("Ignoring weather metadata sidecar with unsupported schema: %s", sidecar_path)
        return None
    if payload.get("weather_sha256") != weather_sha256:
        logger.warning("Ignoring weather metadata sidecar whose CSV digest does not match: %s", sidecar_path)
        return None

    metadata = payload.get(WEATHER_METADATA_KEY)
    if not isinstance(metadata, dict):
        logger.warning("Ignoring weather metadata sidecar without a metadata object: %s", sidecar_path)
        return None
    return metadata


def warn_if_naive_weather_timestamps(timestamps: pd.DatetimeIndex, metadata: dict[str, Any], label: str) -> None:
    """Log a warning when weather timestamps carry no timezone BREOS knows of.

    Naive weather timestamps are read as UTC. That is right for files BREOS
    wrote itself, whose metadata records ``timestamp_timezone``, but a file on
    a local clock would shift the sun by its UTC offset.
    """
    if timestamps.tz is None and not metadata.get("timestamp_timezone"):
        logger.warning(
            "%s has timestamps without a timezone; BREOS reads them as UTC. If they are local clock "
            "times, the sun is shifted by the UTC offset: write them with their offset "
            "(for example 2025-01-01T00:00+00:00).",
            label,
        )


def weather_metadata(weather: pd.DataFrame) -> dict[str, Any]:
    """Return a detached copy of BREOS weather provenance."""
    metadata = weather.attrs.get(WEATHER_METADATA_KEY, {})
    return deepcopy(metadata) if isinstance(metadata, dict) else {}


def _weather_file_sidecar(filepath: str | os.PathLike[str]) -> tuple[str, str, dict[str, Any] | None]:
    """Return a weather file's absolute path, digest and validated sidecar metadata."""
    path = os.path.abspath(os.fspath(filepath))
    sha256 = _weather_file_sha256(path)
    return path, sha256, _load_weather_metadata_sidecar(path, sha256)


def weather_file_metadata(filepath: str | os.PathLike[str]) -> dict[str, Any]:
    """Return validated sidecar metadata plus the bound file path and digest."""
    path, sha256, persisted = _weather_file_sidecar(filepath)
    metadata = deepcopy(persisted or {})
    if metadata.get("source") == "OpenMeteo_historical" and metadata.get("radiation_time_basis") == "instant":
        # Sidecars written before 0.6.0 predate the timing fields; their
        # Open-Meteo files are instant GMT samples.
        metadata.setdefault("timestamp_label_basis", "instant")
        metadata.setdefault("timestamp_timezone", "GMT")
        metadata.setdefault("irradiance_time_offset_hours", 0.0)
    metadata.update({"path": path, "sha256": sha256})
    return metadata


def _normalised_horizon_metadata(horizon: Any) -> dict[str, Any]:
    """Return a horizon record with a known status, or the unknown record.

    A record without a known ``status`` is treated as unknown. A known one is
    copied, with ``provider`` and ``profile`` filled in as ``None`` if absent.
    """
    if not isinstance(horizon, dict) or horizon.get("status") not in {"applied", "not_applied", "unknown"}:
        return _unknown_horizon_metadata()
    horizon = deepcopy(horizon)
    horizon.setdefault("provider", None)
    horizon.setdefault("profile", None)
    return horizon


def _representative_time_offset(
    metadata: dict[str, Any], step: pd.Timedelta, *, require_metadata: bool
) -> pd.Timedelta:
    basis = metadata.get("radiation_time_basis")
    if basis == "instant":
        return pd.Timedelta(hours=float(metadata.get("irradiance_time_offset_hours", 0.0)))
    if basis == "interval_mean":
        label_basis = metadata.get("timestamp_label_basis")
        if label_basis == "left":
            return step / 2
        if label_basis == "right":
            return -step / 2
        raise ValueError("interval-mean weather metadata requires timestamp_label_basis='left' or 'right'")
    if require_metadata:
        raise ValueError(
            "solar_position='weather' requires radiation_time_basis metadata ('instant' or 'interval_mean')"
        )
    return pd.Timedelta(0)


def weather_representative_time_offset(weather: pd.DataFrame, freq: str) -> pd.Timedelta:
    """Return the solar-position offset implied by the weather timestamps."""
    step = pd.Timedelta(hours=get_hours_per_step(freq))
    return _representative_time_offset(weather_metadata(weather), step, require_metadata=True)


def _is_missing_leap_day(before: pd.Timestamp, after: pd.Timestamp, step: pd.Timedelta) -> bool:
    """Whether right labels ``before`` and ``after`` skip exactly the intervals that start on a 29 February."""
    return (
        before.month == 2
        and before.day == 29
        and before == before.normalize()
        and after - step == before + pd.Timedelta(days=1)
    )


def _timestamps(frame: pd.Series | pd.DataFrame) -> pd.DatetimeIndex:
    """``frame``'s index, which the caller has already checked holds timestamps."""
    return cast(pd.DatetimeIndex, frame.index)


def relabel_right_labeled_interval_means(weather: pd.DataFrame) -> pd.DataFrame:
    """Move right-labeled interval means to the start of their source interval.

    The step is the most common interval. The only gap allowed is a whole
    missing 29 February (its intervals start on that day, on the index's own
    clock), as a 365-day pipeline leaves; :func:`fill_leap_day` fills it later
    from 28 February, as for a TMY. Any other uneven step is refused with the
    rows around it named (#516).
    """
    return _relabel_right_labeled(weather, check_steps=True)


def _relabel_right_labeled(weather: pd.DataFrame, *, check_steps: bool) -> pd.DataFrame:
    """:func:`relabel_right_labeled_interval_means`, or the same shift without its step check.

    A file of many years is shifted unchecked: its gaps concern only the years
    they fall in, which are checked once it is split (#625).
    """
    metadata = weather_metadata(weather)
    if metadata.get("radiation_time_basis") != "interval_mean" or metadata.get("timestamp_label_basis") != "right":
        return weather.copy()
    if len(weather.index) < 2:
        raise ValueError("right-labeled interval weather needs at least two timestamps")
    index = weather.index
    intervals = index[1:] - index[:-1]
    step = pd.Series(intervals).mode().iloc[0]
    uneven = np.flatnonzero(intervals != step) if check_steps else np.empty(0, dtype=int)
    if len(uneven) and not (len(uneven) == 1 and _is_missing_leap_day(index[uneven[0]], index[uneven[0] + 1], step)):
        position = uneven[0]
        before, after = index[position], index[position + 1]
        gap = after - before
        problem = (
            f"{int(gap // step) - 1} steps are missing"
            if gap > step and gap % step == pd.Timedelta(0)
            else "the step changes"
        )
        raise ValueError(
            f"right-labeled interval weather must have a step of {step} throughout, but between {before} and {after} "
            f"{problem}. Only a whole missing 29 February is filled; supply the other rows."
        )
    relabeled = weather.copy()
    relabeled.index = relabeled.index - step
    metadata["timestamp_label_basis"] = "left"
    metadata["source_timestamp_label_basis"] = "right"
    metadata["timestamp_relabel_shift_seconds"] = -float(step.total_seconds())
    relabeled.attrs[WEATHER_METADATA_KEY] = metadata
    return relabeled


def __getattr__(name: str) -> Any:
    """The optional Open-Meteo client packages, imported on first use: they take longer to load than BREOS."""
    if name in ("openmeteo_requests", "requests_cache"):
        return import_module(name)
    if name == "HAS_OPENMETEO":
        try:
            _openmeteo_packages()
        except ImportError:
            return False
        return True
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _openmeteo_packages() -> tuple[Any, ...]:
    """Return the client packages of :func:`_openmeteo_hourly`, or say how to install them."""
    try:
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry

        return import_module("openmeteo_requests"), import_module("requests_cache"), HTTPAdapter, Retry
    except ImportError as exc:
        raise ImportError(_OPENMETEO_IMPORT_HINT) from exc


def parse_weather_filename(filename: str) -> Optional[Dict[str, str]]:
    """
    Parse a weather filename following the convention:
    {location}_{type}_{yearstart}_{yearend}_{source}.csv

    A gzip-compressed file with the same name plus ``.gz`` also matches.

    Examples:
        porto_tmy_2005_2023_pvgis-sarah3.csv
        porto_tmy_2005_2023_pvgis-sarah3.csv.gz
        porto_historical_2005_2024_openmeteo.csv
        lisbon_tmy_2014_nsrdb.csv

    Returns:
        Dict with keys: location, type, year_start, year_end, source
        Returns None if filename doesn't match the convention.
    """
    basename = os.path.basename(filename)
    for extension in (".csv", ".csv.gz"):
        if basename.endswith(extension):
            name = basename[: -len(extension)]
            break
    else:
        return None

    # Pattern: location_type_yearstart_yearend_source
    # Source may contain hyphens (e.g., pvgis-sarah3)
    match = re.match(r"^(.+)_(tmy|historical)_(\d{4})_(\d{4})_([\w-]+)$", name)
    if match:
        return {
            "location": match.group(1),
            "type": match.group(2),
            "year_start": match.group(3),
            "year_end": match.group(4),
            "source": match.group(5),
        }

    # Pattern without year_end: location_type_year_source (e.g., lisbon_tmy_2014_nsrdb)
    match = re.match(r"^(.+)_(tmy|historical)_(\d{4})_([\w-]+)$", name)
    if match:
        return {
            "location": match.group(1),
            "type": match.group(2),
            "year_start": match.group(3),
            "year_end": match.group(3),
            "source": match.group(4),
        }

    return None


class AmbiguousWeatherError(ValueError):
    """Several local weather files match a :func:`load_weather` request.

    ``filenames`` lists the eligible files and ``sources`` their distinct
    filename sources, both sorted, so a caller can tell its own users how to
    narrow the selection.
    """

    def __init__(self, message: str, filenames: list[str], sources: list[str]) -> None:
        super().__init__(message)
        self.filenames = filenames
        self.sources = sources


def load_weather(
    location: str,
    data_type: Optional[str] = None,
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    source: Optional[str] = None,
    weather_dir: str = "weather/",
) -> Optional[pd.DataFrame]:
    """
    Smart weather loading: scan local files for matching weather data.

    Searches the weather directory for files matching the naming convention,
    filters by location/type/source, and checks date coverage. If a file
    covers the requested range (e.g., requesting 2008-2010 and a 2005-2024
    file exists), subsets it automatically.

    Args:
        location: Location name (e.g., 'porto', 'lisbon')
        data_type: 'tmy' or 'historical' (None = any)
        start_year: Start year for date coverage check
        end_year: End year for date coverage check
        source: Data source filter (e.g., 'openmeteo', 'pvgis-sarah3')
        weather_dir: Directory to scan for weather files

    Returns:
        DataFrame if one matching file is found, None if no file matches or
        covers the requested range.

    Raises:
        AmbiguousWeatherError: If multiple files match the filters and date
            range. Set ``data_type`` or ``source`` to narrow the selection, or
            leave one matching file in ``weather_dir``. It subclasses
            ``ValueError``.
    """
    if not os.path.isdir(weather_dir):
        return None

    candidates = []
    for fname in os.listdir(weather_dir):
        parsed = parse_weather_filename(fname)
        if parsed is None:
            continue
        if parsed["location"] != location:
            continue
        if data_type is not None and parsed["type"] != data_type:
            continue
        if source is not None and parsed["source"] != source:
            continue
        parsed["filepath"] = os.path.join(weather_dir, fname)
        candidates.append(parsed)

    if not candidates:
        return None

    # If a date range is specified, historical files must cover it. TMY files
    # remain eligible because they represent a typical year rather than a
    # dated range; an uncovered historical file is never a fallback.
    if start_year is not None and end_year is not None:
        candidates = [
            candidate
            for candidate in candidates
            if candidate["type"] == "tmy"
            or (int(candidate["year_start"]) <= start_year and int(candidate["year_end"]) >= end_year)
        ]

    if not candidates:
        return None
    if len(candidates) > 1:
        filenames = sorted(os.path.basename(candidate["filepath"]) for candidate in candidates)
        sources = sorted({candidate["source"] for candidate in candidates})
        raise AmbiguousWeatherError(
            f"Multiple weather files match location {location!r} and the requested filters: "
            f"{', '.join(filenames)}. "
            "Set data_type or source to narrow the selection, or leave one matching file in weather_dir.",
            filenames=filenames,
            sources=sources,
        )

    best = candidates[0]
    filepath = best["filepath"]

    logger.info("Found local weather file: %s", filepath)

    df = _read_weather_frame(filepath)
    parsed_filename = {key: value for key, value in best.items() if key != "filepath"}
    df.attrs[WEATHER_METADATA_KEY] = _local_weather_metadata(filepath, parsed_filename)

    # Subset by year range for historical data. A row belongs to the year its
    # interval starts in: a right-labelled interval mean stamped at midnight
    # on 1 January is the last hour of the year before.
    if best["type"] == "historical" and start_year is not None and end_year is not None:
        file_start = int(best["year_start"])
        file_end = int(best["year_end"])
        if file_start < start_year or file_end > end_year:
            starts = cast(
                pd.DatetimeIndex, _relabel_right_labeled(df, check_steps=False).index if len(df) > 1 else df.index
            )
            mask = (starts.year >= start_year) & (starts.year <= end_year)
            df = df.loc[mask]
            logger.info("Subset to %s-%s (%d rows)", start_year, end_year, len(df))

    return df


def read_weather_csv(filepath: str | os.PathLike[str]) -> pd.DataFrame:
    """Read one weather CSV, whatever its name, with its provenance.

    The file has the layout :func:`load_weather` reads and
    :func:`save_weather_csv` writes: a timestamp first column, then the
    irradiance and temperature columns. A gzip-compressed ``.csv.gz`` is read
    as it is. The weather metadata records the file's absolute path and
    SHA-256 digest, and the contents of a ``<file>.metadata.json`` sidecar
    whose digest matches the file.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    df = _read_weather_frame(filepath)
    df.attrs[WEATHER_METADATA_KEY] = _local_weather_metadata(filepath)
    return df


# A UTC offset at the end of an ISO 8601 timestamp: Z, +01, +0100 or +01:00.
_TRAILING_UTC_OFFSET = r"(?:[Zz]|[+-]\d{2}(?::?\d{2})?)$"


def _parse_weather_timestamps(values: Any, *, mixed_offsets: str = "utc") -> pd.DatetimeIndex:
    """Parse the timestamp text of a weather file.

    The column holds one date format: ISO 8601, as BREOS writes it, or one
    that :func:`breos._timestamps.iso_timestamp_text` reads. Offsets that
    change within the file,
    such as local times across a DST change, are read as instants: in UTC
    with ``mixed_offsets="utc"``, or with ``"new_year"`` on the fixed clock of
    the offset in force in January, so each civil year starts at 1 January
    00:00 and the file splits into years as one written at that offset would.
    Values that are not text, such as a row-number column, raise ``TypeError``.
    """
    if not pd.api.types.is_string_dtype(values) and not pd.api.types.is_object_dtype(values):
        raise TypeError("weather timestamps must be text")
    try:
        return _parse_iso_timestamps(values, mixed_offsets)
    except ValueError:
        text = iso_timestamp_text(values)
        if text is None:
            raise
    return _parse_iso_timestamps(text, mixed_offsets)


def _parse_iso_timestamps(values: Any, mixed_offsets: str) -> pd.DatetimeIndex:
    """Parse ISO 8601 text; see :func:`_parse_weather_timestamps`."""
    with warnings.catch_warnings():
        # pandas 2 warns, and builds an object index, where pandas 3 raises.
        warnings.filterwarnings("error", message=".*mixed time zones.*", category=FutureWarning)
        try:
            return pd.DatetimeIndex(pd.to_datetime(values, format="ISO8601"))
        except (ValueError, FutureWarning):
            pass
    instants = pd.DatetimeIndex(pd.to_datetime(values, format="ISO8601", utc=True))
    if mixed_offsets == "new_year":
        text = pd.Series(values, dtype="string").str.strip()
        wall = pd.to_datetime(text.str.replace(_TRAILING_UTC_OFFSET, "", regex=True), format="ISO8601")
        offsets = pd.Series(wall.to_numpy() - instants.tz_localize(None).to_numpy())
        january = offsets[(wall.dt.month == 1).to_numpy()]
        new_year = (january if len(january) else offsets).mode().iloc[0]
        return instants.tz_convert(fixed_offset_zone(pd.Timedelta(new_year).to_pytimedelta()))
    return instants


def _index_on_timestamps(df: pd.DataFrame, column: Hashable, **parse: Any) -> pd.DataFrame:
    """``df`` indexed by the timestamps in ``column``.

    A leading row-number column, as ``to_csv`` writes by default, is dropped.
    A timestamp column without a header leaves the index unnamed.
    """
    index = _parse_weather_timestamps(df[column], **parse)
    unnamed = str(column).startswith("Unnamed: ")
    index.name = None if unnamed else column
    drop = [column]
    first = df.columns[0]
    if first != column and str(first).startswith("Unnamed: ") and pd.api.types.is_integer_dtype(df[first]):
        drop.append(first)
    return df.drop(columns=drop).set_axis(index)


def _read_weather_frame(filepath: str | os.PathLike[str]) -> pd.DataFrame:
    """Read a weather CSV into a frame indexed by its timestamps.

    The timestamps are the first column, or else the first column named like
    one (``date``, ``datetime``, ``time``). A file with neither raises
    ``ValueError``.
    """
    df = pd.read_csv(filepath)
    try:
        return _index_on_timestamps(df, df.columns[0])
    except (ValueError, TypeError, IndexError) as exc:
        date_col = _find_date_column(df.columns)
        if isinstance(exc, TimestampFormatError) and date_col in (None, df.columns[0]):
            raise ValueError(f"Weather file {filepath}: {exc}") from exc
        if date_col is None:
            raise ValueError(
                f"Weather file {filepath} has no timestamps: its first column, or a column named "
                f"{', '.join(_DATE_COLUMNS)}, must hold them"
            ) from None
        try:
            return _index_on_timestamps(df, date_col)
        except TimestampFormatError as exc:
            raise ValueError(f"Weather file {filepath}: {exc}") from exc


def _local_weather_metadata(
    filepath: str | os.PathLike[str], parsed_filename: dict[str, str] | None = None
) -> dict[str, Any]:
    """The weather metadata of a local file: its path, digest and validated sidecar."""
    path, sha256, persisted_metadata = _weather_file_sidecar(filepath)
    metadata = dict(persisted_metadata or {})
    upstream_source = metadata.get("source")
    metadata.update({"source": "local_file", "path": path, "sha256": sha256})
    if parsed_filename is not None:
        metadata["parsed_filename"] = parsed_filename
    metadata["horizon"] = _normalised_horizon_metadata(metadata.get("horizon"))
    if persisted_metadata is not None:
        if upstream_source is not None:
            metadata["upstream_source"] = upstream_source
        metadata["metadata_sidecar"] = str(_weather_metadata_sidecar_path(path))
    return metadata


def fill_leap_day(weather: pd.DataFrame) -> pd.DataFrame:
    """Give one year of weather on a leap-year calendar its 29 February.

    A TMY has 8,760 hours, so restamped onto a leap year it has no 29
    February and 1 March follows 28 February directly. The load profile fills
    that day with a copy of 28 February, and so does this, so weather, PV,
    battery temperature and load all cover the leap year's 8,784 hours. The
    day is taken on the index's own clock, which for a PVGIS TMY is the
    location's fixed offset. The weather metadata records the fill.

    A frame that is not in a leap year, or already has 29 February, is
    returned unchanged.
    """
    index = weather.index
    if not isinstance(index, pd.DatetimeIndex) or index.empty:
        return weather
    year = dominant_year(index)
    if not is_leap_year(year):
        return weather
    february = index.month == 2
    if (february & (index.day == 29)).any():
        return weather
    source = weather[february & (index.day == 28) & (index.year == year)]
    if source.empty:
        return weather

    leap_day = source.copy()
    leap_day.index = source.index + pd.Timedelta(days=1)
    filled = pd.concat([weather, leap_day]).sort_index()
    filled.attrs = deepcopy(weather.attrs)
    metadata = filled.attrs.get(WEATHER_METADATA_KEY)
    if isinstance(metadata, dict):
        metadata["leap_day"] = {"year": year, "filled_from": f"{year}-02-28"}
    return filled


def _timezone_at(latitude: float, longitude: float) -> Optional[str]:
    from timezonefinder import TimezoneFinder

    return TimezoneFinder().timezone_at(lat=latitude, lng=longitude)


def standard_utc_offset(latitude: float, longitude: float, timezone: Optional[str], year: int) -> timedelta:
    """The UTC offset on 1 January of ``year`` in ``timezone``, which is looked up from the coordinates if None."""
    # Use the year's first real instant when local New Year midnight is skipped or repeated.
    start = pd.Timestamp(f"{year}-01-01").tz_localize(
        timezone or _timezone_at(latitude, longitude), nonexistent="shift_forward", ambiguous=True
    )
    return cast(timedelta, start.utcoffset())


def fetch_tmy_weather_data(
    latitude: float,
    longitude: float,
    sample_year: Optional[int] = 2025,
    timezone: Optional[str] = None,
    save_to_file: bool = False,
    use_horizon: bool = True,
) -> Tuple[pd.DataFrame, dict]:
    """
    Fetch Typical Meteorological Year (TMY) weather data from PVGIS.

    The data are hourly. For 15-minute steps, pass them to
    :func:`resample_to_15min`. A download is kept for 90 days in the user's
    cache folder, and the same request then needs no network; see
    ``breos cache``. The metadata's ``retrieval`` records whether the data
    came from ``"cache"`` or ``"download"``, and when PVGIS sent them.

    Args:
        latitude: Latitude of the location
        longitude: Longitude of the location
        sample_year: Year to use for index (default: 2025). Set to None to keep original TMY index.
            For a leap year the TMY is fetched on the preceding year's
            calendar, restamped, and given a 29 February copied from 28
            February (see :func:`fill_leap_day`).
        timezone: Timezone string used to determine the location's whole-hour
            UTC offset (offset taken at Jan 1 of sample_year, i.e. standard
            time for northern-hemisphere locations). Auto-detected if None.
            Fractional-hour offsets are rejected because pvlib's PVGIS TMY
            row-roll interface accepts whole hours only.
        save_to_file: Whether to save the data to CSV
        use_horizon: Whether PVGIS should apply its terrain-horizon profile.
            Defaults to True, preserving the historical BREOS behavior.

    Returns:
        Tuple of (tmy_data DataFrame, metadata dict). When sample_year is set,
        the index is fixed-offset local time starting at local midnight of
        Jan 1; rows are rolled (not relabeled) so each timestamp remains the
        correct UTC instant for its irradiance values.

    Raises:
        ValueError: If the selected timezone has a fractional-hour UTC offset.
    """
    roll_utc_offset = None
    coerce_year = sample_year
    if sample_year is not None:
        # pvlib coerces the 8,760 TMY hours onto one calendar year, which
        # must not be a leap year. Fetch a leap year on the preceding year's
        # calendar and restamp it below.
        if is_leap_year(sample_year):
            coerce_year = sample_year - 1

        timezone = timezone or _timezone_at(latitude, longitude)
        offset_hours = standard_utc_offset(latitude, longitude, timezone, sample_year).total_seconds() / 3600
        if not float(offset_hours).is_integer():
            raise ValueError(
                "PVGIS TMY coercion cannot safely roll a fractional-hour timezone "
                f"({timezone}: UTC{offset_hours:+g}). Set sample_year=None to keep the "
                "provider's UTC index, or supply separately prepared local weather."
            )
        roll_utc_offset = int(offset_hours)

    # PVGIS returns UTC-ordered rows. roll_utc_offset/coerce_year make pvlib
    # roll the data so the series starts at local midnight of sample_year
    # while keeping each row's timestamp the correct UTC instant — never
    # relabel the UTC-ordered rows with local-time labels.
    request: Dict[str, Any] = {
        "outputformat": "json",
        # Plain types, since the cache writes the request as JSON.
        "usehorizon": bool(use_horizon),
        "map_variables": True,
        "url": "https://re.jrc.ec.europa.eu/api/v5_3/",
        "roll_utc_offset": roll_utc_offset,
        "coerce_year": None if coerce_year is None else int(coerce_year),
    }

    def download() -> Tuple[pd.DataFrame, dict]:
        import requests

        try:
            return pvlib.iotools.get_pvgis_tmy(latitude, longitude, timeout=120, **request)
        except KeyError as exc:  # pvlib expects a "message" in every error, and PVGIS does not always send one
            raise requests.HTTPError(f"PVGIS sent an answer without {exc}") from exc

    tmy_data, metadata, retrieval = cached_weather(
        # pvlib parses the response, so another version of it downloads again.
        {**request, "latitude": float(latitude), "longitude": float(longitude), "pvlib": pvlib.__version__},
        download,
    )

    irradiance_offset = float(metadata.get("inputs", {}).get("location", {}).get("irradiance_time_offset", 0.0))
    tmy_data.attrs[WEATHER_METADATA_KEY] = {
        "source": "PVGIS_TMY",
        "api_metadata": metadata,
        "raw_radiation_variables": ["G(h)", "Gb(n)", "Gd(h)"],
        "stored_radiation_variables": ["ghi", "dni", "dhi"],
        "radiation_time_basis": "instant",
        "timestamp_label_basis": "provider_hour",
        "timestamp_timezone": "UTC",
        "irradiance_time_offset_hours": irradiance_offset,
        "horizon": {
            "status": "applied" if use_horizon else "not_applied",
            "provider": "pvgis",
            "profile": "provider_default" if use_horizon else None,
        },
        "retrieval": retrieval,
    }

    if sample_year is not None and coerce_year is not None and coerce_year != sample_year:
        attrs = deepcopy(tmy_data.attrs)
        tmy_data = tmy_data.copy()
        tmy_data.index = tmy_data.index + pd.DateOffset(years=sample_year - coerce_year)
        tmy_data.attrs = attrs
        tmy_data = fill_leap_day(tmy_data)

    if save_to_file:
        # Encode metadata in filename: {location}_tmy_{year_min}_{year_max}_{db}.csv
        try:
            inputs = metadata.get("inputs", {})
            meta_loc = inputs.get("location", {})
            rad_db = inputs.get("meteo_data", {}).get("radiation_db", "unknown")
            year_min = inputs.get("meteo_data", {}).get("year_min", "unknown")
            year_max = inputs.get("meteo_data", {}).get("year_max", "unknown")
            # Derive location name from coordinates (fallback)
            loc_name = f"lat{meta_loc.get('latitude', latitude):.0f}_lon{meta_loc.get('longitude', longitude):.0f}"
            db_slug = f"pvgis-{rad_db.lower()}" if rad_db != "unknown" else "pvgis"
            filename = f"weather/{loc_name}_tmy_{year_min}_{year_max}_{db_slug}.csv"
        except (KeyError, AttributeError):
            filename = f"weather/tmy_data_{sample_year if sample_year else 'original'}_h.csv"
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        save_weather_csv(tmy_data, filename)
        logger.info("Saved TMY data and provenance sidecar to %s", filename)

    return tmy_data, metadata


# Open-Meteo hourly fields of a weather file, as BREOS names them.
_OPENMETEO_METEO_FIELDS = ("temperature_2m", "wind_speed_10m")
_OPENMETEO_RADIATION_FIELDS = (
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
    "direct_normal_irradiance",
)
FORECAST_ARCHIVE_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
SATELLITE_ARCHIVE_URL = "https://satellite-api.open-meteo.com/v1/archive"
HISTORICAL_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

# Seconds to wait for the server to connect or to send the next bytes. Without
# it, a server that accepts the connection and never answers hangs the caller.
_OPENMETEO_TIMEOUT_S = 120


_OPENMETEO_IMPORT_HINT = (
    "openmeteo_requests is required to fetch Open-Meteo weather. Install with: pip install 'breos[weather]'"
)


def _openmeteo_hourly(url: str, request: dict[str, Any], names: Sequence[str]) -> pd.DataFrame:
    """One Open-Meteo request's hourly variables, as ``names`` in request order, indexed by ``date``.

    The client caches responses in ``.cache.sqlite`` in the working directory
    for 30 days, so a bad response is not served forever, and retries server
    errors. A request that stalls for ``_OPENMETEO_TIMEOUT_S`` seconds fails
    instead of waiting forever.
    """
    openmeteo_requests, requests_cache, HTTPAdapter, Retry = _openmeteo_packages()
    cache_session = requests_cache.CachedSession(".cache", expire_after=timedelta(days=30))
    retries = Retry(total=5, backoff_factor=0.2, status_forcelist=[500, 502, 503, 504])
    cache_session.mount("https://", HTTPAdapter(max_retries=retries))
    cache_session.mount("http://", HTTPAdapter(max_retries=retries))
    hourly = (
        openmeteo_requests.Client(session=cache_session)
        .weather_api(url, params=request, timeout=_OPENMETEO_TIMEOUT_S)[0]
        .Hourly()
    )
    index = pd.date_range(
        start=pd.to_datetime(hourly.Time(), unit="s"),
        end=pd.to_datetime(hourly.TimeEnd(), unit="s"),
        freq=pd.Timedelta(seconds=hourly.Interval()),
        inclusive="left",
        name="date",
    )
    return pd.DataFrame({name: hourly.Variables(i).ValuesAsNumpy() for i, name in enumerate(names)}, index=index)


def fetch_weather_data(
    latitude: float,
    longitude: float,
    start_date: str,
    end_date: str,
    freq: str = "h",
    save_to_file: bool = True,
    location_name: Optional[str] = None,
    output_dir: str = "weather",
    radiation_time_basis: str = "interval_mean",
) -> pd.DataFrame:
    """
    Fetch historical weather data from the Open-Meteo API.

    Radiation can use Open-Meteo's preceding-hour means (the backwards-
    compatible default) or its instantaneous fields. The returned columns keep
    BREOS's established names in either case. Preceding-hour means are
    labelled at the end of their hour, so they run from ``start_date`` 01:00
    to the midnight after ``end_date``. Instantaneous values run from
    ``start_date`` 00:00 to ``end_date`` 23:00.

    Args:
        latitude: Latitude of the location
        longitude: Longitude of the location
        start_date: Start date in format 'YYYY-MM-DD'
        end_date: End date in format 'YYYY-MM-DD'
        freq: Output frequency ('h' for hourly, '15min' for 15-minute)
        save_to_file: Whether to save the data to CSV
        location_name: Location name for filename (e.g., 'porto'). If None, uses lat/lon.
        output_dir: Directory to save the file (default: 'weather')
        radiation_time_basis: ``"interval_mean"`` for the provider's
            preceding-hour means or ``"instant"`` for values at the label.

    Returns:
        DataFrame with weather variables

    Raises:
        ImportError: If openmeteo_requests is not installed

    Note:
        Responses are cached in a ``.cache.sqlite`` file created in the
        current working directory (30-day expiry). Delete it to force
        fresh API responses.
    """
    freq = normalise_frequency(freq)
    _openmeteo_packages()

    if radiation_time_basis not in {"interval_mean", "instant"}:
        raise ValueError("radiation_time_basis must be 'interval_mean' or 'instant'")
    radiation_suffix = "_instant" if radiation_time_basis == "instant" else ""
    hourly_fields = (
        ("temperature_2m", "temperature_2m"),
        ("wind_speed_10m", "wind_speed_10m"),
        (f"shortwave_radiation{radiation_suffix}", "shortwave_radiation"),
        (f"direct_radiation{radiation_suffix}", "direct_radiation"),
        (f"diffuse_radiation{radiation_suffix}", "diffuse_radiation"),
        (f"direct_normal_irradiance{radiation_suffix}", "direct_normal_irradiance"),
        (f"terrestrial_radiation{radiation_suffix}", "terrestrial_radiation"),
    )

    # Preceding-hour means are labelled at the end of their hour, so the
    # hours of [start_date, end_date] carry the labels from start_date 01:00
    # through the midnight after end_date. Fetch one extra day to get that
    # last label and trim to the requested hours below.
    right_labelled = radiation_time_basis == "interval_mean"
    first_label = pd.Timestamp(start_date)
    last_label = pd.Timestamp(end_date) + pd.Timedelta(days=1)
    request_end_date = last_label.strftime("%Y-%m-%d") if right_labelled else end_date

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": request_end_date,
        "hourly": [provider_name for provider_name, _output_name in hourly_fields],
        "wind_speed_unit": "ms",
        "timezone": "GMT",
    }
    hourly_dataframe = _openmeteo_hourly(
        HISTORICAL_ARCHIVE_URL, params, [output_name for _provider_name, output_name in hourly_fields]
    )
    if right_labelled:
        index = hourly_dataframe.index
        hourly_dataframe = hourly_dataframe[(index > first_label) & (index <= last_label)]
    hourly_dataframe.attrs[WEATHER_METADATA_KEY] = {
        "source": "OpenMeteo_historical",
        "provider_hourly_fields": [provider_name for provider_name, _output_name in hourly_fields],
        "raw_radiation_variables": [provider_name for provider_name, _output_name in hourly_fields[2:]],
        "stored_radiation_variables": [output_name for _provider_name, output_name in hourly_fields[2:]],
        "radiation_time_basis": radiation_time_basis,
        "timestamp_label_basis": "instant" if radiation_time_basis == "instant" else "right",
        "timestamp_timezone": "GMT",
        "irradiance_time_offset_hours": 0.0 if radiation_time_basis == "instant" else None,
        "horizon": _unknown_horizon_metadata("openmeteo"),
    }

    # Resample to 15-min if requested (pass location for clear-sky scaling)
    if freq == "15min":
        hourly_dataframe = resample_to_15min(hourly_dataframe, method="makima", latitude=latitude, longitude=longitude)

    if save_to_file:
        loc_slug = _location_slug(latitude, longitude, location_name)
        filename = os.path.join(output_dir, f"{loc_slug}_historical_{start_date[:4]}_{end_date[:4]}_openmeteo.csv")
        os.makedirs(output_dir, exist_ok=True)
        save_weather_csv(hourly_dataframe, filename)
        logger.info("Saved weather data and provenance sidecar to %s", filename)

    return hourly_dataframe


def _openmeteo_year(url: str, params: dict[str, Any], fields: Sequence[str], year: int) -> pd.DataFrame:
    """Hourly ``fields`` of one calendar year, right-labelled preceding-hour means in GMT.

    The year's hours carry the labels from 1 January 01:00 to the next
    1 January 00:00, so the request runs one day past the year's end.
    """
    request = {
        **params,
        "start_date": f"{year}-01-01",
        "end_date": f"{year + 1}-01-01",
        "hourly": list(fields),
        "timezone": "GMT",
        "wind_speed_unit": "ms",
    }
    frame = _openmeteo_hourly(url, request, fields)
    frame = frame[(frame.index > pd.Timestamp(f"{year}-01-01")) & (frame.index <= pd.Timestamp(f"{year + 1}-01-01"))]
    expected = pd.date_range(f"{year}-01-01 01:00", f"{year + 1}-01-01 00:00", freq="h")
    if not frame.index.equals(expected):
        raise ValueError(
            f"{url} returned {len(frame)} hours for {year}, not the {len(expected)} hourly labels from "
            f"{expected[0]} to {expected[-1]}"
        )
    return frame


def _openmeteo_file_metadata(source: str, fields: Sequence[str], extra: dict[str, Any]) -> dict[str, Any]:
    return {
        "source": source,
        "provider_hourly_fields": list(fields),
        "raw_radiation_variables": list(_OPENMETEO_RADIATION_FIELDS),
        "stored_radiation_variables": list(_OPENMETEO_RADIATION_FIELDS),
        "radiation_time_basis": "interval_mean",
        "timestamp_label_basis": "right",
        "timestamp_timezone": "GMT",
        "irradiance_time_offset_hours": None,
        "horizon": _unknown_horizon_metadata("openmeteo"),
        **extra,
    }


def _require_complete(frame: pd.DataFrame, what: str) -> None:
    missing = ~np.isfinite(frame.to_numpy(dtype=np.float64)).all(axis=1)
    if missing.any():
        first = frame.index[int(missing.argmax())]
        raise ValueError(
            f"{what} has {int(missing.sum())} hour(s) without data, the first labelled {first}; the archive may "
            "not cover the whole year yet. Choose another year."
        )


def _location_slug(latitude: float, longitude: float, location_name: Optional[str]) -> str:
    return safe_path_slug(location_name) if location_name else f"lat{latitude:.0f}_lon{longitude:.0f}"


def fetch_forecast_archive(
    latitude: float,
    longitude: float,
    year: int,
    *,
    leads: int = 7,
    model: str = "best_match",
    location_name: Optional[str] = None,
    output_dir: str = "weather",
    save_to_file: bool = True,
) -> dict[int, pd.DataFrame]:
    """Fetch one year of archived day-ahead forecast weather, one file per lead day.

    Reads the Open-Meteo Previous Runs archive, in which a field's
    ``_previous_dayK`` value is the value forecast K days before its valid
    hour. Lead file K holds those values for 2 m temperature, 10 m wind and
    the irradiance components, in the layout of :func:`fetch_weather_data`,
    so ``smart_charging.forecast_weather_files`` (ADR 0002 A20) reads it
    like a ``weather_file``. The archive starts in January 2024 for most
    models; a year it does not fully cover is refused.

    Returns:
        The weather of each lead day, keyed by lead day from 1.
    """
    if not 1 <= leads <= 7:
        raise ValueError("leads must be from 1 to 7: the archive keeps forecasts up to seven days old")
    fields = [*_OPENMETEO_METEO_FIELDS, *_OPENMETEO_RADIATION_FIELDS]
    requested = [f"{name}_previous_day{lead}" for lead in range(1, leads + 1) for name in fields]
    raw = _openmeteo_year(
        FORECAST_ARCHIVE_URL, {"latitude": latitude, "longitude": longitude, "models": model}, requested, year
    )
    slug = _location_slug(latitude, longitude, location_name)
    out = {}
    for lead in range(1, leads + 1):
        frame = raw[[f"{name}_previous_day{lead}" for name in fields]].copy()
        frame.columns = fields
        _require_complete(frame, f"The {model} forecast at lead day {lead}")
        frame.attrs[WEATHER_METADATA_KEY] = _openmeteo_file_metadata(
            "OpenMeteo_previous_runs",
            [f"{name}_previous_day{lead}" for name in fields],
            {
                "provider_api_request": {"endpoint": FORECAST_ARCHIVE_URL, "model": model, "year": year},
                "forecast_lead_days": lead,
                "latitude": latitude,
                "longitude": longitude,
            },
        )
        if save_to_file:
            os.makedirs(output_dir, exist_ok=True)
            path = os.path.join(output_dir, f"{slug}_forecast_lead{lead}_{year}_openmeteo-{safe_path_slug(model)}.csv")
            save_weather_csv(frame, path)
            logger.info("Saved lead-%d forecast weather and provenance sidecar to %s", lead, path)
        out[lead] = frame
    return out


def fetch_satellite_weather(
    latitude: float,
    longitude: float,
    year: int,
    *,
    satellite_model: str = "eumetsat_sarah3",
    location_name: Optional[str] = None,
    output_dir: str = "weather",
    save_to_file: bool = True,
) -> pd.DataFrame:
    """Fetch one year of satellite irradiance with reanalysis temperature and wind.

    Irradiance comes from the Open-Meteo satellite archive (EUMETSAT SARAH3
    by default), 2 m temperature and 10 m wind from its ERA5 archive, in the
    layout of :func:`fetch_weather_data`. It is actual weather to run with
    ``weather_file`` beside forecast weather from
    :func:`fetch_forecast_archive`. A year with missing hours is refused.
    """
    where = {"latitude": latitude, "longitude": longitude}
    radiation = _openmeteo_year(
        SATELLITE_ARCHIVE_URL, {**where, "models": satellite_model}, _OPENMETEO_RADIATION_FIELDS, year
    )
    meteo = _openmeteo_year(HISTORICAL_ARCHIVE_URL, {**where, "models": "era5"}, _OPENMETEO_METEO_FIELDS, year)
    frame = pd.concat([meteo, radiation], axis=1)
    _require_complete(frame, f"The {satellite_model} satellite and ERA5 weather")
    fields = [*_OPENMETEO_METEO_FIELDS, *_OPENMETEO_RADIATION_FIELDS]
    frame = frame[fields]
    frame.attrs[WEATHER_METADATA_KEY] = _openmeteo_file_metadata(
        "OpenMeteo_satellite",
        fields,
        {
            "provider_api_request": {
                "irradiance": {"endpoint": SATELLITE_ARCHIVE_URL, "model": satellite_model},
                "temperature_wind": {"endpoint": HISTORICAL_ARCHIVE_URL, "model": "era5"},
                "year": year,
            },
            "latitude": latitude,
            "longitude": longitude,
        },
    )
    if save_to_file:
        os.makedirs(output_dir, exist_ok=True)
        slug = _location_slug(latitude, longitude, location_name)
        path = os.path.join(output_dir, f"{slug}_satellite_{year}_openmeteo-{safe_path_slug(satellite_model)}.csv")
        save_weather_csv(frame, path)
        logger.info("Saved satellite weather and provenance sidecar to %s", path)
    return frame


def _require_regular_hourly_index(df_hourly: pd.DataFrame, policy: str) -> None:
    if len(df_hourly.index) > 1:
        intervals = df_hourly.index[1:] - df_hourly.index[:-1]
        if not np.all(intervals == pd.Timedelta(hours=1)):
            raise ValueError(f"irradiance_resampling={policy} requires a regular hourly index")


def _interpolate(x_original: np.ndarray, y_original: np.ndarray, x_target: np.ndarray, method: str) -> np.ndarray:
    """``y_original`` read at ``x_target`` with ``method``.

    Makima does not extrapolate, so target points before the first or after
    the last source point hold the edge value; the scipy ``interp1d`` kinds
    extrapolate.
    """
    from scipy.interpolate import Akima1DInterpolator, interp1d

    if method != "makima":
        return interp1d(x_original, y_original, kind=method, fill_value="extrapolate")(x_target)
    values = Akima1DInterpolator(x_original, y_original, method="makima")(x_target)
    values[x_target < x_original[0]] = y_original[0]
    values[x_target > x_original[-1]] = y_original[-1]
    return values


def _clear_sky_ratio_interpolation(
    x_original: np.ndarray,
    y_original: np.ndarray,
    source_clear_sky: np.ndarray,
    x_target: np.ndarray,
    target_clear_sky: np.ndarray,
    *,
    method: str,
    epsilon: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate one component's clear-sky ratio between its source points.

    Returns the reconstruction, before night is zeroed, negative overshoot
    clipped or DNI capped at the extraterrestrial normal irradiance, and the
    mask of target points the dawn/dusk linear fallback supplied.
    """
    k_hourly = np.clip(y_original / (source_clear_sky + epsilon), 0, None)
    reconstructed = _interpolate(x_original, k_hourly, x_target, method) * (target_clear_sky + epsilon)
    # Brackets are evaluated on representative times, including provider offsets.
    right = np.clip(np.searchsorted(x_original, x_target, side="right"), 1, len(x_original) - 1)
    left = right - 1
    fallback = (source_clear_sky[left] <= epsilon) | (source_clear_sky[right] <= epsilon)
    # Outside the source range use the edge point's support, not an
    # unrelated neighbouring hour; np.interp holds that edge value.
    fallback[x_target < x_original[0]] = source_clear_sky[0] <= epsilon
    fallback[x_target > x_original[-1]] = source_clear_sky[-1] <= epsilon
    reconstructed[fallback] = np.interp(x_target[fallback], x_original, y_original)
    return reconstructed, fallback


_QUADRATURE_SAMPLES_PER_STEP = 15  # one-minute samples per quarter-hour
_QUADRATURE_DARK_ZENITH = 95.0  # degrees; a step centred at a larger zenith is dark throughout


def _quadrature_irradiance(
    df_hourly: pd.DataFrame,
    irrad_col_map: dict[Hashable, str],
    site: Location,
    source_offset: pd.Timedelta,
    cs_hourly: pd.DataFrame,
    representative_times: pd.DatetimeIndex,
    step_zenith: np.ndarray,
    step_dni_extra: np.ndarray,
    *,
    interval_mean: bool,
    method: str,
    epsilon: float,
    fallback_counts: dict[str, int],
    zero_support_counts: dict[str, int],
    capped_counts: dict[str, int],
) -> tuple[dict[Hashable, np.ndarray], dict[str, Any]]:
    """Reconstruct DNI and DHI on a one-minute grid and derive GHI from them.

    Each quarter-hour is the mean of the 15 one-minute samples centred on its
    representative time. GHI = DNI·max(cos(apparent zenith), 0) + DHI holds in
    every sample, so a quarter-hour's GHI is its DHI plus the mean of DNI·cos
    over its samples; it does not equal its mean DNI times the cosine of any
    single zenith. An interval-mean
    source hour spreads each component over its 60 samples in proportion to
    that component's clear-sky irradiance, which conserves the hour's DNI and
    DHI means; a positive hour without clear-sky support is spread evenly and
    counted. Instant samples interpolate the clear-sky ratio as ``"clear_sky"``
    does, at each one-minute sample, and conserve nothing. DNI samples are
    capped at their step's extraterrestrial normal irradiance before GHI is
    derived, so the cap removes energy from the hours it touches. Updates the
    fallback, zero-support and capped counts in place.

    Returns:
        Tuple of (quarter-hour values by column, ``irradiance_quadrature``
        provenance record)
    """
    samples = _QUADRATURE_SAMPLES_PER_STEP
    n_steps = len(representative_times)
    sample_offsets = pd.to_timedelta(np.tile(np.arange(samples) - samples // 2, n_steps), unit="min")
    sample_times = representative_times.repeat(samples) + sample_offsets
    # The sun's zenith moves at most 0.25 degrees a minute, so no sample of a
    # step whose centre is more than five degrees below the horizon is lit.
    # Leaving those samples dark halves the cost of the solar position.
    lit = np.repeat(step_zenith < _QUADRATURE_DARK_ZENITH, samples)
    solar_position = site.get_solarposition(sample_times[lit])
    lit_clear_sky = site.get_clearsky(sample_times[lit], solar_position=solar_position)
    cos_zenith = np.zeros(len(sample_times))
    cos_zenith[lit] = np.maximum(np.cos(np.deg2rad(solar_position["apparent_zenith"].to_numpy())), 0.0)
    clear_sky = {}
    for component in ("dni", "dhi"):
        clear_sky[component] = np.zeros(len(sample_times))
        clear_sky[component][lit] = lit_clear_sky[component].to_numpy(dtype=float)
    x_source = _datetime_index_seconds(cast(pd.DatetimeIndex, df_hourly.index) + source_offset)
    x_samples = _datetime_index_seconds(sample_times)

    def step_means(values: np.ndarray) -> np.ndarray:
        return values.reshape(n_steps, samples).mean(axis=1)

    sampled: dict[Hashable, np.ndarray] = {}
    for col, component in irrad_col_map.items():
        if component == "ghi":
            continue
        sample_clear_sky = clear_sky[component]
        if interval_mean:
            hourly_values = df_hourly[col].to_numpy(dtype=float)
            weights = sample_clear_sky.reshape(len(df_hourly), -1)
            support = weights.sum(axis=1)
            supported = support > 0.0
            values = np.repeat(hourly_values[:, None], weights.shape[1], axis=1)
            values[supported] *= weights[supported] * (weights.shape[1] / support[supported, None])
            zero_support_counts[component] += int(np.sum((~supported) & (hourly_values > 0.0)))
            sampled[col] = values.reshape(-1)
        else:
            values, fallback = _clear_sky_ratio_interpolation(
                x_source,
                df_hourly[col].to_numpy(dtype=float),
                cs_hourly[component].to_numpy(dtype=float),
                x_samples,
                sample_clear_sky,
                method=method,
                epsilon=epsilon,
            )
            daylight_fallback = fallback & (sample_clear_sky > 0.0)
            fallback_counts[component] += int(np.sum(daylight_fallback.reshape(n_steps, samples).any(axis=1)))
            values[sample_clear_sky <= 0.0] = 0.0
            sampled[col] = values
        sampled[col] = np.clip(sampled[col], 0.0, None)
        if component == "dni":
            sample_dni_extra = np.repeat(step_dni_extra, samples)
            capped = sampled[col] > sample_dni_extra
            capped_counts[component] += int(np.sum(capped.reshape(n_steps, samples).any(axis=1)))
            sampled[col] = np.minimum(sampled[col], sample_dni_extra)

    columns = {col: step_means(values) for col, values in sampled.items()}
    dni_column = find_irradiance_column(sampled, "dni")
    # The mean of capped samples can round one unit in the last place above the cap.
    columns[dni_column] = np.minimum(columns[dni_column], step_dni_extra)
    dni = sampled[dni_column]
    dhi = sampled[find_irradiance_column(sampled, "dhi")]
    ghi = step_means(dni * cos_zenith + dhi)
    ghi_columns = [col for col, component in irrad_col_map.items() if component == "ghi"]
    for col in ghi_columns:
        columns[col] = ghi

    # Compare the derived GHI with the input at the source steps: an hour's
    # mean for interval means, the quarter-hour centred on the sample time
    # for instant samples.
    ghi_column = find_irradiance_column(df_hourly.columns, "ghi")
    source_ghi = df_hourly[ghi_column].to_numpy(dtype=float)
    derived_ghi = ghi.reshape(len(df_hourly), 4).mean(axis=1) if interval_mean else ghi[::4]
    # Without input GHI energy the fractions are undefined, not zero.
    energy = float(source_ghi.sum())
    record = {
        "sample_seconds": 60,
        "samples_per_step": samples,
        "derived_components": ["ghi"],
        "conserved_components": ["dni", "dhi"] if interval_mean else [],
        "ghi_reconciliation": {
            "energy_change_fraction": float(derived_ghi.sum() / energy - 1.0) if energy > 0 else None,
            "absolute_residual_energy_fraction": (
                float(np.abs(derived_ghi - source_ghi).sum() / energy) if energy > 0 else None
            ),
        },
    }
    return columns, record


# Name parts of the solar and wind columns beside the GHI/DNI/DHI components,
# such as global_tilted_irradiance or wind_speed_10m, that cannot be negative.
_NON_NEGATIVE_NAME_PARTS = ("irrad", "radiation", "tilted", "terrestrial", "wind", "speed")


def resample_to_15min(
    df_hourly: pd.DataFrame,
    method: str = "makima",
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    irradiance_resampling: str = "auto",
    altitude: Optional[float] = None,
) -> pd.DataFrame:
    """
    Resample hourly DataFrame to 15-minute intervals.

    When latitude/longitude are provided, uses clear-sky scaling for irradiance
    columns (GHI, DNI, DHI) to preserve solar physics at sunrise/sunset
    transitions. Otherwise falls back to direct interpolation.

    Supports both TMY column names (ghi, dni, dhi) and Open-Meteo column names
    (shortwave_radiation, direct_normal_irradiance, diffuse_radiation).

    Every column is interpolated at each row's representative time, read from
    the weather metadata: interval means (``radiation_time_basis=
    "interval_mean"``) at the middle of their hour, read back at the middle of
    each quarter-hour; instant samples at their label plus any recorded
    ``irradiance_time_offset_hours``, read back at the middle of each
    quarter-hour, which the returned metadata then records. Right-labelled interval means are first
    moved to the start of their hour. Without metadata the rows are treated
    as instant samples at their labels.

    Args:
        df_hourly: DataFrame with hourly DatetimeIndex
        method: Interpolation method ('makima', 'linear', 'cubic')
        latitude: Location latitude for clear-sky scaling (optional)
        longitude: Location longitude for clear-sky scaling (optional)
        irradiance_resampling: "auto" conserves each source hour's component
            means for declared interval-mean input, and uses "clear_sky"
            otherwise. "clear_sky_energy_conserving" explicitly requests
            conservation and requires interval-mean metadata. Components
            are independent: no irradiance closure is imposed.
            "quadrature" derives GHI from DNI and DHI in one-minute samples
            and averages the samples into quarter-hours; it conserves
            interval-mean DNI and DHI and needs coordinates and three finite
            irradiance components. Under every policy the 15-minute DNI is
            capped at the extraterrestrial normal irradiance of its step;
            capped hours lose the excess, so their DNI mean is not conserved.
            The metadata key ``irradiance_resampling_capped_counts`` records
            the number of capped quarter-hours.
        altitude: Site elevation in metres for the clear-sky model (optional;
            pvlib looks it up from the coordinates when omitted)

    Returns:
        DataFrame with 15-minute intervals

    Raises:
        ValueError: If DataFrame doesn't have DatetimeIndex
    """
    validate_weather_irradiance(df_hourly)
    df_hourly = relabel_right_labeled_interval_means(df_hourly)
    weather_metadata = deepcopy(df_hourly.attrs.get(WEATHER_METADATA_KEY) or {})
    requested_policy = validate_irradiance_resampling(irradiance_resampling)
    time_basis = weather_metadata.get("radiation_time_basis", "undeclared")
    resolved_policy = requested_policy
    if requested_policy == "auto":
        resolved_policy = "clear_sky_energy_conserving" if time_basis == "interval_mean" else "clear_sky"
    if resolved_policy == "clear_sky_energy_conserving" and time_basis != "interval_mean":
        raise ValueError(
            "irradiance_resampling='clear_sky_energy_conserving' requires radiation_time_basis='interval_mean'; "
            f"input radiation_time_basis={time_basis!r}"
        )

    if not isinstance(df_hourly.index, pd.DatetimeIndex):
        raise ValueError("DataFrame must have a DatetimeIndex")

    df_hourly = df_hourly.sort_index()

    target_index = pd.date_range(
        start=df_hourly.index[0],
        end=df_hourly.index[-1] + pd.Timedelta(minutes=45),
        freq="15min",
    )

    # Each row stands for its representative time: the label for instant
    # samples (plus any recorded provider offset), the interval midpoint for
    # interval means. Interpolating at the labels would place a left-labelled
    # hourly mean at the start of its hour and read each quarter-hour at its
    # start, so the result would run 22.5 minutes early. Shifting only the
    # source points by the difference keeps the target grid on the output
    # labels. The provider offset of an instant sample says when the hourly
    # value was taken, so it moves the source only: a quarter-hour is always
    # read at its own middle, where the load and the tariff of the step apply.
    source_offset = _representative_time_offset(weather_metadata, pd.Timedelta(hours=1), require_metadata=False)
    target_offset = _representative_time_offset(weather_metadata, pd.Timedelta(minutes=15), require_metadata=False)
    if time_basis == "instant":
        target_offset = pd.Timedelta(minutes=7.5)
    x_original = (
        _datetime_index_seconds(cast(pd.DatetimeIndex, df_hourly.index))
        + (source_offset - target_offset).total_seconds()
    )
    x_target = _datetime_index_seconds(target_index)

    # Map column names to irradiance type (supports TMY and Open-Meteo conventions)
    irrad_col_map: dict[Hashable, str] = {}  # column_name -> clear-sky component ('ghi', 'dni', 'dhi')
    col: Hashable
    for col in df_hourly.columns:
        component = irradiance_component(col)
        if component is not None:
            irrad_col_map[col] = component

    # Use clear-sky scaling if location is provided and we found irradiance columns
    use_clearsky = latitude is not None and longitude is not None and len(irrad_col_map) > 0

    df_15min = pd.DataFrame(index=target_index)
    epsilon = 5.0  # Regularise ratios; low clear-sky support uses direct linear interpolation.
    fallback_counts = dict.fromkeys(irrad_col_map.values(), 0)
    zero_support_counts = dict.fromkeys(irrad_col_map.values(), 0)
    capped_counts = dict.fromkeys((component for component in irrad_col_map.values() if component == "dni"), 0)
    # No beam exceeds the extraterrestrial normal irradiance of its day.
    dni_extra = pvlib.irradiance.get_extra_radiation(target_index + target_offset).to_numpy(dtype=float)

    if use_clearsky:
        site = Location(latitude, longitude, altitude=altitude)
        # Kept for reuse: Monte Carlo restamps every weather year onto one
        # calendar, so each year's resample asks for the same instants.
        source_times = cast(pd.DatetimeIndex, df_hourly.index) + source_offset
        cs_hourly = sun_frame("clear_sky", site, source_times, lambda: site.get_clearsky(source_times))
        # One solar position serves the clear-sky model and the closure diagnostic.
        target_times = target_index + target_offset
        solar_position_15min = sun_frame(
            "solar_position", site, target_times, lambda: site.get_solarposition(target_times)
        )
        cs_15min = sun_frame(
            "clear_sky",
            site,
            target_times,
            lambda: site.get_clearsky(target_times, solar_position=solar_position_15min),
        )

    quadrature_columns: dict[Hashable, np.ndarray] = {}
    quadrature_record: dict[str, Any] = {}
    if resolved_policy == "quadrature":
        if not use_clearsky:
            raise ValueError("irradiance_resampling='quadrature' requires latitude and longitude")
        missing = [component for component in ("ghi", "dni", "dhi") if component not in irrad_col_map.values()]
        if missing:
            raise ValueError(
                "irradiance_resampling='quadrature' requires GHI, DNI and DHI columns; missing: "
                + ", ".join(missing)
                + ghi_only_hint(df_hourly.columns)
            )
        _require_regular_hourly_index(df_hourly, resolved_policy)
        quadrature_columns, quadrature_record = _quadrature_irradiance(
            df_hourly,
            irrad_col_map,
            site,
            source_offset,
            cs_hourly,
            target_index + target_offset,
            solar_position_15min["zenith"].to_numpy(dtype=float),
            dni_extra,
            interval_mean=time_basis == "interval_mean",
            method=method,
            epsilon=epsilon,
            fallback_counts=fallback_counts,
            zero_support_counts=zero_support_counts,
            capped_counts=capped_counts,
        )

    numeric_df = df_hourly.select_dtypes(include=[np.number])

    for col in numeric_df.columns:
        y_original = numeric_df[col].to_numpy(dtype=float, na_value=np.nan)

        if col in quadrature_columns:
            df_15min[col] = quadrature_columns[col]
        elif use_clearsky and col in irrad_col_map:
            # Clear-sky scaling: interpolate clearness index, not raw irradiance
            cs_comp = irrad_col_map[col]
            clear_sky = cs_15min[cs_comp].to_numpy(dtype=float)
            reconstructed, fallback = _clear_sky_ratio_interpolation(
                x_original,
                y_original,
                cs_hourly[cs_comp].to_numpy(dtype=float),
                x_target,
                clear_sky,
                method=method,
                epsilon=epsilon,
            )
            # Count only the quarter-hours the fallback supplies; night ones are zeroed next.
            fallback_counts[cs_comp] += int(np.sum(fallback & (clear_sky > 0.0)))
            reconstructed[clear_sky <= 0.0] = 0.0
            df_15min[col] = np.clip(reconstructed, 0, None)
        else:
            missing = ~np.isfinite(y_original)
            if method == "makima" and missing.any():
                raise ValueError(
                    f"weather column {str(col)!r} has {int(missing.sum())} values that are not finite numbers "
                    f"(first at {df_hourly.index[int(np.argmax(missing))]}). Fill them explicitly before resampling."
                )
            interpolated = _interpolate(x_original, y_original, x_target, method)
            # The interpolant can overshoot below zero, which irradiance and
            # wind cannot; the clear-sky paths clip their own.
            if col in irrad_col_map or any(part in col.lower() for part in _NON_NEGATIVE_NAME_PARTS):
                interpolated = np.clip(interpolated, 0, None)
            df_15min[col] = interpolated

    # Diagnostics describe quarter-hours before and after hourly conservation,
    # at exactly the representative solar times used by clear-sky reconstruction.
    component_columns = {component: col for col, component in irrad_col_map.items() if col in df_15min}

    def closure_diagnostic() -> dict[str, float] | None:
        if not use_clearsky or not {"ghi", "dni", "dhi"} <= component_columns.keys():
            return None
        cos_zenith = np.maximum(np.cos(np.deg2rad(solar_position_15min["apparent_zenith"].to_numpy())), 0.0)
        daylight = cs_15min["ghi"].to_numpy() > 0.0
        ghi = df_15min[component_columns["ghi"]].to_numpy()[daylight]
        dni = df_15min[component_columns["dni"]].to_numpy()[daylight]
        dhi = df_15min[component_columns["dhi"]].to_numpy()[daylight]
        residual = np.abs(ghi - dni * cos_zenith[daylight] - dhi)
        energy = float(ghi.sum())
        return {
            "ghi_weighted_mean_absolute_residual_w_m2": float(np.sum(residual * ghi) / energy) if energy > 0 else 0.0,
            "absolute_residual_energy_fraction": float(residual.sum() / energy) if energy > 0 else 0.0,
        }

    closure_before = closure_diagnostic()
    if resolved_policy == "clear_sky_energy_conserving" and irrad_col_map:
        _require_regular_hourly_index(df_hourly, resolved_policy)
        expected_rows = len(df_hourly) * 4
        if len(df_15min) != expected_rows:
            raise ValueError(
                "irradiance_resampling=clear_sky_energy_conserving requires four 15-minute rows per source hour"
            )

        for col in irrad_col_map:
            if col not in df_15min.columns:
                continue
            hourly_values = pd.to_numeric(df_hourly[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            blocks = df_15min[col].to_numpy(dtype=float, copy=True).reshape(len(df_hourly), 4)
            block_sums = blocks.sum(axis=1)
            nonzero = block_sums > 1e-12
            blocks[nonzero] *= (4.0 * hourly_values[nonzero] / block_sums[nonzero])[:, None]
            zero_support_counts[irrad_col_map[col]] += int(np.sum((~nonzero) & (hourly_values > 0.0)))
            blocks[~nonzero] = hourly_values[~nonzero, None]
            df_15min[col] = np.clip(blocks.reshape(-1), 0.0, None)

    # A clear-sky ratio near sunrise or sunset divides two small numbers, and
    # the conservation rescale can raise a quarter-hour further, so cap DNI
    # last. The removed energy is not put back: capped hours lose DNI.
    # Quadrature capped its one-minute samples before deriving GHI.
    for col, component in irrad_col_map.items():
        if component != "dni" or col not in df_15min.columns or col in quadrature_columns:
            continue
        values = df_15min[col].to_numpy(dtype=float)
        capped = values > dni_extra
        if capped.any():
            capped_counts[component] += int(capped.sum())
            df_15min[col] = np.where(capped, dni_extra, values)

    weather_metadata.update(
        {
            "input_resolution": "h",
            "output_resolution": "15min",
            "irradiance_resampling": requested_policy,
            "irradiance_resampling_resolved": resolved_policy,
            "irradiance_resampling_method": method,
            "irradiance_resampling_reconstruction": (
                "one_minute_quadrature" if quadrature_columns else "clear_sky_ratio" if use_clearsky else "direct"
            ),
            "irradiance_resampling_fallback_counts": fallback_counts,
            "irradiance_resampling_zero_support_counts": zero_support_counts,
            "irradiance_resampling_capped_counts": capped_counts,
        }
    )
    if closure_before is not None:
        weather_metadata["irradiance_closure"] = {"before": closure_before, "after": closure_diagnostic()}
    if time_basis == "instant":
        weather_metadata["irradiance_time_offset_hours"] = target_offset / pd.Timedelta(hours=1)
    if quadrature_record:
        weather_metadata["irradiance_quadrature"] = quadrature_record
    df_15min.attrs[WEATHER_METADATA_KEY] = weather_metadata

    return df_15min


def _complete_weather_years(csv_file_path: str) -> Tuple[Dict[int, pd.DataFrame], Dict[str, Any]]:
    """Read a multi-year weather CSV and split it into its complete years.

    Right-labelled interval means are first moved to the start of their
    interval. 29 February is dropped, so a complete year has the step count of
    a non-leap year at the file's own step size. Each year must contain
    every expected timestamp in order and finite readings in its PV weather
    columns. Incomplete years are left out with a warning.

    Returns:
        Tuple of (source year -> frame indexed by ``date``, file metadata)
    """
    df = pd.read_csv(csv_file_path)
    if "date" not in df.columns:
        raise ValueError(
            f"Weather file {csv_file_path} has no 'date' column. A multi-year weather file needs one "
            "timestamp column named 'date', as `tools/fetch_weather.py historical` writes (the script "
            "is in the BREOS source tree; pip does not install it). A single-year TMY cannot be "
            "sampled by year."
        )
    source_dates = df["date"].to_numpy()
    # The years are split on the file's own clock. Local times across a DST
    # change are put on the clock of their New Year offset, where every civil
    # year keeps its rows.
    try:
        df = _index_on_timestamps(df, "date", mixed_offsets="new_year")
    except ValueError as exc:
        raise ValueError(f"Weather file {csv_file_path}: {exc}") from exc

    metadata = weather_file_metadata(csv_file_path)
    warn_if_naive_weather_timestamps(cast(pd.DatetimeIndex, df.index), metadata, f"Weather file {csv_file_path}")
    df.attrs[WEATHER_METADATA_KEY] = metadata
    df = _relabel_right_labeled(df, check_steps=False)
    metadata = weather_metadata(df)
    calendar = cast(pd.DatetimeIndex, df.index)
    keep = ~((calendar.month == 2) & (calendar.day == 29))
    df = df[keep]
    # Keep the original CSV labels for diagnostics even if the index moved.
    source_dates = source_dates[keep]

    step = cast(pd.Timedelta, df.index.to_series().diff().median())
    if len(df) < 2 or pd.isna(step) or step <= pd.Timedelta(0):
        logger.warning("Weather file %s has no usable timestep, so it has no complete year", csv_file_path)
        return {}, metadata
    expected_rows = int(round(pd.Timedelta(days=365) / step))

    # Only the column each component is read from: a blank spare alias, such
    # as `shortwave_radiation` beside a complete `ghi`, is never used.
    pv_columns = [
        column
        for component in ("ghi", "dni", "dhi")
        if (column := find_irradiance_column(df.columns, component)) is not None
    ]
    for quantity in ("temp_air", "wind_speed"):
        if (column := find_met_column(df.columns, quantity)) is not None:
            pv_columns.append(column)
    # A malformed reading can make pandas read the whole column as text.
    # Convert the good readings too so retained years can still be resampled.
    for column in pv_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    years = _timestamps(df).year
    complete: Dict[int, pd.DataFrame] = {}
    incomplete: List[str] = []
    has_short_year = False
    for year in sorted({int(year) for year in years.dropna()}):
        in_year = years == year
        year_data = df[in_year]
        if len(year_data) != expected_rows:
            incomplete.append(f"{year} ({len(year_data)} of {expected_rows} rows)")
            has_short_year |= len(year_data) < expected_rows
            continue
        # Keep a regular file's label offset, such as hourly samples on the
        # half-hour, while checking both ends and every intervening step.
        index = _timestamps(year_data)
        first = index[0]
        phase = (first - first.normalize()) % step
        expected = pd.date_range(
            pd.Timestamp(f"{year}-01-01", tz=index.tz) + phase,
            pd.Timestamp(f"{year + 1}-01-01", tz=index.tz),
            freq=step,
            inclusive="left",
        )
        expected = expected[~((expected.month == 2) & (expected.day == 29))]
        if not index.equals(expected):
            incomplete.append(f"{year} (timestamps do not match the expected {step} calendar grid)")
            continue
        bad = ~np.isfinite(year_data[pv_columns].to_numpy(dtype=float, na_value=np.nan))
        bad_rows, bad_columns = np.nonzero(bad)
        if bad_rows.size:
            stamp = source_dates[in_year][bad_rows[0]]
            column = pv_columns[bad_columns[0]]
            incomplete.append(f"{year} (non-finite weather readings, first in {column!r} at {stamp})")
            continue
        complete[year] = year_data
    if incomplete:
        hint = ""
        if has_short_year and metadata.get("source_timestamp_label_basis") == "right":
            hint = (
                ". Right-labelled interval means end at the midnight after the last day;"
                " a file without that label is one step short"
            )
        logger.warning("Skipping incomplete weather years in %s: %s%s", csv_file_path, ", ".join(incomplete), hint)
    return complete, metadata


def _weather_years(csv_file_path: str, target_year: int) -> Dict[int, pd.DataFrame]:
    """The complete years of a multi-year weather CSV, indexed by their timestamps moved to ``target_year``."""
    by_year, metadata = _complete_weather_years(csv_file_path)
    result: Dict[int, pd.DataFrame] = {}
    for year, year_data in by_year.items():
        remapped = remap_datetime_index_years(year_data, target_year - year)
        remapped.attrs[WEATHER_METADATA_KEY] = deepcopy(metadata)
        result[year] = remapped
    return result


def preload_weather_by_year(
    csv_file_path: str,
    target_year: int = 2025,
) -> Dict[int, pd.DataFrame]:
    """
    Pre-load weather CSV once and split into per-year DataFrames.

    Each year's dates are remapped to *target_year* so the resulting
    DataFrames can be used directly in simulation. If the target is a leap
    year, 29 February copies 28 February. Incomplete years are skipped with
    a warning.

    Args:
        csv_file_path: Path to the multi-year weather CSV
        target_year: Calendar year to remap all dates to

    Returns:
        Dict mapping original year → DataFrame with target-year timestamps in
        its first column, ``date``, and a row-number index
    """
    return {
        year: fill_leap_day(frame).reset_index() for year, frame in _weather_years(csv_file_path, target_year).items()
    }


def _coerce_epw_year(df: pd.DataFrame) -> pd.DataFrame:
    """Put a typical-year EPW whose months come from several years on one calendar year.

    A TMY EPW keeps each month's source year, so its index jumps between
    years. The rows keep their month, day and time on one year: the most
    common source year, moved to the previous year that matches the file's
    29 February (a leap year when the file has one, else a common year). The
    source years stay in the metadata as ``source_years``.
    """
    index = cast(pd.DatetimeIndex, df.index)
    years = sorted({int(year) for year in index.year})
    if len(years) < 2:
        return df
    has_leap_day = bool(((index.month == 2) & (index.day == 29)).any())
    year = int(pd.Series(index.year).mode().iloc[0])
    while calendar.isleap(year) != has_leap_day:
        year -= 1
    coerced = pd.to_datetime(
        pd.DataFrame({"year": year, "month": index.month, "day": index.day, "hour": index.hour, "minute": index.minute})
    )
    result = df.copy()
    result.index = (
        pd.DatetimeIndex(coerced).tz_localize(index.tz) if index.tz is not None else pd.DatetimeIndex(coerced)
    )
    result.index.name = index.name
    metadata = deepcopy(df.attrs.get(WEATHER_METADATA_KEY) or {})
    metadata["source_years"] = years
    metadata["coerced_year"] = year
    result.attrs[WEATHER_METADATA_KEY] = metadata
    return result


# The EPW code for a missing value, from the format's data dictionary. Real
# readings stay below it, so a longer run of nines is missing too.
_EPW_MISSING_FROM = {"ghi": 9999.0, "dni": 9999.0, "dhi": 9999.0, "temp_air": 99.9, "wind_speed": 999.0}


def read_epw_file(
    filepath: str, freq: str = "h", latitude: Optional[float] = None, longitude: Optional[float] = None
) -> pd.DataFrame:
    """
    Read an EPW (EnergyPlus Weather) file and return standardized weather DataFrame.

    EPW files can be downloaded from https://climate.onebuilding.org/

    Args:
        filepath: Path to the .epw file
        freq: Output frequency ('h' for hourly, '15min' for 15-minute)
        latitude: Override latitude for clear-sky scaling (auto-detected from EPW if None)
        longitude: Override longitude for clear-sky scaling (auto-detected from EPW if None)

    A typical-year EPW whose months come from different years is put on one
    calendar year first (see ``source_years`` and ``coerced_year`` in its
    metadata), so it resamples as one contiguous year.

    A value the file marks as missing (9999 for irradiance, 99.9 for air
    temperature, 999 for wind speed) is NaN, which the PV model refuses. With
    ``freq="15min"`` the resampling refuses it here, so read the file hourly to
    fill the gap yourself.

    Returns:
        DataFrame with standardized column names (ghi, dni, dhi, temp_air, wind_speed)
    """
    freq = normalise_frequency(freq)
    df, meta = pvlib.iotools.read_epw(filepath)

    # pvlib already maps the EPW fields to these names; keep only them.
    df = df[[column for column in _EPW_MISSING_FROM if column in df.columns]]
    df = df.mask(df >= pd.Series(_EPW_MISSING_FROM)[df.columns])

    # The file's elevation describes the file's site only; with either
    # coordinate overridden the resampler looks the elevation up (#528).
    altitude = meta.get("altitude") if latitude is None and longitude is None else None
    if latitude is None:
        latitude = meta.get("latitude")
    if longitude is None:
        longitude = meta.get("longitude")

    # EPW radiation is energy over the hour ending at the record's hour field
    # (1-24); pvlib labels that hour at its start (0-23). Record the basis
    # before resampling, so the 15-minute clear-sky scaling evaluates each
    # hour at its midpoint and keeps the resampling provenance.
    df.attrs[WEATHER_METADATA_KEY] = {
        "source": "EPW_file",
        "path": os.path.abspath(filepath),
        "radiation_time_basis": "interval_mean",
        "timestamp_label_basis": "left",
        "horizon": _unknown_horizon_metadata("epw"),
    }
    df = _coerce_epw_year(df)

    if freq == "15min":
        df = resample_to_15min(df, method="makima", latitude=latitude, longitude=longitude, altitude=altitude)

    return df


def extract_ambient_temperature(weather_df: pd.DataFrame) -> Optional[pd.Series]:
    """
    Extract hourly ambient temperature from a weather DataFrame.

    Tries known column names in order of preference:
    - 'temp_air'       — PVGIS TMY (pvlib standard name)
    - 'temperature_2m' — Open-Meteo historical
    - 'temp'           — generic fallback
    - 'air_temperature'— alternative naming

    Returns:
        pd.Series of temperatures, or None if no recognised column found.
    """
    column = find_met_column(weather_df.columns, "temp_air")
    return None if column is None else weather_df[column]


_TEMPERATURE_FILE_VALUE_COLUMNS = ("temp", "temperature", "t_cell", "t_amb")


def _align_temperature_to_index(
    source: pd.Series,
    index: pd.DatetimeIndex,
    *,
    label: str,
    align_calendar_year: bool = False,
) -> pd.Series:
    """Place a timestamped temperature series onto the simulation index.

    Each simulation step takes the latest reading at or before it, and only
    within the source's own sampling interval, so hourly readings can drive a
    15-minute simulation but a gap is never bridged. A step with no reading is
    an error, never a default: a reindex across calendar years used to empty
    the whole series and replace it with 25 °C.
    """
    if not isinstance(source.index, pd.DatetimeIndex):
        raise ValueError(f"{label} has no timestamps to align with the simulation index")
    values = pd.to_numeric(source, errors="coerce").astype(float)
    finite = np.isfinite(values.to_numpy())
    if not finite.all():
        first = source.index[int(np.argmin(finite))]
        raise ValueError(f"{label} has {int((~finite).sum())} readings that are not finite numbers (first at {first})")
    if len(index) and index.is_monotonic_increasing and index.is_unique and source.index.equals(index):
        # Each step has its own reading, so the search below would find it.
        return pd.Series(values.to_numpy(), index=index, name=source.name)
    if align_calendar_year:
        # A representative year is restamped on its own clock, by its dominant
        # year, as the App restamps a TMY: converting it first can split it
        # across two local years, and a wall-clock shift in a named zone can
        # land on an hour a clock change skips.
        from breos.app_inputs import remap_tmy_year

        source_year = int(pd.Series(_timestamps(values).year).mode().iloc[0])
        target_year = int(pd.Series(index.year).mode().iloc[0])
        if source_year != target_year:
            values = remap_tmy_year(values.to_frame(), target_year).iloc[:, 0]
    # Naive timestamps are read as UTC, as naive weather timestamps are.
    own = _timestamps(values)
    if index.tz is not None:
        stamps = own if own.tz is not None else own.tz_localize("UTC")
        values.index = stamps.tz_convert(index.tz)
    elif own.tz is not None:
        values.index = own.tz_convert("UTC").tz_localize(None)
    if not values.index.is_unique:
        raise ValueError(f"{label} has duplicate timestamps")
    values = values.sort_index()
    if values.empty:
        raise ValueError(f"{label} has no readings")
    if align_calendar_year:
        # A representative year repeats: a calendar that starts or ends in the
        # neighbouring year on the source's clock (a civil year east or west of
        # a UTC year) takes the same instant one year later or earlier. The
        # source's own readings win, so a gap inside it still fails below.
        utc = values.tz_convert("UTC") if _timestamps(values).tz is not None else values
        parts = [utc]
        start, end = (index.tz_convert("UTC"), _timestamps(values).tz) if index.tz is not None else (index, None)
        if start[0] < utc.index[0]:
            parts.append(remap_datetime_index_years(utc, -1))
        if start[-1] > utc.index[-1]:
            parts.append(remap_datetime_index_years(utc, 1))
        if len(parts) > 1:
            combined = pd.concat(parts)
            combined = combined[~combined.index.duplicated(keep="first")].sort_index()
            values = combined.tz_convert(end) if end is not None else combined

    source_years = _timestamps(values).year.unique()
    index_years = index.year.unique()
    years_differ = len(source_years) == 1 and len(index_years) == 1 and source_years[0] != index_years[0]

    stamps = _timestamps(values)
    # pandas-stubs lacks TimedeltaIndex.median.
    step = cast(Any, stamps[1:] - stamps[:-1]).median() if len(stamps) > 1 else pd.Timedelta(0)
    position = stamps.searchsorted(index, side="right") - 1
    held_from = stamps[np.clip(position, 0, None)]
    lag: pd.TimedeltaIndex = index - held_from
    covered = (position >= 0) & ((lag < step) | (lag == pd.Timedelta(0)))
    if not covered.all():
        first = index[int(np.argmin(covered))]
        hint = ""
        if years_differ and not align_calendar_year:
            hint = (
                f" It is from {source_years[0]} and the simulation runs in {index_years[0]};"
                f" restamp it to {index_years[0]}."
            )
        raise ValueError(
            f"{label} does not cover {int((~covered).sum())} of {len(index)} simulation steps "
            f"(first at {first}). It spans {stamps[0]} to {stamps[-1]}; the simulation spans "
            f"{index[0]} to {index[-1]}.{hint}"
        )
    return pd.Series(values.to_numpy()[position], index=index, name=source.name)


def _read_temperature_file(path: str) -> pd.Series:
    """Read a timestamped battery-temperature CSV, or say why it cannot be used."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"battery temperature file not found: {path}")
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise ValueError(f"could not read battery temperature file {path}: {exc}") from exc
    date_col = _find_date_column(df.columns)
    val_col = next((c for c in df.columns if str(c).lower() in _TEMPERATURE_FILE_VALUE_COLUMNS), None)
    if date_col is None or val_col is None:
        raise ValueError(
            f"battery temperature file {path} needs a timestamp column "
            f"({', '.join(_DATE_COLUMNS)}) and a temperature column "
            f"({', '.join(_TEMPERATURE_FILE_VALUE_COLUMNS)}); it has {', '.join(map(str, df.columns))}"
        )
    # Parsed as weather timestamps are: local times across a DST change, with
    # their changing offset, are read as UTC instants; naive ones stay naive.
    try:
        stamps = _parse_weather_timestamps(df[date_col])
    except (ValueError, TypeError) as exc:
        raise ValueError(f"battery temperature file {path} has unreadable timestamps: {exc}") from exc
    return pd.Series(df[val_col].to_numpy(), index=stamps, name=val_col)


def apply_indoor_temperature_model(
    outdoor_temperature: pd.Series,
    setpoint_c: float = DEFAULT_INDOOR_SETPOINT_C,
    coupling_alpha: float = DEFAULT_INDOOR_COUPLING_ALPHA,
    floor_c: float = DEFAULT_INDOOR_FLOOR_C,
    ceiling_c: float = DEFAULT_INDOOR_CEILING_C,
) -> pd.Series:
    """
    Transform outdoor temperature to indoor temperature for battery simulation.

    Residential batteries are installed indoors where building thermal mass
    buffers outdoor extremes. This stateless preprocessing applies a weighted
    blend with clamp before temperatures enter the simulation loop.

    T_indoor = clamp(alpha * T_outdoor + (1 - alpha) * T_setpoint, floor, ceiling)

    Args:
        outdoor_temperature: Outdoor ambient temperature series (°C)
        setpoint_c: Indoor comfort midpoint (°C)
        coupling_alpha: How much outdoor temp influences indoor (0=insulated, 1=outdoor)
        floor_c: Minimum indoor temperature (°C)
        ceiling_c: Maximum indoor temperature (°C)

    Returns:
        Indoor temperature series (°C), same index as input
    """
    t_indoor = coupling_alpha * outdoor_temperature + (1.0 - coupling_alpha) * setpoint_c
    return t_indoor.clip(lower=floor_c, upper=ceiling_c)


def build_battery_temperature_series(
    temp_config: Any,
    index: pd.DatetimeIndex,
    *,
    default_temp: float = 25.0,
    weather_df: Optional[pd.DataFrame] = None,
    indoor_model: Optional[Dict[str, Any]] = None,
    align_weather_year: bool = False,
) -> pd.Series:
    """Build the battery-temperature series used by degradation models.

    ``temp_config`` accepts the same forms used by internal runners:
    ``None``/``"weather"`` uses weather data, a number is a fixed temperature,
    and a string is treated as a CSV path. The indoor buffering model is applied
    by default and can be disabled with ``indoor_model={"enabled": False}``.

    Temperatures that cannot cover ``index`` raise instead of defaulting: a
    missing file raises ``FileNotFoundError``, and an unreadable file, a file
    without recognised columns, and readings from another calendar year or
    with gaps raise ``ValueError``, as does ``"weather"`` mode when
    ``weather_df`` has no temperature column. ``default_temp`` applies only
    when ``weather_df`` is absent. Pass
    ``align_weather_year=True`` when ``weather_df`` is a representative year
    whose temperatures should be restamped onto the calendar year of ``index``.
    """
    index = pd.DatetimeIndex(index)

    weather_indexed = weather_df
    if weather_indexed is not None and not isinstance(weather_indexed.index, pd.DatetimeIndex):
        date_col = _find_date_column(weather_indexed.columns)
        if date_col is not None:
            weather_indexed = weather_indexed.copy()
            weather_indexed[date_col] = pd.to_datetime(weather_indexed[date_col])
            weather_indexed = weather_indexed.set_index(date_col)

    if temp_config is None or (isinstance(temp_config, str) and temp_config.lower() == "weather"):
        ambient = extract_ambient_temperature(weather_indexed) if weather_indexed is not None else None
        if ambient is not None:
            ambient = ambient.copy()
            if not isinstance(ambient.index, pd.DatetimeIndex) and len(ambient) == len(index):
                ambient.index = index
            result = _align_temperature_to_index(
                ambient, index, label="weather temperature", align_calendar_year=align_weather_year
            )
        elif weather_indexed is not None:
            raise ValueError(
                "battery temperature 'weather' needs an air temperature column, and the weather has none. "
                "Add one, or set a fixed battery temperature (for example battery_temperature = 25)."
            )
        else:
            result = pd.Series(default_temp, index=index)
    elif isinstance(temp_config, bool):
        raise TypeError("battery temperature must be 'weather', a CSV path, or a number, not a bool")
    elif isinstance(temp_config, (int, float)):
        if not np.isfinite(temp_config):
            raise ValueError(f"fixed battery temperature must be finite, got {temp_config}")
        result = pd.Series(float(temp_config), index=index)
    elif isinstance(temp_config, (str, os.PathLike)):
        path = os.fspath(temp_config)
        result = _align_temperature_to_index(
            _read_temperature_file(path), index, label=f"battery temperature file {path}"
        )
    else:
        raise TypeError(
            f"battery temperature must be 'weather', a CSV path, or a number, got {type(temp_config).__name__}"
        )

    indoor_model = indoor_model or {}
    if indoor_model.get("enabled", DEFAULT_INDOOR_MODEL_ENABLED):
        result = apply_indoor_temperature_model(
            result,
            setpoint_c=indoor_model.get("setpoint_c", DEFAULT_INDOOR_SETPOINT_C),
            coupling_alpha=indoor_model.get("coupling_alpha", DEFAULT_INDOOR_COUPLING_ALPHA),
            floor_c=indoor_model.get("floor_c", DEFAULT_INDOOR_FLOOR_C),
            ceiling_c=indoor_model.get("ceiling_c", DEFAULT_INDOOR_CEILING_C),
        )

    return result

"""Electricity prices for each hour or quarter hour, read from a file (ADR 0002 A23).

The file is BREOS's own plain format: one row per interval, with the start of
the interval and its UTC offset, and what the household pays and receives per
kWh. A converter for each source of prices writes it.
"""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

PRICE_FILE_COLUMNS = ("date", "import_price_per_kwh", "export_price_per_kwh")
_MINUTE_NS = 60 * 10**9
_INTERVALS_MINUTES = (15, 60)


@dataclass(frozen=True)
class PriceSeries:
    """The content of a price file: prices per kWh from each interval's start, in UTC nanoseconds."""

    path: str
    sha256: str
    interval_minutes: int
    start_ns: np.ndarray
    import_prices: np.ndarray
    export_prices: np.ndarray

    def prices_at(self, index: pd.DatetimeIndex) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """The import and export price of each step of ``index``, a regular index of step starts.

        ValueError if a step is longer than the file's interval, lies across
        two intervals, or has no price.
        """
        steps = _nanoseconds(index)
        step_ns = int(steps[1] - steps[0]) if len(steps) > 1 else _MINUTE_NS
        interval_ns = self.interval_minutes * _MINUTE_NS
        if len(steps) > 1 and step_ns > interval_ns:
            raise ValueError(
                f"{self.path} has a price for every {self.interval_minutes} minutes and the run has steps of "
                f"{step_ns // _MINUTE_NS} minutes; set resolution = '15min'"
            )
        position, offset = np.divmod(steps - self.start_ns[0], interval_ns)
        if len(steps) > 1 and (offset + step_ns > interval_ns).any():
            raise ValueError(f"{self.path}: its intervals do not start with the run's steps")
        missing = np.flatnonzero((position < 0) | (position >= len(self.start_ns)))
        if missing.size:
            zone = index.tz
            first, last = (pd.Timestamp(int(self.start_ns[i]), tz="UTC").tz_convert(zone) for i in (0, -1))
            raise ValueError(
                f"{self.path} has no price for {index[missing[0]].isoformat()}. It runs from {first.isoformat()} to "
                f"{last.isoformat()}, and it must hold every hour of the simulated year; start_date sets that year"
            )
        return tuple(self.import_prices[position].tolist()), tuple(self.export_prices[position].tolist())

    def record(self) -> dict[str, Any]:
        """What provenance keeps of the file."""
        return {
            "file": self.path,
            "sha256": self.sha256,
            "interval_minutes": self.interval_minutes,
            "rows": len(self.start_ns),
            "first": pd.Timestamp(int(self.start_ns[0]), tz="UTC").isoformat(),
            "last": pd.Timestamp(int(self.start_ns[-1]), tz="UTC").isoformat(),
        }


def _nanoseconds(index: pd.DatetimeIndex) -> np.ndarray:
    return cast(np.ndarray, cast(Any, index.tz_convert("UTC").as_unit("ns")).asi8)


def read_price_file(path: str) -> PriceSeries:
    """Read and check a price file; an error names the first bad line."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"tariff.price_file not found: {path}")
    content = source.read_bytes()
    table = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False, encoding="utf-8-sig")
    # pandas renames a repeated column, so count the names in the header itself.
    header = pd.read_csv(io.BytesIO(content), header=None, nrows=1, dtype=str, encoding="utf-8-sig").iloc[0].tolist()
    if repeated := [name for name in PRICE_FILE_COLUMNS if header.count(name) > 1]:
        raise ValueError(f"{path} has more than one column {', '.join(repeated)}")
    missing = [name for name in PRICE_FILE_COLUMNS if name not in table.columns]
    if missing:
        raise ValueError(f"{path} has no column {', '.join(missing)}; it needs {', '.join(PRICE_FILE_COLUMNS)}")

    def refuse(bad: np.ndarray, problem: str) -> None:
        if bad.any():
            row = int(np.flatnonzero(bad)[0])
            # Line 1 is the header.
            raise ValueError(f"{path}, line {row + 2} ({table['date'].iloc[row]!r}): {problem}")

    dates = table["date"].str.strip()
    refuse(
        ~dates.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$").to_numpy(dtype=bool),
        "the date needs its UTC offset, as in 2025-01-01T00:00:00+00:00",
    )
    starts = pd.to_datetime(dates, utc=True, errors="coerce", format="ISO8601")
    refuse(starts.isna().to_numpy(), "not a date and time")
    prices = []
    for name in PRICE_FILE_COLUMNS[1:]:
        values = pd.to_numeric(table[name], errors="coerce").to_numpy(dtype=float)
        refuse(~np.isfinite(values), f"{name} is not a number")
        values.setflags(write=False)
        prices.append(values)
    if len(table) < 2:
        raise ValueError(f"{path} needs at least two rows")
    start_ns = _nanoseconds(pd.DatetimeIndex(starts)).copy()
    gaps = np.diff(start_ns)
    interval = int(np.median(gaps)) // _MINUTE_NS
    if interval not in _INTERVALS_MINUTES:
        raise ValueError(f"{path} has a row every {interval} minutes; it needs one every 60 or every 15 minutes")
    refuse(
        np.concatenate([[False], gaps != interval * _MINUTE_NS]),
        f"not {interval} minutes after the line before; every interval is needed once, in order",
    )
    start_ns.setflags(write=False)
    return PriceSeries(str(path), hashlib.sha256(content).hexdigest(), interval, start_ns, *prices)

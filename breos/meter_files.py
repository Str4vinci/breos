"""Adaptors that turn a supplier's or grid operator's meter file into the plain meter CSV of BREOS.

The simulation reads one format only: a quarter-hour year with the start of
each interval and its UTC offset, ``import_kw`` and ``export_kw``. What a
country or company does differently stays in that source's reader here. No
simulation module imports this one.
"""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

STEP = pd.Timedelta(minutes=15)


@dataclass(frozen=True)
class MeterYear:
    """One year of net quarter-hour readings, and what is not a measurement in it.

    ``readings`` has the columns ``import_kw`` and ``export_kw``, indexed by
    the start of each interval in the meter's time zone. ``estimated`` counts
    the readings of each column that the source marks as estimated, and
    ``filled`` lists the intervals that the source leaves out.
    """

    readings: pd.DataFrame
    estimated: dict[str, int]
    filled: pd.DatetimeIndex

    def write_csv(self, path: str | os.PathLike[str]) -> None:
        """Write the plain meter CSV to a new file."""
        stamps = [stamp.isoformat() for stamp in self.readings.index]
        self.readings.set_axis(pd.Index(stamps, name="timestamp")).to_csv(path, mode="x")

    def summary(self) -> str:
        """The period, the totals, and the estimated and filled readings."""
        index = pd.DatetimeIndex(self.readings.index)
        energy = self.readings.sum() / 4
        lines = [
            f"Period: {index[0]:%Y-%m-%d} to {index[-1]:%Y-%m-%d}, {len(index)} quarter-hours",
            f"Import: {energy['import_kw']:.1f} kWh, {self.estimated['import_kw']} readings estimated by the source",
            f"Export: {energy['export_kw']:.1f} kWh, {self.estimated['export_kw']} readings estimated by the source",
            f"Filled: {len(self.filled)} quarter-hours that the source leaves out",
        ]
        return "\n".join(lines + [f"  {stamp.isoformat()}" for stamp in self.filled])


_EREDES_ZONE = "Europe/Lisbon"
_EREDES_SHEET = "Dados de Energia"
# No low-voltage or factory supply comes near this; a larger number is a damaged cell.
_LARGEST_KW = 1e6
# The pair that is net in each quarter-hour. The "registado" pair of the same
# file can have import and export at once.
_EREDES_COLUMNS = {
    "import_kw": "Consumo medido na IC, Ativa (kW)",
    "export_kw": "Injeção na rede medida na IC, Ativa (kW)",
}


def read_eredes(file: str | os.PathLike[str]) -> MeterYear:
    """Read the latest full year of an E-REDES quarter-hour workbook with import and injection.

    Times are the ends of the intervals on the Portuguese clock. The export
    lists the repeated autumn hour once, so both of its occurrences take that
    reading. Where it is listed twice, summer time comes first. File names and
    cells can hold the supply point or meter number, so messages give the row
    and never what it holds.
    """
    rows = _eredes_rows(file)
    ends = pd.DatetimeIndex(pd.to_datetime(rows.pop("end"), format="%Y/%m/%d %H:%M", errors="coerce"))
    _refuse_eredes_rows(rows, ends.isna(), "has no date and time in the form YYYY/MM/DD HH:MM")
    _refuse_eredes_rows(rows, ends != ends.floor(STEP), "does not end on a quarter-hour")
    local = ends.tz_localize(_EREDES_ZONE, ambiguous=~ends.duplicated(), nonexistent="NaT")
    _refuse_eredes_rows(rows, local.isna(), "is in the hour that the spring clock change skips")
    starts = local.tz_convert("UTC") - STEP
    _refuse_eredes_rows(rows, starts.duplicated(), "repeats a quarter-hour")

    # A year of whole days of 24 hours up to the last midnight. A year that
    # ends inside a leap day would hold 28 February twice.
    end = local.max().normalize().tz_convert("UTC")
    if (end.month, end.day) == (2, 29):
        end -= pd.Timedelta(days=1)
    year = pd.date_range(end - pd.DateOffset(years=1), end, freq=STEP, inclusive="left").tz_convert(_EREDES_ZONE)
    listed = np.asarray(year.isin(starts))
    _refuse_eredes_rows(
        rows,
        starts.isin(year) & (rows["import_kw"] > 0) & (rows["export_kw"] > 0),
        "has import and export at once, which is not a net balance",
    )
    every = rows.set_axis(starts)
    rows = every.reindex(year.tz_convert("UTC")).set_axis(year)

    # The label of an interval that the export leaves out is the clock time of the interval one hour before.
    readings = rows[list(_EREDES_COLUMNS)].astype(float)
    labels, hour = year + STEP, pd.Timedelta(hours=1)
    repeated = np.asarray(labels.tz_localize(None) == (labels - hour).tz_localize(None))
    filled = year[repeated & ~listed]
    # The interval before can lie just outside the year, so it is read from the whole file.
    readings.loc[filled] = every.reindex((filled - hour).tz_convert("UTC"))[list(_EREDES_COLUMNS)].to_numpy(dtype=float)
    missing = year[readings.isna().any(axis=1)]
    if len(missing):
        raise ValueError(
            f"The E-REDES file has no reading for {len(missing)} quarter-hours of the year from {year[0]} to "
            f"{year[-1] + STEP} (first at {missing[0]}). BREOS does not invent missing readings."
        )
    estimated = {name: int(rows[f"{name}_estimated"].sum()) for name in _EREDES_COLUMNS}
    return MeterYear(readings, estimated, filled)


def _refuse_eredes_rows(rows: pd.DataFrame, bad: Any, problem: str) -> None:
    """Raise when a row is ``bad``, naming the first by its number in the sheet."""
    places = np.flatnonzero(np.asarray(bad))
    if places.size:
        raise ValueError(f"Row {rows.index[places[0]]} of the E-REDES file {problem} ({places.size} such rows).")


def _eredes_rows(file: str | os.PathLike[str]) -> pd.DataFrame:
    """The readings of the workbook by row number, with NaN where it marks a reading as absent."""
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise ImportError('Reading an Excel file needs openpyxl: pip install "breos[excel]"') from exc
    try:
        # The warnings of openpyxl can quote a cell.
        with open(file, "rb") as handle, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            workbook = load_workbook(handle, read_only=True, data_only=True)
            found = _EREDES_SHEET in workbook.sheetnames
            sheet = list(workbook[_EREDES_SHEET].iter_rows(values_only=True)) if found else []
    except OSError as exc:
        raise OSError(f"The E-REDES file cannot be opened: {exc.strerror}.") from None
    except Exception:  # A damaged workbook fails in many ways, inside zipfile, the XML parser or openpyxl.
        raise ValueError("The E-REDES file is not a readable Excel workbook (.xlsx).") from None
    if not found:
        raise ValueError(f"The E-REDES file has no sheet {_EREDES_SHEET!r}.")

    places: dict[str, int] | None = None
    rows: dict[int, dict[str, Any]] = {}
    for number, cells in enumerate(sheet, start=1):
        names = ["" if cell is None else str(cell).strip() for cell in cells]
        if names[1:3] == ["Data", "Hora"]:
            absent = [title for title in _EREDES_COLUMNS.values() if title not in names[:-1]]
            if absent:
                raise ValueError(
                    f"The E-REDES file has no column {absent[0]!r}. Export the quarter-hour consumption and "
                    "injection of a supply that injects."
                )
            places = {name: names.index(title) for name, title in _EREDES_COLUMNS.items()}
        elif places is not None and any(names):
            short = max(places.values()) + 2 - len(names)
            names, cells = names + [""] * short, (*cells, *[None] * short)
            row: dict[str, Any] = {"end": " ".join(names[1:3])}
            for name, place in places.items():
                status = names[place + 1]
                if status not in ("Real", "Estimada", "-"):
                    raise ValueError(f"Row {number} of the E-REDES file has an unknown status in {name}.")
                row[name] = np.nan if status == "-" else _eredes_power(cells[place])
                if status != "-" and np.isnan(row[name]):
                    raise ValueError(f"Row {number} of the E-REDES file has no power in kW in {name}.")
                row[f"{name}_estimated"] = status == "Estimada"
            rows[number] = row
    if not rows:
        raise ValueError(f"The E-REDES file has no readings below the columns Data and Hora of {_EREDES_SHEET!r}.")
    return pd.DataFrame.from_dict(rows, orient="index")


def _eredes_power(cell: Any) -> float:
    """A power written as a number or as text with a decimal comma; NaN for anything else."""
    if isinstance(cell, str) and re.fullmatch(r"[0-9]+(,[0-9]+)?", cell.strip()):
        cell = float(cell.replace(",", "."))
    if isinstance(cell, bool) or not isinstance(cell, (int, float)) or not 0 <= cell <= _LARGEST_KW:
        return np.nan
    return float(cell)


METER_SOURCES: dict[str, Callable[[str | os.PathLike[str]], MeterYear]] = {"eredes": read_eredes}
"""The reader of each source that ``breos convert-meter --source`` accepts."""

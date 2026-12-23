"""Adaptors that turn a supplier's or grid operator's meter file into the plain meter CSV of BREOS.

The simulation reads one format only: a quarter-hour year with the start of
each interval and its UTC offset, ``import_kw`` and ``export_kw``. What a
country or company does differently stays in that source's reader here. No
simulation module imports this one.
"""

from __future__ import annotations

import os
import re
import zipfile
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
        """Write the plain meter CSV."""
        stamps = [stamp.isoformat() for stamp in self.readings.index]
        self.readings.set_axis(pd.Index(stamps, name="timestamp")).to_csv(path)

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
    reading. Where it is listed twice, summer time comes first. Supply point
    and meter numbers are not read.
    """
    rows = _eredes_rows(file)
    try:
        ends = pd.DatetimeIndex(pd.to_datetime(rows.pop("end"), format="%Y/%m/%d %H:%M"))
    except ValueError as exc:
        raise ValueError(f"The E-REDES file has a date or time that is not YYYY/MM/DD HH:MM: {exc}") from None
    local = ends.tz_localize(_EREDES_ZONE, ambiguous=~ends.duplicated(), nonexistent="NaT")
    if local.hasnans:
        skipped = ends[local.isna()][0]
        raise ValueError(f"The E-REDES file has a reading at {skipped}, in the hour that the spring change skips.")
    rows.index = local.tz_convert("UTC") - STEP
    if rows.index.has_duplicates:
        twice = local[rows.index.duplicated()][0]
        raise ValueError(f"The E-REDES file has more than one reading for the quarter-hour that ends at {twice}.")

    # The latest year that ends at a midnight. A year that ends inside a leap
    # day would hold 28 February twice.
    last = local.max().tz_localize(None).normalize()
    if (last.month, last.day) == (2, 29):
        last -= pd.Timedelta(days=1)
    year = pd.date_range(
        (last - pd.DateOffset(years=1)).tz_localize(_EREDES_ZONE),
        last.tz_localize(_EREDES_ZONE),
        freq=STEP,
        inclusive="left",
    )
    rows = rows.reindex(year.tz_convert("UTC")).set_axis(year)

    estimated = {name: int(rows[f"{name}_estimated"].sum()) for name in _EREDES_COLUMNS}

    # The label of an interval that the export leaves out is the clock time of the interval one hour before.
    readings = rows[list(_EREDES_COLUMNS)].astype(float)
    readings[readings.isna().any(axis=1)] = np.nan
    labels, hour = year + STEP, pd.Timedelta(hours=1)
    repeated = np.asarray(labels.tz_localize(None) == (labels - hour).tz_localize(None))
    left_out = year[repeated & np.asarray(readings["import_kw"].isna())]
    readings.loc[left_out] = readings.reindex(left_out - hour).to_numpy()
    missing = year[readings["import_kw"].isna()]
    if len(missing):
        raise ValueError(
            f"The E-REDES file has no reading for {len(missing)} quarter-hours of the year from "
            f"{year[0]:%Y-%m-%d} to {year[-1]:%Y-%m-%d} (first at {missing[0]}). BREOS does not invent missing readings."
        )
    return MeterYear(readings, estimated, left_out)


def _eredes_rows(file: str | os.PathLike[str]) -> pd.DataFrame:
    """The dated readings of the workbook in file order, with NaN where it marks a reading as absent."""
    try:
        from openpyxl import load_workbook
        from openpyxl.utils.exceptions import InvalidFileException
    except ImportError as exc:
        raise ImportError('Reading an Excel file needs openpyxl: pip install "breos[excel]"') from exc
    try:
        workbook = load_workbook(file, read_only=True, data_only=True)
    except (InvalidFileException, KeyError, zipfile.BadZipFile) as exc:
        raise ValueError(f"The E-REDES file is not an Excel workbook (.xlsx): {exc}") from None
    try:
        if _EREDES_SHEET not in workbook.sheetnames:
            raise ValueError(f"The E-REDES file has no sheet {_EREDES_SHEET!r}.")
        places: dict[str, int] | None = None
        rows: list[dict[str, Any]] = []
        for number, cells in enumerate(workbook[_EREDES_SHEET].iter_rows(values_only=True), start=1):
            names = [str(cell).strip() for cell in cells]
            if names[1:3] == ["Data", "Hora"]:
                absent = [title for title in _EREDES_COLUMNS.values() if title not in names[:-1]]
                if absent:
                    raise ValueError(
                        f"The E-REDES file has no column {absent[0]!r}. Export the quarter-hour consumption and "
                        "injection of a supply that injects."
                    )
                places = {name: names.index(title) for name, title in _EREDES_COLUMNS.items()}
            elif places is not None and any(cell is not None for cell in cells):
                row: dict[str, Any] = {"end": " ".join(names[1:3])}
                for name, place in places.items():
                    status = names[place + 1]
                    if status not in ("Real", "Estimada", "-"):
                        raise ValueError(f"Row {number} of the E-REDES file has the unknown status {status!r}.")
                    row[name] = np.nan if status == "-" else _eredes_power(cells[place], number)
                    row[f"{name}_estimated"] = status == "Estimada"
                rows.append(row)
    finally:
        workbook.close()
    if not rows:
        raise ValueError(f"The E-REDES file has no readings below the columns Data and Hora of {_EREDES_SHEET!r}.")
    return pd.DataFrame(rows)


def _eredes_power(cell: Any, number: int) -> float:
    """A power in kW, written as a number or as text with a decimal comma."""
    text = str(cell).strip()
    if isinstance(cell, (int, float)) or re.fullmatch(r"[0-9]+(,[0-9]+)?", text):
        power = float(text.replace(",", "."))
        if 0 <= power < np.inf:
            return power
    raise ValueError(f"Row {number} of the E-REDES file has {text!r} where a power in kW belongs.")


METER_SOURCES: dict[str, Callable[[str | os.PathLike[str]], MeterYear]] = {"eredes": read_eredes}
"""The reader of each source that ``breos convert-meter --source`` accepts."""

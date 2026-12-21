"""Read the date column of an input file in one date format.

Weather, battery-temperature and load files share this reader. ISO 8601 is
unambiguous, so its readers parse it directly; :func:`iso_timestamp_text`
turns every other accepted format into ISO 8601 text for them.
"""

import re
from typing import Any

import numpy as np
import pandas as pd

ISO_HINT = "Write the dates as yyyy-mm-dd HH:MM."

# 13/01/2025, 1.13.25 or 13-01-2025, alone or before a time that may have
# seconds, AM or PM, and a UTC offset. The numbers are day then month, or
# month then day: only the whole column can tell.
_DAY_AND_MONTH = re.compile(
    r"(?P<first>[0-9]{1,2})(?P<separator>[/.-])(?P<second>[0-9]{1,2})(?P=separator)(?P<year>[0-9]{4}|[0-9]{2})"
    r"(?:(?:\s*,\s*|\s+|[Tt])(?P<hour>[0-9]{1,2}):(?P<minute>[0-9]{2})(?::(?P<seconds>[0-9]{2}(?:\.[0-9]+)?))?"
    r"(?:\s*(?P<half>[AaPp])\.?\s?[Mm]\.?)?\s*(?P<offset>[Zz]|[+-][0-9]{2}(?::?[0-9]{2})?)?)?"
)

# A year first or a month by name leaves no doubt between day and month.
_YEAR_FIRST = r"(?:19|20)[0-9]{2}(?:[/. -][0-9]{1,2}[/. -][0-9]{1,2}|[0-9]{4})(?![0-9])"
_MONTH_NAME = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
_CLEAR_DATE = re.compile(
    rf"{_YEAR_FIRST}|(?=.*\b{_MONTH_NAME}\b)(?=.*\b[0-9]{{4}}\b)|[0-9]{{1,2}}[ /.-]{_MONTH_NAME}[ /.-][0-9]{{2}}\b",
    re.IGNORECASE,
)
_NUMERIC_DATE = re.compile(r"[0-9]{1,2}([/.-])[0-9]{1,2}\1(?:[0-9]{4}|[0-9]{2})(?![0-9])")


class TimestampFormatError(ValueError):
    """A column holds dates, but not in one format that can be read one way."""


def iso_timestamp_text(values: Any) -> pd.Series | None:
    """The ISO 8601 text of a column of dates in another format.

    One format holds for the whole column. Dates of two numbers and a year
    are read as day/month or as month/day, whichever gives real dates that
    never go back in time. Blank rows stay blank.

    Returns None when most rows are not dates in such a format: the column
    is ISO 8601, or holds labels.

    Raises:
        TimestampFormatError: If the rows mix formats, some do not parse, the
            dates go back in time, or both readings fit and differ.
    """
    column = pd.Series(values).reset_index(drop=True)
    text = column.dropna().astype(str).str.strip()
    if text.empty:
        return None
    matches = [_DAY_AND_MONTH.fullmatch(value) for value in text]
    if 2 * sum(match is not None for match in matches) >= len(text):
        iso = _read_day_and_month(text, matches)
    elif 2 * sum(_CLEAR_DATE.match(value) is not None for value in text) >= len(text):
        try:
            iso = pd.Series([stamp.isoformat() for stamp in pd.to_datetime(text, format="mixed")], index=text.index)
        except (ValueError, OverflowError) as exc:
            raise TimestampFormatError(
                f"the timestamp column looks like dates that do not parse ({exc}). {ISO_HINT}"
            ) from exc
    elif 2 * sum(_NUMERIC_DATE.match(value) is not None for value in text) >= len(text):
        raise TimestampFormatError(
            f"the timestamp column looks like dates in a format BREOS does not read ({text.iloc[0]!r}). {ISO_HINT}"
        )
    else:
        return None
    return iso.reindex(column.index)


def _read_day_and_month(text: pd.Series, matches: list[re.Match[str] | None]) -> pd.Series:
    """Rewrite day/month/year or month/day/year ``text`` as ISO 8601."""
    layouts = [
        None if match is None else (match["separator"], len(match["year"]), match["hour"] and bool(match["half"]))
        for match in matches
    ]
    # A date without a time is midnight in any layout with a time.
    clocks = {layout[2] for layout in layouts if layout is not None and layout[2] is not None}
    if len({layout[:2] for layout in layouts if layout is not None}) > 1 or len(clocks) > 1:
        raise TimestampFormatError(
            f"the timestamp column has more than one date format (the first is {text.iloc[0]!r}). {ISO_HINT}"
        )

    readings = {
        "day/month": [_iso_text(match, day="first", month="second") for match in matches],
        "month/day": [_iso_text(match, day="second", month="first") for match in matches],
    }
    parsed = {
        order: pd.to_datetime(pd.Series(iso, index=text.index), format="ISO8601", errors="coerce", utc=True)
        for order, iso in readings.items()
    }
    real = [order for order, stamps in parsed.items() if stamps.notna().all()]
    if not real:
        bad = min((stamps.isna().to_numpy() for stamps in parsed.values()), key=np.count_nonzero)
        position = int(np.argmax(bad))
        raise TimestampFormatError(
            f"the timestamp column has {int(bad.sum())} timestamps that do not parse "
            f"(first at data row {text.index[position]}: {text.iloc[position]!r})"
        )
    # A stamp may repeat, as local times do in autumn; the readers check the spacing.
    fitting = [order for order in real if parsed[order].is_monotonic_increasing]
    if not fitting:
        stamps = parsed[real[0]]
        position = int(np.flatnonzero((stamps.diff() < pd.Timedelta(0)).to_numpy())[0])
        raise TimestampFormatError(
            f"the timestamp column is not in time order: read as {real[0]}, data row {text.index[position]} ({text.iloc[position]!r}) "
            f"is earlier than the row before it ({text.iloc[position - 1]!r})"
        )
    if len(fitting) == 2 and not parsed["day/month"].equals(parsed["month/day"]):
        raise TimestampFormatError(
            f"the timestamp column can be read both as day/month and as month/day (the first date is {text.iloc[0]!r}). {ISO_HINT}"
        )
    return pd.Series(readings[fitting[0]], index=text.index)


def _iso_text(match: re.Match[str] | None, *, day: str, month: str) -> str | None:
    if match is None:
        return None
    year = match["year"]
    if len(year) == 2:
        # The POSIX rule: 69 to 99 are 1969 to 1999.
        year = f"{'19' if int(year) >= 69 else '20'}{year}"
    hour = int(match["hour"] or 0)
    if match["half"]:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if match["half"] in "Pp" else 0)
    clock = f"{hour:02}:{match['minute'] or '00'}:{match['seconds'] or '00'}"
    return f"{year}-{int(match[month]):02}-{int(match[day]):02}T{clock}{match['offset'] or ''}"

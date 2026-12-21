"""Read the date column of an input file in one date format.

Weather, battery-temperature and load files share this reader. They parse ISO
8601 themselves; :func:`iso_timestamp_text` turns every other accepted format
into ISO 8601 text for them. The formats are spelled out here because pandas
guesses each row on its own, which swaps day and month on days 1 to 12.
"""

import re
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

ISO_HINT = "Write the dates as yyyy-mm-dd HH:MM."

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_MONTH_NAME = (
    r"(?P<name>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?"
    r"|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
)
_WEEKDAY = r"(?:(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*\.?,?\s+)?"
_YEAR = r"(?P<year>(?:19|20)[0-9]{2}|[0-9]{2})(?![0-9])"
_CLOCK = (
    r"(?:(?:\s*,\s*|\s+|T|-)(?P<hour>[0-9]{1,2})(?::?(?P<minute>[0-9]{2}))?(?::?(?P<seconds>[0-9]{2}(?:\.[0-9]+)?))?"
    r"(?:\s*(?P<half>[AP])\.?\s?M\.?)?\s*(?P<offset>Z|UTC|GMT|[+-][0-9]{2}(?::?[0-9]{2})?)?)?"
)
# In a "numeric" date the two numbers are day then month, or month then day:
# only the whole column can tell.
_FORMATS = {
    kind: re.compile(_WEEKDAY + date + _CLOCK, re.IGNORECASE)
    for kind, date in {
        "numeric": rf"(?P<first>[0-9]{{1,2}})(?P<separator>[/. -])(?P<second>[0-9]{{1,2}})(?P=separator){_YEAR}",
        "year first": r"(?P<year>(?:19|20)[0-9]{2})(?P<separator>[/. -]?)(?P<month>[0-9]{1,2})(?P=separator)"
        r"(?P<day>[0-9]{1,2})",
        "day and month name": rf"(?P<day>[0-9]{{1,2}})[/. -]*{_MONTH_NAME}[/. -]*{_YEAR}",
        "year and month name": rf"{_YEAR}[/. -]*{_MONTH_NAME}[/. -]*(?P<day>[0-9]{{1,2}})",
        "month name and day": rf"{_MONTH_NAME}[/. -]*(?P<day>[0-9]{{1,2}})[/. ,-]+{_YEAR}",
    }.items()
}
# Text that starts like a date in some other format or language.
_DATE_LIKE = re.compile(
    r"(?:[^\W\d_]{2,3}\.?,?\s+)?(?:[0-9]{1,4}([/. -])[0-9]{1,2}\1[0-9]{2,4}(?![0-9])|[0-9]{8}[ T:]"
    r"|[0-9]{1,2}[/. -]*[^\W\d_]{3,9}\.?[/. -]*(?:19|20)[0-9]{2}(?![0-9])"
    r"|[^\W\d_]{3,9}\s+[0-9]{1,2}\s+[0-9]{1,2}:[0-9]{2}:[0-9]{2}\s+[0-9]{4}$)"
)


class TimestampFormatError(ValueError):
    """A column holds dates, but not in one format that can be read one way."""


class _Row(NamedTuple):
    """One date as written: its format, and the fields found in it."""

    kind: str
    fields: dict[str, str | None]

    @property
    def layout(self) -> tuple[str, str | None, int, bool]:
        """What every row of a column must share."""
        year = str(self.fields["year"])
        return self.kind, self.fields.get("separator"), len(year), self.fields["offset"] is not None


def iso_timestamp_text(values: Any) -> pd.Series | None:
    """The ISO 8601 text of a column of dates in another format.

    One format holds for the whole column. Dates of two numbers and a year
    are read as day/month or as month/day, whichever gives real dates that
    never go back in time. Blank rows stay blank.

    Returns None when most rows do not look like dates: the column holds
    labels.

    Raises:
        TimestampFormatError: If the rows mix formats or some do not parse, if
            the dates go back in time (unless the year comes first, which
            cannot be misread), or if both readings fit and differ.
    """
    column = pd.Series(values).reset_index(drop=True)
    text = column.dropna().astype(str).str.strip()
    rows = [_match(value) for value in text]
    if text.empty or 2 * sum(row is not None for row in rows) < len(rows):
        if not text.empty and 2 * sum(_DATE_LIKE.match(value) is not None for value in text) >= len(text):
            raise TimestampFormatError(
                f"the timestamp column looks like dates in a format BREOS does not read ({text.iloc[0]!r}). {ISO_HINT}"
            )
        return None
    found = [row for row in rows if row is not None]
    # A date without a time is midnight, on a 12-hour or a 24-hour clock.
    clocks = {row.fields["half"] is not None for row in found if row.fields["hour"] is not None}
    if len({row.layout for row in found}) > 1 or len(clocks) > 1:
        raise TimestampFormatError(
            f"the timestamp column has more than one date format (the first is {text.iloc[0]!r}). {ISO_HINT}"
        )
    return _read_in_order(text, rows, found[0].kind).reindex(column.index)


def _match(value: str) -> _Row | None:
    for kind, pattern in _FORMATS.items():
        match = pattern.fullmatch(value)
        if match is not None:
            return _Row(kind, match.groupdict())
    return None


def _read_in_order(text: pd.Series, rows: list[_Row | None], kind: str) -> pd.Series:
    """The ISO 8601 text of ``rows``, read in the one order that fits all of them."""
    orders = {"day/month": ("first", "second"), "month/day": ("second", "first")} if kind == "numeric" else {kind: None}
    readings = {
        order: pd.Series([_iso_text(row, fields) for row in rows], index=text.index) for order, fields in orders.items()
    }
    parsed = {
        order: pd.to_datetime(iso, format="ISO8601", errors="coerce", utc=True) for order, iso in readings.items()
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
    fitting = [order for order in real if kind == "year first" or parsed[order].is_monotonic_increasing]
    if not fitting:
        stamps = parsed[real[0]]
        position = int(np.flatnonzero((stamps.diff() < pd.Timedelta(0)).to_numpy())[0])
        raise TimestampFormatError(
            f"the timestamp column is not in time order: read as {real[0]}, data row {text.index[position]} "
            f"({text.iloc[position]!r}) is earlier than the row before it ({text.iloc[position - 1]!r})"
        )
    if len(fitting) == 2 and not parsed[fitting[0]].equals(parsed[fitting[1]]):
        raise TimestampFormatError(
            f"the timestamp column can be read both as day/month and as month/day (the first date is "
            f"{text.iloc[0]!r}). {ISO_HINT}"
        )
    return readings[fitting[0]]


def _iso_text(row: _Row | None, day_and_month: tuple[str, str] | None) -> str | None:
    """``row`` as ISO 8601 text; an impossible date or time stays unparseable."""
    if row is None:
        return None
    fields = row.fields
    if day_and_month is not None:
        day, month = (int(str(fields[name])) for name in day_and_month)
    else:
        name = fields.get("name")
        day = int(str(fields["day"]))
        month = int(str(fields["month"])) if name is None else _MONTHS.index(name[:3].lower()) + 1
    year = str(fields["year"])
    if len(year) == 2:
        # The POSIX rule: 69 to 99 are 1969 to 1999.
        year = f"{'19' if int(year) >= 69 else '20'}{year}"
    hour = int(fields["hour"] or 0)
    if fields["half"] is not None:
        if not 1 <= hour <= 12:
            return None
        hour = hour % 12 + (12 if fields["half"] in "Pp" else 0)
    offset = fields["offset"] or ""
    if offset.upper() in ("UTC", "GMT"):
        offset = "Z"
    return f"{year}-{month:02}-{day:02}T{hour:02}:{fields['minute'] or '00'}:{fields['seconds'] or '00'}{offset}"

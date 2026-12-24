"""One day of rainflow counting on arrays, for the compiled backend.

:func:`day_cycles` repeats ``rainflow.extract_cycles`` (rainflow 3.2.0) and the
filter and unit conversions of
:func:`breos.battery._detect_cycles_rainflow_arrays`, operation by operation
and in the same order on float64 values. Compiled without ``fastmath`` it
returns the same bits. The Python backend keeps the ``rainflow`` package.
"""

from __future__ import annotations

import numpy as np


def day_cycles(
    soc: np.ndarray,
    time_ticks: np.ndarray,
    ticks_per_second: float,
    min_doc_fraction: float,
    out_f: np.ndarray,
    out_i: np.ndarray,
) -> int:
    """Write the day's cycles and return how many there are.

    ``out_f[n]`` is ``(doc, mean_soc, count, mean_c_rate)`` and ``out_i[n]`` is
    ``(start_idx, end_idx)``. Both need ``len(soc)`` rows: each cycle removes
    at least one point, and a day has at most one point per sample.
    """
    n = len(soc)
    if n < 2:
        return 0
    values = np.empty(n)
    index = np.empty(n, dtype=np.int64)
    points = 0
    found = 0

    x_last = soc[0] * 100.0
    x = soc[1] * 100.0
    d_last = x - x_last
    # Position 0 is the first point, 1 .. n - 2 are candidates, n - 1 closes the series.
    for position in range(n):
        if position == 0:
            point_index, point_value = 0, x_last
        elif position < n - 1:
            x_next = soc[position + 1] * 100.0
            if x_next == x:
                continue
            d_next = x_next - x
            is_reversal = d_last * d_next < 0
            point_index, point_value = position, x
            x = x_next
            d_last = d_next
            if not is_reversal:
                continue
        else:
            if n == 2:
                # The package yields no closing point for a series of two.
                break
            point_index, point_value = n - 1, soc[n - 1] * 100.0
        index[points] = point_index
        values[points] = point_value
        points += 1

        while points >= 3:
            x_range = abs(values[points - 1] - values[points - 2])
            y_range = abs(values[points - 2] - values[points - 3])
            if x_range < y_range:
                break
            if points == 3:
                found = _store(
                    values, index, 0, 0.5, time_ticks, ticks_per_second, min_doc_fraction, out_f, out_i, found
                )
                for k in range(2):
                    values[k] = values[k + 1]
                    index[k] = index[k + 1]
                points = 2
            else:
                found = _store(
                    values, index, points - 3, 1.0, time_ticks, ticks_per_second, min_doc_fraction, out_f, out_i, found
                )
                values[points - 3] = values[points - 1]
                index[points - 3] = index[points - 1]
                points -= 2

    for first in range(points - 1):
        found = _store(values, index, first, 0.5, time_ticks, ticks_per_second, min_doc_fraction, out_f, out_i, found)
    return found


def _store(
    values: np.ndarray,
    index: np.ndarray,
    first: int,
    count: float,
    time_ticks: np.ndarray,
    ticks_per_second: float,
    min_doc_fraction: float,
    out_f: np.ndarray,
    out_i: np.ndarray,
    found: int,
) -> int:
    """Write the cycle between points ``first`` and ``first + 1`` unless it is too shallow."""
    doc = abs(values[first] - values[first + 1]) / 100.0
    if doc < min_doc_fraction:
        return found
    start, end = index[first], index[first + 1]
    duration_h = (time_ticks[end] - time_ticks[start]) / ticks_per_second / 3600.0
    out_f[found, 0] = doc
    out_f[found, 1] = 0.5 * (values[first] + values[first + 1]) / 100.0
    out_f[found, 2] = count
    out_f[found, 3] = doc / duration_h if duration_h > 0 else 0.0
    out_i[found, 0] = start
    out_i[found, 1] = end
    return found + 1

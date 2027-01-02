"""Yearly row totals added up day by day, with the bits of ``np.add.reduce`` over the whole year.

A summary year needs each row's total, not the row. Writing a year of 15-minute
rows to memory and reading them back is 30 MB of traffic a year: with a worker
on every core, a Monte Carlo study waits for memory, not for arithmetic. So the
compiled battery pass keeps one day of rows, in the processor's first cache,
and adds each day to the totals here.

A float total depends on the order of the additions, and a summary's totals are
those of the detailed frame to the last bit. NumPy halves a long row until a
piece has at most 128 values, adds a piece in eight interleaved lanes, and adds
the pieces up the same tree. :func:`totals_plan` lays out that tree, and
:func:`add_day` and :func:`finish_totals` walk it. Every piece starts at a
multiple of eight steps, so a day of a multiple of eight steps never splits a
group of lanes. :func:`matches_numpy` checks the order against the installed
NumPy; where it differs, the caller keeps the rows.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np

# NumPy's PW_BLOCKSIZE, and its number of lanes.
_PIECE = 128
LANES = 8


class RowTotals(NamedTuple):
    """The running totals of ``rows``, and the plan they follow. No rows: nothing is added up."""

    rows: np.ndarray
    piece_ends: np.ndarray
    # Pairs (a, b), in order: piece a's total takes in piece b's.
    merges: np.ndarray
    # One row of lanes per row, for the piece in progress.
    lanes: np.ndarray
    # One row per piece, one column per row.
    pieces: np.ndarray
    # The piece in progress.
    position: np.ndarray


def add_day(day: np.ndarray, lo: int, hi: int, totals: RowTotals) -> None:
    """Add steps ``[lo, hi)``, which columns 0 on of ``day`` hold, to the totals."""
    rows, piece_ends, _, lanes, pieces, position = totals
    piece = position[0]
    start = lo
    while start < hi:
        piece_end = piece_ends[piece]
        end = min(hi, piece_end)
        # Only the year's last piece can end between two groups of lanes.
        grouped = end - (end - start) % LANES
        for j in range(len(rows)):
            values = day[rows[j]]
            lane = lanes[j]
            r0, r1, r2, r3 = lane[0], lane[1], lane[2], lane[3]
            r4, r5, r6, r7 = lane[4], lane[5], lane[6], lane[7]
            for i in range(start - lo, grouped - lo, LANES):
                r0 += values[i]
                r1 += values[i + 1]
                r2 += values[i + 2]
                r3 += values[i + 3]
                r4 += values[i + 4]
                r5 += values[i + 5]
                r6 += values[i + 6]
                r7 += values[i + 7]
            if end == piece_end:
                total = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
                for i in range(grouped - lo, end - lo):
                    total += values[i]
                pieces[piece, j] = total
                r0 = r1 = r2 = r3 = r4 = r5 = r6 = r7 = 0.0
            lane[0], lane[1], lane[2], lane[3] = r0, r1, r2, r3
            lane[4], lane[5], lane[6], lane[7] = r4, r5, r6, r7
        if end == piece_end:
            piece += 1
        start = end
    position[0] = piece


def finish_totals(totals: RowTotals) -> None:
    """Leave each row's total in the first row of ``pieces``."""
    _, _, merges, _, pieces, _ = totals
    for k in range(len(merges)):
        into, other = merges[k, 0], merges[k, 1]
        for j in range(pieces.shape[1]):
            pieces[into, j] += pieces[other, j]
    for j in range(pieces.shape[1]):
        # NumPy's sum starts from 0.0, so a row of -0.0 has the total 0.0.
        pieces[0, j] += 0.0


@lru_cache(maxsize=8)
def totals_plan(n_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """``(piece_ends, merges)`` of ``np.add.reduce`` over ``n_steps`` contiguous values, at least eight."""
    ends: list[int] = []
    merges: list[tuple[int, int]] = []

    def split(start: int, length: int) -> int:
        if length <= _PIECE:
            ends.append(start + length)
            return len(ends) - 1
        half = length // 2
        half -= half % LANES
        left = split(start, half)
        right = split(start + half, length - half)
        merges.append((left, right))
        return left

    split(0, n_steps)
    return np.array(ends, dtype=np.int64), np.array(merges, dtype=np.int64).reshape(-1, 2)


def row_totals(rows: np.ndarray, n_steps: int) -> RowTotals:
    """Totals of ``rows`` at zero, for a year of ``n_steps``."""
    piece_ends, merges = totals_plan(n_steps)
    return RowTotals(
        rows,
        piece_ends,
        merges,
        np.zeros((len(rows), LANES)),
        np.empty((len(piece_ends), len(rows))),
        np.zeros(1, dtype=np.int64),
    )


NO_ROWS = np.empty(0, dtype=np.int64)


@lru_cache(maxsize=1)
def matches_numpy() -> bool:
    """Whether the installed NumPy adds in the order above; asked once per process."""
    n_steps, day = 1003, 24
    values = np.random.default_rng(0).uniform(-1.0, 1.0, (2, n_steps)) * 10.0 ** np.arange(-8, 9).repeat(59)
    totals = row_totals(np.arange(2), n_steps)
    for lo in range(0, n_steps, day):
        add_day(values[:, lo : lo + day], lo, min(lo + day, n_steps), totals)
    finish_totals(totals)
    return bool((totals.pieces[0] == [np.add.reduce(row) for row in values]).all())

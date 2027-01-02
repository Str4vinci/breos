"""Yearly row totals added up day by day, with the bits of ``np.add.reduce`` over the whole year.

A summary year needs each row's total, not the row. Writing a year of 15-minute
rows to memory and reading them back is 30 MB of traffic a year: with a worker
on every core, a Monte Carlo study waits for memory more than for arithmetic. So the
compiled battery pass keeps one day of rows, which the processor's caches hold,
and adds each day to the totals here.

A float total depends on the order of the additions, and a summary's totals are
those of the detailed frame to the last bit. NumPy halves a long row until a
piece has at most 128 values, adds a piece in eight interleaved lanes, and adds
the pieces up the same tree. :func:`totals_plan` lays out that tree, and
:func:`add_day` and :func:`finish_totals` walk it. Every piece starts at a
multiple of eight steps, so a day of a multiple of eight steps never splits a
group of lanes.

Older NumPy versions, 2.0 among them, first cut the row into blocks of
``np.getbufsize()`` values, 8192 by default, and add the blocks up in turn.
:func:`numpys_block` finds which of the two the installed NumPy does. If it
does neither, or the buffer size is not the default, the caller keeps the rows.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple, Optional

import numpy as np

# NumPy's PW_BLOCKSIZE, and its number of lanes.
_PIECE = 128
LANES = 8
# NumPy's default buffer size, in values.
_BLOCK = 8192
# Doubles in a cache line.
_LINE = 8


class RowTotals(NamedTuple):
    """The running totals of every column of a steps matrix, and the plan they follow. No columns: nothing is added."""

    piece_ends: np.ndarray
    # Pairs (a, b), in order: piece a's total takes in piece b's.
    merges: np.ndarray
    # A row of column totals per lane, for the piece in progress.
    lanes: np.ndarray
    # A row of column totals per piece.
    pieces: np.ndarray
    # The piece in progress.
    position: np.ndarray


def add_day(steps: np.ndarray, lo: int, hi: int, totals: RowTotals) -> None:
    """Add steps ``[lo, hi)``, the first rows of ``steps``, to the totals.

    One step adds to one lane of every column, neighbours in memory, which
    compiles to vector additions. Both matrices come from
    :func:`aligned_rows`: across cache lines these take over twice the time.
    """
    piece_ends, _, lanes, pieces, position = totals
    width = lanes.shape[1]
    if width == 0:
        return
    piece = position[0]
    start = lo
    while start < hi:
        piece_end = piece_ends[piece]
        end = min(hi, piece_end)
        # Only the year's last piece can end between two groups of lanes.
        grouped = end - (end - start) % LANES
        for i in range(start, grouped):
            lane = (i - start) % LANES
            for j in range(width):
                lanes[lane, j] += steps[i - lo, j]
        if end == piece_end:
            for j in range(width):
                pieces[piece, j] = ((lanes[0, j] + lanes[1, j]) + (lanes[2, j] + lanes[3, j])) + (
                    (lanes[4, j] + lanes[5, j]) + (lanes[6, j] + lanes[7, j])
                )
            for i in range(grouped, end):
                for j in range(width):
                    pieces[piece, j] += steps[i - lo, j]
            for lane in range(LANES):
                for j in range(width):
                    lanes[lane, j] = 0.0
            piece += 1
        start = end
    position[0] = piece


def finish_totals(totals: RowTotals) -> None:
    """Leave each column's total in the first row of ``pieces``."""
    _, merges, _, pieces, _ = totals
    for k in range(len(merges)):
        into, other = merges[k, 0], merges[k, 1]
        for j in range(pieces.shape[1]):
            pieces[into, j] += pieces[other, j]
    for j in range(pieces.shape[1]):
        # NumPy's sum starts from 0.0, so a row of -0.0 has the total 0.0.
        pieces[0, j] += 0.0


@lru_cache(maxsize=16)
def totals_plan(n_steps: int, block: int) -> tuple[np.ndarray, np.ndarray]:
    """``(piece_ends, merges)`` of a sum over ``n_steps`` values that adds blocks of ``block`` in turn."""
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

    for start in range(0, n_steps, block):
        first = split(start, min(block, n_steps - start))
        if start > 0:
            merges.append((0, first))
    plan = np.array(ends, dtype=np.int64), np.array(merges, dtype=np.int64).reshape(-1, 2)
    for array in plan:
        array.flags.writeable = False
    return plan


@lru_cache(maxsize=1)
def _numpy_adds_in_blocks() -> Optional[bool]:
    """Whether the installed NumPy adds a long row in blocks, or None if neither order, or both, give its bits.

    Asked once per process, of :func:`add_day` and :func:`finish_totals`
    themselves, on rows longer than a block whose values differ widely in size.
    """
    n_steps, width, day = _BLOCK + 1003, 2 * _LINE, 24
    rng = np.random.default_rng(0)
    steps = aligned_rows(n_steps, width)
    steps[:] = rng.uniform(-1.0, 1.0, steps.shape) * 10.0 ** rng.uniform(-8.0, 8.0, steps.shape)
    expected = [float(np.add.reduce(column)) for column in steps.T.copy()]
    matches = []
    for block in (n_steps, _BLOCK):
        totals = row_totals(width, n_steps, block)
        for lo in range(0, n_steps, day):
            add_day(steps[lo : lo + day], lo, min(lo + day, n_steps), totals)
        finish_totals(totals)
        matches.append(totals.pieces[0].tolist() == expected)
    one_tree, blocks = matches
    return None if one_tree == blocks else blocks


def numpys_block(n_steps: int) -> Optional[int]:
    """The ``block`` with which :func:`totals_plan` adds as the installed NumPy does, or None to keep the rows.

    None too for a buffer size the user changed: NumPy may then cut inside a piece.
    """
    if np.getbufsize() != _BLOCK:
        return None
    in_blocks = _numpy_adds_in_blocks()
    if in_blocks is None:
        return None
    return _BLOCK if in_blocks else n_steps


def aligned_rows(n_rows: int, width: int) -> np.ndarray:
    """A zeroed matrix whose rows start on a cache line: at least ``width`` wide, rounded up to whole lines."""
    width = -(-width // _LINE) * _LINE
    memory = np.zeros(n_rows * width + _LINE)
    first = -(memory.ctypes.data // memory.itemsize) % _LINE
    return memory[first : first + n_rows * width].reshape(n_rows, width)


def row_totals(width: int, n_steps: int, block: int) -> RowTotals:
    """Totals, at zero, of steps ``width`` columns wide, for a year of ``n_steps`` on :func:`totals_plan`."""
    piece_ends, merges = totals_plan(n_steps, block)
    return RowTotals(
        piece_ends,
        merges,
        aligned_rows(LANES, width),
        aligned_rows(len(piece_ends), width),
        np.zeros(1, dtype=np.int64),
    )

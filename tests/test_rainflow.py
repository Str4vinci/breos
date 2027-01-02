"""Rainflow counting in breos._rainflow.

The ASTM example pins the counts the standard publishes. The comparison with
the `rainflow` package, a dev-only dependency kept as an independent oracle,
pins the conventions the standard leaves open.
"""

from collections import defaultdict

import numpy as np
import pytest

from breos._rainflow import extract_cycles

# ASTM E1049-85 (2011), section 5.4.4 and its figure: the load history and the
# range counts the standard's worked example lists.
ASTM_SERIES = [-2, 1, -3, 5, -1, 3, -4, 4, -2]
ASTM_RANGE_COUNTS = {3: 0.5, 4: 1.5, 6: 0.5, 8: 1.0, 9: 0.5}


def test_astm_e1049_worked_example():
    counts: dict[float, float] = defaultdict(float)
    for rng, _mean, count, _start, _end in extract_cycles(ASTM_SERIES):
        counts[rng] += count
    assert dict(counts) == ASTM_RANGE_COUNTS


def _oracle_series():
    rng = np.random.default_rng(20261104)
    for n in range(7):
        for _ in range(50):
            yield rng.integers(0, 3, n).astype(float)
    for case in range(1500):
        n = int(rng.integers(3, 400))
        kind = case % 5
        if kind == 0:
            yield rng.random(n)
        elif kind == 1:
            yield np.cumsum(rng.normal(size=n))
        elif kind == 2:
            yield rng.integers(0, 5, n).astype(float)  # many ties and plateaus
        elif kind == 3:
            yield np.round(np.clip(np.cumsum(rng.normal(0.0, 0.1, n)) + 0.5, 0.0, 1.0), 2)
        else:
            yield np.repeat(rng.random(n // 4 + 1), rng.integers(1, 6, n // 4 + 1))[:n]


def test_matches_rainflow_package_exactly():
    rainflow = pytest.importorskip("rainflow")
    for series in _oracle_series():
        if len(series) == 2:
            continue  # rainflow 3.3 counts a half cycle here, and 3.2 none. A day has more samples.
        assert list(extract_cycles(series)) == list(rainflow.extract_cycles(series))


def test_without_a_tolerance_the_last_digit_is_a_move():
    """BLAST and other callers of ``extract_cycles`` keep the exact rule."""
    cycles = extract_cycles([0.8, 0.8, 0.8000000000000002, 0.5])

    assert [(start, end) for *_, start, end in cycles] == [(0, 2), (2, 3)]

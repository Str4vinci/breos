"""The compiled day's rainflow count returns the rainflow package's cycles, bit for bit."""

import numpy as np
import pytest

from breos.battery import _detect_cycles_rainflow_arrays

pytest.importorskip("numba")

from breos._numba_dispatch import require_numba_day_cycles  # noqa: E402


def _days():
    rng = np.random.default_rng(20261224)
    for n in (0, 1, 2, 3, 4, 5, 24, 96):
        yield np.full(n, 0.5)
        for _ in range(60):
            yield rng.uniform(0.1, 0.9, n)
            # Plateaus and repeated levels, as a full or empty battery gives.
            yield np.clip(np.cumsum(rng.normal(0.0, 0.1, n)) + 0.5, 0.1, 0.9)
            yield rng.integers(0, 4, n) / 10.0
            # Swings around the depth limit and rounding residue.
            yield 0.5 + rng.choice([0.0, 1e-17, 1e-12, 0.005, 0.01, -0.01], n)
    # Damped and growing swings leave the longest residue and the deepest nesting.
    swing = np.where(np.arange(96) % 2, 1.0, -1.0)
    yield 0.5 + 0.4 * swing * np.linspace(1.0, 0.0, 96)
    yield 0.5 + 0.4 * swing * np.linspace(0.0, 1.0, 96)


@pytest.mark.parametrize("ticks_per_second", [1.0, 1e6, 1e9])
def test_compiled_day_matches_the_package(ticks_per_second):
    detect = require_numba_day_cycles()
    cycles = 0
    for soc in _days():
        ticks = 1_767_225_600 * int(ticks_per_second) + np.arange(len(soc), dtype=np.int64) * int(
            900 * ticks_per_second
        )
        expected = _detect_cycles_rainflow_arrays(soc, ticks, ticks_per_second)
        found = detect(soc, ticks, ticks_per_second)
        assert [{k: repr(float(v)) for k, v in c.items()} for c in found] == [
            {k: repr(float(v)) for k, v in c.items()} for c in expected
        ]
        cycles += len(found)
    assert cycles > 1000

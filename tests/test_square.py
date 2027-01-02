"""The dispatch's square is the C library's pow, bit for bit, in Python and compiled."""

import math

import numpy as np
import pytest

from breos._dispatch import _square


def _values():
    rng = np.random.default_rng(11)
    spread = 10.0 ** rng.uniform(-170.0, 150.0, 50_000) * rng.choice([-1.0, 1.0], 50_000)
    # Just below and above a power of two, where the spacing of floats changes.
    edges = [
        math.nextafter(2.0**exponent, side) for exponent in (-400, -30, -1, 0, 1, 30, 400) for side in (0.0, math.inf)
    ]
    special = [0.0, -0.0, 1.0, 5e-324, 1e-100, 1e100, math.inf, -math.inf, math.nan, *(math.sqrt(x) for x in edges)]
    return np.concatenate((rng.random(300_000), spread, edges, special))


def test_the_square_is_the_librarys():
    values = _values().tolist()
    assert (
        np.array([_square(x, 2.0) for x in values]).tobytes() == np.array([math.pow(x, 2.0) for x in values]).tobytes()
    )


def test_the_compiled_square_is_the_librarys():
    numba = pytest.importorskip("numba")
    from breos import _numba_dispatch_kernels  # noqa: F401 - registers the helpers as jitable

    @numba.njit
    def squares(values, two):
        out = np.empty(len(values))
        for i in range(len(values)):
            out[i] = _square(values[i], two)
        return out

    values = _values()
    assert squares(values, 2.0).tobytes() == np.array([math.pow(x, 2.0) for x in values.tolist()]).tobytes()


def test_a_numpy_scalar_squares_in_double_precision_without_warnings():
    with np.errstate(all="raise"):
        assert _square(np.float32(0.37519), 2.0) == math.pow(np.float32(0.37519), 2.0)
        assert _square(np.float64(1e-170), 2.0) == 0.0

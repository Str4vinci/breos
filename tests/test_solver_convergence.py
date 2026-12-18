"""Search error on the represented curves, independent of cell-level accuracy."""

import numpy as np
import pytest

from breos.electrical import _curves_power, _CurveSource
from tests.solver_cases import CASES, SEED, represented

# A 8k-point global grid plus local polishing resolves these represented
# curves much more closely than 0.01%. This tolerance covers the production
# search's finite bracketing and golden-section precision, not compression.
TOL = 1e-4
DENSE_POINTS = 8193


def polish(grid, power):
    """Dense global maximum, then an independent local golden search."""
    values = power(grid)
    rows = np.arange(len(grid))
    best = values.argmax(axis=1)
    maximum = values[rows, best]
    low = grid[rows, np.maximum(best - 1, 0)]
    high = grid[rows, np.minimum(best + 1, grid.shape[1] - 1)]
    ratio = (5**0.5 - 1) / 2
    for _ in range(45):
        left, right = high - ratio * (high - low), low + ratio * (high - low)
        pl, pr = power(left[:, None])[:, 0], power(right[:, None])[:, 0]
        maximum = np.maximum(maximum, np.maximum(pl, pr))
        low, high = np.where(pl >= pr, low, left), np.where(pl >= pr, right, high)
    return maximum.clip(min=0.0)


def string_reference(curve, v_min=0.0, v_max=np.inf, current_limit=np.inf):
    select = np.arange(len(curve.mismatched))
    scale = curve.scale[curve.mismatched]
    top = np.minimum(curve._photocurrents.max(axis=0), current_limit / scale)
    low, high = np.zeros(len(top)), top.copy()
    for _ in range(55):
        mid = (low + high) / 2
        above = curve._terminal_voltage(mid, select, True) > v_max
        low, high = np.where(above, mid, low), np.where(above, high, mid)
    start = high if np.isfinite(v_max) else np.zeros(len(top))
    low, high = start.copy(), top.copy()
    for _ in range(55):
        mid = (low + high) / 2
        above = curve._terminal_voltage(mid, select, True) >= v_min
        low, high = np.where(above, mid, low), np.where(above, high, mid)
    end = low
    grid = start[:, None] + (end - start)[:, None] * np.linspace(0, 1, DENSE_POINTS)
    # Include both sides of each represented breakdown discontinuity.
    edges = curve._short_circuits.T
    grid = np.sort(
        np.concatenate(
            (
                grid,
                np.clip(edges * (1 - 1e-10), start[:, None], end[:, None]),
                np.clip(edges * (1 + 1e-10) + 1e-12, start[:, None], end[:, None]),
            ),
            axis=1,
        ),
        axis=1,
    )

    def power(current):
        voltage = curve._voltage(current, select) - scale[:, None] * curve.cable_ohm * current
        ok = (voltage >= v_min) & (voltage <= v_max) & (current * scale[:, None] <= current_limit)
        return np.where(ok, current * voltage * scale[:, None], -np.inf)

    return polish(grid, power)


def exact_currents(sources, voltage):
    """Each source's signed current at one voltage per step, bisected on its exact curve where it is tabled.

    Above a tabled string's open-circuit voltage its reverse current is read
    as the solver reads it.
    """
    rows = np.ones(len(voltage), dtype=bool)
    out = []
    for source in sources:
        current = source.current(voltage, rows, signed=True)
        curve = source.curve
        steps = curve.mismatched
        forward = steps[voltage[steps] <= curve.v_oc[steps]]
        select = np.searchsorted(steps, forward)
        low, high = np.zeros(forward.size), curve._table_i[select, -1].copy()
        for _ in range(100):
            middle = (low + high) / 2
            above = curve._terminal_voltage(middle, select, True) > voltage[forward]
            low, high = np.where(above, middle, low), np.where(above, high, middle)
        current[forward] = curve.scale[forward] * (low + high) / 2
        out.append(current)
    return np.asarray(out)


def dense_currents(sources, samples=40001):
    """Each source's currents at any voltages per step, read off its exact curve densely sampled in current."""
    readers = []
    for source in sources:
        curve = source.curve
        steps = curve.mismatched
        select = np.arange(steps.size)
        grid = np.linspace(0.0, 1.0, samples) * curve._table_i[:, -1:]
        grid = np.sort(np.concatenate((grid, np.clip(curve._table_i, 0.0, None)), axis=1), axis=1)
        voltage = curve._voltage(grid, select) - (curve.scale[steps] * curve.cable_ohm)[:, None] * grid
        readers.append((source, steps, voltage[:, ::-1], (curve.scale[steps][:, None] * grid)[:, ::-1]))

    def currents(voltage):
        rows = np.ones(voltage.shape[0], dtype=bool)
        out = []
        for source, steps, rising_v, current in readers:
            read = source.current(voltage, rows, signed=True)
            query = voltage[steps].reshape(steps.size, -1)
            dense = np.stack([np.interp(q, v, i) for q, v, i in zip(query, rising_v, current, strict=True)])
            forward = query <= source.curve.v_oc[steps][:, None]
            read[steps] = np.where(forward, dense, read[steps].reshape(query.shape)).reshape(read[steps].shape)
            out.append(read)
        return np.asarray(out)

    return currents


def parallel_reference(sources, v_min, v_max, current_limit, string_limit):
    upper = np.minimum(v_max, np.max([s.v_oc for s in sources], axis=0))
    lower = np.full(len(upper), float(v_min))
    currents = dense_currents(sources)

    def allowed(voltage):
        each = currents(voltage)
        return (each.sum(axis=0) <= current_limit + 1e-9) & (each.max(axis=0) <= string_limit + 1e-9)

    low, high = lower.copy(), upper.copy()
    for _ in range(60):
        mid = (low + high) / 2
        ok = allowed(mid)
        low, high = np.where(ok, low, mid), np.where(ok, mid, high)
    lower = np.maximum(lower, high)
    feasible = (lower <= upper) & allowed(lower)
    grid = lower[:, None] + (upper - lower).clip(min=0.0)[:, None] * np.linspace(0, 1, DENSE_POINTS)

    def power(voltage):
        return voltage * currents(voltage).sum(axis=0)

    return np.where(feasible, polish(grid, power), 0.0)


@pytest.mark.parametrize("diodes,parallel,breakdown", [(3, 2, -3.0)])
def test_string_peak_convergence(diodes, parallel, breakdown):
    curve = represented(SEED, diodes, parallel, breakdown)
    rows = np.ones(CASES, dtype=bool)
    for limits in [(0.0, np.inf, np.inf), (65.0, 130.0, 3.5)]:
        production, voltage = curve.constrained_mpp(rows, *limits)
        lit = production > 1e-6
        current = np.divide(production, voltage, out=np.zeros(CASES), where=voltage > 0)
        assert np.all(voltage[lit] >= limits[0] - 1e-7)
        assert np.all(voltage[lit] <= limits[1] + 1e-7)
        assert np.all(current[lit] <= limits[2] + 1e-7)
        exact = curve._terminal_voltage(current / curve.scale, np.arange(CASES), True)
        np.testing.assert_allclose(exact[lit], voltage[lit], rtol=TOL, atol=1e-6)
        reference = string_reference(curve, *limits)
        gap = (reference - production) / np.maximum(reference, 1.0)
        print(f"string {diodes, parallel, breakdown} {limits}: worst gap={gap.max():.9g}; excess={-gap.min():.9g}")
        np.testing.assert_allclose(
            production,
            reference,
            rtol=TOL,
            atol=1e-6,
            err_msg=f"seed={SEED}, layout={diodes, parallel, breakdown}, limits={limits}",
        )


@pytest.mark.parametrize("diodes,parallel,breakdown", [(2, 2, -5.5)])
def test_parallel_peak_convergence(diodes, parallel, breakdown):
    sources = [_CurveSource(represented(SEED + j, diodes, parallel, breakdown)) for j in range(3)]
    for limits in [(0.0, np.inf, np.inf, np.inf), (65.0, 130.0, 9.0, 4.0)]:
        _, production, voltage = _curves_power(sources, *limits)
        lit = production > 1e-6
        each = exact_currents(sources, voltage)
        assert np.all(voltage[lit] >= limits[0] - 1e-7)
        assert np.all(voltage[lit] <= limits[1] + 1e-7)
        assert np.all(each[:, lit].sum(axis=0) <= limits[2] + 1e-7)
        assert np.all(each[:, lit] <= limits[3] + 1e-7)
        np.testing.assert_allclose(production[lit], (voltage * each.sum(axis=0))[lit], rtol=TOL, atol=1e-6)
        reference = parallel_reference(sources, *limits)
        gap = (reference - production) / np.maximum(reference, 1.0)
        print(f"parallel {diodes, parallel, breakdown} {limits}: worst gap={gap.max():.9g}; excess={-gap.min():.9g}")
        np.testing.assert_allclose(
            production,
            reference,
            rtol=TOL,
            atol=1e-6,
            err_msg=f"seed={SEED}, layout={diodes, parallel, breakdown}, limits={limits}",
        )


def test_global_peaks_at_the_voltage_edge():
    curves = [represented(SEED + j, 3, 1, -3.0, cases=3) for j in range(2)]
    rows = np.ones(3, dtype=bool)
    production, voltage = curves[0].constrained_mpp(rows, 0.0, 1.0, np.inf)
    reference = string_reference(curves[0], 0.0, 1.0)
    np.testing.assert_allclose(production, reference, rtol=TOL, atol=1e-6)
    np.testing.assert_allclose(voltage, 1.0, atol=1e-6)
    sources = [_CurveSource(curve) for curve in curves]
    _, production, voltage = _curves_power(sources, 0.0, 1.0, np.inf, np.inf)
    reference = parallel_reference(sources, 0.0, 1.0, np.inf, np.inf)
    np.testing.assert_allclose(production, reference, rtol=TOL, atol=1e-6)
    np.testing.assert_allclose(voltage, 1.0, atol=1e-6)


def challenging_string():
    # Highest sampled peak: 466.29 W; a lower-ranked bracket refines to
    # 468.04 W. Isolating this step preserves the represented shading inputs.
    return represented(1001, 3, 2, -3.0, cases=64, step=52)


def challenging_parallel():
    # The broad peak wins the 256-point ranking, but another bracket's
    # narrower peak wins after refinement (501.75 W versus 502.26 W).
    return [_CurveSource(represented(1003 + j, 6, 1, -15.0, cases=64, step=41)) for j in range(3)]


def test_a_lower_ranked_string_peak_wins_after_refinement():
    curve = challenging_string()
    reference = string_reference(curve)
    np.testing.assert_allclose(curve.mpp, reference, rtol=TOL, atol=1e-6)


def test_a_lower_ranked_parallel_peak_wins_after_refinement():
    sources = challenging_parallel()
    reference = parallel_reference(sources, 0.0, np.inf, np.inf, np.inf)
    production = _curves_power(sources, 0.0, np.inf, np.inf, np.inf)[1]
    np.testing.assert_allclose(production, reference, rtol=TOL, atol=1e-6)

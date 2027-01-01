"""The compiled solver of strings in parallel on one MPPT input, against a scan of the summed curves."""

import math

import numpy as np
import pytest

pytest.importorskip("numba")

from breos.pv import _shaded_string_kernel as lone  # noqa: E402
from breos.pv import _shared_input_kernel as kernel  # noqa: E402
from tests.solver_cases import represented  # noqa: E402

DIODE, BYPASS = 1.8, 0.5
UNLIMITED = (0.0, math.inf, math.inf, math.inf)


def _strings(photo, *, weight=None, saturation=1e-10, series=0.3, scale=1.0, count=1.0, cable=0.0):
    """One step of strings whose substrings are thirds of a module; ``photo`` has the axes string, unit and chain."""
    photo = np.asarray(photo, dtype=float)
    strings, units, chains = photo.shape
    split = (strings, 1, units, 2, 1)
    light, share = np.zeros(split), np.zeros(split)
    light[:, 0, :, :chains, 0], share[:, 0, :, :chains, 0] = photo, 1 / 3
    one = np.ones((strings, 1))
    with np.errstate(divide="ignore"):
        shunt = np.where(light > 0, 3000.0 / light, np.inf)
    scales = one * np.reshape(scale, (-1, 1))
    return kernel.Strings(
        weight=np.ones((strings, 1, units)) if weight is None else np.asarray(weight, dtype=float)[:, None],
        share=share, photo=light, shunt=shunt, saturation=saturation * one, series=series * one, diode=DIODE * one,
        scale=scales, amps=scales * np.reshape(count, (-1, 1)), cable=scales * np.reshape(cable, (-1, 1)),
        best_v=0.0 * one, best_i=0.0 * one,
    )  # fmt: skip


def _solve(strings, v_min=0.0, v_max=math.inf, current_limit=math.inf, string_limit=math.inf, threshold=0.0):
    solved = kernel.solve_inputs(strings, BYPASS, v_min, v_max, current_limit, string_limit, threshold)
    return [values[0] if len(values) == 1 else values for values in solved]


def _curve(strings, s, t=0):
    """The other solver's arguments for one string's voltage, and its switching currents."""
    units = int((strings.weight[s, t] > 0).sum())
    shares, photo, shunt = (getattr(strings, name)[s, t, :units].copy() for name in ("share", "photo", "shunt"))
    own = strings.saturation[s, t], strings.series[s, t], strings.diode[s, t]
    limit = np.full((units, 2), -1.0)
    for u in range(units):
        for h in range(2):
            parts = [
                lone.module_short_circuit(photo[u, h, p], own[0], own[1], shunt[u, h, p], own[2])
                for p in np.flatnonzero(shares[u, h] > 0)
            ]
            limit[u, h] = min(parts) if parts else -1.0
    carries = np.where(limit[:, 1] >= 0, limit.sum(axis=1) / 2, limit[:, 0])
    weight = strings.weight[s, t, :units].copy()
    return (weight, shares, photo, shunt, limit, *own, BYPASS, strings.cable[s, t]), np.unique(carries)


def _current(curve, top, voltage):
    """The current at a voltage, by bisection on the curve."""
    low, high = -60.0, top
    for _ in range(70):
        middle = 0.5 * (low + high)
        if lone._string(middle, *curve)[0] > voltage:
            low = middle
        else:
            high = middle
    return low


def _scan(strings, v_min, v_max, current_limit, string_limit, t=0):
    """The best power of a scan that is refined three times, and a function for the currents at a voltage."""
    curves = [(s, *_curve(strings, s, t)) for s in range(len(strings.scale)) if strings.amps[s, t] > 0]

    def currents(voltage):
        each = [(s, _current(curve, limits[-1], voltage)) for s, curve, limits in curves]
        return sum(strings.amps[s, t] * i for s, i in each), max(strings.scale[s, t] * i for s, i in each)

    switches = [
        lone._string(side, *curve)[0]
        for _, curve, limits in curves
        for current in limits
        for side in (current, np.nextafter(current, math.inf))
    ]
    v_max = min(v_max, max(lone._string(0.0, *curve)[0] for _, curve, _ in curves))
    if v_min > v_max:
        return 0.0, currents
    voltages, best = np.concatenate([np.linspace(v_min, v_max, 60), switches]), 0.0
    for _ in range(4):
        voltages = np.unique(np.clip(voltages, v_min, v_max))
        at = np.array([currents(v) for v in voltages])
        allowed = (at[:, 0] <= current_limit * (1 + 1e-12)) & (at[:, 1] <= string_limit * (1 + 1e-12))
        power = np.where(allowed, voltages * at[:, 0], 0.0)
        best = max(best, power.max())
        near = np.unique([*np.argsort(-power)[:4], allowed.argmax()])
        ends = [(voltages[max(j - 1, 0)], voltages[min(j + 1, len(voltages) - 1)]) for j in near]
        voltages = np.concatenate([np.linspace(a, b, 14) for a, b in ends])
    return best, currents


def _represented(monkeypatch, seeds, diodes, parallel, cables):
    """Random shading of several strings, as the kernel's strings: one step per case."""
    from breos.pv import _shared_input as shared
    from breos.pv.mismatch import ShadedStringCurve
    from tests import solver_cases

    monkeypatch.setattr(
        solver_cases, "ShadedStringCurve", lambda *a, **k: ShadedStringCurve(*a, **k, compiled=True, shared=True)
    )
    curves = [represented(s, diodes, parallel, None, cable_ohm=ohm) for s, ohm in zip(seeds, cables, strict=True)]
    return curves, shared._pack([curve.kernel_string() for curve in curves], np.arange(len(curves[0].scale)))


@pytest.mark.parametrize(("diodes", "parallel"), [(3, 1), (3, 2)])
def test_it_agrees_with_a_scan_of_the_summed_curves(monkeypatch, diodes, parallel):
    curves, strings = _represented(monkeypatch, (5, 6), diodes, parallel, (0.2, 2.0))
    top, amps = max(c.v_oc.max() for c in curves), sum(c.i_mp.max() for c in curves)
    binds = 0
    for case, limits in enumerate(
        [UNLIMITED, (0.3 * top, 0.7 * top, 0.5 * amps, math.inf), (0.0, math.inf, math.inf, 0.2 * amps),
         (0.1 * top, 0.5 * top, 0.7 * amps, 0.4 * amps)]
    ):  # fmt: skip
        free, _, power, voltage, _, _ = _solve(strings, *limits)
        for t in range(case, len(free), 4):
            best, currents = _scan(strings, *limits, t=t)
            # The solver is never below the scan, and what it returns is on the curves and within the limits.
            assert power[t] >= best - 1e-7
            if power[t] > 0:
                total, largest = currents(voltage[t])
                assert power[t] == pytest.approx(voltage[t] * total, rel=1e-9)
                assert limits[0] <= voltage[t] <= limits[1]
                assert total <= limits[2] * (1 + 1e-9) and largest <= limits[3] * (1 + 1e-9)
            binds += power[t] < free[t] - 1.0
    assert binds > 5


def test_one_string_alone_gives_the_power_of_its_own_solver(monkeypatch):
    curves, strings = _represented(monkeypatch, (7,), 3, 2, (0.2,))
    steps = curves[0]._compiled
    scale = strings.scale[0]
    for limits in (UNLIMITED, (60.0, 90.0, 6.0, math.inf), (0.0, 1000.0, math.inf, 3.0)):
        limit = min(limits[2], limits[3]) / scale
        power, _, open_circuit = lone.solve_steps(*steps, BYPASS, strings.cable[0], *limits[:2], limit)
        solved = _solve(strings, *limits)
        np.testing.assert_allclose(solved[2], scale * power, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(solved[4], open_circuit, rtol=1e-12)


WEAK = [[[5.0], [10.0]], [[7.0], [10.0]]]  # two strings, each with weak substrings and clear ones
COUNT = [[1, 11], [2, 10]]


@pytest.mark.parametrize("off", [0.0, 1e-15, -1e-15, -1e-13])
def test_a_limit_at_a_switching_current_leaves_the_whole_drop(off):
    # At 5 A the first string's weak substring switches to its diode, and its voltage falls by 0.5 V or more.
    strings = _strings(WEAK, weight=COUNT, series=0.0)
    curve, limits = _curve(strings, 0)
    top, bottom = lone._string(5.0, *curve)[0], lone._string(np.nextafter(5.0, 6.0), *curve)[0]
    assert limits[0] == 5.0 and top - bottom > 0.49
    middle = 0.5 * (top + bottom)
    pair = _strings([WEAK[0]] * 2, weight=[COUNT[0]] * 2, series=0.0)
    for window in ((middle, middle), (bottom, middle), (bottom - 1.0, middle)):
        # The limit of each string, and of the two together.
        for limit in ((math.inf, 5.0 * (1 + off)), (10.0 * (1 + off), math.inf)):
            power, voltage = _solve(pair, *window, *limit)[2:4]
            assert (power, voltage) == (pytest.approx(10.0 * middle, rel=1e-11), pytest.approx(middle, rel=1e-12))


def test_a_limit_below_a_switching_current_leaves_only_the_curve_above_it():
    pair = _strings([WEAK[0]] * 2, weight=[COUNT[0]] * 2, series=0.0)
    curve, _ = _curve(pair, 0)
    top = lone._string(5.0, *curve)[0]
    for limit in ((math.inf, 5.0 * (1 - 1e-6)), (10.0 * (1 - 1e-6), math.inf)):
        assert _solve(pair, 0.0, top - 0.1, *limit)[2] == 0.0
        assert _solve(pair, 0.0, top + 5.0, *limit)[2] > 10.0 * top * 0.99


def test_a_limit_of_each_string_is_not_one_of_the_group():
    alone = _solve(_strings([WEAK[0]], weight=[COUNT[0]]), 0.0, 400.0, math.inf, 4.0)[2]
    group = _strings([WEAK[0]], weight=[COUNT[0]], count=3.0)
    assert _solve(group, 0.0, 400.0, math.inf, 4.0)[2] == pytest.approx(3 * alone, rel=1e-12)
    assert _solve(group, 0.0, 400.0, 12.0, math.inf)[2] == pytest.approx(3 * alone, rel=1e-12)
    assert _solve(group, 0.0, 400.0, 4.0, math.inf)[2] < 1.4 * alone


def test_a_net_reverse_current_gives_no_power():
    # A clear string and one with a dark substring in every module: far apart in open-circuit voltage.
    strings = _strings([[[10.0]], [[10.0]]], weight=[[12.0], [4.0]], count=[1.0, 3.0])
    free, voltage, power, _, highest, starts = _solve(strings, 0.7 * 200, 400.0, threshold=150.0)
    assert free > 1000.0 and voltage < 100.0
    assert power == 0.0 and highest > 180.0 and not starts
    # With one weak string beside three clear ones the input still gives current there.
    strings = _strings([[[10.0]], [[10.0]]], weight=[[12.0], [9.0]], count=[3.0, 1.0])
    solved = _solve(strings, 160.0, 400.0, threshold=162.0)
    assert solved[2] > 0.0 and solved[5]


def test_dark_and_disconnected_strings():
    # A dark string takes a little current; one with scale 0 is not there.
    clear = _solve(_strings([[[10.0]]], weight=[[12.0]], saturation=1e-9))
    beside_dark = _solve(_strings([[[10.0]], [[0.0]]], weight=[[12.0], [12.0]], saturation=1e-9))
    assert 0.9 * clear[0] < beside_dark[0] < clear[0]
    clear = _solve(_strings([[[10.0]]], weight=[[12.0]]))
    beside_none = _solve(_strings([[[10.0]], [[3.0]]], weight=[[12.0], [2.0]], scale=[1.0, 0.0]), string_limit=20.0)
    assert beside_none[2] == clear[2] and beside_none[4] == clear[4]
    assert _solve(_strings([[[0.0]], [[0.0]]]))[0] == 0.0


def test_a_missing_number_is_not_hidden():
    for name in ("photo", "saturation", "series", "diode"):
        strings = _strings(WEAK, weight=COUNT)
        getattr(strings, name)[1] = math.nan
        solved = _solve(strings, 0.0, 400.0, 12.0, 6.0)
        assert math.isnan(solved[0]) and math.isnan(solved[2]), name

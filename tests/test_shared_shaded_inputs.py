"""Strings with module shading in parallel on one MPPT input whose current limit binds."""

import numpy as np
import pytest

from breos.electrical import _curves_power, _CurveSource
from tests.solver_cases import represented

CASES = 48


def _exact_currents(curve, step):
    """Currents and voltages along the step's exact curve, dense, with both sides of every switch."""
    caps = np.unique(curve._short_circuits[:, step])
    # Far into reverse current, which a string takes above its own open circuit.
    currents = np.concatenate([np.linspace(-40.0, 0.0, 4000), np.linspace(0.0, caps[-1], 6000)])
    currents = np.unique(np.concatenate([currents, caps, *(caps * (1 - d) for d in np.geomspace(1e-12, 1e-2, 40))]))
    currents = np.unique(np.concatenate([currents, np.nextafter(caps, np.inf)]))
    voltages = curve._terminal_voltage(currents, np.full(currents.size, step), True)
    return curve.scale[step] * currents, voltages


def _scan(curves, step, v_min, v_max, input_limit, string_limit):
    """The best power of a dense scan of the summed curve."""
    sampled = [_exact_currents(curve, step) for curve in curves]
    voltages = np.unique(np.concatenate([np.linspace(v_min, v_max, 4000), *(v for _, v in sampled)]))
    voltages = voltages[(voltages >= v_min) & (voltages <= min(v_max, max(c.v_oc[step] for c in curves)))]
    each = [np.interp(voltages, v[::-1], i[::-1]) for i, v in sampled]
    total = sum(each)
    allowed = (total <= input_limit + 1e-9) & (np.max(each, axis=0) <= string_limit + 1e-9)
    return float(np.max(np.where(allowed, voltages * total, 0.0), initial=0.0))


def test_a_binding_current_limit_keeps_the_best_voltage_range():
    curves = [represented(20100 + s, 3, 1, None, cases=CASES) for s in range(2)]
    sources = [_CurveSource(curve) for curve in curves]
    amps = sum(curve.i_mp.max() for curve in curves)
    for input_limit, string_limit in ((0.3 * amps, np.inf), (0.45 * amps, np.inf), (np.inf, 0.2 * amps)):
        _, power, voltage = _curves_power(sources, 60.0, 400.0, input_limit, string_limit)
        best = [_scan(curves, step, 60.0, 400.0, input_limit, string_limit) for step in range(CASES)]
        # The scan is a little low between its points.
        assert np.all(power >= 0.995 * np.array(best) - 0.1)
        assert np.all(power <= 1.005 * np.array(best) + 0.5)
        on = power > 0
        assert np.all(power[on] / voltage[on] <= min(input_limit, 2 * string_limit) + 1e-4)


def test_a_limit_at_a_bypass_switch_leaves_the_voltages_of_its_drop():
    # Two identical strings, a voltage range inside the drop, and a string limit equal to the switch's current.
    curve = represented(3, 3, 1, None, cases=CASES)
    tried = 0
    for step in range(0, CASES, 4):
        for cap in np.unique(curve._short_circuits[:, step])[::4]:
            above, below = curve._terminal_voltage(cap * np.array([1 - 1e-9, 1 + 1e-9]), np.full(2, step), True)
            if above - max(below, 0.0) < 2.0:
                continue
            current, v_max = cap * curve.scale[step], max(below, 0.0) + 0.6 * (above - max(below, 0.0))
            _, power, voltage = _curves_power([_CurveSource(curve)] * 2, v_max - 1.0, v_max, np.inf, current)
            assert power[step] == pytest.approx(2 * current * v_max, rel=1e-5)
            assert voltage[step] == pytest.approx(v_max, rel=1e-6)
            tried += 1
    assert tried > 10

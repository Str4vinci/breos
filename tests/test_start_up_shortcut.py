"""The start-up check solves an input's voltage only where its strings do not settle the answer."""

import numpy as np
import pandas as pd
import pytest

from breos import electrical
from breos.electrical import PVString, string_limited_dc
from breos.equipment import MpptSpec
from breos.pv_modules import get_module
from tests.test_solver_dark_floor import _mixed_light_input
from tests.test_string_energy import _breakdown, _inverter, _setup

# One string's light; the other string of the input stays at 800 W/m2.
IRRADIANCE = [0.0, 1.0, 60.0, 400.0, 1000.0]


@pytest.mark.parametrize("path", ["groups", "curves", "mixed", "mismatched"])
def test_the_shortcut_starts_the_inverter_at_the_same_steps(monkeypatch, path):
    voltages = {}

    def every_step(name):
        solve = getattr(electrical, name)

        def full(*args):
            *inputs, threshold = args
            voltages["full"] = solve(*inputs)
            return voltages["full"]

        return full

    # The voltage of every step, from a run with a start-up voltage all steps reach.
    with monkeypatch.context() as patch:
        for name in ("_sources_open_circuit", "_open_circuit_voltage"):
            patch.setattr(electrical, name, every_step(name))
        _mixed_light_input(IRRADIANCE, path, 1.0)
        full = voltages["full"]
        assert np.ptp(full) > 1.0
        # Start-up voltages below, between and above the steps' voltages.
        ordered = np.unique(full)
        startups = [ordered[0] - 1.0, 0.5 * (ordered[1] + ordered[2]), ordered[-1] + 0.01]
        expected = [_mixed_light_input(IRRADIANCE, path, float(v)) for v in startups]
    running = set()
    for startup, reference in zip(startups, expected, strict=True):
        energy = _mixed_light_input(IRRADIANCE, path, float(startup))
        pd.testing.assert_series_equal(energy.dc, reference.dc, check_exact=True)
        pd.testing.assert_series_equal(energy.limit_loss, reference.limit_loss, check_exact=True)
        running.add(int((energy.dc > 0).sum()))
    # The cases differ: from every step running to none.
    assert {0, len(IRRADIANCE)} < running


@pytest.mark.parametrize("bright", [0, 1])
def test_one_input_at_its_start_up_voltage_starts_the_inverter_for_both(bright):
    module = get_module("Generic_400W")
    # At 25 °C the dim input reaches 277 V and the bright one 342 V; in step 1 the other one is dim too.
    light = [[5.0, 5.0], [5.0, 5.0]]
    light[bright] = [800.0, 5.0]
    arrays = [_breakdown(module, 7, values, [25.0, 25.0], 1.0) for values in light]
    strings = [PVString(0, 0, 0, 7), PVString(0, 1, 1, 7)]
    dc = {}
    for startup in (0.0, 310.0):
        inverter = _inverter(MpptSpec(25.0), MpptSpec(25.0), startup_voltage_v=startup)
        # The dim step first, so that the inverter has not started before it.
        reordered = [_breakdown(module, 7, values[::-1], [25.0, 25.0], 1.0) for values in light]
        dc[startup] = [
            string_limited_dc(_setup(inverter, strings, [(module, 7)] * 2), case).dc.to_numpy()
            for case in (arrays, reordered)
        ]
    # Started by the bright input, it runs with both and keeps running in the dim step.
    np.testing.assert_array_equal(dc[310.0][0], dc[0.0][0])
    # Before that step, no input can start it.
    assert dc[0.0][1][0] > 0.0
    np.testing.assert_array_equal(dc[310.0][1], [0.0, dc[0.0][1][1]])

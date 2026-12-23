"""The start-up check solves an input's voltage only where its strings do not settle the answer."""

import numpy as np
import pandas as pd
import pytest

from breos import electrical
from tests.test_solver_dark_floor import _mixed_light_input

# One string's light; the other string of the input stays at 800 W/m2.
IRRADIANCE = [0.0, 0.001, 0.1, 1.0, 5.0, 20.0, 60.0, 150.0, 400.0, 800.0, 1000.0]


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
        startups = [ordered[0] - 1.0, *(0.5 * (ordered[1:] + ordered[:-1])), ordered[-1] + 0.01]
        expected = [_mixed_light_input(IRRADIANCE, path, float(v)) for v in startups]
    running = set()
    for startup, reference in zip(startups, expected, strict=True):
        energy = _mixed_light_input(IRRADIANCE, path, float(startup))
        pd.testing.assert_series_equal(energy.dc, reference.dc, check_exact=True)
        pd.testing.assert_series_equal(energy.limit_loss, reference.limit_loss, check_exact=True)
        running.add(int((energy.dc > 0).sum()))
    # The cases differ: from every step running to none.
    assert {0, len(IRRADIANCE)} < running

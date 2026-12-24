"""The compiled solver of strings in parallel, as a run uses it: against the tabled one, hour by hour."""

import copy
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("numba")

from breos import App, app_inputs, pv_modules  # noqa: E402
from breos.pv import _shared_input_kernel as kernel  # noqa: E402
from breos.pv_modules import get_module  # noqa: E402
from tests.test_module_shading import CHIMNEY, _module_shaded_config  # noqa: E402

UNSHADED = {"azimuth_deg": [0], "elevation_deg": [0], "beam_shaded_fraction": [[0.0]]}


def _one_input(**changes):
    """Two strings of seven modules on one input, the first behind a chimney."""
    config = _module_shaded_config("Suntech_STP550S_STC", CHIMNEY)
    inverter = config["inverters"][0]
    inverter["mppts"] = [{"max_input_current_a": 32, "max_short_circuit_current_a": 60, "max_strings": 3}]
    for string in config["pv_strings"]:
        string["mppt"] = 0
    inverter["mppts"][0].update({k: v for k, v in changes.items() if k in ("max_input_current_a",)})
    inverter.update({k: v for k, v in changes.items() if k.endswith("_v")})
    return config


def _with_unshaded_array(**changes):
    """The shaded string beside two unshaded ones on a roof that faces west, so each is dark at another time."""
    config = _one_input(**changes)
    array = config["pv_arrays"][0]
    config["pv_arrays"] = [{**array, "modules": 7}, {**array, "modules": 14, "azimuth": 270, "shading": UNSHADED}]
    second = config["pv_strings"][1]
    del second["module_shading"]
    second.update(array=1, parallel=2)
    return config


def _with_cables(**changes):
    config = _one_input(**changes)
    for string, metres in zip(config["pv_strings"], (20, 80), strict=True):
        string.update(cable_length_m=metres, cable_cross_section_mm2=4)
    # Every module of the second string shaded alike, so its steps are even ones.
    config["pv_strings"][1]["module_shading"]["modules"] = [{"beam_shaded_fraction": CHIMNEY}] * 7
    return config


def _energies(config, monkeypatch):
    """The string model's result with each backend, and how often each called the compiled solver."""
    seen, calls = [], []
    model, solve = app_inputs.string_limited_dc, kernel.solve_inputs
    monkeypatch.setattr(app_inputs, "string_limited_dc", lambda *a, **k: seen.append(model(*a, **k)) or seen[-1])
    monkeypatch.setattr(kernel, "solve_inputs", lambda *args: calls.append(1) or solve(*args))
    counts = []
    for backend in ("python", "numba"):
        calls.clear()
        App({**copy.deepcopy(config), "execution_backend": backend}).simulate()
        counts.append(len(calls))
    return *seen, counts


@pytest.mark.parametrize("build", [_one_input, _with_unshaded_array, _with_cables])
@pytest.mark.parametrize(
    "limits",
    [
        {},
        {"max_input_current_a": 11.0},
        {"max_mppt_voltage_v": 240, "startup_voltage_v": 235, "min_mppt_voltage_v": 200},
        {"startup_voltage_v": 335},
    ],
    ids=["free", "current", "voltage", "start"],
)
def test_a_run_gives_at_least_the_tabled_power(_patch_weather, monkeypatch, build, limits):
    tabled, compiled, counts = _energies(build(**limits), monkeypatch)
    assert counts[0] == 0 and counts[1] > 0
    old, new = tabled.dc.to_numpy(), compiled.dc.to_numpy()
    assert old.max() > 1000.0
    # The tables cost the tabled solver a little power; it is never the higher one.
    assert (new - old).min() > -1e-6
    assert (new - old).max() < 5e-4 * old.max()
    np.testing.assert_array_equal(new > 0, old > 0)
    for name in ("limit_loss", "wiring_loss"):
        a, b = getattr(tabled, name).to_numpy(), getattr(compiled, name).to_numpy()
        np.testing.assert_allclose(b, a, atol=5e-4 * old.max())
    if limits:
        assert compiled.limit_loss.sum() > 0


def test_a_cell_that_breaks_down_keeps_the_tabled_solver(_patch_weather, monkeypatch):
    fragile = replace(get_module("Suntech_STP550S_STC"), breakdown_voltage_v=-15.0)
    monkeypatch.setitem(pv_modules.MODULES, "Fragile", fragile)
    config = _one_input()
    config["pv_arrays"][0]["module"] = "Fragile"
    tabled, compiled, counts = _energies(config, monkeypatch)
    assert counts == [0, 0]
    np.testing.assert_array_equal(tabled.dc.to_numpy(), compiled.dc.to_numpy())

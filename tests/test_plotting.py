"""Tests for plotting helpers."""

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _subprocess_env():
    env = os.environ.copy()
    pythonpath = [str(_REPO_ROOT), env.get("PYTHONPATH", "")]
    env["PYTHONPATH"] = os.pathsep.join(path for path in pythonpath if path)
    return env


def test_plotting_without_matplotlib_names_the_plots_extra():
    # Each plot checked for matplotlib itself, with a "uv add" hint, and the
    # three payback plots did not check at all.
    code = """
import sys

sys.modules["matplotlib"] = None
import breos

try:
    import breos.plotting
except ImportError as exc:
    assert 'pip install "breos[plots]"' in str(exc), exc
else:
    raise AssertionError("breos.plotting loaded without matplotlib")

"""
    completed = subprocess.run(
        [sys.executable, "-c", code], env=_subprocess_env(), text=True, capture_output=True, check=False
    )

    assert completed.returncode == 0, completed.stderr


def test_package_discovery_with_matplotlib_stub_without_spec():
    # #314: introspection must not call find_spec for an incomplete module stub.
    code = """
import inspect
import pydoc
import sys
import types

matplotlib_stub = types.ModuleType("matplotlib")
assert matplotlib_stub.__spec__ is None
sys.modules["matplotlib"] = matplotlib_stub
import breos

assert "plot_co2_savings" not in dir(breos)
assert getattr(breos, "plot_co2_savings", None) is None
assert not hasattr(breos, "plot_co2_savings")
inspect.getmembers(breos)
pydoc.render_doc(breos)
"""
    completed = subprocess.run(
        [sys.executable, "-c", code], env=_subprocess_env(), text=True, capture_output=True, check=False
    )

    assert completed.returncode == 0, completed.stderr


def test_power_frame_to_energy_kwh_applies_timestep_duration():
    pytest.importorskip("matplotlib")

    from breos.plotting import _power_frame_to_energy_kwh

    index = pd.date_range("2025-01-01", periods=4, freq="15min")
    power = pd.DataFrame({"Load": [1000.0] * 4}, index=index)

    energy = _power_frame_to_energy_kwh(power)

    assert energy["Load"].sum() == pytest.approx(1.0)


@pytest.mark.parametrize(("backend", "suffix"), [("agg", "png"), ("svg", "svg"), ("pdf", "pdf")])
def test_plot_pv_loss_waterfall_writes_on_each_backend(tmp_path, backend, suffix):
    pytest.importorskip("matplotlib")
    import matplotlib.pyplot as plt

    from breos.plotting import plot_pv_loss_waterfall

    previous = plt.get_backend()

    waterfall = {
        "basis": "year_1",
        "unit": "kWh",
        "stages": [
            {"key": "horizontal_reference_dc", "label": "Horizontal reference", "energy_kwh": 1200.0},
            {
                "key": "transposition",
                "label": "Plane-of-array transposition",
                "energy_kwh": 1300.0,
                "delta_kwh": 100.0,
                "delta_pct_of_previous": 8.33,
            },
            {
                "key": "iam",
                "label": "Incidence-angle modifier",
                "energy_kwh": 1280.0,
                "delta_kwh": -20.0,
                "delta_pct_of_previous": -1.54,
            },
            {
                "key": "bifacial_rear_gain",
                "label": "Bifacial rear gain",
                "energy_kwh": 1360.0,
                "delta_kwh": 80.0,
                "delta_pct_of_previous": 6.25,
            },
            {
                "key": "temperature",
                "label": "Cell temperature",
                "energy_kwh": 1230.0,
                "delta_kwh": -130.0,
                "delta_pct_of_previous": -9.56,
            },
            {
                "key": "inverter_conversion",
                "label": "Inverter conversion",
                "energy_kwh": 1100.0,
                "delta_kwh": -130.0,
                "delta_pct_of_previous": -10.57,
            },
        ],
        "pvwatts": {
            "components_pct": {"soiling": 2.0, "shading": 3.0},
            "components_kwh": {"soiling": 24.0, "shading": 35.0},
        },
        "inverter": {"clipping_kwh": 0.0, "conversion_loss_kwh": 44.0},
        "dispatch": {
            "battery_round_trip_loss_kwh": 12.0,
            "battery_standby_loss_kwh": 5.0,
            "curtailment_kwh": 0.0,
        },
        "energy_balance": {
            "pv_dc": {"curtailed_kwh": 10.0},
            "ac_delivery": {
                "direct_pv_to_load_kwh": 700.0,
                "pv_origin_battery_to_load_kwh": 100.0,
                "export_kwh": 300.0,
            },
        },
    }
    output = tmp_path / f"pv_loss_waterfall.{suffix}"

    try:
        plt.switch_backend(backend)
        fig = plot_pv_loss_waterfall(waterfall, output_path=str(output))
        unsaved = plot_pv_loss_waterfall(waterfall)
    finally:
        plt.switch_backend(previous)
    # Measuring labels on a vector canvas must not leave the figure at 72 dpi.
    dpi = unsaved.dpi
    # The unsaved figure is returned open; close it so later tests start clean.
    plt.close(unsaved)
    assert dpi == plt.rcParams["figure.dpi"]

    assert fig is not None
    assert output.exists()
    assert output.stat().st_size > 0

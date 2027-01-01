"""The backend choice reaches every simulating path, and both backends give the same App output.

Timestep parity lives in ``test_numba_dispatch_parity.py``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from breos import App
from breos.execution import (
    resolve_execution_backend,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

BASE_CONFIG = {
    "location": "porto",
    "n_modules": 4,
    "annual_consumption_kwh": 5000,
    "battery_kwh": 5,
    "projection_years": 2,
}


def _load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), PROJECT_ROOT / "tools" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resolved_config_replays_the_same_run(_patch_weather):
    """The resolved config keeps the request, so App replays the same run from it on any machine."""
    first = App(BASE_CONFIG)
    first.simulate()
    provenance = first.result()["provenance"]
    replay = App(provenance["resolved_config"])
    replay.simulate()
    replayed = replay.result()["provenance"]

    ran = resolve_execution_backend("auto")
    assert provenance["resolved_config"]["execution_backend"] == "auto"
    assert provenance["execution"]["requested_execution_backend"] == "auto"
    # The first run may compile the kernel cold; the replay then finds it warm.
    assert {k: v for k, v in replayed["execution"].items() if k != "jit_cache"} == {
        k: v for k, v in provenance["execution"].items() if k != "jit_cache"
    }
    assert provenance["execution"]["execution_backend"] == ran
    # The location table drops its preset name on a replay, whatever the backend.
    assert {key: value for key, value in replayed["resolved_config"].items() if key != "location"} == {
        key: value for key, value in provenance["resolved_config"].items() if key != "location"
    }
    pd.testing.assert_frame_equal(replay.timeseries(), first.timeseries())
    assert {key: value for key, value in replay.result().items() if key != "provenance"} == {
        key: value for key, value in first.result().items() if key != "provenance"
    }


def test_app_assembled_outputs_are_identical_on_both_backends(_patch_weather):
    """The gate the timestep tests cannot provide.

    Timestep parity compares the buffer matrix. It says nothing about the
    yearly rollups, cost projection, LCOE, NPV, payback, monthly and financial
    tables, degradation summary or PV loss waterfall that App assembles on top
    -- all of which pass through economics and aggregation code the timestep
    comparison never touches.
    """
    pytest.importorskip("numba", reason="the compiled backend needs the breos[fast] extra")
    app_parity = _load_tool("parity/app_parity.py")

    compared, differences = app_parity.compare_scenario("c2_balanced", app_parity.SCENARIOS["c2_balanced"])
    assert not differences, "\n".join(differences)
    assert compared > 400, f"only {compared} fields compared -- the gate is not covering the output"

"""The backend choice reaches every simulating path, and both backends give the same App output.

Timestep parity lives in ``test_numba_dispatch_parity.py``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from breos import App
from breos.execution import (
    DEFAULT_EXECUTION_BACKEND,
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

# One projected year keeps each optimizer call to a single simulated year.
OPTIMIZATION_CONFIG = {
    "location": {"latitude": 41.15, "longitude": -8.61, "timezone": "UTC"},
    "constraints": {"budget": 100000.0, "max_area_m2": 100.0, "max_modules": 8, "max_battery_kwh": 5.0},
    "simulation": {"resolution": "h", "years_projection": 1},
    "mode": {"fixed_azimuth": 180},
    "battery": {"temperature": 20.0},
}
DESIGN = {"n_modules": 6, "battery_kwh": 5.0, "tilt": 30.0, "azimuth": 180.0}


def _load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name.removesuffix(".py"), PROJECT_ROOT / "tools" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def _optimization_inputs():
    from tests.conftest import _build_synthetic_weather

    weather = _build_synthetic_weather(2023)
    return weather, pd.DataFrame({"Load": 400.0}, index=weather.index)


def _spy_on_dispatch(monkeypatch, record):
    """Pass the backend each simulated span resolves its dispatch kernel for to ``record``.

    The reference kernel stands in for the compiled one, so this runs without
    the breos[fast] extra: what is observed is which name reaches the kernel,
    not what the compiled code does with it.
    """
    from breos import _numba_dispatch, battery

    reference = battery._resolve_dispatch_day("python")

    def _resolve(execution_backend):
        record(execution_backend)
        return reference

    monkeypatch.setattr(battery, "_resolve_dispatch_day", _resolve)
    monkeypatch.setattr(_numba_dispatch, "require_numba_dispatch_day", lambda: reference)
    # The numba backend also compiles the rainflow day scan; None is the reference scan.
    monkeypatch.setattr(battery, "_resolve_rainflow_kernel", lambda execution_backend: None)


@pytest.fixture
def _dispatch_backends(monkeypatch):
    seen: list[str] = []
    _spy_on_dispatch(monkeypatch, seen.append)
    return seen


def _run_app(inputs, request, **backend):
    request.getfixturevalue("_patch_weather")
    App({**BASE_CONFIG, **backend}).simulate()


def _run_evaluate_projected_design(inputs, request, **backend):
    from breos.optimization import evaluate_projected_design

    evaluate_projected_design(*inputs, OPTIMIZATION_CONFIG, **DESIGN, **backend)


def _run_solar_design_problem(inputs, request, **backend):
    pytest.importorskip("pymoo")
    from breos.optimization import SolarDesignProblem

    problem = SolarDesignProblem(*inputs, OPTIMIZATION_CONFIG, **backend)
    problem._evaluate(np.array([DESIGN["n_modules"], DESIGN["battery_kwh"], DESIGN["tilt"]], dtype=float), {})


def _run_optimize_system_multi_objective(inputs, request, **backend):
    pytest.importorskip("pymoo")
    from breos.optimization import optimize_system_multi_objective

    optimize_system_multi_objective(*inputs, OPTIMIZATION_CONFIG, pop_size=2, n_gen=1, seed=1, **backend)


@pytest.mark.parametrize("backend", [None, "python", "numba"], ids=["default", "python", "numba"])
@pytest.mark.parametrize(
    "run",
    [
        _run_app,
        _run_evaluate_projected_design,
        _run_solar_design_problem,
        _run_optimize_system_multi_objective,
    ],
    ids=lambda run: run.__name__.removeprefix("_run_"),
)
def test_the_chosen_backend_reaches_the_dispatch_kernel(
    run, backend, request, _optimization_inputs, _dispatch_backends
):
    """Every simulating entry point hands its backend to the kernel.

    Without an explicit choice, "auto" is resolved before the kernel is
    reached, so the kernel sees "numba" or "python", never "auto". With a
    choice, one dropped on the way would fall back to the default, so the
    explicit case that differs from the default (python with Numba
    installed, numba without) proves the argument travels.
    """
    run(_optimization_inputs, request, **({} if backend is None else {"execution_backend": backend}))

    assert _dispatch_backends, "no simulated span resolved a dispatch kernel"
    assert set(_dispatch_backends) == {resolve_execution_backend(backend or DEFAULT_EXECUTION_BACKEND)}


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

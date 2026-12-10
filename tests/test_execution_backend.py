"""Backend selection, dependency checking, and run provenance."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from breos.app_inputs import InverterSteps
from breos.battery import BatteryConfig, _ResultBuffers
from breos.execution import aggregate_jit_cache_states
from breos.montecarlo import MonteCarloSettings, run_montecarlo


def _base_config():
    return {
        "location": "porto",
        "n_modules": 6,
        "annual_consumption_kwh": 4000,
        "battery_kwh": 5.0,
        "cost_preset": "residential_pt",
        "emissions_country": "PT",
        "resolution": "h",
        "projection_years": 2,
    }


def test_montecarlo_rejects_unknown_backend_before_loading_inputs(tmp_path):
    with pytest.raises(ValueError, match="execution_backend must be one of"):
        MonteCarloSettings(weather_file=str(tmp_path / "missing.csv"), n_runs=1, execution_backend="cuda")


def test_missing_numba_fails_before_any_trajectory_runs(tmp_path, monkeypatch, write_multiyear_weather):
    import breos._numba_dispatch as dispatch
    import breos.projection as projection_module

    weather = write_multiyear_weather(tmp_path / "multi.csv")
    monkeypatch.setattr(dispatch, "numba_available", lambda: False)

    def _must_not_run(*args, **kwargs):
        raise AssertionError("a trajectory started despite the missing dependency")

    # Trajectories run through the shared projection loop.
    monkeypatch.setattr(projection_module, "simulate_energy_balance_summary", _must_not_run)

    settings = MonteCarloSettings(weather_file=str(weather), n_runs=4, execution_backend="numba")
    with pytest.raises(dispatch.NumbaUnavailableError, match=r"breos\[fast\]"):
        run_montecarlo(_base_config(), settings)


def test_provenance_records_the_python_backend_and_versions(tmp_path, write_multiyear_weather):
    weather = write_multiyear_weather(tmp_path / "multi.csv")
    settings = MonteCarloSettings(
        weather_file=str(weather), n_runs=1, years_per_run=1, seed=3, execution_backend="python"
    )
    result = run_montecarlo(_base_config(), settings)

    execution = result.provenance["execution"]
    assert execution["execution_backend"] == "python"
    assert execution["requested_execution_backend"] == "python"
    assert execution["numpy"] == np.__version__
    assert execution["pandas"] == pd.__version__
    assert execution["python"].count(".") == 2
    # No compiler is involved on the reference path, so none is claimed.
    assert "numba" not in execution
    assert "jit_cache" not in execution


@pytest.mark.parametrize("where", ["default", "settings", "config"])
def test_auto_is_resolved_once_and_recorded_with_the_backend_that_ran(
    tmp_path, write_multiyear_weather, monkeypatch, where
):
    """The "auto" request, from the default, the settings or the config, resolves once, before any trajectory.

    numba_available is pinned to False so this runs without the extra; the
    resolution with Numba installed is covered in test_execution_backend_propagation.
    """
    import breos._numba_dispatch as dispatch

    monkeypatch.setattr(dispatch, "numba_available", lambda: False)
    weather = write_multiyear_weather(tmp_path / "multi.csv")
    config = {**_base_config(), **({"execution_backend": "auto"} if where == "config" else {})}
    backend = {"execution_backend": "auto"} if where == "settings" else {}
    settings = MonteCarloSettings(weather_file=str(weather), n_runs=1, years_per_run=1, seed=3, **backend)
    result = run_montecarlo(config, settings)

    execution = result.provenance["execution"]
    assert execution["requested_execution_backend"] == "auto"
    assert execution["execution_backend"] == "python"
    # The settings record the backend that ran; the resolved config keeps the
    # config's own request, so it replays on a machine with or without Numba.
    assert result.settings.execution_backend == "python"
    assert result.provenance["resolved_config"]["execution_backend"] == "auto"


def test_provenance_records_the_compiler_versions_and_cache_state(tmp_path, write_multiyear_weather):
    pytest.importorskip("numba", reason="the compiled backend needs the breos[fast] extra")
    import llvmlite
    import numba

    weather = write_multiyear_weather(tmp_path / "multi.csv")
    settings = MonteCarloSettings(
        weather_file=str(weather), n_runs=1, years_per_run=1, seed=3, execution_backend="numba"
    )
    result = run_montecarlo(_base_config(), settings)

    execution = result.provenance["execution"]
    assert execution["execution_backend"] == "numba"
    # A bit-identity claim is scoped to a toolchain, so the toolchain is
    # recorded for every run, not only for benchmarks.
    assert execution["numba"] == numba.__version__
    assert execution["llvmlite"] == llvmlite.__version__
    assert execution["jit_cache"] in {"warm", "cold"}


def _call_numba_cache_probe(dispatch):
    dispatch._dispatch_day_numba(
        _ResultBuffers(1),
        np.zeros(1),
        np.zeros(1),
        np.full(1, 25.0),
        0,
        1,
        battery_config=BatteryConfig(nominal_energy_wh=5000.0),
        battery_soh_decimal=1.0,
        Battery_Energy_Wh=0.0,
        Battery_PV_Origin_Energy_Wh=0.0,
        Battery_Grid_Origin_Energy_Wh=0.0,
        eff_charge=0.95,
        eff_discharge=0.95,
        hours_per_step=1.0,
        standby_loss_per_step_wh=0.0,
        cap_wh=np.inf,
        cap_charge_wh=np.inf,
        cap_discharge_wh=np.inf,
    )


def test_jit_cache_state_reports_miss_then_in_memory_reuse(monkeypatch):
    import breos._numba_dispatch as dispatch

    class _Kernel:
        stats = SimpleNamespace(cache_hits={}, cache_misses={})
        signatures = []

        def __call__(self, *args):
            if not self.signatures:
                self.stats.cache_misses["signature"] = 1
                self.signatures.append(("compiled",))

    kernel = _Kernel()
    monkeypatch.setattr(dispatch, "_kernel", lambda: kernel)
    dispatch.reset_jit_cache_observation()
    _call_numba_cache_probe(dispatch)
    assert dispatch.jit_cache_state() == "cold"

    dispatch.reset_jit_cache_observation()
    _call_numba_cache_probe(dispatch)
    assert dispatch.jit_cache_state() == "warm"


def test_montecarlo_provenance_uses_worker_observations_across_repeated_studies(monkeypatch):
    pytest.importorskip("numba", reason="the compiled backend needs the breos[fast] extra")
    import breos._numba_dispatch as dispatch
    import breos.montecarlo as mc_module

    class _Kernel:
        stats = SimpleNamespace(cache_hits={}, cache_misses={})
        signatures = []

        def __call__(self, *args):
            if not self.signatures:
                self.stats.cache_misses["signature"] = 1
                self.signatures.append(("compiled",))

    kernel = _Kernel()
    monkeypatch.setattr(dispatch, "_kernel", lambda: kernel)
    monkeypatch.setattr(
        mc_module,
        "_precompute_year_caches",
        lambda *args, **kwargs: (
            {2021: pd.Series([0.0], index=pd.DatetimeIndex(["2021-01-01"]))},
            {2021: pd.Series([25.0], index=pd.DatetimeIndex(["2021-01-01"]))},
            {2021: InverterSteps(None, None)},
        ),
    )
    # A one-column frame, which is what load_consumption_profile really
    # returns; the study now aligns it before any trajectory runs.
    monkeypatch.setattr(
        mc_module,
        "load_consumption_profile",
        lambda *args, **kwargs: pd.DataFrame({"Load": [0.0]}),
    )

    def _simulate_without_inputs(*args, **kwargs):
        _call_numba_cache_probe(dispatch)
        return {}, pd.DataFrame()

    monkeypatch.setattr(mc_module, "_simulate_trajectory", _simulate_without_inputs)
    settings = MonteCarloSettings(
        weather_file="unused.csv",
        n_runs=2,
        years_per_run=1,
        execution_backend="numba",
    )

    first = run_montecarlo(_base_config(), settings)
    second = run_montecarlo(_base_config(), settings)

    assert first.provenance["execution"]["jit_cache"] == "cold"
    assert second.provenance["execution"]["jit_cache"] == "warm"


@pytest.mark.parametrize(
    ("states", "expected"),
    [
        (["warm"], "warm"),
        (["warm", "warm"], "warm"),
        (["warm", "cold", "warm"], "cold"),
    ],
)
def test_jit_cache_worker_observations_are_aggregated(states, expected):
    assert aggregate_jit_cache_states(states) == expected


@pytest.mark.parametrize("states", [[], ["unknown"], ["warm", "unknown"], ["cold", "unknown"]])
def test_unclassifiable_jit_cache_observations_degrade_to_unknown(states):
    """Provenance bookkeeping must never fail a study that produced results.

    An empty list means nothing was observed, which is not evidence of a warm
    cache; a single "unknown" from any worker makes the study-level claim
    untrustworthy. Both report "unknown" rather than raising.
    """
    assert aggregate_jit_cache_states(states) == "unknown"


def test_both_backends_agree_on_a_seeded_study(tmp_path, write_multiyear_weather):
    pytest.importorskip("numba", reason="the compiled backend needs the breos[fast] extra")
    weather = write_multiyear_weather(tmp_path / "multi.csv")

    def run(backend):
        return run_montecarlo(
            _base_config(),
            MonteCarloSettings(
                weather_file=str(weather),
                n_runs=3,
                years_per_run=2,
                seed=11,
                collect_yearly=True,
                execution_backend=backend,
            ),
        )

    reference = run("python")
    compiled = run("numba")

    pd.testing.assert_frame_equal(reference.runs, compiled.runs, check_exact=True)
    pd.testing.assert_frame_equal(reference.yearly, compiled.yearly, check_exact=True)
    assert reference.summary == compiled.summary


_CACHE_PROBE = """
import json, sys
sys.path.insert(0, {root!r})
import numpy as np
from breos._numba_dispatch import _dispatch_day_numba, _kernel
from breos.battery import BatteryConfig, _ResultBuffers

_dispatch_day_numba(
    _ResultBuffers(96), np.zeros(96), np.zeros(96), np.full(96, 25.0), 0, 96,
    battery_config=BatteryConfig(nominal_energy_wh=5000.0),
    battery_soh_decimal=1.0, Battery_Energy_Wh=0.0, Battery_PV_Origin_Energy_Wh=0.0, Battery_Grid_Origin_Energy_Wh=0.0,
    eff_charge=0.95, eff_discharge=0.95, hours_per_step=0.25, standby_loss_per_step_wh=0.0,
    cap_wh=np.inf, cap_charge_wh=np.inf, cap_discharge_wh=np.inf,
)
kernel = _kernel()
print(json.dumps({{
    "hits": int(sum(kernel.stats.cache_hits.values())),
    "misses": int(sum(kernel.stats.cache_misses.values())),
}}))
"""


def _run_cache_probe(cache_dir):
    """Compile-and-call the dispatch kernel in a fresh process, return its counters."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = str(Path(__file__).resolve().parents[1])
    completed = subprocess.run(
        [sys.executable, "-c", _CACHE_PROBE.format(root=root)],
        env={**os.environ, "NUMBA_CACHE_DIR": str(cache_dir)},
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(completed.stdout.strip().splitlines()[-1])


def _dispatch_cache_data_files(cache_dir):
    from pathlib import Path

    return sorted(Path(cache_dir).glob("**/_dispatch._dispatch_day-*.nbc"))


@pytest.mark.slow
def test_dispatch_kernel_cache_survives_a_new_process(tmp_path):
    """The on-disk cache must work across processes, not just within one.

    This is a regression test for a defect, not a nicety. When the kernels were
    defined inside a factory, the day kernel closed over the three helper
    dispatchers; Numba's cache index key for a closure includes the cell
    contents, which are not stable across processes, so every process missed
    the cache and appended another data file. Under multiprocessing that meant
    every worker recompiled, and the cache directory grew without bound.

    Separate processes are the whole point -- an in-process check would pass
    against the broken version, because in-memory reuse always worked.
    """
    pytest.importorskip("numba", reason="the compiled backend needs the breos[fast] extra")
    cache_dir = tmp_path / "numba-cache"
    cache_dir.mkdir()

    first = _run_cache_probe(cache_dir)
    assert first["misses"] == 1, "the first process in a clean cache directory must compile"
    assert first["hits"] == 0

    second = _run_cache_probe(cache_dir)
    assert second["hits"] == 1, "a second process must load the compiled kernel from disk"
    assert second["misses"] == 0
    # Reusing the entry, rather than appending one per process, keeps one data file.
    data_files = _dispatch_cache_data_files(cache_dir)
    assert len(data_files) == 1, f"cache entries accumulated across processes: {[p.name for p in data_files]}"

"""Backend selection, dependency checking, and run provenance."""

from __future__ import annotations

import pandas as pd
import pytest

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

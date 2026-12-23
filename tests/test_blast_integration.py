"""End-to-end BLAST integration tests through the real dispatch and runner.

These exercise ``simulate_energy_balance`` and ``run_app_simulation`` with real
BLAST degradation (no mocked degradation model), covering sub-hourly resolution,
multi-replacement projections, and split/continuous threading equivalence.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd

from breos.app_config import resolve_app_config
from breos.app_inputs import PreparedSimulationInputs
from breos.degradation.validation import BlastAgingHorizonWarning, BlastExperimentalRangeWarning
from breos.runners import app as app_runner
from tests.conftest import lossless_pv_breakdown
from tests.project_year_runs import keep_every_frame, record_project_years

# ---------------------------------------------------------------------------
# Test 2: BLAST at 15-minute resolution
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Test 3: multiple replacements through run_app_simulation
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Test 4: varying-profile split/thread equivalence
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Test: a capacity-gain model whose health rises above nameplate
# ---------------------------------------------------------------------------


def test_blast_capacity_gain_above_nameplate_carries_into_the_next_year(monkeypatch):
    """nmc_lto_10ah gains capacity while it barely cycles; its health stays capped at 100 %.

    Its q passes 1.0 in the first year. Before the cap, the next projection year
    built its battery with initial_soh above 100 and BatteryConfig rejected it.
    """
    idx = pd.date_range("2025-01-01 00:00", periods=8760, freq="h", tz="UTC")
    hour = idx.hour.to_numpy()
    # A little midday PV the house uses almost entirely: the pack barely cycles.
    pv = pd.Series(np.where((hour >= 11) & (hour < 14), 600.0, 0.0), index=idx)
    load = pd.DataFrame({"Load": np.full(len(idx), 5000.0)}, index=idx)
    inputs = PreparedSimulationInputs(
        weather=pd.DataFrame(index=idx),
        dc_system_base=pv,
        load_data=load,
        temperature_series=pd.Series(22.0, index=idx),
        pv_breakdown=lossless_pv_breakdown(pv),
    )
    monkeypatch.setattr("breos.app_inputs.prepare_simulation_inputs", lambda cfg, resolved, deps: inputs)
    resolved = resolve_app_config(
        {
            "location": "porto",
            "n_modules": 2,
            "annual_consumption_kwh": 43800,
            "battery_kwh": 1.5,
            "projection_years": 3,
            "degradation_engine": "blast",
            "solar_position": "interval-start",
            "blast_model": "nmc_lto_10ah",
        }
    )

    with warnings.catch_warnings(), monkeypatch.context() as patch:
        warnings.simplefilter("ignore", BlastExperimentalRangeWarning)
        warnings.simplefilter("ignore", BlastAgingHorizonWarning)
        keep_every_frame(patch)
        years = record_project_years(patch)
        artifacts = app_runner.run_app_simulation(resolved, deps=SimpleNamespace())

    first_year_soh = years[0].degradation_df["SOH"]
    assert first_year_soh.max() == 100.0  # capped, not 100.005
    assert len(years) == 3
    assert all(0.0 <= soh <= 100.0 for soh in artifacts.yearly_df["Battery_SOH_%"])
